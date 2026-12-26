"""Assemble blinded papers and sealed cohorts with equalized evidence budgets."""

from __future__ import annotations

import json
import re
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

from .audit import _Auditors, audit_blinding, verify_and_harden_blind_text
from .extract import (
    _extract_cleaned_pages,
    _strip_preamble_keep_from_abstract,
    _strip_terminal_sections,
    _truncate_body_head_tail,
    build_blind_reference_digest,
    count_main_body_pages_from_pages,
    split_body_and_technical_appendix,
)
from .sanitize import _package_redactor, _sanitize_text_block


EVIDENCE_PROFILES: tuple[str, ...] = ("default", "journal-full")
VISION_MODES: tuple[str, ...] = ("pages", "figures", "none")


@dataclass
class RawPaper:
    """Unblinded paper record prior to sanitization."""

    paper_id: str
    title: str
    raw_text: str
    authors: list[str] = field(default_factory=list)
    abstract: str = ""
    source_path: str = ""
    venue: str = ""
    year: int | None = None
    label: str = ""  # e.g., 'accept', 'reject', 'best_paper', 'regular', 'candidate'
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BlindedPaper:
    """Sanitized, anonymized paper safe to pass to an offline evaluator."""

    anon_id: str
    blind_text: str
    char_count: int
    audit_passed: bool
    audit_findings: list[str] = field(default_factory=list)
    visibility: dict[str, Any] = field(default_factory=dict)
    # Private provenance. Never put verbatim spans or reasons in dossier visibility.
    verification: list[dict[str, Any]] = field(default_factory=list, repr=False)


@dataclass
class SealedPool:
    """A shuffled blind cohort plus its sealed identity map (never passed to evaluator)."""

    papers: list[BlindedPaper]
    key_map: dict[str, dict[str, Any]]  # anon_id -> ground truth info
    candidate_anon_id: str | None = None

    def save(self, arena_dir: str | Path, sealed_dir: str | Path | None = None) -> tuple[Path, Path]:
        """Write blind papers to `arena_dir` and sealed ground-truth map to `sealed_dir`."""
        arena = Path(arena_dir)
        arena.mkdir(parents=True, exist_ok=True)
        sealed = Path(sealed_dir) if sealed_dir else arena.parent / f"{arena.name}_sealed"
        sealed.mkdir(parents=True, exist_ok=True)

        for p in self.papers:
            (arena / f"{p.anon_id}.md").write_text(p.blind_text, encoding="utf-8")

        manifest_path = sealed / "sealed_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "candidate_anon_id": self.candidate_anon_id,
                    "key_map": self.key_map,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return arena, manifest_path


def _budget_body(
    clean_main: str, clean_app: str, max_body_chars: int, profile: str, split_meta: dict[str, Any],
    refs_count: int, ref_digest: str,
) -> tuple[str, str, dict[str, Any]]:
    """Preserve the default visibility schema when appendix processing is disabled."""
    clean_body, body_truncated, body_kept_chars, omitted_sections = _truncate_body_head_tail(
        clean_main, max_body_chars
    )
    app_budget = max(0, max_body_chars - len(clean_body))
    if profile == "journal-full":
        # Supplements have a guaranteed budget even when the main text fills its own.
        app_budget = max(12000, app_budget)
    app_available = bool(clean_app)
    app_part = ""
    app_kept_chars = 0
    app_truncated = False
    if app_available:
        if app_budget >= 400:
            app_part, app_truncated, app_kept_chars, _ = _truncate_body_head_tail(
                clean_app, app_budget, head_ratio=0.85
            )
        else:
            app_truncated = True
    visibility = {
        "evidence_profile": profile,
        "body_truncated": body_truncated,
        "appendix_available": app_available,
        "appendix_included": bool(app_part),
        "appendix_truncated": app_truncated,
        "body_chars_raw": len(clean_main),
        "body_chars_kept": body_kept_chars,
        "body_coverage_ratio": round(body_kept_chars / max(len(clean_main), 1), 4),
        "omitted_sections": omitted_sections,
        "appendix_chars_raw": len(clean_app),
        "appendix_chars_kept": app_kept_chars,
        "references_count": refs_count,
        "reference_digest_included": bool(ref_digest),
        "admin_blocks_stripped": int(split_meta.get("admin_blocks_stripped", 0)),
        "mid_sentence_guard_triggered": bool(split_meta.get("mid_sentence_guard_triggered", False)),
    }
    return clean_body, app_part, visibility


def _format_manuscript(
    anon_id: str, title: str | None, abstract: str, body: str, appendix: str, digest: str,
) -> str:
    """Assemble only sanitized text, in the order expected by evaluators."""
    sections = [f"# [{anon_id}]"]
    if title is not None:
        sections.append(f"## Title\n{title}")
    sections.append(f"## Abstract\n{abstract}")
    sections.append(f"## Main Body\n{body}")
    if appendix:
        sections.append(f"## Technical Appendix (Sanitized Proofs & Extended Results)\n{appendix}")
    if digest:
        sections.append(f"## Anonymized Reference Topics (Titles Only)\n{digest}")
    return "\n\n".join(sections)


def blind_paper(
    paper: RawPaper,
    anon_id: str,
    *,
    max_body_chars: int = 16000,
    max_abstract_chars: int = 2400,
    include_title: bool = False,
    strict: bool = True,
    preserve_technical_appendix: bool = False,
    evidence_profile: str = "default",
    verify_passes: int = 0,
    evaluator: _Auditors | None = None,
) -> BlindedPaper:
    """Convert a RawPaper into a uniformly formatted, length-equalized BlindedPaper."""
    norm_profile = str(evidence_profile or "default").strip().lower()
    if norm_profile not in EVIDENCE_PROFILES:
        raise ValueError(f"Unknown evidence_profile {evidence_profile!r}; expected one of {EVIDENCE_PROFILES}")
    is_journal_full = norm_profile == "journal-full"
    eff_abstract_chars = max(max_abstract_chars, 5000) if is_journal_full else max_abstract_chars

    abstract_text, body_text, preamble_names = _strip_preamble_keep_from_abstract(
        paper.raw_text, explicit_abstract=paper.abstract, title=paper.title
    )
    known_authors = [*paper.authors, *preamble_names]
    title_to_scrub = None if include_title else paper.title
    abstract_text = _strip_terminal_sections(abstract_text)
    main_raw, app_raw, split_meta = split_body_and_technical_appendix(body_text)
    redact_packages = _package_redactor("\n\n".join((abstract_text, main_raw, app_raw)))

    def sanitize(block: str) -> str:
        return redact_packages(_sanitize_text_block(
            block, known_authors=known_authors, title_to_scrub=title_to_scrub
        ))

    clean_abstract = sanitize(abstract_text)[:eff_abstract_chars].strip()
    clean_main = sanitize(main_raw)

    ref_digest = ""
    refs_count = 0
    clean_app = ""
    if preserve_technical_appendix or is_journal_full:
        clean_app = sanitize(app_raw) if app_raw else ""
        if is_journal_full and split_meta.get("references_raw"):
            ref_digest, refs_count = build_blind_reference_digest(
                str(split_meta["references_raw"]),
                known_authors=known_authors,
                title_to_scrub=title_to_scrub,
            )
            ref_digest = redact_packages(ref_digest)
    else:
        split_meta = {}
    clean_body, app_part, visibility = _budget_body(
        clean_main, clean_app, max_body_chars, norm_profile, split_meta, refs_count, ref_digest,
    )

    clean_title = sanitize(paper.title) if include_title and paper.title else None
    blind_text = _format_manuscript(anon_id, clean_title, clean_abstract, clean_body, app_part, ref_digest)

    verification = []
    if verify_passes:
        blind_text, verification = verify_and_harden_blind_text(
            blind_text, evaluator=evaluator, verify_passes=verify_passes
        )
    passed, findings = audit_blinding(
        blind_text,
        known_authors=known_authors,
        forbidden_title=title_to_scrub,
    )
    if strict and not passed:
        raise ValueError(
            f"Blinding audit FAILED for {paper.paper_id} ({anon_id}): {findings[:5]}"
        )

    return BlindedPaper(
        anon_id=anon_id,
        blind_text=blind_text,
        char_count=len(blind_text),
        audit_passed=passed,
        audit_findings=findings,
        verification=verification,
        visibility=visibility,
    )


def blind_pdf_file(
    pdf_path: str | Path,
    *,
    paper_id: str | None = None,
    title: str = "",
    authors: list[str] | None = None,
    venue: str = "",
    year: int | None = None,
    label: str = "",
    max_pages: int = 40,
) -> RawPaper:
    """Load a PDF file via geometry-aware extraction into a RawPaper ready for blinding."""
    p = Path(pdf_path)
    total_pages = 0
    try:
        with pymupdf.open(str(p)) as _d:
            total_pages = len(_d)
    except Exception:
        total_pages = 0
    out_pages, meta_authors, meta_title = _extract_cleaned_pages(p, max_pages=max_pages)
    raw_text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", "\n\n".join(out_pages))
    main_body_pages = count_main_body_pages_from_pages(out_pages)
    all_authors = list(authors or []) + meta_authors
    return RawPaper(
        paper_id=paper_id or p.stem,
        title=title or meta_title,
        raw_text=raw_text,
        authors=all_authors,
        source_path=str(p),
        venue=venue,
        year=year,
        label=label,
        metadata={
            "main_body_pages": main_body_pages,
            "pages_total": total_pages,
            "pages_extracted": len(out_pages),
        },
    )


def create_sealed_pool(
    candidate: RawPaper | None,
    references: list[RawPaper],
    *,
    max_body_chars: int = 70000,
    include_title: bool = False,
    strict: bool = True,
    preserve_technical_appendix: bool = True,
    verify_passes: int = 0,
    evaluator: _Auditors | None = None,
) -> SealedPool:
    """Cryptographically shuffle candidate + reference papers and seal the identity map."""
    items: list[tuple[bool, RawPaper]] = [(False, r) for r in references]
    if candidate is not None:
        items.append((True, candidate))

    rng = secrets.SystemRandom()
    rng.shuffle(items)

    blinded_papers: list[BlindedPaper] = []
    key_map: dict[str, dict[str, Any]] = {}
    candidate_anon_id: str | None = None

    for idx, (is_cand, raw) in enumerate(items, start=1):
        anon_id = f"Paper_{idx:02d}"
        bp = blind_paper(
            raw,
            anon_id,
            max_body_chars=max_body_chars,
            include_title=include_title,
            strict=strict,
            preserve_technical_appendix=preserve_technical_appendix,
            verify_passes=verify_passes,
            evaluator=evaluator,
        )
        blinded_papers.append(bp)
        key_map[anon_id] = {
            "paper_id": raw.paper_id,
            "is_candidate": is_cand,
            "title": raw.title,
            "venue": raw.venue,
            "year": raw.year,
            "label": raw.label,
            "source_path": raw.source_path,
            "char_count": bp.char_count,
            "audit_passed": bp.audit_passed,
        }
        if bp.verification:
            key_map[anon_id]["verification"] = bp.verification
        if is_cand:
            candidate_anon_id = anon_id

    return SealedPool(
        papers=blinded_papers,
        key_map=key_map,
        candidate_anon_id=candidate_anon_id,
    )


def compute_equalized_cohort_budget(
    references: list[RawPaper],
    *,
    max_body_chars: int = 70000,
    max_montages: int = 3,
    length_headroom: float = 1.15,
    preserve_technical_appendix: bool = False,
    evidence_profile: str = "default",
) -> tuple[int, int]:
    """Compute uniform (body_chars, max_montages) caps matched to the reference venue's page format.

    Under `evidence_profile='journal-full'`, preserves the full common `max_body_chars` ceiling
    (never shrinking a 55k-65k biomedical manuscript down to 1.15x of shorter peers) while keeping
    uniform montage limits across the cohort.
    """
    norm_profile = str(evidence_profile or "default").strip().lower()
    if not references:
        return max_body_chars, max_montages
    if norm_profile == "journal-full":
        return max_body_chars, max_montages

    ref_chars: list[int] = []
    ref_body_raw: list[int] = []
    ref_pages: list[int] = []
    for r in references:
        bp = blind_paper(
            r,
            "Paper_00",
            max_body_chars=max_body_chars,
            include_title=False,
            strict=False,
            preserve_technical_appendix=preserve_technical_appendix,
            evidence_profile=norm_profile,
        )
        ref_chars.append(bp.char_count)
        ref_body_raw.append(int((bp.visibility or {}).get("body_chars_raw", bp.char_count)))
        if r.source_path and Path(r.source_path).suffix.lower() == ".pdf" and Path(r.source_path).exists():
            try:
                with pymupdf.open(str(r.source_path)) as doc:
                    ref_pages.append(len(doc))
            except Exception:
                pass

    med_chars = sorted(ref_chars)[len(ref_chars) // 2]
    eff_total = int(round(med_chars * length_headroom))
    if preserve_technical_appendix and ref_body_raw:
        med_body = sorted(ref_body_raw)[len(ref_body_raw) // 2]
        eff_main = int(round(med_body * max(length_headroom, 1.25)))
        eff_chars = min(max_body_chars, max(12000, max(eff_main, eff_total)))
    else:
        eff_chars = min(max_body_chars, max(12000, eff_total))

    eff_montages = max_montages
    if ref_pages:
        med_pages = sorted(ref_pages)[len(ref_pages) // 2]
        if med_pages <= 7:
            eff_montages = min(max_montages, 1)
        elif med_pages <= 11:
            eff_montages = min(max_montages, 2)
    return eff_chars, eff_montages
