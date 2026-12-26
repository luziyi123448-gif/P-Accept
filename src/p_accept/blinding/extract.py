"""Geometry-aware PDF text extraction, manuscript sections and citation titles."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, NamedTuple

import pymupdf

from .audit import audit_blinding
from .patterns import (
    _ABSTRACT_RE,
    _ADMIN_BOILERPLATE,
    _ADMIN_PROSE,
    _ADMIN_SECTION_RE,
    _AFFILIATION_BLOCK,
    _AFFILIATION_FOOTNOTE_RE,
    _AI_HEADING,
    _BIBLIOGRAPHIC_AUTHOR,
    _BYLINE_AFFIL_RE,
    _BYLINE_DEGREE_RE,
    _CONTACT,
    _CREDIT,
    _EVIDENCE_CAPTION_RE,
    _FRONT_HEADER,
    _FRONT_NOISE,
    _INLINE_ADMIN_SECTION_RE,
    _INLINE_REFERENCES_SECTION_RE,
    _INLINE_SUBSTANTIVE_SECTION_RE,
    _NON_TECHNICAL_TERMINAL_PREFIXES,
    _NUMBERED_AFFILIATION,
    _NUMBERED_SUBSTANTIVE_SECTION_RE,
    _REFERENCES_SECTION_RE,
    _REF_ENTRY_SPLIT_RE,
    _REF_TRAILING_JOURNAL_RE,
    _REF_YEAR_PAREN_RE,
    _RESEARCH_LETTER_START_RE,
    _STRUCTURED_ABSTRACT_HEADING_RE,
    _SUBSTANTIVE_SECTION_RE,
    _TECHNICAL_APPENDIX_HEADER_RE,
    _TERMINAL_SECTION_RE,
)
from .sanitize import (
    _looks_like_banner_or_venue,
    _looks_like_copyright_or_footer,
    _normalize_layout,
    _sanitize_text_block,
    _strip_notices,
)


def _detect_pdf_title_and_authors(doc: pymupdf.Document) -> tuple[str, list[str]]:
    """Extract PDF title (metadata or largest-font Page 0 spans) and metadata author names."""
    meta = doc.metadata or {}
    meta_title = (meta.get("title") or "").strip()
    if not meta_title and len(doc):
        lines: list[tuple[str, float]] = []
        for block in doc[0].get_text("dict", sort=True)["blocks"]:
            for line in block.get("lines", []):
                spans = line["spans"]
                text = "".join(s["text"] for s in spans).strip()
                if not text:
                    continue
                if re.match(r"^(abstract|(?:1\.?\s+)?introduction)\b", text, re.I):
                    break
                if not _looks_like_banner_or_venue(text):
                    lines.append((text, max(s["size"] for s in spans)))
            else:
                continue
            break

        if lines:
            largest = max(size for _, size in lines)
            if any(size < largest - 0.5 for _, size in lines):
                meta_title = " ".join(text for text, size in lines if size >= largest - 0.5)

    meta_authors: list[str] = []
    meta_author_str = (meta.get("author") or "").strip()
    if meta_author_str:
        cleaned_meta = re.sub(r"\([^)]*\)", "", meta_author_str)
        for part in re.split(r"[,;&]|\band\b", cleaned_meta):
            name = part.strip()
            if 2 <= len(name.split()) <= 5 and len(name) >= 5:
                meta_authors.append(name)
    return meta_title, meta_authors


def _margin_number_lines(page: pymupdf.Page) -> dict[tuple[int, int], pymupdf.Rect]:
    """Map (block_no, line_no) -> bbox for bare 1-4 digit lines outside the body text column.

    These are submission line numbers. The body text column is the horizontal extent of all other text
    on the page. LaTeX lineno often puts the numbers inside the body text block as separate lines, so
    they are found per line rather than per block.
    """
    lines: dict[tuple[int, int], list[Any]] = {}
    for w in page.get_text("words") or []:
        lines.setdefault((int(w[5]), int(w[6])), []).append(w)
    numbers = {key: ws[0] for key, ws in lines.items() if len(ws) == 1 and re.fullmatch(r"\d{1,4}", str(ws[0][4]))}
    others = [w for key, ws in lines.items() if key not in numbers for w in ws]
    if not others:
        return {}
    body_x0 = min(float(w[0]) for w in others)
    body_x1 = max(float(w[2]) for w in others)
    return {
        key: pymupdf.Rect(w[:4])
        for key, w in numbers.items()
        if float(w[2]) <= body_x0 or float(w[0]) >= body_x1
    }


def _collect_page0_visuals(
    page: pymupdf.Page,
    w_pt: float,
    h_pt: float,
) -> tuple[list[pymupdf.Rect], list[pymupdf.Rect]]:
    """Collect valid figure and table visual primitives on Page 0 outside header/footer bands."""
    top_banner_y, footer_y = 0.08 * h_pt, 0.90 * h_pt

    def _valid(r: pymupdf.Rect, *, allow_thin_cluster: bool = False) -> bool:
        if r.width < 18 or r.height < 12 or r.y1 <= top_banner_y or r.y0 >= footer_y:
            return False
        if not allow_thin_cluster and (r.width / max(r.height, 1.0) > 25.0 and r.height < 18):
            return False
        return not (r.width > 0.82 * w_pt and r.height > 0.72 * h_pt)

    fig_prims = [
        r
        for r in (
            [pymupdf.Rect(im["bbox"]) for im in (page.get_image_info(xrefs=False) or [])]
            + [pymupdf.Rect(dr) for dr in (page.cluster_drawings(x_tolerance=10, y_tolerance=10) or [])]
        )
        if _valid(r)
    ]
    tbl_prims = [
        pymupdf.Rect(dr)
        for dr in (page.cluster_drawings(x_tolerance=12, y_tolerance=42, final_filter=False) or [])
        if _valid(pymupdf.Rect(dr), allow_thin_cluster=True)
    ]
    return fig_prims, tbl_prims


def _first_page_boundaries(
    page: pymupdf.Page, blocks: list[tuple], w: float, h: float,
) -> tuple[float | None, float | None]:
    """Locate the body and any teaser whose labels might look like a byline."""
    page0_body_y0 = None
    for b in blocks:
        if len(b) < 7 or b[6] != 0:
            continue
        btxt = str(b[4]).strip()
        if re.match(r"(?i)^(?:abstract\b|1\.?\s+introduction\b|I\.?\s+introduction\b)", btxt):
            by0 = float(b[1])
            if page0_body_y0 is None or by0 < page0_body_y0:
                page0_body_y0 = by0
    teaser_y0: float | None = None
    if page0_body_y0 is not None:
        fig_prims, tbl_prims = _collect_page0_visuals(page, w, h)
        teaser_y0 = min(
            (r.y0 for r in fig_prims + tbl_prims if r.width >= 0.20 * w and r.height >= 0.07 * h and r.y0 < page0_body_y0),
            default=None,
        )
    return page0_body_y0, teaser_y0


def _drop_page_block(
    txt_clean: str, y0: float, y1: float, h: float, page_idx: int,
    page0_body_y0: float | None, teaser_y0: float | None,
) -> bool:
    """Preserve substantive headings near the margin, even on interior pages."""
    is_bare_page_num = bool(re.match(r"^\s*\d{1,4}\s*$", txt_clean))
    if is_bare_page_num and (y1 < 0.12 * h or y0 > 0.87 * h):
        return True
    if page_idx == 0:
        if y1 < 0.065 * h and _looks_like_banner_or_venue(txt_clean):
            return True
        if teaser_y0 is not None and page0_body_y0 is not None and teaser_y0 + 4.0 < y1 <= page0_body_y0:
            return True
        if y0 > 0.91 * h and (
            _looks_like_copyright_or_footer(txt_clean) or len(txt_clean) < 120
        ):
            return True
        # ACM copyright box often sits bottom-left of page 1 (x1 < 0.55*w and y0 > 0.70*h)
        if y0 > 0.65 * h and _looks_like_copyright_or_footer(txt_clean):
            return True
        # Author footnotes ("∗Work done during an internship at ...", "†Now at ...") name affiliations
        if y0 > 0.65 * h and _AFFILIATION_FOOTNOTE_RE.search(txt_clean):
            return True
    else:
        if y1 < 0.055 * h:
            return True
        if y1 < 0.088 * h:
            first_ln = txt_clean.splitlines()[0].strip()
            is_real_heading_or_caption = bool(
                _EVIDENCE_CAPTION_RE.match(first_ln)
                or _REFERENCES_SECTION_RE.match(first_ln)
                or _TECHNICAL_APPENDIX_HEADER_RE.match(first_ln)
                or _SUBSTANTIVE_SECTION_RE.match(first_ln)
                or _NUMBERED_SUBSTANTIVE_SECTION_RE.match(first_ln)
            )
            if not is_real_heading_or_caption and (
                len(txt_clean) <= 140
                or _looks_like_banner_or_venue(txt_clean)
                or _looks_like_copyright_or_footer(txt_clean)
            ):
                return True
        if y0 > 0.915 * h:
            return True
    return False


_PositionedBlock = tuple[float, float, float, bool, str]  # x0, x1, y0, margin, text
_PageText = list[tuple[bool, str]]  # margin flag and text in reading order


def _reading_order(
    kept: list[_PositionedBlock], page_idx: int, w: float, h: float, page0_body_y0: float | None,
) -> _PageText:
    # Detect whether this page is genuinely two-column before applying column-bucket sorting.
    # On single-column pages (ICLR, NeurIPS, arXiv theory preprints), keep strict top-to-bottom
    # y0 reading order so centered short display equations stay inline with their paragraphs!
    preamble_cutoff = (page0_body_y0 - 0.005 * h) if page0_body_y0 is not None else (0.24 * h)
    left_prose = sum(
        1
        for x0, x1, y0, _in_margin, txt_clean in kept
        if (page_idx > 0 or y0 >= preamble_cutoff)
        and x0 < 0.45 * w
        and x1 < 0.55 * w
        and len(txt_clean) >= 80
    )
    right_prose = sum(
        1
        for x0, x1, y0, _in_margin, txt_clean in kept
        if (page_idx > 0 or y0 >= preamble_cutoff)
        and x0 > 0.46 * w
        and len(txt_clean) >= 80
    )
    is_two_col_page = left_prose >= 2 and right_prose >= 2

    ordered: list[tuple[int, float, bool, str]] = []
    for x0, x1, y0, in_margin_band, txt_clean in kept:
        if not is_two_col_page:
            col_key = 0
        else:
            is_left = x0 < 0.45 * w and x1 < 0.56 * w
            is_right = x0 > 0.44 * w
            col_key = 0 if (not is_left and not is_right) else (1 if is_left else 2)
            if page_idx == 0 and y0 < preamble_cutoff:
                col_key = 0
        ordered.append((col_key, y0, in_margin_band, txt_clean))
    ordered.sort(key=lambda t: (t[0], t[1]))
    return [(margin, text) for _, _, margin, text in ordered]


def _clean_page(page: pymupdf.Page, page_idx: int) -> tuple[_PageText, set[str]]:
    """Count each potential running header at most once on this page."""
    h = float(page.rect.height) or 792.0
    w = float(page.rect.width) or 612.0
    blocks = page.get_text("blocks")
    page0_body_y0, teaser_y0 = None, None
    if page_idx == 0:
        page0_body_y0, teaser_y0 = _first_page_boundaries(page, blocks, w, h)

    kept: list[_PositionedBlock] = []
    seen_margin_on_page: set[str] = set()
    margin_numbers = _margin_number_lines(page)
    for b in blocks:
        if len(b) < 7 or b[6] != 0:
            continue
        x0, y0, x1, y1, txt = float(b[0]), float(b[1]), float(b[2]), float(b[3]), str(b[4])
        if margin_numbers:
            txt = "\n".join(ln for i, ln in enumerate(txt.split("\n")) if (int(b[5]), i) not in margin_numbers)
        txt_clean = txt.strip()
        if not txt_clean:
            continue
        if _drop_page_block(txt_clean, y0, y1, h, page_idx, page0_body_y0, teaser_y0):
            continue

        in_margin_band = (
            y1 < 0.16 * h
            or y0 > 0.84 * h
            or x1 < 0.12 * w
            or x0 > 0.88 * w
        )
        kept.append((x0, x1, y0, in_margin_band, txt_clean))

        # Only count repeated running headers/footers/sidebars in outer margin zones
        # (or explicit venue/copyright banners) so interior table headers are never deleted.
        if in_margin_band or _looks_like_banner_or_venue(txt_clean) or _looks_like_copyright_or_footer(txt_clean):
            for ln in txt_clean.splitlines():
                norm_ln = re.sub(r"\s+", " ", ln).strip()
                if 4 <= len(norm_ln) <= 120:
                    seen_margin_on_page.add(norm_ln)
    return _reading_order(kept, page_idx, w, h, page0_body_y0), seen_margin_on_page


def _extract_cleaned_pages(pdf_path: str | Path, max_pages: int = 40) -> tuple[list[str], list[str], str]:
    """Extract per-page geometry-cleaned PDF text alongside metadata title and authors."""
    page_blocks_text: list[_PageText] = []
    line_page_counts: Counter[str] = Counter()
    with pymupdf.open(str(pdf_path)) as doc:
        meta_title, meta_authors = _detect_pdf_title_and_authors(doc)
        for page_idx in range(min(len(doc), max_pages)):
            blocks, margins = _clean_page(doc[page_idx], page_idx)
            page_blocks_text.append(blocks)
            line_page_counts.update(margins)

    # Drop any line repeated across >= 3 pages in outer margin bands (surviving headers / footers / sidebars)
    repeated_lines = {ln for ln, cnt in line_page_counts.items() if cnt >= 3}

    out_pages: list[str] = []
    for blocks in page_blocks_text:
        cleaned_blocks: list[str] = []
        for in_margin_band, blk in blocks:
            lines = []
            for ln in blk.splitlines():
                norm_ln = re.sub(r"\s+", " ", ln).strip()
                if norm_ln in repeated_lines and (
                    in_margin_band
                    or _looks_like_banner_or_venue(norm_ln)
                    or _looks_like_copyright_or_footer(norm_ln)
                ):
                    continue
                lines.append(ln)
            if lines:
                cleaned_blocks.append("\n".join(lines))
        if cleaned_blocks:
            out_pages.append("\n\n".join(cleaned_blocks))

    return out_pages, meta_authors, meta_title


def extract_pdf_text_geometry_clean(pdf_path: str | Path, max_pages: int = 40) -> tuple[str, list[str], str]:
    """Extract PDF text using PyMuPDF block geometry, stripping running headers/footers.

    Returns:
        (cleaned_text, detected_metadata_authors, detected_metadata_title)
    """
    out_pages, meta_authors, meta_title = _extract_cleaned_pages(pdf_path, max_pages=max_pages)
    full_text = "\n\n".join(out_pages)
    # Rejoin hyphenated line breaks from two-column PDFs (e.g., "architec-\nture" -> "architecture")
    full_text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", full_text)
    return full_text, meta_authors, meta_title


def count_main_body_pages_from_pages(out_pages: list[str]) -> int:
    """Count PDF pages containing substantive main body before References/Appendix."""
    if not out_pages:
        return 0
    joined = "\n\n".join(out_pages)
    main_body, _, _ = split_body_and_technical_appendix(joined)
    main_end = len(main_body)
    offset = 0
    last_page = 1
    for idx, page_txt in enumerate(out_pages, start=1):
        page_end = offset + len(page_txt)
        if main_end >= page_end or (main_end - offset >= 80):
            last_page = idx
        offset = page_end + 2
    return last_page


def _extract_names_from_preamble(preamble: str, *, title: str = "") -> list[str]:
    """Heuristically extract author names from the stripped title-to-abstract preamble."""
    names: list[str] = []
    title_norm = re.sub(r"\s+", " ", title or "").strip().lower()
    skip_words = {
        "university", "institute", "college", "school", "department", "laboratory",
        "lab", "center", "centre", "research", "corporation", "corp", "inc", "ltd",
        "google", "microsoft", "meta", "nvidia", "intel", "amd", "alibaba", "tencent",
        "huawei", "samsung", "amazon", "apple", "ibm", "china", "usa", "united",
        "states", "kingdom", "japan", "korea", "germany", "france", "canada",
        "switzerland", "beijing", "shanghai", "california", "massachusetts",
        "computer", "science", "engineering", "electrical", "integrated", "circuits",
        "abstract", "keywords", "introduction", "preprint", "anonymous", "authors",
        "speculative", "decoding", "parallel", "architecture", "accelerator", "memory",
        "system", "systems", "network", "networks", "model", "models", "learning",
        "computing", "processing", "hardware", "software", "cache", "hybrid", "bonding",
        "dynamic", "refresh", "thermal", "scaling", "digital", "agent", "swarms",
        "edge", "bandwidth", "efficient", "adaptive", "computation", "proactive",
        "streaming", "inference", "training", "quantization", "transformer", "attention",
    }
    for ln in preamble.splitlines():
        ln = re.sub(r"[∗*†‡§¶0-9,]+", " ", ln).strip()
        if not ln or "@" in ln or "http" in ln.lower() or ":" in ln:
            continue
        words = ln.split()
        if 2 <= len(words) <= 4:
            cand = " ".join(words)
            if title_norm and cand.lower() in title_norm:
                continue
            # Check title-case name heuristic
            if all(w[0].isupper() and w.isalpha() and len(w) >= 2 for w in words):
                if not any(w.lower() in skip_words for w in words):
                    names.append(cand)
    return names


def _extract_byline_names(text: str, *, title: str = "") -> list[str]:
    """Extract author names from biomedical bylines such as 'Jane Doe, MD, PhD; John Smith, MPH'."""
    names = _extract_names_from_preamble(text, title=title)
    title_norm = re.sub(r"\s+", " ", title or "").strip().lower()
    for ln in text.splitlines():
        if not (_BYLINE_DEGREE_RE.search(ln) or re.match(r"(?i)^\s*authors?\s*:", ln)):
            continue
        cleaned = re.sub(r"(?i)^\s*authors?\s*:\s*", "", ln)
        cleaned = re.sub(r"\b(?:MD|PhD|MPH|MS|MSc|PharmD|DrPH|MBBS|DO|RN|ScD|FACC|FACP|FRCP)\b", "", cleaned)
        cleaned = re.sub(r"[∗*†‡§¶0-9]+", " ", cleaned)
        for seg in re.split(r"[;,]|\band\b", cleaned):
            cand = re.sub(r"\s+", " ", seg).strip(" .:-")
            words = cand.split()
            if 2 <= len(words) <= 4 and all(w[0].isupper() and w.replace("-", "").replace(".", "").isalpha() for w in words):
                if title_norm and cand.lower() in title_norm:
                    continue
                names.append(cand)
    dedup: list[str] = []
    seen: set[str] = set()
    for n in names:
        key = n.lower()
        if key not in seen:
            seen.add(key)
            dedup.append(n)
    return dedup


def _clean_cover(text: str) -> str:
    text = _normalize_layout(text)
    # Cover sheets without an Abstract label often end at the license/version block.
    cover = re.search(r"(?im)^additional declarations:[^\n]*\n+(?:version of record:[\s\S]{0,600}?\n\n)?", text[:10000])
    if cover and re.search(r"(?im)^license:", text[:cover.start()]):
        text = text[cover.end():]
    # Some proofs carry only a byline and a word-count line ahead of the letter.
    letter = re.search(r"(?im)^word count +\d+[^\n]*\n", text[:1800])
    if letter:
        text = text[letter.end():]
    # Resolve the complete address before removing its "Corresponding author" anchor.
    text = _AFFILIATION_BLOCK.sub("", text)
    text = _CONTACT.sub("", text)
    text = _NUMBERED_AFFILIATION.sub("", text)
    text = _strip_notices(text)
    # Some two-column templates interleave an affiliation sidebar and the abstract.
    if re.match(r"(?i)^o +r +i +g +i +n +a +l +a +r +t +i +c +l +e", text):
        first = re.search(r"(?m)^1(?:Dept|Department|University|School)\b", text[:1500])
        if first:
            text = "Abstract\n" + re.sub(
                r"(?im)^(?:\d+[A-Z](?=[^\n]{0,100}(?:dept|division|school|university|institute|centre|center))"
                r"|\d+(?:Dept|Department|School|University)|correspondence\b|funding information\b)[\s\S]{0,500}?\n\n",
                "", text[first.start():],
            )
    return text


def _unlabelled_body(text: str, title: str) -> tuple[str, list[str]]:
    """Find an introduction or letter byline when there is no abstract label."""
    lines = text.splitlines()
    cut = 0
    for i, ln in enumerate(lines[:100]):
        if re.search(r"(?i)^\s*(?:#{1,3}\s*)?(?:1\.?\s+|I\.?\s+)?introduction\b", ln):
            cut = i
            break
        if i > 0 and _RESEARCH_LETTER_START_RE.match(ln):
            cut = i
            break
    if cut > 0:
        preamble_names = _extract_byline_names("\n".join(lines[1:cut]), title=title)
        rest = "\n".join(lines[cut:]).strip()
        return rest, preamble_names

    # Research Letter without explicit Abstract/Introduction/To-the-Editor heading:
    # strip leading author-byline/affiliation lines before the first narrative body line.
    byline_end = 0
    saw_byline = False
    for i, ln in enumerate(lines[:20]):
        s_ln = ln.strip()
        if not s_ln:
            if saw_byline:
                byline_end = i + 1
            continue
        if _SUBSTANTIVE_SECTION_RE.fullmatch(s_ln) or re.search(
            r"(?i)\b(?:approved by|ethics approval|ethics committee|institutional review board)\b", s_ln
        ):
            break
        if i == 0 and len(s_ln) <= 180 and not s_ln.endswith("."):
            continue
        if _BYLINE_DEGREE_RE.search(s_ln) or _BYLINE_AFFIL_RE.search(s_ln) or re.match(r"(?i)^(?:Research\s+Letter|Letter\s+to\s+the\s+Editor|Brief\s+Report|Short\s+Communication|Original\s+Investigation)\b", s_ln):
            saw_byline = True
            byline_end = i + 1
            continue
        if saw_byline:
            break
    if saw_byline and byline_end > 0:
        preamble_names = _extract_byline_names("\n".join(lines[:byline_end]), title=title)
        rest = "\n".join(lines[byline_end:]).strip()
        return rest, preamble_names
    return text.strip(), []


def _remove_embedded_declarations(pre_intro: str) -> str:
    """Resume at a structured abstract label or substantive prose."""
    kept_paras: list[str] = []
    in_admin_block = False
    pre_intro = re.split(r"(?im)^statements? and declarations\b(?=[\s\S]{0,1600}\bdraft with contributions from\b)", pre_intro)[0]
    for para in re.split(r"\n\s*\n", pre_intro):
        cleaned_lines_p: list[str] = []
        for ln in para.splitlines():
            s_ln = ln.strip()
            if not s_ln:
                continue
            if _FRONT_HEADER.match(s_ln):
                in_admin_block = True
                continue
            if _FRONT_NOISE.match(s_ln):
                continue
            if in_admin_block:
                # Exit immediately on structured abstract headings (even short ones like "Results: HR 0.70.")
                # or on genuine non-administrative prose paragraphs.
                if _STRUCTURED_ABSTRACT_HEADING_RE.match(s_ln) or _INLINE_SUBSTANTIVE_SECTION_RE.match(s_ln + " "):
                    in_admin_block = False
                    cleaned_lines_p.append(ln)
                elif len(s_ln) >= 60 and not _ADMIN_BOILERPLATE.search(s_ln) and not _BYLINE_AFFIL_RE.search(s_ln):
                    in_admin_block = False
                    cleaned_lines_p.append(ln)
                continue
            cleaned_lines_p.append(ln)
        joined = "\n".join(cleaned_lines_p).strip()
        if joined:
            kept_paras.append(joined)
    return "\n\n".join(kept_paras).strip()


def _strip_preamble_keep_from_abstract(
    text: str, explicit_abstract: str = "", title: str = ""
) -> tuple[str, str, list[str]]:
    """Strip title/author/affiliation preamble and split into (abstract, body, preamble_names)."""
    text = _clean_cover(text)
    m = _ABSTRACT_RE.search(text)
    preamble_names: list[str] = []
    if m:
        preamble = text[: m.start()]
        # Skip the first line (likely title) when extracting author names from preamble
        preamble_lines = [l for l in preamble.splitlines() if l.strip()]
        if len(preamble_lines) > 1:
            preamble_names = _extract_byline_names("\n".join(preamble_lines[1:]), title=title)
        rest = text[m.end() :].strip()
        # In some journal layouts the Abstract label is emitted after the abstract.
        if re.match(r"(?i)^(?:1\.? +)?introduction\b", rest):
            structured = re.search(r"(?im)^(?:motivation|objective|purpose|background) *:", preamble)
            if structured and re.search(r"(?im)^results *:", preamble[structured.end():]):
                rest = preamble[structured.start():].strip() + "\n\n" + rest
    else:
        rest, preamble_names = _unlabelled_body(text, title)

    # Split abstract from introduction/body if possible
    intro_m = re.search(
        r"(?im)^(?:#{1,4}\s*|\*{2}\s*)?(?:1\.?\s+|I\.?\s+)?introduction\b.*$",
        rest,
    )
    # Handle cover-page / medRxiv / Springer front-matter blocks (Authors:, Affiliations:,
    # Statements and Declarations) that appear BEFORE "1. Introduction" even after an early Abstract header.
    if intro_m and intro_m.start() < 12000:
        pre_intro = rest[: intro_m.start()]
        # If there is a second, real Abstract heading inside pre_intro (e.g., after front-matter declarations), keep from it
        later_abs = list(_ABSTRACT_RE.finditer(pre_intro))
        if later_abs:
            pre_intro = pre_intro[later_abs[-1].end() :].strip()
        elif re.search(r"(?im)^\s*(?:Authors?\s*:|Affiliations?\s*:|Statements?\s+and\s+Declarations?\b)", pre_intro):
            # Extract names from any embedded front-matter Authors: lines before dropping them
            preamble_names.extend(_extract_byline_names(pre_intro, title=title))
            pre_intro = _remove_embedded_declarations(pre_intro)
        abstract_text = pre_intro.strip()
        body_text = rest[intro_m.start() :].strip()
    elif explicit_abstract:
        abstract_text = explicit_abstract.strip()
        body_text = rest
    else:
        # Keep an administrative section intact if the abstract has no obvious end.
        section = re.search(
            r"(?im)^(?:#{1,4} +)?(?:methods?|results?|discussion|acknowledg(?:e)?ments?|"
            r"funding|author contributions?|data (?:and code )?availability)\b", rest[:2500]
        )
        if section:
            return rest[:section.start()].strip(), rest[section.start():].strip(), preamble_names
        # Take first ~1500 chars or first 2 paragraphs as abstract
        paras = [p.strip() for p in re.split(r"\n\s*\n", rest) if p.strip()]
        if len(paras) >= 2 and len(paras[0]) <= 2500:
            abstract_text = paras[0]
            body_text = "\n\n".join(paras[1:])
        else:
            abstract_text = rest[:1500].strip()
            body_text = rest[1500:].strip()

    return abstract_text, body_text, preamble_names


def _is_wrapped_appendix_prose_match(text: str, match: re.Match[str]) -> bool:
    """Reject mid-sentence wrapped 'Appendix' prose refs (e.g., 'deferred to\\nAppendix\\nF.', 'in\\nAppendix B.1.', 'Appendix G. For example, ...')."""
    header_raw = match.group("header").strip()
    if not re.match(r"(?i)^appendix\b", header_raw):
        return False
    # Preserve explicit section numbers / markdown headings like "7. Appendix" or "## Appendix A"
    if match.group(0).strip().lower() != header_raw.lower():
        return False
    if header_raw.lstrip().startswith(("#", "*")):
        return False

    before = text[: match.start()].rstrip()
    prev_line = before.splitlines()[-1].strip() if before.splitlines() else ""
    after = text[match.end() :].lstrip()
    next_line = after.splitlines()[0].strip() if after.splitlines() else ""

    prev_incomplete = False
    if prev_line:
        last_char = prev_line[-1]
        raw_last_tok = prev_line.split()[-1]
        clean_last_tok = raw_last_tok.strip("\"'([{*.,;:)]}")
        if last_char in ",;(-–—[":
            prev_incomplete = True
        elif last_char not in ".!?:;)]":
            if (clean_last_tok.isalpha() and clean_last_tok.islower()) or raw_last_tok.lower().rstrip(".,;:") in {
                "see", "cf", "vs", "e.g", "i.e", "in", "to", "of", "from", "with", "and", "or", "by", "on", "at", "for", "sec", "app",
            }:
                prev_incomplete = True

    if header_raw.lower().rstrip(".:") == "appendix":
        if prev_incomplete:
            return True
        if re.match(r"^[A-Z](?:\.\d+)*(?:[.:](?:\s|$)|$)", next_line) or next_line[:1].islower():
            return True
        return False

    if re.fullmatch(r"(?i)appendix\s+(?-i:[A-Z0-9]+)(?:\.\d+)*[.:]?", header_raw):
        return prev_incomplete or next_line[:1].islower()

    m_id = re.match(r"(?i)^appendix(?:\s+(?-i:[A-Z0-9]+)(?:\.\d+)*)?\s*([.:—–-])\s*(.+)$", header_raw)
    if m_id:
        sep, rest = m_id.group(1), m_id.group(2).strip()
        if prev_incomplete:
            return True
        if sep == ".":
            if rest[:1].islower():
                return True
            if re.match(
                r"(?i)^(?:for\s+(?:example|instance)|however|moreover|furthermore|therefore|thus|similarly|"
                r"specifically|in\s+(?:particular|addition|contrast)|on\s+the\s+other\s+hand|note\s+that|"
                r"here\s+we|this\s+(?:section|appendix|table|figure)\s+(?:shows|presents|gives|provides)|"
                r"we\s+(?:now|also|first|next|present|provide|show|evaluate|defer)|it\s+(?:follows|turns|is)|see\s+also)\b",
                rest,
            ):
                return True
            rest_words = rest.split()
            if rest.endswith(".") and (", " in rest or len(rest_words) >= 9 or bool(re.search(r"\.\s+[A-Z]", rest))):
                return True
    return False


def _is_non_technical_header(header_text: str) -> bool:
    norm = re.sub(r"\s+", " ", header_text.strip().lower()).lstrip("#* ")
    norm = re.sub(
        r"^(?:appendix(?:\s+[a-z0-9]+(?:\.\d+)*)?|supplementary\s+material|[a-z](?:\.\d+)?|\d+(?:\.\d+)*)\s*(?:[:.\-–—]\s*|\s+)",
        "",
        norm,
    ).strip()
    return any(norm.startswith(p) for p in _NON_TECHNICAL_TERMINAL_PREFIXES)


def _is_terminal_heading(text: str, match: re.Match[str]) -> bool:
    """Tell a real terminal section header from a wrapped sentence that ends on a line of its own.

    Section headers start with a capital letter (or an explicit Markdown '#' prefix like '## references'),
    so a bare lowercase "appendix." or "references." alone on a line is body text.
    A header ending in "." or ":" directly below a line that stops mid-sentence (ends in a lowercase letter
    or a comma) is body text too, as in "deferred to the\\nAppendix.". Real headers start their own line group.
    """
    header = match.group("header")
    raw_full = match.group(0).lstrip()
    if header[:1].islower() and not raw_full.startswith("#"):
        return False
    if not header.rstrip().endswith((".", ":")):
        return True
    before = text[: match.start()].splitlines()
    prev_end = before[-1].rstrip()[-1:] if before else ""
    return not (prev_end.islower() or prev_end == ",")


def _is_substantive_heading(text: str, match: re.Match[str]) -> bool:
    """Verify a matched heading is a genuine substantive body section (not admin/refs/appendix or wrapped prose)."""
    hdr = match.group("header").strip()
    if not hdr:
        return False
    raw_full = match.group(0).lstrip()
    if hdr[:1].islower() and not raw_full.startswith("#"):
        return False
    if _is_non_technical_header(hdr):
        return False
    if re.match(r"(?i)^(?:appendix|supplementary\b|electronic\s+supplementary\b|online\s+(?:resource|supplement)|eMethods|eAppendix|eResults|eTable|eFigure)\b", hdr):
        return False
    if "\n" in hdr or re.match(r"^\d+\. +\w+\s+[A-Z],", text[match.start():match.end()+6]):
        return False
    if len(hdr) > 95 or hdr.count(",") >= 3:
        return False
    # Reject bare prose lines ending in a period after a lowercase wrapped line
    if hdr.rstrip().endswith("."):
        before = text[: match.start()].splitlines()
        prev_end = before[-1].rstrip()[-1:] if before else ""
        if prev_end.islower() or prev_end == ",":
            return False
    return True


def _strip_terminal_sections(text: str) -> str:
    """Remove administrative blocks (without deleting later Results/Discussion) and cut at References/Appendix."""
    main_body, _, _ = split_body_and_technical_appendix(text)
    return main_body


class _Heading(NamedTuple):
    start: int
    kind: str
    label: str


_HEADING_PRIORITY = {"references": 0, "admin": 1, "appendix": 2, "body": 3}


def _reference_headings(text: str) -> list[_Heading]:
    raw_events: list[_Heading] = []
    ref_min_pos = int(0.20 * len(text))
    inline_ref_min_pos = int(0.35 * len(text))
    # Lost reference headings: require a numbered author list AND a second entry.
    for m in re.finditer(
        r"(?m)^\d{1,3}\.? +(?:(?:[A-Z][\w’-]+\s+[A-Z]{1,4},\s+){2}|(?:[A-Z]\. +){1,3}[A-Z][\w’-]+,)", text
    ):
        if m.start() >= inline_ref_min_pos and re.search(r"(?m)^\d{1,3}\.? +[A-Z]", text[m.end():m.end()+1200]):
            raw_events.append(_Heading(m.start(), "references", m[0]))

    for m in _REFERENCES_SECTION_RE.finditer(text):
        if not _is_terminal_heading(text, m):
            continue
        if m.start("header") >= ref_min_pos:
            raw_events.append(_Heading(m.start(), "references", m.group("header")))

    for m in _INLINE_REFERENCES_SECTION_RE.finditer(text):
        if m.start() >= inline_ref_min_pos:
            raw_events.append(_Heading(m.start(), "references", m.group(0)))
    return raw_events


def _admin_headings(text: str) -> list[_Heading]:
    raw_events: list[_Heading] = []
    for m in _AI_HEADING.finditer(text):
        raw_events.append(_Heading(m.start(), "admin", m[0]))
        # A float may interrupt a disclosure in a multi-column PDF.
        caption = re.search(
            r"(?m)^ *(?:#{1,5} +|(?:Table|Fig(?:ure)?\.?) +[A-Z]?\d+[.:] +)", text[m.end():m.end()+1800],
        )
        if caption:
            raw_events.append(_Heading(m.end()+caption.start(), "body", caption[0]))

    for m in _ADMIN_SECTION_RE.finditer(text):
        if not _is_terminal_heading(text, m):
            continue
        raw_events.append(_Heading(m.start(), "admin", m.group("header")))

    for m in _INLINE_ADMIN_SECTION_RE.finditer(text):
        raw_events.append(_Heading(m.start(), "admin", m.group(0)))

    for m in _ADMIN_PROSE.finditer(text):
        raw_events.append(_Heading(m.start(), "admin", m[0]))

    # Role lists can outlive their headings when columns have been interleaved.
    for m in _CREDIT.finditer(text):
        start = text.rfind("\n", 0, m.start()) + 1
        sentence = text.rfind(". ", start, m.start())
        if sentence >= 0:
            start = sentence + 2
        raw_events.append(_Heading(start, "admin", m[0]))
    return raw_events


def _appendix_headings(text: str, raw_events: list[_Heading]) -> bool:
    """Add anchored headings and report whether we skipped a wrapped prose match."""
    ref_min_pos = int(0.20 * len(text))
    bare_lettered_events: list[_Heading] = []
    guard_triggered = False
    for m in _TECHNICAL_APPENDIX_HEADER_RE.finditer(text):
        hdr = m.group("header")
        if _is_wrapped_appendix_prose_match(text, m):
            guard_triggered = True
            continue
        if not _is_terminal_heading(text, m):
            continue
        if m.start() >= ref_min_pos:
            if _is_non_technical_header(hdr):
                raw_events.append(_Heading(m.start(), "admin", hdr))
            elif re.match(
                r"(?i)^(?:appendix|(?:electronic\s+)?supplementary\b|online\s+(?:resource|supplement)\b|eMethods|eAppendix|eResults|eTable|eFigure)\b",
                hdr.strip(),
            ):
                raw_events.append(_Heading(m.start(), "appendix", hdr))
            else:
                bare_lettered_events.append(_Heading(m.start(), "appendix", hdr))

    # Also catch bare spaced "A P P E N D I X" via _TERMINAL_SECTION_RE if missed above
    for m in _TERMINAL_SECTION_RE.finditer(text):
        hdr = m.group("header")
        if _is_wrapped_appendix_prose_match(text, m):
            guard_triggered = True
            continue
        if not _is_terminal_heading(text, m):
            continue
        if m.start("header") >= ref_min_pos and re.match(r"(?i)a *p *p *e *n *d *i *x", hdr):
            raw_events.append(_Heading(m.start(), "appendix", hdr))

    # Loose figure/table plates may follow the bibliography in author proofs.
    if ref_starts := [ev.start for ev in raw_events if ev.kind == "references"]:
        plates = re.compile(r"(?m)^(?:Fig(?:ure)?\.?|Table) +[A-Z]?\d+[.:]? {2,}(?=[A-Z])")
        for m in plates.finditer(text, min(ref_starts)):
            raw_events.append(_Heading(m.start(), "appendix", m[0]))

    # Bare lettered headings (e.g., "A. Experimental Setup") BEFORE References / explicit Appendix are IEEE/ACM
    # main-body subsections; only accept them AFTER at least one references/explicit-appendix anchor.
    ref_or_app_anchors = [ev.start for ev in raw_events if ev.kind in ("references", "appendix")]
    if ref_or_app_anchors and bare_lettered_events:
        earliest_anchor = min(ref_or_app_anchors)
        raw_events.extend(ev for ev in bare_lettered_events if ev.start > earliest_anchor)
    return guard_triggered


def _ordered_headings(text: str, raw_events: list[_Heading]) -> list[_Heading]:
    """For coincident headings retain the first match at the highest priority."""
    # Add substantive body headings so an earlier ADMIN_BLOCK (e.g. "Ethics approval" inside Methods)
    # terminates cleanly when Results / Discussion / Conclusions / Data Availability begins!
    for pat in (_SUBSTANTIVE_SECTION_RE, _NUMBERED_SUBSTANTIVE_SECTION_RE, _INLINE_SUBSTANTIVE_SECTION_RE):
        for m in pat.finditer(text):
            if _is_substantive_heading(text, m):
                raw_events.append(_Heading(m.start(), "body", m.group("header")))

    raw_events.sort(key=lambda event: (event.start, _HEADING_PRIORITY[event.kind]))
    unique: dict[int, _Heading] = {}
    for event in raw_events:
        unique.setdefault(event.start, event)
    return list(unique.values())


def split_body_and_technical_appendix(text: str) -> tuple[str, str, dict[str, Any]]:
    """Split manuscript into main body, sanitized-ready technical appendix, and raw references metadata.

    Uses a four-state section state machine (BODY / ADMIN_BLOCK / REFERENCES / TECHNICAL_APPENDIX):
    - ADMIN_BLOCK headings (Funding, Conflicts of Interest, Author Contributions, Ethics approval,
      Consent, Statements and Declarations, AI Statement/Disclosure, Acknowledgments, Article Information)
      are stripped cleanly WITHOUT deleting subsequent substantive sections (Methods, Results, Discussion,
      Conclusions) that appear before References.
    - REFERENCES / Bibliography irreversibly terminates Main Body while optionally recording raw reference
      text in metadata (`references_raw`) for anonymized title-only digest generation.
    - TECHNICAL_APPENDIX captures Appendix, Supplementary Material/Information, Online Resource/Supplement,
      and eMethods/eTable/eFigure sections (preserving IEEE main-body lettered subsections before References).
    """
    text = _normalize_layout(text)
    raw_events = _reference_headings(text) + _admin_headings(text)
    guard_triggered = _appendix_headings(text, raw_events)
    if not raw_events:
        return text.strip(), "", {
            "appendix_available": False,
            "mid_sentence_guard_triggered": guard_triggered,
            "admin_blocks_stripped": 0,
            "references_raw": "",
        }
    headings = _ordered_headings(text, raw_events)
    return _partition_sections(text, headings, guard_triggered)


def _partition_sections(
    text: str, headings: list[_Heading], guard_triggered: bool,
) -> tuple[str, str, dict[str, Any]]:
    """Coalesce adjacent body spans without inserting breaks at every subheading."""
    body_spans: list[tuple[int, int]] = []
    appendix_chunks: list[str] = []
    references_chunks: list[str] = []
    admin_blocks_stripped = 0

    def _append_body_span(s: int, e: int) -> None:
        if e <= s:
            return
        if body_spans and body_spans[-1][1] == s:
            body_spans[-1] = (body_spans[-1][0], e)
        else:
            body_spans.append((s, e))

    first_pos = headings[0].start
    if first_pos > 0:
        _append_body_span(0, first_pos)

    state = "body"
    seen_references = False
    seen_appendix = False

    for idx, (start, kind, label) in enumerate(headings):
        seg_end = headings[idx + 1].start if idx + 1 < len(headings) else len(text)

        if kind == "references":
            state = "references"
            seen_references = True
        elif kind == "appendix":
            state = "appendix"
            seen_appendix = True
        elif kind == "admin":
            state = "admin"
            admin_blocks_stripped += 1
        elif kind == "body":
            # A column can place a reproducibility section after References.
            # Rescue only that bounded segment; never reopen the main body to citations.
            if seen_references and state == "admin" and re.match(
                r"(?i)^(?:(?:data(?: +(?:and|&) +code)?|code) +availability|availability +of +data)", label
            ):
                # The next column may immediately continue the existing bibliography.
                continuation = _BIBLIOGRAPHIC_AUTHOR.search(text, start, seg_end)
                _append_body_span(start, continuation.start() if continuation else seg_end)
                if continuation:
                    references_chunks.append(text[continuation.start():seg_end].strip())
                state = "references"
                continue
            if not seen_references:
                state = "appendix" if seen_appendix else "body"

        if state == "body":
            _append_body_span(start, seg_end)
        elif state == "appendix":
            seg = text[start:seg_end].strip()
            if seg:
                appendix_chunks.append(seg)
        elif state == "references":
            seg = text[start:seg_end].strip()
            if seg:
                references_chunks.append(seg)

    body_chunks = [text[s:e].strip() for s, e in body_spans if text[s:e].strip()]
    main_body = "\n\n".join(body_chunks).strip()
    tech_app = "\n\n".join(appendix_chunks).strip()
    refs_raw = "\n\n".join(references_chunks).strip()
    return main_body, tech_app, {
        "appendix_available": bool(tech_app),
        "mid_sentence_guard_triggered": guard_triggered,
        "admin_blocks_stripped": admin_blocks_stripped,
        "references_raw": refs_raw,
    }


def extract_reference_entries(refs_raw: str, *, max_entries: int = 40) -> list[str]:
    """Extract raw reference entries from a References/Bibliography block."""
    if not refs_raw or not refs_raw.strip():
        return []
    # Strip leading "References" / "Bibliography" heading line
    lines = refs_raw.splitlines()
    if lines and _REFERENCES_SECTION_RE.match(lines[0]):
        body = "\n".join(lines[1:]).strip()
    else:
        body = refs_raw.strip()
    if not body:
        return []

    parts = [p.strip() for p in _REF_ENTRY_SPLIT_RE.split(body) if p.strip()]
    if len(parts) <= 1:
        parts = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    entries: list[str] = []
    for part in parts:
        flat = re.sub(r"\s+", " ", part).strip()
        if len(flat) >= 25:
            entries.append(flat)
        if len(entries) >= max_entries * 2:
            break
    return entries


def _reference_title(entry: str) -> str:
    """Extract a candidate from author-year, quoted or numbered citations."""
    # Remove leading citation index
    s = re.sub(r"^\s*(?:\[\d{1,3}\]|\d{1,3}\.)\s+", "", entry)
    s = _REF_TRAILING_JOURNAL_RE.sub("", s).strip()
    if not s:
        return ""

    title_cand = ""
    m_yr = _REF_YEAR_PAREN_RE.search(s)
    if m_yr:
        after_yr = s[m_yr.end() :].strip()
        # Take up to the next sentence-ending period (ignoring abbreviations)
        segs = re.split(r"(?<=[a-z0-9\)])\.\s+(?=[A-Z])", after_yr, maxsplit=1)
        title_cand = segs[0].strip(" .\"'")
    else:
        # Vancouver / ICMJE / IEEE style: "Authors. Title of article. Journal..."
        # Find first sentence break after author list (or quoted title)
        m_q = re.search(r"[\"“]([^\"”]{20,240})[\"”]", s)
        if m_q:
            title_cand = m_q.group(1).strip(" .")
        else:
            segs = re.split(r"(?<!\bet al)(?<!\bSt)(?<!\bDr)\.\s+(?=[A-Z])", s)
            if len(segs) >= 2:
                # Skip author block (usually segment 0); pick the first substantive title-like segment
                for seg in segs[1:3]:
                    cand = seg.strip(" .")
                    if 20 <= len(cand) <= 240 and len(cand.split()) >= 4:
                        title_cand = cand
                        break
    return title_cand


def build_blind_reference_digest(
    refs_raw: str,
    *,
    known_authors: list[str] | None = None,
    title_to_scrub: str | None = None,
    max_entries: int = 40,
    max_chars: int = 4500,
) -> tuple[str, int]:
    """Build a strictly anonymized title-only reference digest (`[C01] <title>`) with zero leaks.

    Strips author lists, journal names, volumes, pages, DOIs, URLs, and years, then verifies
    every entry with `audit_blinding()` before inclusion.
    """
    raw_entries = extract_reference_entries(refs_raw, max_entries=max_entries)
    if not raw_entries:
        return "", 0

    digest_lines: list[str] = []
    total_chars = 0
    for entry in raw_entries:
        title_cand = _reference_title(entry)
        if re.search(r"(?i)\b(?:publisher:|preprint|[a-z]+rxiv|arxiv|journal of|university|"
                     r"press|publishing group|thesis)\b|\b(?:19|20)\d{2}[a-z]?\s*[;:,]|"
                     r"^(?:[A-Z][a-z]+, |[A-Z]\. )|10\.\d{4,9}/", title_cand):
            continue
        if re.search(r"^[A-Z]\.[;,]|[A-Z]\.;|\b[A-Z][\w-]+, [A-Z]\.|\(\d{4}\)$|"
                     r"\b\d+\(\d+\),|^[A-Z][a-z]+ [A-Z]{1,3},|\b(?:Press|Publishers|Publisher|Editorial)\b", title_cand):
            continue
        if re.search(r"(?i)\b(?:publications (?:ltd|inc)|published online|published by|plos|wiley|springer|elsevier|sage publications|jama)\b", title_cand):
            continue
        if (re.match(r"^(?:[A-Z][\w’-]+ +){1,3}[A-Z][\w’-]+, (?:[A-Z][\w’-]+ +){1,3}[A-Z][\w’-]+(?:,|$)", title_cand)
                or re.search(r", (?:19|20)\d{2}(?:\.|$)|, eds?\.\)|\bedited by\b", title_cand, re.I)):
            continue
        if not title_cand or len(title_cand) < 20 or len(title_cand) > 240:
            continue
        if len(title_cand.split()) < 4:
            continue
        # Reject segments that still look like author-initial lists or bibliographic tails
        if re.search(r"(?i)\bet\s+al\.?\b|@|\bvol\.?\s*\d|\bpp?\.?\s*\d", title_cand):
            continue
        if len(re.findall(r"\b[A-Z]{1,2},", title_cand)) >= 2:
            continue

        clean_title = _sanitize_text_block(
            title_cand, known_authors=known_authors, title_to_scrub=title_to_scrub
        )
        clean_title = re.sub(r"\s+", " ", clean_title).strip(" .;-")
        if len(clean_title) < 20 or len(clean_title.split()) < 4:
            continue
        if "[VENUE]" in clean_title or "[AUTHOR]" in clean_title or "[ANONYMIZED_URL]" in clean_title:
            continue
        passed, _ = audit_blinding(
            clean_title, known_authors=known_authors, forbidden_title=title_to_scrub
        )
        if not passed:
            continue

        line = f"[C{len(digest_lines) + 1:02d}] {clean_title}"
        if total_chars + len(line) + 1 > max_chars:
            break
        digest_lines.append(line)
        total_chars += len(line) + 1
        if len(digest_lines) >= max_entries:
            break

    return "\n".join(digest_lines), len(raw_entries)


def _extract_section_headings(text: str) -> list[str]:
    """Extract clean section heading titles inside a text slice for honest truncation reporting."""
    found: list[str] = []
    seen: set[str] = set()
    for pat in (_SUBSTANTIVE_SECTION_RE, _NUMBERED_SUBSTANTIVE_SECTION_RE):
        for m in pat.finditer(text):
            if _is_substantive_heading(text, m):
                h = re.sub(r"\s+", " ", m.group(0)).strip(" #*:")
                key = h.lower()
                if h and key not in seen:
                    seen.add(key)
                    found.append(h)
    return found


def _truncate_body_head_tail(
    clean_text: str,
    budget: int,
    *,
    head_ratio: float = 0.80,
) -> tuple[str, bool, int, list[str]]:
    """Uniform head+tail truncation enforcing exact `len(out) <= budget` and reporting true kept chars.

    Returns:
        `(truncated_text, was_truncated, actual_body_chars_kept, omitted_section_headings)`
    """
    budget = max(0, int(budget))
    if len(clean_text) <= budget:
        return clean_text, False, len(clean_text), []
    omission_marker = (
        "\n\n[... middle section omitted due to uniform cohort character budget; "
        "record omitted material as unobservable rather than nonexistent ...]\n\n"
    )
    if budget <= len(omission_marker) + 40:
        trimmed = clean_text[:budget].rstrip()
        return trimmed, True, len(trimmed), _extract_section_headings(clean_text[len(trimmed) :])

    avail = budget - len(omission_marker)
    head_budget = max(1, int(head_ratio * avail))
    tail_budget = max(0, avail - head_budget)

    head_raw = clean_text[:head_budget]
    last_para = head_raw.rfind("\n\n")
    last_sent = head_raw.rfind(". ")
    if last_para > int(0.80 * head_budget):
        head_part = head_raw[:last_para].strip()
    elif last_sent > int(0.80 * head_budget):
        head_part = head_raw[: last_sent + 1].strip()
    else:
        head_part = head_raw.strip()

    tail_raw = clean_text[-tail_budget:] if tail_budget > 0 else ""
    first_para = tail_raw.find("\n\n")
    if 0 < first_para < int(0.25 * max(tail_budget, 1)):
        tail_part = tail_raw[first_para + 2 :].strip()
    else:
        tail_part = tail_raw.strip()

    omitted_slice = clean_text[len(head_part) : len(clean_text) - len(tail_part)] if tail_part else clean_text[len(head_part) :]
    omitted_sections = _extract_section_headings(omitted_slice)

    combined = f"{head_part}{omission_marker}{tail_part}".strip() if tail_part else f"{head_part}{omission_marker}".strip()
    # Hard invariant: never exceed `budget`
    if len(combined) > budget:
        overflow = len(combined) - budget
        if len(tail_part) > overflow + 20:
            tail_part = tail_part[overflow:].lstrip()
        else:
            head_part = head_part[: max(0, len(head_part) - overflow)].rstrip()
        combined = f"{head_part}{omission_marker}{tail_part}".strip() if tail_part else f"{head_part}{omission_marker}".strip()
        if len(combined) > budget:
            combined = combined[:budget].rstrip()
    kept_chars = len(head_part) + len(tail_part)
    return combined, True, kept_chars, omitted_sections
