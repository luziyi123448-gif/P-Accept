"""Regression tests for symmetric biomedical-journal and draft-fingerprint blinding."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

from p_accept.blind import (
    RawPaper,
    _truncate_body_head_tail,
    audit_blinding,
    blind_paper,
    compute_equalized_cohort_budget,
    detect_pending_human_audit_gates,
    render_blind_evidence_montages,
    render_blind_page_montages,
)


def test_strips_draft_placeholders_proof_stamps_and_ai_writing_disclosures():
    raw = RawPaper(
        paper_id="cand_1",
        title="Example Study on Regulatory Thresholds",
        raw_text=(
            "PRE-SUBMISSION AUTHOR PROOF PREVIEW (NOT YET PUBLISHED)\n"
            "Example Study on Regulatory Thresholds\n"
            "Abstract\n"
            "We quantify multi-arm threshold distortion across 140 synthetic trials.\n\n"
            "1. Introduction\n"
            "Non-serious adverse events use a 5% threshold. OpenAI Codex (GPT-5 family, including GPT-5.2 workers) "
            "assisted with code, recomputation, and drafting throughout this manuscript. "
            "Google Gemini (2025) assessed figure legibility and labeling. "
            "However, our NLP baseline evaluates GPT-4 and Llama-3 on discharge summaries.\n\n"
            "2. Methods\n"
            "Approval latency combines pre-submission sponsor time and agency review time.\n\n"
            "Statements and Declarations (Complete Prior to Submission)\n"
            "Funding. [AUTHOR_FILL: Confirm study funding before submission.]\n"
            "Competing interests. [TBD]\n"
        ),
    )
    bp = blind_paper(raw, "Paper_01", max_body_chars=20000, strict=True)
    text = bp.blind_text
    assert bp.audit_passed, bp.audit_findings
    assert "PRE-SUBMISSION" not in text
    assert "AUTHOR_FILL" not in text
    assert "Statements and Declarations" not in text
    assert "OpenAI Codex" not in text
    assert "Google Gemini" not in text
    # Must preserve legitimate experimental mentions of LLMs & regulatory prose
    assert "GPT-4 and Llama-3" in text
    assert "pre-submission sponsor time" in text


def test_strips_biomedical_publisher_stamps_and_terminal_admin_blocks():
    raw = RawPaper(
        paper_id="peer_1",
        title="Risk of Recall Among Medical Devices",
        raw_text=(
            "Risk of Recall Among Medical Devices\n"
            "Abstract\n"
            "We evaluated regulatory recall risk across 1,000 devices.\n"
            "JAMA Network Open. 2024;7(10):e2400001.\n"
            "Open Access. This is an open access article distributed under the terms of the CC-BY License.\n"
            "Author affiliations and article information are listed at the end of this article.\n\n"
            "1. Introduction\n"
            "Medical device recalls affect patient safety.\n"
            "10970134, 0, Downloaded from https://onlinelibrary.wiley.com/doi/10.1002/example.123 by Test Univ, Wiley Online Library on [05/11/2025].\n"
            "Downloaded from academic.oup.com/bioinformatics/article/40/7/example447/7714000 by Library user on 24 Dec 2025.\n"
            "ORCID: 0000-0002-1234-5678\n\n"
            "2. Results\n"
            "Software recalls accounted for 16.0% of events.\n\n"
            "ARTICLE INFORMATION\n"
            "Accepted for Publication: August 1, 2024.\n"
            "Conflict of Interest Disclosures: Dr Carter reported equity interest in MedSoft Corp.\n"
        ),
    )
    bp = blind_paper(raw, "Paper_02", max_body_chars=20000, strict=True)
    text = bp.blind_text
    assert bp.audit_passed, bp.audit_findings
    assert "JAMA Network Open" not in text
    assert "Wiley Online Library" not in text
    assert "academic.oup.com" not in text
    assert "Downloaded from" not in text
    assert "ARTICLE INFORMATION" not in text
    assert "Dr Carter" not in text
    assert "0000-0002-1234-5678" not in text
    assert "Software recalls accounted for 16.0% of events." in text


def test_strips_inline_springer_coi_and_frontmatter_declarations():
    raw = RawPaper(
        paper_id="peer_2",
        title="Framework for Case Identification",
        raw_text=(
            "Abstract\n"
            "CC-BY 4.0 International license\n"
            "It is made available under a\n"
            "Running title: Case Identification\n"
            "Authors: Example, A.1, Sample, B.1\n"
            "Affiliations:\n"
            "1Northfield Safety Center, Northfield, Country\n\n"
            "Statements and Declarations\n\n"
            "Funding\n\n"
            "No funding was received for conducting this study.\n\n"
            "The proposed framework separates case identification from retrieval by adjudicating relevance across exposure, event, relationship, and context for pharmacovigilance analyses.\n\n"
            "1. Introduction\n"
            "Adverse event reporting systems collect case reports for signal detection across populations.\n\n"
            "2. Results\n"
            "Inter-annotator agreement was substantial across all 210 annotated reports.\n\n"
            "Conflicts of interest/competing interest Alex Morgan and Taylor Chen declare no conflict.\n"
        ),
    )
    bp = blind_paper(raw, "Paper_03", max_body_chars=20000, strict=True)
    text = bp.blind_text
    assert bp.audit_passed, bp.audit_findings
    assert "Example, A." not in text
    assert "Northfield Safety Center" not in text
    assert "Statements and Declarations" not in text
    assert "Alex Morgan" not in text
    assert "Inter-annotator agreement was substantial" in text
    passed, findings = audit_blinding(text)
    assert passed, findings


def test_surgical_blinding_preserves_five_scientific_prose_regression_cases():
    """Verify five false-positive over-redaction cases are preserved intact."""
    raw = RawPaper(
        paper_id="fp_guard_1",
        title="Genomic and Clinical Evaluation of Protein Targets",
        raw_text=(
            "Abstract\n"
            "We evaluated gene expression and automated clinical adjudication across cohorts.\n\n"
            "1. Introduction\n"
            "RNA counts were downloaded from GEO and 173 controls were excluded.\n"
            "We excluded a medRxiv preprint for duplicated controls.\n"
            "GPT-4 assisted with adjudication in 26 discordant cases.\n"
            "Transcript quantification measured [TBD2 expression] across 14 tissues.\n"
            "Proteins 20261 and 20262 were enriched in responsive tumors.\n"
            "Data freeze 15 October 2025 defined the primary follow-up cutoff.\n"
            "Unclosed bracket note [TBD: check sensitivity\n"
            "Line A of substantive results must survive.\n"
            "Line B of substantive results must survive.\n"
            "Line C of substantive results must survive.\n"
            "Line D of substantive results must survive.\n\n"
            "2. Results\n"
            "Hazard ratio was 0.70 (95% CI 0.58-0.84) with zero missing follow-up.\n"
        ),
    )
    bp = blind_paper(raw, "Paper_04", max_body_chars=20000, strict=True)
    text = bp.blind_text
    assert bp.audit_passed, bp.audit_findings
    assert "RNA counts were downloaded from GEO and 173 controls were excluded." in text
    assert "We excluded a medRxiv preprint for duplicated controls." in text
    assert "GPT-4 assisted with adjudication in 26 discordant cases." in text
    assert "[TBD2 expression]" in text
    assert "Proteins 20261 and 20262 were enriched in responsive tumors." in text
    assert "Data freeze 15 October 2025" in text
    assert "Line D of substantive results must survive." in text
    assert "Hazard ratio was 0.70" in text


def test_admin_sections_in_methods_never_delete_subsequent_results():
    """Ethics approval / Use of AI inside Methods must not delete Results, while AI Statement is dropped."""
    raw = RawPaper(
        paper_id="sec_order_1",
        title="Clinical Safety Study with Mid-Methods Ethics Heading",
        raw_text=(
            "Abstract\n"
            "We evaluated adverse event reporting completeness across 140 trials.\n\n"
            "1. Introduction\n"
            + ("Background context on pharmacovigilance reporting. " * 25)
            + "\n\n2. Methods\n"
            "We extracted non-serious adverse event tables from public trial registries.\n\n"
            "Use of Artificial Intelligence in Clinical Screening\n"
            "We benchmarked an LLM classifier for adverse event term normalization.\n\n"
            "Ethics approval\n"
            "This study used publicly available de-identified aggregate data and was exempt from IRB review.\n\n"
            "3. Results\n"
            "Across 140 multi-arm trials, 31.2% exhibited arm-asymmetric >5% threshold dropout.\n\n"
            "4. Discussion\n"
            "Regulatory 5% thresholds distort comparative safety risk differences.\n\n"
            "AI Statement\n"
            "ChatGPT was used solely for language editing of the manuscript.\n\n"
            "## references\n"
            "1. Smith J, Doe A. Reporting thresholds in clinical trial registries. Example J. 2024;47:100-112.\n"
            "2. Lee K. Systematic review bias from selective adverse event reporting. Example Med. 2023;381:e074123.\n\n"
            "Online Resource 1: Sensitivity Analyses\n"
            "Table S1 confirms identical distortion under 1% and 2% reporting cutoffs.\n"
        ),
    )
    bp = blind_paper(
        raw,
        "Paper_05",
        max_body_chars=30000,
        strict=True,
        preserve_technical_appendix=True,
        evidence_profile="journal-full",
    )
    text = bp.blind_text
    assert bp.audit_passed, bp.audit_findings
    # Mid-Methods Ethics approval dropped, but substantive Methods AI & Results & Discussion preserved!
    assert "exempt from IRB review" not in text
    assert "Use of Artificial Intelligence in Clinical Screening" in text
    assert "31.2% exhibited arm-asymmetric >5% threshold dropout" in text
    assert "Regulatory 5% thresholds distort comparative safety" in text
    # AI Statement dropped (NOT classified as technical appendix!)
    assert "ChatGPT was used solely" not in text
    # Lowercase markdown `## references` stripped from main body, Online Resource recovered into Technical Appendix!
    assert "## Technical Appendix" in text
    assert "Online Resource 1: Sensitivity Analyses" in text
    assert "Table S1 confirms identical distortion" in text
    # Anonymized title-only reference digest included with zero author/venue leaks
    assert "## Anonymized Reference Topics (Titles Only)" in text
    assert "[C01] Reporting thresholds in clinical trial registries" in text
    assert "Smith J" not in text
    assert bp.visibility["reference_digest_included"] is True
    assert bp.visibility["admin_blocks_stripped"] >= 2


def test_structured_abstract_research_letter_and_remaining_biomedical_leaks():
    """Preserve short structured abstracts, strip Research Letter author bylines, and strip bare DOIs/dates."""
    structured = RawPaper(
        paper_id="struct_abs",
        title="Trial Threshold Effects",
        raw_text=(
            "Abstract\n"
            "Authors: Jane Doe, MD, PhD; John Smith, MPH\n"
            "Statements and Declarations\n"
            "Funding\nNo funding received.\n\n"
            "Objective: Quantify reporting bias.\n"
            "Results: HR 0.70 (95% CI 0.55-0.88).\n"
            "Conclusions: Thresholds bias safety estimates.\n\n"
            "1. Introduction\n"
            "Bioinformatics, 2025, 41, btaf123\n"
            "Accepted 22 December 2025\n"
            "Accessed 22 December 2025\n"
            "Bare DOI 10.1001/example.2024.1234 and 10.1007/s00000-025-01555-3.\n"
            "Main analytical findings remain stable across all subgroups.\n"
        ),
    )
    bp = blind_paper(structured, "Paper_06", max_body_chars=20000, strict=True)
    text = bp.blind_text
    assert bp.audit_passed, bp.audit_findings
    assert "Objective: Quantify reporting bias." in text
    assert "Results: HR 0.70 (95% CI 0.55-0.88)." in text
    assert "Jane Doe" not in text
    assert "btaf123" not in text
    assert "Accepted 22 December 2025" not in text
    assert "Accessed 22 December 2025" not in text
    assert "10.1001/example.2024.1234" not in text
    assert "10.1007/s00000-025-01555-3" not in text
    assert "Main analytical findings remain stable" in text

    letter = RawPaper(
        paper_id="rl_1",
        title="Postmarket Device Recalls",
        raw_text=(
            "Postmarket Device Recalls\n"
            "Alice Johnson, MD, PhD; Robert Chen, MPH\n"
            "Department of Medicine, Harbor Medical School\n"
            "To the Editor:\n"
            "We evaluated 510(k) device recalls across 12 years and found higher software risk.\n\n"
            "Methods\n"
            "All Class I and Class II regulatory recall notices were linked to premarket submissions.\n"
        ),
    )
    bp_rl = blind_paper(letter, "Paper_07", max_body_chars=20000, strict=True)
    assert bp_rl.audit_passed, bp_rl.audit_findings
    assert "Alice Johnson" not in bp_rl.blind_text
    assert "Robert Chen" not in bp_rl.blind_text
    assert "Harbor Medical School" not in bp_rl.blind_text
    assert "510(k) device recalls" in bp_rl.blind_text


def test_truncation_accounting_and_journal_full_budget():
    """Verify exact budget ceiling, honest kept_chars, omitted_sections, and journal-full cohort budget."""
    body = (
        "1. Introduction\n" + ("Intro prose sentence. " * 40) + "\n\n"
        "3. Results\n" + ("Critical results table sentence. " * 60) + "\n\n"
        "4. Discussion\n" + ("Discussion conclusion sentence. " * 40)
    )
    out, trunc, kept, omitted = _truncate_body_head_tail(body, 400)
    assert trunc is True
    assert len(out) <= 400
    assert kept <= 400
    assert len(omitted) >= 1

    # When appendix is available but budget leaves <400 chars, appendix_truncated must be True
    raw_with_app = RawPaper(
        paper_id="app_trunc",
        title="Full Main Body Plus Appendix",
        raw_text=(
            "Abstract\nShort abstract.\n\n"
            "1. Introduction\n" + ("A" * 1800) + "\n\n"
            "References\n1. A. B. Title. 2024.\n\n"
            "Appendix A: Extended Proofs\n" + ("B" * 1500)
        ),
    )
    bp = blind_paper(raw_with_app, "Paper_08", max_body_chars=2000, strict=True, preserve_technical_appendix=True)
    assert bp.visibility["appendix_available"] is True
    assert bp.visibility["appendix_included"] is False
    assert bp.visibility["appendix_truncated"] is True
    assert bp.visibility["body_chars_kept"] == bp.visibility["body_chars_raw"]

    # journal-full preserves full 70k ceiling even when peers are shorter
    short_refs = [
        RawPaper(paper_id=f"R{i}", title=f"Ref {i}", raw_text="Abstract\nShort.\n\n1. Introduction\n" + ("word " * 4000))
        for i in range(6)
    ]
    def_chars, _ = compute_equalized_cohort_budget(short_refs, max_body_chars=70000, preserve_technical_appendix=True, evidence_profile="default")
    jf_chars, _ = compute_equalized_cohort_budget(short_refs, max_body_chars=70000, preserve_technical_appendix=True, evidence_profile="journal-full")
    assert def_chars < 40000
    assert jf_chars == 70000


def test_two_column_right_references_preserves_left_column_and_figures_mode(tmp_path: Path):
    """Right-column References must not erase left-column Discussion; figures mode crops only figures."""
    pdf_path = tmp_path / "twocol_evidence.pdf"
    doc = pymupdf.open()
    p0 = doc.new_page(width=600, height=800)
    p0.insert_text((60, 80), "My Paper Title\nAuthor Name — Secret University", fontsize=14)

    # Page 1: two-column layout with dark Discussion box on bottom-left and References on right column
    p1 = doc.new_page(width=600, height=800)
    for y in (120, 260):
        p1.insert_textbox(pymupdf.Rect(50, y, 270, y + 120), "Left column substantive prose discussing methods and findings. " * 6, fontsize=9)
        p1.insert_textbox(pymupdf.Rect(330, y, 550, y + 120), "Right column substantive prose discussing results and intervals. " * 6, fontsize=9)
    # Dark figure + caption on left column below y=450
    p1.draw_rect(pymupdf.Rect(70, 440, 250, 620), fill=(0.1, 0.1, 0.1))
    p1.insert_text((70, 640), "Figure 2: Survival curve.", fontsize=10)
    # References in right column starting at y=420 with dark block below it
    p1.insert_text((335, 420), "References", fontsize=12)
    p1.draw_rect(pymupdf.Rect(335, 450, 540, 680), fill=(0.1, 0.1, 0.1))

    doc.save(str(pdf_path))
    doc.close()

    # 1) pages mode preserves left-column dark figure while masking right-column References!
    page_m = render_blind_page_montages(pdf_path, tmp_path / "m_pages", max_montages=1, dpi=110)
    assert len(page_m) == 1
    arr = np.asarray(Image.open(page_m[0]).convert("L"))
    h, w = arr.shape
    left_fig = arr[int(0.58 * h) : int(0.75 * h), int(0.15 * w) : int(0.38 * w)]
    right_ref = arr[int(0.58 * h) : int(0.80 * h), int(0.58 * w) : int(0.88 * w)]
    assert float(left_fig.mean()) < 100.0
    assert float(right_ref.mean()) > 245.0

    # 2) figures mode extracts ONLY Figure 2 crop cleanly!
    fig_m = render_blind_evidence_montages(pdf_path, tmp_path / "m_figs", max_montages=1, dpi=120)
    assert len(fig_m) == 1
    f_arr = np.asarray(Image.open(fig_m[0]).convert("L"))
    assert float(f_arr.mean()) < 220.0  # contains the dark figure crop


def test_strips_multiline_ai_disclosures_underscored_tbd_springer_contrib_and_wrapped_urls():
    """Catch PDF line-wrapped AI disclosures, [TBD_*], en-space Author Contributions, CC boilerplate, and broken http://."""
    raw = RawPaper(
        paper_id="multiline_leaks",
        title="Multi-Arm Adverse Event Threshold Study",
        raw_text=(
            "Abstract\n"
            "We evaluated non-serious adverse event thresholds across clinical trials.\n\n"
            "1. Introduction\n"
            + ("Background prose on pharmacovigilance reporting standards. " * 20)
            + "\n\n2.8 Methods and Governance\n"
            "Solo verification remains pending (0/30 completed). ChatGPT and Claude\n"
            "assisted with data cleaning, statistical code,\n"
            "auditing, and manuscript preparation; details appear under State\n"
            "ments and Declarations.\n"
            "In contrast, our benchmark compares GPT-4-Turbo against Llama-3 on 144 test notes.\n"
            "Transcript quantification measured [TBD2 expression] across 14 tissues.\n\n"
            "2.9 AI assistance and verification\n"
            "ChatGPT (2025) assisted with coding, sensitivity analyses, plotting,\n"
            "manuscript drafting and editing. Google Gemini (2025) assisted with\n"
            "methodological and visual review.\n\n"
            "2.10 Resource Identification (RRID)\n"
            "Public registries were indexed under RRID:SCR_000001.\n\n"
            "3. Results\n"
            "Across 140 trials, 12.40% exceeded the cutoff via an auxiliary arm.\n"
            "Implementation Guidance; see http://\n\nwww.example-registry.org/doc.pdf and https://\u200bexample-\u200bguide\u200bline.\u200b\norg/.\n\n"
            "Author Contributions (CRediT): [TBD_CREDIT_CONTRIBUTIONS] (Human authors retain full responsibility.)\n\n"
            "Ethics Approval: Not applicable; public aggregate registry data only.\n\n"
            "Data & Code Availability: Offline scripts archived at [TBD_GITHUB_AND_ZENODO_DOI] (preprint: [TBD_MEDRXIV_DOI]).\n\n"
            "4.4 Limitations\n"
            "The cohort excludes trials without a concurrent placebo arm.\n\n"
            "Author Contributions\u2002 AA, BB, CC, and DD conceptualized and designed the study.\n\n"
            "Disclaimer\u2002 Any opinions expressed do not reflect institutional views.\n\n"
            "Open Access\u2002 This article is licensed under a Creative Commons\n"
            "Attribution-NonCommercial 4.0 International License, which permits\n"
            "non-commercial use and reproduction. To view a copy of this licence, visit http://creativecommons.org/licenses/by-nc/4.0/.\n\n"
            "References\n"
            "1. Doe J. Reporting thresholds in clinical trials. Example J. 2025;48:1-10.\n"
        ),
    )
    bp = blind_paper(raw, "Paper_09", max_body_chars=30000, strict=True, evidence_profile="journal-full")
    text = bp.blind_text
    assert bp.audit_passed, bp.audit_findings
    assert "ChatGPT and Claude" not in text
    assert "Google Gemini" not in text
    assert "TBD_CREDIT_CONTRIBUTIONS" not in text
    assert "TBD_GITHUB_AND_ZENODO_DOI" not in text
    assert "TBD_MEDRXIV_DOI" not in text
    assert "AA, BB, CC" not in text
    assert "Creative Commons" not in text
    assert "Attribution-NonCommercial" not in text
    assert "http://" not in text
    assert "https://" not in text
    assert "org/." not in text
    # Scientific prose, benchmark LLM, [TBD2 expression], dotless 2.10 RRID, Data & Code Availability, and Limitations MUST survive!
    assert "GPT-4-Turbo against Llama-3" in text
    assert "[TBD2 expression]" in text
    assert "RRID:SCR_000001" in text
    assert "Across 140 trials, 12.40%" in text
    assert "Offline scripts archived at" in text
    assert "The cohort excludes trials without a concurrent placebo arm." in text


def test_detect_pending_human_audit_gates_and_cli_hard_block(tmp_path: Path, capsys):
    """Hard-block drafts with unexecuted 0/N or PENDING_HUMAN_REVIEW gates while allowing clean papers."""
    blocked_samples = [
        "Pending human verification: 0/30 solo audit · solo verification remains pending (0/30 completed).",
        "Independent dual-clinician adjudication remains pending (0/25 completed).",
        "Blinded human adjudication remains pending (0/18 pilot, 0/90 full).",
        "Status: Pre-submission Author Proof Preview (G01–G05 human gates pending). Retrospective associations remain exploratory pending dual human adjudication.",
        "Clinical classifications remain PENDING HUMAN REVIEW.",
        "Dual-blinded human adjudication of withdrawal notes has not yet been completed (Gate G03: PENDING_HUMAN_REVIEW).",
        "Status: CONDITIONAL_REVIEW (4 pending human gates).",
        "Subscription Track · 4 Human Gates OPEN.",
    ]
    for sample in blocked_samples:
        hits = detect_pending_human_audit_gates(sample)
        assert hits, f"Expected hard block on: {sample}"

    clean_samples = [
        "Blank, pending, unknown, and under-investigation labels were unresolved; only the persistent archive DOI remains pending upload prior to journal submission.",
        "Pre-submission author confirmations pending (ORCID, Funding, COI, Ethics, AI editorial scope, repository DOI; A01–A05).",
        "Independent human review of the analyses, code, claims and citations remains pending.",
        "Appending an unshared single-trial leaf edge does not alter residual variance depending on precision.",
        "Historical API bytes were unavailable for 0/120 archived payloads.",
        "All 30/30 blinded solo source-verification records were completed and locked (kappa = 0.89).",
    ]
    for sample in clean_samples:
        hits = detect_pending_human_audit_gates(sample)
        assert not hits, f"Unexpected false block on: {sample} -> {hits}"

    # Verify CLI pre-flight hard block returns exit 2 before peer loading or model calls
    from p_accept.cli import main as cli_main

    cand_md = tmp_path / "draft_pending_audit.md"
    cand_md.write_text(
        "# Draft Study\n\n## Abstract\nSolo verification remains pending (0/30 completed).\n",
        encoding="utf-8",
    )
    rc = cli_main(
        [
            "evaluate",
            "--candidate",
            str(cand_md),
            "--venue",
            "Example Journal",
            "--token-mode",
            "min",
            "--model",
            "host:gemini-4-neon",
            "--refs-dir",
            str(tmp_path),
            "--out",
            str(tmp_path / "out.md"),
        ]
    )
    err = capsys.readouterr().err
    assert rc == 2
    assert "Incomplete candidate draft blocked" in err
    assert "--allow-pending-human-audit" in err
