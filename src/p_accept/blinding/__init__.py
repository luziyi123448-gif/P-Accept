"""Public entry points for manuscript blinding and verification."""

from .audit import audit_blinding, verify_and_harden_blind_text, verify_blinding
from .core import (
    BlindedPaper,
    EVIDENCE_PROFILES,
    RawPaper,
    SealedPool,
    VISION_MODES,
    blind_paper,
    blind_pdf_file,
    compute_equalized_cohort_budget,
    create_sealed_pool,
)
from .extract import (
    build_blind_reference_digest,
    count_main_body_pages_from_pages,
    extract_pdf_text_geometry_clean,
    extract_reference_entries,
    split_body_and_technical_appendix,
)
from .patterns import AUDIT_PATTERNS
from .sanitize import detect_pending_human_audit_gates
from .vision import render_blind_evidence_montages, render_blind_page_montages

__all__ = [
    "AUDIT_PATTERNS",
    "BlindedPaper",
    "EVIDENCE_PROFILES",
    "RawPaper",
    "SealedPool",
    "VISION_MODES",
    "audit_blinding",
    "blind_paper",
    "blind_pdf_file",
    "build_blind_reference_digest",
    "compute_equalized_cohort_budget",
    "count_main_body_pages_from_pages",
    "create_sealed_pool",
    "detect_pending_human_audit_gates",
    "extract_pdf_text_geometry_clean",
    "extract_reference_entries",
    "render_blind_evidence_montages",
    "render_blind_page_montages",
    "split_body_and_technical_appendix",
    "verify_and_harden_blind_text",
    "verify_blinding",
]
