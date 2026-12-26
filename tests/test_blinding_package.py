"""Compatibility and boundary cases for the modular blinding pipeline."""

from importlib import import_module

import pytest

from p_accept import blind, blinding
from p_accept.blinding import extract, patterns, sanitize, vision


def test_package_and_legacy_exports():
    for name in ("patterns", "extract", "sanitize", "audit", "vision", "core"):
        import_module(f"p_accept.blinding.{name}")
    assert {"RawPaper", "BlindedPaper", "SealedPool", "blind_paper", "blind_pdf_file",
            "create_sealed_pool", "audit_blinding"} <= set(blinding.__all__)
    for name in blinding.__all__:
        assert getattr(blind, name) is getattr(blinding, name)
    assert blind._ABSTRACT_RE is patterns._ABSTRACT_RE
    assert blind._author_pattern is sanitize._author_pattern
    assert blind._extract_page0_blind_figure is vision._extract_page0_blind_figure
    assert blind._strip_preamble_keep_from_abstract is extract._strip_preamble_keep_from_abstract
    assert blind._strip_terminal_sections is extract._strip_terminal_sections
    assert blind._truncate_body_head_tail is extract._truncate_body_head_tail


def test_review_status_is_detected_before_redaction():
    raw = "Awaiting sign-off (Gate R42: PENDING_SOURCE_DATA_REVIEW)."
    assert blind.detect_pending_human_audit_gates(raw)
    assert not blind.audit_blinding(raw)[0]
    assert sanitize._strip_notices(raw) == "Awaiting sign-off ([REDACTED])."
    assert sanitize._strip_notices("Editorial gates OPEN") == ""
    assert not blind.detect_pending_human_audit_gates("Review completed for cohort R42.")


@pytest.mark.parametrize("tool", ["an AI coding assistant", "GitHub Copilot", "Claude", "Gemini"])
def test_assistance_notice_does_not_remove_study_evidence(tool):
    study = f"We evaluated {tool} on 140 code samples."
    raw = f"Plotting code was assisted by {tool}. {study}"
    assert sanitize._strip_notices(raw).strip() == study


@pytest.mark.parametrize("notice", [
    "Total manuscript word count:\n4,200",
    "Word count:\n3221",
    "Draft word count:\n\n212 abstract; 3,210\nmain prose; 3,422 total\n( counts.py )",
])
def test_count_metadata_stops_before_prose(notice):
    body = "1 Introduction\nWord count was measured across 250 manuscripts."
    assert sanitize._strip_notices(f"{notice}\n{body}").strip() == body
    assert not blind.audit_blinding(notice)[0]
