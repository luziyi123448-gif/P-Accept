"""Cross-format leakage and preservation checks, including an offline adversarial stub."""
import json

import pymupdf
import pytest

from p_accept import cli
from p_accept.blind import RawPaper, audit_blinding, blind_paper, verify_blinding
from p_accept.evaluators.base import BaseOfflineEvaluator, EvalResponse


def blind(body, **options):
    raw = RawPaper("private", "", "Abstract\nA quantitative comparison.\n\nIntroduction\n" + body)
    return blind_paper(raw, "Paper_01", **options)


@pytest.mark.parametrize("profile", ["default", "journal-full"])
@pytest.mark.parametrize("ext", ["md", "tex", "docx", "qmd"])
def test_proof_wrapper_removed_before_inner_placeholders(ext, profile):
    notice = (
        "Proof preview\nnotice (PRE-SUBMISSION AUTHOR PROOF): Pre-submission layout\n"
        f"simulation from manuscript v12.14 ( draft_v12_14.{ext} ), Tables 1–3, Fig. 1–Fig. 4 "
        "(full-width plate pages). All author placeholders ( [AUTHOR_FILL: first] ) "
        "and audit boundaries are preserved verbatim."
    )
    text = blind(f"Prior finding.\n{notice}\nResults\nSensitivity was 98.6%.", evidence_profile=profile).blind_text
    assert "Prior finding." in text and "Sensitivity was 98.6%." in text
    for leak in ("notice", "Tables 1", "full-width", "verbatim", "()", f".{ext}"):
        assert leak not in text
    for leak in ("Proof preview\nnotice ()", "Pre-submission\nlayout simulation",
                 f"manuscript v12.14 ( draft_v12_14.{ext} )", "All author\nplaceholders"):
        assert not audit_blinding(leak)[0]


@pytest.mark.parametrize("space", ["\xa0", "\u2002", "\u200b", "\u202f", "\ufeff", "\t"])
@pytest.mark.parametrize("heading", [
    "Acknowledgements", "Acknowledgments", "Funding", "Funding Information", "Financial Support",
    "Author Contributions", "Authors’ Contributions", "Competing Interests", "Conflicts of Interest",
    "Statements and Declarations", "Declarations", "Consent to Participate", "Consent to Publish",
    "Publisher’s Note", "Disclaimer", "Rights and Permissions", "Open Access",
])
def test_unicode_headers_resume_content(space, heading):
    block = heading.replace(" ", space) + space + "The authors thank Example University.\nPrivate Person."
    assert not audit_blinding(block)[0]
    text = blind("Analysis of 411 cases.\n" + block +
                 "\nData and Code Availability\nScripts reproduce 89 tables at https://example.org/user."
                 "\nResults\nTable 3 | 0.64 | 128").blind_text
    assert "Example University" not in text and "Private Person" not in text
    assert "Scripts reproduce 89 tables" in text and "Table 3 | 0.64 | 128" in text
    assert "example.org" not in text and "Analysis of 411 cases." in text


@pytest.mark.parametrize("leak", [
    "writing (original draft preparation): AA; writing (review and editing): BB, CC.",
    "Avery Fisher: Methodology; funding acquisition;\nresources.",
    "AB: Conceptualization, methodology, supervision.",
    "Development of the draft with contributions from XX, YY, ZZ, WW.",
    "CRediT authorship contribution statement\nSam Grey: Supervision, Software.",
    "■AUTHOR INFORMATION\nJane Grey, Example Institute.",
    "The conclusions do not necessarily\nreflect the views of West University.",
    "The opinions are not necessarily those of West University.",
    "Authors’ contributions\u2002AB undertook registration of the protocol on MedRxiv.",
])
def test_contributions_and_disclaimers(leak):
    assert not audit_blinding(leak)[0]
    text = blind(f"Earlier estimate was 12.5%.\n{leak}\nDiscussion\nReplication was feasible.").blind_text
    assert "Earlier estimate was 12.5%." in text and "Replication was feasible." in text
    assert all(s not in text for s in ("Fisher", "AA;", "AB:", "XX,", "Grey", "West University", "MedRxiv"))


@pytest.mark.parametrize("name", [
    "Northbay Regional Health District Human Research\nEthics Committee",
    "Ethics Committee of Regional University Hospital", "South Coast Hospital",
    "Institutional Review Board of River University",
])
def test_ethics_keeps_methods(name):
    sentence = f"Ethics approval was granted by the {name}. We sampled 90 controls."
    assert not audit_blinding(sentence)[0]
    text = blind("Methods\n" + sentence).blind_text
    assert "Ethics approval was granted by the [" in text and "We sampled 90 controls." in text
    assert not any(word in text for word in ("Northbay", "Regional", "South Coast", "River University"))


def test_science_is_not_a_fingerprint():
    science = (
        "GPT-4-Turbo and Llama-3 measured drug safety surveillance and drug safety profiles.\n"
        "An open access toolkit supported open-access reviews and a draft version of the checklist.\n"
        "We retained placeholder zeros, CONSORT, ClinicalTrials.gov, FAERS, VigiBase, UK Biobank, GEO and GSE123.\n"
        "We excluded a medRxiv preprint for duplicated controls.\n"
        "Data and Code Availability\nSource tables contain 42 scores."
    )
    assert audit_blinding(science) == (True, [])
    text = blind(science + " See 10.55555/abc and @private_user.").blind_text
    assert science in text
    assert "private_user" not in text and "55555" not in text


@pytest.mark.parametrize("stamp", [
    "OSF Preprint", "SSRN preprint", "bioRxiv preprint", "medRxiv preprint",
    "OpenReview submission 123", "PMLR 211", "LNCS 15432", "IEEE Transactions on Learning",
    "Published by MDPI", "Published by Frontiers", "Published by PLOS",
    "Downloaded from pubs.acs.org/article-pdf/1 by Sample User",
    "Downloaded from journals.sagepub.com/doi/1", "https:\n//example.net/private",
    "DOI: 10.98765/\nrecord", "Manuscript\nv7.5 (sample.tex)",
])
def test_publisher_and_preprint_stamps(stamp):
    assert not audit_blinding(stamp)[0]
    text = blind("Main observation.\n" + stamp + "\nResults\nN=1234").blind_text
    assert "N=1234" in text and "Sample User" not in text


class Reviewer(BaseOfflineEvaluator):
    def __init__(self, *answers):
        self.answers, self.inputs = iter(answers), []

    def complete_json(self, system_prompt, user_prompt, **kwargs):
        assert "STRICT JSON" in system_prompt and "datasets" in system_prompt
        self.inputs.append(user_prompt)
        answer = next(self.answers)
        return EvalResponse("stub", "local", json.dumps(answer), parsed=answer)


def leaks(*spans):
    return {"leaks": [dict(category="identity", verbatim_span=s, reason="byline") for s in spans]}


def test_iterative_exact_redactions_private_provenance_and_guards():
    rev = Reviewer(leaks("Jane Wilson", "Jane Wilson", "unknown person", "Values", "Results",
                         "GPT-4-Turbo", "Table 4", "North School 0.913", "ClinicalTrials.gov",
                         "Main Body", "Data and Code Availability", "common words"),
                   leaks("Delta University"), leaks())
    body = ("Jane Wilson and Delta University\nResults\nTable 4 | North School 0.913\n"
            "GPT-4-Turbo used ClinicalTrials.gov and common words.\nData and Code Availability\nValues")
    assert not blind(body, evaluator=rev).verification and not rev.inputs
    bp = blind(body, evaluator=rev, verify_passes=5)
    assert len(rev.inputs) == 3 and "Jane Wilson" not in rev.inputs[1]
    assert bp.blind_text.count("[REDACTED]") == 2
    assert body[body.index("Results"):] in bp.blind_text
    assert bp.char_count == len(bp.blind_text) and bp.audit_passed
    assert "Jane Wilson" not in json.dumps(bp.visibility)
    for record, original in zip(bp.verification, rev.inputs):
        for entry in record["redactions"]:
            assert original[entry["start"]:entry["end"]] == entry["verbatim_span"]
    assert bp.verification[-1]["reported"] == 0


def test_budget_and_invalid_responses():
    original = "Results\nJane Wilson\nJane Wilson\nTable 1 | Sample Name"
    out, records = verify_blinding(original, evaluator=Reviewer(leaks("Jane Wilson", "Sample Name")), verify_passes=1)
    assert out == original and len(records) == 1
    for data in ({}, {"leaks": "none"}, {"leaks": [{}]}, {"leaks": [], "extra": 1}):
        with pytest.raises(ValueError):
            verify_blinding(original, evaluator=Reviewer(data), verify_passes=1)
    with pytest.raises(ValueError):
        verify_blinding(original, evaluator=None, verify_passes=1)


def test_cli_json_receipt_and_default_no_model(tmp_path, monkeypatch, capsys):
    pdf = tmp_path / "paper.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((60, 130), "Abstract\nA finding.\nIntroduction\nData from West Valley Lab.")
        doc.save(pdf)
    args = ["audit-blinding", "--pdf", str(pdf)]
    monkeypatch.setattr(cli, "_audit_evaluator", lambda _: pytest.fail("unexpected model"))
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out)["passes"] == 0
    monkeypatch.setattr(cli, "_audit_evaluator", lambda _: Reviewer(leaks("West Valley Lab"), leaks()))
    assert cli.main(args + ["--verify-passes", "2", "--model", "stub"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["model_clean"] and receipt["redactions"] == 1
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(args + ["--verify-passes", "-1"])

def test_standalone_methods_and_reproducibility_markers():
    body = ("Methods\nEthics approval was granted by River University Hospital. We recruited 193 patients.\n"
            "Validation: FAERS was the study dataset.\nData and Code Availability\n"
            "Metadata accompany [REPOSITORY_URL_FILL] and [ZENODO_OR_OSF_DOI_REQUIRED].")
    text = blind_paper(RawPaper("private", "", body), "Paper_02").blind_text
    assert "We recruited 193 patients" in text and "River" not in text
    assert "Validation: FAERS was the study dataset." in text
    assert "Metadata accompany" in text and "FILL" not in text and "REQUIRED" not in text
    assert not audit_blinding("AB and CD performed conceptualization, methodology, supervision.")[0]
    assert not audit_blinding("Data and Code Availability\nSee @private_user.")[0]

def test_recovery_of_reproducibility_text_after_column_reordering():
    bp = blind(
        "Findings were consistent. " * 15 +
        "\nReferences\n1. Anonymous A. A title with many words. 2024.\n"
        "Funding\nThe authors received a grant.\nData and Code Availability (Publisher Option C): "
        "Data are available from the corresponding author.\n"
        "Author contributions\nPersonal Name\nAdherence to reporting guidelines  We followed CONSORT.\n"
        "References\n2. Scientific Writer. More evidence is available. 2025.\n",
        evidence_profile="journal-full",
    )
    assert "Data and Code Availability: Data are available from the corresponding author." in bp.blind_text
    assert "Publisher Option" not in bp.blind_text and "Personal Name" not in bp.blind_text


def test_reporting_and_wrapped_repository_paths_are_distinct():
    text = blind(
        "Methods\nWe used a matched cohort.\nAuthor contributions\nAB curated data.\n"
        "Adherence to reporting guidelines\u2002 We followed CONSORT.\n"
        "Code Availability\nSee https://\u200b\n\nuser\u200bname.\u200bgithub.\u200bio/\u200bprivate/\u200b\n"
        "manifest.\u200bhtml and https://example.org/experi \nment/script for documentation."
    ).blind_text
    assert "CONSORT" in text and "for documentation" in text
    assert "manifest" not in text and "private" not in text and "ment/script" not in text

def test_inline_contact_footnotes_and_interleaved_bibliography():
    bp = blind(
        "Methods\nThe cohort included\n\nJane R. Shore\n\njane@example.org\n\n"
        "1\nDepartment of Computing, River University,\nLake City, USA\n\n"
        "83 cases and 156 controls.\n∗Brown and Grey contributed equally\n"
        "Code at https://example.or\n\ng/author/project and results are public.\n"
        "References\n1. Other A. A study of two cohorts. 2020.\n"
        "Funding\nNo support.\nData availability\nTables are archived.\n\n"
        "Brown JD, Grey W, Lee J (2024) Another study of two cohorts. Journal 12:15.",
        evidence_profile="journal-full",
    )
    assert "The cohort included" in bp.blind_text and "83 cases and 156 controls." in bp.blind_text
    assert "Tables are archived." in bp.blind_text and "and results are public." in bp.blind_text
    for marker in ("Shore", "River University", "Brown", "Grey", "author/project"):
        assert marker not in bp.blind_text

def test_correspondence_anchor_is_consumed_with_its_address():
    bp = blind(
        "The first scientific clause,\n\n1University of Lake City, Department of Medicine\n\n"
        "Corresponding author:\nJane Wilson, Medical Institute, Lake City.\n"
        "Email: jane@example.org\n\nand the next clause are intact."
    )
    assert "first scientific clause" in bp.blind_text and "next clause" in bp.blind_text
    assert "Jane Wilson" not in bp.blind_text and "Lake City" not in bp.blind_text
    assert not audit_blinding("Jane Wilson, Private Address.\nEmail: [ANONYMIZED_EMAIL]")[0]


# The examples are synthetic. Each detector must work without a paper ID,
# known author list, title, venue or model-specific vocabulary.
@pytest.mark.parametrize("profile", ["default", "journal-full"])
@pytest.mark.parametrize("leak", [
    "Received in revised form\n27 May 2024", "First published:\nFebruary 7, 2020",
    "Available online\n2 Jun 2021", "Accepted:\nJuly 9,\n2022",
    "Revised 9 September 2025", "Published online: March 19, 2024",
    "August 7, 2021\nOctober 14, 2021", "2 Jan 2021\n23 Mar 2021\n8 Apr 2021\n5 May 2021",
    "■ASSOCIATED CONTENT", "sı Supporting Information", "◆ Associated Content · Supporting\nInformation",
    "The Supporting Information is available free of charge at\n[ANONYMIZED_URL]",
    "Supplementary Information  The online version contains supplementary material available at [ANONYMIZED_URL].",
    "doi: [ANONYMIZED_URL]", "([ANONYMIZED_URL]", "[ANONYMIZED_URL])",
    "listed at the end of this article.", "(continued)",
    "This paper is jointly published with\na companion volume.",
    "This manuscript was republished in another journal.",
    "This article is simultaneously published with an explanation article.",
    "Methodology\n[supporting],\nSoftware\n[equal],", "Formal analysis [lead].",
    "Writing – review & editing\n[supporting],",
    "AI tools assisted with code, verification, and editing (see Acknowledgment).",
    "LLM tools assisted with formatting.", "(see Acknowledgements)",
    "All analytical scripts execute deterministically without\nruntime language-model calls.",
    "No generative model created primary research data or altered scientific plots.",
    "[AUTHOR] directed the analyses and retains responsibility for final verification of sources.",
    "The authors retain responsibility for final verification of code.",
])
def test_residual_leaks_are_audited_and_removed(leak, profile):
    assert not audit_blinding(leak)[0]
    bp = blind("Effect size was 0.37.\n" + leak + "\nResults\nSpecificity was 91.3%.",
               evidence_profile=profile)
    assert bp.audit_passed
    assert "Effect size was 0.37." in bp.blind_text and "Specificity was 91.3%." in bp.blind_text
    assert leak not in bp.blind_text
    for fragment in ("August 7", "February 7", "27 May", "July 9", "October 14", "companion volume",
                     "[supporting]", "[equal]", "explanation article", "availability free", "runtime language"):
        assert fragment not in bp.blind_text


@pytest.mark.parametrize("role", [
    "steering committee", "working group", "authors", "reviewers", "investigators", "panel",
    "writing group", "task force",
])
def test_role_bound_initials(role):
    body = f"The {role} (KL,\nLM, PS, and YZ) summarized the scores."
    assert not audit_blinding(body)[0]
    assert f"The {role} summarized the scores." in blind(body).blind_text


@pytest.mark.parametrize("source", [
    "personal\ncommunication", "unpublished data", "unpublished observations", "unpublished correspondence",
])
def test_private_source_and_governance(source):
    body = (
        f"Risk rose (A. de Wit, {source}, December 7, 2021), then declined.\n"
        "Data Availability\nThe Example-X study\ncollaborators will continue to collect measurements. "
        "Requests involve submitting a proposal to Example-X ([ANONYMIZED_EMAIL]). "
        "All proposals will be reviewed on quality and methodology by the Example-X steering\ncommittee. "
        "We used UK Biobank, National Disease Registry and ClinicalTrials.gov."
    )
    findings = audit_blinding(body)[1]
    assert any("personal_communication" in x for x in findings)
    assert any("access_governance" in x for x in findings)
    text = blind(body).blind_text
    assert "Risk rose ([ANONYMIZED_PERSONAL_COMMUNICATION]), then declined." in text
    assert "Example-X" not in text and "ANONYMIZED_EMAIL" not in text
    assert "We used UK Biobank, National Disease Registry and ClinicalTrials.gov." in text


@pytest.mark.parametrize("heading", [
    "Computational and AI-assisted workflow", "AI-assisted workflow", "AI Assistance",
    "Use of AI", "3.4 Computational assistance", "## AI-Use Disclosure",
])
def test_disclosure_sections_stop_at_science(heading):
    assert not audit_blinding(heading)[0]
    body = (
        "Methods\nPaired tests used 98 scores.\n" + heading +
        "\n\nUnbranded text production support.\nA second disclosure sentence.\n"
        "Table 2. Precision was 95%.\nResults\nAUROC was 0.92."
    )
    text = blind(body).blind_text
    assert "production support" not in text and "second disclosure" not in text
    for keep in ("Paired tests used 98 scores.", "Table 2. Precision was 95%.", "AUROC was 0.92."):
        assert keep in text


@pytest.mark.parametrize("phrase, expected", [
    ("Source verification and computational assistance", "Source verification"),
    ("2.3 Validation and AI assistance", "2.3 Validation"),
    ("In this expanded v18.3 study", "In this expanded study"),
    ("This v3 full-genome audit", "This full-genome audit"),
    ("Corrected v12 full-genome census", "Corrected full-genome census"),
    ("the updated v3.1 extractor", "the updated extractor"),
    ("v7-to-v12 delta audit", "prior-to-current delta audit"),
    ("Figure 3. Response rates (v7.2).", "Figure 3. Response rates."),
    ("Table 4. Adjusted estimates (v7, restricted sample)", "Table 4. Adjusted estimates (restricted sample)"),
    ("frozen historical stage 8 outputs", "outputs"), ("stage 3 tables", "tables"),
    ("Table9_v8_2_Complete.csv", "Table9_Complete.csv"),
    ("Table7_Extended_v9.4.csv", "Table7_Extended.csv"),
    ("Counts (original 7-row frozen Table 9 preserved byte-identical)", "Counts"),
    ("Ledger (archived outside this repository snapshot)", "Ledger"),
    ("manuscript-variant verification inventory", "verification inventory"),
    ("Visit the Sample-X GitLab repository", "See the [ANONYMIZED_REPO]"),
    ("See the Sample_X OSF page", "See the [ANONYMIZED_REPO]"),
    ("The Example.X Julia package is available via GitHub.", "The [ANONYMIZED_PACKAGE] package is available from [ANONYMIZED_REPOSITORY]."),
    ("The NewKit R package is available from CRAN.", "The [ANONYMIZED_PACKAGE] package is available from [ANONYMIZED_REPOSITORY]."),
])
def test_preserve_neighboring_text(phrase, expected):
    assert not audit_blinding(phrase)[0]
    text = blind(f"Observed 12.4%.\n{phrase}\nWe validated 385 records.").blind_text
    assert phrase not in text
    assert f"Observed 12.4%.\n{expected}\nWe validated 385 records." in text


@pytest.mark.parametrize("path", [
    "src/run_v11.py", "work/v7/local.py", "analysis/fits.csv", "data/stage7_clean/",
    "data/validation_\nrecords.json.gz", "scripts/report.py", "data/v3/checks.tsv.gz",
])
def test_local_paths(path):
    assert not audit_blinding(path)[0]
    assert "See [ANONYMIZED_PATH]. Retained 92%." in blind(f"See {path}. Retained 92%.").blind_text


@pytest.mark.parametrize("command", ["pip", "pip3", "uv pip", "conda", "mamba"])
def test_pinned_install_commands(command):
    text = f"{command} install new-name == 3.2.1 and pip install new-name==4.0.2, respectively."
    assert not audit_blinding(text)[0]
    assert "[ANONYMIZED_INSTALL_COMMAND] and [ANONYMIZED_INSTALL_COMMAND], respectively." in blind(text).blind_text


def test_preserve_external_science_and_substantive_supplements():
    science = (
        "Enrollment closed 14 February 2024.\nApril 1, 2022\nFollow-up lasted 14 months.\n"
        "We evaluated ChatGPT-4o, GPT-4-Turbo, Claude 3.7 Sonnet, Gemini 2.5 Pro and DeepSeek R1.\n"
        "The gene panel (DNA, RNA) and biomarkers (AA, BB, CC) predicted the outcome.\n"
        "The steering committee (ABC) reviewed the scientific protocol.\n"
        "We used the StatKit R package, BayesAE, PyTorch and scikit-learn.\n"
        "API v2, v2.0.5, Tool v116, Ref v1.5, Python 3.11 and v1.0.0 were tested.\n"
        "We compared the pilot rules (v1) and revised rules (v2) with Model (v5.0.2).\n"
        "Clinical stage 4 disease affected 13%. Data/code sharing increased.\n"
        "The consortium analyzed UK Biobank and National Disease Registry records.\n"
        "Supporting Information (A) describes sampling and error rates in Table S3."
    )
    assert audit_blinding(science) == (True, [])
    assert science in blind(science).blind_text
    body = ("The Supporting Information is available free of charge at\nhttps://example.org/file\n"
            "Details of the regression model and 17 additional tests (PDF).")
    assert "Details of the regression model and 17 additional tests (PDF)." in blind(body).blind_text


def test_multi_auditor_rounds_and_scientific_guards():
    from p_accept.blind import verify_and_harden_blind_text

    body = "West Valley Lab reported to River City University.\nResults\nDeepSeek R1 and UK Biobank."
    first = Reviewer(leaks("West Valley Lab", "DeepSeek R1"), leaks())
    second = Reviewer(leaks("West Valley Lab", "River City University", "UK Biobank"), leaks())
    text, records = verify_and_harden_blind_text(body, evaluators=[first, second], verify_passes=2)
    assert first.inputs == second.inputs == [body, text]
    assert records[0]["by_auditor"] == [2, 3] and records[1]["reported"] == 0
    assert text == "[REDACTED] reported to [REDACTED].\nResults\nDeepSeek R1 and UK Biobank."
    with pytest.raises(ValueError):
        verify_and_harden_blind_text(body, evaluators=[], verify_passes=1)
    with pytest.raises(ValueError):
        verify_and_harden_blind_text(body, evaluator=first, evaluators=[second], verify_passes=1)


def test_multi_model_cli_rounds(tmp_path, monkeypatch, capsys):
    pdf = tmp_path / "sample.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((60, 130), "Abstract\nA finding.\nIntroduction\nObservations by Lake City Lab.")
        doc.save(pdf)
    models = {"one": Reviewer(leaks(), leaks()), "two": Reviewer(leaks("Lake City Lab"), leaks())}
    monkeypatch.setattr(cli, "_audit_evaluator", models.__getitem__)
    opts = ["--blind-verify-models", "one, two", "--blind-verify-passes", "2"]
    assert cli.main(["audit-blinding", "--pdf", str(pdf), *opts]) == 0
    out = capsys.readouterr().out
    receipt = json.loads(out)
    assert receipt["passes"] == 2 and receipt["redactions"] == 1 and receipt["model_clean"]
    assert "Lake City Lab" not in out and models["one"].inputs == models["two"].inputs
    for command in (["blind", "--refs-dir", str(tmp_path), "--out-dir", str(tmp_path)],
                    ["evaluate", "--venue", "ICML", "--year", "2027", "--out", "out.pdf"]):
        args = cli.build_parser().parse_args([*command, "--candidate", str(pdf), *opts])
        assert args.blind_verify_models == ["one", "two"] and args.blind_verify_passes == 2
    for invalid in ("one,", "one,one", " "):
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args(["audit-blinding", "--pdf", str(pdf), "--blind-verify-models", invalid])



def test_credentialed_contributor_and_wrapped_compound_heading():
    body = (
        "2.3 Statistical Analysis, Validation, and Computational\nAssistance\n"
        "Calendar years used 365.2425 days. One of the authors\n"
        "(XZ, MD with a PhD in engineering) reviewed 32 cases. Then, XZ assessed the scores."
    )
    assert not audit_blinding(body)[0]
    text = blind(body).blind_text
    assert "XZ" not in text and "Computational" not in text
    assert "2.3 Statistical Analysis, Validation\nCalendar years used 365.2425 days." in text
    assert "(MD with a PhD in engineering) reviewed 32 cases." in text
    assert "assessed the scores." in text


def test_scientific_uses_of_assistance_and_versions():
    body = (
        "Use of AI\nWe evaluated ChatGPT-4o and Gemini 2.5 Pro on 500 tasks.\n"
        "The panel (DNA, RNA) comprised two assays.\n"
        "Figure 4. Performance of API (v2.0.5).\n"
        "Submission was simulated by submitting a proposal to ClinicalTrials.gov."
    )
    assert audit_blinding(body) == (True, [])
    assert body in blind(body).blind_text


def test_redaction_does_not_end_before_the_last_model_or_leak_provenance():
    body = "East Shore University and West Lake Institute"
    a, b = Reviewer(leaks("East Shore University")), Reviewer(leaks())
    paper = blind(body, verify_passes=1, evaluator=[a, b])
    assert paper.verification[-1]["reported"] == 1
    assert "East Shore University" not in paper.blind_text and "West Lake Institute" in paper.blind_text
    assert "East Shore University" not in json.dumps(paper.visibility)


def test_auditor_can_quote_metadata_containing_numbers():
    text = "June 1, 2020\nJuly 4, 2021\nResults\nAccuracy was 0.92."
    rev = Reviewer(leaks("June 1, 2020\nJuly 4, 2021", "Accuracy was 0.92."), leaks())
    result, records = verify_blinding(text, evaluator=rev, verify_passes=2)
    assert result == "[REDACTED]\nResults\nAccuracy was 0.92."
    assert len(records) == 2 and records[1]["reported"] == 0


def test_inline_editorial_history_strips_separators_only_inside_stamp():
    stamp = ("ORIGINAL INVESTIGATION\n\nReceived: 2 June 2023 / Accepted: 23 August 2023 | "
             "Published online: 1 September 2023")
    assert not audit_blinding(stamp)[0]
    text = blind("Measured 32 cases.\n" + stamp + "\nResults\nRatio = N / D.").blind_text
    assert "Measured 32 cases.\n\nResults\nRatio = N / D." in text

@pytest.mark.parametrize("profile", ["default", "journal-full"])
@pytest.mark.parametrize("heading", ["Data Availability", "## Availability of Data and Material",
                                     "Availability of Data and Materials:", "Data and Code Availability"])
def test_cohort_ownership_is_scoped_to_data_statements(profile, heading):
    science = "We have established a cohort with 281 participants at the University of Riverdale."
    statement = (
        f"{heading}\nWe have established a cohort for integrative analysis. "
        "The study collaborators will continue to collect data and recruit families.\n\n"
        "We encourage collaborations with researchers by submitting a data-access proposal. "
        "All proposals will be reviewed on quality by the review committee. "
        "The National Disease Registry contains 85 variables."
    )
    assert not audit_blinding(statement)[0]
    assert audit_blinding("Methods\n" + science)[0]
    text = blind("Methods\n" + science + "\n" + statement + "\n2. Results\n" + science,
                 evidence_profile=profile).blind_text
    assert text.count(science) == 2
    assert text.count("Controlled data access is governed by a formal data-access proposal process "
                      "([ANONYMIZED_DATA_GOVERNANCE]).") == 1
    assert "The National Disease Registry contains 85 variables." in text
    for leak in ("integrative analysis", "continue to collect", "encourage collaborations", "review committee"):
        assert leak not in text


@pytest.mark.parametrize("claim", [
    "We provide the R package qPredictMI.", "Our Python package qPredictMI fitted the data.",
    "We have developed a Julia package called qPredictMI.",
    "We created the software package qPredictMI.", "We present the package qPredictMI.",
    "The qPredictMI R package is available from CRAN.",
    "qPredictMI source code is available at [ANONYMIZED_URL].",
    "conda install -c forge qPredictMI",
])
def test_owned_software_and_case_sensitive_companion(claim):
    assert not audit_blinding(claim)[0]
    science = (
        "We used imputeR, compSim, StatKit, BayesAE, PyTorch and scikit-learn. "
        "We present MethodAlpha as a scientific method and EvalBench as a benchmark. "
        "We evaluated GPT-4-Turbo using CONSORT. The qpreDictBase package was faster."
    )
    text = blind(
        "Methods\nqPredictMI uses imputeR. " + science +
        "\nTable 6. qPredictImpute (0.50 hours) and compSim (140.62 hours).\n"
        "Compared to the compSim package, the qPredictImpute package had lower error.\n"
        "Code Availability\n" + claim
    ).blind_text
    assert "qPredict" not in text
    assert science in text
    assert "[ANONYMIZED_PACKAGE] (0.50 hours) and compSim (140.62 hours)" in text
    assert "Compared to the compSim package, the [ANONYMIZED_PACKAGE] package" in text


@pytest.mark.parametrize("profile", ["default", "journal-full"])
def test_package_releases_across_sections_and_budgets(profile):
    raw = RawPaper("private", "Vector-Kit performance", (
        "Abstract\nVector-Kit improved recall.\n\nIntroduction\n"
        "Vector-Kit 2.4.0 required aligned records. Vector-Kit 2.4.1 also supports raw data.\n"
        "We used PyTorch 2.4.0, scikit-learn 2.4.1 and the Vector-KitPlus baseline.\n"
        "Data and Code Availability\nVector-Kit source code is available at https://example.org/code under license.\n"
        "Extraction used version 2.4.0 and scoring used version 2.4.1. Version 2.4.1 supports two formats.\n"
        "Install with pip install vector-\u00ad\nkit == 2.4.0 and pip install vector-kit==2.4.1.\n\n"
        "Appendix A. Technical details\nTable 1. Vector-Kit 2.4.1 measured 91.2%."
    ))
    text = blind_paper(raw, "Paper_01", include_title=True, preserve_technical_appendix=True,
                       evidence_profile=profile).blind_text
    assert "[ANONYMIZED_PACKAGE] performance" in text
    assert "[ANONYMIZED_PACKAGE] improved recall." in text
    assert "[ANONYMIZED_PACKAGE] (release 1) required aligned records." in text
    assert "[ANONYMIZED_PACKAGE] (release 2) also supports raw data." in text
    assert "Table 1. [ANONYMIZED_PACKAGE] (release 2) measured 91.2%." in text
    assert "used release 1 and scoring used release 2. Release 2 supports" in text
    assert "PyTorch 2.4.0, scikit-learn 2.4.1 and the Vector-KitPlus baseline." in text
    assert "vector-kit" not in text.lower().replace("vector-kitplus", "")
    assert text.count("2.4.0") == text.count("2.4.1") == 1


def test_package_detection_excludes_generic_tokens_and_unowned_methods():
    science = (
        "The source code is available at [ANONYMIZED_URL]. Our package implements the method. "
        "We provide a package for data analysis. The model uses open software. "
        "We introduce EvalBench and present MethodAlpha. We used the StatKit R package and the imputeR package."
    )
    assert audit_blinding(science)[0]
    assert science in blind(science).blind_text
    assert "OtherKit" in blind("We used OtherKit as a comparator.").blind_text


@pytest.mark.parametrize("role", [
    "steering committee", "working group", "writing committee", "executive committee", "task force", "core group",
])
def test_committee_attribution_preserves_scientific_consensus(role):
    leak = f"Following the meeting, the {role} of the North-Study\nNetwork wrote the first draft of the"
    suffix = " two manuscripts. The panel completed two rounds of revisions. CONSORT defines 12 criteria."
    assert not audit_blinding(leak + suffix)[0]
    text = blind(leak + suffix).blind_text
    assert "Following the meeting, the writing committee prepared the initial draft of the" + suffix in text
    assert "North-Study" not in text


@pytest.mark.parametrize("registration", [
    "The protocol was registered with the Example Network\nwebsite on March 7, 2022, "
    "and published on a dedicated\nwebsite (https://example.org/protocol).",
    "The study protocol was prospectively registered in Example Registry on 7 March 2022.",
    "The protocol was posted on Research Portal on 7\nMarch 2022.",
])
def test_protocol_registration_and_parenthesis_polish(registration):
    science = "Based on 24 records, we used the National Disease Registry on March 7, 2022."
    assert not audit_blinding(registration)[0]
    text = blind(registration + "\n" + science + "\nSee (https://example.org/test). "
                 "More ([ANONYMIZED_URL] and paired ([ANONYMIZED_URL]).").blind_text
    assert "The study protocol was prospectively registered ([ANONYMIZED_PROTOCOL_REGISTRATION])." in text
    assert science in text
    assert "See ([ANONYMIZED_URL]). More ([ANONYMIZED_URL]) and paired ([ANONYMIZED_URL])." in text
    assert "Example" not in text and "Research Portal" not in text
    assert not audit_blinding("See ([ANONYMIZED_URL] for details.")[0]
    assert audit_blinding("The protocol was registered with the National Disease Registry.")[0]


def test_wrapped_package_identifier_and_version_are_masked_before_truncation():
    text = blind(
        "We compared Wave-\nKit 2.4 with Wave-KitPlus. Wave‑Kit scored 0.81.\n"
        "Wave-Kit 0.50 hours. " + "Results were reproducible. " * 200 +
        "\nCode Availability\npip install wave-\nkit==2.4\n" + "Other measurements. " * 200,
        max_body_chars=1000,
    ).blind_text
    assert "[ANONYMIZED_PACKAGE] (release 1) with Wave-KitPlus." in text
    assert "[ANONYMIZED_PACKAGE] scored 0.81." in text
    assert "[ANONYMIZED_PACKAGE] 0.50 hours." in text
    assert "2.4" not in text and "Wave-\nKit" not in text


def test_matching_stem_alone_does_not_identify_third_party_software():
    text = blind(
        "We developed the R package qPredictMI. Compared with the qPredictBase package, "
        "the qPredictFit package was faster. Table 5. qPredictBase, qPredictFit, qPredictScore."
    ).blind_text
    assert text.count("qPredictBase") == 2 and "qPredictScore" in text
    assert "qPredictMI" not in text and "qPredictFit" not in text
