# Modular Blinding Pipeline: Scope, Public OA Case Studies, and Verification

This document summarizes the scope, anonymization patterns, illustrative public Open Access (OA) and synthetic draft examples, and benchmark results for the modular `src/p_accept/blinding/` subsystem introduced on branch `feat/modular-blinding-hardening`.

---

## 1. Architecture & Backward Compatibility

The legacy monolithic `src/p_accept/blind.py` (`1,825` lines on upstream `main`, max function `146` lines) is refactored into a cohesive subpackage while retaining `src/p_accept/blind.py` (`186` lines) as a thin backward-compatible facade re-exporting every public and helper symbol:

| Module | Responsibility | Lines | Max Function |
| :--- | :--- | ---: | ---: |
| `src/p_accept/blind.py` | Thin backward-compatible facade (`RawPaper`, `BlindedPaper`, `SealedPool`, re-exports) | 186 | — |
| `src/p_accept/blinding/patterns.py` | Grouped compiled regex constants & `AUDIT_PATTERNS` | 839 | — |
| `src/p_accept/blinding/extract.py` | PDF geometry text extraction, header/footer cleaning, reference digest, body/appendix split | 1,022 | 74 |
| `src/p_accept/blinding/sanitize.py` | Ordered sanitization pipeline, study-owned package propagation, data-governance neutralization, pending-audit gate | 451 | 71 |
| `src/p_accept/blinding/audit.py` | Dual-view `audit_blinding()` (raw + line-wrap normalized) & multi-pass / multi-model `verify_and_harden_blind_text()` | 165 | 44 |
| `src/p_accept/blinding/vision.py` | Blind-masked interior page montages & caption-anchored `--vision-mode figures` crops | 719 | 79 |
| `src/p_accept/blinding/core.py` | Dataclasses, cohort budgets (`default` vs. `journal-full`), `blind_paper`, `create_sealed_pool` | 350 | 82 |

All 34 upstream `tests/test_blind.py` tests pass unchanged (`34 passed, 1 skipped`), alongside `308` new offline synthetic regression tests (`856 passed, 11 skipped` total).

---

## 2. Applicability & Honest Boundaries

### Supported Document Types & Publishers
- **Peer-reviewed journal OA PDFs**: Springer/Adis, Elsevier, Oxford University Press (OUP), Wiley, Sage, American Chemical Society (ACS), AMA/JAMA, Nature Portfolio, PLOS, MDPI, Frontiers, IEEE, ACM, LNCS, PMLR.
- **Conference proceedings & preprints**: OpenReview/ICLR/NeurIPS/ICML, CVF, ACL Anthology, USENIX, arXiv, bioRxiv, medRxiv, OSF Preprints, SSRN.
- **Pre-submission manuscripts & author proofs**: LaTeX, Word/DOCX-exported PDFs, Markdown/Quarto drafts containing proof headers, versioned filenames, placeholder tokens, or AI-assistance disclosures.

### Explicit Boundaries & Trade-offs
- **Text-channel CPU cost**: Deterministic multi-pass sanitization takes `~0.36 s` per PDF vs. `~0.11 s` on upstream `main` (measured across 131 PDFs under a `70,000`-character budget; negligible compared with multi-minute LLM evaluation).
- **Visual channel**: Full-page montages (`--vision-mode pages`) apply white-box masking over sensitive text rectangles, but publisher typography/two-column layout can still differ visually from single-column drafts; use `--vision-mode figures` (caption-anchored figure/table crops only) for biomedical/journal cohorts when layout symmetry matters.
- **Optional multi-pass model verification**: `--blind-verify-passes N` and `--blind-verify-models "m1,m2"` (default `0`, zero extra LLM calls) provide an opt-in offline adversarial redaction loop inside `audit-blinding`, `blind`, and `evaluate`.
- **Non-guarantees**: Deterministic rules cannot guarantee zero leakage on unseen publisher templates or embedded bitmap logos/watermarks inside raster figures; scientific method/dataset names without repository locators are intentionally preserved.

---

## 3. Public Open-Access Case Studies (Metadata & Boilerplate Redaction)

Per `CONTRIBUTING.md`, no copyrighted full texts are redistributed; below are short structural redaction patterns observed on publicly accessible Open Access peer-reviewed articles (verified by DOI) comparing upstream `main` (`89049a7`) vs. `feat/modular-blinding-hardening`:

| Publisher & Journal (Public OA DOI) | Residual Leak Observed Under Upstream `blind.py` (70k budget) | Handling in Modular Hardened Pipeline | Preserved Scientific Content |
| :--- | :--- | :--- | :--- |
| **Springer / Adis** · *Drug Safety* (`10.1007/s40264-024-01421-9`) | Parenthetical steering-committee initials in Methods (`(AA, BB, CC, DD)`), en-space (`\u2002`) `Author Contributions` / `Disclaimer` / `Open Access` CC-BY blocks, `"The online version contains supplementary material..."`, `"simultaneously published with..."`, and exact registry protocol registration date. | Strips Unicode-spaced admin blocks, removes role-attached contributor initials, strips co-publication & online-supplement boilerplate, and neutralizes exact registry+date registration lines to `([ANONYMIZED_PROTOCOL_REGISTRATION])`. | Guideline name, Delphi methodology (`draft version of the checklist`), and scientific cross-references intact. |
| **Elsevier** · *Genetics in Medicine* (`10.1016/j.gim.2024.101171`) | Multi-line editorial dates (`Received in revised form\n<date>`), standalone `doi: [ANONYMIZED_URL]`, named `personal communication` with exact date, and first-person consortium ownership/proposal-review governance in `Data Availability`. | Strips multi-line editorial history blocks & standalone DOI lines, masks personal communications to `([ANONYMIZED_PERSONAL_COMMUNICATION])`, and neutralizes Data Availability governance to `([ANONYMIZED_DATA_GOVERNANCE])`. | Cohort description in Methods and all clinical/statistical results intact. |
| **ACS** · *J. Chem. Inf. Model.* (`10.1021/acs.jcim.4c01799`) | Orphaned 3-date editorial cluster spliced mid-Introduction + ACS back-matter markers (`■ASSOCIATED CONTENT`, `sı Supporting Information`, `"available free of charge at ..."`). | Strips orphaned multi-date clusters and ACS distribution boilerplate/glyphs. | Substantive descriptions of supporting tables/files and evaluated models (`GPT-4o`, `Claude`, `Gemini`, `DeepSeek`) intact. |
| **OUP** · *Bioinformatics* (`10.1093/bioinformatics/btaf284`) | `"Downloaded from academic.oup.com/..."`, study-owned repository locator (`"See the <Proj> GitHub page..."`), and orphaned CRediT role fragments (`Methodology [supporting]`). | Strips download stamps, masks study-owned repo locators to `[ANONYMIZED_REPO]`, and strips orphaned bracketed CRediT lines. | Scientific method name and experimental metrics intact. |
| **Sage** · *Stat. Methods Med. Res.* (`10.1177/09622802241313292`) | Study-owned software package registry locators (`"The <Pkg> R package is available from CRAN"`, `"we provide the R package <Pkg>"`) left unmasked or unpropagated across Methods and tables. | Detects study-owned packages via ownership/install/registry cues and propagates `[ANONYMIZED_PACKAGE]` consistently across Methods, tables, captions, and Availability. | Third-party comparator packages (`PyTorch`, `scikit-learn`, cited R packages) and public registries intact. |
| **AMA** · *JAMA Network Open* (`10.1001/jamanetworkopen.2021.12562`) | Sidebar affiliation orphan (`"Author affiliations and article information are listed at the end of this article."`), `ARTICLE INFORMATION`, `Conflict of Interest Disclosures`, and named local hospital IRB committees. | Strips sidebar orphans & `ARTICLE INFORMATION` blocks; anonymizes named local ethics committees to `[ETHICS_COMMITTEE]`. | Clinical outcomes, recall counts, and statistical estimates intact. |

---

## 4. Synthetic Pre-Submission Draft Case Studies

All unit tests in `tests/test_blind_biomedical_draft.py`, `tests/test_blind_hardening.py`, and `tests/test_blinding_package.py` use **100% synthetic fixtures** covering:

1. **Proof preview wrappers & versioned draft filenames**:
   - *Before*: `Proof preview notice (PRE-SUBMISSION AUTHOR PROOF): Pre-submission layout simulation from manuscript v12.14 (draft_v12_14.md)... All author placeholders ([AUTHOR_FILL: first]) ...`
   - *After*: Entire notice wrapper removed before inner placeholders disappear (preventing empty `()` scars); `Table9_v8_2_Complete.csv` normalized to `Table9_Complete.csv`; local script paths (`src/run_v11.py`, `work/v7/local.py`) replaced with `[ANONYMIZED_PATH]`.
2. **Line-wrapped & unbranded AI-writing disclosures (vs. evaluated LLMs)**:
   - *Before*: `ChatGPT and Claude\nassisted with data cleaning...` or `Computational and AI-assisted workflow / All analytical scripts execute deterministically without runtime language-model calls.`
   - *After*: Entire authorship/workflow disclosure stripped, while experimental sentences such as `"our benchmark compares GPT-4-Turbo against Llama-3 on 144 test notes"` and regulatory prose (`"pre-submission sponsor time"`) are preserved verbatim.
3. **Unfinished human-adjudication pre-flight gate**:
   - Drafts containing unexecuted `0/N` human adjudication gates or `PENDING_HUMAN_REVIEW` return exit code `2` before any LLM calls unless explicitly overridden with `--allow-pending-human-audit "<reason>"`.

---

## 5. Aggregate Benchmark Summary (Upstream vs. Modular Hardened)

Measured offline on a local multi-publisher corpus of **131 PDFs** (`33` pre-submission drafts + `98` OA articles across 7 publishers, `2,320` pages) under P-Accept's standard `max_body_chars=70,000, preserve_technical_appendix=True` setting:

| Metric | Upstream `main` (`89049a7`) | Modular Hardened (`feat/modular-blinding-hardening`) |
| :--- | :---: | :---: |
| Upstream `tests/test_blind.py` | `34 passed, 1 skipped` | **`34 passed, 1 skipped`** (0 regressions) |
| Full offline `pytest -q` | `530 passed, 11 skipped` | **`856 passed, 11 skipped`** |
| Strict dual-view `audit_blinding()` failures (131 PDFs) | `111 / 131` (`84.7%`: `32/33` drafts + `79/98` OA) | **`0 / 131` (`0.0%`)** |
| Upstream built-in `audit_blinding()` false negatives | `0 / 131` flagged (missed all `111` leaking docs) | Dual-view (raw + newline-normalized) catches all leak classes |
| 3-independent-model blind leak audit (12 shuffled multi-publisher PDFs) | — | **3 / 3 models `ZERO_LEAKS` (12/12 PASS)** after 3 iterative hardening rounds |
| Max single function length (`blind.py` / `blinding/`) | `146` lines (1 file, `1,825` lines) | **`82` lines** (8 modules, facade `186` lines) |
| CPU text blinding speed (131 PDFs, 70k budget) | `~0.11 s / PDF` | `~0.36 s / PDF` |
