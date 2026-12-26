"""Ordered text redaction and detection of incomplete review steps."""

from __future__ import annotations

import re
from typing import Callable

from .patterns import (
    AUDIT_PATTERNS,
    _AI_NOTE,
    _AI_SUFFIX,
    _ASSISTANCE,
    _AUDIT_RULES,
    _CAPTION_VERSION,
    _CODE_ASSISTANCE,
    _CONTACT,
    _CONTRIBUTOR,
    _COPYRIGHT_NOTICE,
    _CREDIT_DEGREE,
    _DATA_HEADING,
    _DATA_OWNERSHIP,
    _DATE_CLUSTER,
    _DISCLAIMER,
    _DOI,
    _DRAFTING_GROUP,
    _DRAFT_STAMP,
    _ETHICS_NAME,
    _ETHICS_SITE,
    _FILE_VERSION,
    _GOVERNANCE,
    _HISTORY_DATE,
    _HORIZONTAL,
    _HOSTED_REPO,
    _INLINE_PUB_DATE_RE,
    _INLINE_SUBSTANTIVE_SECTION_RE,
    _INSTALL,
    _LAYOUT_LINE,
    _LINE_DROP_PATTERNS,
    _LINK,
    _NOTICE_END,
    _NUMBERED_AFFILIATION,
    _NUMBERED_SUBSTANTIVE_SECTION_RE,
    _OPEN_GATES,
    _OPEN_URL,
    _PACKAGE,
    _PACKAGE_CLAIM,
    _PACKAGE_NAME,
    _PATH,
    _PENDING_HUMAN_AUDIT_PATTERNS,
    _PERSONAL,
    _PROOF_NOTICE,
    _PROTOCOL_REGISTRATION,
    _PUBLICATION_NOTE,
    _PUBLISHING,
    _RELEASE_NOTE,
    _REPO,
    _REVIEW_STATUS,
    _REVISION,
    _SIDEBAR,
    _SNAPSHOT,
    _SOURCE_LOCATOR,
    _SPACED_HEADING,
    _STAGE,
    _SUBSTANTIVE_SECTION_RE,
    _SUPPLEMENT,
    _TEAM_INITIALS,
    _TERMINAL_SECTION_RE,
    _WORD_COUNT,
    _WRAPPED_URL_RE,
)


def _normalize_layout(text: str) -> str:
    """Keep PDF line boundaries for section parsing, including around invisible separators."""
    # Publishers insert soft break opportunities inside hosts and path components.
    # Join only URL tokens, before mapping the same separators to spaces in headings.
    text = re.sub(
        r"(?i)(?:https?://|www\.|10\.(?=\u200b))(?:[^\s\u200b\ufeff]|[\u200b\ufeff]\s*)+",
        lambda m: re.sub(r"[\u200b\ufeff]\s*", "", m[0]), text,
    )
    text = re.sub(
        r"(?i)(https?://\S+)[ \t]*(?:\r?\n[ \t]*){1,3}(?!\d{4}-\d{3}[\dX]/)(?=[\w.-]+/)", r"\1", text,
    )
    text = re.sub(r"\u00ad[ \t]*\r?\n(?=[a-z])", "", text)
    text = _HORIZONTAL.sub(" ", text.replace("\r\n", "\n").replace("\u00ad", ""))
    text = re.sub(
        r"(?i)(https?\s*:\s*//\S+)(?: +(?!(?:and|or)/)[\w.-]*/[\w./-]+){1,3}",
        lambda m: m[0].replace(" ", ""), text,
    )
    return _SPACED_HEADING.sub(lambda m: m[0].replace(" ", ""), text)


def _looks_like_banner_or_venue(text: str) -> bool:
    return bool(
        re.search(
            r"(?i)(?:IEEE|ACM|ISCA|ASPLOS|MICRO|HPCA|ICLR|NeurIPS|ICML|MICCAI|Proceedings|Symposium|Conference|Preprint|arXiv|Under review|Published as|"
            r"JAMA\s+Network\s+Open|JAMA\s+Internal\s+Medicine|Wiley\s+Online\s+Library|Oxford\s+University\s+Press|Springer\s+Nature|"
            r"Downloaded\s+from|Pre[- ]Submission|Author\s+Proof|Not\s+Yet\s+Published)",
            text,
        )
    )


def _looks_like_copyright_or_footer(text: str) -> bool:
    # "@" counts only in an email address (not "pass@1"), "IEEE" not in "IEEE 754", and "DOI" only as a word.
    return bool(
        re.search(
            rf"(?i)(?:Permission to make digital|ACM Reference Format|\bISBN\b|\bDOI\b|10\.1145|10\.1109|{_COPYRIGHT_NOTICE}|©|Authorized licensed use|Corresponding author|equal contribution|@[A-Za-z0-9-]+\.[A-Za-z]|\bIEEE\b(?!\s*-?\s*(?:754|802)))",
            text,
        )
    )


def _author_pattern(author: str) -> re.Pattern[str] | None:
    """Compile a flexible word-bounded regex for a multi-token author name (supports dotted suffixes)."""
    parts = [re.escape(p) for p in author.split() if len(p) >= 2]
    if len(parts) < 2:
        return None
    return re.compile(r"(?<!\w)" + r"\s+".join(parts) + r"(?!\w)", flags=re.IGNORECASE)


def _strip_notices(text: str) -> str:
    """Remove wrappers before inner placeholders disappear. Stop at a sentence or section boundary."""
    for pat in (_PROOF_NOTICE, _DISCLAIMER):
        chunks = []
        start = 0
        for m in pat.finditer(text):
            if m.start() < start:
                continue
            left = m.start()
            if pat is _DISCLAIMER:
                before = text[start:left]
                left = start + max((b.end() for b in re.finditer(r"[.!?]\s+|\n\n", before)), default=0)
            chunks.append(text[start:left])
            stop = _NOTICE_END.search(text, m.end(), m.end() + 1800)
            if stop:
                start = stop.end() if stop[0] == "." else stop.start()
            else:
                start = min(len(text), m.end() + 1800)
        if chunks:
            text = "".join(chunks) + text[start:]
    # Resolve wrapped totals before a single-line rule can remove their label.
    text = _WORD_COUNT.sub("", _DRAFT_STAMP.sub("", text))
    text = _LAYOUT_LINE.sub("", text)
    text = re.sub(r"(?i)\[(?:confirm|insert|add|specify)\s+[^\]]{1,240}?(?:before|prior to)\s+submission\.?\]", "", text)
    text = re.sub(r"(?i)\bthis\s+manuscript\s+targets\s+[^.]{1,240}\.", "", text)
    text = _CODE_ASSISTANCE.sub("", text)
    text = re.sub(r"(?i)\b(?:the\s+)?(?:human\s+)?authors?\s+(?:must\s+|is\s+responsible\s+for\s+)"
                  r"[^.]{1,300}(?:before|prior\s+to)\s+submission\.?", "", text)
    text = re.sub(r"(?i)\s+(?:before|prior\s+to)\s+submission\b", "", text)
    text = _OPEN_GATES.sub("", text)
    return _REVIEW_STATUS.sub("[REDACTED]", text)


def _data_blocks(text: str):
    """Limit ownership checks to data statements, including run-in headings."""
    for heading in _DATA_HEADING.finditer(text):
        start = heading.end()
        end = min((m.start() for pat in (
            _SUBSTANTIVE_SECTION_RE, _INLINE_SUBSTANTIVE_SECTION_RE, _TERMINAL_SECTION_RE,
            _NUMBERED_SUBSTANTIVE_SECTION_RE, _DATA_HEADING, re.compile(r"(?m)^ *(?:#|Table \d|Fig(?:ure)?\.? \d)"),
        ) if (m := pat.search(text, start))), default=len(text))
        yield start, end


def _neutralize_data_governance(text: str) -> str:
    neutral = ("Controlled data access is governed by a formal data-access proposal process "
               "([ANONYMIZED_DATA_GOVERNANCE]).")
    for start, end in reversed(list(_data_blocks(text))):
        block = text[start:end]
        if not _DATA_OWNERSHIP.search(block):
            continue
        kept = []
        for sentence in re.split(r"(?<=[.!?])\s+|\n\s*\n", block.strip()):
            if _DATA_OWNERSHIP.search(sentence):
                if neutral not in kept:
                    kept.append(neutral)
            else:
                kept.append(sentence)
        text = text[:start].rstrip() + "\n" + "\n".join(kept) + "\n\n" + text[end:]
    return text


def _package_redactor(text: str) -> Callable[[str], str]:
    """Learn package names from this manuscript before masking or truncating any block."""
    names: set[str] = set()
    versions: dict[str, int] = {}
    for pattern in (_INSTALL, _PACKAGE, _SOURCE_LOCATOR, _PACKAGE_CLAIM):
        for match in pattern.finditer(text):
            name = re.sub(r"[-‑‐](?: *\n *)?", "-", match["pkg"])
            if len(name) < 2 or not re.fullmatch(_PACKAGE_NAME, name, re.I):
                continue
            names.add(name)
            if version := match["version"]:
                versions.setdefault(version, len(versions) + 1)
    if not names:
        return lambda block: block

    # A related implementation needs both an explicit package noun and the
    # same case-sensitive CamelCase stem. Similar spelling alone is insufficient.
    stems = {name[:m.start()] for name in names for m in re.finditer(r"(?<=[a-z])[A-Z]", name)
             if m.start() >= 6 and any(c.isupper() for c in name[:m.start()])}
    if stems:
        comparators = set()
        candidates = set()
        for match in re.finditer(r"\b([A-Za-z]\w+)\s+(?i:package)\b", text):
            alias = match[1]
            prefix = text[max(0, match.start() - 70):match.start()]
            if re.search(r"(?i)\b(?:compared\s+(?:to|with)|versus|third.party|external|existing)"
                         r"\s+(?:the\s+)?$", prefix):
                comparators.add(alias)
            elif any(alias.startswith(stem) and alias[len(stem):len(stem)+1].isupper() for stem in stems):
                candidates.add(alias)
        names.update(candidates - comparators)

    # PDFs can wrap at a literal hyphen in any occurrence, including the
    # installation command. Only join the parts of a known identifier.
    identifiers = "|".join(
        r"[-‑‐](?: *\n *)?".join(map(re.escape, name.split("-")))
        for name in sorted(names, key=len, reverse=True)
    )
    # Plain numeric measurements and table values are not releases.
    pinned = "|".join(map(re.escape, versions)) or r"(?!)"
    mention = re.compile(
        rf"(?i)(?<![\w‑‐-])(?:{identifiers})(?![\w‑‐-]|\.\w)"
        rf"(?:\s+(?:(?:version\s+|v)(?=\d)|(?=\d+\.\d+\.\d+|(?:{pinned})\b))"
        r"(?P<version>\d+(?:\.\d+)+)\b)?"
    )
    for match in mention.finditer(text):
        if version := match["version"]:
            versions.setdefault(version, len(versions) + 1)

    def anonymize(match: re.Match[str]) -> str:
        release = versions.get(match["version"])
        return "[ANONYMIZED_PACKAGE]" + (f" (release {release})" if release else "")

    def redact(block: str) -> str:
        block = mention.sub(anonymize, block)
        if not versions:
            return block
        # Resolve bare release references only in the same availability
        # paragraph as the owned source, leaving dependency versions intact.
        def release_ref(m: re.Match[str]) -> str:
            if m[2] not in versions:
                return m[0]
            label = "Release" if m[1].isupper() else "release"
            return f"{label} {versions[m[2]]}"

        return re.sub(
            r"(?i)\[ANONYMIZED_PACKAGE\]\s+source\s+code\b[^\n]*(?:\n(?!\s*\n)[^\n]+)*",
            lambda m: re.sub(r"\b((?<=used )v|V)ersion\s+(\d+(?:\.\d+)+)\b", release_ref, m[0]), block,
        )

    return redact


def _strip_residual_metadata(text: str) -> str:
    """Operate on masked names/links, before budget truncation can split a cue."""
    text = _DATE_CLUSTER.sub("", text)
    text = _SUPPLEMENT.sub("", text)
    # A link completing a sentence is not an orphan. Keep the masked
    # reference inline to avoid leaving a dangling "available at".
    text = re.sub(r"(?i)\b(available\s+(?:at|from)|hosted\s+at)\s*\n\s*(\[ANONYMIZED_URL\])",
                  r"\1 \2", text)
    text = _SIDEBAR.sub("", text)
    text = _PUBLICATION_NOTE.sub("", text)
    text = _CREDIT_DEGREE.sub("", text)
    text = _TEAM_INITIALS.sub(r"\g<role>", text)
    # A credential is not another contributor. Preserve it and mask only
    # the linked initials in later attribution clauses, not arbitrary acronyms.
    for initials in sorted({m["initials"] for m in _CONTRIBUTOR.finditer(text)}):
        text = re.sub(
            rf"\b{initials}(?=\s+(?:assessed|reviewed|evaluated|extracted|coded)\b)|"
            rf"(?<=by ){initials}(?=\s+as\b)", "the reviewer", text,
        )
    text = _CONTRIBUTOR.sub(lambda m: m["role"] + ("" if m[0].endswith(")") else " ("), text)
    text = _PERSONAL.sub("([ANONYMIZED_PERSONAL_COMMUNICATION])", text)

    def neutral_access(m: re.Match[str]) -> str:
        if m["review"]:
            return m["review"] + "the review committee"
        if m[0].lower().startswith("submitting"):
            return "submitting a data-access proposal"
        return "The study collaborators"

    text = _GOVERNANCE.sub(neutral_access, text)
    text = _neutralize_data_governance(text)
    text = _DRAFTING_GROUP.sub(
        lambda m: ("The" if m[0][0].isupper() else "the") + " writing committee prepared the initial draft of the",
        text,
    )
    text = _PROTOCOL_REGISTRATION.sub(
        "The study protocol was prospectively registered ([ANONYMIZED_PROTOCOL_REGISTRATION])", text,
    )
    text = _AI_SUFFIX.sub(r"\g<heading>", text)
    text = re.sub(r"(?i); +(?=(?:generative\s+AI|AI|LLM)\s+tools?\s+assisted\s+with\b)", ".", text)
    text = _ASSISTANCE.sub("", text)
    text = _AI_NOTE.sub("", text)
    text = _REVISION.sub(r"\g<modifier> ", text)
    text = _CAPTION_VERSION.sub(lambda m: m["label"] + (" (" if m["qualifier"] else ""), text)
    text = _AUDIT_RULES["revision_delta"].sub("prior-to-current", text)
    text = _AUDIT_RULES["revision_comparison"].sub("Comparing the current analysis", text)
    text = _PATH.sub("[ANONYMIZED_PATH]", text)
    text = _FILE_VERSION.sub("", text)
    text = _STAGE.sub("", text)
    text = _SNAPSHOT.sub("", text)
    def release_note(m: re.Match[str]) -> str:
        if "workspace" in m[0].lower():
            return "the reproducibility workspace"
        if m[0].lower().startswith("at"):
            return "A release is planned"
        if m[0].lower().startswith("prepared"):
            return "prepared locally"
        return ""

    text = _RELEASE_NOTE.sub(release_note, text)
    text = _REPO.sub("See the [ANONYMIZED_REPO]", text)
    text = _HOSTED_REPO.sub("[ANONYMIZED_REPO]", text)
    text = _SOURCE_LOCATOR.sub("[ANONYMIZED_PACKAGE] ", text)
    text = _INSTALL.sub("[ANONYMIZED_INSTALL_COMMAND]", text)
    text = _PACKAGE.sub("The [ANONYMIZED_PACKAGE] package is available from [ANONYMIZED_REPOSITORY]", text)
    return _OPEN_URL.sub("([ANONYMIZED_URL])", text)


def _strip_front_matter(text: str) -> str:
    """Resolve multi-line notices and named institutions before line filtering."""
    text = _strip_notices(_HISTORY_DATE.sub("", _normalize_layout(text)))
    text = _CONTACT.sub("", text)
    text = _NUMBERED_AFFILIATION.sub("", text)
    text = re.sub(r"(?im)^ *(?:NOTE: *)?This preprint reports[\s\S]{0,280}?clinical practice\.?", "", text)
    text = re.sub(r"(?im)^ *(?:supplemental material (?:for this article )?is available [^\n]+|"
                  r"this is an open access article under the terms of the creative commons[^\n]*(?:\n(?!\n)[^\n]+){0,2})$", "", text)
    text = _ETHICS_NAME.sub("[ETHICS_COMMITTEE]", text)
    text = _ETHICS_SITE.sub(lambda m: m[0][:m.start("site") - m.start()] + "[INSTITUTION]", text)
    text = re.sub(
        r"(?i)(\b(?:data|code) availability) +\([^)\n]{1,50}\boption +[a-z]\)", r"\1", text,
    )
    text = re.sub(r"(?im)^ *peer review\s+for transparency,[^\n]*", "", text)
    text = re.sub(r"(?im)^ *(?:supplementary (?:data|information|material) (?:are|is) available at "
                  r"[^\n]{1,90}? online\.?|.*?this is an open access article under the CC BY license.*)$", "", text)
    text = re.sub(r"(?im)^ *(?:downloaded from +(?:https?://)?(?:[\w-]+\. *)+[a-z]{2,}/\S*"
                  r"|(?:\* *)?corresponding author\b)[^\n]*$", "", text)
    return text


def _filter_publication_lines(text: str) -> str:
    """Protect technical standards before stripping publisher acronyms."""
    text = re.sub(r"(?i)\bIEEE\s*[- ]?\s*754\b", "FP-754", text)
    text = re.sub(r"(?i)\bIEEE\s*[- ]?\s*802\.\d+[a-z]*\b", "STD-802", text)
    cleaned_lines: list[str] = []
    skip_acm_ref_block = False
    for ln in text.splitlines():
        s = ln.strip()
        if re.match(r"(?i)^(?:ACM\s+Reference\s+Format|CCS\s+Concepts)\s*:?", s):
            skip_acm_ref_block = True
            continue
        if skip_acm_ref_block:
            if not s or re.match(r"(?i)^(?:#{1,3}\s*|\d+\.?\s+|[IVX]+\.?\s+)?(?:1\s+)?Introduction\b", s):
                skip_acm_ref_block = False
            else:
                # End block after short copyright/citation lines
                if len(s) > 220 and not _looks_like_copyright_or_footer(s):
                    skip_acm_ref_block = False
                else:
                    continue

        if any(p.match(s) for p in _LINE_DROP_PATTERNS):
            continue
        # Drop lines that are predominantly emails or copyright notices
        if _looks_like_copyright_or_footer(s) and len(s) < 260:
            if re.search(
                rf"(?i)(?:Permission to make|ACM ISBN|10\.1145|10\.1109|Authorized licensed|{_COPYRIGHT_NOTICE}|©|Reference Format|^\s*Corresponding author\s*:)",
                s,
            ):
                continue
        cleaned_lines.append(ln)
    return "\n".join(cleaned_lines)


def _mask_inline_metadata(text: str) -> str:
    """Handle wrapped URLs before bare hosts, then publication and decision cues."""
    def masked_url(m: re.Match[str]) -> str:
        suffix = re.search(r"\)[.,;:!?]?$", m[0])
        return "[ANONYMIZED_URL]" + (suffix[0] if suffix and m[0].count(")") > m[0].count("(") else "")

    text = _WRAPPED_URL_RE.sub(masked_url, text)
    text = _LINK.sub(masked_url, text)
    # A block separator can survive extraction in the middle of the last path segment.
    text = re.sub(
        r"(\[ANONYMIZED_URL\])\s+(?!(?:and|or)/)[\w.-]+/[\w./-]+", r"\1", text,
    )
    text = _DOI.sub("[DOI_REDACTED]", text)
    text = re.sub(r"(?i)(?:https?://\S+|www\.\S+)", "[ANONYMIZED_URL]", text)
    text = re.sub(r"(?i)https?://\s+\[ANONYMIZED_URL\]", "[ANONYMIZED_URL]", text)
    text = re.sub(
        r"(?i)(?:(?:github|gitlab|huggingface)\.(?:com|co)/\S+|[\w.-]+\.github\.io\b\S*|"
        r"(?:pubs\.acs\.org|journals\.sagepub\.com|academic\.oup\.com|onlinelibrary\.wiley\.com|link\.springer\.com|jamanetwork\.com|pmc\.ncbi\.nlm\.nih\.gov)/\S+)",
        "[ANONYMIZED_URL]",
        text,
    )
    text = re.sub(r"(?i)https?://\s+\[ANONYMIZED_URL\]", "[ANONYMIZED_URL]", text)
    text = re.sub(
        r"(?i)(?:open\s+access\s+)?(?:this\s+(?:is\s+an\s+open\s+access\s+article|article\s+is\s+(?:licensed|distributed))\s+under\s+(?:the\s+terms\s+of\s+)?a\s+creative\s+commons\b|"
        r"attribution(?:-noncommercial)?(?:-noderivatives)?(?:-sharealike)?\s+\d\.\d\s+international\s+licen[cs]e,\s+which\s+permits\b)"
        r"[\s\S]{0,1600}?(?:to\s+view\s+a\s+copy\s+of\s+this\s+licen[cs]e[^\n]*|permission\s+directly\s+from\s+the\s+copyright\s+holder\.?|\n\s*\n|$)",
        "",
        text,
    )
    text = re.sub(r"(?:\{[^{}\n]*\}|[A-Za-z0-9._%+-]+)@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[ANONYMIZED_EMAIL]", text)
    text = re.sub(r"(?<![\w@])@[A-Za-z][\w.-]*\b", "[USERNAME]", text)
    text = re.sub(r"(?i)\barxiv\s*:\s*\d{4}\.\d{4,5}(?:v\d+)?\b", "[PREPRINT_ID]", text)
    text = _INLINE_PUB_DATE_RE.sub("", text)
    text = re.sub(r"(?i)97[89]-[0-9]-[0-9]{3,5}-[0-9]{3,5}(?:-[0-9X])?", "[ISBN_REDACTED]", text)
    text = re.sub(r"(?i)©\s*\d{4}[^\n]*", "", text)
    text = re.sub(r"(?i)copyright\s*(?:©|\(c\))?\s*\d{4}[^\n]*", "", text)
    text = re.sub(r"(?i)permission\s+to\s+make\s+digital\s+or\s+hard\s+copies[^\n]*", "", text)
    text = re.sub(r"(?i)authorized\s+licensed\s+use\s+limited\s+to[^\n]*", "", text)
    text = re.sub(r"(?i)acm\s+reference\s+format[^\n]*", "", text)

    # Redact draft placeholders, AI writing-assistance disclosures, and biomedical journal/publisher stamps symmetrically
    text = _PUBLISHING.sub("[VENUE]", text)
    text = AUDIT_PATTERNS["draft_or_placeholder"].sub("", text)
    text = AUDIT_PATTERNS["ai_writing_disclosure"].sub("", text)
    text = AUDIT_PATTERNS["journal_publisher_stamp"].sub("[VENUE]", text)

    # Redact award & decision markers
    text = AUDIT_PATTERNS["award_or_decision"].sub("[REDACTED]", text)
    text = AUDIT_PATTERNS["venue_banner"].sub("[VENUE]", text)
    text = AUDIT_PATTERNS["venue_acronym"].sub("[VENUE]", text)
    return text


def _sanitize_text_block(
    text: str,
    *,
    known_authors: list[str] | None = None,
    title_to_scrub: str | None = None,
) -> str:
    """Sanitize a complete block before any character budget is applied.

    Keep line boundaries through notice removal. Resolve wrapped locators
    before masking identities, then match residual clauses against placeholders.
    Package names are learned across blocks by the caller before this step.
    """
    text = _strip_front_matter(text)
    text = _filter_publication_lines(text)
    text = _mask_inline_metadata(text)

    if known_authors:
        # Sort longest first so full names are scrubbed cleanly
        uniq_authors = sorted(
            {a.strip() for a in known_authors if a and len(a.strip()) >= 5},
            key=len,
            reverse=True,
        )
        for author in uniq_authors:
            pat = _author_pattern(author)
            if pat is not None:
                text = pat.sub("[AUTHOR]", text)

    # Optionally scrub exact verbatim paper title if requested (prevents title-lookup memorization)
    if title_to_scrub and len(title_to_scrub.strip()) >= 15:
        t_clean = re.sub(r"\s+", " ", title_to_scrub.strip())
        # Scrub full title and subtitle if long enough
        t_pat = re.compile(re.escape(t_clean).replace(r"\ ", r"\s+"), flags=re.IGNORECASE)
        text = t_pat.sub("[MANUSCRIPT_TITLE]", text)

    text = _strip_residual_metadata(text)

    # Strip control/null characters and normalize excessive whitespace
    text = text.replace("\x00", "")
    text = re.sub(r"(?i)(?<=[a-z]) +\( *\)(?=[.,;])", "", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def detect_pending_human_audit_gates(raw_text: str, *, max_findings: int = 8) -> list[str]:
    """Detect unexecuted human/clinical adjudication or source-verification gates in a candidate draft.

    Check the unredacted manuscript since sanitization removes review status
    markers. Return bounded, deduplicated excerpts for the submission guard.
    """
    if not raw_text:
        return []
    norm = raw_text.replace("\u00ad", "").replace("\u200b", "").replace("\ufeff", "")
    norm = re.sub(r"-\s*\n\s*", "-", norm)
    norm = re.sub(r"\s+", " ", norm)

    findings: list[str] = []
    seen_snippets: set[str] = set()
    for kind, pat in _PENDING_HUMAN_AUDIT_PATTERNS:
        for m in pat.finditer(norm):
            snippet = norm[max(0, m.start() - 35) : min(len(norm), m.end() + 45)].strip()
            key = snippet.lower()
            if key in seen_snippets:
                continue
            seen_snippets.add(key)
            findings.append(f"[{kind}] ...{snippet}...")
            if len(findings) >= max_findings:
                return findings
    return findings
