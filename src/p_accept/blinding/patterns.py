"""Shared recognition rules for PDF extraction, masking and leakage audits.

Keep layout-sensitive rules separate from rules that tolerate flattened text.
The audit registry preserves diagnostic order across both views.
"""

from __future__ import annotations

import re


# PDF layout and Unicode separators
_HORIZONTAL = re.compile(r"[^\S\r\n]|\u200b|\ufeff")

_SPACED_HEADING = re.compile(
    r"(?im)^(?:" + "|".join(" *".join(word) for word in (
        "abstract", "acknowledgements", "acknowledgments", "references", "bibliography",
    )) + r") *$"
)


# Publisher links, identifiers and boilerplate
_PUBLISHER_DOWNLOAD_HOSTS = (
    r"(?:https?://)?(?:"
    r"pubs\.acs\.org|journals\.sagepub\.com|academic\.oup\.com|onlinelibrary\.wiley\.com|link\.springer\.com|jamanetwork\.com|"
    r"pmc\.ncbi\.nlm\.nih\.gov|nature\.com|sciencedirect\.com|tandfonline\.com|"
    r"journals\.plos\.org|bmj\.com|thelancet\.com|nejm\.org|europepmc\.org"
    r")/\S+"
)

_DOI = re.compile(r"(?i)(?<!\w)(?:doi\s*[:/]?\s*)?10\.\s*\d{4,9}\s*/\s*[^\s<>]+")
_LINK = re.compile(
    r"(?i)(?:https?\s*:\s*/\s*/\s*|www\.\s*|(?<![\w.])(?:[\w-]+\.)+"
    r"(?:org|com|net|edu|io|co|gov|ac\.[a-z]{2}|ai|dev|uk|de|fr|ch|nl|au)/\s*)[^\s<>]+"
)

_PREPRINT = r"(?:arxiv|(?:bio|med)r[xχ]iv|osf|ssrn)"
_PUBLISHING = re.compile(
    rf"(?im)^(?:(?:NOTE:\s*)?This\s+preprint\s+reports|preprint\s+submitted\s+to|{_PREPRINT}\s+preprint(?:s)?|preprint\s+(?:posted\s+)?(?:at|on)\s+{_PREPRINT})\b[^\n]*$|"
    r"^(?:openreview\s*(?:submission|paper|id)|(?:proceedings\s+of\s+)?(?:PMLR|LNCS)\s+\d+|"
    r"(?:IEEE|ACM)\s+(?:Transactions|Conference|Proceedings)|(?:published|distributed)\s+by\s+"
    r"(?:Elsevier|Springer|Adis|Sage|Wiley|ACS|MDPI|Frontiers|PLOS|Nature|IEEE|ACM))\b[^\n]*$|"
    r"\b(?:extended\s+author\s+information\s+available|affiliations\s+are\s+at\s+the\s+end|"
    r"supplementary\s+(?:data|information|material)\s+(?:are|is)\s+available\s+at\s+[^\n]{1,90}?\s+online\b|"
    r"complete\s+contact\s+information\s+is\s+available|creative\s+commons\s+(?:attribution|cc\s+by)|"
    r"downloaded\s+from\s+(?:https?://)?(?:[\w-]+\.\s*)+[a-z]{2,}/|"
    r"this\s+work\s+was\s+made\s+available\s+as\s+a\s+pre-?print)\b"
)
_DISCLAIMER = re.compile(
    r"(?i)\b(?:do(?:es)?\s+not\s+(?:necessarily\s+)?(?:represent|reflect)\s+(?:the\s+)?"
    r"(?:official\s+)?(?:views?|opinions?|position|policy)\s+of|not\s+necessarily\s+those\s+of)\b"
)

# Copyright and license notices ("Copyright 2025 by the author(s).", "licensed under a Creative Commons ..."),
# as opposed to prose that mentions copyright ("copyrighted books", "Copyright takedown methods").
_COPYRIGHT_NOTICE = (
    r"\bCopyright\s*:?\s*(?:©|\(c\)|\d{4}|held\b|by\b)|\bCopyrights\s+for\b|"
    r"(?:licensed|distributed)\s+under\s+(?:the\s+terms\s+(?:and\s+conditions\s+)?of\s+)?(?:a|the)\s+Creative\s+Commons"
)

# Line-wrapped URLs: "https:\n//..." and URLs broken after "/", "-", or "." ("https://github.com/\nuser/repo")
_WRAPPED_URL_RE = re.compile(
    r"(?i)https?:\s*\n\s*//\S+|"
    r"https?://[^\S\n]*\n+\s*(?:www\.|[A-Za-z0-9.-]+\.[A-Za-z]{2,})\S*|"
    r"(?:https?://|www\.|(?:github|gitlab|huggingface)\.(?:com|co)/|[\w.-]+\.github\.io)\S*(?<!\))[./-][^\S\n]*\n[^\S\n]*\S+"
)
_BARE_YEAR_LINE_RE = re.compile(r"^\s*(?:19|20)\d{2}\.?\s*$")


# Editorial history and publication notices
# Keep line-sensitive patterns separate from sentence patterns. A wrapped PDF
# line is not a sentence boundary, and an isolated date is often study data.
_MONTH = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
          r"Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?")
_DATE = rf"(?:{_MONTH} +\d{{1,2}}|\d{{1,2}} +{_MONTH}),? +(?:19|20)\d{{2}}\b"
_HISTORY_DATE = re.compile(
    r"(?im)(?:^ *original +investigation *\n\s*)?\b(?:received(?:\s+in\s+revised\s+form)?|"
    r"revised|accepted(?:\s+for\s+publication)?|"
    r"available\s+online|(?:first\s+)?published(?:\s+online)?|advance\s+access\s+publication|"
    r"original\s+submission)\s*:?\s*(?:on\s+)?" + _DATE.replace(" +", r"\s+") + r"[.;]?(?: *[/|] *)?"
)
_DATE_CLUSTER = re.compile(rf"(?im)^ *{_DATE}\.? *(?:\n *{_DATE}\.? *){{1,3}}$")
_SUPPLEMENT = re.compile(
    r"(?im)^ *(?:[*■▪●◆]+ *\n *)?(?:[■▪●◆] *)?(?:associated\s+content"
    r"(?: *[·:–—-] *supporting\s+information)?|s[ıi] +supporting +information) *[:.]? *$|"
    r"(?:^ *(?:[■▪●◆] *)?supplementary +information[.:]?\s+)?\b(?:the\s+)?"
    r"(?:supporting\s+information\s+is\s+available\s+free\s+of\s+charge|"
    r"online\s+version\s+contains\s+supplementary\s+material\s+available)"
    r"(?:\s+(?:at|from)\s*(?:\[(?:ANONYMIZED_URL|DOI_REDACTED)\]|https?://\S+)?)?[.)]*"
)
_SIDEBAR = re.compile(
    r"(?im)^ *(?:(?:doi *: *)?\(? *\[(?:ANONYMIZED_URL|DOI_REDACTED)\] *\)?|"
    r"listed\s+at\s+the\s+end\s+of\s+this\s+article|\(continued\)) *[.;]? *$"
)
_PUBLICATION_NOTE = re.compile(
    r"(?i)\bthis\s+(?:article|paper|manuscript)\s+(?:is|was|has\s+been)\s+"
    r"(?:(?:simultaneously|jointly|concurrently)\s+(?:re-?)?published|(?:co-?|re-?)published|"
    r"published(?=\s+with\b))(?:[^.!?\n]|\n(?!\s*\n)|\.(?=\w)){0,650}[.!?]?"
)

_INLINE_PUB_DATE_RE = re.compile(
    r"(?i)\b(?:(?:Accepted(?:\s+for\s+Publication)?|Received|Revised|Published(?:\s+Online)?|"
    r"Advance\s+Access\s+publication)\s*:?\s*|(?:Accessed|Retrieved)\s+(?:on\s+)?)"
    r"(?:\d{1,2}\s+)?(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"(?:\s+\d{1,2})?,?\s*(?:19|20)\d{2}\b\.?"
)


# Authors, affiliations, CRediT roles and ethics bodies
_ROLE = (
    r"conceptuali[sz]ation|methodology|software|validation|formal\s+analysis|investigation|"
    r"resources|data\s+curation|visuali[sz]ation|supervision|project\s+administration|funding\s+acquisition|"
    r"writing\s*[(—–-]?\s*(?:original\s+draft(?:\s+preparation)?|review\s*(?:and|&)\s+editing)\)?"
)
_CREDIT = re.compile(
    rf"(?im)(?:\b(?:{_ROLE})\s*:\s*(?-i:[A-Z]{{2,5}}\b|[A-Z]\.[A-Z]\.)"
    rf"(?=[^!?]{{0,180}}[,;]\s*(?:{_ROLE})\b)|"
    rf"(?-i:\b(?:[A-Z][\w’.-]* +){{0,4}}[A-Z][\w’.-]*)\s*[:(]\s*(?:{_ROLE})\b"
    rf"(?=[^.!?]{{0,200}}\b(?:{_ROLE})\b)|"
    rf"(?-i:\b[A-Z]{{2,5}}(?:,?\s+(?:and\s+)?[A-Z]{{2,5}})*)\s+(?:performed|led|handled|contributed\s+to)\s+"
    rf"(?:{_ROLE})\b(?=[^.!?]{{0,150}}\b(?:{_ROLE})\b)|"
    r"\b(?:development\s+of\s+the\s+)?draft\s+with\s+contributions\s+from\s+(?-i:[A-Z]{2,5})\b|"
    r"\bwriting\s*[(—–-]\s*(?:original\s+draft|review\s*(?:&|and)\s+editing))"
)
# Only redact the named entity, leaving approval, consent, cohort and methods intact.
_PROPER = r"(?:[A-ZÀ-Þ][\w’'–-]*|[A-Z]\.|[A-Z][a-z]\.|\([A-Z]{2,10}\))"
_BOARD = r"(?i:(?:research\s+)?ethics?\s+committee|institutional\s+review\s+board|ethics\s+board|IRB)"
_ETHICS_NAME = re.compile(
    rf"\b(?:(?!The\b|This\b|Ethics\b|Ethical\b){_PROPER}\s+(?:(?:{_PROPER}|of|and|the|for)\s+){{0,12}}{_BOARD}"
    rf"|{_BOARD}\s+(?:(?i:of|at|for)\s+(?:the\s+)?)?{_PROPER}(?:\s+(?:of\s+)?{_PROPER}){{0,7}})"
    r"\b(?:\s*\([^()\n]{1,65}\))?"
)
_ETHICS_SITE = re.compile(
    rf"(?i:\b(?:ethic(?:s|al)\s+approval|(?:institutional\s+review\s+board|IRB)\s+approval|approved|reviewed\s+and\s+approved)"
    rf"(?:\s+(?:was|granted|obtained|provided|received)){{0,3}}\s+(?:by|from|at)\s+(?:the\s+)?)"
    rf"(?P<site>(?:{_PROPER}\s+){{0,7}}(?:University|Hospital|Medical\s+Cent(?:er|re)|Institute)"
    rf"(?:\s+of\s+{_PROPER}(?:\s+{_PROPER}){{0,4}})?)\b"
)

# Contact footnotes often occur between two lines of a scientific paragraph.
# Keep their scope local, unlike terminal administrative sections.
_CONTACT = re.compile(
    r"(?m)^ *(?:[*∗†‡] *)?(?:[A-ZÀ-Þ][\w’.-]* +){1,5}(?:(?:de|van|von) +)?[A-ZÀ-Þ][\w’.-]* *"
    r"(?:\n *){1,3}[\w.+-]+@[\w.-]+\.\w+ *$|"
    r"(?im:^ *(?:[*∗†‡] *)?(?:corresponding author[.:]|e-?mail address:|"
    r"the names of .{1,150}members will appear at the end|the article publishing charge|"
    r".{1,120}are shared (?:first|last) authors|[*∗†‡].{1,90}contributed equally|"
    r"af(?:fi|ﬁ)liations are at the end|under the CC BY licen[cs]e|"
    r"\d{4}-\d{3}[\dx]/(?:©|Published by))[^\n]*$)|"
    r"(?im:^[*∗†‡]? *correspondence and requests[^\n]*(?:\n(?!\n)[^\n]+){0,3})"
)
_NUMBERED_AFFILIATION = re.compile(
    r"(?m)^ *\d{1,2} *\n(?=[A-Z])(?=[^\n]{0,125}(?:\n[^\n]{1,125}){0,3}?"
    r"\b(?:University|Department|Institute|School|Centre|Center|Faculty|Hospital)\b)"
    r"(?=[^\n]{0,125}(?:\n[^\n]{1,125}){0,3}?,)[^\n]{1,125}(?:\n(?!\n)[^\n]{1,125}){0,4}(?=\n\n|\Z)"
)
_BIBLIOGRAPHIC_AUTHOR = re.compile(
    r"(?m)^(?:(?:[A-Z][\w’-]+ +[A-Z]{1,4}, +){2,}[^\n]{0,120})?\((?:19|20)\d{2}\) +[A-Z]"
)

# Page-1 author footnote line: a footnote marker, then "Work done during an internship at X", "Now at Y", ...
_AFFILIATION_FOOTNOTE_RE = re.compile(
    r"(?im)^[^\S\n]*[\*∗†‡§¶‖⋆]+[^\S\n]*"
    r"(?:(?:part\s+of\s+)?(?:this\s+)?work\s+(?:was\s+)?(?:done|performed|conducted|completed)\b|(?:now|currently)\s+(?:at|with)\b)"
)

_CREDIT_DEGREE = re.compile(rf"(?i)\b(?:{_ROLE})\s*\[ *(?:lead|equal|supporting) *\] *[,;.]?")
_TEAM_INITIALS = re.compile(
    r"\b(?P<role>(?i:steering\s+committee|working\s+group|authors?|reviewers?|investigators?|"
    r"writing\s+group|task\s+force|(?:(?<!gene )(?<!assay )(?<!marker )panel"
    # A panel can also be a collection of assays. Ambiguous long acronyms
    # need a human action, or at least one two-letter contributor.
    r"(?=\s*\((?:[A-Z]{2,4},\s*)*[A-Z]{2}\b|\s*\([^()]{3,75}\)\s+"
    r"(?i:(?:then\s+)?(?:assessed|voted|reviewed|agreed|judged|summarized|rated)\b)))))\s*"
    r"\(\s*[A-Z]{2,4}(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+)[A-Z]{2,4})+\s*\)"
)
_CONTRIBUTOR = re.compile(
    r"\b(?P<role>(?i:authors?|interviewers?|investigators?|reviewers?))\s+"
    r"\((?P<initials>[A-Z]{2,3})(?:\)|[:,]\s+(?=(?i:male|female|MD|PhD|Dr)\b))"
)
_PERSONAL = re.compile(
    r"(?i)\([^()]*\b(?:personal\s+communications?|unpublished\s+(?:data|observations?|correspondence))\b[^()]*\)"
)


# Data governance and attribution
# Restrict governance edits to named ownership, proposal destinations and
# review bodies. Keep surrounding eligibility criteria and public data sources.
_GROUP_NAME = r"(?-i:(?!The\b|Our\b)[A-Z][A-Za-z0-9-]+)"
_GOVERNANCE = re.compile(
    rf"(?i)\b(?:the\s+)?{_GROUP_NAME}\s+(?:study\s+collaborators|consortium|steering\s+committee)\b"
    r"(?:\s*\(\[ANONYMIZED_EMAIL\]\)|(?=\s+will\s+continue\s+to\s+collect\b|"
    r"[^.!?]{0,180}(?:\[ANONYMIZED_EMAIL\]|submitting\s+a\s+proposal)))|"
    rf"\bsubmitting\s+a\s+proposal\s+to\s+(?:the\s+)?{_GROUP_NAME}"
    r"(?:\s+(?:study\s+collaborators|consortium|steering\s+committee))?"
    r"(?:\s*\(\s*\[ANONYMIZED_EMAIL\]\s*\))?(?=[,;]|\.(?!\w)|\s*$)|"
    rf"\b(?P<review>reviewed\b[^.!?]{{0,145}}?\s+by\s+)(?:the\s+)?{_GROUP_NAME}\s+steering\s+committee\b"
)
_DATA_HEADING = re.compile(
    r"(?im)^ *(?:#{1,5} *|\*\*|(?:\d+(?:\.\d+)*|[IVX]+)\.? +)?"
    r"(?:data\s+(?:(?:and|&)\s+code\s+)?availability|availability\s+of\s+data(?:\s+and\s+materials?)?)"
    r"(?: +statement)? *(?:\*\*)? *(?:[:.] *|$|(?=We\b|The\b|Our\b))"
)
_DATA_OWNERSHIP = re.compile(
    r"(?i)\b(?:(?:we|our(?:\s+(?:team|group|study|consortium))?)\s+(?:have\s+)?"
    r"(?:(?:established|built|created|maintain)\s+(?:(?:a|an|the|our|this)\s+)?"
    r"(?!(?:these|those)\b)(?:(?!(?:across|using|from|for|in|with)\b)[\w-]+\s+){0,4}cohorts?\b|"
    r"(?:encourage|welcome|invite)\s+collaborations?\b)|"
    r"(?:we|study\s+collaborators|consortium|(?:steering|review)\s+committee)\s+"
    r"(?:will\s+)?continue\s+to\s+(?:collect|recruit|enrol[l]?)\b|"
    r"(?:steering\s+committee|review\s+committee|consortium)\b[^.!?]{0,120}\bproposals?\b|"
    r"(?:proposals?|requests?)\b[^.!?]{0,160}\breviewed\b[^.!?]{0,160}\bcommittee\b|"
    r"submitting\s+a\s+data[- ]access\s+proposal\b)"
)
_DRAFTING_GROUP = re.compile(
    r"(?i)\b(?:the\s+)?(?:steering\s+committee|working\s+group|writing\s+committee|"
    r"executive\s+committee|task\s+force|core\s+group)\s+of\s+(?:the\s+)?"
    r"[A-Z0-9][A-Z0-9\s_‑-]{1,40}?\s+(?:prepared|drafted|wrote|developed)\s+"
    r"the\s+(?:first|initial)\s+draft\s+of\s+the\b"
)
_PROTOCOL_REGISTRATION = re.compile(
    r"(?i)\b(?:the\s+)?(?:study\s+)?protocol\s+was\s+(?:prospectively\s+)?"
    r"(?:registered|published|posted)\s+(?:with|on|at|in)\s+(?:the\s+)?"
    r"(?-i:[A-Z])(?:[A-Z0-9\s-]|\.(?=[A-Z])){2,55}?\s+on\s+" + _DATE.replace(" +", r"\s+") +
    r"(?:,?\s+and\s+published\s+on\s+a\s+dedicated\s+(?:website\s+)?"
    r"\(?\[ANONYMIZED_URL\]\)?)?"
)
_OPEN_URL = re.compile(r"\(\[ANONYMIZED_URL\](?!\s*\)|[^()\n]{1,150}\))")


# Draft files, proof notices and revision metadata
_DRAFT_FILE = r"[\w.-]+\.(?:md|tex|docx|qmd)\b"
_PROOF_NOTICE = re.compile(
    r"(?i)\b(?:(?:table\s+of\s+contents\s+graphic|conceptual\s+schematic)\s+draft|(?:(?:author|page)\s+)?proof\s+(?:preview(?:\s+notice)?|notice|metadata)|"
    r"(?:pre[-\s]?submission|working\s+draft|draft|layout)\s+(?:draft|notice|preview|layout\s+simulation)|"
    r"(?:manuscript|draft)\s+(?:layout\s+)?simulation|(?:all\s+)?author\s+placeholders?|"
    r"(?:internal|working)\s+draft(?:\s+(?:only|notice))?|not\s+yet\s+submitted)\b"
)
_DRAFT_STAMP = re.compile(
    rf"(?i)\b(?:manuscript|draft|proof)\s+v(?:ersion\s*)?\d+(?:\.\d+)*\b"
    rf"(?:\s*[\[(]?\s*{_DRAFT_FILE}\s*[\])]?)?|"
    rf"\b(?:draft|manuscript|proof|source\s+file)\s*[:=(]\s*{_DRAFT_FILE}|"
    rf"\b(?=[\w.-]*(?:draft|manuscript|proof|[_-]v\d)){_DRAFT_FILE}"
)

_VERSION = r"v\d+(?:\.\d+)*"
_REVISION = re.compile(
    rf"(?i)\b(?P<modifier>expanded|corrected|this|updated|revised|the|all|self-contained)\s+{_VERSION}\s+"
    r"(?=(?:(?:full[- ]genome|clinical)\s+)?(?:study|audit|extractor|extraction|analysis|outputs?|"
    r"census|manuscript|paper|sequence\s+pairs)\b)"
)
_CAPTION_VERSION = re.compile(
    rf"(?m)^(?P<label> *(?i:table|fig(?:ure)?\.?) +[A-Za-z]?\d+\b[^\n]{{0,280}}?)"
    r"(?<!\bAPI)(?<!\bDB)(?<!\bVEP)(?<!\bMANE)(?<!\bPython)(?<!\bsoftware) +"
    rf"\({_VERSION}(?:(?P<qualifier>,\s*)|\)(?= *(?:[.:;]|$)))"
)
_PATH = re.compile(
    r"(?i)(?<![\w/])(?:\./)?(?:work|src|scripts|data|analysis|results|portal|supplementary|"
    r"literature|disclosures|stage\d+_\w+|s\d+/raw)/"
    r"(?!(?:code|or|and|software|methods?|analysis)(?=\s|[.,;:](?:\s|$)|$))"
    r"(?:[\w./-]*[\w/-])?(?:(?<=[/_])\n[\w.-]+\.[a-z]{2,5}(?:\.gz)?| +\w+\.(?:zip|xlsx?))?(?![\w/])"
)
_FILE_VERSION = re.compile(
    r"(?i)(?<=\w)_v\d+(?:[._]\d+)*(?=(?:_[\w-]+)?\.(?:csv|tsv|xlsx?|json|txt|pdf|zip|png|docx?)\b)"
)
_STAGE = re.compile(r"(?i)\b(?:frozen\s+historical\s+)?stage\s+\d+\s+(?=(?:tables?|outputs?|artifacts?)\b)")
_SNAPSHOT = re.compile(
    r"(?i) *\(\s*(?:archived\s+outside\s+this\s+repository\s+snapshot|"
    r"original\s+(?:\d+[- ]row\s+)?frozen\s+table\s+\w+\s+preserved\s+byte[- ]identical)\s*\)|"
    r"\barchived\s+outside\s+this\s+repository\s+snapshot\b|"
    r"\bmanuscript[- ]variant\s+(?=verification\s+inventory\b)|\bstage\d+_[a-z0-9_]+\b"
)

_NOTICE_END = re.compile(
    r"(?im)\n *(?:\n|#{1,5} |(?:\d+(?:\.\d+)*\.? +)?(?:abstract|introduction|methods?|"
    r"results?|discussion|conclusions?|references|data (?:and code )?availability)\b)|"
    r"(?<!\bFig)(?<!\bEq)(?<!\bTab)\.(?=\s+(?-i:[A-Z])|\s*$)"
)
_GATE_ID = r"[A-Z]\d{2}"
_REVIEW_GATE = r"(?:human|manual|editorial|review)\s+gate"
_WORD_COUNT_LABEL = (
    r"(?:(?:reproducible|estimated|total|draft|manuscript|abstract|body|main|text) +){0,3}"
    r"word +count *:"
)
_LAYOUT_LINE = re.compile(
    r"(?im)^ *(?:for table of contents only|pre[- ]submission *$|page +\d+ +of +\d+ *$|(?:traditional +)?subscription\b.*\bAPC\b|"
    rf"publishing +route *:|target +mode *:|TOC +graphic *\(|(?:pending +)?{_REVIEW_GATE}s? *\)|"
    r"draft +prepared *:|(?:audited +)?(?:source|snapshot) +commit|submission +status|article +history|"
    rf"gate +{_GATE_ID}\b(?= *[:(]| +(?:pending|open)\b| *$)|"
    rf"status *(?=: *(?:conditional_|pre[- ]submission|not +submitted))|{_WORD_COUNT_LABEL}|word +count +\d|"
    r"contact *(?=:)|(?:abstract *: *)?\d+ +words? +[·|]|"
    r"(?:\S+ +)?\| +letters +[·|]|(?:\* *)?correspondence +and +requests|"
    r"(?:extended +author +information +available|affiliations +are +at +the +end)|"
    r"(?:\d{4}-\d{3}[\dx]/)?published +by +|available +online +\d|a +r +t +i +c +l +e +i +n +f +o)"
    r"[^\n]*$"
)


# Match status codes independently of the review team or gate prefix.
_PENDING_REVIEW = r"PENDING_(?:[A-Z]+_)+REVIEW"
_OPEN_GATES = re.compile(rf"(?i)\b(?:pending\s+)?{_REVIEW_GATE}s?\s+open\b")
_REVIEW_STATUS = re.compile(
    rf"(?i)\b(?:pre[- ]submission\s+{_REVIEW_GATE}|"
    rf"gate\s+{_GATE_ID}(?:\s*:\s*{_PENDING_REVIEW})?|{_PENDING_REVIEW}|"
    rf"(?:final\s+sign-off\s+)?{_GATE_ID}\s+pending)\b"
)
# Only consume wrapped totals and the optional counting-script attribution.
# A heading or narrative paragraph immediately after the count must survive.
_WORD_COUNT = re.compile(
    rf"(?im)^ *{_WORD_COUNT_LABEL} *(?:\n *){{0,3}}\d[\d,]*[^\n]*"
    r"(?:\n *(?:\d[\d,]* +(?:words?|total|abstract|main +text)\b|"
    r"(?:main +)?(?:prose|text|body|words?) *[;:,])[^\n]*){0,2}"
    r"(?:\n *\( *[\w.-]+\.(?:py|r|sh) *\))?"
)


_PENDING_HUMAN_AUDIT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "unexecuted_zero_fraction",
        re.compile(
            r"(?i)\b0/[1-9]\d*\s*(?:completed|records?|cells?|filled|verified|adjudicated|reviewed|pilot|full|solo\s+(?:audit|verification))\b"
        ),
    ),
    (
        "explicit_pending_human_tag",
        re.compile(rf"\b(?:{_PENDING_REVIEW}|PENDING (?:HUMAN|MANUAL|CLINICAL) REVIEW)\b"),
    ),
    (
        "pending_adjudication_or_source_verification",
        re.compile(
            r"(?i)\b(?:(?:human|clinician|dual[- ]?clinician|dual[- ]?human|dual[- ]?blind(?:ed)?(?:\s+human)?|blind(?:ed)?(?:\s+human)?|solo|source)\s+(?:source\s+)?(?:adjudication|verification|audit)|blind(?:ed)?\s+review|solo\s+audit|adjudication)\b"
            r"[^.\n]{0,80}\b(?:remains?\s+pending|pending\b|has\s+not\s+yet\s+been\s+completed|not\s+yet\s+(?:completed|executed|performed)|unexecuted)\b"
        ),
    ),
    (
        "pending_prefixed_human_audit",
        re.compile(
            r"(?i)\b(?:pending|unexecuted|not\s+yet\s+completed)\s+(?:formal\s+)?(?:human|manual|solo|dual[- ]?(?:human|clinician)|blind(?:ed)?)\s+(?:source\s+)?(?:adjudication|verification|audit|eligibility\s+adjudication)\b"
        ),
    ),
    (
        "open_human_gates",
        re.compile(
            r"(?i)\b(?:\d+\s+pending\s+human\s+gates?|\d+\s+human\s+gates?\s+(?:pending|open)|"
            rf"{_GATE_ID}\s*[–—-]\s*{_GATE_ID}\s+human\s+gates?\s+(?:pending|open)|"
            r"human\s+gates?\s*(?::\s*[^\n.]{0,40}\bpending\b|\b(?:pending|open)\b))\b"
        ),
    ),
)


# AI disclosures require an assistance or writing context. Model names
# on their own are valid technical evidence in methods and benchmarks.
_ASSISTANT = (
    r"(?:(?:openai|google|anthropic|github|microsoft)\s+)?"
    r"(?:codex|gemini|antigravity|claude|copilot|chatgpt|gpt-\d[\w.-]*|"
    r"(?:generative\s+)?(?:ai|llm)(?:[- ]powered)?\s+(?:coding\s+)?(?:assistants?|tools?))"
)
_CODE_ASSISTANCE = re.compile(
    r"(?i)\b(?:programmatic\s+)?(?:plotting\s+)?code\s+was\s+assisted\s+by\s+"
    rf"(?:(?:an?|the)\s+)?{_ASSISTANT}\b(?:[^.]|\.(?=\d)){{0,300}}\."
)


_AI_HEADING = re.compile(
    r"(?im)^ *(?:#{1,5} *|\*\*|(?:\d+(?:\.\d+)*|[IVX]+)\.? +)?"
    r"(?:(?:computational\s+and\s+)?ai[- ]assisted\s+(?:computational\s+)?workflow(?:\s+note)?|"
    r"(?:computational|ai) +assistance(?: +and +ai +disclosure)?|ai[- ]use +disclosure|use +of +(?:generative +)?ai)"
    r" *(?:\*\*)? *[:.]? *$"
    r"(?!\s+(?:(?:we|this\s+study)\s+(?:evaluat|benchmark|compar|test|measur)\w*|"
    r"(?:the\s+)?(?:performance|accuracy)\s+of)\b)"
)
_AI_SUFFIX = re.compile(
    r"(?m)^(?P<heading> *(?:#{1,5} *|(?:\d+(?:\.\d+)*|[IVX]+)\.? +)?[A-Z][\w, &/-]{1,85}?)"
    r",? +(?i:and\s+(?:computational|ai)\s+assistance)(?= *:? *$)"
)
_AI_NOTE = re.compile(
    r"(?i)(?:\b(?:all\s+|the\s+)?(?:analytical\s+|analysis\s+)?(?:scripts?|pipelines?|analyses|workflows?)"
    r"\s+(?:execute|run)\b[^.!?]{0,105}?\s+)?\bwithout\s+runtime\s+(?:language[- ]model|LLM)\s+calls"
    r"(?:,\s+and\s+no\s+generative\s+model\s+created\s+primary\s+research\s+data[^.!?]{0,170})?\.?|"
    r"(?:\bno\s+generative\s+model\s+created\s+primary\s+research\s+data|"
    r"\[AUTHOR\]\s+directed\s+the\s+analyses|(?:\[AUTHOR\]\s+|(?:the\s+)?authors?\s+)?"
    r"\bretains?\s+responsibility\s+for\s+final\s+verification|"
    r"\b(?:[\w-]+\s+and\s+)?[\w-]+\s+assistance\s+used\s+generative\s+AI\s+tools|"
    r"(?:as\s+detailed\s+below,\s+)?\bAI\s+assisted\s+(?=code\b)|"
    r"(?<!evaluated )(?<!compared )(?<!tested )\b(?:generative\s+AI|AI|LLM)\s+tools?\s+assisted\s+with\b)"
    r"(?:[^.!?\n]|\n(?!\s*\n)){0,380}\.?| *\(\s*see\s+acknowledg(?:e)?ments?\s*\)"
)
_ASSISTANCE = re.compile(
    r"(?i)(?:coding\s+and\s+writing\.\s+)?(?:\b[\w-]+(?: +[\w-]+)?\s+\[[^\]]{2,110}\]\s+"
    r"(?:(?:as\s+well\s+as|and)\s+)?){1,3}(?:were|was)\s+used\s+"
    r"(?:in\s+the\s+writing\s+process|for\s+programming\s+assistance)[^.]{0,160}\."
)


# Package names, repositories and installation commands
_REPO = re.compile(
    r"(?i)\b(?:see|visit)\s+the\s+[\w.-]+\s+(?:github|gitlab|bitbucket|osf|zenodo)\s+(?:page|repo(?:sitory)?)\b"
)
_HOSTED_REPO = re.compile(
    r"(?i)\b(?:github|gitlab|bitbucket)(?:\s+(?:repo(?:sitory)?|[a-z]+-package))?\s*"
    r"\([\w.-]+/[\w.-]+\)|\b(?:the|our)\s+[\w.-]+\s+(?:github|gitlab|bitbucket)\s+repository\b|"
    r"\[ANONYMIZED_URL\]\s+[a-z]{2,6}\.\d{6,10}\b"
)
_PACKAGE_TOKEN = r"\w+(?:(?:[-‑‐](?: *\n *)?|\.)\w+)*"
_PACKAGE_NAME = (
    r"(?!(?:the|this|that|our|its|their|all|a|an|new|software|open|data|code|source|model|tool|"
    r"method|package|study|analysis|project|original|full|complete|associated|available|"
    r"for|to|in|of|with|and|is|was|called|named|from|using|including|which|can|will|has|"
    r"provides|takes|implements|supports|uses|allows|includes|contains|performs|as|on|by)\b(?![-.]\w))"
    rf"(?=[a-z]){_PACKAGE_TOKEN}"
)
_PKG_VERSION = r"(?:\s+(?:version\s+|v)?(?P<version>\d+(?:\.\d+)+)\b)?"
_SOURCE_LOCATOR = re.compile(
    rf"(?i)(?<![\w.-])(?P<pkg>{_PACKAGE_NAME}){_PKG_VERSION}\s+"
    r"(?=(?:source\s+code|package)\s+is\s+available\s+(?:at|from)\s+"
    r"(?:\[ANONYMIZED_URL\]|https?\s*:|www\.))"
)
_PACKAGE_CLAIM = re.compile(
    r"(?i)\b(?:we\s+(?:have\s+)?(?:provided?|develop(?:ed)?|created?|implement(?:ed)?|"
    r"present(?:ed)?|introduced?|offer(?:ed)?)"
    r"\s+(?:(?:the|an?|our)\s+)?|our\s+)(?:(?:R|Python|Julia|software)\s+)?"
    rf"package\s+(?:(?:named|called)\s+)?(?P<pkg>{_PACKAGE_NAME}){_PKG_VERSION}"
)
_RELEASE_NOTE = re.compile(
    r"(?i)(?:\b(?:the\s+)?[\w-]+\s+reproducibility\s+workspace\s+)?"
    r"\(\[ANONYMIZED_URL\]\s+versioned\s+[\w-]+\s+release[^.()]{0,90}planned\s+at\s+submission\)|"
    r"\bat\s+submission\s+we\s+plan\s+a\s+versioned\s+[\w-]+\s+release\b|"
    r"\brecord\s+the\s+\w+\s+DOI\s+in\s+the\s+release\s+after\s+deposition\.|"
    r"\bno\s+public\s+DOI\s+has\s+been\s+issued\s+for\s+this\s+bundle\.|"
    r"\bprepared\s+locally\s+pending\s+public\s+deposition\b"
)
_INSTALL = re.compile(
    r"(?i)\b(?:uv\s+pip|pip3?|conda|mamba) +install\s+(?!commands?\b)"
    r"(?:(?:-c|--channel|--index-url) +\S+ +|--?[\w-]+(?:=[\w.-]+)? +)*"
    rf"(?P<pkg>{_PACKAGE_TOKEN})(?:\[[\w,-]+\])?"
    r"(?:\s*(?:===|[=<>!~]=?)\s*(?P<version>[\w-]+(?:\.[\w-]+)*))?"
)
_PACKAGE = re.compile(
    rf"(?i)\bthe\s+(?P<pkg>{_PACKAGE_TOKEN}){_PKG_VERSION}\s+(?:R|Python|Julia)\s+package\s+is\s+available\s+"
    r"(?:from|on|via)\s+(?:CRAN|Bioconductor|PyPI|GitHub|GitLab)\b"
)


# Audit patterns checked against raw, normalized and flattened text
AUDIT_PATTERNS: dict[str, re.Pattern[str]] = {
    "contact_footnote": _CONTACT,
    "contact_address": re.compile(r"(?im)^ *(?:e-?mail|correspondence) *: *\[ANONYMIZED_EMAIL\]"),
    "numbered_affiliation": _NUMBERED_AFFILIATION,
    "proof_notice": _PROOF_NOTICE,
    "draft_admin": re.compile(
        rf"(?im)^ *(?:pre[- ]submission *$|{_WORD_COUNT_LABEL}|(?:publishing +route|target +mode|"
        r"submission +status|draft +prepared|(?:source|snapshot) +commit) *:|(?:traditional +)?subscription\b.*\bAPC\b|"
        rf"TOC +graphic *\(|(?:pending +)?{_REVIEW_GATE}s? *\)|.*\b{_REVIEW_GATE}s? +open\b)|"
        rf"\b(?:{_PENDING_REVIEW}\b|this +manuscript +targets|pre[- ]submission\s+{_REVIEW_GATE}|"
        r"(?:human\s+)?authors?\s+must\s+(?:independently|confirm)|(?:before|prior\s+to)\s+submission\b)"
    ),
    "draft_stamp": _DRAFT_STAMP,
    "publisher_banner": _PUBLISHING,
    "credit_roles": _CREDIT,
    "disclaimer": _DISCLAIMER,
    "ethics_committee": _ETHICS_NAME,
    "ethics_institution": _ETHICS_SITE,
    "doi": _DOI,
    "web_link": _LINK,
    "username": re.compile(r"(?<![\w@}])@[A-Za-z][\w.-]*\b"),
    "venue_banner": re.compile(
        r"(?i)\b(?:"
        r"published\s+as\s+a\s+conference\s+paper|"
        r"under\s+review\s+as\s+a\s+conference\s+paper|"
        r"accepted\s+(?:at|to|for\s+publication\s+in)|"
        r"proceedings\s+of\s+the(?:\s+\d+(?:st|nd|rd|th))?|"
        r"international\s+symposium\s+on\s+computer\s+architecture|"
        r"architectural\s+support\s+for\s+programming\s+languages|"
        r"international\s+symposium\s+on\s+microarchitecture|"
        r"high[- ]performance\s+computer\s+architecture|"
        r"international\s+conference\s+on\s+learning\s+representations|"
        r"neural\s+information\s+processing\s+systems|"
        r"international\s+conference\s+on\s+machine\s+learning|"
        r"medical\s+image\s+computing\s+and\s+computer[- ]assisted\s+intervention"
        r")\b"
    ),
    "venue_acronym": re.compile(
        r"\b(?:ICLR|NeurIPS|NIPS|ICML|ISCA|ASPLOS|HPCA|CVPR|ECCV|ICCV|EMNLP|OSDI|SOSP|SIGMOD|VLDB|ISSCC|ICCAD|AAAI|IJCAI|KDD|SIGGRAPH|USENIX|NDSS|MICCAI)\b|"
        # These are also everyday technical terms ("an 8-bit DAC", "the ACL table"), so they need a year: DAC '24, ACL 2023
        r"\b(?:MICRO|ACL|DAC|DATE|CHI|CCS)(?=[^\S\n]?[-–]?[^\S\n]?(?:['’][^\S\n]?\d{2}\b|(?:19|20)\d{2}\b))"
    ),
    "publisher_copyright": re.compile(
        r"(?i)(?:"
        r"©\s*\d{4}|"
        r"copyright\s*(?:©|\(c\))?\s*\d{4}|"
        r"permission\s+to\s+make\s+digital\s+or\s+hard\s+copies|"
        r"acm\s+reference\s+format|"
        r"authorized\s+licensed\s+use\s+limited\s+to|"
        r"acm\s+isbn|97[89]-[0-9]-[0-9]{3,5}-[0-9]{3,5}|"
        r"\bdoi\s*[:/]?\s*10\.\d{4,9}/|"
        r"(?<!\w)10\.(?:1145|1109|1001|1002|1007|1016|1038|1056|1093|1101|1136|1186|1371|3389)/[A-Za-z0-9._;()/:+-]+"
        r")"
    ),
    "award_or_decision": re.compile(
        r"(?i)\b(?:"
        r"(?:best\s+paper(?:\s+award|\s+nominee|\s+finalist)?|"
        r"outstanding\s+paper|"
        r"best\s+student\s+paper|"
        r"best\s+resource\s+paper|"
        r"best\s+social\s+impact|"
        r"young\s+scientist\s+award|"
        r"distinguished\s+paper|"
        r"distinguished\s+artifact\s+award|"
        r"honorable\s+mention|"
        r"oral\s+presentation|"
        r"spotlight\s+presentation|"
        r"artifacts?\s+(?:evaluated|available|functional|reusable)|"
        r"(?:artifact|reproducibility|best\s+paper|award)\s+badge|"
        r"accept\s*:\s*(?:poster|oral|spotlight))\b|"
        r"accept\s*\(\s*(?:poster|oral|spotlight)\s*\)"
        r")"
    ),
    "arxiv_stamp": re.compile(r"(?i)\barxiv\s*:\s*\d{4}\.\d{4,5}(?:v\d+)?\b"),
    "email": re.compile(r"(?:\{[^{}\n]*\}|[A-Za-z0-9._%+-]+)@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "url": re.compile(
        r"(?i)(?:https?://\S+|www\.\S+|github\.com/\S+|huggingface\.co/\S+|gitlab\.com/\S+|[\w.-]+\.github\.io\b|"
        r"(?:pubs\.acs\.org|journals\.sagepub\.com|academic\.oup\.com|onlinelibrary\.wiley\.com|link\.springer\.com|jamanetwork\.com|pmc\.ncbi\.nlm\.nih\.gov)/\S+)"
    ),
    "draft_or_placeholder": re.compile(
        r"(?i)"
        r"\[(?:[A-Z0-9]+_)*(?:DOI|URL|REPOSITORY|AUTHOR|ORCID)_(?:[A-Z0-9]+_)*(?:FILL|REQUIRED|PENDING)\]|"
        r"\[(?:AUTHOR[_ ](?:FILL|SIGN_OFF_REQUIRED)|TBD|TODO|PLACEHOLDER|UNFILLED|INSERT\s+[A-Z0-9 _-]+|FULL\s+NAMES\s+IN\s+APPROVED\s+ORDER)"
        r"(?=\s*[:\]\-–—_])[^\]]{0,480}\]|"
        r"\b(?:pre[- ]submission(?:\s+author)?\s+proof(?:\s+preview)?|"
        r"author\s+proof(?:\s+preview)?|"
        r"not\s+yet\s+published|"
        r"uncorrected\s+proof|"
        r"for\s+peer\s+review\s+only|"
        r"complete\s+prior\s+to\s+submission)\b"
    ),
    "journal_publisher_stamp": re.compile(
        r"(?im)"
        rf"downloaded\s+from\s+{_PUBLISHER_DOWNLOAD_HOSTS}(?:\s+by\b[^\n]{{0,160}})?|"
        r"\b(?:wiley\s+online\s+library|john\s+wiley\s*&\s*sons|oxford\s+university\s+press|"
        r"springer\s+nature|springer[- ]verlag|american\s+medical\s+association|"
        r"(?:medrxiv|biorxiv)\s+preprint\s+(?:doi\b|https?://|this\s+version\s+posted|which\s+was\s+not\s+certified)|"
        r"jama\s+(?:network\s+open|internal\s+medicine|surgery|oncology|pediatrics|neurology|cardiology|health\s+forum))\b|"
        r"^\s*(?:medrxiv|biorxiv)\s+preprint\s*$|"
        r"\b(?:orcid\s*[:/]?\s*)?000[0-9]-\d{4}-\d{4}-\d{3}[0-9X]\b|"
        r"\battribution(?:-noncommercial)?(?:-noderivatives)?(?:-sharealike)?\s+\d\.\d\s+international\s+licen[cs]e,\s+which\s+permits\b"
    ),
    "ai_writing_disclosure": re.compile(
        r"(?i)"
        r"\b(?:author\s+responsibility\s+and\s+ai\s+disclosure|substantive\s+ai[- ]assisted\s+workflow|"
        r"ai\s+assistance\s*:|use\s+of\s+ai\s+in\s+(?:manuscript|writing|drafting)\s*:)(?:[^.]|\.(?=\d)){0,360}\.?|"
        rf"\b{_ASSISTANT}"
        r"(?:[^.]|\.(?=\d)){0,200}\b(?:"
        r"(?:assisted\s+with|was\s+used\s+(?:only\s+)?(?:for|to)|used\s+(?:only\s+)?(?:for|to)|helped\s+(?:with|to))"
        r"(?:[^.]|\.(?=\d)){0,200}\b(?:manuscript(?:\s+(?:drafting|writing|editing|preparation|revision))?|"
        r"drafting(?:\s+throughout\s+this\s+manuscript)?|prose(?:\s+revision)?|"
        r"language\s+editing|copyediting|proofreading|polishing|formatting|typesetting|"
        r"figure\s+legibility|writing\s+and\s+editing|methodological\s+and\s+visual\s+review|visual\s+review)\b|"
        r"(?:assessed\s+figure\s+legibility(?:\s+and\s+labeling)?|generated\s+and\s+revised\s+portions\s+of\s+prose)"
        r")(?:[^.]|\.(?=\d)){0,200}\.?"
    ),
}


# Rules with their own line-break handling, checked only on normalized layout
_AUDIT_RULES = {
    "drafting_group": _DRAFTING_GROUP, "protocol_registration": _PROTOCOL_REGISTRATION,
    "package_claim": _PACKAGE_CLAIM, "unclosed_url": _OPEN_URL,
    "editorial_date": _HISTORY_DATE, "date_cluster": _DATE_CLUSTER,
    "supplement_notice": _SUPPLEMENT, "sidebar": _SIDEBAR, "publication_note": _PUBLICATION_NOTE,
    "credit_degree": _CREDIT_DEGREE, "team_initials": _TEAM_INITIALS, "contributor": _CONTRIBUTOR,
    "personal_communication": _PERSONAL, "access_governance": _GOVERNANCE,
    "coding_assistance": _ASSISTANCE, "ai_heading": _AI_HEADING, "ai_suffix": _AI_SUFFIX, "ai_note": _AI_NOTE,
    "revision": _REVISION, "caption_revision": _CAPTION_VERSION,
    "revision_delta": re.compile(rf"\b{_VERSION}-to-{_VERSION}\b"),
    "revision_comparison": re.compile(rf"(?i)\bcomparing\s+{_VERSION}(?=\s+against\s+the\s+frozen\b)"),
    "local_path": _PATH, "filename_revision": _FILE_VERSION, "internal_stage": _STAGE,
    "snapshot": _SNAPSHOT, "repository_locator": _REPO, "install_command": _INSTALL,
    "release_note": _RELEASE_NOTE, "package_locator": _PACKAGE, "hosted_repo": _HOSTED_REPO, "source_locator": _SOURCE_LOCATOR,
}
AUDIT_PATTERNS.update(_AUDIT_RULES)


# Publisher and venue lines in text and rendered images
# Patterns stripped during sanitization
_LINE_DROP_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?i)^\s*(?:published|under\s+review|preprint|accepted)\s+as\s+a\s+conference\s+paper.*$"),
    re.compile(r"(?i)^\s*preprint\.?\s*(?:under\s+review|work\s+in\s+progress)?\.?\s*$"),
    re.compile(r"(?i)^\s*(?:ISCA|ASPLOS|MICRO|HPCA|ICLR|NeurIPS|ICML|OSDI|SOSP|DAC|MICCAI)\s*[’'\-]?\s*\d{2,4}.*$"),
    re.compile(r"(?i)^\s*\d{4}\s+(?:IEEE|ACM)\b.*$"),
    re.compile(r"(?i)^\s*(?:(?:ACM\s+Reference\s+Format|CCS\s+Concepts)\s*:?|(?-i:Keywords|KEYWORDS)\s*(?:[:.—–-]|$)).*$"),
    re.compile(r"(?i)^.*\bACM,\s+New\s+York,\s+NY,\s+USA\b.*$"),
    re.compile(r"(?i)^\s*\d{4},\s+[A-Za-z\-\s]+,\s+(?:USA|Netherlands|Japan|Republic of Korea|Korea|Germany|France|Canada|China|Italy|Spain|United Kingdom|UK|Austria|Switzerland)\..*$"),
    re.compile(r"(?i)^\s*Permission\s+to\s+make\s+digital\s+or\s+hard\s+copies.*$"),
    re.compile(r"(?i)^\s*(?:©|Copyright)\s*(?:\d{4}|by\s+the\s+author).*$"),
    re.compile(r"(?i)^\s*Authorized\s+licensed\s+use\s+limited\s+to.*$"),
    re.compile(r"(?i)^\s*(?:ACM\s+)?ISBN\b.*$"),
    re.compile(r"(?i)^\s*(?:https?://)?(?:dx\.)?doi\.org/\S+.*$"),
    re.compile(r"(?i)^\s*arXiv\s*:\s*\d{4}\.\d{4,5}.*$"),
    re.compile(r"(?i)^\s*Manuscript\s+submitted\s+to\s+ACM.*$"),
    re.compile(r"(?i)^\s*This\s+work\s+is\s+licensed\s+under\s+a\s+Creative\s+Commons.*$"),
    re.compile(r"(?i)^\s*(?:Best\s+Paper|Outstanding\s+Paper|Best\s+Student\s+Paper|Best\s+Resource\s+Paper|Best\s+Social\s+Impact|Young\s+Scientist\s+Award|Distinguished\s+Paper|Distinguished\s+Artifact\s+Award|Honorable\s+Mention|Artifacts?\s+(?:Evaluated|Available|Functional|Reusable)).*$"),
    re.compile(r"(?i)^.*\bsubmission\s*#?\d+.*(?:confidential|do\s+not\s+distribute).*$"),
    re.compile(r"(?i)^\s*[\*∗†‡§¶]?\s*(?:the\s+)?authors?\s+contributed\s+equally.*$"),
    # Biomedical journal download watermarks, citation headers, publication history, and pre-submission stamps
    re.compile(rf"(?i)^.*\bDownloaded\s+from\s+{_PUBLISHER_DOWNLOAD_HOSTS}.*$"),
    re.compile(r"(?i)^.*\b(?:Wiley\s+Online\s+Library|See\s+the\s+Terms\s+and\s+Conditions\s*\(.*Wiley|OA\s+articles\s+are\s+governed\s+by\s+the\s+applicable\s+Creative\s+Commons).*$"),
    re.compile(r"(?i)^\s*Open\s+Access\.?\s+This\s+(?:is\s+an\s+open\s+access\s+article|article\s+is\s+(?:licensed|distributed)).*$"),
    re.compile(r"(?i)^\s*Author\s+affiliations\s+and\s+article\s+information\s+are\b.*$"),
    re.compile(
        r"(?i)^\s*(?:JAMA(?:\s+(?:Network\s+Open|Internal\s+Medicine|Surgery|Oncology|Pediatrics|Neurology|Cardiology|Health\s+Forum))?|"
        r"Drug\s+Safety|Bioinformatics|Proteins(?:\s*:\s*Structure,?\s*Function,?\s*and\s*Bioinformatics)?|"
        r"Human\s+Genetics|Genetics\s+in\s+Medicine|Clinical\s+Pharmacology\s*&\s*Therapeutics)\b"
        r"[\s.,;:]*"
        r"(?:\(?(?:19|20)\d{2}\)?\b(?:\s*[,;:]\s*(?:vol\.?\s*)?\d+|\s+\d+\s*(?:\([^)\n]{1,20}\))?\s*[:;,]\s*[a-z0-9\-–—]+|\s+Advance\s+Access).*|"
        r"Advance\s+Access.*)$"
    ),
    re.compile(
        r"(?i)^\s*(?:Received|Revised|Accepted(?:\s+for\s+Publication)?|Published(?:\s+Online)?|"
        r"Advance\s+Access\s+publication|Original\s+submission|First\s+published)\s*"
        r"(?::\s*.*|\b(?:on\s+)?(?:\d{1,2}\s+)?(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b.*)$"
    ),
    re.compile(
        r"(?i)^\s*(?:Accessed|Retrieved)\s+(?:on\s+)?(?:\d{1,2}\s+)?(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b.*$"
    ),
    re.compile(r"(?i)^\s*(?:Cite\s+this\s+article|How\s+to\s+cite(?:\s+this\s+article)?)\s*[:].*$"),
    re.compile(r"(?i)^\s*(?:PRE[- ]SUBMISSION(?:\s+AUTHOR)?\s+PROOF|AUTHOR\s+PROOF(?:\s+PREVIEW)?|UNCORRECTED\s+PROOF|FOR\s+PEER\s+REVIEW\s+ONLY).*$"),
    re.compile(r"(?i)^\s*(?:medRxiv|bioRxiv)\s+preprint(?:\s+(?:doi\b|https?://|[:;.\-–—]|this\s+version|which\s+was\s+not\s+certified).*)?$"),
    re.compile(r"(?i)^.*\b(?:medRxiv|bioRxiv)\s+preprint\s+(?:doi\s*:|https?://|this\s+version\s+posted|which\s+was\s+not\s+certified).*$"),
    re.compile(r"(?i)^\s*(?:It\s+is\s+made\s+available\s+under\s+a|CC-BY(?:-NC(?:-ND)?)?\s+\d\.\d\s+International\s+license|The\s+copyright\s+holder\s+for\s+this\s+preprint|which\s+was\s+not\s+certified\s+by\s+peer\s+review|All\s+rights\s+reserved\.\s+No\s+reuse\s+allowed\s+without\s+permission).*$"),
    re.compile(r"(?i)^\s*Running\s+title\s*:.*$"),
    _BARE_YEAR_LINE_RE,  # orphan bare year lines (e.g. "2027.")
    # Note: bare page numbers are stripped geometrically in page top/bottom margins inside
    # blind_pdf_file() rather than globally here, so stacked LaTeX fraction denominators
    # (e.g. "\gamma / 2" extracted as "γ\n2") inside display equations are never deleted.
]
_VISUAL_LINE_DROP_PATTERNS: list[re.Pattern[str]] = [
    p for p in _LINE_DROP_PATTERNS if p is not _BARE_YEAR_LINE_RE
]


# Document sections and heading boundaries
# Single unified section-heading registry:
# - REFERENCES: irreversible end of Main Body (also optionally parsed into anonymized reference digest)
# - ADMIN_BLOCK: non-technical administrative/disclosure blocks (end cleanly at next SUBSTANTIVE_BODY heading!)
# - TECHNICAL_APPENDIX: technical proofs, supplementary materials, Online Resources, eMethods/eTables/eFigures
_SPACED_REF_HEADERS = "|".join(
    r"[^\S\r\n]+".join(header)
    for header in ("references", "bibliography")
)
_SPACED_ADMIN_HEADERS = "|".join(
    r"[^\S\r\n]+".join(header)
    for header in ("acknowledgments", "acknowledgements")
)
_SPACED_APPENDIX_HEADERS = r"[^\S\r\n]+".join("appendix")
_SPACED_TERMINAL_HEADERS = f"{_SPACED_REF_HEADERS}|{_SPACED_ADMIN_HEADERS}|{_SPACED_APPENDIX_HEADERS}"

_REFERENCES_HEADER_BODY = rf"(?:references|bibliography|{_SPACED_REF_HEADERS})"
_ADMIN_HEADER_BODY = (
    r"(?:"
    r"acknowledg(?:e)?ments?(?:\s+and\s+disclosure\s+of\s+funding)?|"
    r"funding(?:\s+(?:information|sources?|statement|and\s+acknowledg(?:e)?ments?))?|financial\s+support|"
    r"(?:credit\s+)?author(?:ship|s)?['’]?s?\s+contributions?(?:\s+statement)?|(?-i:CRediT)|"
    r"author\s+information|author\s+affiliations?|orcid\s+ids?|disclosures?|ethics\s+declaration|"
    r"publisher['’]s\s+note|disclaimer|open\s+access|rights\s+and\s+permissions|peer\s+review\s+history|"
    r"declaration\s+of\s+(?:generative\s+)?ai[^\n]{0,100}|"
    r"competing\s+interests?|"
    r"article\s+information|"
    r"statements?\s+and\s+declarations?(?:\s*\([^)\r\n]{0,60}\))?|"
    r"declarations?|"
    r"conflicts?\s+of\s+interest(?:\s*(?:/|and)\s*competing\s+interests?|\s+disclosures?|\s+statement)?|"
    r"declaration\s+of\s+(?:competing\s+|conflicting\s+)?interests?|"
    r"financial\s+disclosures?|"
    r"ethic(?:s|al)\s+approval(?:\s+and\s+(?:informed\s+)?consent(?:\s+to\s+participate)?)?|"
    r"consent\s+to\s+(?:participate|publish)|"
    r"use\s+of\s+(?:generative\s+)?artificial\s+intelligence(?:\s+(?:tools?|technologies?|in\s+(?:writing|drafting|manuscript|scientific\s+writing)[^\r\n]{0,40}))?|"
    r"(?:generative\s+)?ai\s+(?:disclosure|statement|assistance)(?:\s+and\s+(?:verification|oversight|governance|review))?|"
    r"ethics\s+statement|"
    r"impact\s+statement|"
    r"reproducibility\s+statement|"
    r"broader\s+impact|"
    r"artifact\s+appendix|"
    r"neurips\s+paper\s+checklist|"
    rf"{_SPACED_ADMIN_HEADERS}"
    r")"
)
_APPENDIX_HEADER_BODY = rf"(?:appendix\b|{_SPACED_APPENDIX_HEADERS})"

_TERMINAL_SECTION_RE = re.compile(
    r"(?im)^[^\S\r\n]*(?:(?:\d+(?:\.\d+)*|[IVX]+)\.?[^\S\r\n]*\r?\n[^\S\r\n]*)?"
    r"(?:#{1,4}[^\S\r\n]*|\*{2}[^\S\r\n]*|(?:\d+(?:\.\d+)*|[IVX]+)\.?[^\S\r\n]*)?"
    rf"(?P<header>(?:{_REFERENCES_HEADER_BODY}|{_ADMIN_HEADER_BODY}|{_APPENDIX_HEADER_BODY})"
    r"[^\S\r\n]*(?:\*{2})?[^\S\r\n]*[:.]?[^\S\r\n]*)\r?$"
)
_REFERENCES_SECTION_RE = re.compile(
    r"(?im)^[^\S\r\n]*(?:(?:\d+(?:\.\d+)*|[IVX]+)\.?[^\S\r\n]*\r?\n[^\S\r\n]*)?"
    r"(?:#{1,4}[^\S\r\n]*|\*{2}[^\S\r\n]*|(?:\d+(?:\.\d+)*|[IVX]+)\.?[^\S\r\n]*)?"
    rf"[■▪●◆]?[ ]*(?P<header>{_REFERENCES_HEADER_BODY}[^\S\r\n]*(?:\*{2})?[^\S\r\n]*[:.]?[^\S\r\n]*)\r?$"
)
_ADMIN_SECTION_RE = re.compile(
    r"(?im)^[^\S\r\n]*(?:(?:\d+(?:\.\d+)*|[IVX]+)\.?[^\S\r\n]*\r?\n[^\S\r\n]*)?"
    r"(?:#{1,4}[^\S\r\n]*|\*{2}[^\S\r\n]*|(?:\d+(?:\.\d+)*|[IVX]+)\.?[^\S\r\n]*)?"
    rf"[■▪●◆]?[ ]*(?P<header>{_ADMIN_HEADER_BODY}[^\S\r\n]*(?:\*{2})?[^\S\r\n]*[:.]?[^\S\r\n]*)\r?$"
)
_INLINE_REFERENCES_SECTION_RE = re.compile(
    r"(?m)^[^\S\r\n]*REFERENCES[:.]?[^\S\r\n]+\S"
)
_INLINE_ADMIN_SECTION_RE = re.compile(
    r"(?im)^[ ]*(?:#{1,5} *|\*\*|[■▪●◆] *|(?:\d+(?:\.\d+)*|[IVX]+)\.? +)?"
    r"(?:"
    r"(?:acknowledg(?:e)?ments?|(?:credit\s+)?author(?:ship|s)?['’]?s?\s+contributions?|"
    r"competing\s+interests?|conflicts?\s+of\s+interest(?:\s*(?:/|and)\s*competing\s+interests?|\s+disclosures?)?|"
    r"statements?\s+and\s+declarations?|publisher['’]s\s+note|rights\s+and\s+permissions|disclaimer)"
    r"(?=[ ,:/.\n])|"
    r"(?:funding(?:\s+(?:information|sources?|statement))?|financial\s+support|declarations?|"
    r"consent\s+to\s+(?:participate|publish)|ethic(?:s|al)\s+approval(?:\s+and\s+consent)?|"
    r"ai\s+assistance(?:\s+and\s+verification)?|open\s+access(?!\s+(?:toolkits?|reviews?)\b))"
    r"(?: *[:,.]| +(?=(?-i:[A-Z])|\[|(?:the\s+)?authors?\b|this\s+(?:article|work|study)\b))"
    r")"
)
_INLINE_SUBSTANTIVE_SECTION_RE = re.compile(
    r"(?im)^ *(?:#{1,4} *|\*\*)?(?P<header>(?:data\s+(?:and|&)\s+code|data|code)\s+availability"
    r"|adherence\s+to\s+reporting\s+guidelines|reporting\s+standards|availability\s+of\s+data(?:\s+and\s+materials?)?|(?:results?|methods?|discussion|conclusions?) *[:.])(?=[ :.\n])"
)
_ADMIN_PROSE = re.compile(
    r"(?im)^ *(?:this (?:work|study|project|research) (?:was|is) (?:funded|supported) by (?:the |a )?"
    r"(?=(?-i:[A-Z]))|members of (?:the )?(?=(?-i:[A-Z]))[^\n]{2,75}$|"
    r"a full list of [^\n]{1,80} consortium members|(?:the )?authors declare no conflicts? of interest|"
    r"additional declarations:|aff[iﬁ]liations$|afﬁliations$|(?:co +n +fl +i +c +t +o +f +i +n +t +e +r +e +s +t)$)"
)
AUDIT_PATTERNS["administrative_prose"] = _ADMIN_PROSE
AUDIT_PATTERNS["inline_admin"] = _INLINE_ADMIN_SECTION_RE
AUDIT_PATTERNS["admin_heading"] = re.compile(
    r"(?im)^ *(?:[■▪●◆] *)?(?:acknowledg(?:e)?ments?|funding(?: +information)?|financial +support|"
    r"(?:credit +)?author(?:ship|s)?['’]?s? +contributions?(?: +statement)?|author +information|"
    r"orcid +ids?|competing +interests?|conflicts? +of +interest|statements? +and +declarations|"
    r"declarations|ethic(?:s|al) +approval|consent +to +(?:publish|participate)|(?-i:CRediT)|publisher['’]s +note|disclaimer|rights +and +permissions) *[:.]? *$"
)
_SUBSTANTIVE_SECTION_RE = re.compile(
    r"(?im)^[^\S\r\n]*(?:#{1,4}[^\S\r\n]*|\*{2}[^\S\r\n]*)?"
    r"(?:(?:\d+(?:\.\d+)*|[IVX]+)\.?[^\S\r\n]+)?"
    r"(?P<header>(?:"
    r"introduction|background|objective(?:s)?|methods?|materials? +and +methods?|methodology|"
    r"patients? +and +methods?|study +design|data +sources?|statistical +analysis|"
    r"experimental +setup|experiments?|evaluation|results?|main +results?|findings?|"
    r"sensitivity +analys(?:is|es)|discussion|limitations?|conclusions?|clinical +implications?|"
    r"key +points|summary|related +work|problem +formulation|analysis|theory|ablation(?: +stud(?:y|ies))?|"
    r"data +(?:(?:and|&) +code +)?availability|code +availability|availability +of +data(?: +and +materials?)?"
    r")(?: +[A-Za-z0-9\-/()&,]{1,30}){0,4}[^\S\r\n]*(?:\*{2})?[^\S\r\n]*[:.]?[^\S\r\n]*)\r?$"
)
_NUMBERED_SUBSTANTIVE_SECTION_RE = re.compile(
    r"(?m)^[^\S\r\n]*(?:#{1,4}[^\S\r\n]*|\*{2}[^\S\r\n]*)?"
    r"(?:\d+\.\d+(?:\.\d+)*\.?|(?:\d+|[IVX]+)\.)[^\S\r\n]+(?P<header>[A-Z][A-Za-z0-9\- /,()&]{2,80}?)"
    r"[^\S\r\n]*(?:\*{2})?[^\S\r\n]*\r?$"
)

# Abstract header detector. The LNCS run-in form "Abstract. We ..." is matched case-sensitively
# so a wrapped body line starting with "abstract. " is never taken as the heading.
_ABSTRACT_RE = re.compile(
    r"(?im)^(?:#{1,4}\s*|\*{2}\s*)?"
    r"(?:abstract(?:\*{2})?\s*(?:[—–:\-]\s*|\n|$)|(?-i:Abstract|ABSTRACT)\.\s+)"
)

_STRUCTURED_ABSTRACT_HEADING_RE = re.compile(
    r"(?i)^(?:#{1,4}\s*|\*{2}\s*)?"
    r"(?:Importance|Objective|Objectives|Background|Purpose|"
    r"Design,\s+Setting,\s+and\s+Participants|Design|Setting|Participants|"
    r"Exposures?|Interventions?|Main\s+Outcomes?\s+and\s+Measures?|"
    r"Methods?|Results?|Findings?|Conclusions?(?:\s+and\s+Relevance)?|"
    r"Meaning|Key\s+Points|Question|Trial\s+Registration)"
    r"\s*(?:\*{2})?\s*[:.]?(?:\s+|$)"
)
_RESEARCH_LETTER_START_RE = re.compile(
    r"(?i)^\s*(?:#{1,4}\s*|\*{2}\s*)?(?:To\s+the\s+Editor|Dear\s+Editor|Key\s+Points|Importance\s*[:.]|Objective\s*[:.]|Background\s*[:.])"
)
_BYLINE_DEGREE_RE = re.compile(
    r"\b(?:MD|PhD|MPH|MS|MSc|PharmD|DrPH|MBBS|DO|RN|ScD|FACC|FACP|FRCP)\b"
)
_BYLINE_AFFIL_RE = re.compile(
    r"(?i)(?:@|orcid|department\s+of|division\s+of|school\s+of|university|hospital|institute\s+of|medical\s+center|monitoring\s+centre|corresponding\s+author)"
)

_AFFILIATION_BLOCK = re.compile(
    r"(?im)^(?:1(?=[A-Z])[^\n]{0,170}(?:university|school|dept|department|institute|hospital|centre|center)"
    r"[^\n]*(?:\n(?!\n)[^\n]+){0,15}\n+)?(?:†[^\n]+\n+)?"
    r"^corresponding author *:[\s\S]{1,600}?^email *:[^\n]+$|"
    r"^1[A-Z][^\n]{0,140}(?:university|school|department|institute|hospital|centre|center)"
    r"[^\n]*(?:\n\d+[A-Z][^\n]*){1,20}"
)

_TECHNICAL_APPENDIX_HEADER_RE = re.compile(
    r"(?im)^[^\S\r\n]*(?:(?:#{1,4}|\*{2})[^\S\r\n]*)?"
    r"(?P<header>(?:"
    r"appendix(?:[^\S\r\n]+(?-i:[A-Z0-9]+)(?:\.\d+)*)?(?:[^\S\r\n]*[:.\-–—][^\S\r\n]*[^\r\n]+)?|"
    r"(?:electronic[^\S\r\n]+)?supplementary[^\S\r\n]+(?:material(?:s)?|information|appendix|methods?|tables?|figures?|results?|notes?|data)(?:[^\S\r\n]*[:.\-–—][^\S\r\n]*[^\r\n]+)?|"
    r"online[^\S\r\n]+(?:resource|supplement)(?:[^\S\r\n]+\d+)?(?:[^\S\r\n]*[:.\-–—][^\S\r\n]*[^\r\n]+)?|"
    r"(?-i:eMethods|eAppendix|eResults|eTable|eFigure)(?:[^\S\r\n]+\d+[A-Za-z]?)?(?:[^\S\r\n]*[:.\-–—][^\S\r\n]*[^\r\n]+)?|"
    r"(?-i:[A-Z])(?:\.\d+)?\.?[^\S\r\n]+(?:proofs?|additional|extended|technical|algorithm|ablation|experiment|hyperparameter|detail|setup|preliminar)[^\r\n]{0,80}"
    r"))\r?$"
)

_NON_TECHNICAL_TERMINAL_PREFIXES = (
    "references",
    "bibliography",
    "r e f e r e n c e s",
    "b i b l i o g r a p h y",
    "acknowledg",
    "a c k n o w l e d g",
    "funding",
    "author contribution",
    "authors' contribution",
    "author's contribution",
    "competing interest",
    "article information",
    "statement and declaration",
    "statements and declarations",
    "declaration",
    "conflict of interest",
    "conflicts of interest",
    "financial disclosure",
    "ethics approval",
    "ethical approval",
    "consent to participate",
    "consent to publish",
    "use of artificial intelligence",
    "use of generative artificial intelligence",
    "ai disclosure",
    "ai statement",
    "ai assistance",
    "generative ai",
    "ethics statement",
    "impact statement",
    "broader impact",
    "reproducibility statement",
    "artifact appendix",
    "neurips paper checklist",
)


# Front matter interleaved with structured abstracts
_FRONT_HEADER = re.compile(
    r"(?i)^(?:Authors?\s*:|Affiliations?\s*:|Running\s+title\s*:|Corresponding\s+author\s*:|"
    r"Statements?\s+and\s+Declarations?\b|Funding\b|Competing\s+interests?\b|"
    r"Conflicts?\s+of\s+interest\b|Ethic(?:s|al)\s+approval\b|"
    r"Consent\s+to\s+(?:participate|publish)\b|Authors?['’]?\s+contributions?\b|"
    r"Acknowledg(?:e)?ments?\b|"
    r"Article\s+information\b)"
)
_FRONT_NOISE = re.compile(
    r"(?i)^(?:CC-BY\b|It\s+is\s+made\s+available\s+under\b|The\s+copyright\s+holder\b|"
    r"\d+\s*[A-Z][a-z]+.*(?:Centre|Center|Unit|Institute|University|Department|Hospital|School|College))"
)
_ADMIN_BOILERPLATE = re.compile(
    r"(?i)\b(?:no\s+funding|not\s+applicable|none\s+to\s+declare|"
    r"all\s+authors\s+(?:participated|contributed|read|approved)|"
    r"reasonable\s+request|grant\s+(?:number|no\.?)|indebted\s+to|"
    r"declare\s+(?:no\s+)?(?:competing|conflicting)|ethics\s+committee|"
    r"institutional\s+review\s+board|informed\s+consent|corresponding\s+author)\b"
)


# Bibliography entries and title extraction
_REF_ENTRY_SPLIT_RE = re.compile(r"(?m)^(?=\s*(?:\[\d{1,3}\]|\d{1,3}\.)\s+\S)")
_REF_YEAR_PAREN_RE = re.compile(r"\((?:19|20)\d{2}[a-z]?\)\.?\s+")
_REF_TRAILING_JOURNAL_RE = re.compile(
    r"\.\s*(?:[A-Z][A-Za-z0-9&\-.\s]{1,50}\.?\s*)?(?:19|20)\d{2}\s*[;:,].*$|"
    r"\b(?:doi\s*:|https?://|PMID\s*:|PMCID\s*:|arXiv\s*:|Accessed\s+).*$",
    re.IGNORECASE,
)


# Figure captions, badges and page geometry
_PAGE0_CAPTION_RE = re.compile(r"^(?:Figure|Fig\.?|Table)\s*1\s*(?:[:.\-–—]|$)", re.I)
_ANY_CAPTION_RE = re.compile(r"^(?:Figure|Fig\.?|Table)\s*\d+\s*(?:[:.\-–—]|$)", re.I)
_INTRO_OR_ABSTRACT_RE = re.compile(r"^(?:#{1,4}\s*)?(?:abstract\b|1\.?\s+introduction\b|I\.?\s+introduction\b)", re.I)
_BADGE_SHORT_TEXT_RE = re.compile(r"(?i)\b(?:results?\s+(?:reproduced|replicated)|acm|ieee|usenix)\b")
_PREAMBLE_AUTHOR_HINT_RE = re.compile(
    r"(?i)(?:@|university|institute|college|department|school|laboratory|lab\b|research|"
    r"google|microsoft|meta|nvidia|intel|amd|amazon|apple|ibm|equal\s+contribution|"
    r"correspond(?:ing|ence)|https?://|github\.com)"
)

_EVIDENCE_CAPTION_RE = re.compile(
    r"^(?:Figure|Fig\.?|Table|eFigure|eTable)\s*\d+[A-Za-z]?(?:\s*[:.|–—\-]\s*|\s+[A-Z0-9]|\s*$)",
    re.I,
)


# Evidence protected from model-suggested redactions
_PROTECTED_SPAN = re.compile(
    r"(?i)[#|%\t=<>±≤≥]|\d[.,]\d|\b(?:table|figure|fig|abstract|introduction|background|methods?|"
    r"methodology|results?|discussion|conclusions?|limitations?|experiments?|evaluation|references|"
    r"accuracy|precision|recall|AUROC|AUC|F1|sensitivity|specificity|confidence interval|odds ratio|"
    r"hazard ratio|data (?:and code )?availability|code availability|dataset|toolkit|checklist|"
    r"placeholder zeros|drug safety|clinicaltrials\.gov|FAERS|VigiBase|UK Biobank|GEO|GSE\d*|"
    r"ChatGPT\S*|Claude|Gemini|DeepSeek|PyTorch|scikit-learn|registry|biobank|"
    r"CONSORT|PRISMA|STROBE|random forest|linear regression|machine learning|main body|GPT-\d\S*|Llama-\d\S*)\b|\[(?:REDACTED|AUTHOR|INSTITUTION|VENUE|Paper_\d+)\]"
)
