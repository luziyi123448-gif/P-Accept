"""Render masked pages and caption-anchored evidence for offline review."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf

from .extract import (
    _collect_page0_visuals,
    _detect_pdf_title_and_authors,
    _extract_names_from_preamble,
    _is_terminal_heading,
    _margin_number_lines,
)
from .patterns import (
    AUDIT_PATTERNS,
    _ANY_CAPTION_RE,
    _BADGE_SHORT_TEXT_RE,
    _EVIDENCE_CAPTION_RE,
    _INTRO_OR_ABSTRACT_RE,
    _PAGE0_CAPTION_RE,
    _PREAMBLE_AUTHOR_HINT_RE,
    _REFERENCES_SECTION_RE,
    _TERMINAL_SECTION_RE,
    _VISUAL_LINE_DROP_PATTERNS,
    _WRAPPED_URL_RE,
)
from .sanitize import (
    _author_pattern,
    _looks_like_banner_or_venue,
    _looks_like_copyright_or_footer,
)


@dataclass
class _Page0Context:
    page: pymupdf.Page
    w_pt: float
    h_pt: float
    text_blocks: list[tuple[pymupdf.Rect, str]]
    figure_prims: list[pymupdf.Rect]
    table_prims: list[pymupdf.Rect]
    copyright_rects: list[pymupdf.Rect]
    forbidden_rects: list[pymupdf.Rect]
    caption_blocks: list[tuple[pymupdf.Rect, str]]
    abstract_y0: float | None
    author_end_y1: float | None


def _page_text_blocks(page: pymupdf.Page) -> list[tuple[pymupdf.Rect, str]]:
    return [
        (pymupdf.Rect(float(b[0]), float(b[1]), float(b[2]), float(b[3])), str(b[4]).strip())
        for b in (page.get_text("blocks") or [])
        if len(b) >= 7 and b[6] == 0 and str(b[4]).strip()
    ]


def _extract_pdf_known_authors(
    doc: pymupdf.Document,
    p0_blocks: list[tuple[pymupdf.Rect, str]],
    first_visual_y0: float | None,
) -> list[str]:
    """Collect deduplicated author names from PDF metadata and Page 0 pre-figure preamble."""
    meta_title, names = _detect_pdf_title_and_authors(doc)
    abs_y0 = min((r.y0 for r, txt in p0_blocks if re.match(r"^(?:#{1,4}\s*)?abstract\b", txt, re.I)), default=None)
    if abs_y0 is not None:
        cutoff_y = min(abs_y0, first_visual_y0) if first_visual_y0 is not None else abs_y0
        preamble_lines = [
            ln.strip()
            for r, txt in sorted(p0_blocks, key=lambda item: (item[0].y0, item[0].x0))
            if r.y1 <= cutoff_y + 4.0
            for ln in txt.splitlines()
            if ln.strip()
        ]
        if len(preamble_lines) > 1:
            names.extend(_extract_names_from_preamble("\n".join(preamble_lines[1:]), title=meta_title))

    deduped: list[str] = []
    seen: set[str] = set()
    for n in names:
        norm = " ".join(n.split())
        if len(norm) >= 5 and norm.lower() not in seen:
            seen.add(norm.lower())
            deduped.append(norm)
    return deduped


def _mask_pdf_rects_on_image(
    draw: Any,
    rects: list[pymupdf.Rect],
    clip_rect: pymupdf.Rect,
    img_size: tuple[int, int],
) -> None:
    """Paint white boxes over PDF-space rects mapped into a clipped image."""
    img_w, img_h = img_size
    sx = float(img_w) / max(float(clip_rect.width), 1.0)
    sy = float(img_h) / max(float(clip_rect.height), 1.0)
    for r in rects:
        inter = pymupdf.Rect(r) & clip_rect
        if inter.is_empty:
            continue
        x0 = max(0, int((inter.x0 - clip_rect.x0) * sx) - 2)
        y0 = max(0, int((inter.y0 - clip_rect.y0) * sy) - 2)
        x1 = min(img_w, int((inter.x1 - clip_rect.x0) * sx) + 2)
        y1 = min(img_h, int((inter.y1 - clip_rect.y0) * sy) + 2)
        if x1 > x0 and y1 > y0:
            draw.rectangle([x0, y0, x1, y1], fill="white")


def _mask_technical_standards(txt: str) -> str:
    txt = re.sub(r"(?i)\bIEEE\s*[- ]?\s*754\b", lambda m: "F" * len(m.group(0)), txt)
    return re.sub(r"(?i)\bIEEE\s*[- ]?\s*802\.\d+[a-z]*\b", lambda m: "S" * len(m.group(0)), txt)


def _collect_sensitive_text_rects(
    page: pymupdf.Page,
    clip_rect: pymupdf.Rect,
    *,
    author_pats: list[re.Pattern[str]],
) -> tuple[list[pymupdf.Rect], list[pymupdf.Rect]]:
    """Return (all_sensitive_text_rects, badge_specific_text_rects) inside `clip_rect`."""
    lines_by_key: dict[tuple[int, int], list[tuple[pymupdf.Rect, str]]] = {}
    for w in page.get_text("words", clip=clip_rect) or []:
        if len(w) >= 8:
            lines_by_key.setdefault((int(w[5]), int(w[6])), []).append(
                (pymupdf.Rect(float(w[0]), float(w[1]), float(w[2]), float(w[3])), str(w[4]))
            )

    blocks_by_id: dict[int, list[list[tuple[pymupdf.Rect, str]]]] = {}
    for (bno, _), wlist in sorted(lines_by_key.items()):
        blocks_by_id.setdefault(bno, []).append(wlist)

    redact_rects: list[pymupdf.Rect] = []
    badge_rects: list[pymupdf.Rect] = []
    scan_pats = [*AUDIT_PATTERNS.values(), *author_pats]
    award_pat = AUDIT_PATTERNS["award_or_decision"]

    def _scan_indexed(text: str, entries: list[tuple[int, int, pymupdf.Rect]], patterns: list[re.Pattern[str]]) -> None:
        masked = _mask_technical_standards(text)
        for pat in patterns:
            for m in pat.finditer(masked):
                matched = [r for ws, we, r in entries if we > m.start() and ws < m.end()]
                redact_rects.extend(matched)
                if pat is award_pat:
                    badge_rects.extend(matched)

    for line_items in blocks_by_id.values():
        block_entries: list[tuple[int, int, pymupdf.Rect]] = []
        block_parts: list[str] = []
        cursor = 0
        for wlist in line_items:
            line_entries: list[tuple[int, int, pymupdf.Rect]] = []
            line_parts: list[str] = []
            lcur = 0
            line_union = pymupdf.Rect()
            for idx, (wr, wt) in enumerate(wlist):
                if idx > 0:
                    line_parts.append(" ")
                    lcur += 1
                    cursor += 1
                line_parts.append(wt)
                line_entries.append((lcur, lcur + len(wt), wr))
                block_entries.append((cursor, cursor + len(wt), wr))
                line_union |= wr
                lcur += len(wt)
                cursor += len(wt)

            line_txt = "".join(line_parts)
            line_chk = _mask_technical_standards(line_txt).strip()
            if any(p.match(line_chk) for p in _VISUAL_LINE_DROP_PATTERNS):
                redact_rects.append(line_union)
                if award_pat.search(line_txt) or _BADGE_SHORT_TEXT_RE.search(line_txt):
                    badge_rects.append(line_union)
            else:
                _scan_indexed(line_txt, line_entries, scan_pats)
                if len(line_chk) <= 60 and _BADGE_SHORT_TEXT_RE.search(line_chk):
                    badge_rects.append(line_union)

            block_parts.extend((line_txt, "\n"))
            cursor += 1

        if len(line_items) > 1:
            _scan_indexed("".join(block_parts), block_entries, [*scan_pats, _WRAPPED_URL_RE])

    return redact_rects, badge_rects


def _find_interior_badge_rects(
    page: pymupdf.Page,
    badge_text_rects: list[pymupdf.Rect],
    blocked_digests: set[bytes],
) -> list[pymupdf.Rect]:
    """Identify graphical/vector badges on interior pages while preserving real figures."""
    w_pt = float(page.rect.width) or 612.0
    h_pt = float(page.rect.height) or 792.0
    caption_rects = [r for r, txt in _page_text_blocks(page) if _ANY_CAPTION_RE.match(txt)]

    visual_cands: list[tuple[pymupdf.Rect, bytes | None]] = [
        (pymupdf.Rect(im["bbox"]), im.get("digest"))
        for im in (page.get_image_info(hashes=True) or [])
        if pymupdf.Rect(im["bbox"]).width >= 10 and pymupdf.Rect(im["bbox"]).height >= 10
    ] + [
        (pymupdf.Rect(dr), None)
        for dr in (page.cluster_drawings(x_tolerance=6, y_tolerance=6) or [])
        if pymupdf.Rect(dr).width >= 12 and pymupdf.Rect(dr).height >= 12
    ]

    to_mask: list[pymupdf.Rect] = []
    for r, digest in visual_cands:
        is_badge_sized = r.width <= 0.35 * w_pt and r.height <= 0.30 * h_pt
        if digest and is_badge_sized and digest in blocked_digests:
            to_mask.append(r)
            continue
        if is_badge_sized and any((r + (-36, -36, 36, 36)).intersects(br) for br in badge_text_rects):
            to_mask.append(r)
            continue
        is_small_icon = (
            r.width <= 0.22 * w_pt and r.height <= 0.16 * h_pt and (r.width * r.height) <= 0.025 * w_pt * h_pt
        )
        in_extended_edge = r.y1 < 0.16 * h_pt or r.y0 > 0.84 * h_pt or r.x1 < 0.12 * w_pt or r.x0 > 0.88 * w_pt
        if is_small_icon and in_extended_edge:
            in_tight_top_bottom = r.y1 < 0.13 * h_pt or r.y0 > 0.87 * h_pt
            near_caption = (not in_tight_top_bottom) and any((c + (-24, -90, 24, 50)).intersects(r) for c in caption_rects)
            near_large_fig = any(
                (other is not r)
                and (other.width >= 0.25 * w_pt or other.height >= 0.18 * h_pt)
                and (other + (-24, -24, 24, 24)).intersects(r)
                for other, _ in visual_cands
            )
            if not near_caption and not near_large_fig:
                to_mask.append(r)
    return to_mask


def _merge_rect_cluster(
    seeds: list[pymupdf.Rect],
    candidates: list[pymupdf.Rect],
    *,
    gap_x: float = 24.0,
    gap_y: float = 28.0,
) -> tuple[list[pymupdf.Rect], pymupdf.Rect]:
    """Transitively expand `seeds` with nearby `candidates` and return (members, union_rect)."""
    linked = list(seeds)
    union = pymupdf.Rect(seeds[0])
    for s in seeds[1:]:
        union |= s
    changed = True
    while changed:
        changed = False
        for c in candidates:
            if c not in linked and (union + (-gap_x, -gap_y, gap_x, gap_y)).intersects(c):
                linked.append(c)
                union |= c
                changed = True
    return linked, union


def _crop_passes_page0_guardrails(
    ctx: _Page0Context,
    crop: pymupdf.Rect,
    allowed_caption: pymupdf.Rect | None,
    linked_visuals: list[pymupdf.Rect],
) -> bool:
    """Enforce fail-closed Page 0 figure crop boundaries."""
    if crop.width < 0.22 * ctx.w_pt or crop.height < 0.08 * ctx.h_pt or (crop.width * crop.height) < 0.02 * ctx.w_pt * ctx.h_pt:
        return False
    if crop.width > 0.94 * ctx.w_pt and crop.height > 0.72 * ctx.h_pt:
        return False
    if crop.y0 < 0.08 * ctx.h_pt or crop.y1 > 0.90 * ctx.h_pt:
        return False
    if crop.y1 > 0.65 * ctx.h_pt:
        for cr in ctx.copyright_rects:
            if (cr + (-24, -24, 24, 24)).intersects(crop):
                return False
            if crop.y1 > 0.78 * ctx.h_pt and min(crop.x1, cr.x1) > max(crop.x0, cr.x0) - 20:
                return False
    if any((fr + (-4, -4, 4, 4)).intersects(crop) for fr in ctx.forbidden_rects):
        return False

    for br, btxt in ctx.text_blocks:
        if allowed_caption is not None and br == allowed_caption:
            continue
        br_in = br & ctx.page.rect
        inside_visual = (
            len(btxt) < 120
            and not _INTRO_OR_ABSTRACT_RE.match(btxt)
            and any(
                not (vr & br_in).is_empty and ((vr & br_in).get_area() / max(br_in.get_area(), 1.0)) >= 0.60
                for vr in linked_visuals
            )
        )
        if inside_visual:
            continue
        inter = br & crop
        if not inter.is_empty and inter.width >= 40.0 and inter.height >= 6.0 and (len(btxt) >= 120 or _INTRO_OR_ABSTRACT_RE.match(btxt)):
            return False
    return True


def _build_page0_context(
    page: pymupdf.Page,
    author_pats: list[re.Pattern[str]],
    text_blocks: list[tuple[pymupdf.Rect, str]],
    visuals: tuple[list[pymupdf.Rect], list[pymupdf.Rect]],
) -> _Page0Context:
    w_pt, h_pt = float(page.rect.width) or 612.0, float(page.rect.height) or 792.0
    fig_prims, tbl_prims = visuals
    top_banner_y, footer_y = 0.08 * h_pt, 0.90 * h_pt
    substantial = [r for r in (fig_prims + tbl_prims) if r.width >= 0.20 * w_pt and r.height >= 0.07 * h_pt]

    copyright_rects = [
        r
        for r, txt in text_blocks
        if (r.y0 > 0.65 * h_pt and (_looks_like_copyright_or_footer(txt) or _looks_like_banner_or_venue(txt)))
        or (r.y0 > 0.78 * h_pt and bool(_PREAMBLE_AUTHOR_HINT_RE.search(txt)))
    ]
    abstract_y0 = min(
        (r.y0 for r, txt in text_blocks if r.y0 >= top_banner_y and _INTRO_OR_ABSTRACT_RE.match(txt)),
        default=None,
    )
    caption_blocks = [
        (r, txt)
        for r, txt in text_blocks
        if top_banner_y <= r.y0 and r.y1 <= footer_y and _PAGE0_CAPTION_RE.match(txt)
        and not (r.y0 > 0.65 * h_pt and _looks_like_copyright_or_footer(txt))
    ]
    caption_set = {id(r) for r, _ in caption_blocks}

    preamble_limit = abstract_y0 if abstract_y0 is not None else 0.40 * h_pt
    first_visual_y0 = min((r.y0 for r in substantial), default=preamble_limit)
    forbidden_rects = [r for r, _ in text_blocks if r.y1 <= top_banner_y or r.y0 >= footer_y] + copyright_rects
    author_end_y1: float | None = None
    for r, txt in sorted(text_blocks, key=lambda item: (item[0].y0, item[0].x0)):
        if r.y0 >= preamble_limit or id(r) in caption_set:
            continue
        if any((vp + (-8, -8, 8, 8)).intersects(r) for vp in substantial):
            continue
        if r.y1 <= first_visual_y0 + 4.0 or _PREAMBLE_AUTHOR_HINT_RE.search(txt) or any(p.search(txt) for p in author_pats):
            forbidden_rects.append(r)
            author_end_y1 = r.y1 if author_end_y1 is None else max(author_end_y1, r.y1)

    return _Page0Context(
        page=page, w_pt=w_pt, h_pt=h_pt, text_blocks=text_blocks,
        figure_prims=fig_prims, table_prims=tbl_prims,
        copyright_rects=copyright_rects, forbidden_rects=forbidden_rects,
        caption_blocks=caption_blocks, abstract_y0=abstract_y0, author_end_y1=author_end_y1,
    )


def _render_verified_page0_crop(
    ctx: _Page0Context,
    union_r: pymupdf.Rect,
    cap_r: pymupdf.Rect | None,
    linked: list[pymupdf.Rect],
    *,
    dpi: int,
    author_pats: list[re.Pattern[str]],
) -> Any | None:
    from PIL import Image, ImageDraw

    crop = pymupdf.Rect(
        max(0.0, union_r.x0 - 4.0), max(0.0, union_r.y0 - 4.0),
        min(ctx.w_pt, union_r.x1 + 4.0), min(ctx.h_pt, union_r.y1 + 4.0),
    )
    if not _crop_passes_page0_guardrails(ctx, crop, cap_r, linked):
        return None
    pix = ctx.page.get_pixmap(dpi=dpi, clip=crop)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    redact_rects, _ = _collect_sensitive_text_rects(ctx.page, crop, author_pats=author_pats)
    _mask_pdf_rects_on_image(ImageDraw.Draw(img), redact_rects, crop, img.size)
    return img


def _find_caption_anchored_crop(
    ctx: _Page0Context,
    *,
    dpi: int,
    author_pats: list[re.Pattern[str]],
) -> Any | None:
    ordered = sorted(
        ctx.caption_blocks,
        key=lambda item: (1 if item[1].lower().startswith("table") else 0, item[0].y0, item[0].x0),
    )
    for cap_r, cap_txt in ordered:
        is_table = cap_txt.lower().startswith("table")
        is_wide = cap_r.width > 0.50 * ctx.w_pt or (cap_r.x0 < 0.42 * ctx.w_pt and cap_r.x1 > 0.58 * ctx.w_pt)
        x_lo = 0.0 if is_wide else max(0.0, cap_r.x0 - 36.0, 0.45 * ctx.w_pt if cap_r.x0 >= 0.46 * ctx.w_pt else 0.0)
        x_hi = ctx.w_pt if is_wide else min(ctx.w_pt, cap_r.x1 + 36.0, 0.55 * ctx.w_pt if cap_r.x1 <= 0.54 * ctx.w_pt else ctx.w_pt)
        col_prims = [
            p for p in ((ctx.figure_prims + ctx.table_prims) if is_table else ctx.figure_prims)
            if p.x1 > x_lo + 10 and p.x0 < x_hi - 10 and (is_wide or not (p.x0 < x_lo - 40 and p.x1 > x_hi + 40))
        ]
        for direction in (("above", "below") if is_table else ("above",)):
            seeds = [
                p for p in col_prims
                if (
                    -10.0 <= (cap_r.y0 - p.y1) <= 0.10 * ctx.h_pt
                    if direction == "above"
                    else -10.0 <= (p.y0 - cap_r.y1) <= 0.08 * ctx.h_pt
                )
            ]
            if not seeds:
                continue
            scoped = [p for p in col_prims if (p.y1 <= cap_r.y0 + 10.0 if direction == "above" else p.y0 >= cap_r.y1 - 10.0)]
            linked, union = _merge_rect_cluster(seeds, scoped)
            img = _render_verified_page0_crop(ctx, union | cap_r, cap_r, linked, dpi=dpi, author_pats=author_pats)
            if img is not None:
                return img
    return None


def _find_teaser_crop(
    ctx: _Page0Context,
    *,
    dpi: int,
    author_pats: list[re.Pattern[str]],
) -> Any | None:
    if ctx.abstract_y0 is None or ctx.author_end_y1 is None or (ctx.abstract_y0 - ctx.author_end_y1) < 0.11 * ctx.h_pt:
        return None
    teaser_prims = sorted(
        (p for p in ctx.figure_prims if p.y0 >= max(0.08 * ctx.h_pt, ctx.author_end_y1 + 4.0) and p.y1 <= ctx.abstract_y0 - 4.0),
        key=lambda r: (r.y0, r.x0),
    )
    clusters: list[tuple[list[pymupdf.Rect], pymupdf.Rect]] = []
    seen_ids: set[int] = set()
    for p in teaser_prims:
        if id(p) in seen_ids:
            continue
        cl, cu = _merge_rect_cluster([p], teaser_prims)
        seen_ids.update(id(x) for x in cl)
        if cu.width >= 0.25 * ctx.w_pt and cu.height >= 0.09 * ctx.h_pt:
            clusters.append((cl, cu))
    if len(clusters) != 1:
        return None
    cl, cu = clusters[0]
    cap_match = next(
        (cr for cr, _ in ctx.caption_blocks if -8.0 <= (cr.y0 - cu.y1) <= 36.0 and cr.y1 <= ctx.abstract_y0),
        None,
    )
    return _render_verified_page0_crop(ctx, cu | cap_match if cap_match else cu, cap_match, cl, dpi=dpi, author_pats=author_pats)


def _extract_page0_blind_figure(
    page: pymupdf.Page,
    *,
    dpi: int = 110,
    author_pats: list[re.Pattern[str]] = (),
    text_blocks: list[tuple[pymupdf.Rect, str]] | None = None,
    visuals: tuple[list[pymupdf.Rect], list[pymupdf.Rect]] | None = None,
) -> Any | None:
    """Fail-closed extraction of a clean Figure 1 / Table 1 / pre-Abstract teaser from Page 0."""
    w_pt, h_pt = float(page.rect.width) or 612.0, float(page.rect.height) or 792.0
    blocks = _page_text_blocks(page) if text_blocks is None else text_blocks
    vis = _collect_page0_visuals(page, w_pt, h_pt) if visuals is None else visuals
    ctx = _build_page0_context(page, author_pats, blocks, vis)
    return (
        _find_caption_anchored_crop(ctx, dpi=dpi, author_pats=author_pats)
        or _find_teaser_crop(ctx, dpi=dpi, author_pats=author_pats)
    )


def _paste_tile_preserve_aspect(im: Any, tw: int, th: int) -> Any:
    """Resize `im` cleanly into a `(tw, th)` white tile without stretching cropped aspect ratios."""
    from PIL import Image

    if im.width == tw and im.height == th:
        return im
    tile = Image.new("RGB", (tw, th), "white")
    scale = min(float(tw) / max(im.width, 1), float(th) / max(im.height, 1))
    nw, nh = max(1, int(round(im.width * scale))), max(1, int(round(im.height * scale)))
    tile.paste(im.resize((nw, nh), Image.Resampling.LANCZOS), ((tw - nw) // 2, (th - nh) // 2))
    return tile


def _blocked_image_digests(doc: pymupdf.Document, scan_pages: int) -> set[bytes]:
    """Block small first-page images and repeated logos on interior pages."""
    page0_digests: set[bytes] = set()
    digest_pages: Counter[bytes] = Counter()
    for pidx in range(scan_pages):
        p = doc[pidx]
        pw, ph = float(p.rect.width) or 612.0, float(p.rect.height) or 792.0
        seen_on_p = {
            im["digest"]
            for im in (p.get_image_info(hashes=True) or [])
            if im.get("digest") and pymupdf.Rect(im["bbox"]).width <= 0.35 * pw and pymupdf.Rect(im["bbox"]).height <= 0.30 * ph
        }
        if pidx == 0:
            page0_digests = seen_on_p
        for dig in seen_on_p:
            digest_pages[dig] += 1
    return page0_digests | {dig for dig, cnt in digest_pages.items() if cnt >= 2}


def _terminal_position(page: pymupdf.Page, pattern: re.Pattern[str]) -> tuple[float | None, bool]:
    """Return the cutoff in PDF points. A left column takes precedence over the right."""
    w_pt = float(page.rect.width) or 612.0
    blocks = page.get_text("blocks")
    left_prose = sum(
        1 for b in blocks
        if len(b) >= 7 and b[6] == 0 and float(b[0]) < 0.45 * w_pt and float(b[2]) < 0.56 * w_pt and len(str(b[4]).strip()) >= 80
    )
    right_prose = sum(
        1 for b in blocks
        if len(b) >= 7 and b[6] == 0 and float(b[0]) > 0.46 * w_pt and len(str(b[4]).strip()) >= 80
    )
    is_two_col = left_prose >= 2 and right_prose >= 2

    ref_y_pt: float | None = None
    ref_right_only = False
    for b in blocks:
        if len(b) < 7 or b[6] != 0:
            continue
        btxt = str(b[4]).strip()
        if any(_is_terminal_heading(btxt, m) for m in pattern.finditer(btxt)):
            y0_pt = float(b[1])
            in_right = is_two_col and float(b[0]) >= 0.46 * w_pt
            if ref_y_pt is None or (not in_right and ref_right_only) or (in_right == ref_right_only and y0_pt < ref_y_pt):
                ref_y_pt, ref_right_only = y0_pt, in_right
    return ref_y_pt, ref_right_only


def _masked_interior_page(
    page: pymupdf.Page, dpi: int, author_pats: list[re.Pattern[str]], blocked_digests: set[bytes],
    term_y0_frac: float | None, term_right_col_only: bool,
) -> Any:
    from PIL import Image, ImageDraw

    pix = page.get_pixmap(dpi=dpi)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    w, h = img.size
    draw = ImageDraw.Draw(img)

    # Mask sensitive text & interior badges before outer-margin masks
    redact_rects, badge_text_rects = _collect_sensitive_text_rects(
        page, page.rect, author_pats=author_pats
    )
    badge_visual_rects = _find_interior_badge_rects(page, badge_text_rects, blocked_digests)
    line_number_rects = list(_margin_number_lines(page).values())
    _mask_pdf_rects_on_image(draw, [*redact_rects, *badge_visual_rects, *line_number_rects], page.rect, (w, h))

    # Mask running headers/footers and side margins (line numbers / marginalia)
    draw.rectangle([0, 0, w, int(0.09 * h)], fill="white")
    draw.rectangle([0, int(0.91 * h), w, h], fill="white")
    draw.rectangle([0, 0, int(0.06 * w), h], fill="white")
    draw.rectangle([int(0.94 * w), 0, w, h], fill="white")

    # Mask any mid-page Acknowledgments / References / Appendix region and stop afterward
    if term_y0_frac is not None:
        cut_px = max(int(0.09 * h), int((term_y0_frac - 0.01) * h))
        if term_right_col_only:
            draw.rectangle([int(0.49 * w), cut_px, w, h], fill="white")
        else:
            draw.rectangle([0, cut_px, w, h], fill="white")
    return img


def _write_montages(images: list[Any], out: Path, tile_max_width: int, quality: int) -> list[Path]:
    from PIL import Image

    montages: list[Path] = []
    for g in range(0, len(images), 4):
        chunk = images[g : g + 4]
        tw = max(im.width for im in chunk)
        th = max(im.height for im in chunk)
        scale = min(1.0, float(tile_max_width) / max(tw, 1))
        sw, sh = max(1, int(tw * scale)), max(1, int(th * scale))
        cols = 2 if len(chunk) > 1 else 1
        rows = 2 if len(chunk) > 2 else 1
        grid = Image.new("RGB", (sw * cols, sh * rows), "white")
        for idx, im in enumerate(chunk):
            r_im = _paste_tile_preserve_aspect(im, sw, sh)
            gx = (idx % cols) * sw
            gy = (idx // cols) * sh
            grid.paste(r_im, (gx, gy))
        out_p = out / f"page_m{len(montages) + 1}.jpg"
        grid.save(out_p, format="JPEG", quality=quality)
        montages.append(out_p)
    return montages


def _caption_region(
    cap_r: pymupdf.Rect, cap_txt: str, fig_prims: list[pymupdf.Rect], tbl_prims: list[pymupdf.Rect],
    w_pt: float, h_pt: float,
) -> pymupdf.Rect | None:
    """Prefer elements above figure captions and below table captions."""
    is_table = cap_txt.lower().startswith(("table", "etable"))
    is_wide = cap_r.width > 0.50 * w_pt or (cap_r.x0 < 0.42 * w_pt and cap_r.x1 > 0.58 * w_pt)
    x_lo = 0.04 * w_pt if is_wide else max(0.04 * w_pt, cap_r.x0 - 30.0)
    x_hi = 0.96 * w_pt if is_wide else min(0.96 * w_pt, cap_r.x1 + 30.0)
    pool_prims = (fig_prims + tbl_prims) if is_table else fig_prims
    col_prims = [
        p for p in pool_prims
        if p.x1 > x_lo + 10 and p.x0 < x_hi - 10 and (is_wide or not (p.x0 < x_lo - 40 and p.x1 > x_hi + 40))
    ]
    union: pymupdf.Rect | None = None
    for direction in (("below", "above") if is_table else ("above", "below")):
        seeds = [
            p for p in col_prims
            if (
                -10.0 <= (cap_r.y0 - p.y1) <= 0.14 * h_pt
                if direction == "above"
                else -10.0 <= (p.y0 - cap_r.y1) <= 0.12 * h_pt
            )
        ]
        if not seeds:
            continue
        scoped = [
            p for p in col_prims
            if (p.y1 <= cap_r.y0 + 12.0 if direction == "above" else p.y0 >= cap_r.y1 - 12.0)
        ]
        _, cand_union = _merge_rect_cluster(seeds, scoped, gap_x=28.0, gap_y=32.0)
        union = cand_union | cap_r
        break
    return union


def _extract_interior_evidence_crops(
    page: pymupdf.Page,
    *,
    dpi: int,
    author_pats: list[re.Pattern[str]],
    blocked_digests: set[bytes],
    stop_y_pt: float | None = None,
    stop_right_only: bool = False,
) -> list[Any]:
    """Extract sanitized caption-anchored figure & table crops from an interior page (zero prose/layout leaks)."""
    from PIL import Image, ImageDraw

    w_pt = float(page.rect.width) or 612.0
    h_pt = float(page.rect.height) or 792.0
    top_y, bot_y = 0.045 * h_pt, 0.955 * h_pt
    text_blocks = _page_text_blocks(page)

    def _in_stopped_zone(r: pymupdf.Rect) -> bool:
        if stop_y_pt is None:
            return False
        if stop_right_only:
            return r.x0 >= 0.46 * w_pt and r.y0 >= stop_y_pt - 4.0
        return r.y0 >= stop_y_pt - 4.0

    caption_blocks = [
        (r, txt)
        for r, txt in text_blocks
        if r.y0 >= top_y and r.y1 <= bot_y and not _in_stopped_zone(r) and _EVIDENCE_CAPTION_RE.match(txt)
    ]
    if not caption_blocks:
        return []

    fig_prims: list[pymupdf.Rect] = []
    for im in (page.get_image_info(hashes=True) or []):
        r = pymupdf.Rect(im["bbox"])
        if im.get("digest") in blocked_digests and r.width <= 0.35 * w_pt and r.height <= 0.30 * h_pt:
            continue
        if r.width >= 24 and r.height >= 18 and r.y1 > top_y and r.y0 < bot_y and not _in_stopped_zone(r):
            fig_prims.append(r)
    for dr in (page.cluster_drawings(x_tolerance=10, y_tolerance=10) or []):
        r = pymupdf.Rect(dr)
        if r.width >= 24 and r.height >= 16 and r.y1 > top_y and r.y0 < bot_y and not _in_stopped_zone(r):
            if not (r.width / max(r.height, 1.0) > 25.0 and r.height < 18):
                fig_prims.append(r)
    tbl_prims = [
        pymupdf.Rect(dr)
        for dr in (page.cluster_drawings(x_tolerance=14, y_tolerance=48, final_filter=False) or [])
        if pymupdf.Rect(dr).width >= 36 and pymupdf.Rect(dr).height >= 12
        and pymupdf.Rect(dr).y1 > top_y and pymupdf.Rect(dr).y0 < bot_y
        and not _in_stopped_zone(pymupdf.Rect(dr))
    ]

    crops: list[Any] = []
    used_regions: list[pymupdf.Rect] = []
    for cap_r, cap_txt in sorted(caption_blocks, key=lambda item: (item[0].y0, item[0].x0)):
        union = _caption_region(cap_r, cap_txt, fig_prims, tbl_prims, w_pt, h_pt)
        if union is None:
            continue
        crop = pymupdf.Rect(
            max(0.05 * w_pt, union.x0 - 6.0),
            max(top_y, union.y0 - 6.0),
            min(0.95 * w_pt, union.x1 + 6.0),
            min(bot_y, union.y1 + 6.0),
        )
        if crop.width < 0.20 * w_pt or crop.height < 0.08 * h_pt:
            continue
        if any((crop & prev).get_area() > 0.65 * crop.get_area() for prev in used_regions):
            continue
        used_regions.append(crop)

        pix = page.get_pixmap(dpi=dpi, clip=crop)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        draw = ImageDraw.Draw(img)
        redact_rects, badge_text_rects = _collect_sensitive_text_rects(page, crop, author_pats=author_pats)
        badge_vis_rects = _find_interior_badge_rects(page, badge_text_rects, blocked_digests)
        line_num_rects = list(_margin_number_lines(page).values())
        _mask_pdf_rects_on_image(draw, [*redact_rects, *badge_vis_rects, *line_num_rects], crop, img.size)
        crops.append(img)
    return crops


def _render_montages(
    pdf_path: str | Path, out_dir: str | Path, max_montages: int,
    dpi: int, tile_max_width: int, *, figures_only: bool,
) -> list[Path]:
    """Share page-zero guardrails, masking inputs and tile limits across modes."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    max_tiles = max_montages * 4
    images: list[Any] = []
    with pymupdf.open(str(pdf_path)) as doc:
        if not len(doc) or max_tiles <= 0:
            return []
        p0 = doc[0]
        p0_w, p0_h = float(p0.rect.width) or 612.0, float(p0.rect.height) or 792.0
        p0_blocks = _page_text_blocks(p0)
        p0_visuals = _collect_page0_visuals(p0, p0_w, p0_h)
        first_vis_y0 = min(
            (r.y0 for r in (p0_visuals[0] + p0_visuals[1]) if r.width >= 0.20 * p0_w and r.height >= 0.07 * p0_h),
            default=None,
        )
        all_authors = _extract_pdf_known_authors(doc, p0_blocks, first_vis_y0)
        author_pats = [
            p
            for p in (_author_pattern(a) for a in sorted(all_authors, key=len, reverse=True))
            if p is not None
        ]

        scan_pages = min(len(doc), 30 if figures_only else 1 + max_tiles)
        blocked_digests = _blocked_image_digests(doc, scan_pages)
        p0_crop = _extract_page0_blind_figure(
            p0, dpi=dpi, author_pats=author_pats, text_blocks=p0_blocks, visuals=p0_visuals
        )
        if p0_crop is not None:
            images.append(p0_crop)

        # Figures can follow administrative blocks. Whole pages must stop earlier.
        pattern = _REFERENCES_SECTION_RE if figures_only else _TERMINAL_SECTION_RE
        for page_idx in range(1, scan_pages):
            if len(images) >= max_tiles:
                break
            page = doc[page_idx]
            height = float(page.rect.height) or 792.0
            cutoff, right_only = _terminal_position(page, pattern)
            fraction = cutoff / height if cutoff is not None else None
            near_top = cutoff is not None and (
                cutoff < 0.15 * height if figures_only else cutoff / height < 0.15
            )
            if near_top and not right_only:
                break
            if figures_only:
                crops = _extract_interior_evidence_crops(
                    page, dpi=dpi, author_pats=author_pats, blocked_digests=blocked_digests,
                    stop_y_pt=cutoff, stop_right_only=right_only,
                )
                images.extend(crops[:max_tiles - len(images)])
            else:
                images.append(_masked_interior_page(
                    page, dpi, author_pats, blocked_digests, fraction, right_only,
                ))
            if cutoff is not None:
                break
    return _write_montages(images, out, tile_max_width, quality=85 if figures_only else 82)


def render_blind_page_montages(
    pdf_path: str | Path,
    out_dir: str | Path,
    *,
    max_montages: int = 3,
    dpi: int = 110,
    tile_max_width: int = 650,
) -> list[Path]:
    """Render strictly blinded Page 0 figure/table crop (fail-closed) + interior PDF pages into 2x2 JPEG montages.

    Blinding guarantees:
    - On Page 0: never renders the full page; extracts only a verified, fail-closed Figure 1 / Table 1 /
      pre-Abstract teaser crop that avoids banners, footers, copyright boxes, title/author blocks, and
      small isolated icons, with in-crop sensitive text white-masked. Skips Page 0 on any ambiguity.
    - On interior pages (Page 1+): stops at References / Bibliography / Acknowledgments / Funding / Appendix
      (white-masking from mid-page headings downward), white-masks outer margins (9% top/bottom, 6% left/right)
      and bare line numbers outside the body text column,
      white-masks sensitive text boxes (venues, awards/decisions, URLs, emails, arXiv IDs, authors), and masks
      interior graphical/vector badges (repeated Page 0 logos/stamps, badge-text neighbors, and extended-margin icons).
    """
    return _render_montages(pdf_path, out_dir, max_montages, dpi, tile_max_width, figures_only=False)


def render_blind_evidence_montages(
    pdf_path: str | Path,
    out_dir: str | Path,
    *,
    max_montages: int = 3,
    dpi: int = 140,
    tile_max_width: int = 720,
) -> list[Path]:
    """Render standardized figure/table-only blind evidence crops into 2x2 white-background JPEG montages.

    Eliminates publisher typography, two-column vs single-column journal templates, and running-text
    visual fingerprints while retaining crisp charts, plots, diagrams, and tables with sensitive text
    and graphical badges white-masked.
    """
    return _render_montages(pdf_path, out_dir, max_montages, dpi, tile_max_width, figures_only=True)
