"""Heuristic panel scoring and selection.

Scores panels by visual impact without a vision model, using:
- Image dimensions (larger = more likely a splash/action page)
- Aspect ratio (wider panels tend to be dramatic reveals)
- File size relative to dimensions (high = detailed art, low = dialogue/whitespace)
- Color variance (high contrast = action, low = talking heads)
- Position in chapter (first/last pages tend to be key moments)
"""

import base64
import functools
import json
import logging
import random
import re
import time
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from google import genai
from google.genai import types

try:
    import cv2
except Exception:
    cv2 = None

from modules.sources.base import PanelImage
from modules.scriptgen import RecapScript
from modules.video import find_action_focus
import config

log = logging.getLogger(__name__)


@functools.lru_cache(maxsize=2048)
def _color_variance(img_path: Path, sample_size: int = 100) -> float:
    """Calculate color variance as a proxy for visual complexity.
    
    High variance = lots of colors/action/effects.
    Low variance = mostly white/dialogue panels.
    """
    try:
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            # Resize to speed up analysis
            img = img.resize((sample_size, sample_size), Image.LANCZOS)
            arr = np.array(img, dtype=np.float32)
            # Variance across all channels
            return float(np.var(arr))
    except Exception as e:
        log.warning(f"Could not analyze {img_path.name}: {e}")
        return 0.0


@functools.lru_cache(maxsize=2048)
def _whitespace_ratio(img_path: Path, sample_size: int = 100, threshold: int = 240) -> float:
    """Fraction of near-white pixels. High = text/credits page."""
    try:
        with Image.open(img_path) as img:
            img = img.convert("L")
            img = img.resize((sample_size, sample_size), Image.LANCZOS)
            arr = np.array(img, dtype=np.uint8)
            return float(np.mean(arr >= threshold))
    except Exception:
        return 0.0


def _image_hash(img_path: Path) -> str:
    """Compute a simple average hash (aHash) to detect visually identical pages."""
    try:
        with Image.open(img_path) as img:
            img = img.convert("L").resize((8, 8), Image.LANCZOS)
            arr = np.array(img)
            avg = arr.mean()
            bits = (arr > avg).flatten()
            return hex(int("".join('1' if b else '0' for b in bits), 2))
    except Exception:
        return str(img_path)


@functools.lru_cache(maxsize=2048)
def _edge_density(img_path: Path, sample_size: int = 100) -> float:
    """Estimate horizontal edge density (text lines produce many horizontal edges)."""
    try:
        with Image.open(img_path) as img:
            img = img.convert("L")
            img = img.resize((sample_size, sample_size), Image.LANCZOS)
            arr = np.array(img, dtype=np.float32)
            # Simple horizontal Sobel: difference between adjacent rows
            edges = np.abs(np.diff(arr, axis=0))
            return float(np.mean(edges))
    except Exception:
        return 0.0


@functools.lru_cache(maxsize=2048)
def _bubble_coverage_score(img_path: Path, sample_size: int = 150) -> float:
    """Detect speech/thought bubbles as connected near-white blobs that fill
    their own bounding box tightly (convex, rounded-rect/oval shape) —
    distinct from general page whitespace or margins, which tend to be thin,
    irregular strips spanning most of an edge.

    This is intentionally separate from _text_heaviness_score(): a small
    bubble tucked in a corner barely moves an overall whitespace average,
    but it's still exactly the kind of panel the reference channel never
    uses (their panels are bubble-free reaction shots — see conversation
    context). Returns 0.0-1.0, fraction of frame area covered by bubbles.
    """
    try:
        with Image.open(img_path) as img:
            gray = np.array(
                img.convert("L").resize((sample_size, sample_size), Image.LANCZOS),
                dtype=np.uint8,
            )
    except Exception:
        return 0.0

    white_mask = gray > 235
    if not white_mask.any():
        return 0.0

    try:
        from scipy import ndimage
    except ImportError:
        # scipy not installed — fall back to a coarser whole-frame whitespace
        # proxy rather than hard-failing. Less precise (can't distinguish a
        # tucked-corner bubble from open background) but keeps scoring alive.
        log.debug("scipy not available — _bubble_coverage_score using whitespace fallback")
        return float(np.mean(white_mask))

    labeled, n = ndimage.label(white_mask)
    slices = ndimage.find_objects(labeled)
    total_bubble_px = 0
    min_blob_px = int(sample_size * sample_size * 0.003)  # ignore tiny specks/highlights

    for i, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        blob = (labeled[sl] == i)
        size = int(blob.sum())
        if size < min_blob_px:
            continue

        h_span = sl[0].stop - sl[0].start
        w_span = sl[1].stop - sl[1].start
        bbox_area = h_span * w_span
        if bbox_area == 0:
            continue

        fill_ratio = size / bbox_area
        # Bubbles are roughly convex, so they fill most of their own bbox.
        # Page margins/gutters are thin strips that span nearly the full
        # width or height — exclude those so we don't double-count with
        # the existing gutter/credit-page heuristics.
        spans_full_dim = (w_span >= sample_size * 0.9) or (h_span >= sample_size * 0.9)

        if fill_ratio > 0.55 and not spans_full_dim:
            total_bubble_px += size

    return total_bubble_px / (sample_size * sample_size)


@functools.lru_cache(maxsize=2048)
def _has_empty_blank_bubble(img_path: Path, sample_size: int = 150) -> bool:
    """Detect whether panel contains a speech bubble shape with no legible text inside
    (empty/blank bubble region). Returns True if a prominent bubble region exists but has
    near-zero internal dark text detail."""
    try:
        with Image.open(img_path) as img:
            gray = np.array(
                img.convert("L").resize((sample_size, sample_size), Image.LANCZOS),
                dtype=np.uint8,
            )
    except Exception:
        return False

    white_mask = gray > 235
    if not white_mask.any():
        return False

    try:
        from scipy import ndimage
        labeled, n = ndimage.label(white_mask)
        slices = ndimage.find_objects(labeled)
    except Exception:
        return False

    min_blob_px = int(sample_size * sample_size * 0.02)  # prominent bubble > 2% of frame

    for i, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        blob = (labeled[sl] == i)
        size = int(blob.sum())
        if size < min_blob_px:
            continue

        h_span = sl[0].stop - sl[0].start
        w_span = sl[1].stop - sl[1].start
        bbox_area = h_span * w_span
        if bbox_area == 0:
            continue

        fill_ratio = size / bbox_area
        spans_full_dim = (w_span >= sample_size * 0.85) or (h_span >= sample_size * 0.85)

        if fill_ratio > 0.55 and not spans_full_dim:
            sub_gray = gray[sl]
            dark_text_pixels = np.sum((sub_gray < 110) & blob)
            dark_ratio = dark_text_pixels / size
            if dark_ratio < 0.008:
                return True

    return False


@functools.lru_cache(maxsize=2048)
def _is_thin_panel(img_path: Path) -> bool:
    """Detect panels whose visual content is too thin to support framing
    (e.g. abstract background-only art with no character or edge detail)."""
    try:
        ed = _edge_density(img_path)
        face = _face_presence_score(img_path)
        # Low edge density (<5.0) and virtually no face presence
        if ed < 5.0 and face < 0.05:
            return True
    except Exception:
        pass
    return False


@functools.lru_cache(maxsize=2048)
def _text_heaviness_score(img_path: Path) -> float:
    """Score 0-1 indicating how text-heavy a panel is. Higher = more text.
    
    Combines whitespace ratio and edge density. Credit/dialogue pages
    have lots of white space AND many horizontal text edges.
    """
    ws = _whitespace_ratio(img_path)
    ed = _edge_density(img_path)
    # Normalize edge density (typical range 5-40)
    ed_norm = min(ed / 30.0, 1.0)
    # Text-heavy = high whitespace AND moderate-high edges
    return (ws * 0.6) + (ed_norm * 0.4)


@functools.lru_cache(maxsize=2048)
def _face_presence_score(img_path: Path, sample_size: int = 100) -> float:
    """Estimate face presence using skin-tone pixel ratio in HSV space.
    
    Anime characters (even stylized) typically have skin-tone regions.
    Returns 0-1 where higher = more skin-tone pixels detected.
    """
    try:
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            img = img.resize((sample_size, sample_size), Image.LANCZOS)
            arr = np.array(img, dtype=np.uint8)

            # Convert RGB to HSV manually for skin detection
            r, g, b = arr[:,:,0].astype(float), arr[:,:,1].astype(float), arr[:,:,2].astype(float)
            max_c = np.maximum(np.maximum(r, g), b)
            min_c = np.minimum(np.minimum(r, g), b)
            delta = max_c - min_c

            # Hue calculation (0-360)
            hue = np.zeros_like(max_c)
            mask = delta > 0
            r_mask = mask & (max_c == r)
            g_mask = mask & (max_c == g) & ~r_mask
            b_mask = mask & ~r_mask & ~g_mask
            hue[r_mask] = 60 * (((g[r_mask] - b[r_mask]) / delta[r_mask]) % 6)
            hue[g_mask] = 60 * (((b[g_mask] - r[g_mask]) / delta[g_mask]) + 2)
            hue[b_mask] = 60 * (((r[b_mask] - g[b_mask]) / delta[b_mask]) + 4)

            sat = np.zeros_like(max_c)
            sat[max_c > 0] = delta[max_c > 0] / max_c[max_c > 0]
            val = max_c / 255.0

            # Skin tone ranges (broad to catch anime styles):
            # Hue: 0-50 (peach/tan) or 340-360 (pinkish)
            # Saturation: 0.1-0.7, Value: 0.3-1.0
            skin_mask = (
                ((hue <= 50) | (hue >= 340)) &
                (sat >= 0.08) & (sat <= 0.75) &
                (val >= 0.25) & (val <= 1.0)
            )
            ratio = float(np.mean(skin_mask))
            # Boost: panels with 5-30% skin tone are ideal (face + background)
            if ratio >= 0.05:
                return min(ratio * 4.0, 1.0)  # 0.05 -> 0.2, 0.25 -> 1.0
            return ratio * 2.0  # very low skin = probably no face
    except Exception:
        return 0.0


_anime_face_cascade_obj = None

def _get_anime_face_cascade_selector():
    global _anime_face_cascade_obj
    if _anime_face_cascade_obj is None and cv2 is not None:
        cascade_path = Path(__file__).parent.parent / "lbpcascade_animeface.xml"
        if cascade_path.exists():
            _anime_face_cascade_obj = cv2.CascadeClassifier(str(cascade_path))
    return _anime_face_cascade_obj

def _face_presence_score_asura(img_path: Path) -> float:
    """Accurate face presence score for Asura manhwa using AnimeFace cascade + skin detection."""
    try:
        cascade = _get_anime_face_cascade_selector()
        if cv2 is not None and cascade is not None and not cascade.empty():
            img = cv2.imread(str(img_path))
            if img is not None:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                faces = cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4, minSize=(36, 36))
                if len(faces) > 0:
                    img_h, img_w = gray.shape
                    total_area = img_h * img_w
                    best_face = max(faces, key=lambda f: f[2] * f[3])
                    face_area = best_face[2] * best_face[3]
                    ratio = face_area / total_area if total_area > 0 else 0
                    return min(1.0, max(0.5, ratio * 10.0))
    except Exception as e:
        log.debug(f"Asura cascade face score fallback: {e}")
    return _face_presence_score(img_path)


def _panel_complexity_score(img_path: Path, sample_size: int = 100) -> float:
    """Estimate how many sub-panels exist. Many = cluttered page, few = clean.
    
    Returns 0-1 where higher = simpler/cleaner (preferred).
    Uses edge line detection to count panel border-like structures.
    """
    try:
        with Image.open(img_path) as img:
            img = img.convert("L")
            img = img.resize((sample_size, sample_size), Image.LANCZOS)
            arr = np.array(img, dtype=np.uint8)

            # Count strong horizontal and vertical lines (panel borders are straight black lines)
            # Check rows: a "border" row has mostly very dark pixels
            row_means = np.mean(arr, axis=1)
            border_rows = np.sum(row_means < 30)  # very dark rows

            col_means = np.mean(arr, axis=0)
            border_cols = np.sum(col_means < 30)  # very dark cols

            total_borders = border_rows + border_cols
            # 0-2 borders = splash/single panel, 3-6 = typical page, 7+ = very cluttered
            if total_borders <= 2:
                return 1.0   # clean single panel
            elif total_borders <= 5:
                return 0.6   # normal page
            elif total_borders <= 8:
                return 0.3   # busy page
            return 0.1       # very cluttered
    except Exception:
        return 0.5


def _count_rectangular_textboxes(img_path: Path, sample_size: int = 300) -> int:
    """Count distinct high-contrast rectangular text-box regions (narration boxes).

    Narration boxes tend to be solid-bordered rectangles, distinct from rounded
    speech bubbles. Uses cv2 contour detection on the whitespace mask, filtering
    for near-rectangular bounding boxes covering >2% of frame area.
    """
    if cv2 is None:
        return 0

    try:
        with Image.open(img_path) as img:
            img_gray = img.convert("L")
            w, h = img_gray.size
            if w == 0 or h == 0:
                return 0
            scale = sample_size / max(w, h)
            new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
            resized = img_gray.resize((new_w, new_h), Image.LANCZOS)
            arr = np.array(resized, dtype=np.uint8)
    except Exception:
        return 0

    white_mask = (arr > 225).astype(np.uint8) * 255
    try:
        contours, hierarchy = cv2.findContours(white_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    except Exception:
        return 0

    if not contours or hierarchy is None:
        return 0

    frame_area = new_w * new_h
    rect_count = 0

    for i, cnt in enumerate(contours):
        x, y, bw, bh = cv2.boundingRect(cnt)
        box_area = bw * bh
        if box_area == 0:
            continue

        area_frac = box_area / frame_area
        # Filtering for near-rectangular bounding boxes covering >2% of frame area
        if area_frac < 0.02 or area_frac > 0.85:
            continue

        # Exclude page margins/gutters spanning almost the full width or height
        if bw >= new_w * 0.90 or bh >= new_h * 0.90:
            continue

        cnt_area = cv2.contourArea(cnt)
        extent = cnt_area / box_area
        approx = cv2.approxPolyDP(cnt, 0.03 * cv2.arcLength(cnt, True), True)

        # Narration boxes are solid-bordered rectangles (extent near 0.80-1.0)
        if extent >= 0.82 or (extent >= 0.78 and len(approx) in (4, 5, 6)):
            rect_count += 1

    return rect_count


_COMPOSITE_CLUTTER_THRESHOLD = 0.35   # pages scoring above this are treated as composites


def _composite_clutter_score(img_path: Path) -> float:
    """Score 0-1 indicating how much of a cluttered 'composite' page layout this panel is.

    High score (1.0) = avoid this panel (many text regions, narration boxes,
    speech bubbles, or whitespace across a busy multi-scene layout).
    Low score (0.0) = single clean full-bleed panel.

    Reuses _bubble_coverage_score(), _text_heaviness_score(), and
    _whitespace_ratio(), plus counts distinct high-contrast rectangular narration
    boxes. This is the primary signal for whether a page is a multi-panel grid
    that should be scored down / routed through sub-panel promotion rather than
    picked whole — the plain border-darkness _panel_complexity_score() heuristic
    alone was letting too many busy composite pages through as "single_panel".
    """
    b_cov = _bubble_coverage_score(img_path)
    t_heavy = _text_heaviness_score(img_path)
    ws_ratio = _whitespace_ratio(img_path)
    rect_count = _count_rectangular_textboxes(img_path)

    rect_score = min(rect_count / 3.0, 1.0)
    score = (rect_score * 0.35) + (b_cov * 0.30) + (t_heavy * 0.20) + (ws_ratio * 0.15)
    return float(min(max(score, 0.0), 1.0))


# ── Panel Segmentation ──────────────────────────────────────────────────────
#
# Even "Long Strip" webtoon pages occasionally lay out 2-3 panels side by
# side or stack panels with a visible white/black gutter between them
# instead of one continuous image per download. Feeding a whole page like
# that into the Ken Burns zoom/crop code produces exactly the white-space
# problem seen in earlier output: the crop fits the PAGE to 9:16, not the
# character's face.
#
# This splits a page into its individual panel sub-images *before* scoring,
# so everything downstream (scoring, hook selection, Ken Burns) operates on
# one panel at a time — matching how the reference video is built.

SEGMENT_MIN_GUTTER_PX = 6        # min run of near-solid rows/cols to count as a gutter
SEGMENT_MIN_PANEL_FRACTION = 0.06  # ignore slivers smaller than 6% of page height/width


def _is_solid_row_or_col(line: np.ndarray, tol: int = 10) -> bool:
    """A row/col counts as a gutter line if it's nearly a single flat color
    (either near-white or near-black), i.e. no art content crossing it."""
    return bool(np.max(line) - np.min(line) < tol)


def _find_gutter_runs(arr: np.ndarray, axis: int, min_len_px: int) -> list[tuple[int, int]]:
    """Find runs of consecutive solid rows (axis=0) or cols (axis=1) that are
    long enough to be real panel gutters. Returns (start, end) index pairs.
    """
    n = arr.shape[axis]
    lines = arr if axis == 1 else arr  # arr is already oriented per-caller
    solid = np.array([
        _is_solid_row_or_col(arr[i, :] if axis == 0 else arr[:, i])
        for i in range(n)
    ])
    runs = []
    start = None
    for i, is_solid in enumerate(solid):
        if is_solid and start is None:
            start = i
        elif not is_solid and start is not None:
            if i - start >= min_len_px:
                runs.append((start, i))
            start = None
    if start is not None and n - start >= min_len_px:
        runs.append((start, n))
    return runs


def segment_page_into_panels(
    img_path: Path,
    output_dir: Path,
    sample_downscale: int = 400,
) -> list[Path]:
    """Split a manga/webtoon page into individual panel images.

    Strategy: downscale for speed, detect horizontal gutter bands (rows that
    are nearly flat white/black across their full width — the classic
    between-panel gap), and cut the FULL-RESOLUTION image at those
    boundaries. This deliberately only splits top-to-bottom (the dominant
    layout for vertical-scroll webtoons); pages with no detected gutters are
    returned unsplit as a single "panel" (the original page).

    Returns a list of paths to the segmented panel images (saved next to the
    original in `output_dir`). If no gutters are found, returns [img_path]
    unchanged so callers can treat single-panel pages/pages that are already
    clean without any extra I/O.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(img_path) as img:
        img = img.convert("RGB")
        full_w, full_h = img.size
        scale = sample_downscale / full_h if full_h > sample_downscale else 1.0
        small = img.resize((max(1, int(full_w * scale)), sample_downscale if scale != 1.0 else full_h), Image.LANCZOS)
        arr = np.array(small.convert("L"), dtype=np.uint8)

    min_len_px = max(2, int(SEGMENT_MIN_GUTTER_PX * scale)) if scale != 1.0 else SEGMENT_MIN_GUTTER_PX
    gutters = _find_gutter_runs(arr, axis=0, min_len_px=min_len_px)

    if not gutters:
        return [img_path]

    # Convert gutter row ranges (in downscaled space) to cut points in full-res space
    cut_points = [0]
    for start, end in gutters:
        mid = (start + end) // 2
        cut_points.append(int(mid / scale))
    cut_points.append(full_h)
    cut_points = sorted(set(cut_points))

    min_panel_h = int(full_h * SEGMENT_MIN_PANEL_FRACTION)
    segments = []
    for i in range(len(cut_points) - 1):
        top, bottom = cut_points[i], cut_points[i + 1]
        if bottom - top >= min_panel_h:
            segments.append((top, bottom))

    if len(segments) <= 1:
        return [img_path]

    with Image.open(img_path) as full_img:
        full_img = full_img.convert("RGB")
        out_paths = []
        for idx, (top, bottom) in enumerate(segments):
            crop = full_img.crop((0, top, full_w, bottom))
            out_path = output_dir / f"{img_path.stem}_seg{idx:02d}{img_path.suffix}"
            crop.save(out_path, quality=95)
            out_paths.append(out_path)

    log.info(f"Segmented {img_path.name} into {len(out_paths)} panel(s)")
    return out_paths


def expand_pages_into_panels(
    panels: list[PanelImage],
    segment_dir: Path,
) -> list[PanelImage]:
    """Run segment_page_into_panels() over a full list of downloaded pages
    and return a flattened list of PanelImage objects — one per real panel
    instead of one per page. Non-image-metadata (chapter_number) is carried
    over from the source page; page_index is re-numbered to keep panels in
    reading order.
    """
    expanded: list[PanelImage] = []
    next_idx = 0
    for panel in panels:
        seg_paths = segment_page_into_panels(panel.path, segment_dir)
        for seg_path in seg_paths:
            try:
                with Image.open(seg_path) as im:
                    w, h = im.size
            except Exception:
                w, h = panel.width, panel.height
            expanded.append(PanelImage(
                path=seg_path,
                chapter_number=panel.chapter_number,
                page_index=next_idx,
                width=w,
                height=h,
                file_size=seg_path.stat().st_size,
                source=getattr(panel, "source", ""),
            ))
            next_idx += 1
    log.info(f"Expanded {len(panels)} pages into {len(expanded)} individual panels")
    return expanded


# ── Split-Screen Stacking ────────────────────────────────────────────────────
#
# The reference-style breakdown shows nearly every beat as a vertical
# split-screen: two sub-panels from the SAME source page, stacked top/bottom
# in one frame, rather than shown as two separate consecutive cuts. We already
# segment pages into individual sub-panel crops (segment_page_into_panels /
# expand_pages_into_panels above); this step recombines two already-selected,
# already-adjacent sub-panels back into a single composite frame when they
# came from the same page — closely matching that pattern instead of treating
# every sub-panel as its own solo full-bleed Ken Burns shot.

STACK_GUTTER_PX = 10          # divider bar between the two halves, in output pixels
STACK_TARGET_W = 1080         # matches config.VIDEO_WIDTH — kept as a literal
                               # fallback in case this module is used standalone


def _derive_page_stem(path: Path) -> str:
    """Strip a segmentation suffix like '_seg03' off a panel filename to
    recover the stem of the original page it was cut from. Panels that were
    never segmented (no '_segNN' suffix) return their own stem unchanged —
    which means they simply won't match another panel and won't be stacked,
    since we only want to pair panels we know came from the same page.
    """
    stem = path.stem
    m = re.match(r"^(.*)_seg\d+$", stem)
    return m.group(1) if m else stem


def _same_source_page(a: PanelImage, b: PanelImage) -> bool:
    """True only if both panels were segmented from the same original page.
    Deliberately does NOT fall back to 'same chapter' or 'adjacent page_index'
    — pairing panels that merely happen to be selected next to each other but
    come from unrelated pages would produce a composite that doesn't match
    the reference pattern (which always pairs sub-panels of one page) and can
    look like an arbitrary, unrelated collage.
    """
    stem_a, stem_b = _derive_page_stem(a.path), _derive_page_stem(b.path)
    # Both must actually have been segmented (i.e. have a '_segNN' suffix) —
    # two un-segmented whole pages sharing a stem by coincidence should never
    # happen, but guard against it explicitly for safety.
    is_segmented = lambda p: bool(re.search(r"_seg\d+$", p.path.stem))
    return is_segmented(a) and is_segmented(b) and stem_a == stem_b


def _build_stacked_composite(top: PanelImage, bottom: PanelImage, out_dir: Path) -> Path:
    """Compose two panels into one 9:16 top/bottom split-screen frame.

    Each half is focus-cropped toward its own detected subject (reusing the
    same find_action_focus + _focus_cropped_preview machinery used elsewhere
    for framing), then resized to fill its half of the canvas exactly. A thin
    dark gutter bar separates the two, echoing the panel-gutter look of an
    actual page rather than a plain seam.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    canvas_w = getattr(config, "VIDEO_WIDTH", STACK_TARGET_W)
    canvas_h = getattr(config, "VIDEO_HEIGHT", int(STACK_TARGET_W * 16 / 9))
    half_h = (canvas_h - STACK_GUTTER_PX) // 2
    half_ratio = canvas_w / half_h

    canvas = Image.new("RGB", (canvas_w, canvas_h), "black")

    for slot_idx, panel in enumerate((top, bottom)):
        try:
            with Image.open(panel.path) as img:
                img_rgb = img.convert("RGB")
                fx, fy = find_action_focus(panel.path)
                cropped = _focus_cropped_preview(img_rgb, fx, fy, target_ratio=half_ratio, zoom_boost=1.0)
                resized = cropped.resize((canvas_w, half_h), Image.LANCZOS)
        except Exception as e:
            log.warning(f"Failed to prepare {panel.path.name} for stacked composite: {e}")
            resized = Image.new("RGB", (canvas_w, half_h), "black")

        y_offset = 0 if slot_idx == 0 else half_h + STACK_GUTTER_PX
        canvas.paste(resized, (0, y_offset))

    out_path = out_dir / f"stack_{_derive_page_stem(top.path)}_{top.path.stem}_{bottom.path.stem}.jpg"
    canvas.save(out_path, quality=92)
    return out_path


def stack_eligible_pairs(
    panels: list[PanelImage],
    keep_hook_solo: bool = True,
    keep_last_solo: bool = True,
) -> list[PanelImage]:
    """Post-process a final, ordered panel selection: merge eligible adjacent
    pairs into single split-screen composite frames.

    Call this AFTER select_panels_for_script() — it doesn't change which
    panels are chosen, only how consecutive already-chosen ones are framed.

    Args:
        keep_hook_solo: never stack the opening panel (index 0). The hook
            panel is chosen for semantic relevance to the script's hook line
            (see select_panels_for_script / get_hook_candidates) — compositing
            it with a neighbor would muddy that specific match, so it's left
            as a solo full-bleed frame.
        keep_last_solo: never stack the final panel, reserving it as a solo
            closing shot.

    Eligibility per pair: both panels are panel_type == 'single_panel' (splash
    /full_page shots stay solo, matching the reference's full-width treatment
    for its climax panel) AND both were segmented from the same source page
    (see _same_source_page). Pairing is greedy, left to right.
    """
    if len(panels) < 3:
        return panels  # nothing meaningful to stack

    stack_dir = getattr(config, "PANELS_DIR", Path("cache/panels")) / "stacked"

    start = 1 if keep_hook_solo else 0
    end = len(panels) - 1 if keep_last_solo else len(panels)

    result: list[PanelImage] = list(panels[:start])
    i = start
    while i < end:
        p = panels[i]
        can_pair_next = (
            i + 1 < end
            and getattr(p, "panel_type", None) == "single_panel"
            and getattr(panels[i + 1], "panel_type", None) == "single_panel"
            and _same_source_page(p, panels[i + 1])
        )
        if can_pair_next:
            nxt = panels[i + 1]
            try:
                composite_path = _build_stacked_composite(p, nxt, stack_dir)
                composite = PanelImage(
                    path=composite_path,
                    chapter_number=p.chapter_number,
                    page_index=p.page_index,
                    width=getattr(config, "VIDEO_WIDTH", STACK_TARGET_W),
                    height=getattr(config, "VIDEO_HEIGHT", int(STACK_TARGET_W * 16 / 9)),
                    file_size=composite_path.stat().st_size,
                )
                composite.panel_type = "stacked_pair"
                # Keep the top panel's subject as the composite's identity —
                # it's the visually dominant half and whatever anchors the
                # viewer's read of it.
                composite.subject_label = getattr(p, "subject_label", "") or getattr(nxt, "subject_label", "")
                result.append(composite)
                log.info(f"Stacked pair: {p.path.name} + {nxt.path.name} -> {composite_path.name}")
                i += 2
                continue
            except Exception as e:
                log.warning(f"Failed to build stacked composite for {p.path.name}+{panels[i+1].path.name}: {e}")
        result.append(p)
        i += 1

    result.extend(panels[end:])
    return result


# ── Composite-page sub-panel promotion ──────────────────────────────────────
#
# expand_pages_into_panels() only splits pages on horizontal (top/bottom)
# gutters at ingest time. Pages laid out with side-by-side panels, or with
# gutters too irregular to split cleanly, survive as a single "full_page"
# candidate covering multiple in-story panels — a composite page. Left
# alone, select_panels() used to treat a composite page as just another
# candidate, competing purely on raw score against genuine single-panel
# shots; a composite page with one very dramatic (but small) inset could
# occasionally out-score a plainer single panel and get picked whole,
# producing a cluttered/zoomed-in-on-nothing frame.
#
# The fix: single-panel candidates are always exhausted first (see the
# two-pass allocation in select_panels()). Composite pages are only reached
# for remaining slots, and even then a composite page is never picked
# whole — either one of its sub-panels is large enough to promote (>= 40%
# of the page area, so zooming into it doesn't look upscaled/soft) AND
# scores higher than the page did as a whole, or the whole page is dropped.

SUBPANEL_MIN_AREA_FRACTION = 0.40  # sub-panel must cover this much of the page to promote


def _detect_subpanel_regions(img_path: Path, sample_downscale: int = 400) -> list[tuple[int, int, int, int]]:
    """Detect probable sub-panel bounding boxes within a composite/full_page
    image by locating internal gutter bands on BOTH axes (unlike
    segment_page_into_panels, which only splits top-to-bottom). Returns a
    list of (left, top, right, bottom) boxes in full-resolution pixel
    coordinates, sorted largest-area first. Returns [] if no internal
    dividers are found on either axis (page doesn't actually look
    composite, just failed the complexity/aspect heuristic some other way).
    """
    try:
        with Image.open(img_path) as img:
            img = img.convert("L")
            full_w, full_h = img.size
            scale = sample_downscale / full_h if full_h > sample_downscale else 1.0
            small = img.resize(
                (max(1, int(full_w * scale)), sample_downscale if scale != 1.0 else full_h),
                Image.LANCZOS,
            )
            arr = np.array(small, dtype=np.uint8)
    except Exception:
        return []

    if arr.shape[0] == 0 or arr.shape[1] == 0:
        return []

    min_len_px = max(2, int(SEGMENT_MIN_GUTTER_PX * scale)) if scale != 1.0 else SEGMENT_MIN_GUTTER_PX
    row_gutters = _find_gutter_runs(arr, axis=0, min_len_px=min_len_px)
    col_gutters = _find_gutter_runs(arr, axis=1, min_len_px=min_len_px)

    if not row_gutters and not col_gutters:
        return []

    def _cuts_from(gutters: list[tuple[int, int]], total: int) -> list[int]:
        pts = [0]
        for start, end in gutters:
            pts.append((start + end) // 2)
        pts.append(total)
        return sorted(set(pts))

    row_cuts = _cuts_from(row_gutters, arr.shape[0])
    col_cuts = _cuts_from(col_gutters, arr.shape[1])

    boxes: list[tuple[int, int, int, int]] = []
    for ri in range(len(row_cuts) - 1):
        top_s, bot_s = row_cuts[ri], row_cuts[ri + 1]
        if (bot_s - top_s) < arr.shape[0] * SEGMENT_MIN_PANEL_FRACTION:
            continue
        for ci in range(len(col_cuts) - 1):
            left_s, right_s = col_cuts[ci], col_cuts[ci + 1]
            if (right_s - left_s) < arr.shape[1] * SEGMENT_MIN_PANEL_FRACTION:
                continue
            top = int(top_s / scale)
            bottom = int(bot_s / scale)
            left = int(left_s / scale)
            right = int(right_s / scale)
            boxes.append((left, top, right, bottom))

    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return boxes


def extract_largest_subpanel(
    panel: PanelImage,
    output_dir: Path | None = None,
    min_area_fraction: float = 0.10,
) -> PanelImage:
    """If a panel is a composite/multi-panel page with detected sub-panel regions, crop and
    return its largest single sub-panel image so the final video uses the focused single panel
    rather than a multi-panel composite page.
    """
    if output_dir is None:
        output_dir = getattr(config, "PANELS_DIR", Path("cache/panels")) / "subpanels"

    boxes = _detect_subpanel_regions(panel.path)
    if not boxes:
        return panel

    page_area = panel.width * panel.height if (panel.width > 0 and panel.height > 0) else 1
    left, top, right, bottom = boxes[0]
    box_area = (right - left) * (bottom - top)
    area_fraction = box_area / page_area if page_area > 0 else 0.0

    if area_fraction < min_area_fraction:
        return panel

    output_dir.mkdir(parents=True, exist_ok=True)
    crop_path = output_dir / f"{panel.path.stem}_subpanel{panel.path.suffix}"

    if crop_path.exists():
        cropped = PanelImage(
            path=crop_path,
            chapter_number=panel.chapter_number,
            page_index=panel.page_index,
            width=right - left,
            height=bottom - top,
            file_size=crop_path.stat().st_size,
        )
        cropped.panel_type = "single_panel"
        cropped.subject_label = getattr(panel, "subject_label", "")
        cropped.focus_x = getattr(panel, "focus_x", 0.5)
        cropped.focus_y = getattr(panel, "focus_y", 0.35)
        return cropped

    try:
        with Image.open(panel.path) as img:
            img.convert("RGB").crop((left, top, right, bottom)).save(crop_path, quality=95)

        cropped = PanelImage(
            path=crop_path,
            chapter_number=panel.chapter_number,
            page_index=panel.page_index,
            width=right - left,
            height=bottom - top,
            file_size=crop_path.stat().st_size,
        )
        cropped.panel_type = "single_panel"
        cropped.subject_label = getattr(panel, "subject_label", "")
        cropped.focus_x = getattr(panel, "focus_x", 0.5)
        cropped.focus_y = getattr(panel, "focus_y", 0.35)

        log.info(
            f"Extracted largest sub-panel ({area_fraction:.0%} of page) from composite panel {panel.path.name} -> {crop_path.name}"
        )
        return cropped
    except Exception as e:
        log.warning(f"Failed to crop subpanel from {panel.path.name}: {e}")
        return panel


def _promote_subpanel_if_eligible(
    panel: PanelImage,
    page_score: float,
    output_dir: Path,
    total_pages: int,
    content_mode: str,
) -> PanelImage | None:
    """For a composite/full_page candidate, promote its single largest
    sub-panel ONLY if both bars clear:
      (a) the sub-panel covers >= SUBPANEL_MIN_AREA_FRACTION of the page
          (large enough to zoom into without visible upscaling/softness), AND
      (b) the cropped sub-panel's own score beats the whole page's score.
    Otherwise returns None — the composite page should be dropped entirely,
    not partially promoted on a small/marginal inset.
    """
    boxes = _detect_subpanel_regions(panel.path)
    if not boxes:
        return None

    page_area = panel.width * panel.height
    left, top, right, bottom = boxes[0]
    box_area = (right - left) * (bottom - top)
    area_fraction = box_area / page_area if page_area > 0 else 0.0

    if area_fraction < SUBPANEL_MIN_AREA_FRACTION:
        log.debug(
            f"Sub-panel promotion skipped for {panel.path.name}: largest region only "
            f"{area_fraction:.0%} of page (needs >= {SUBPANEL_MIN_AREA_FRACTION:.0%})"
        )
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    crop_path = output_dir / f"{panel.path.stem}_subpanel{panel.path.suffix}"
    try:
        with Image.open(panel.path) as img:
            img.convert("RGB").crop((left, top, right, bottom)).save(crop_path, quality=95)
    except Exception as e:
        log.warning(f"Failed to crop sub-panel for {panel.path.name}: {e}")
        return None

    sub_panel = PanelImage(
        path=crop_path,
        chapter_number=panel.chapter_number,
        page_index=panel.page_index,
        width=right - left,
        height=bottom - top,
        file_size=crop_path.stat().st_size,
    )
    sub_panel.panel_type = "single_panel"

    sub_score = score_panel(sub_panel, total_pages, content_mode=content_mode)
    if sub_score <= page_score:
        log.debug(
            f"Sub-panel promotion skipped for {panel.path.name}: sub-panel score "
            f"{sub_score:.3f} does not beat page score {page_score:.3f}"
        )
        return None

    log.info(
        f"Promoted sub-panel from composite page {panel.path.name}: "
        f"area={area_fraction:.0%}, score {page_score:.3f} -> {sub_score:.3f}"
    )
    return sub_panel


def _focus_cropped_preview(
    img: Image.Image,
    fx: float,
    fy: float,
    target_ratio: float = 9 / 16,
    zoom_boost: float | None = None,
) -> Image.Image:
    """Crop an image toward (fx, fy) at roughly the same tightness the final
    Ken Burns render will use (see KEN_BURNS_PRE_ZOOM_BOOST / crop_x_expr /
    crop_y_expr in video.py's build_video()).

    Why this exists: Gemini's panel-selection call in
    select_panels_for_script() was previously shown the FULL uncropped
    panel — so a speech bubble sitting in the margin next to a good face
    was invisible to the text-based exclusion rules but still ends up
    partially in-frame at render time on wider panels. Pre-cropping the
    preview to match the actual final framing means Gemini is judging what
    the viewer will actually see, not the whole page.
    """
    if zoom_boost is None:
        zoom_boost = getattr(config, "KEN_BURNS_PRE_ZOOM_BOOST", 1.0)

    w, h = img.size
    if w == 0 or h == 0:
        return img

    img_ratio = w / h
    if img_ratio > target_ratio:
        crop_h = h
        crop_w = int(h * target_ratio)
    else:
        crop_w = w
        crop_h = int(w / target_ratio)

    # Shrink further by the same boost factor the renderer applies, so the
    # preview isn't just cover-fit but actually tight on the subject.
    crop_w = max(1, int(crop_w / zoom_boost))
    crop_h = max(1, int(crop_h / zoom_boost))

    cx, cy = fx * w, fy * h
    left = int(max(0, min(cx - crop_w / 2, w - crop_w)))
    top = int(max(0, min(cy - crop_h / 2, h - crop_h)))

    return img.crop((left, top, left + crop_w, top + crop_h))


def _is_cover_art(img_path: Path, panel: 'PanelImage', is_full_color: bool = False) -> bool:
    """Detect colour cover / title-page art that should NOT open the video.

    Cover art characteristics:
    - Highly saturated, vibrant colours (colour manga cover vs. black-and-white interior)
    - Very few panel-border lines (it's a single full-bleed image, not a multi-panel page)
    - First 1-2 pages of the earliest chapter are almost always covers
    """
    # Heuristic 1: first or second page of the very first chapter
    if getattr(panel, 'page_index', 99) <= 1 and getattr(panel, 'chapter_number', 99) <= 1:
        log.debug(f"COVER ART (page position): {img_path.name} (ch{panel.chapter_number} p{panel.page_index})")
        return True

    # Skip saturation/borders based heuristic for full color manga since every page has color/saturation
    if is_full_color:
        return False

    # Heuristic 2: high mean saturation — colour covers are vibrant; B&W interior pages are not
    try:
        with Image.open(img_path) as img:
            img_rgb = img.convert("RGB").resize((100, 100), Image.LANCZOS)
            arr = np.array(img_rgb, dtype=np.float32)
            r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
            max_c = np.maximum(np.maximum(r, g), b)
            min_c = np.minimum(np.minimum(r, g), b)
            delta = max_c - min_c
            sat = np.where(max_c > 0, delta / max_c, 0.0)
            mean_sat = float(np.mean(sat))
    except Exception:
        mean_sat = 0.0

    # Heuristic 3: very few border lines (single full-bleed image)
    try:
        with Image.open(img_path) as img:
            img_gray = img.convert("L").resize((100, 100), Image.LANCZOS)
            arr_g = np.array(img_gray, dtype=np.uint8)
            border_rows = int(np.sum(np.mean(arr_g, axis=1) < 30))
            border_cols = int(np.sum(np.mean(arr_g, axis=0) < 30))
            total_borders = border_rows + border_cols
    except Exception:
        total_borders = 99

    # A colour cover = saturated + clean (few panel borders)
    if mean_sat > 0.35 and total_borders <= 3:
        log.debug(
            f"COVER ART (colour+clean): {img_path.name} "
            f"(sat={mean_sat:.2f}, borders={total_borders})"
        )
        return True

    return False


# ── Scraper-injected ad / watermark detection ───────────────────────────────
#
# Scraper sites frequently inject their own promotional material into the
# downloaded chapter — either as a full "ad page" (bold, brightly-colored
# text advertising the site, often collaged with unrelated book/manga cover
# thumbnails) or as a watermark bubble drawn *on top of* an otherwise real
# panel ("Visit our website, we have many more mangas there!"). Both are
# almost always injected at the very start or end of a scraped chapter, and
# neither is caught reliably by the whitespace/variance heuristics above —
# the underlying art (or the ad's own bold colors) can look just as
# "dramatic" as a real panel to those metrics. We only run the (relatively
# expensive) OCR check on edge pages, since that's where these show up.

_PROMO_KEYWORDS = [
    "visit our website", "our new website", "on our website", "our website",
    "read the following", "read more manga", "more mangas", "more manga",
    "on our site", "our site", "read light novel", "light novels",
    ".net", ".com", ".org", ".to", ".xyz",
    # Full-page ad banner slogans observed across multiple sources
    "best place to find", "best place to read", "suits your tastes",
    "smooth reading", "smooth experience", "reading experience",
    "download our app", "install our app", "get the app",
    "free to read", "read for free", "start reading",
    "latest chapters", "latest manga", "latest manhwa",
    "follow us", "subscribe", "notification",
]

# Scanlation credit/staff phrases — deliberately harsher and separate from the
# promo/ad keywords above. These pages often carry a colour character close-up
# (e.g. a title-card portrait) that dodges the numeric whitespace/variance
# thresholds in _is_credit_page entirely, so OCR text is the only reliable
# signal left to catch them.
_CREDIT_KEYWORDS = [
    "translated by", "translation by", "translator", "translations",
    "typeset by", "typesetter", "typesetting", "edited by", "editor",
    "proofread", "proofreader", "cleaned by", "redraw", "redrawer",
    "scanlation", "scanlator", "raw provider", "raws by", "raw by",
    "quality checker", "qc by", "staff", "credits", "our team",
    "thank you for reading", "thanks for reading", "please support",
    "support the official release", "buy the official", "join our discord",
    "discord.gg", "recruiting", "join our team", "we are recruiting",
    # Additional chapter end / series promo phrases
    "chapter end", "to be continued", "end of chapter",
]


def _total_pages_by_chapter(panels: list['PanelImage']) -> dict[float, int]:
    """Map chapter_number -> total page count, from a flat panel list."""
    result: dict[float, int] = {}
    for p in panels:
        result[p.chapter_number] = max(result.get(p.chapter_number, 0), p.page_index + 1)
    return result


def _is_edge_page(panel: 'PanelImage', total_pages_by_ch: dict[float, int] | None) -> bool:
    """True if this panel is among the first or last few pages of its
    chapter — where scrapers tend to inject ad/watermark pages."""
    total = (total_pages_by_ch or {}).get(panel.chapter_number)
    if not total:
        return panel.page_index <= 2
    return panel.page_index <= 2 or panel.page_index >= total - 3


def _contains_promo_watermark_text(img_path: Path) -> bool:
    """OCR-based safety net: detect scraper-injected promotional text
    ("visit our website", a site URL, "read more manga/light novels on our
    site", etc.). Reuses the same cached EasyOCR reader
    modules.thumbnail_processor already loads elsewhere in the pipeline, so
    this doesn't add a second model download/load — it's only invoked on a
    handful of edge pages per chapter, not the whole panel set.

    Goes through thumbnail_processor's _ocr_readtext_safe() wrapper (hard
    timeout + config.THUMBNAIL_OCR_ENABLED kill switch) rather than calling
    reader.readtext() directly — this runs during ordinary panel selection
    on every chapter's edge pages, independent of --skip-thumbnail, so it
    needs the same hang guard as the thumbnail step itself.
    """
    try:
        from modules.thumbnail_processor import _ocr_readtext_safe
        import cv2
    except Exception:
        return False

    try:
        cv_img = cv2.imread(str(img_path))
        if cv_img is None:
            return False
        results = _ocr_readtext_safe(cv_img)
    except Exception as e:
        log.debug(f"OCR promo-check failed for {img_path.name}: {e}")
        return False

    full_text = " ".join(text.lower() for _, text, conf in results if conf > 0.4)
    for kw in _PROMO_KEYWORDS:
        if kw in full_text:
            log.debug(f"EXCLUDED promo/watermark page: {img_path.name} (matched '{kw}')")
            return True
    for kw in _CREDIT_KEYWORDS:
        if kw in full_text:
            log.debug(f"EXCLUDED scanlation credit page: {img_path.name} (matched '{kw}')")
            return True
    return False


def _is_credit_page(
    img_path: Path,
    panel: 'PanelImage',
    is_full_color: bool = False,
    total_pages_by_ch: dict[float, int] | None = None,
) -> bool:
    """Hard filter: detect scanlator credit pages, colour cover art, and
    scraper-injected ad/watermark pages.

    Excludes:
    - Scanlation credit pages (high whitespace, low variance)
    - Solid-colour warning/intro pages
    - Colour cover art / title pages (handled by _is_cover_art)
    - Scraper ad/watermark pages or overlays, on first/last pages of a
      chapter (handled by _contains_promo_watermark_text — see above)
    """
    # Cover art check first (covers can pass all other thresholds)
    if _is_cover_art(img_path, panel, is_full_color):
        return True

    ws = _whitespace_ratio(img_path)
    var = _color_variance(img_path)

    pixels = panel.width * panel.height
    bpp = panel.file_size / pixels if pixels > 0 else 0

    # Hard thresholds for credit detection
    if ws > 0.65 and var < 800:
        log.debug(f"EXCLUDED credit page: {img_path.name} (ws={ws:.2f}, var={var:.0f})")
        return True
    if ws > 0.75 and bpp < 0.4:
        log.debug(f"EXCLUDED credit page: {img_path.name} (ws={ws:.2f}, bpp={bpp:.2f})")
        return True

    # Solid color backgrounds (e.g. red/blue warning pages)
    if var < 400 and bpp < 0.8:
        log.debug(f"EXCLUDED credit page (solid color): {img_path.name} (var={var:.0f}, bpp={bpp:.2f})")
        return True

    # Ad/watermark check — bounded to edge pages, since that's where
    # scrapers inject this content, and OCR is too slow to run on every page.
    if _is_edge_page(panel, total_pages_by_ch) and _contains_promo_watermark_text(img_path):
        return True

    # Source-agnostic ad banner check (cheap, runs on all pages)
    if _is_ad_banner_page(img_path):
        log.debug(f"EXCLUDED ad banner page: {img_path.name}")
        return True

    # Title card / chapter heading check (cheap, runs on all pages)
    if _is_title_card_page(img_path, panel):
        log.debug(f"EXCLUDED title card page: {img_path.name}")
        return True

    return False


def _is_ad_banner_page(img_path: Path, sample_size: int = 150) -> bool:
    """Detect full-page or half-page ad banners: a large rectangular region
    (top or bottom 25-40% of the frame) with a visually different texture
    from the rest of the page.

    Ad banners are typically photorealistic / gradient-heavy / smooth renders
    while surrounding manga art has high-frequency line-art edges.  We detect
    them by comparing the edge density and colour statistics of the top/bottom
    strip vs. the centre strip — a large texture discontinuity signals a
    pasted-in banner.

    Returns True if the page looks like it contains a large ad banner region.
    """
    try:
        with Image.open(img_path) as img:
            gray = np.array(
                img.convert("L").resize((sample_size, sample_size), Image.LANCZOS),
                dtype=np.float32,
            )
            rgb = np.array(
                img.convert("RGB").resize((sample_size, sample_size), Image.LANCZOS),
                dtype=np.float32,
            )
    except Exception:
        return False

    h = gray.shape[0]
    strip_h = int(h * 0.30)  # top/bottom 30%
    if strip_h < 10:
        return False

    # Compute edge density per strip
    def _strip_edge_density(arr_slice: np.ndarray) -> float:
        edges = np.abs(np.diff(arr_slice, axis=0))
        return float(np.mean(edges))

    def _strip_color_var(rgb_slice: np.ndarray) -> float:
        return float(np.var(rgb_slice))

    center_slice = gray[strip_h:-strip_h, :]
    center_ed = _strip_edge_density(center_slice)
    center_cv = _strip_color_var(rgb[strip_h:-strip_h, :])

    for region_name, g_strip, c_strip in [
        ("top", gray[:strip_h, :], rgb[:strip_h, :]),
        ("bottom", gray[-strip_h:, :], rgb[-strip_h:, :]),
    ]:
        strip_ed = _strip_edge_density(g_strip)
        strip_cv = _strip_color_var(c_strip)

        # A smooth, photorealistic banner has MUCH lower edge density than
        # hand-drawn line art, OR much higher colour variance (photo/gradient).
        # We need a large ratio difference, not just a small gap.
        if center_ed > 3.0:  # centre has real line art
            ed_ratio = strip_ed / center_ed if center_ed > 0 else 1.0
            # The banner strip has < 40% the edge density of the line-art centre
            # AND meaningful colour variance (not just a blank margin)
            if ed_ratio < 0.40 and strip_cv > 500:
                log.debug(
                    f"Ad banner ({region_name}): {img_path.name} "
                    f"(strip_ed={strip_ed:.1f}, center_ed={center_ed:.1f}, "
                    f"ratio={ed_ratio:.2f}, strip_cv={strip_cv:.0f})"
                )
                return True

        # Alternative: the strip is dramatically MORE colourful than the centre
        # (e.g. a full-colour rendered ad on top of B&W manga).
        if center_cv > 0 and strip_cv / center_cv > 4.0 and strip_cv > 2000:
            log.debug(
                f"Ad banner ({region_name}, colour): {img_path.name} "
                f"(strip_cv={strip_cv:.0f}, center_cv={center_cv:.0f})"
            )
            return True

    return False


def _is_title_card_page(img_path: Path, panel: 'PanelImage') -> bool:
    """Detect pure title/chapter-heading pages: dominated by large stylized
    text with no story art or characters.

    These have high whitespace, low face presence, and high text heaviness,
    but may dodge _is_credit_page thresholds when they use dramatic colours
    or low whitespace (e.g. white text on a dark background).
    """
    ws = _whitespace_ratio(img_path)
    text_heavy = _text_heaviness_score(img_path)
    face = _face_presence_score(img_path)
    ed = _edge_density(img_path)

    # Title card: lots of text features, virtually no face, and either high
    # whitespace (light bg) or low edge density (dark solid bg with text).
    if text_heavy > 0.50 and face < 0.04:
        if ws > 0.45 or ed < 8.0:
            return True

    # Very low edge density + very low face = solid bg page (chapter divider)
    if ed < 4.0 and face < 0.03 and ws < 0.20:
        # Dark solid bg with minimal content
        return True

    return False


def pre_filter_panels(panels: list['PanelImage']) -> list['PanelImage']:
    """Source-agnostic pre-filter that runs on ALL scraped pages before they
    reach select_panels / select_panels_for_script.

    Hard-excludes:
    - Ad banner pages (photorealistic/gradient banners pasted onto line art)
    - Title card / chapter heading pages (large text, no characters)
    - Credit/watermark pages (via _is_credit_page)
    - Visually duplicate pages (via _image_hash)

    This is Layer 1 of the ad defense — pages excluded here never reach the
    Gemini shortlist at all.
    """
    total_pages_by_ch = _total_pages_by_chapter(panels)
    filtered = []
    seen_hashes: set[str] = set()
    excluded_count = 0

    for p in panels:
        # Deduplication
        h = _image_hash(p.path)
        if h in seen_hashes:
            log.debug(f"pre_filter: skipping duplicate {p.path.name}")
            excluded_count += 1
            continue
        seen_hashes.add(h)

        # Ad banner check (source-agnostic, cheap)
        if _is_ad_banner_page(p.path):
            log.info(f"pre_filter: EXCLUDED ad banner page {p.path.name}")
            excluded_count += 1
            continue

        # Title card check (source-agnostic, cheap)
        if _is_title_card_page(p.path, p):
            log.info(f"pre_filter: EXCLUDED title card page {p.path.name}")
            excluded_count += 1
            continue

        # Full credit/cover/watermark check (includes OCR on edge pages)
        if _is_credit_page(p.path, p, is_full_color=False, total_pages_by_ch=total_pages_by_ch):
            log.info(f"pre_filter: EXCLUDED credit/ad page {p.path.name}")
            excluded_count += 1
            continue

        filtered.append(p)

    if excluded_count > 0:
        log.info(
            f"pre_filter_panels: excluded {excluded_count}/{len(panels)} "
            f"non-story pages, {len(filtered)} panels remain"
        )
    return filtered


def _aspect_score(panel: PanelImage) -> float:
    """Score based on aspect ratio. Wider panels score higher (splash pages)."""
    if panel.height == 0:
        return 0.0
    ratio = panel.width / panel.height
    # Typical manga page is ~0.65 ratio (portrait)
    # Splash/action panels are wider: 0.8-2.0
    if ratio >= 1.0:
        return 1.0   # landscape = very likely a splash page
    elif ratio >= 0.75:
        return 0.7
    else:
        return 0.3


def _size_score(panel: PanelImage) -> float:
    """Score based on pixel count. Larger images tend to be more detailed."""
    pixels = panel.width * panel.height
    if pixels >= 3_000_000:  # 3MP+
        return 1.0
    elif pixels >= 1_500_000:
        return 0.7
    elif pixels >= 500_000:
        return 0.4
    return 0.2


def _density_score(panel: PanelImage) -> float:
    """Score based on bytes-per-pixel. High density = detailed art."""
    pixels = panel.width * panel.height
    if pixels == 0:
        return 0.0
    bpp = panel.file_size / pixels
    # Typical range: 0.3 (simple) to 3.0+ (detailed/colored)
    if bpp >= 1.5:
        return 1.0
    elif bpp >= 0.8:
        return 0.6
    return 0.3


def _position_score(panel: PanelImage, total_pages: int) -> float:
    """Score based on position within chapter.
    
    First page, last page, and pages around 40-60% of the chapter
    (typical climax position) score highest.
    """
    if total_pages <= 1:
        return 1.0

    pos = panel.page_index / (total_pages - 1)  # 0.0 to 1.0

    if pos <= 0.05:    # first page(s) — title/intro splash
        return 0.9
    elif pos >= 0.90:  # last page(s) — cliffhanger
        return 0.85
    elif 0.35 <= pos <= 0.65:  # mid-chapter climax zone
        return 0.7
    else:
        return 0.4


def score_panel(panel: PanelImage, total_pages: int, content_mode: str = "manhwa") -> float:
    """Compute a weighted composite score for a single panel.

    content_mode='manhwa' (default) includes the bubble-coverage penalty
    (current aggressive style). content_mode='manga' (--trending/original
    style, stage-2 restoration) drops the bubble penalty entirely and
    restores the original heavier text_penalty weight, matching the
    pre-bubble-detection scoring exactly.
    """
    variance = _color_variance(panel.path)
    # Normalize variance to 0-1 range (typical range 500-8000)
    variance_norm = min(variance / 6000.0, 1.0)

    is_asura = getattr(panel, "source", "") == "asura"
    text_penalty = _text_heaviness_score(panel.path)
    face_bonus = _face_presence_score_asura(panel.path) if is_asura else _face_presence_score(panel.path)
    complexity_bonus = _panel_complexity_score(panel.path)
    composite_clutter = _composite_clutter_score(panel.path)

    scores = {
        "color_variance": variance_norm * 0.15,
        "aspect":          _aspect_score(panel) * 0.10,
        "size":            _size_score(panel) * 0.10,
        "density":         _density_score(panel) * 0.10,
        "position":        _position_score(panel, total_pages) * 0.10,
        "face":            face_bonus * (0.50 if is_asura else 0.40), # Heavily prioritize faces
        "simplicity":      complexity_bonus * 0.30,   # Heavily prioritize single panels
    }

    if is_asura:
        ws_ratio = _whitespace_ratio(panel.path)
        if ws_ratio > 0.35:
            scores["asura_whitespace_penalty"] = -(ws_ratio * 0.80)

    if content_mode == "manga":

        # stage-2/--trending restoration: no bubble detection existed yet,
        # so text_penalty carries the full original weight.
        scores["text_penalty"] = -(text_penalty * 0.60)
        bubble_penalty = 0.0
        scores["composite_penalty"] = -(composite_clutter * 0.50)
    else:
        scores["text_penalty"] = -(text_penalty * 0.40)      # General text/whitespace clutter
        bubble_penalty = _bubble_coverage_score(panel.path)
        scores["bubble_penalty"] = -(bubble_penalty * 0.90)  # Speech/thought bubbles specifically —
                                                                # weighted heaviest since this is the
                                                                # single biggest gap vs. the reference
                                                                # channel's bubble-free reaction shots
        scores["composite_penalty"] = -(composite_clutter * 0.80)  # Multi-panel composite layout
                                                                      # clutter (grid pages, narration
                                                                      # boxes) — this is the missing
                                                                      # signal that let busy multi-panel
                                                                      # pages and credit collages
                                                                      # (e.g. cover-art credit pages)
                                                                      # score too high before.

    if _has_empty_blank_bubble(panel.path):
        scores["blank_bubble_penalty"] = -0.40

    if _is_thin_panel(panel.path):
        scores["thin_panel_penalty"] = -0.35

    total = sum(scores.values())
    log.debug(
        f"{panel.path.name}: score={total:.3f} "
        f"(var={variance_norm:.2f} asp={scores['aspect']:.2f} "
        f"sz={scores['size']:.2f} den={scores['density']:.2f} "
        f"pos={scores['position']:.2f} face={face_bonus:.2f} "
        f"simp={complexity_bonus:.2f} txt={text_penalty:.2f} "
        f"bubble={bubble_penalty:.2f} composite={composite_clutter:.2f})"
    )
    return total


def get_hook_candidates(
    panels: list[PanelImage],
    is_full_color: bool = False,
    content_mode: str = "manhwa",
    top_n: int = 8,
) -> list[PanelImage]:
    """Return a ranked shortlist of panels suitable for the opening hook shot.

    IMPORTANT: this scores dramatic *visual* impact only — high color variance
    (action/emotion), strong face presence, low whitespace/text clutter. It has
    no idea what the script's hook line actually says. That's intentional: this
    function's job is to narrow ~hundreds of panels down to a handful of
    plausible options cheaply (no vision model calls), NOT to make the final
    call. The final choice of which of these (or another candidate) actually
    opens the video should be made by whatever has the script's hook text in
    front of it — see select_panels_for_script(), which feeds this shortlist
    plus the hook line to Gemini for the actual decision.

    Deliberately avoids covers, title pages, and credit pages which make for a
    static opening. Searches across all available panels (not just the first
    chapter) so a powerful mid-chapter moment can win over a bland volume
    cover.

    content_mode='manga' (--trending/original style, stage-2 restoration)
    drops the bubble penalty and restores the original text_pen weight —
    bubble detection didn't exist at this stage.

    Returns up to top_n panels, sorted best-first by the heuristic score.
    """
    if not panels:
        raise ValueError("No panels provided")

    # Hard-exclude credit pages, cover art, and ad/watermark pages
    total_pages_by_ch = _total_pages_by_chapter(panels)
    candidates = [
        p for p in panels
        if not _is_credit_page(p.path, p, is_full_color, total_pages_by_ch)
    ]
    if not candidates:
        candidates = panels  # fallback: use everything

    # Extra safety: also exclude the first 2 pages of the earliest chapter
    # (even if they slipped past _is_credit_page) — those are almost always covers.
    if len(candidates) > 5:
        min_chapter = min(p.chapter_number for p in candidates)
        non_cover_candidates = [
            p for p in candidates
            if not (p.chapter_number == min_chapter and p.page_index <= 1)
        ]
        if non_cover_candidates:  # only apply if we still have choices
            candidates = non_cover_candidates

    def hook_score(p: PanelImage) -> float:
        var = _color_variance(p.path)
        var_score = min(var / 6000.0, 1.0)
        face = _face_presence_score(p.path)
        text_pen = _text_heaviness_score(p.path)
        size = _size_score(p)
        penalty = 0.0
        if _has_empty_blank_bubble(p.path):
            penalty += 0.50
        if _is_thin_panel(p.path):
            penalty += 0.40
        if content_mode == "manga":
            # stage-2/--trending restoration: no bubble detection yet,
            # text_pen carries the full original weight.
            return (var_score * 0.40) + (face * 0.40) + (size * 0.10) - (text_pen * 0.70) - penalty
        bubble_pen = _bubble_coverage_score(p.path)
        # Dramatic impact = vivid colors + faces + no text/bubble clutter.
        # The hook panel is the viewer's very first impression — a bubble
        # sitting over the opening face is the single worst thing that can
        # happen here, so it's penalized hardest of anywhere in the pipeline.
        return (var_score * 0.40) + (face * 0.40) + (size * 0.10) - (text_pen * 0.50) - (bubble_pen * 1.0) - penalty

    ranked = sorted(candidates, key=hook_score, reverse=True)
    shortlist = ranked[:max(1, top_n)]
    log.info(
        f"Hook candidate shortlist ({len(shortlist)}): "
        + ", ".join(f"{p.path.name} (ch{p.chapter_number} p{p.page_index})" for p in shortlist)
    )
    return shortlist


def get_best_hook_panel(
    panels: list[PanelImage],
    is_full_color: bool = False,
    content_mode: str = "manhwa",
) -> PanelImage:
    """Backward-compatible single-winner wrapper around get_hook_candidates().

    Only use this where there's no script/hook text available to make a
    relevance-based choice (e.g. the standalone CLI runner, or as a fallback
    when the Gemini call in select_panels_for_script() fails outright).
    """
    return get_hook_candidates(panels, is_full_color, content_mode=content_mode, top_n=1)[0]


def select_female_hook_panel(
    panels: list[PanelImage],
    is_full_color: bool = False,
    content_mode: str = "manhwa",
    count: int = 1,
) -> PanelImage | list[PanelImage]:
    """Select high-quality, colored female character panels for AI video animation hook.

    Filters out ads, translation/credit pages, and multi-panel pages. Prefers single-character
    portraits with high color vibrancy and clear face presence suitable for 9:16 mobile video hook.
    Story relevance is not required.
    
    If count=1 (default), returns a single PanelImage for backward compatibility.
    If count > 1, returns a list of PanelImage objects.
    """
    if not panels:
        raise ValueError("No panels provided for female hook selection")

    # Get top visual candidates (credit pages, ads, cluttered pages filtered out)
    candidates = get_hook_candidates(panels, is_full_color=is_full_color, content_mode=content_mode, top_n=15)

    def female_hook_score(p: PanelImage) -> float:
        face = _face_presence_score(p.path)
        var = min(_color_variance(p.path) / 6000.0, 1.0)
        size = _size_score(p)
        text_pen = _text_heaviness_score(p.path)

        # Aspect ratio preference: vertical portrait framing (~9:16)
        aspect_ratio_score = 1.0
        if p.width > 0 and p.height > 0:
            ratio = p.height / float(p.width)
            if 1.2 <= ratio <= 2.2:
                aspect_ratio_score = 1.5

        return (face * 0.40) + (var * 0.35) + (aspect_ratio_score * 0.15) + (size * 0.10) - (text_pen * 0.40)

    sorted_candidates = sorted(candidates, key=female_hook_score, reverse=True)
    
    if count == 1:
        best_panel = sorted_candidates[0]
        log.info(f"Selected female protagonist hook panel: {best_panel.path.name} (ch{best_panel.chapter_number})")
        return best_panel
    
    top_n = sorted_candidates[:count]
    log.info(f"Selected top {len(top_n)} female protagonist hook panels for manual selection")
    return top_n


def select_panels(
    panels: list[PanelImage],
    target_count: int | None = None,
    is_full_color: bool = False,
    content_mode: str = "manhwa",
) -> list[PanelImage]:
    """Score all panels and select the top N, distributed across chapters.
    
    Ensures we don't pick all panels from a single chapter — spreads
    selection proportionally across available chapters.

    Args:
        content_mode: 'manhwa' (default) keeps the current aggressive
            face/action close-up treatment, including bubble-coverage
            scoring. 'manga' is the --trending/original-style mode (stage-2
            restoration): panel_type classification uses only the plain
            complexity/aspect heuristic below, with no bubble/variance-based
            full_page override — that override didn't exist at this stage.
    """
    if target_count is None:
        target_count = config.TARGET_PANEL_COUNT

    # Hard-filter out credit/ad/watermark pages first and deduplicate
    total_pages_by_ch = _total_pages_by_chapter(panels)
    filtered_panels = []
    seen_hashes = set()
    for p in panels:
        if not _is_credit_page(p.path, p, is_full_color, total_pages_by_ch):
            h = _image_hash(p.path)
            if h not in seen_hashes:
                seen_hashes.add(h)
                filtered_panels.append(p)
            else:
                log.debug(f"Skipping duplicate panel: {p.path.name}")
            
    # Assign panel_type classification
    for p in filtered_panels:
        complexity = _panel_complexity_score(p.path)
        aspect = p.width / p.height if p.height > 0 else 1.0
        clutter = _composite_clutter_score(p.path)
        # If it has many sub-panels (low complexity score) OR a very portrait aspect ratio,
        # it's likely a full page. If it's wider or clean, it's likely a single cropped panel.
        # The clutter score (bubble coverage + text heaviness + whitespace + narration-box
        # count) is a more reliable composite-page signal than the border-darkness count
        # alone, so it's OR'd in — either signal firing routes the page through the
        # sub-panel-promotion gate below instead of letting it be picked whole.
        if (complexity < 0.5 and aspect < 0.8) or clutter >= _COMPOSITE_CLUTTER_THRESHOLD:
            p.panel_type = "full_page"
        else:
            p.panel_type = "single_panel"

    if len(filtered_panels) <= target_count:
        return filtered_panels

    # Group panels by chapter
    by_chapter: dict[float, list[PanelImage]] = {}
    for p in filtered_panels:
        by_chapter.setdefault(p.chapter_number, []).append(p)

    # Score all panels
    total_pages_by_ch = {
        ch: max(p.page_index for p in ps) + 1
        for ch, ps in by_chapter.items()
    }
    scored: list[tuple[float, PanelImage]] = []
    for p in filtered_panels:
        s = score_panel(p, total_pages_by_ch[p.chapter_number], content_mode=content_mode)
        scored.append((s, p))

    # Allocate slots proportionally per chapter
    n_chapters = len(by_chapter)
    base_per_ch = max(1, target_count // n_chapters)
    remainder = target_count - (base_per_ch * n_chapters)

    subpanel_dir = getattr(config, "PANELS_DIR", Path("cache/panels")) / "subpanels"

    selected: list[PanelImage] = []
    for ch_num in sorted(by_chapter.keys()):
        ch_panels = [(s, p) for s, p in scored if p.chapter_number == ch_num]

        slots = base_per_ch + (1 if remainder > 0 else 0)
        remainder -= 1 if remainder > 0 else 0

        # Pass 1: genuine single-panel candidates, ranked normally — this
        # pool is exhausted/preferred first, before composite pages are
        # even considered.
        single_panels = sorted(
            (sp for sp in ch_panels if getattr(sp[1], "panel_type", None) != "full_page"),
            key=lambda x: x[0], reverse=True,
        )
        composite_panels = sorted(
            (sp for sp in ch_panels if getattr(sp[1], "panel_type", None) == "full_page"),
            key=lambda x: x[0], reverse=True,
        )

        chosen: list[PanelImage] = [p for _, p in single_panels[:slots]]

        # Pass 2: only reach into composite pages if single panels can't
        # fill the quota, and only via sub-panel promotion — never pick a
        # composite page whole as a consolation.
        if len(chosen) < slots:
            for s, p in composite_panels:
                if len(chosen) >= slots:
                    break
                promoted = _promote_subpanel_if_eligible(
                    p, s, subpanel_dir, total_pages_by_ch[ch_num], content_mode
                )
                if promoted is not None:
                    chosen.append(promoted)
                # else: no sub-panel cleared both bars — page rejected entirely

        selected.extend(chosen)

    # Sort final selection by chapter then page order
    selected.sort(key=lambda p: (p.chapter_number, p.page_index))

    log.info(f"Selected {len(selected)} panels from {n_chapters} chapters")
    return selected[:target_count]


from pydantic import BaseModel, Field

class PanelSelectionItem(BaseModel):
    panel_number: int = Field(description="1-based panel number.")
    visual_description: str = Field(
        default="",
        description="Detailed 1-2 sentence description of what is visually happening in this panel. Explicitly note characters present, key actions (e.g. 'MC barfing/puking', 'shadowy antagonist figure', 'sword strike', 'crying'), emotions, and expressions."
    )
    matching_rationale: str = Field(
        default="",
        description="Explanation of why this panel matches the script beat (e.g., 'Matches specific action word barfing in beat 3', 'High-appeal closeup of MC reacting to the reveal')."
    )
    visual_appeal_score: float = Field(
        default=5.0,
        description="Rating from 1.0 to 10.0 of how visually engaging this panel is, prioritizing dramatic face closeups, intense expressions, clean framing, and vivid action over cluttered pages."
    )
    subject_label: str = Field(
        description="Short, consistent name or role for the main character/subject visible in "
        "this panel (e.g. 'Jinwoo', 'the guild master', 'the boy'). Reuse the EXACT SAME label "
        "string every time the same character reappears across different panels in this response, "
        "so the labels can be compared for equality. Use a short neutral role (e.g. 'the shopkeeper') "
        "only if the character has no clear name in the script."
    )
    focus_x: float = Field(
        default=0.5,
        description="Normalized horizontal coordinate (0.0=left, 1.0=right) of the main subject's face or action center in this panel."
    )
    focus_y: float = Field(
        default=0.35,
        description="Normalized vertical coordinate (0.0=top, 1.0=bottom) of the main subject's face or action center in this panel."
    )


class PanelSelectionResponse(BaseModel):
    credit_panel_numbers: list[int] = Field(
        description="1-based panel numbers that are scanlation credits, warnings, recruitment, table of contents, "
        "announcements, or scraper-injected website/app ads or watermark overlays (e.g. 'visit our website', "
        "'read more manga/light novels on our site', a site URL or domain-style text)."
    )
    off_series_panel_numbers: list[int] = Field(
        description="1-based panel numbers whose art style, character designs, or subject matter do NOT belong "
        "to the same series as the majority of the provided panels — e.g. a collage of unrelated book/manga "
        "covers, a screenshot or still from a completely different manga/anime, or any character who never "
        "appears anywhere else in the provided panel set. These are almost always ad/filler images spliced "
        "into the scraped chapter by the scraper site, NOT real story panels — even when they contain no text "
        "at all and look like a normal, well-drawn panel in isolation. Judge this the same way a longtime "
        "reader of THIS specific series would instantly notice an image that doesn't belong. If you are even "
        "slightly unsure whether a panel's character/art matches the rest of the set, put it in this list — "
        "a wrongly-excluded real panel costs nothing (another panel fills the slot), but a wrongly-included "
        "off-series panel is shown to the viewer and ruins the video."
    )
    selected_panels: list[PanelSelectionItem] = Field(
        description="Chronologically ordered list of selections that best represent the flow of the script. "
        "Must contain exactly target_count elements. Must not include any panel from credit_panel_numbers "
        "or off_series_panel_numbers. Each panel must have visual_description, matching_rationale, and visual_appeal_score."
    )


def _create_contact_sheet(panels: list[PanelImage], grid_cols: int = 4) -> Image.Image:
    """Create a grid image (contact sheet) of panels with numbered labels."""
    grid_rows = (len(panels) + grid_cols - 1) // grid_cols
    thumb_w, thumb_h = 300, 400
    sheet_w = grid_cols * thumb_w
    sheet_h = grid_rows * thumb_h

    sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
    draw = ImageDraw.Draw(sheet)

    try:
        # Use default font if custom font not available
        font = ImageFont.load_default()
    except Exception:
        font = None

    for idx, panel in enumerate(panels):
        row = idx // grid_cols
        col = idx % grid_cols
        x = col * thumb_w
        y = row * thumb_h

        try:
            with Image.open(panel.path) as img:
                img_rgb = img.convert("RGB")
                # Resize keeping aspect ratio
                img_rgb.thumbnail((thumb_w, thumb_h), Image.LANCZOS)
                # Paste into center of grid cell
                offset_x = x + (thumb_w - img_rgb.width) // 2
                offset_y = y + (thumb_h - img_rgb.height) // 2
                sheet.paste(img_rgb, (offset_x, offset_y))
        except Exception as e:
            log.warning(f"Failed to load image for contact sheet {panel.path}: {e}")
            continue

        # Draw number background and text
        number_text = str(idx + 1)
        # Bounding box of text to draw background
        bbox = draw.textbbox((0, 0), number_text, font=font) if font else (0,0,20,20)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        
        rect_x0 = x + 10
        rect_y0 = y + 10
        rect_x1 = rect_x0 + tw + 10
        rect_y1 = rect_y0 + th + 10
        
        draw.rectangle((rect_x0, rect_y0, rect_x1, rect_y1), fill="red")
        draw.text((rect_x0 + 5, rect_y0 + 5), number_text, fill="white", font=font)

    return sheet


def _compute_panel_allocation(script: RecapScript) -> tuple[int, list[int]]:
    """Work out how many panels the video should have in total, and roughly how
    many of those belong to each beat's speaking window.

    Calibrated against competitor viral benchmarks:
    - 18 panels in 48 seconds (~2.67s per panel)
    - 27 panels in 64 seconds (~2.37s per panel)
    - 33 panels in 70 seconds (~2.12s per panel)
    Target average pacing: ~0.42 panels per second (~2.38s average per panel).

    Returns:
        (total_panel_count, per_beat_panel_counts) — per_beat_panel_counts is
        ordered [hook, *body_beats, outro_cta] to match
        [script.hook] + script.body + [script.cliffhanger].
    """
    WORDS_PER_SECOND = 3.3      # matches the word_count/3.5-ish TTS pacing already assumed elsewhere
    PANELS_PER_SECOND = 0.42    # calibrated to competitor benchmark average (~2.38s per panel)

    beat_texts = [script.hook] + list(script.body) + ([script.cliffhanger] if script.cliffhanger else [])
    beat_word_counts = [max(1, len(t.split())) for t in beat_texts]
    total_words = sum(beat_word_counts)

    estimated_duration = total_words / WORDS_PER_SECOND
    total_target = max(len(beat_texts), round(estimated_duration * PANELS_PER_SECOND))

    if script.cliffhanger:
        # Outro/closing line ("this is called X — like and follow") always
        # gets exactly 1 panel — it's a fixed CTA beat, not a story beat, so
        # it shouldn't pull extra panels just because it runs 23-30 words
        # (longer than a typical body beat). The rest of the panel budget is
        # split proportionally across the hook + body beats only.
        core_word_counts = beat_word_counts[:-1]
        core_total_words = sum(core_word_counts)
        core_target = max(len(core_word_counts), total_target - 1)

        raw = [core_target * w / core_total_words for w in core_word_counts]
        per_beat = [max(1, int(r)) for r in raw]
        remainder = core_target - sum(per_beat)
        fracs = sorted(range(len(raw)), key=lambda i: raw[i] - int(raw[i]), reverse=True)
        i = 0
        while remainder > 0 and fracs:
            per_beat[fracs[i % len(fracs)]] += 1
            remainder -= 1
            i += 1

        per_beat.append(1)  # outro: always exactly 1 panel
        return sum(per_beat), per_beat

    # No outro/cliffhanger — proportional allocation across all beats.
    raw = [total_target * w / total_words for w in beat_word_counts]
    per_beat = [max(1, int(r)) for r in raw]
    remainder = total_target - sum(per_beat)
    # Hand out leftover panels to the beats with the largest fractional remainder first.
    fracs = sorted(range(len(raw)), key=lambda i: raw[i] - int(raw[i]), reverse=True)
    i = 0
    while remainder > 0 and fracs:
        per_beat[fracs[i % len(fracs)]] += 1
        remainder -= 1
        i += 1

    return sum(per_beat), per_beat


def select_panels_for_script(
    panels: list[PanelImage],
    script: RecapScript,
    is_full_color: bool = False,
    content_mode: str = "manhwa",
    target_count: int | None = None,
) -> list[PanelImage]:
    """Select the best matching panels for the script's chronological flow using Gemini vision model.

    Consolidates credit filtering and panel selection into a single API call for maximum speed and minimal token usage.
    The opening panel is chosen by Gemini for relevance to the script's actual hook line, from a
    heuristically pre-filtered shortlist of visually strong (non-cover, non-credit) candidates.

    Args:
        content_mode: 'manhwa' (default, current aggressive close-up style)
            or 'manga' (--trending/original style — see select_panels()).
        target_count: Optional manual override for total panel count. If omitted,
            the count is computed from the script's spoken duration and a panel-cut
            rate calibrated against real viral shorts (see _compute_panel_allocation),
            rather than a single flat config value — so a 15s script and a 90s script
            no longer get the same number of panels.
    """
    total_target, beat_panel_counts = _compute_panel_allocation(script)
    target_count = target_count if target_count is not None else total_target
    log.info(
        f"Panel allocation: {target_count} panels total across {len(beat_panel_counts)} "
        f"beats — per-beat counts: {beat_panel_counts}"
    )

    # Narrow down to a shortlist of visually strong opening candidates. This is
    # a cheap heuristic pre-filter only — it doesn't know what the hook line
    # says. The actual choice of which one (or something else entirely) opens
    # the video is made below by Gemini, which has the real hook text.
    hook_candidates = get_hook_candidates(panels, is_full_color, content_mode=content_mode, top_n=8)
    best_hook = hook_candidates[0]  # heuristic-only fallback if Gemini fails outright

    # Pre-select candidate panels using heuristics to give Gemini enough options (double the target count)
    candidates = select_panels(panels, max(40, target_count * 2), is_full_color, content_mode=content_mode)

    # Put the hook shortlist at the front (in rank order) so Gemini sees them
    # first as panels 1..N, and can be pointed at them explicitly in the prompt.
    for p in hook_candidates:
        if p in candidates:
            candidates.remove(p)
    candidates = hook_candidates + candidates

    n_select = min(target_count, len(candidates))

    # Prepare visual target prompt text if available, now annotated with the
    # per-beat panel quota so Gemini knows which beats deserve a short montage
    # vs. a single strong reaction shot.
    if script.visual_targets:
        beat_labels = ["Hook"] + [f"Beat {i+1}" for i in range(len(script.body))]
        quota_lines = []
        for i, vt in enumerate(script.visual_targets):
            count_for_beat = beat_panel_counts[i] if i < len(beat_panel_counts) else 1
            label = beat_labels[i] if i < len(beat_labels) else f"Beat {i+1}"
            quota_lines.append(f"{label} (~{count_for_beat} panel{'s' if count_for_beat != 1 else ''}): {vt}")
        if script.cliffhanger and len(beat_panel_counts) > len(script.visual_targets):
            quota_lines.append(
                f"Outro/closing line (~{beat_panel_counts[-1]} panel"
                f"{'s' if beat_panel_counts[-1] != 1 else ''}): a final reaction or establishing shot matching the closing tone."
            )
        targets_str = "\n".join(quota_lines)
        prompt_text = (
            f"I have a video script with the following visual targets and approximate panel "
            f"quota per beat (a beat with more panels should show a short visual progression/"
            f"montage of that beat's action; a beat with 1 panel should be a single strong "
            f"reaction shot — these are pacing guides, not rigid buckets, but the TOTAL across "
            f"all beats must equal exactly {n_select}). Every panel assigned to a beat, even in "
            f"a multi-panel montage, must still depict that beat's SPECIFIC subject (the actual "
            f"character/role/object/location named in its text) — don't fill a beat's extra "
            f"panel slots with generic nearby panels that don't show what's being said:\n"
            f"{targets_str}\n\n"
            f"The full spoken text is:\n\"{script.full_text}\""
        )
    else:
        prompt_text = f"I have a video script with the following full text:\n\"{script.full_text}\""

    if content_mode == "manga":
        # stage-2/--trending restoration: original, simpler prompt with no
        # bubble-avoidance rules (bubble detection didn't exist at this stage).
        prompt = f"""{prompt_text}

I have provided {len(candidates)} manga panels below (labelled Panel 1, Panel 2, etc.).
Please perform these THREE tasks:
1. Identify all panels that are scanlation credit pages, translation group announcements, recruitment screens, table of contents, warning pages, OR scraper-injected ads/watermarks (e.g. "visit our website", "read more manga/light novels on our site", a site URL or domain-style text, or a collage of unrelated book/cover thumbnails). This ALSO includes full-page photographic/rendered advertisement banners promoting other manga/novel reading sites — treat a page where most of the panel is a polished ad graphic with slogans like "smooth", "best place to find", "suits your tastes", "download our app", or similar marketing copy the same as a text-based site watermark. Chapter title cards, "Chapter N" heading pages with no story art, and pure decorative text pages with no characters also belong here. Put their 1-based numbers in `credit_panel_numbers`.
2. SERIES CONSISTENCY CHECK — this is a separate, EXTREMELY IMPORTANT task, not a minor detail: first mentally note the recurring characters/art style shared across MOST of the {len(candidates)} panels — that's the actual series being recapped. Then identify any panel whose character designs or art style do NOT match that — a still/screenshot from a different manga or anime entirely, a random unrelated character who appears nowhere else in the set, or an unrelated cover collage. These are near-always ad/filler images the scraper site spliced in, even when they contain no text and look like a normal, well-drawn panel on their own. If you have ANY doubt about whether a panel belongs to the same series, put it in `off_series_panel_numbers` — excluding a real panel by mistake costs nothing, but including an off-series panel ruins the video and looks broken to the viewer.
3. Select exactly {n_select} DIFFERENT panels from the panels NOT flagged in step 1 or step 2 that best represent the chronological flow of this script. Put them in `selected_panels`, in order, as objects with `panel_number`, `subject_label`, `focus_x`, and `focus_y`.

CRITICAL INSTRUCTIONS:
1. SCRIPT RELEVANCE IS PARAMOUNT: The selected images MUST be highly relevant to whatever the script is saying at that exact chronological point. This means matching the CONCRETE SUBJECT of the beat, not just its general mood — if a beat mentions a specific character, role (e.g. "a salesperson"), object, or location, the panel for that beat must actually show that subject, not just any dramatic-looking panel from around the same point in the story.
2. Read the text bubbles/dialogue in the images and match the visual action/emotion to the script.
3. EXTREMELY CRITICAL: Do NOT select any panel from `credit_panel_numbers` or `off_series_panel_numbers` in `selected_panels`. Doing so ruins the video — an off-series panel is worse than a boring panel, never pick one "because nothing else fits."
4. STRONGLY PREFER: Close-up face shots showing emotion, dynamic action panels, dramatic reveals, and panels with clear character interaction.
5. AVOID: Cluttered pages with many tiny sub-panels, pages where text bubbles dominate the art, full-page splash text without characters.
6. Panels 1-{len(hook_candidates)} are visually strong opening candidates (picked for color/contrast/composition, WITHOUT knowledge of the script). For position 1 in `selected_panels`, pick whichever ONE of them best matches the SPECIFIC content of this hook line: "{script.hook}". If none of them fit that line well, you may pick a different non-excluded panel instead — matching the hook line's actual content matters more than generic drama.
7. You MUST select exactly {n_select} distinct panels (1-indexed panel_number). No duplicates.
8. For EVERY selected panel, set `subject_label` to the main character/role visible in it (and reuse the exact same label string every time that same character reappears), and set `focus_x` (0.0=left, 1.0=right) and `focus_y` (0.0=top, 1.0=bottom) to the normalized coordinates of the main subject's face or action center.
"""
    else:
        prompt = f"""{prompt_text}

I have provided {len(candidates)} manga panels below (labelled Panel 1, Panel 2, etc.).
Please perform these THREE tasks:
1. Identify all panels that belong to ANY of the following excluded categories and put their 1-based numbers in `credit_panel_numbers`:
   - Scanlation credit pages, translator/editor credits, or group recruitment screens
   - Title pages, volume covers, chapter title cards, or table of contents
   - Pages dominated by large stylized/decorative text with no character in an active scene
   - Author notes, afterwords, or publisher information pages
   - Pages with a single solid-colour background dominating the layout (e.g. full red, black, or white pages)
   - Any page where no character is visibly present in a story scene
   - Scraper-injected website/app ads or watermark overlays — e.g. a speech-bubble-styled callout reading
     something like "visit our website", "read more manga/light novels on our site", a site URL or
     domain-style text (even if it's a SMALL overlay on top of otherwise real art, not a full ad page)
   - Full-page photographic/rendered advertisement banners promoting other manga/novel reading sites or
     apps — treat a page where most of the panel is a polished ad graphic with slogans like "smooth",
     "best place to find", "suits your tastes", "download our app", "latest chapters", or similar
     marketing copy the SAME as a text watermark. These often look slick and professional but contain
     NO story art — they are NOT part of the manga
2. SERIES CONSISTENCY CHECK — this is a separate, EXTREMELY IMPORTANT task, not a minor detail: first
   mentally note the recurring characters/art style shared across MOST of the {len(candidates)} panels —
   that's the actual series being recapped. Then identify any panel whose character designs or art style
   do NOT match that — a still/screenshot from a different manga or anime entirely, a random unrelated
   character who appears nowhere else in the set, or a collage of unrelated book/manga covers. These are
   near-always ad/filler images the scraper site spliced in, even when they contain no text at all and
   look like a normal, well-drawn panel on their own. If you have ANY doubt about whether a panel belongs
   to the same series, put it in `off_series_panel_numbers` — excluding a real panel by mistake costs
   nothing (another panel fills the slot), but including an off-series panel ruins the video and looks
   broken to the viewer.
3. Select exactly {n_select} DIFFERENT panels from the panels NOT flagged in step 1 or step 2 that best represent the chronological flow of this script. Put them in `selected_panels`, in order, as objects with `panel_number`, `subject_label`, `focus_x`, and `focus_y`.

CRITICAL SELECTION & RELEVANCE RULES:
1. RELEVANCE FIRST & SPECIFIC ACTION WORD MATCHING:
   - Carefully read the visual target and text for each script beat.
   - SPECIFIC ACTION WORD MATCH: If a beat mentions a specific action word or specific subject (e.g. "barfs" / "pukes" -> select a panel of the character barfing; "shadowy figure" / "villain" -> select a panel of the antagonist/shadowy figure; "sword strike" -> select a blade/action panel; "crying" -> select a crying face; "level up" / "system" -> select a status window or glow panel), you MUST prioritize a panel depicting that specific action or subject above all generic shots.
   - GENERIC & INTRO MATCH: If a beat is generic narration or introducing a character, select any highly engaging, visually striking panel showing that character.
2. VISUAL APPEAL & CLOSEUPS PRIORITIZATION:
   - Rate `visual_appeal_score` for each selected panel from 1.0 to 10.0 based on visual impact.
   - STRONGLY PREFER tight character face/expression closeups, intense emotions (shock, rage, smirk, tears), dramatic reveals, and dynamic action panels.
   - AVOID cluttered pages with tiny sub-panels or heavy speech bubble obstruction over faces.
3. NEVER include any panel from `credit_panel_numbers` or `off_series_panel_numbers` in `selected_panels`.
4. ONLY select panels where characters are actively present in a story scene, with visible expressions, dialogue, or action.
5. Panels 1-{len(hook_candidates)} are visually strong opening candidates. For position 1 in `selected_panels`, pick whichever ONE best matches the specific content of this hook line: "{script.hook}".
6. You MUST select exactly {n_select} distinct panels (1-indexed panel_number). No duplicates.
7. For EVERY selected panel, provide `visual_description` (describing visual content), `matching_rationale` (explaining match), `visual_appeal_score` (1-10 rating), `subject_label` (character name/role), `focus_x` and `focus_y`.
"""

    if content_mode == "manga":
        # stage-2/--trending restoration: plain optimized previews, no
        # focus-cropped pre-cropping — that machinery didn't exist yet.
        log.info("Preparing optimized 512x512 images for Gemini matching...")
    else:
        log.info("Preparing pre-cropped, focus-targeted preview images for Gemini matching...")
    preview_boost = config.KEN_BURNS_PRE_ZOOM_BOOST_MANHWA
    contents = [prompt]
    for i, panel in enumerate(candidates):
        try:
            with Image.open(panel.path) as img:
                img_rgb = img.convert("RGB")

                if content_mode != "manga":
                    # single_panel candidates get pre-cropped toward the detected
                    # focus point so Gemini judges the ACTUAL framing the final
                    # Ken Burns render will use (see _focus_cropped_preview
                    # docstring). full_page panels are shown uncropped, matching
                    # video.py's boost=1.0 behavior for that panel_type.
                    p_type = getattr(panel, "panel_type", None) or "single_panel"
                    if p_type != "full_page":
                        fx, fy = find_action_focus(panel.path)
                        img_rgb = _focus_cropped_preview(img_rgb, fx, fy, zoom_boost=preview_boost)

                # Optimize speed and bandwidth by resizing to 512x512 with quality 80
                img_rgb.thumbnail((512, 512), Image.LANCZOS)
                buf = BytesIO()
                img_rgb.save(buf, format="JPEG", quality=80)

                contents.append(f"Panel {i+1}:")
                contents.append(types.Part.from_bytes(data=buf.getvalue(), mime_type='image/jpeg'))
        except Exception as e:
            log.warning(f"Failed to process panel {panel.path} for Gemini: {e}")
            continue

    log.info(f"Asking Gemini (single call) to filter credits and select {n_select} panels from {len(candidates)} candidates...")
    max_retries = 3

    def _gemini_select_panels(api_key: str | None = None) -> str:
        """Call Gemini vision with a specific API key (or default if None)."""
        c = genai.Client(api_key=api_key) if api_key else genai.Client()
        resp = c.models.generate_content(
            model='gemini-3.5-flash',
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=PanelSelectionResponse,
            )
        )
        return resp.text.strip()

    gemini_keys = getattr(config, "GEMINI_API_KEYS", [])

    for attempt in range(1, max_retries + 1):
        try:
            # Try each available API key in order, falling back on quota/auth errors
            raw_response = None
            last_key_error = None
            for key_idx, api_key in enumerate(gemini_keys if gemini_keys else [None]):
                try:
                    log.info(f"Panel selection: Gemini key index {key_idx}, attempt {attempt}/{max_retries}...")
                    raw_response = _gemini_select_panels(api_key)
                    break  # Success — stop trying keys
                except Exception as ke:
                    err_str = str(ke)
                    is_quota = any(t in err_str.lower() for t in ("quota", "limit", "429", "403", "401", "api_key", "blocked"))
                    if is_quota and key_idx < len(gemini_keys) - 1:
                        log.warning(f"Gemini key index {key_idx} hit quota/auth error. Trying next key...")
                        last_key_error = ke
                        continue
                    raise ke  # Non-quota error or last key — propagate

            if raw_response is None:
                raise last_key_error or RuntimeError("All Gemini API keys exhausted")

            content = raw_response
            
            # Parse JSON response
            import re
            if content.startswith("```"):
                content = re.sub(r"^```(?:json)?\n?", "", content)
                content = re.sub(r"\n?```$", "", content)
                
            data = json.loads(content)
            credits = data.get("credit_panel_numbers", [])
            off_series = data.get("off_series_panel_numbers", [])
            excluded = set(credits) | set(off_series)
            selected_items = data.get("selected_panels", [])
            mapping = [item.get("panel_number") for item in selected_items]
            subject_by_panel_num = {
                item.get("panel_number"): (item.get("subject_label") or "").strip()
                for item in selected_items
            }
            focus_by_panel_num = {
                item.get("panel_number"): (
                    float(item.get("focus_x") if item.get("focus_x") is not None else 0.5),
                    float(item.get("focus_y") if item.get("focus_y") is not None else 0.35),
                )
                for item in selected_items
            }
            
            log.info(f"Gemini identified credit panels (1-based): {credits}")
            log.info(f"Gemini identified off-series/mismatched-character panels (1-based): {off_series}")
            log.info(f"Gemini selected panels (1-based): {mapping}")
            
            for item in selected_items:
                p_num = item.get("panel_number")
                v_desc = item.get("visual_description", "")
                m_rat = item.get("matching_rationale", "")
                v_score = item.get("visual_appeal_score", 5.0)
                log.info(f"  • Panel {p_num} (Score: {v_score}): {v_desc} | Rationale: {m_rat}")

            # Filter out credit AND off-series panels explicitly just in case Gemini included any
            unique_mapping = list(dict.fromkeys(mapping))
            unique_mapping = [p for p in unique_mapping if p not in excluded]
            
            # Build final panel list
            final_panels = []
            for p_num in unique_mapping:
                panel_idx = int(p_num) - 1
                if 0 <= panel_idx < len(candidates):
                    panel = candidates[panel_idx]
                    panel.subject_label = subject_by_panel_num.get(p_num, "")
                    fx, fy = focus_by_panel_num.get(p_num, (0.5, 0.35))
                    panel.focus_x = fx
                    panel.focus_y = fy
                    final_panels.append(panel)
                else:
                    log.warning(f"Gemini returned out-of-bounds index {p_num}")
                    
            # Trust Gemini's position-0 choice — it has the actual hook text,
            # which the heuristic shortlist never sees. We no longer force the
            # heuristic best_hook into position 0 unconditionally; that used to
            # silently discard whatever relevance-based pick Gemini made. We
            # only step in if Gemini's output is genuinely unusable (empty, or
            # position 0 wasn't one of our hook shortlist AND isn't even a
            # non-excluded candidate — both already filtered above, so in
            # practice this is just the empty-list case).
            if not final_panels:
                if not getattr(best_hook, "subject_label", None):
                    best_hook.subject_label = ""
                final_panels = [best_hook]
                log.warning(f"Gemini returned no usable panels — falling back to heuristic hook: {best_hook.path.name}")
            elif final_panels[0] in hook_candidates:
                log.info(f"Gemini kept a heuristic hook candidate at position 0: {final_panels[0].path.name}")
            else:
                log.info(f"Gemini chose a hook panel outside the heuristic shortlist: {final_panels[0].path.name}")

            # If we still don't have enough, fill in with unused candidates
            used_indices = {candidates.index(p) for p in final_panels if p in candidates}
            fallback_idx = 0
            while len(final_panels) < target_count and fallback_idx < len(candidates):
                # Ensure we don't pick credit or off-series panels as fallback
                if fallback_idx not in used_indices and (fallback_idx + 1) not in excluded:
                    fill_panel = candidates[fallback_idx]
                    if not getattr(fill_panel, "subject_label", None):
                        fill_panel.subject_label = ""
                    final_panels.append(fill_panel)
                fallback_idx += 1
                
            # If still missing (very rare), just repeat
            while len(final_panels) < target_count:
                repeat_panel = candidates[0]
                if not getattr(repeat_panel, "subject_label", None):
                    repeat_panel.subject_label = ""
                final_panels.append(repeat_panel)
                    
            result_panels = final_panels[:target_count]
            processed_panels = []
            for p in result_panels:
                if not getattr(p, "panel_type", None) or p.panel_type not in ("single_panel", "full_page"):
                    complexity = _panel_complexity_score(p.path)
                    aspect = p.width / p.height if p.height > 0 else 1.0
                    clutter = _composite_clutter_score(p.path)
                    if (complexity < 0.5 and aspect < 0.8) or clutter >= _COMPOSITE_CLUTTER_THRESHOLD:
                        p.panel_type = "full_page"
                    else:
                        p.panel_type = "single_panel"

                if getattr(p, "subject_label", None) is None:
                    p.subject_label = ""
                if getattr(p, "focus_x", None) is None:
                    p.focus_x = 0.5
                if getattr(p, "focus_y", None) is None:
                    p.focus_y = 0.35

                # Automatically extract and use the largest single sub-panel if image is a composite page
                sub_p = extract_largest_subpanel(p)
                processed_panels.append(sub_p)

            return processed_panels

        except Exception as e:
            is_rate_limit = "503" in str(e) or "429" in str(e) or "UNAVAILABLE" in str(e)
            if is_rate_limit and attempt < max_retries:
                backoff = min(2 ** (attempt + 1), 60) + random.uniform(1.0, 5.0)
                log.warning(f"Gemini attempt {attempt} rate-limited, backing off {backoff:.1f}s...")
                time.sleep(backoff)
                continue
            log.error(f"Gemini visual selection failed: {e}. Falling back to heuristics.")
            # Fallback: Just return the top target_count heuristic panels
            fallback_panels = select_panels(panels, target_count, is_full_color, content_mode=content_mode)
            if best_hook in fallback_panels:
                fallback_panels.remove(best_hook)
            fallback_panels.insert(0, best_hook)
            result_panels = fallback_panels[:target_count]
            # Ensure all returned panels have panel_type and subject_label set.
            # No Gemini pass ran in this branch, so there's no real character
            # identity to attach — leave subject_label empty rather than guess.
            for p in result_panels:
                if not getattr(p, "panel_type", None) or p.panel_type not in ("single_panel", "full_page"):
                    complexity = _panel_complexity_score(p.path)
                    aspect = p.width / p.height if p.height > 0 else 1.0
                    if complexity < 0.5 and aspect < 0.8:
                        p.panel_type = "full_page"
                    else:
                        p.panel_type = "single_panel"
                if getattr(p, "subject_label", None) is None:
                    p.subject_label = ""
                if getattr(p, "focus_x", None) is None:
                    p.focus_x = 0.5
                if getattr(p, "focus_y", None) is None:
                    p.focus_y = 0.35

            return result_panels


# ── Standalone runner ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import glob

    logging.basicConfig(level=logging.DEBUG)

    parser = argparse.ArgumentParser(description="Score and select panels")
    parser.add_argument("panel_dir", help="Directory containing panel images")
    parser.add_argument("--count", type=int, default=config.TARGET_PANEL_COUNT)
    args = parser.parse_args()

    panel_dir = Path(args.panel_dir)
    images = sorted(panel_dir.glob("*.jpg")) + sorted(panel_dir.glob("*.png"))

    panels = []
    for i, img_path in enumerate(images):
        try:
            with Image.open(img_path) as img:
                w, h = img.size
        except Exception:
            w, h = 0, 0

        # Parse chapter number from filename pattern ch00001.0_p000.jpg
        name = img_path.stem
        ch_num = 1.0
        if "ch" in name:
            try:
                ch_part = name.split("ch")[1].split("_")[0]
                ch_num = float(ch_part)
            except (ValueError, IndexError):
                pass

        panels.append(PanelImage(
            path=img_path,
            chapter_number=ch_num,
            page_index=i,
            width=w,
            height=h,
            file_size=img_path.stat().st_size,
        ))

    selected = select_panels(panels, args.count)
    print(f"\nSelected {len(selected)} panels:")
    for p in selected:
        print(f"  Ch{p.chapter_number} p{p.page_index}: {p.path.name}")
