"""Panel text/bubble eraser module.

Vendors the CRAFT text detector (NAVER, MIT license, from the old
Manga-Panel-Extractor repo) to find text regions on selected panels, then
erases them with cv2 inpainting. Follows the same vendor + lazy-singleton +
on-disk-cache pattern as colorizer.py / modules/manga_colorization.

Two design decisions worth knowing if you're debugging this later:

1. Inpaint, not white-fill.
   The original repo's remove_text() does `img[mask] = 255` — flat white.
   That's invisible on plain manga speech bubbles but leaves visible white
   smears on colored manhwa panels, dark backgrounds, or text sitting
   directly on art. cv2.inpaint reconstructs the region from surrounding
   pixels instead, so it holds up across manga and manhwa without a
   content_mode branch.

2. CRAFT, not the EasyOCR reader already used in thumbnail_processor.py.
   EasyOCR does detection *and* recognition (CTC decode) — recognition was
   the part that caused the MPS hangs that led to disabling OCR scoring
   elsewhere in this codebase. CRAFT here is detection-only (conv net +
   upsampling, no CTC decode), a different op surface. That's a reason to
   expect it's less likely to hit the same wall, not a guarantee — hence
   the device selection below never touches mps, only cuda-or-cpu.

Setup:
   Copy craft_mlt_25k.pth from the Manga-Panel-Extractor repo into
   modules/text_detector/weights/craft_mlt_25k.pth (it's ~83MB, not
   included in this file listing — grab it from the zip you already have).
"""

import logging
from pathlib import Path
from typing import List, Tuple, Union

import cv2
import numpy as np
from PIL import Image

import config
from modules.sources.base import PanelImage

log = logging.getLogger(__name__)

WEIGHTS_PATH = Path(__file__).parent / "text_detector" / "weights" / "craft_mlt_25k.pth"
CACHE_DIR = Path(__file__).parent.parent / "cache" / "text_erased"

_DETECTOR_INSTANCE = None


def _enabled() -> bool:
    return bool(getattr(config, "TEXT_ERASE_ENABLED", True))


def get_text_detector():
    """Lazily construct and cache the CRAFT text detector (mirrors
    colorizer.get_colorizator()). Runs on cuda if available, else cpu —
    never mps, see module docstring."""
    global _DETECTOR_INSTANCE
    if _DETECTOR_INSTANCE is None:
        if not WEIGHTS_PATH.exists():
            raise FileNotFoundError(
                f"CRAFT weights not found at {WEIGHTS_PATH}. Copy "
                f"craft_mlt_25k.pth from the Manga-Panel-Extractor repo into "
                f"{WEIGHTS_PATH.parent}/."
            )
        from modules.text_detector.main_text_detector import TextDetector
        log.info("Loading CRAFT text detector...")
        _DETECTOR_INSTANCE = TextDetector()
        log.info(f"CRAFT text detector loaded (cuda={_DETECTOR_INSTANCE.cuda}).")
    return _DETECTOR_INSTANCE


def erase_text_from_image(
    img: Image.Image,
    dilate_px: int = 9,
    inpaint_radius: int = 5,
) -> Tuple[Image.Image, bool]:
    """Detect and erase text on a single panel image.

    Returns (processed_image, text_was_found). If no text is detected, the
    original image is returned unchanged so callers can skip writing a
    redundant cache file.
    """
    detector = get_text_detector()

    rgb = np.array(img.convert("RGB"))
    _, polys = detector.test_net(rgb)

    # CRAFT normally returns a list, but keep this safe if a backend returns a
    # NumPy array: ``if not array`` raises an ambiguous truth-value error.
    if polys is None or len(polys) == 0:
        return img, False

    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    for poly in polys:
        if poly is None:
            continue
        cv2.fillPoly(mask, [poly.astype(np.int32)], 255)

    if not mask.any():
        return img, False

    # Dilate slightly to fully cover bubble/SFX outlines, same as
    # thumbnail_processor.remove_text_and_bubbles().
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (dilate_px, dilate_px))
    mask = cv2.dilate(mask, kernel, iterations=1)

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    inpainted = cv2.inpaint(bgr, mask, inpaintRadius=inpaint_radius, flags=cv2.INPAINT_TELEA)
    result = Image.fromarray(cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB))
    return result, True


def _erase_one(orig_path: Path, index: int, total: int) -> Path:
    """Erase text on one panel path, using the on-disk cache. Returns the
    path to use downstream (erased version if text was found, else the
    original — never writes a cache file for panels with no text)."""
    out_path = CACHE_DIR / f"{orig_path.stem}_erased.png"

    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path

    with Image.open(orig_path) as img:
        result, found = erase_text_from_image(img)

    if not found:
        return orig_path

    result.save(out_path)
    log.info(f"Erased text on panel {index + 1}/{total}: {orig_path.name}")
    return out_path


def erase_text_panel_paths(paths: List[Union[str, Path]]) -> List[Path]:
    """Erase text from every panel path in the list.

    Mirrors colorizer.colorize_panel_paths()'s structure, except every panel
    gets processed (this is a cleanup pass, not a first-N stylistic hook
    like colorization). Falls back to the original path per-panel on error
    so one bad detection doesn't break the whole run.
    """
    paths = [Path(p) for p in paths]
    if not _enabled() or not paths:
        return paths

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    updated: List[Path] = []
    for i, orig_path in enumerate(paths):
        try:
            updated.append(_erase_one(orig_path, i, len(paths)))
        except Exception as e:
            log.warning(f"Text erase failed for {orig_path.name}: {e}. Keeping original.")
            updated.append(orig_path)
    return updated


def erase_text_panels(panels: List[PanelImage]) -> List[PanelImage]:
    """Same as erase_text_panel_paths but operates on PanelImage objects,
    updating .path in place. Mirrors colorizer.colorize_panels()."""
    if not _enabled() or not panels:
        return panels

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for i, panel in enumerate(panels):
        orig_path = Path(panel.path)
        try:
            panel.path = _erase_one(orig_path, i, len(panels))
        except Exception as e:
            log.warning(f"Text erase failed for {orig_path.name}: {e}. Keeping original.")
    return panels
