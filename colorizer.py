"""Manga panel colorization integration module.

Provides functions to colorize the first N panels of a video recap for enhanced visual impact.
"""

import logging
import os
import urllib.request
from pathlib import Path
from typing import List, Union

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from modules.manga_colorization.colorizator import MangaColorizator
from modules.sources.base import PanelImage

log = logging.getLogger(__name__)

# Base directory for manga_colorization module
COLORIZATION_DIR = Path(__file__).parent / "manga_colorization"
NETWORKS_DIR = COLORIZATION_DIR / "networks"
DENOISING_MODELS_DIR = COLORIZATION_DIR / "denoising" / "models"

# Hugging Face direct weight URLs
WEIGHT_URLS = {
    NETWORKS_DIR / "generator.zip": "https://huggingface.co/vergil1000/manga-colorization-v2/resolve/main/generator.zip",
    NETWORKS_DIR / "extractor.pth": "https://huggingface.co/vergil1000/manga-colorization-v2/resolve/main/extractor.pth",
    DENOISING_MODELS_DIR / "net_rgb.pth": "https://huggingface.co/vergil1000/manga-colorization-v2/resolve/main/net_rgb.pth",
}

_COLORIZATOR_INSTANCE: MangaColorizator | None = None

# Bump this whenever colorization/post-processing changes in a way that makes
# existing cached images unsafe to reuse. v2 removes the old rectangular eye
# ROI recoloring that could leave visible blocks across closed or obscured eyes.
COLORIZATION_CACHE_VERSION = "v2"


def ensure_weights_exist() -> None:
    """Check if model weights exist; download missing files automatically."""
    import ssl
    import subprocess

    NETWORKS_DIR.mkdir(parents=True, exist_ok=True)
    DENOISING_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    ssl_context = ssl._create_unverified_context()

    for target_path, url in WEIGHT_URLS.items():
        if not target_path.exists() or target_path.stat().st_size == 0:
            log.info(f"Downloading colorization model weight to {target_path.name}...")
            print(f"Downloading colorization model weight: {target_path.name}...")
            download_success = False

            # Try urllib with unverified SSL context first
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
                )
                with urllib.request.urlopen(req, context=ssl_context) as resp, open(target_path, "wb") as out_file:
                    out_file.write(resp.read())
                download_success = True
            except Exception as e:
                log.warning(f"urllib download failed for {target_path.name}: {e}. Trying curl...")

            # Fallback to curl if urllib failed
            if not download_success:
                try:
                    res = subprocess.run(
                        ["curl", "-L", "-k", "-o", str(target_path), url],
                        check=True,
                        capture_output=True
                    )
                    if target_path.exists() and target_path.stat().st_size > 0:
                        download_success = True
                except Exception as curl_err:
                    log.error(f"curl download failed for {target_path.name}: {curl_err}")

            if not download_success:
                if target_path.exists():
                    target_path.unlink()
                raise RuntimeError(f"Required colorization weight missing: {target_path.name}")
            
            log.info(f"Downloaded {target_path.name} successfully.")


def _get_device() -> str:
    """Select the best available PyTorch compute device."""
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_colorizator() -> MangaColorizator:
    """Initialize or return the cached singleton MangaColorizator instance."""
    global _COLORIZATOR_INSTANCE
    if _COLORIZATOR_INSTANCE is None:
        ensure_weights_exist()
        device = _get_device()
        log.info(f"Initializing MangaColorizator on device: {device}")
        
        gen_path = str(NETWORKS_DIR / "generator.zip")
        ext_path = str(NETWORKS_DIR / "extractor.pth")
        denoise_dir = str(DENOISING_MODELS_DIR)

        _COLORIZATOR_INSTANCE = MangaColorizator(
            device=device,
            generator_path=gen_path,
            extractor_path=ext_path,
            denoiser_weights_dir=denoise_dir,
        )
    return _COLORIZATOR_INSTANCE


def post_process_face_and_eyes(image_np: np.ndarray) -> np.ndarray:
    """Fix unnatural color blotches underneath/around characters' eyes.

    This intentionally does not recolor the eyes themselves. The previous
    implementation estimated each eye using two fixed rectangular regions and
    treated nearly every saturated pixel in those regions as iris. On closed,
    obscured, or unusually framed eyes, that included hair and skin and left a
    visible pair of rectangular color blocks across the face.
    """
    if image_np is None or image_np.size == 0:
        return image_np

    # Determine numeric range (float 0.0-1.0 vs uint8 0-255)
    is_float = image_np.dtype == np.float32 or image_np.dtype == np.float64 or (
        np.issubdtype(image_np.dtype, np.floating) and image_np.max() <= 1.0
    )

    if is_float:
        img_uint8 = (np.clip(image_np, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        img_uint8 = image_np.astype(np.uint8).copy()

    # Handle RGB vs RGBA
    has_alpha = False
    alpha = None
    if len(img_uint8.shape) == 3 and img_uint8.shape[2] == 4:
        bgr = cv2.cvtColor(img_uint8, cv2.COLOR_RGBA2BGR)
        has_alpha = True
        alpha = img_uint8[:, :, 3]
    elif len(img_uint8.shape) == 3 and img_uint8.shape[2] == 3:
        bgr = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
    else:
        return image_np

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    img_h, img_w = bgr.shape[:2]

    # Detect faces using lbpcascade_animeface
    cascade_path = Path(__file__).parent.parent / "lbpcascade_animeface.xml"
    if not cascade_path.exists():
        cascade_path = Path(__file__).parent / "lbpcascade_animeface.xml"

    if cascade_path.exists():
        face_cascade = cv2.CascadeClassifier(str(cascade_path))
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.05, minNeighbors=3, minSize=(30, 30)
        )
    else:
        faces = []

    if len(faces) == 0 and cascade_path.exists():
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.03, minNeighbors=2, minSize=(24, 24)
        )

    if len(faces) == 0:
        return image_np

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    for (fx, fy, fw, fh) in faces:
        # Sample forehead / upper skin tone
        fh_top = max(0, int(fy + 0.08 * fh))
        fh_bot = min(img_h, int(fy + 0.25 * fh))
        fh_left = max(0, int(fx + 0.35 * fw))  # Narrower to avoid hair on sides
        fh_right = min(img_w, int(fx + 0.65 * fw))

        forehead = hsv[fh_top:fh_bot, fh_left:fh_right]
        if forehead.size > 0:
            # Filter by V, S, and also Hue (0-28 or 152-180 for skin/red tones)
            h_vals = forehead[:, :, 0]
            s_vals = forehead[:, :, 1]

            # Use gradient to avoid hair strands/lineart in the sample
            forehead_gray = gray[fh_top:fh_bot, fh_left:fh_right]
            gx = cv2.Sobel(forehead_gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(forehead_gray, cv2.CV_32F, 0, 1, ksize=3)
            grad = cv2.magnitude(gx, gy)
            # Threshold at 75th percentile to keep only the flattest areas
            is_flat = grad < (np.percentile(grad, 75) if grad.size > 0 else 100)

            skin_valid = (
                (forehead[:, :, 2] >= 50) & (forehead[:, :, 2] <= 245) &
                (s_vals >= 15) & (s_vals <= 150) &
                ((h_vals <= 28) | (h_vals >= 152)) &
                is_flat
            )
            if np.sum(skin_valid) > 10:
                skin_hue = float(np.median(h_vals[skin_valid]))
                skin_sat = float(np.median(s_vals[skin_valid]))
            else:
                skin_hue = 10.0
                skin_sat = 75.0
        else:
            skin_hue = 10.0
            skin_sat = 75.0

        # Normal skin hue in anime/manga is warm (OpenCV Hue 0..28 or 152..180)
        if 28 < skin_hue < 152:
            skin_hue = 10.0

        # Eye ROI coordinates
        ey_top = max(0, int(fy + 0.18 * fh))
        ey_bot = min(img_h, int(fy + 0.52 * fh))
        el_left = max(0, int(fx + 0.10 * fw))
        el_right = min(img_w, int(fx + 0.48 * fw))
        er_left = max(0, int(fx + 0.52 * fw))
        er_right = min(img_w, int(fx + 0.90 * fw))

        # Fix weird coloring underneath eyes (skin / cheek blotches). Eye
        # rectangles above are used only to exclude the actual eye areas from
        # this correction; no pixel inside either eye rectangle is modified.
        ue_top = max(0, int(fy + 0.28 * fh))
        ue_bot = min(img_h, int(fy + 0.72 * fh))
        ue_left = max(0, int(fx + 0.08 * fw))
        ue_right = min(img_w, int(fx + 0.92 * fw))

        ue_roi = hsv[ue_top:ue_bot, ue_left:ue_right]
        if ue_roi.size > 0:
            roi_h, roi_w = ue_roi.shape[:2]
            eye_mask_in_ue = np.zeros((roi_h, roi_w), dtype=bool)

            rel_ey_top = max(0, ey_top - ue_top)
            rel_ey_bot = min(roi_h, ey_bot - ue_top)
            rel_el_left = max(0, el_left - ue_left)
            rel_el_right = min(roi_w, el_right - ue_left)
            rel_er_left = max(0, er_left - ue_left)
            rel_er_right = min(roi_w, er_right - ue_left)

            eye_mask_in_ue[rel_ey_top:rel_ey_bot, rel_el_left:rel_el_right] = True
            eye_mask_in_ue[rel_ey_top:rel_ey_bot, rel_er_left:rel_er_right] = True

            # Identify weird color blotches on face skin (purple, green, cyan, blue: H in 30..150 with sat > 20)
            blotch_pixels = (
                ~eye_mask_in_ue &
                (ue_roi[:, :, 0] >= 30) & (ue_roi[:, :, 0] <= 150) &
                (ue_roi[:, :, 1] >= 20) &
                (ue_roi[:, :, 2] >= 35)
            )

            if np.sum(blotch_pixels) > 0:
                # Create a soft blending mask to avoid hard seams
                mask_f = blotch_pixels.astype(np.float32)

                # 1. Soften the internal blotch edges
                mask_f = cv2.GaussianBlur(mask_f, (7, 7), 0)

                # 2. Feather the ROI boundaries to eliminate the rectangular seam
                falloff_d = 8
                y_ramp = np.clip(np.minimum(np.arange(roi_h), roi_h - 1 - np.arange(roi_h)) / falloff_d, 0, 1)
                x_ramp = np.clip(np.minimum(np.arange(roi_w), roi_w - 1 - np.arange(roi_w)) / falloff_d, 0, 1)
                edge_falloff = np.outer(y_ramp, x_ramp)
                mask_f *= edge_falloff

                # Blend H and S towards the target skin tone while preserving original Value (Luminance/shading)
                t_hue = float(skin_hue)
                t_sat = float(min(110, skin_sat * 1.1))

                curr_h = ue_roi[:, :, 0].astype(np.float32)
                curr_s = ue_roi[:, :, 1].astype(np.float32)

                # Circular hue blending for OpenCV Hue range [0, 180)
                h_diff = t_hue - curr_h
                h_diff = (h_diff + 90) % 180 - 90
                ue_roi[:, :, 0] = ((curr_h + h_diff * mask_f) % 180).astype(np.uint8)

                ue_roi[:, :, 1] = (curr_s * (1 - mask_f) + t_sat * mask_f).astype(np.uint8)
                hsv[ue_top:ue_bot, ue_left:ue_right] = ue_roi

    bgr_fixed = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    rgb_fixed = cv2.cvtColor(bgr_fixed, cv2.COLOR_BGR2RGB)

    if has_alpha:
        rgb_fixed = np.dstack([rgb_fixed, alpha])

    if is_float:
        return (rgb_fixed / 255.0).astype(np.float32)
    return rgb_fixed


def colorize_image_file(image_path: Union[str, Path], output_path: Union[str, Path]) -> Path:
    """Colorize a single B&W image file and save the output.

    Args:
        image_path: Path to input image file.
        output_path: Target path to save colorized image PNG.

    Returns:
        Path to colorized output image.
    """
    image_path = Path(image_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    colorizer = get_colorizator()

    # Read image using cv2 / matplotlib
    image = plt.imread(str(image_path))
    colorized_result = colorizer.set_image(image, size=576, apply_denoise=True)
    colorized_np = colorizer.colorize()

    # Post-process face and eye regions to fix weird under-eye colors and ensure matching eye colors
    colorized_np = post_process_face_and_eyes(colorized_np)

    # Save output image
    plt.imsave(str(output_path), colorized_np)
    log.info(f"Colorized image saved: {output_path.name}")
    return output_path


def colorize_panels(panels: List[PanelImage], count: int = 3) -> List[PanelImage]:
    """Colorize up to N panels of a panel list for video production.

    Modifies panel objects in place or creates new copies with updated .path attributes.

    Args:
        panels: List of PanelImage objects.
        count: Number of initial panels to colorize (default 3).

    Returns:
        Updated list of PanelImage objects with colorized image paths for first N items.
    """
    if not panels:
        return panels

    cache_dir = Path(__file__).parent.parent / "cache" / "colorized"
    cache_dir.mkdir(parents=True, exist_ok=True)

    target_count = min(count, len(panels))
    log.info(f"Colorizing first {target_count} panels of {len(panels)} total panels...")

    for i in range(target_count):
        panel = panels[i]
        if getattr(panel, "panel_type", None) == "video_clip" or str(panel.path).lower().endswith((".mp4", ".mov", ".webm")):
            log.info(f"Skipping colorization for animated video hook panel: {panel.path.name}")
            continue

        orig_path = Path(panel.path)

        # Include the algorithm version so cached files made by the unsafe eye
        # ROI post-processor are regenerated rather than silently reused.
        colorized_path = cache_dir / f"{orig_path.stem}_colorized_{COLORIZATION_CACHE_VERSION}.png"

        try:
            if not colorized_path.exists() or colorized_path.stat().st_size == 0:
                log.info(f"Colorizing panel {i+1}/{target_count}: {orig_path.name}")
                print(f"  🎨 Colorizing panel {i+1}/{target_count}: {orig_path.name}...")
                colorize_image_file(orig_path, colorized_path)
            else:
                log.info(f"Using cached colorized panel {i+1}/{target_count}: {colorized_path.name}")

            panel.path = colorized_path
        except Exception as e:
            log.warning(f"Failed to colorize panel {orig_path.name}: {e}. Keeping original image.")

    return panels


def colorize_panel_paths(paths: List[Union[str, Path]], count: int = 3) -> List[Path]:
    """Colorize up to N panel paths in a list of file paths.

    Args:
        paths: List of file paths (str or Path).
        count: Number of initial panels to colorize (default 3).

    Returns:
        Updated list of Path objects with colorized image paths for first N items.
    """
    if not paths:
        return [Path(p) for p in paths]

    cache_dir = Path(__file__).parent.parent / "cache" / "colorized"
    cache_dir.mkdir(parents=True, exist_ok=True)

    updated_paths: List[Path] = []
    target_count = min(count, len(paths))

    for i, path_entry in enumerate(paths):
        orig_path = Path(path_entry)
        if i < target_count:
            colorized_path = cache_dir / f"{orig_path.stem}_colorized_{COLORIZATION_CACHE_VERSION}.png"
            try:
                if not colorized_path.exists() or colorized_path.stat().st_size == 0:
                    log.info(f"Colorizing panel path {i+1}/{target_count}: {orig_path.name}")
                    print(f"  🎨 Colorizing panel {i+1}/{target_count}: {orig_path.name}...")
                    colorize_image_file(orig_path, colorized_path)
                updated_paths.append(colorized_path)
            except Exception as e:
                log.warning(f"Failed to colorize panel path {orig_path.name}: {e}. Keeping original.")
                updated_paths.append(orig_path)
        else:
            updated_paths.append(orig_path)

    return updated_paths
