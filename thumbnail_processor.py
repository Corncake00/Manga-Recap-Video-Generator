"""Thumbnail Processor Module

Provides 5 independent steps to process cover art images:
1. TEXT/BUBBLE REMOVAL: Detects text/bubbles using EasyOCR and cv2 inpainting.
2. FACE-CENTERED CROP: Crops to 3:4 aspect ratio centered on the face box with eye-line alignment.
3. BACKGROUND REMOVAL: Generates a cutout using rembg, feathers edges, and decontaminates colors.
4. BACKGROUND COLOR SELECTION: Computes dominant colors and composites onto a high-contrast vibrant background.
5. BEST-PANEL SELECTION: Scores candidates on face area, expression, gaze, sharpness, and text occlusion.
"""

import io
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
import ssl
import numpy as np
import cv2
from PIL import Image, ImageOps, ImageDraw, ImageFont
import easyocr
from rembg import remove
from google import genai
from google.genai import types
from pydantic import BaseModel, Field as PydanticField

import config

# Bypass SSL certificate verification issues when downloading models on macOS
ssl._create_default_https_context = ssl._create_unverified_context

log = logging.getLogger(__name__)

# Anime face cascade (shared with find_dramatic_closeups.py)
CASCADE_PATH = Path(__file__).parent.parent / "lbpcascade_animeface.xml"
_face_cascade = None

def _get_face_cascade():
    global _face_cascade
    if _face_cascade is None:
        _face_cascade = cv2.CascadeClassifier(str(CASCADE_PATH))
    return _face_cascade

# Cache easyocr reader to optimize execution speed
_ocr_reader = None

def _get_ocr_reader():
    global _ocr_reader
    if _ocr_reader is None:
        import torch
        # Auto-detect GPU/MPS
        gpu_available = torch.cuda.is_available() or (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available())
        log.info(f"Initializing EasyOCR reader (gpu={gpu_available})...")
        _ocr_reader = easyocr.Reader(['en', 'ja'], gpu=gpu_available)
    return _ocr_reader


# ---------------------------------------------------------------------------
# Step 1: Text & Bubble Removal
# ---------------------------------------------------------------------------

def is_within_character_area(text_bbox, face_bbox, img_w, img_h) -> bool:
    """Checks if a text box intersects with the estimated character area (centered on the face)."""
    if face_bbox is None:
        return True  # If no face is detected, do not skip any text
    
    fx, fy, fw, fh = face_bbox
    # Estimate character bounding box:
    # Horizontal: 2.5x face width to the left, 3.5x to the right (usually covers shoulders/hair)
    char_left = max(0, fx - 2.5 * fw)
    char_right = min(img_w, fx + 3.5 * fw)
    # Vertical: from slightly above face down to the bottom of the image
    char_top = max(0, fy - 0.8 * fh)
    char_bottom = img_h
    
    # Calculate bounding box of the text region points
    txs = [pt[0] for pt in text_bbox]
    tys = [pt[1] for pt in text_bbox]
    t_left, t_right = min(txs), max(txs)
    t_top, t_bottom = min(tys), max(tys)
    
    overlap_x = not (t_right < char_left or t_left > char_right)
    overlap_y = not (t_bottom < char_top or t_top > char_bottom)
    
    return overlap_x and overlap_y


def remove_text_and_bubbles(img: Image.Image, face_bbox: tuple = None) -> Image.Image:
    """Detects text regions and speech bubbles using EasyOCR and inpaints over them.
    
    Bboxes fully outside the estimated character bounding box (e.g. background sound effects)
    are skipped to avoid damaging background art, and logged as flagged.
    """
    # Convert PIL Image to cv2 BGR
    np_img = np.array(img.convert("RGB"))
    cv_img = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)
    img_h, img_w = cv_img.shape[:2]

    reader = _get_ocr_reader()
    log.info("Running EasyOCR text detection...")
    ocr_results = reader.readtext(cv_img)
    
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    any_text_to_inpaint = False

    for bbox, text, conf in ocr_results:
        if is_within_character_area(bbox, face_bbox, img_w, img_h):
            log.info(f"  [inpaint] Text region detected: '{text}' (conf={conf:.2f})")
            pts = np.array(bbox, dtype=np.int32)
            cv2.fillPoly(mask, [pts], 255)
            any_text_to_inpaint = True
        else:
            log.warning(f"  [flag/skip] Skipped background/sound-effect text: '{text}' at bbox {bbox}")

    if not any_text_to_inpaint:
        log.info("No text regions identified inside the character area.")
        return img

    # Dilate mask slightly to capture speech bubble outlines and boundaries
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    mask = cv2.dilate(mask, kernel, iterations=1)

    # Inpaint
    log.info("Inpainting over detected text/bubble regions...")
    inpainted = cv2.inpaint(cv_img, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)

    return Image.fromarray(cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB))


# ---------------------------------------------------------------------------
# Step 2: Face-Centered Crop
# ---------------------------------------------------------------------------

def face_centered_crop(img: Image.Image, face_bbox: tuple, target_size: tuple = (900, 1200)) -> Image.Image:
    """Crops the image to a 3:4 aspect ratio portrait canvas centered around the character face.
    
    - Horizontal centering: centers on the face bbox horizontal midpoint.
    - Vertical placement: positions the eye-line (~40% down the face bbox) at 30% from the top of the canvas.
    - Out of bounds: handled via transparent padding.
    """
    fx, fy, fw, fh = face_bbox
    face_cx = fx + fw / 2
    eye_line = fy + 0.40 * fh

    # Output canvas aspect ratio
    canvas_w, canvas_h = target_size
    aspect_ratio = canvas_w / canvas_h  # 0.75

    # Face should occupy ~25% of the crop height to ensure good headroom & bottom space
    crop_h = int(fh / 0.25)
    crop_w = int(crop_h * aspect_ratio)

    # Calculate crop box coordinates in source image space
    crop_left = int(face_cx - crop_w / 2)
    crop_top = int(eye_line - 0.30 * crop_h)  # Places eye-line at 30% down the canvas
    crop_right = crop_left + crop_w
    crop_bottom = crop_top + crop_h

    log.info(f"Target crop size calculated: {crop_w}x{crop_h} at ({crop_left}, {crop_top})")

    # Crop with PIL (converting to RGBA first handles out of bounds with transparent padding)
    rgba_img = img.convert("RGBA")
    cropped = rgba_img.crop((crop_left, crop_top, crop_right, crop_bottom))

    # Resize to final target output canvas size
    resized = cropped.resize(target_size, Image.Resampling.LANCZOS)
    return resized


# ---------------------------------------------------------------------------
# Helper: Pixel Color Variance Calculation
# ---------------------------------------------------------------------------

def calculate_color_variance(img: Image.Image, sample_size: int = 100) -> float:
    """Calculate overall pixel color variance across an image as a proxy for visual complexity."""
    resized = img.convert("RGB").resize((sample_size, sample_size), Image.LANCZOS)
    arr = np.array(resized, dtype=np.float32)
    return float(np.var(arr))


# ---------------------------------------------------------------------------
# Step 3: Background Removal (Alpha matting, Feathering, Color Decontamination)
# ---------------------------------------------------------------------------

def remove_background(img: Image.Image) -> Image.Image:
    """Removes the background using rembg (hard cutout), feathers edges, and decontaminates hair fringe."""
    log.info("Running rembg background removal with alpha matting...")
    cutout = remove(
        img,
        alpha_matting=True,
        alpha_matting_foreground_threshold=240,
        alpha_matting_background_threshold=10,
        alpha_matting_erode_size=10
    )

    np_cutout = np.array(cutout)
    if np_cutout.ndim < 3 or np_cutout.shape[2] < 4:
        log.error("Background removal returned empty result: cutout has no alpha channel (cutout zero-size).")
        raise ValueError("Background removal returned empty result (cutout zero-size or invalid format)")

    rgb = np_cutout[:, :, :3]
    alpha = np_cutout[:, :, 3]

    # Pre-feathering validation: check if cutout is non-empty/non-transparent
    non_zero_alpha = np.count_nonzero(alpha > 20)
    min_required_pixels = max(10, int(img.width * img.height * 0.001))
    if non_zero_alpha < min_required_pixels:
        log.error(
            f"Background removal returned empty result: cutout contains zero non-transparent foreground pixels "
            f"(rembg returned empty / cutout zero-size: {non_zero_alpha} pixels > 20 alpha vs {min_required_pixels} required)."
        )
        raise ValueError("Background removal returned empty result (cutout zero-size or fully transparent)")

    # 1. Edge Feathering: Apply a 1.5px Gaussian Blur to the alpha channel
    log.info("Feathering mask edges...")
    alpha_blurred = cv2.GaussianBlur(alpha, (5, 5), 1.5)

    # 2. Color Decontamination: Inpaint transparent and semi-transparent regions
    # to extend solid character colors into the edges, removing background bleed.
    log.info("Decontaminating edge color fringes...")
    inpaint_mask = (alpha < 230).astype(np.uint8) * 255
    decontaminated_rgb = cv2.inpaint(rgb, inpaint_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

    # Reassemble RGBA image
    final_np = np.zeros_like(np_cutout)
    final_np[:, :, :3] = decontaminated_rgb
    final_np[:, :, 3] = alpha_blurred

    return Image.fromarray(final_np, "RGBA")


# ---------------------------------------------------------------------------
# Step 4: Background Color Selection & Composition
# ---------------------------------------------------------------------------

VIBRANT_PALETTE = {
    "#00A896": (0, 168, 150),     # Teal
    "#FF5E7E": (255, 94, 126),    # Hot Pink
    "#FFD166": (255, 209, 102),   # Vibrant Yellow
    "#7209B7": (114, 9, 183),     # Vivid Purple
    "#F77F00": (247, 127, 0),     # Coral Orange
    "#06D6A0": (6, 214, 160),     # Mint Green
    "#118AB2": (17, 138, 178),    # Sky Blue
    "#E63946": (230, 57, 70),     # Crimson Red
}

def color_distance(c1, c2) -> float:
    """Human-perception-weighted distance between two RGB colors."""
    r_mean = (c1[0] + c2[0]) / 2
    r = c1[0] - c2[0]
    g = c1[1] - c2[1]
    b = c1[2] - c2[2]
    return np.sqrt((2 + r_mean/256.0)*r**2 + 4*g**2 + (2 + (255-r_mean)/256.0)*b**2)


def extract_dominant_colors(pixels, k=3, max_iter=10) -> np.ndarray:
    """Standard K-Means clustering in NumPy to extract dominant colors."""
    if len(pixels) > 5000:
        indices = np.random.choice(len(pixels), 5000, replace=False)
        pixels = pixels[indices]
    
    pixels = pixels.astype(float)
    unique_pixels = np.unique(pixels, axis=0)
    
    if len(unique_pixels) >= k:
        centroids = unique_pixels[np.random.choice(len(unique_pixels), k, replace=False)]
    else:
        centroids = pixels[np.random.choice(len(pixels), k, replace=True)]

    for _ in range(max_iter):
        diff = pixels[:, np.newaxis, :] - centroids[np.newaxis, :, :]
        dist_sq = np.sum(diff**2, axis=2)
        labels = np.argmin(dist_sq, axis=1)

        new_centroids = np.zeros_like(centroids)
        for j in range(k):
            mask = (labels == j)
            if np.any(mask):
                new_centroids[j] = pixels[mask].mean(axis=0)
            else:
                new_centroids[j] = centroids[j]
        
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
        
    return centroids.astype(int)


def apply_vibrant_background(cutout_img: Image.Image) -> tuple[Image.Image, str]:
    """Extracts dominant character colors and composites onto a high-contrast vibrant background.
    
    Returns a tuple: (Composited Image, hex color code of background).
    """
    log.info("Sampling dominant colors from character pixels...")
    np_img = np.array(cutout_img)
    if np_img.ndim < 3 or np_img.shape[2] < 4:
        log.error("Character-cutout compositing failed: input cutout image has no alpha channel (cutout zero-size).")
        raise ValueError("Character-cutout compositing failed: cutout image lacks alpha channel")

    rgb = np_img[:, :, :3]
    alpha = np_img[:, :, 3]

    # Pre-compositing validation: verify cutout is non-empty/non-transparent
    non_zero_alpha = np.count_nonzero(alpha > 20)
    min_required_pixels = max(10, int(cutout_img.width * cutout_img.height * 0.001))
    if non_zero_alpha < min_required_pixels:
        log.error(
            f"Character-cutout compositing failed: cutout image passed into paste step is empty or transparent "
            f"(cutout zero-size: {non_zero_alpha} pixels > 20 alpha vs {min_required_pixels} required)."
        )
        raise ValueError("Character-cutout compositing failed: cutout image is zero-size or transparent")

    # Only sample solid/mostly-opaque pixels
    solid_pixels = rgb[alpha > 200]
    if len(solid_pixels) == 0:
        solid_pixels = rgb.reshape(-1, 3)

    dominant_colors = extract_dominant_colors(solid_pixels, k=3)
    log.info(f"Dominant colors extracted: {dominant_colors.tolist()}")

    # Select background color maximizing the minimum distance to character colors
    best_bg_hex = None
    max_min_dist = -1.0

    for bg_hex, bg_rgb in VIBRANT_PALETTE.items():
        min_dist = min(color_distance(bg_rgb, dom) for dom in dominant_colors)
        if min_dist > max_min_dist:
            max_min_dist = min_dist
            best_bg_hex = bg_hex

    log.info(f"Selected highest-contrast background color: {best_bg_hex}")

    # Composite cutout on solid background
    bg_rgb = VIBRANT_PALETTE[best_bg_hex]
    bg_img = Image.new("RGBA", cutout_img.size, bg_rgb + (255,))
    composited = Image.alpha_composite(bg_img, cutout_img)

    # Post-compositing validation: confirm the paste actually changed the background
    variance = calculate_color_variance(composited)
    comp_rgb = np.array(composited.convert("RGB"), dtype=np.int16)
    bg_arr = np.array(bg_rgb, dtype=np.int16)
    pixel_diffs = np.count_nonzero(np.any(np.abs(comp_rgb - bg_arr) > 15, axis=2))
    diff_fraction = pixel_diffs / (cutout_img.width * cutout_img.height)

    MIN_COMPOSITED_VARIANCE = 50.0
    MIN_DIFF_FRACTION = 0.005

    if variance < MIN_COMPOSITED_VARIANCE or diff_fraction < MIN_DIFF_FRACTION:
        log.error(
            f"Character-cutout compositing failed: paste was a no-op or produced a flat background canvas with low pixel variance "
            f"(variance={variance:.2f} < {MIN_COMPOSITED_VARIANCE}, diff_fraction={diff_fraction:.4f} < {MIN_DIFF_FRACTION})."
        )
        raise ValueError(
            f"Character-cutout compositing failed: paste no-op / composited canvas flat color (variance={variance:.2f})"
        )

    return composited, best_bg_hex


# ---------------------------------------------------------------------------
# Step 5: Best-Panel Selection
# ---------------------------------------------------------------------------

# ── Adjustable Scoring Weights ─────────────────────────────────────────────
# Tune these to shift which qualities matter most for thumbnail engagement.
# All weights are multiplied by their respective 0-10 normalized sub-scores.
WEIGHT_FACE_AREA       = 2.0   # Bigger face = more engaging closeup
WEIGHT_EXPRESSION      = 3.0   # Expressive/dramatic face = higher click-through
WEIGHT_GAZE_TOWARD_CAM = 1.5   # Looking at viewer = more personal connection
WEIGHT_SHARPNESS       = 1.0   # Sharp image quality (penalize blurry)
WEIGHT_TEXT_OCCLUSION   = -2.5  # Penalty: text covering the face hurts quality


@dataclass
class PanelScore:
    """Detailed scoring breakdown for a single candidate panel."""
    index: int
    face_bbox: tuple | None
    face_area_score: float = 0.0       # 0-10
    expression_score: float = 0.0      # 0-10
    gaze_score: float = 0.0            # 0-10
    sharpness_score: float = 0.0       # 0-10
    text_occlusion_score: float = 0.0  # 0-10 (higher = MORE occluded = bad)
    engagement_score: float = 0.0      # weighted composite
    expression_detail: str = ""
    gaze_detail: str = ""

    def compute_engagement(self):
        self.engagement_score = (
            WEIGHT_FACE_AREA       * self.face_area_score +
            WEIGHT_EXPRESSION      * self.expression_score +
            WEIGHT_GAZE_TOWARD_CAM * self.gaze_score +
            WEIGHT_SHARPNESS       * self.sharpness_score +
            WEIGHT_TEXT_OCCLUSION   * self.text_occlusion_score
        )


class GeminiExpressionGaze(BaseModel):
    """Structured output schema for Gemini expression + gaze evaluation."""
    expression_score: float = PydanticField(
        description="0-10 score for facial expressiveness. "
        "High: crying, blushing, wide-eyed shock, open-mouth scream, intense stare. "
        "Low: neutral, closed eyes, calm."
    )
    expression_detail: str = PydanticField(
        description="One short sentence describing the expression."
    )
    gaze_score: float = PydanticField(
        description="0-10 score for how directly the character looks toward the viewer/camera. "
        "10 = direct eye contact with viewer. 5 = slight angle. 0 = full profile or averted."
    )
    gaze_detail: str = PydanticField(
        description="One short sentence describing gaze direction."
    )


# ── Sub-Scorers ────────────────────────────────────────────────────────────

def _score_face_area(face_bbox: tuple, img_w: int, img_h: int) -> float:
    """Score 0-10 based on how much of the image the face occupies."""
    if face_bbox is None:
        return 0.0
    _, _, fw, fh = face_bbox
    ratio = (fw * fh) / (img_w * img_h)
    # Map ratio to 0-10: 0.40+ = 10, 0.02 = 1
    score = min(10.0, max(0.0, ratio * 25.0))
    return round(score, 2)


def _score_sharpness(img: Image.Image, face_bbox: tuple | None) -> float:
    """Score 0-10 based on Laplacian variance of the face region (or full image if no face)."""
    gray = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    if face_bbox is not None:
        x, y, w, h = face_bbox
        # Add some padding
        pad = int(min(w, h) * 0.1)
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(gray.shape[1], x + w + pad)
        y2 = min(gray.shape[0], y + h + pad)
        gray = gray[y1:y2, x1:x2]

    if gray.size == 0:
        return 0.0

    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    # Map: 0-2000+ variance to 0-10 score. Most manga panels are 200-1500.
    score = min(10.0, laplacian_var / 200.0)
    return round(score, 2)


def _score_text_occlusion(img: Image.Image, face_bbox: tuple | None) -> float:
    """Score 0-10 for how much of the face bbox is covered by detected text.
    
    Uses a quick EasyOCR pass (reuses cached reader). Higher = more occluded = worse.
    """
    if face_bbox is None:
        return 0.0

    fx, fy, fw, fh = face_bbox
    face_area = fw * fh
    if face_area <= 0:
        return 0.0

    reader = _get_ocr_reader()
    np_img = np.array(img.convert("RGB"))
    cv_img = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)
    ocr_results = reader.readtext(cv_img)

    occluded_area = 0
    for bbox, text, conf in ocr_results:
        txs = [pt[0] for pt in bbox]
        tys = [pt[1] for pt in bbox]
        t_left, t_right = min(txs), max(txs)
        t_top, t_bottom = min(tys), max(tys)

        # Compute intersection with face bbox
        inter_left = max(fx, t_left)
        inter_top = max(fy, t_top)
        inter_right = min(fx + fw, t_right)
        inter_bottom = min(fy + fh, t_bottom)

        if inter_left < inter_right and inter_top < inter_bottom:
            occluded_area += (inter_right - inter_left) * (inter_bottom - inter_top)

    occlusion_ratio = occluded_area / face_area
    score = min(10.0, occlusion_ratio * 10.0)
    return round(score, 2)


def _score_expression_and_gaze(
    img: Image.Image,
    face_bbox: tuple,
) -> tuple[float, str, float, str]:
    """Use Gemini vision to score facial expression intensity and gaze direction.
    
    Returns (expression_score, expression_detail, gaze_score, gaze_detail).
    """
    gemini_keys = getattr(config, "GEMINI_API_KEYS", [])
    if not gemini_keys:
        gemini_keys = [None]

    # Crop face region with padding for Gemini
    fx, fy, fw, fh = face_bbox
    pad = int(max(fw, fh) * 0.3)
    left = max(0, fx - pad)
    top = max(0, fy - pad)
    right = min(img.width, fx + fw + pad)
    bottom = min(img.height, fy + fh + pad)
    face_crop = img.crop((left, top, right, bottom))

    # Convert to bytes
    buf = io.BytesIO()
    face_crop.convert("RGB").save(buf, format="JPEG", quality=85)
    face_part = types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")

    prompt = """Analyze this anime/manga character's face in the image.

Score two things:
1. EXPRESSION: How expressive/dramatic is the face? 
   High scores (7-10): crying, blushing, wide-eyed shock, open-mouth scream, intense stare, tears.
   Medium scores (4-6): smiling, smirking, mild surprise, slight blush.
   Low scores (0-3): neutral, calm, closed eyes, sleeping.

2. GAZE: How directly is the character looking at the viewer/camera?
   10 = direct eye contact with the viewer (looking straight out of the image).
   5-7 = slight angle but mostly toward viewer.
   2-4 = looking to the side, at another character, or downward.
   0-1 = full profile view, eyes completely averted, or eyes closed.
"""

    def _do_score(client, model_name):
        return client.models.generate_content(
            model=model_name,
            contents=[prompt, face_part],
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=GeminiExpressionGaze,
            ),
        )

    try:
        resp = config.call_gemini_with_retry(_do_score, models_to_try=["gemini-2.5-flash", "gemini-2.0-flash"])
        data = json.loads(resp.text.strip())
        return (
            float(data.get("expression_score", 5.0)),
            data.get("expression_detail", ""),
            float(data.get("gaze_score", 5.0)),
            data.get("gaze_detail", ""),
        )
    except Exception as e:
        log.warning(f"Gemini expression/gaze scoring failed: {e}")

    # Fallback defaults if Gemini unavailable
    return (5.0, "Unable to evaluate", 5.0, "Unable to evaluate")


# ── Main Selection Function ───────────────────────────────────────────────

def select_best_panel(
    candidates: list[tuple[Image.Image, tuple]],
) -> tuple[int, Image.Image, tuple, list[PanelScore]]:
    """Score and select the best thumbnail panel from a list of candidates.
    
    Args:
        candidates: List of (PIL Image, face_bbox) tuples. face_bbox is (x, y, w, h)
                    from the anime face cascade detector. Pass None for face_bbox
                    if face detection hasn't been run yet (it will be run here).
    
    Returns:
        (best_index, best_image, best_face_bbox, all_scores):
            - best_index: index into the candidates list
            - best_image: the selected PIL Image
            - best_face_bbox: the face bbox for the selected image
            - all_scores: list of PanelScore for all candidates (for logging)
    """
    if not candidates:
        raise ValueError("No candidates provided to select_best_panel")

    all_scores: list[PanelScore] = []
    cascade = _get_face_cascade()

    log.info(f"Scoring {len(candidates)} candidate panels...")

    for i, (img, face_bbox) in enumerate(candidates):
        # Run face detection if not already done
        if face_bbox is None:
            gray = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
            gray = cv2.equalizeHist(gray)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4, minSize=(48, 48))
            if len(faces) > 0:
                face_bbox = tuple(max(faces, key=lambda f: f[2] * f[3]))

        ps = PanelScore(index=i, face_bbox=face_bbox)

        # 1. Face area
        ps.face_area_score = _score_face_area(face_bbox, img.width, img.height)

        # 2. Sharpness
        ps.sharpness_score = _score_sharpness(img, face_bbox)

        # 3. Text occlusion
        ps.text_occlusion_score = _score_text_occlusion(img, face_bbox)

        # 4+5. Expression + Gaze (bundled Gemini call)
        if face_bbox is not None:
            expr_s, expr_d, gaze_s, gaze_d = _score_expression_and_gaze(img, face_bbox)
            ps.expression_score = expr_s
            ps.expression_detail = expr_d
            ps.gaze_score = gaze_s
            ps.gaze_detail = gaze_d
            time.sleep(0.5)  # Light rate-limit cushion between Gemini calls
        else:
            log.warning(f"  Panel {i}: no face detected — expression/gaze default to 0")

        ps.compute_engagement()
        all_scores.append(ps)

        log.info(
            f"  Panel {i}: engagement={ps.engagement_score:.1f}  "
            f"[face_area={ps.face_area_score}, expr={ps.expression_score}, "
            f"gaze={ps.gaze_score}, sharp={ps.sharpness_score}, "
            f"occlusion={ps.text_occlusion_score}]  "
            f"expr: {ps.expression_detail}  gaze: {ps.gaze_detail}"
        )

    # Select highest engagement score
    best = max(all_scores, key=lambda s: s.engagement_score)
    best_img, best_bbox = candidates[best.index]

    log.info(
        f"Selected panel {best.index} with engagement score {best.engagement_score:.1f} "
        f"(face_area={best.face_area_score}, expression={best.expression_score}, "
        f"gaze={best.gaze_score}, sharpness={best.sharpness_score}, "
        f"occlusion={best.text_occlusion_score})"
    )

    return best.index, best_img, best_bbox, all_scores


# ---------------------------------------------------------------------------
# Step 6: Hook Text Overlay
# ---------------------------------------------------------------------------

def _find_system_font(fallback_paths=None) -> str | None:
    if fallback_paths is None:
        fallback_paths = []
    # Standard directories
    dirs = [
        Path("/System/Library/Fonts"),
        Path("/Library/Fonts"),
        Path("~/Library/Fonts").expanduser(),
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path("C:/Windows/Fonts"),
    ]
    
    # Try the fallback paths first
    for p in fallback_paths:
        if p and Path(p).exists():
            return str(p)
            
    # Look for matching file names (case-insensitive)
    targets = [
        "arialbd.ttf", "arial bold.ttf", "Arial Bold.ttf", "Impact.ttf", "Impact.ttc",
        "Helvetica-Bold.ttf", "HelveticaNeue.ttc", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"
    ]
    for d in dirs:
        if d.exists():
            try:
                for path in d.glob("**/*"):
                    if path.is_file() and (path.suffix.lower() in (".ttf", ".ttc", ".otf")):
                        if any(t.lower() == path.name.lower() or t.lower().replace(" ", "") == path.name.lower() for t in targets):
                            return str(path)
            except Exception:
                continue
                        
    # Last resort: just find ANY ttf/otf/ttc file in standard directories
    for d in dirs:
        if d.exists():
            try:
                for path in d.glob("**/*"):
                    if path.is_file() and path.suffix.lower() in (".ttf", ".otf", ".ttc"):
                        return str(path)
            except Exception:
                continue
    return None

_hook_font_cache: dict[int, ImageFont.FreeTypeFont] = {}


def _get_hook_font(size: int) -> ImageFont.ImageFont:
    """Load (and cache) the bold font used for the thumbnail hook text."""
    if size in _hook_font_cache:
        return _hook_font_cache[size]

    config_path = getattr(config, "THUMBNAIL_HOOK_FONT_PATH", None)
    font_path = _find_system_font(fallback_paths=[config_path])
    if font_path:
        try:
            font = ImageFont.truetype(font_path, size)
            _hook_font_cache[size] = font
            return font
        except Exception as e:
            log.warning(f"Failed to load font {font_path}: {e}")

    log.warning(
        "No TrueType bold font found for thumbnail hook text — falling back "
        "to PIL's default bitmap font (will look small/unstyled)."
    )
    font = ImageFont.load_default()
    _hook_font_cache[size] = font
    return font


def _wrap_hook_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    """Greedy word-wrap so the hook text fits within max_width pixels."""
    words = text.split()
    lines: list[str] = []
    current: list[str] = []

    for word in words:
        trial = " ".join(current + [word])
        bbox = draw.textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] <= max_width or not current:
            current.append(word)
        else:
            lines.append(" ".join(current))
            current = [word]
    if current:
        lines.append(" ".join(current))
    return lines


def add_hook_text_overlay(
    image: str | Path | Image.Image,
    hook_text: str,
    output_path: str | Path | None = None,
    max_words: int = 8,
    position: str = "top",
) -> Path | Image.Image:
    """Burn the script's hook text onto the finished thumbnail image.

    This is the "why should I watch this" line — the same opening hook used
    for the subtitle hook-card concept — rendered directly onto the static
    thumbnail-intro-frame PNG so it reads as a real thumbnail even before
    any caption appears. Matches the bold-white/black-stroke, all-caps style
    used elsewhere in the pipeline for maximum legibility over busy art.

    Args:
        image: Path to the thumbnail PNG, or an already-loaded PIL Image.
        hook_text: The script's hook line (script.hook). Truncated to the
                   first `max_words` words for a punchy thumbnail treatment.
        output_path: Where to save the result. If omitted and `image` was a
                     path, overwrites that same path. If `image` was a PIL
                     Image, this must be provided or the Image is returned
                     without saving.
        max_words: Max words to keep from hook_text (default 8).
        position: "top" or "bottom" — which third of the image to anchor to.

    Returns:
        Path to the saved PNG if a path was written, otherwise the PIL Image.
    """
    if not hook_text or not hook_text.strip():
        log.error("CRITICAL: add_hook_text_overlay called with empty hook_text! Skipping overlay.")
        if isinstance(image, (str, Path)):
            return Path(image)
        return image

    src_path = None
    if isinstance(image, (str, Path)):
        src_path = Path(image)
        img = Image.open(src_path).convert("RGB")
    else:
        img = image.convert("RGB")


    draw = ImageDraw.Draw(img)
    w, h = img.size

    words = hook_text.strip().upper().split()
    display_text = " ".join(words[:max_words])
    if len(words) > max_words:
        display_text += "..."

    margin = int(w * 0.06)
    max_text_width = w - 2 * margin

    # Start large and shrink until the wrapped text fits comfortably
    # (max 3 lines) within the image width and a reasonable height band.
    font_size = int(h * 0.09)
    min_font_size = int(h * 0.035)
    lines: list[str] = []
    font = None

    while font_size >= min_font_size:
        font = _get_hook_font(font_size)
        lines = _wrap_hook_text(draw, display_text, font, max_text_width)
        if len(lines) <= 3:
            break
        font_size -= 4

    line_height = int(font_size * 1.25)
    block_height = line_height * len(lines)

    if position == "bottom":
        y = h - block_height - int(h * 0.08)
    else:
        y = int(h * 0.06)

    stroke_w = max(2, font_size // 14)

    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        line_w = bbox[2] - bbox[0]
        x = (w - line_w) // 2
        draw.text(
            (x, y),
            line,
            font=font,
            fill=(255, 255, 255),
            stroke_width=stroke_w,
            stroke_fill=(0, 0, 0),
        )
        y += line_height

    if output_path is None:
        output_path = src_path
    if output_path is None:
        log.warning(
            "add_hook_text_overlay: no output_path given and no source path "
            "to overwrite — returning in-memory image without saving"
        )
        return img

    output_path = Path(output_path)
    img.save(output_path)
    log.info(f"Hook text overlay saved: {output_path} ('{display_text}')")
    return output_path

