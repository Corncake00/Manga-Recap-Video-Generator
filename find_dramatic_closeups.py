"""
find_dramatic_closeups.py
--------------------------
manga_title -> ranked list of high-res, full-color, dramatic close-up crops
               of the FEMALE MAIN CHARACTER, sourced from official cover art.

Pipeline:
  1. AniList GraphQL   -> resolve title, synopsis, and character list
                          (role=MAIN, gender=Female) + her reference portrait
  2. MangaDex API      -> pull all official cover-art images for the title
                          (full color, high-res -- not manga panels)
  3. Anime face detect -> filter covers down to actual close-up portraits
  4. Gemini vision     -> confirm identity match against the AniList reference
                          + score dramatic/emotional intensity of expression
  5. Output            -> top-N ranked crops saved as PNG, no text overlay

Requires network access to graphql.anilist.co and api.mangadex.org --
run this in your normal pipeline environment, not a sandboxed one.

pip install requests pillow opencv-python-headless google-generativeai
"""

import io
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

import config

from modules.thumbnail_processor import remove_text_and_bubbles, _find_system_font, calculate_color_variance

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

ANILIST_URL = "https://graphql.anilist.co"
MANGADEX_API = "https://api.mangadex.org"
CASCADE_PATH = Path(__file__).parent / "lbpcascade_animeface.xml"

MIN_FACE_AREA_RATIO = 0.02   # lowered from 0.05 — borderline (0.02–0.05) candidates are
                             # logged with a warning and let through for Gemini to quality-gate
                             # instead of being silently discarded at the filter stage.
MIN_FACE_AREA_RATIO_WARN = 0.05  # threshold below which a borderline warning is logged
TOP_N_OUTPUT = 1
OUTPUT_DIR = Path(__file__).parent / "dramatic_closeups"

GEMINI_MODEL = "gemini-2.5-flash"   # aligned with workspace models
GEMINI_MODEL_FALLBACK = "gemini-2.0-flash"
GEMINI_MAX_RETRIES = 3
GEMINI_BASE_DELAY = 4  # seconds, doubles each retry (exponential backoff)


@dataclass
class CoverCandidate:
    url: str
    image: Image.Image
    face_bbox: tuple
    face_area_ratio: float
    is_female_mc: bool = False
    drama_score: float = 0.0
    reasoning: str = ""


# ---------------------------------------------------------------------------
# Step 1: AniList -- resolve manga + female MC reference
# ---------------------------------------------------------------------------

# NOTE: AniList's *singular* `Media(search: ...)` field returns an HTTP 404
# (not a normal empty/null GraphQL response) when nothing matches -- see
# https://docs.anilist.co/guide/graphql/queries/media ("If the ID does not
# match up with a media, you will receive a 404 response code", which also
# applies to a search with zero hits). Scraper-site titles (mangapill/
# mangakakalot raw romanized names) frequently don't match AniList's search
# index exactly, so that 404 was showing up as a hard crash on every such
# title. Querying through `Page { media(...) }` instead never 404s on a miss
# -- it just returns an empty list -- so a title miss can be handled as data
# instead of an exception.
ANILIST_SEARCH_QUERY = """
query ($search: String) {
  Page(page: 1, perPage: 1) {
    media(search: $search, type: MANGA) {
      id
      title { romaji english }
      description(asHtml: false)
      coverImage { extraLarge large }
      characters(role: MAIN, sort: RELEVANCE) {
        edges {
          node {
            id
            name { full }
            gender
            image { large }
          }
        }
      }
    }
  }
}
"""

# Fallback query -- no role filter. Used when a title has no characters tagged
# role:MAIN on AniList (common for smaller/newer series that haven't been fully
# curated). Still sorted by relevance, so the protagonist is normally still
# first, just without the reliability of an explicit MAIN tag.
ANILIST_SEARCH_QUERY_ANY_ROLE = """
query ($search: String) {
  Page(page: 1, perPage: 1) {
    media(search: $search, type: MANGA) {
      id
      title { romaji english }
      description(asHtml: false)
      coverImage { extraLarge large }
      characters(sort: RELEVANCE) {
        edges {
          node {
            id
            name { full }
            gender
            image { large }
          }
        }
      }
    }
  }
}
"""

# ID-based lookup, used once we already have a confirmed AniList id (either
# from a direct search hit or the MAL-ID bridge below) and just need the
# any-role character fallback. Querying by id instead of re-searching the
# raw title again avoids AniList's fuzzy search landing on a *different*
# title on the second call.
ANILIST_BY_ID_ANY_ROLE_QUERY = """
query ($id: Int) {
  Media(id: $id, type: MANGA) {
    id
    title { romaji english }
    description(asHtml: false)
    coverImage { extraLarge large }
    characters(sort: RELEVANCE) {
      edges {
        node {
          id
          name { full }
          gender
          image { large }
        }
      }
    }
  }
}
"""

# Exact-match lookup by MyAnimeList id -- see _resolve_via_mal_bridge below.
ANILIST_BY_MAL_ID_QUERY = """
query ($malId: Int) {
  Media(idMal: $malId, type: MANGA) {
    id
    title { romaji english }
    description(asHtml: false)
    coverImage { extraLarge large }
    characters(role: MAIN, sort: RELEVANCE) {
      edges {
        node {
          id
          name { full }
          gender
          image { large }
        }
      }
    }
  }
}
"""


def _query_anilist_page(title: str, query: str, headers: dict) -> dict | None:
    """Search AniList via a Page query. Returns None on zero matches instead
    of raising -- a miss is expected/normal here, not an error."""
    resp = requests.post(
        ANILIST_URL,
        json={"query": query, "variables": {"search": title}},
        headers=headers,
        timeout=15,
    )
    resp.raise_for_status()
    media_list = resp.json()["data"]["Page"]["media"]
    return media_list[0] if media_list else None


def _query_anilist_by_id(media_id: int, query: str, headers: dict) -> dict | None:
    resp = requests.post(
        ANILIST_URL,
        json={"query": query, "variables": {"id": media_id}},
        headers=headers,
        timeout=15,
    )
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.json()["data"]["Media"]


def _resolve_via_mal_bridge(title: str, headers: dict) -> dict | None:
    """Bridge a scraper-site title (mangapill/mangakakalot, usually a raw
    romanized/JP name) to AniList through MyAnimeList's id space, for titles
    AniList's own search comes up empty on.

    MAL/Jikan's title search tends to match aggregator-style titles more
    reliably than AniList's search does, and AniList exposes `idMal` for an
    exact cross-reference -- so bridging through the MAL id sidesteps fuzzy
    title matching on the AniList side entirely.
    """
    try:
        resp = _jikan_get(JIKAN_SEARCH_URL, params={"q": title, "limit": 1})
        results = resp.json().get("data", [])
        if not results:
            return None
        mal_id = results[0]["mal_id"]
        mal_title = results[0].get("title", title)
    except Exception as e:
        print(f"  [fallback] MAL title search for '{title}' failed: {e}")
        return None

    try:
        resp = requests.post(
            ANILIST_URL,
            json={"query": ANILIST_BY_MAL_ID_QUERY, "variables": {"malId": mal_id}},
            headers=headers,
            timeout=15,
        )
        if resp.status_code == 404:
            print(f"  [fallback] MAL match '{mal_title}' (id={mal_id}) has no linked AniList entry")
            return None
        resp.raise_for_status()
        media = resp.json()["data"]["Media"]
        if media:
            print(f"  [fallback] bridged via MyAnimeList: '{title}' -> MAL '{mal_title}' -> AniList id {media['id']}")
        return media
    except Exception as e:
        print(f"  [fallback] AniList idMal={mal_id} lookup failed: {e}")
        return None


JIKAN_SEARCH_URL = "https://api.jikan.moe/v4/manga"
JIKAN_MAX_RETRIES = 3
JIKAN_BASE_DELAY = 3  # seconds, doubles each retry


def _jikan_get(url: str, params: dict | None = None) -> requests.Response:
    """GET with retry/backoff for Jikan. Jikan's public API frequently returns
    transient 502/503/504s under normal load -- these are not "no data"
    responses and should not be treated as a permanent miss."""
    last_exc = None
    for attempt in range(JIKAN_MAX_RETRIES):
        try:
            resp = requests.get(url, params=params, timeout=15)
            if resp.status_code in (502, 503, 504):
                raise requests.HTTPError(f"{resp.status_code} Server Error (transient)", response=resp)
            resp.raise_for_status()
            return resp
        except (requests.HTTPError, requests.ConnectionError, requests.Timeout) as e:
            last_exc = e
            if attempt < JIKAN_MAX_RETRIES - 1:
                delay = JIKAN_BASE_DELAY * (2 ** attempt)
                print(f"  [fallback] Jikan request failed ({e}) -- retrying in {delay}s...")
                time.sleep(delay)
    raise last_exc


def _jikan_fallback_female_mc(title: str, synopsis: str) -> dict | None:
    """Last-resort character lookup via MyAnimeList (through Jikan) for series
    AniList has no character data for at all.

    Jikan tags character `role` (Main/Supporting) but, unlike AniList, does NOT
    expose a gender field -- so we can't filter on gender directly. Instead we
    grab the Main-role characters and ask Gemini (text-only, cheap) to pick out
    the female lead by name against the synopsis. Returns None if MAL has no
    match/characters either, or Gemini can't confidently identify one.
    """
    try:
        search_resp = _jikan_get(
            JIKAN_SEARCH_URL,
            params={"q": title, "limit": 1},
        )
        results = search_resp.json().get("data", [])
        if not results:
            return None
        mal_id = results[0]["mal_id"]

        time.sleep(1.0)  # be polite to Jikan's rate limit
        chars_resp = _jikan_get(f"{JIKAN_SEARCH_URL}/{mal_id}/characters")
        char_data = chars_resp.json().get("data", [])
        main_chars = [c for c in char_data if c.get("role") == "Main"] or char_data
        if not main_chars:
            return None

        names = [c["character"]["name"] for c in main_chars]
        if len(names) == 1:
            picked_name = names[0]
        else:
            def _do_jikan_pick(client, model_name):
                return client.models.generate_content(
                    model=model_name,
                    contents=(
                        f"Synopsis: {synopsis}\n\n"
                        f"Character names: {', '.join(names)}\n\n"
                        f"Which ONE of these character names is the FEMALE lead/love interest? "
                        f"Reply with just her exact name from the list, nothing else."
                    ),
                    config=types.GenerateContentConfig(temperature=0.0),
                )
            try:
                resp = config.call_gemini_with_retry(_do_jikan_pick, models_to_try=[GEMINI_MODEL, GEMINI_MODEL_FALLBACK])
                answer = (resp.text or "").strip()
                picked_name = next((n for n in names if n.lower() in answer.lower()), None)
            except Exception as e:
                print(f"  [fallback] Jikan picked_name lookup failed: {e}")
                return None

        match = next(c for c in main_chars if c["character"]["name"] == picked_name)
        return {
            "female_mc_name": picked_name,
            "female_mc_ref_image_url": match["character"]["images"]["jpg"]["image_url"],
            "anilist_cover_url": None,
        }
    except Exception as e:
        print(f"  [fallback] Jikan/MAL lookup failed: {e}")
        return None


def resolve_manga_and_female_mc(title: str) -> dict | None:
    """Resolve character identity for a title. Returns None (never raises for
    a "not found" case) if no identity can be resolved anywhere -- callers
    should treat that as "proceed without a specific character to match,"
    not as a fatal error."""
    headers = {
        "User-Agent": "manga-recap-pipeline/1.0 (educational project; anilist-lookup)",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    media = _query_anilist_page(title, ANILIST_SEARCH_QUERY, headers)

    if media is None:
        # AniList's own search came up empty (this used to hard-crash on a
        # 404 from the old singular Media(search:) query). Bridge through
        # MyAnimeList's id space instead, since MAL search tends to match
        # scraper-site titles more reliably.
        print(f"  [fallback] no direct AniList match for '{title}' -- trying MyAnimeList bridge...")
        media = _resolve_via_mal_bridge(title, headers)

    if media is None:
        # AniList has nothing for this title at all, direct or bridged. Try
        # Jikan/MAL on its own -- no synopsis to hand Gemini in this branch,
        # but still better than giving up.
        print(f"  [fallback] no AniList entry at all for '{title}' -- trying MyAnimeList directly...")
        jikan_result = _jikan_fallback_female_mc(title, synopsis="")
        if jikan_result is None:
            print(f"  [fallback] no character identity found anywhere for '{title}'")
            return None
        return {
            "anilist_id": None,
            "title_english": title,
            "synopsis": "",
            "female_mc_name": jikan_result["female_mc_name"],
            "female_mc_ref_image_url": jikan_result["female_mc_ref_image_url"],
            "anilist_cover_url": None,
        }

    def _first_female(edges):
        for edge in edges:
            node = edge["node"]
            gender = node.get("gender")
            if gender and gender.lower() == "female":
                return node
        return None

    female_mc = _first_female(media["characters"]["edges"])

    if female_mc is None:
        # role:MAIN came back empty/male-only -- likely a series whose
        # characters haven't been role-tagged on AniList yet. Retry without
        # the role filter, by id (not by re-searching the title again, which
        # risks AniList's fuzzy search landing on a different result the
        # second time around).
        print(f"  [fallback] no role:MAIN female character for '{title}' -- retrying without role filter...")
        media_any = _query_anilist_by_id(media["id"], ANILIST_BY_ID_ANY_ROLE_QUERY, headers)
        if media_any is not None:
            female_mc = _first_female(media_any["characters"]["edges"])
            if female_mc is not None:
                media = media_any  # use this response's id/title/description too

    if female_mc is None:
        # AniList has no usable character data at all for this title (common
        # for small/newer series). Fall back to MyAnimeList via Jikan before
        # giving up entirely.
        print(f"  [fallback] no female character on AniList for '{title}' -- trying MyAnimeList...")
        jikan_result = _jikan_fallback_female_mc(title, media.get("description") or "")
        if jikan_result is not None:
            cover_img_data = media.get("coverImage") or {}
            cover_url = cover_img_data.get("extraLarge") or cover_img_data.get("large") or None
            return {
                "anilist_id": media["id"],
                "title_english": media["title"]["english"] or media["title"]["romaji"],
                "synopsis": media["description"] or "",
                "female_mc_name": jikan_result["female_mc_name"],
                "female_mc_ref_image_url": jikan_result["female_mc_ref_image_url"],
                "anilist_cover_url": cover_url,
            }

    if female_mc is None:
        print(f"  [fallback] no character identity found anywhere for '{title}'")
        return None

    cover_img_data = media.get("coverImage") or {}
    cover_url = cover_img_data.get("extraLarge") or cover_img_data.get("large") or None
    return {
        "anilist_id": media["id"],
        "title_english": media["title"]["english"] or media["title"]["romaji"],
        "synopsis": media["description"] or "",
        "female_mc_name": female_mc["name"]["full"],
        "female_mc_ref_image_url": female_mc["image"]["large"],
        "anilist_cover_url": cover_url,
    }


# ---------------------------------------------------------------------------
# Step 2: MangaDex -- pull official cover art
# ---------------------------------------------------------------------------

def _search_mangadex_title(title: str) -> dict | None:
    """Raw MangaDex `/manga` title search. Returns the top hit dict, or None
    on zero results (not an error -- callers decide what to do about a miss).
    
    Uses fuzzy title matching (difflib.SequenceMatcher) to avoid near-miss
    failures where the scraper title differs slightly from MangaDex's index."""
    import difflib
    resp = requests.get(
        f"{MANGADEX_API}/manga",
        params={"title": title, "limit": 10},
        timeout=15,
    )
    resp.raise_for_status()
    results = resp.json()["data"]
    if not results:
        return None

    title_lower = title.lower().strip()

    def _best_title_score(entry: dict) -> float:
        """Return the highest fuzzy similarity score across all title variants."""
        attrs = entry.get("attributes", {})
        titles = attrs.get("title", {})
        alt_titles_list = attrs.get("altTitles", [])
        candidates = list(titles.values())
        for alt in alt_titles_list:
            candidates.extend(alt.values())
        best = 0.0
        for t in candidates:
            score = difflib.SequenceMatcher(None, title_lower, t.lower().strip()).ratio()
            best = max(best, score)
        return best

    # Always return the first (most relevant) result, but log when fuzzy score is low
    best_entry = results[0]
    best_score = _best_title_score(best_entry)
    if best_score < 0.4:
        # Try all returned results and pick the one with the highest fuzzy score
        scored = [(r, _best_title_score(r)) for r in results]
        scored.sort(key=lambda x: x[1], reverse=True)
        if scored[0][1] > best_score:
            best_entry = scored[0][0]
            best_score = scored[0][1]
        if best_score < 0.3:
            print(f"  [fuzzy] low match confidence ({best_score:.2f}) for '{title}' — may be wrong series")
            return None  # Treat as a miss to encourage better fallback
    return best_entry


def _fetch_mangadex_covers_by_title(title: str) -> list[str]:
    """Search MangaDex by title and return cover art URLs, or [] on failure.
    
    Used as Fallback #2 in the cover art chain — called when the primary
    AniList-resolution path fails to yield cover URLs."""
    try:
        top = _search_mangadex_title(title)
        if top is None:
            # Try alt titles via AniList
            for alt in _resolve_alt_titles_via_anilist(title):
                top = _search_mangadex_title(alt)
                if top is not None:
                    break
        if top is None:
            return []
        mangadex_id = top["id"]
        return fetch_cover_art_urls(mangadex_id)
    except Exception as e:
        print(f"  [cover fallback 2] MangaDex cover lookup failed: {e}")
        return []


def _resolve_alt_titles_via_anilist(title: str) -> list[str]:
    """Get AniList's english/romaji titles for a raw scraper title (e.g. a
    long romanized Mangapill/Mangakakalot title), for retrying the MangaDex
    search under a name MangaDex is more likely to actually index.

    Reuses the same AniList-direct -> MyAnimeList-bridge chain as
    resolve_manga_and_female_mc, just pulled down to title-only. Returns an
    empty list (never raises) if nothing can be resolved -- a plain "no
    fallback title available," not a fatal condition."""
    headers = {
        "User-Agent": "manga-recap-pipeline/1.0 (educational project; anilist-lookup)",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    media = _query_anilist_page(title, ANILIST_SEARCH_QUERY_ANY_ROLE, headers)
    if media is None:
        media = _resolve_via_mal_bridge(title, headers)
    if media is None:
        return []

    alt_titles = [media["title"].get("english"), media["title"].get("romaji")]
    seen = {title.strip().lower()}
    out = []
    for t in alt_titles:
        if t and t.strip().lower() not in seen:
            out.append(t)
            seen.add(t.strip().lower())
    return out


def find_mangadex_id(title: str) -> tuple[str, int | None]:
    """Returns (mangadex_id, linked_anilist_id). linked_anilist_id is None if
    MangaDex's top match has no `links.al` attribute set -- not every entry
    has one, that's not itself a sign of a wrong match.

    `title` is often the raw scraper-site title (e.g. a long romanized
    Mangapill/Mangakakalot name), which frequently doesn't match anything in
    MangaDex's own title index even when the series is on MangaDex under a
    different (usually English) title. If the direct search misses, resolve
    alternate titles via AniList/MyAnimeList and retry before giving up."""
    top = _search_mangadex_title(title)

    if top is None:
        print(f"  [fallback] no MangaDex match for '{title}' -- resolving alt titles via AniList...")
        for alt_title in _resolve_alt_titles_via_anilist(title):
            print(f"  [fallback] retrying MangaDex search with '{alt_title}'...")
            top = _search_mangadex_title(alt_title)
            if top is not None:
                print(f"  [fallback] MangaDex match found via alt title '{alt_title}'")
                break

    if top is None:
        raise ValueError(f"No MangaDex match for '{title}'")

    links = top.get("attributes", {}).get("links") or {}
    al_link = links.get("al")
    return top["id"], (int(al_link) if al_link else None)


def fetch_cover_art_urls(mangadex_id: str) -> list[str]:
    resp = requests.get(
        f"{MANGADEX_API}/cover",
        params={"manga[]": mangadex_id, "limit": 100},
        timeout=15,
    )
    resp.raise_for_status()
    urls = []
    for cover in resp.json()["data"]:
        filename = cover["attributes"]["fileName"]
        urls.append(f"https://uploads.mangadex.org/covers/{mangadex_id}/{filename}")
    return urls


def download_image(url: str) -> Image.Image | None:
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)).convert("RGB")
    except Exception as e:
        print(f"  [skip] failed to fetch {url}: {e}")
        return None


# ---------------------------------------------------------------------------
# Step 3: anime face detection / closeup filter
# ---------------------------------------------------------------------------

_face_cascade = cv2.CascadeClassifier(str(CASCADE_PATH))


def find_best_face(img: Image.Image) -> tuple | None:
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = _face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4, minSize=(48, 48))
    if len(faces) == 0:
        return None
    return max(faces, key=lambda f: f[2] * f[3])


def crop_face(img: Image.Image, bbox: tuple, target_size: tuple = (1080, 1920)) -> Image.Image:
    """Crop the face to 9:16 aspect ratio centered around the character face.

    - Horizontal centering: centers on the face bbox horizontal midpoint.
    - Vertical placement: positions the eye-line (~40% down the face bbox) at 35% from the top of the canvas.
    - Out of bounds: the crop window is shifted (not padded) to stay within the
      source image, since crop_w/crop_h are already guaranteed to fit inside the
      source dimensions by the scale-down step below. This means the final crop
      is always 100% real character/art pixels -- no solid-color letterboxing.
    """
    x, y, w, h = bbox
    face_cx = x + w / 2
    eye_line = y + 0.40 * h

    # Output aspect ratio: 9/16 = 0.5625
    canvas_w, canvas_h = target_size
    aspect_ratio = canvas_w / canvas_h

    # Face height h should occupy ~22% of the crop height
    crop_h = int(h / 0.22)
    crop_w = int(crop_h * aspect_ratio)

    # Scale crop down if it exceeds image dimensions
    if crop_h > img.height:
        crop_h = img.height
        crop_w = int(crop_h * aspect_ratio)
    if crop_w > img.width:
        crop_w = img.width
        crop_h = int(crop_w / aspect_ratio)

    # Ideal crop box coordinates in source image space (may fall outside bounds)
    crop_left = int(face_cx - crop_w / 2)
    crop_top = int(eye_line - 0.35 * crop_h)

    # Shift (not pad) the window so it stays fully inside the source image.
    # crop_w <= img.width and crop_h <= img.height are guaranteed above, so a
    # valid in-bounds position always exists.
    crop_left = max(0, min(crop_left, img.width - crop_w))
    crop_top = max(0, min(crop_top, img.height - crop_h))
    crop_right = crop_left + crop_w
    crop_bottom = crop_top + crop_h

    img_rgb = img.convert("RGB")
    cropped_region = img_rgb.crop((crop_left, crop_top, crop_right, crop_bottom))

    # Resize to the final target size (e.g. 1080x1920)
    return cropped_region.resize(target_size, Image.Resampling.LANCZOS)


def filter_to_closeups(cover_urls: list[str], stage_name: str = "cover") -> list[CoverCandidate]:
    """
    Detect faces, crop, then strip logo/title text and speech bubbles --
    ALL before ranking. cand.image becomes the final cropped, cleaned
    portrait from this point on, so everything downstream (Gemini scoring,
    saving) is evaluating and saving the exact same pixels. Text removal
    happens here (not just on the eventual winner) because leftover text
    can throw off Gemini's crop-quality and drama judgments during ranking,
    not just the final saved output.
    """
    candidates = []
    print(f"  [{stage_name}] Filtering {len(cover_urls)} candidate URLs...")
    for idx, url in enumerate(cover_urls):
        filename = url.split('/')[-1]
        print(f"    [{stage_name}] URL #{idx}: {url}")
        img = download_image(url)
        if img is None:
            print(f"      [REJECT] Failed to download image from {url}")
            continue
        try:
            var = calculate_color_variance(img)
            if var < 50.0:
                print(f"      [REJECT] Image from {url} is blank or near-uniform color (pixel variance {var:.2f} < 50.0)")
                continue
        except Exception as e:
            print(f"      [REJECT] Could not analyze image variance for {filename}: {e}")
            continue

        bbox = find_best_face(img)
        if bbox is None:
            print(f"      [REJECT] No face detected by Cascade Classifier in {filename}")
            continue
        x, y, w, h = bbox
        ratio = (w * h) / (img.width * img.height)
        if ratio < MIN_FACE_AREA_RATIO:
            print(f"      [REJECT] Face area ratio {ratio:.4f} is below MIN_FACE_AREA_RATIO ({MIN_FACE_AREA_RATIO}) in {filename}")
            continue
        if ratio < MIN_FACE_AREA_RATIO_WARN:
            print(f"      [WARNING] Face area ratio {ratio:.4f} is borderline (between {MIN_FACE_AREA_RATIO} and {MIN_FACE_AREA_RATIO_WARN}) in {filename}")
        
        print(f"      [PASS] Face detected (ratio: {ratio:.4f}), cropping and removing text/bubbles...")
        try:
            cropped = crop_face(img, bbox)

            # Re-detect the face on the cropped/resized pixels (crop_face repositions
            # everything, so the original bbox no longer lines up) and clean text.
            crop_bbox = find_best_face(cropped)
            cropped = remove_text_and_bubbles(cropped, crop_bbox)
            crop_var = calculate_color_variance(cropped)
            if crop_var < 50.0:
                print(f"      [REJECT] Cropped candidate from {filename} is blank/flat color (pixel variance {crop_var:.2f} < 50.0)")
                continue
        except Exception as e:
            print(f"      [REJECT] Character-cutout / compositing step produced a blank or failed result for {filename}: {e}")
            continue

        candidates.append(CoverCandidate(url=url, image=cropped, face_bbox=bbox, face_area_ratio=ratio))
    return candidates


# ---------------------------------------------------------------------------
# Step 4: Gemini vision -- identity match + comparative drama ranking
# ---------------------------------------------------------------------------

class CandidateEvaluation(BaseModel):
    index: int = Field(description="The candidate's index as labeled in the prompt (CANDIDATE 0, CANDIDATE 1, ...)")
    is_this_character: bool = Field(description="True if this crop clearly shows the reference character's face")
    is_valid_closeup: bool = Field(
        description="False if this crop does NOT clearly show a face (e.g. it's just hair, "
                    "clothing, background, or an unrecognizable fragment from a bad face-detection crop)"
    )
    reasoning: str = Field(description="One short sentence explaining the evaluation")


class RankingResponse(BaseModel):
    evaluations: list[CandidateEvaluation]
    ranking: list[int] = Field(
        description="Candidate indices ordered from BEST dramatic thumbnail to WORST. "
                    "Only include indices where is_this_character=True AND is_valid_closeup=True. "
                    "Best = most emotionally intense / dramatic expression (shock, tears, intense "
                    "stare, strong blush from emotion). Exclude neutral/idle expressions and any "
                    "invalid or misidentified crops entirely from this list."
    )


def gemini_rank_candidates(
    candidates: list[CoverCandidate],
    female_mc_name: str | None,
    female_mc_ref_image_url: str | None,
    synopsis: str,
) -> list[CoverCandidate]:
    """
    Sends the reference portrait + ALL cropped candidates in a single call and
    asks Gemini to directly rank them against each other, rather than scoring
    each one in isolation on a 0-10 scale. Comparative ranking is far more
    discriminating and consistent than independent absolute scores, which is
    why the previous version kept producing ties (e.g. three images all
    scoring exactly 6.0) that didn't reflect a real quality difference.

    If no character identity was resolved (female_mc_ref_image_url is None --
    title wasn't found on AniList or MyAnimeList), this runs in "generic
    mode": no identity check, just ranks valid close-up crops by dramatic/
    emotional intensity.
    """
    generic_mode = not female_mc_ref_image_url
    ref_part = None

    if not generic_mode:
        ref_img = download_image(female_mc_ref_image_url)
        if ref_img is None:
            print("  [error] failed to download reference image of female MC -- falling back to generic mode")
            generic_mode = True
        else:
            ref_bytes = io.BytesIO()
            ref_img.convert("RGB").save(ref_bytes, format="JPEG")
            ref_part = types.Part.from_bytes(data=ref_bytes.getvalue(), mime_type="image/jpeg")

    candidate_labels = "\n".join(f"CANDIDATE {i}: the image immediately following this label" for i in range(len(candidates)))

    if generic_mode:
        print("  [info] no character identity available -- ranking generically (drama only, no identity match)")
        prompt = f"""You are selecting the best YouTube Shorts thumbnail crop for a manga recap video.

No specific character reference is available for this title, so judge purely on the crop itself.
Synopsis context: {synopsis[:600] if synopsis else "(no synopsis available)"}

You will see {len(candidates)} CANDIDATE crops, in this order:
{candidate_labels}

For each candidate, evaluate:
1. is_valid_closeup: is this a clear, recognizable face crop? (reject crops that are just hair,
   clothing, background, or fragments from a bad detection -- these are NOT valid)
2. Only for crops that pass that check, compare them AGAINST EACH OTHER and rank by
   dramatic/emotional intensity of expression (shock, tears, intense stare, strong blush from
   emotion). Do NOT consider suggestiveness or pose -- only emotional drama.

Return your evaluations for every candidate (set is_this_character to true for every candidate
that passes is_valid_closeup, since there's no specific character to match here), plus a final
"ranking" list of indices (best to worst) containing ONLY the valid candidates.
"""
        contents = [prompt]
    else:
        prompt = f"""You are selecting the best YouTube Shorts thumbnail crop for a manga recap video.

Reference character: {female_mc_name}
Synopsis context: {synopsis[:600]}

The FIRST image is the REFERENCE portrait of {female_mc_name} for identity comparison.
After that, you will see {len(candidates)} CANDIDATE crops, in this order:
{candidate_labels}

For each candidate, evaluate:
1. is_this_character: does this crop show {female_mc_name} specifically (not another character)?
2. is_valid_closeup: is this actually a clear, recognizable face crop? (reject crops that are
   just hair, clothing, background, or fragments from a bad detection -- these are NOT valid)
3. Only for crops that pass both checks above, compare them AGAINST EACH OTHER and rank by
   dramatic/emotional intensity of expression (shock, tears, intense stare, strong blush from
   emotion). Do NOT consider suggestiveness or pose -- only emotional drama.

Return your evaluations for every candidate, plus a final "ranking" list of indices (best to
worst) containing ONLY the valid, character-matched candidates.
"""
        contents = [prompt, ref_part]

    for cand in candidates:
        cand_bytes = io.BytesIO()
        cand.image.convert("RGB").save(cand_bytes, format="JPEG")
        contents.append(types.Part.from_bytes(data=cand_bytes.getvalue(), mime_type="image/jpeg"))

    def _do_rank(client, model_name):
        return client.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=RankingResponse,
            ),
        )

    try:
        resp = config.call_gemini_with_retry(_do_rank, models_to_try=[GEMINI_MODEL, GEMINI_MODEL_FALLBACK])
        data = json.loads(resp.text.strip())
        if not data.get("evaluations"):
            print(f"  [debug] raw response had no evaluations: {resp.text.strip()[:800]}")

        eval_by_index = {e["index"]: e for e in data.get("evaluations", [])}
        for i, cand in enumerate(candidates):
            ev = eval_by_index.get(i, {})
            cand.is_female_mc = ev.get("is_this_character", False) and ev.get("is_valid_closeup", False)
            cand.reasoning = ev.get("reasoning", "")
            status = "PASS" if cand.is_female_mc else "REJECT"
            print(f"    [{status}] candidate {i} ({cand.url.split('/')[-1]}): {cand.reasoning}")

        ranking = data.get("ranking", [])
        n = len(ranking)
        for rank_pos, idx in enumerate(ranking):
            if 0 <= idx < len(candidates):
                # higher drama_score = better; first place gets the highest score
                candidates[idx].drama_score = float(n - rank_pos)

        print(f"  [success] ranked {len(candidates)} candidates, {n} valid matches")
        valid_cands = [c for c in candidates if c.is_female_mc]
        if not valid_cands and candidates:
            print("  [fallback] Gemini rejected all candidates. Falling back to candidate with highest face area ratio...")
            fallback_cand = max(candidates, key=lambda c: c.face_area_ratio)
            fallback_cand.drama_score = 1.0
            fallback_cand.is_female_mc = True
            fallback_cand.reasoning = "Fallback: Gemini rejected all candidates"
            return [fallback_cand]
        return valid_cands

    except Exception as e:
        print(f"  [error] gemini ranking failed: {e}")
        if candidates:
            print("  [fallback] Falling back to candidate with highest face area ratio due to Gemini failure...")
            fallback_cand = max(candidates, key=lambda c: c.face_area_ratio)
            fallback_cand.drama_score = 1.0
            fallback_cand.is_female_mc = True
            fallback_cand.reasoning = f"Fallback due to Gemini error: {e}"
            return [fallback_cand]
        return []


# ---------------------------------------------------------------------------
# Step 5: Tagline generation + text overlay + rank/output
# ---------------------------------------------------------------------------

# Font configuration for thumbnail text overlay
THUMBNAIL_FONT_PATH = "/System/Library/Fonts/Supplemental/Impact.ttf"
THUMBNAIL_FONT_SIZE = 190
THUMBNAIL_TEXT_COLOR_TOP = (255, 255, 255)       # White
THUMBNAIL_TEXT_COLOR_BOTTOM = (255, 94, 126)     # Pink
THUMBNAIL_STROKE_COLOR = (0, 0, 0)               # Black outline
THUMBNAIL_STROKE_WIDTH = 10
THUMBNAIL_SHADOW_COLOR = (0, 0, 0)               # Black shadow
THUMBNAIL_SHADOW_OFFSET = 10


def generate_tagline(synopsis: str, manga_title: str) -> str:
    """Use Gemini to generate a short, dramatic tagline from the synopsis.
    
    Returns a punchy phrase of at most 3 words total, split into exactly 2 lines.
    """
    gemini_keys = getattr(config, "GEMINI_API_KEYS", [])
    if not gemini_keys:
        gemini_keys = [None]

    prompt = f"""You are writing a thumbnail tagline for a YouTube Shorts manga recap video.

Manga title: {manga_title}
Synopsis: {synopsis[:800]}

Generate ONE short, dramatic, clickbait-style tagline that is EXACTLY 2 or 3 words total, split into EXACTLY two lines.
Rules:
- Line 1 must contain 1 or 2 words.
- Line 2 must contain exactly 1 word (which must be a dramatic keyword like SHOCKED, REAL, REFUSE, RUINED, BEG, LIE, BEAST, LOVE, CRY, REVENGE, ALONE, etc.).
- Total words across both lines must not exceed 3 words.
- Use ALL CAPS.
- Do NOT include any punctuation, quotes, or markdown.

Study these high-performing real-world reference styles:
1. "HE CAN'T / REFUSE"
2. "FEELINGS / GOT REAL"
3. "SHE WAS / SHOCKED"
4. "POPULAR YET / ALONE"
5. "HER PEACE WAS / RUINED"
6. "CORRUPT / SAINTESS"
7. "REVENGE / BEGINS"

Example formats matching the above style:
HER HIDDEN
LIE

SHE WAS
SHOCKED

REVENGE
BEGINS

Respond with ONLY the two lines of text, nothing else."""

    def _do_tagline(client, model_name):
        return client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.9),
        )

    try:
        resp = config.call_gemini_with_retry(_do_tagline, models_to_try=[GEMINI_MODEL, GEMINI_MODEL_FALLBACK])
        tagline = resp.text.strip().strip('"').strip("'").strip()
        # Ensure ALL CAPS
        tagline = tagline.upper()
        print(f"  [tagline] generated:\n{tagline}")
        return tagline
    except Exception as e:
        print(f"  [warning] tagline generation failed: {e}")

    # Fallback — generic but still usable
    return "SECRET\nLIE"


def overlay_text(img: Image.Image, text: str) -> Image.Image:
    """Overlay dramatic tagline text on the bottom third of the thumbnail.
    
    Top line is white, bottom line is pink. Center-aligned, with a thick black stroke,
    a drop shadow, and a 10-degree counter-clockwise rotation for a dynamic slanted look.
    """
    img = img.copy().convert("RGB")

    # Load font using dynamic system font finder
    font_path = _find_system_font(fallback_paths=[THUMBNAIL_FONT_PATH, "Impact", "Impact.ttf"])
    if font_path:
        try:
            font = ImageFont.truetype(font_path, THUMBNAIL_FONT_SIZE)
        except Exception as e:
            print(f"  [warning] failed to load system font {font_path}: {e}")
            font = ImageFont.load_default()
    else:
        print("  [warning] no bold system font found - falling back to default PIL font")
        font = ImageFont.load_default()

    # Split lines by newline
    lines = [line.strip() for line in text.strip().split('\n') if line.strip()]
    if len(lines) == 1:
        words = lines[0].split()
        if len(words) >= 3:
            lines = [" ".join(words[:-1]), words[-1]]
        elif len(words) == 2:
            lines = [words[0], words[1]]

    # Limit to exactly 2 lines
    lines = lines[:2]
    if not lines:
        return img

    # Calculate line dimensions and find max width
    line_spacing = 20
    line_heights = []
    line_widths = []
    
    # We create a dummy drawing context to measure text dimensions
    dummy_img = Image.new("RGBA", (1, 1))
    dummy_draw = ImageDraw.Draw(dummy_img)
    
    for line in lines:
        bbox = dummy_draw.textbbox((0, 0), line, font=font)
        line_widths.append(bbox[2] - bbox[0])
        line_heights.append(bbox[3] - bbox[1])
        
    max_w = max(line_widths)
    total_text_height = sum(line_heights) + line_spacing * (len(lines) - 1)

    # Add padding to the temporary canvas to prevent outline/shadow clipping
    pad = 120
    canvas_w = max_w + pad
    canvas_h = total_text_height + pad

    # Create transparent layer for drawing text
    text_canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    draw_canvas = ImageDraw.Draw(text_canvas)

    # Horizontal center offset on the canvas
    x_center = canvas_w // 2
    # Start drawing lines down the canvas
    y_start = pad // 2

    for i, line in enumerate(lines):
        # Top line is white, bottom line is pink
        fill_color = THUMBNAIL_TEXT_COLOR_BOTTOM + (255,) if i == 1 else THUMBNAIL_TEXT_COLOR_TOP + (255,)

        w = line_widths[i]
        x = x_center - w // 2
        y = y_start + sum(line_heights[:i]) + line_spacing * i

        # 1. Draw drop shadow on text canvas
        draw_canvas.text(
            (x + THUMBNAIL_SHADOW_OFFSET, y + THUMBNAIL_SHADOW_OFFSET), line, font=font,
            fill=THUMBNAIL_SHADOW_COLOR + (255,),
            stroke_width=THUMBNAIL_STROKE_WIDTH,
            stroke_fill=THUMBNAIL_SHADOW_COLOR + (255,),
        )

        # 2. Draw main text with stroke outline
        draw_canvas.text(
            (x, y), line, font=font,
            fill=fill_color,
            stroke_width=THUMBNAIL_STROKE_WIDTH,
            stroke_fill=THUMBNAIL_STROKE_COLOR + (255,),
        )

    # Rotate the text canvas counter-clockwise by 10 degrees (slanted angle)
    # expand=True grows the canvas size automatically to fit the rotated text boundary
    rotated_canvas = text_canvas.rotate(10, resample=Image.Resampling.BICUBIC, expand=True)

    # Compute top-left corner coordinates to position the rotated canvas on the base image
    # We want it horizontally centered and vertically centered slightly below the middle (58%)
    target_x = img.width // 2 - rotated_canvas.width // 2
    target_y = int(img.height * 0.58) - rotated_canvas.height // 2

    # Paste the rotated text overlay onto the base image using its alpha channel as the mask
    img_rgba = img.convert("RGBA")
    img_rgba.paste(rotated_canvas, (target_x, target_y), rotated_canvas)
    
    return img_rgba.convert("RGB")


def rank_and_save(candidates: list[CoverCandidate], manga_title: str, synopsis: str = "", overlay_tagline: bool = True) -> list[Path]:
    # candidates arriving here are already: identity-confirmed, valid-crop-confirmed,
    # and drama_score-assigned from the comparative ranking. Just sort and save.
    matches = sorted(candidates, key=lambda c: c.drama_score, reverse=True)

    # Generate a tagline from the synopsis
    tagline = ""
    if synopsis and overlay_tagline:
        tagline = generate_tagline(synopsis, manga_title)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    saved = []
    safe_title = "".join(ch if ch.isalnum() else "_" for ch in manga_title)[:40]

    for i, cand in enumerate(matches[:TOP_N_OUTPUT]):
        # Apply text overlay if we have a tagline
        final_img = overlay_text(cand.image, tagline) if tagline else cand.image

        out_path = OUTPUT_DIR / f"{safe_title}_{i:02d}_rank{i+1}.png"
        final_img.save(out_path, "PNG")
        saved.append(out_path)
        print(f"  saved rank #{i+1}: {out_path.name}  (face_ratio={cand.face_area_ratio:.2f})  {cand.reasoning}")
        if tagline:
            print(f"    tagline: \"{tagline}\"")

    return saved


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def _panel_to_closeup_candidate(panel_path: str | Path) -> "CoverCandidate | None":
    """Attempt to wrap a manga panel image as a CoverCandidate for thumbnail use.
    Returns None if the panel fails face detection or is too small, or if compositing validation fails."""
    try:
        img = Image.open(panel_path).convert("RGB")
        bbox = find_best_face(img)
        if bbox is None:
            return None
        x, y, w, h = bbox
        ratio = (w * h) / (img.width * img.height)
        if ratio < MIN_FACE_AREA_RATIO:
            return None
        cropped = crop_face(img, bbox)
        # Validate that the cropped face region is not blank/transparent
        if cropped.size[0] == 0 or cropped.size[1] == 0:
            raise ValueError("Cropped image has zero dimensions")
        # Optional: ensure some variance in the cropped image to avoid uniform blanks
        variance = calculate_color_variance(np.array(cropped))
        if variance < 5.0:  # threshold similar to other checks
            raise ValueError(f"Cropped image low variance ({variance:.2f})")
        crop_bbox = find_best_face(cropped)
        cropped = remove_text_and_bubbles(cropped, crop_bbox)
        # After processing, ensure the final image has sufficient visual complexity
        final_variance = calculate_color_variance(np.array(cropped))
        if final_variance < 5.0:
            raise ValueError(f"Final candidate image low variance ({final_variance:.2f})")
        url = str(panel_path)
        return CoverCandidate(url=url, image=cropped, face_bbox=bbox, face_area_ratio=ratio)
    except Exception as e:
        print(f"  [cover fallback 4] panel-to-candidate failed for {panel_path}: {e}")
        return None


def find_dramatic_closeups(
    manga_title: str,
    manga_cover_url: str | None = None,
    panels_fallback: list[str | Path] | None = None,
    synopsis_fallback: str | None = None,
    overlay_tagline: bool = True,
) -> list[Path]:
    """Find dramatic close-up images to use as thumbnail cover art.

    Fallback chain (stops at first success):
    1. AniList cover — try first, since it's generally higher quality when available.
    2. MangaDex cover API searched via AniList ID
    3. MangaDex cover API searched directly by title/slug (fuzzy match)
    4. Mangapill ("mangakakalot" in code) page cover art
    5. First dramatic-closeup-eligible panel from the manga itself
       (panels_fallback — list of downloaded panel paths)
    """
    print(f"[1/5] resolving '{manga_title}' character identity and cover via AniList/MyAnimeList...")
    try:
        info = resolve_manga_and_female_mc(manga_title)
    except Exception as e:
        print(f"  [fallback] character resolution errored out: {e}")
        info = None

    if info is None:
        print("  -> no character identity resolved on AniList or MyAnimeList -- "
              "continuing in generic mode (best dramatic close-up, no identity match)")
        female_mc_name, female_mc_ref_image_url = None, None
        synopsis = synopsis_fallback or ""
        title_for_tagline = manga_title
        anilist_id = None
        anilist_cover_url = None
    else:
        print(f"  -> female MC: {info['female_mc_name']}")
        female_mc_name = info["female_mc_name"]
        female_mc_ref_image_url = info["female_mc_ref_image_url"]
        synopsis = info["synopsis"] or synopsis_fallback or ""
        title_for_tagline = info["title_english"]
        anilist_id = info["anilist_id"]
        anilist_cover_url = info.get("anilist_cover_url")

    cover_source = "none"

    # --- Stage 1: AniList Cover ---
    if anilist_cover_url:
        print(f"  [Stage 1/5: AniList Cover] Found AniList cover URL: {anilist_cover_url}")
        candidates = filter_to_closeups([anilist_cover_url], stage_name="AniList-cover")
        if candidates:
            print("[4/5] identity + comparative drama ranking via Gemini vision...")
            scored = gemini_rank_candidates(
                candidates, female_mc_name, female_mc_ref_image_url, synopsis
            )
            if scored:
                cover_source = "anilist-cover"
                print(f"  -> Success! [source: {cover_source}]")
                print("[5/5] generating tagline + saving top result...")
                return rank_and_save(scored, title_for_tagline, synopsis=synopsis, overlay_tagline=overlay_tagline)
            else:
                print("    [Stage 1/5: AniList Cover] Gemini rejected all candidates or failed ranking.")
        else:
            print("    [Stage 1/5: AniList Cover] No closeup candidates after face filtering.")
    else:
        print("  [Stage 1/5: AniList Cover] No AniList cover URL found.")

    # --- Stage 2: MangaDex via AniList ID ---
    mangadex_via_al_urls = []
    if anilist_id is not None:
        try:
            print(f"  [Stage 2/5: MangaDex via AniList ID] Resolving MangaDex cover art for AniList ID {anilist_id}...")
            mangadex_id, mangadex_al_id = find_mangadex_id(manga_title)
            if mangadex_al_id is not None and str(anilist_id) != str(mangadex_al_id):
                print(
                    f"    [warning] MangaDex's linked AniList id ({mangadex_al_id}) doesn't match "
                    f"the resolved AniList id ({anilist_id}) -- titles may have diverged"
                )
            mangadex_via_al_urls = fetch_cover_art_urls(mangadex_id)
        except Exception as e:
            print(f"    [Stage 2/5: MangaDex via AniList ID] Failed: {e}")

    if mangadex_via_al_urls:
        candidates = filter_to_closeups(mangadex_via_al_urls, stage_name="MangaDex-via-AniList")
        if candidates:
            print("[4/5] identity + comparative drama ranking via Gemini vision...")
            scored = gemini_rank_candidates(
                candidates, female_mc_name, female_mc_ref_image_url, synopsis
            )
            if scored:
                cover_source = "mangadex-via-anilist"
                print(f"  -> Success! [source: {cover_source}]")
                print("[5/5] generating tagline + saving top result...")
                return rank_and_save(scored, title_for_tagline, synopsis=synopsis, overlay_tagline=overlay_tagline)
            else:
                print("    [Stage 2/5: MangaDex via AniList ID] Gemini rejected all candidates or failed ranking.")
        else:
            print("    [Stage 2/5: MangaDex via AniList ID] No closeup candidates after face filtering.")
    else:
        print("  [Stage 2/5: MangaDex via AniList ID] No cover URLs found.")

    # --- Stage 3: MangaDex direct title search ---
    mangadex_direct_urls = []
    try:
        print(f"  [Stage 3/5: MangaDex direct search] Trying MangaDex direct title search for '{manga_title}'...")
        mangadex_direct_urls = _fetch_mangadex_covers_by_title(manga_title)
    except Exception as e:
        print(f"    [Stage 3/5: MangaDex direct search] Failed: {e}")

    if mangadex_direct_urls:
        candidates = filter_to_closeups(mangadex_direct_urls, stage_name="MangaDex-direct")
        if candidates:
            print("[4/5] identity + comparative drama ranking via Gemini vision...")
            scored = gemini_rank_candidates(
                candidates, female_mc_name, female_mc_ref_image_url, synopsis
            )
            if scored:
                cover_source = "mangadex-direct"
                print(f"  -> Success! [source: {cover_source}]")
                print("[5/5] generating tagline + saving top result...")
                return rank_and_save(scored, title_for_tagline, synopsis=synopsis, overlay_tagline=overlay_tagline)
            else:
                print("    [Stage 3/5: MangaDex direct search] Gemini rejected all candidates or failed ranking.")
        else:
            print("    [Stage 3/5: MangaDex direct search] No closeup candidates after face filtering.")
    else:
        print("  [Stage 3/5: MangaDex direct search] No cover URLs found.")

    # --- Stage 4: Mangapill page cover ---
    if manga_cover_url:
        print(f"  [Stage 4/5: Mangapill cover] Using Mangapill page cover: {manga_cover_url}")
        candidates = filter_to_closeups([manga_cover_url], stage_name="Mangapill-cover")
        if candidates:
            print("[4/5] identity + comparative drama ranking via Gemini vision...")
            scored = gemini_rank_candidates(
                candidates, female_mc_name, female_mc_ref_image_url, synopsis
            )
            if scored:
                cover_source = "mangakakalot-page-cover"
                print(f"  -> Success! [source: {cover_source}]")
                print("[5/5] generating tagline + saving top result...")
                return rank_and_save(scored, title_for_tagline, synopsis=synopsis, overlay_tagline=overlay_tagline)
            else:
                print("    [Stage 4/5: Mangapill cover] Gemini rejected all candidates or failed ranking.")
        else:
            print("    [Stage 4/5: Mangapill cover] No closeup candidates after face filtering.")
    else:
        print("  [Stage 4/5: Mangapill cover] No page cover URL found.")

    # --- Stage 5: manga panels fallback ---
    if panels_fallback:
        print(f"  [Stage 5/5: Manga Panels] Trying {len(panels_fallback)} manga panels as fallback...")
        panel_candidates = []
        for panel_path in panels_fallback[:20]:  # cap at first 20 to avoid slow loops
            cand = _panel_to_closeup_candidate(panel_path)
            if cand is not None:
                panel_candidates.append(cand)

        if panel_candidates:
            print("[4/5] identity + comparative drama ranking via Gemini vision...")
            scored = gemini_rank_candidates(
                panel_candidates, female_mc_name, female_mc_ref_image_url, synopsis
            )
            if scored:
                cover_source = "manga-panel"
                print(f"  -> Success! [source: {cover_source}]")
                print("[5/5] generating tagline + saving top result...")
                return rank_and_save(scored, title_for_tagline, synopsis=synopsis, overlay_tagline=overlay_tagline)
            else:
                print("    [Stage 5/5: Manga Panels] Gemini rejected all candidates or failed ranking.")
        else:
            print("    [Stage 5/5: Manga Panels] No closeup candidates after face filtering.")
    else:
        print("  [Stage 5/5: Manga Panels] No panels fallback available.")

    # --- Ultimate Fail-Safe Fallback ---
    # Guarantees a 9:16 thumbnail image with tagline text is ALWAYS returned even if
    # cover fetching, face area ratio filtering, or Gemini vision ranking strikes out.
    print("  [Stage 6/6: Ultimate Fallback] Creating guaranteed 9:16 thumbnail crop...")
    fallback_image = None
    if manga_cover_url:
        fallback_image = download_image(manga_cover_url)
    if fallback_image is None and panels_fallback:
        try:
            fallback_image = Image.open(panels_fallback[0]).convert("RGB")
        except Exception:
            pass

    if fallback_image is None:
        # Create dark gradient background image as absolute last resort
        fallback_image = Image.new("RGB", (1080, 1920), color=(20, 20, 30))

    w, h = fallback_image.size
    best_face = find_best_face(fallback_image)
    if best_face is not None:
        cropped = crop_face(fallback_image, best_face)
        face_ratio = (best_face[2] * best_face[3]) / (w * h)
    else:
        target_aspect = 9 / 16
        if w / h > target_aspect:
            new_w = int(h * target_aspect)
            left = (w - new_w) // 2
            cropped = fallback_image.crop((left, 0, left + new_w, h))
        else:
            new_h = int(w / target_aspect)
            top = (h - new_h) // 2
            cropped = fallback_image.crop((0, top, w, top + new_h))
        face_ratio = 0.05

    cropped = cropped.resize((1080, 1920), Image.LANCZOS)
    fallback_candidate = CoverCandidate(
        url="fallback",
        image=cropped,
        face_bbox=best_face if best_face is not None else (0, 0, w, h),
        face_area_ratio=face_ratio,
        is_female_mc=True,
        drama_score=1.0,
        reasoning="Ultimate fail-safe thumbnail fallback",
    )
    print("  -> Success! [source: ultimate-fallback]")
    return rank_and_save([fallback_candidate], title_for_tagline, synopsis=synopsis, overlay_tagline=overlay_tagline)


if __name__ == "__main__":
    import sys

    title = sys.argv[1] if len(sys.argv) > 1 else "Kaguya-sama: Love is War"
    results = find_dramatic_closeups(title)
    print(f"\nDone. {len(results)} images saved to {OUTPUT_DIR}/")
