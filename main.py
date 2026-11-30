#!/usr/bin/env python3
"""Manga Recap Pipeline — CLI entry point.

Generates short-form TikTok/Reels recap videos from manga panels.

Usage:
    python main.py --trending                     # Auto-pick from top 200 (followedCount)
    python main.py --recommended                  # Auto-pick from top 200 (relevance/featured)
    python main.py --manga "solo leveling"         # Search by name
    python main.py --manga-id <uuid> --chapters 1-5
    python main.py --from-script script.json --from-panels ./panels/
    python main.py --prechosen                    # Process titles from prechosen_titles.txt
"""

import argparse
import asyncio
import json
import logging
import sys
import time
import traceback
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).parent))

import config
from modules.sources.mangadex import MangaDexSource
from modules.sources.mangakakalot import MangakakalotSource
from modules.sources.asura import AsuraSource
from modules.sources.base import MangaSource, MangaInfo, PanelImage
from modules import panel_selector
from modules import scriptgen
from modules import tts
from modules import subtitles
from modules import video
from modules import thumbnail_processor
from modules import colorizer
from modules import text_eraser
from modules import hook_animator
from find_dramatic_closeups import find_dramatic_closeups

log = logging.getLogger("pipeline")


def _slugify(text: str) -> str:
    """Create a safe filesystem slug from a title."""
    import re as _re
    slug = text.lower().strip()
    slug = _re.sub(r'[^a-z0-9\s-]', '', slug)   # remove special chars
    slug = _re.sub(r'[\s-]+', '-', slug)          # spaces/hyphens to single hyphen
    return slug[:50].strip('-')


def _safe_filename(text: str) -> str:
    """Create a clean, safe filename from an anime/manga title preserving title casing and spaces."""
    import re as _re
    clean = _re.sub(r'[/\\:*?"<>|]', ' - ', text)
    clean = _re.sub(r'\s+', ' ', clean).strip()
    return clean


# ── Content Safety ─────────────────────────────────────────────────────────────

# Genres/tags that trigger YouTube shadow bans or demonetization.
BLOCKED_GENRES = {
    "ecchi", "harem", "reverse harem", "mature", "hentai", "smut",
    "erotica", "adult", "pornographic",
}
BLOCKED_TAGS = {
    "sexual violence", "gore", "loli", "shota",
    "incest", "rape", "nudity",
}


def _is_content_safe(manga) -> bool:
    """Return True if the manga passes content safety checks.

    Rejects any title whose genres or tags overlap with the
    BLOCKED_GENRES / BLOCKED_TAGS sets.  This prevents YouTube
    shadow-bans caused by NSFW thumbnails or descriptions.
    """
    lower_genres = {g.lower() for g in manga.genres}
    lower_tags = {t.lower() for t in getattr(manga, 'tags', [])}
    all_labels = lower_genres | lower_tags

    if all_labels & BLOCKED_GENRES:
        log.info(f"BLOCKED (genre): '{manga.title}' — {all_labels & BLOCKED_GENRES}")
        return False
    if all_labels & BLOCKED_TAGS:
        log.info(f"BLOCKED (tag): '{manga.title}' — {all_labels & BLOCKED_TAGS}")
        return False
    return True


# ── Prechosen Titles ──────────────────────────────────────────────────────────

PRECHOSEN_TITLES_PATH = config.BASE_DIR / "prechosen_titles.txt"


def _load_prechosen_titles() -> list[str]:
    """Load manga titles from prechosen_titles.txt (skips comments and blank lines)."""
    if not PRECHOSEN_TITLES_PATH.exists():
        return []
    titles = []
    with open(PRECHOSEN_TITLES_PATH, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                titles.append(stripped)
    return titles


def _remove_prechosen_title(title: str) -> None:
    """Remove a completed title from prechosen_titles.txt, preserving comments."""
    if not PRECHOSEN_TITLES_PATH.exists():
        return
    with open(PRECHOSEN_TITLES_PATH, encoding="utf-8") as f:
        lines = f.readlines()
    # Keep all lines except the first exact match (case-insensitive)
    removed = False
    new_lines = []
    for line in lines:
        stripped = line.strip()
        if not removed and stripped.lower() == title.lower():
            removed = True  # skip this line
            continue
        new_lines.append(line)
    with open(PRECHOSEN_TITLES_PATH, "w", encoding="utf-8") as f:
        f.writelines(new_lines)
    if removed:
        log.info(f"Removed '{title}' from prechosen_titles.txt")


# ── History Tracking ──────────────────────────────────────────────────────────

PROCESSED_HISTORY_PATH = config.BASE_DIR / "processed_titles.json"

def _load_processed_titles() -> set[str]:
    """Load previously processed manga IDs."""
    if not PROCESSED_HISTORY_PATH.exists():
        return set()
    try:
        with open(PROCESSED_HISTORY_PATH) as f:
            data = json.load(f)
            return set(data.keys())
    except Exception as e:
        log.warning(f"Failed to load history: {e}")
        return set()

def _save_processed_title(manga_id: str, title: str):
    """Save a manga ID as processed."""
    PROCESSED_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = {}
        if PROCESSED_HISTORY_PATH.exists():
            with open(PROCESSED_HISTORY_PATH) as f:
                data = json.load(f)
        data[manga_id] = title
        with open(PROCESSED_HISTORY_PATH, "w") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        log.warning(f"Failed to save history: {e}")


# ── Virality Signal ───────────────────────────────────────────────────────────

def _get_airing_anime_titles() -> set[str]:
    """Fetch the titles of currently-airing anime from AniList (no API key needed).

    Returns a set of English/romaji titles, or an empty set on failure.
    Used to boost manga in the trending pool whose source material is currently airing.
    """
    import httpx

    query = """
    query {
      Page(page: 1, perPage: 50) {
        media(type: ANIME, status: RELEASING, sort: POPULARITY_DESC) {
          title { romaji english }
        }
      }
    }
    """
    try:
        with httpx.Client(timeout=8.0) as client:
            resp = client.post(
                "https://graphql.anilist.co",
                json={"query": query},
                headers={"Content-Type": "application/json", "Accept": "application/json"},
            )
            resp.raise_for_status()
            data = resp.json()
        titles: set[str] = set()
        for media in data["data"]["Page"]["media"]:
            t = media.get("title", {})
            for key in ("english", "romaji"):
                if t.get(key):
                    titles.add(t[key])
        log.info(f"AniList: fetched {len(titles)} currently-airing anime titles for virality signal")
        return titles
    except Exception as e:
        log.warning(f"AniList virality signal unavailable (will skip boost): {e}")
        return set()


# ── Pipeline Steps ─────────────────────────────────────────────────────────────

async def step_select_manga(
    source: MangaSource,
    manga_name: str | None = None,
    manga_id: str | None = None,
    trending: bool = False,
    full_color: bool = False,
    recommended: bool = False,
    no_history: bool = False,
    _batch_used_ids: set[str] | None = None,
) -> MangaInfo:
    """Step 1: Select a manga to recap."""
    if manga_id:
        log.info(f"Fetching manga by ID: {manga_id}")
        manga = await source.get_manga_details(manga_id)
        
        # Check against history/batch to avoid repeats
        if not no_history:
            processed = _load_processed_titles()
            if manga.id in processed:
                raise ValueError(
                    f"Manga '{manga.title}' ({manga.id}) has already been processed (found in history). "
                    "Use --no-history to override."
                )
        if _batch_used_ids and manga.id in _batch_used_ids:
            raise ValueError(
                f"Manga '{manga.title}' ({manga.id}) has already been processed in this batch session."
            )
        return manga

    if manga_name:
        log.info(f"Searching for: {manga_name}")
        results = await source.search(manga_name)
        if not results:
            raise ValueError(f"No manga found for '{manga_name}'")
        
        # Filter candidates based on history/batch to avoid repeats
        candidates = results
        if not no_history:
            processed = _load_processed_titles()
            candidates = [m for m in candidates if m.id not in processed]
        if _batch_used_ids:
            candidates = [m for m in candidates if m.id not in _batch_used_ids]
            
        if not candidates:
            # Fallback to the first search result to provide a descriptive error message
            manga = results[0]
            if _batch_used_ids and manga.id in _batch_used_ids:
                raise ValueError(
                    f"Manga '{manga.title}' ({manga.id}) matching '{manga_name}' has already been processed in this batch session."
                )
            else:
                raise ValueError(
                    f"Manga '{manga.title}' ({manga.id}) matching '{manga_name}' has already been processed (found in history). "
                    "Use --no-history to override."
                )
                
        manga = candidates[0]
        log.info(f"Selected: {manga.title} ({manga.id})")
        # Get full details
        return await source.get_manga_details(manga.id)

    if trending or full_color or recommended:
        if full_color:
            log.info("Fetching webtoon (Long Strip + Full Color) pool, top 200...")
            results = await source.get_webtoon(limit=200)
            if not results:
                raise RuntimeError("Failed to fetch webtoon (Long Strip) manga")
        elif recommended:
            log.info("Fetching recommended/featured manga pool (top 200, order[relevance]=desc)...")
            results = await source.get_recommended(limit=200)
            if not results:
                raise RuntimeError("Failed to fetch recommended manga")
        else:
            log.info("Fetching trending manga pool (top 200, order[followedCount]=desc)...")
            # Primary pool: follow-count ranking (top 200, cached)
            trending_task = source.get_trending(limit=200)
            if hasattr(source, "get_highest_rated") and hasattr(source, "get_newest"):
                rated_task = source.get_highest_rated(limit=100)
                newest_task = source.get_newest(limit=100)
                results_lists = await asyncio.gather(trending_task, rated_task, newest_task)
            else:
                results_lists = [await trending_task]

            # Deduplicate — trending pool is primary, rated/newest fill gaps
            seen_ids = set()
            results = []
            for rl in results_lists:
                for m in rl:
                    if m.id not in seen_ids:
                        seen_ids.add(m.id)
                        results.append(m)

            if not results:
                raise RuntimeError("Failed to fetch trending manga")

        # History filter
        if not no_history:
            processed = _load_processed_titles()
            original_len = len(results)
            results = [m for m in results if m.id not in processed]
            log.info(f"Filtered {original_len - len(results)} previously processed titles")

        # Batch-level dedup: also exclude manga already used in this batch session
        if _batch_used_ids:
            before = len(results)
            results = [m for m in results if m.id not in _batch_used_ids]
            skipped = before - len(results)
            if skipped:
                log.info(f"Filtered {skipped} titles already used in this batch")

        print("\n  Top Pool Manga:")
        for i, m in enumerate(results[:10], 1):
            genres = ", ".join(m.genres[:3]) if m.genres else "N/A"
            print(f"  {i}. {m.title} ({genres})")
        if len(results) > 10:
            print(f"  ... and {len(results) - 10} more.")
        print()

        import random

        # Rotate between genre buckets to diversify
        action_keywords = {"action", "fantasy", "adventure", "supernatural"}
        romance_keywords = {"romance", "slice of life", "comedy", "wholesome"}
        system_keywords = {"system", "leveling", "isekai", "reincarnation", "full color"}

        bucket = random.choice([action_keywords, romance_keywords, system_keywords])
        log.info(f"Targeting genre bucket: {bucket}")

        # FIX 4: Shuffle only within the chosen bucket and within non-matches separately.
        # Shuffling the entire pool first (old behaviour) partially undid quality ranking,
        # letting mid-tier manga beat genuinely viral ones by luck.
        bucket_matches = [m for m in results if {g.lower() for g in m.genres} & bucket]
        non_matches    = [m for m in results if m not in bucket_matches]
        random.shuffle(bucket_matches)  # randomise within quality tier
        random.shuffle(non_matches)     # randomise within fallback tier
        candidates = bucket_matches + non_matches

        # FIX 5: Virality boost — promote manga whose titles match currently-airing anime.
        airing_titles = _get_airing_anime_titles()
        if airing_titles:
            def _is_airing_match(manga) -> bool:
                title_tokens = set(manga.title.lower().split())
                for airing in airing_titles:
                    airing_tokens = set(airing.lower().split())
                    overlap = title_tokens & airing_tokens
                    # Require at least 2 meaningful tokens to overlap (avoids matching "the")
                    meaningful = {t for t in overlap if len(t) > 3}
                    if meaningful and len(meaningful) >= min(2, len(airing_tokens) - 1):
                        log.info(f"Virality boost: '{manga.title}' matched airing anime '{airing}'")
                        return True
                return False

            airing_boosted = [m for m in candidates if _is_airing_match(m)]
            rest           = [m for m in candidates if m not in airing_boosted]
            candidates     = airing_boosted + rest
            if airing_boosted:
                log.info(f"Virality boost applied to {len(airing_boosted)} manga")

        for candidate in candidates:
            # Content safety gate — reject NSFW titles
            if not _is_content_safe(candidate):
                continue
            log.info(f"Checking '{candidate.title}' for readable chapters...")
            try:
                probe_start, probe_end = (1, 1)

                chapters = await source.get_chapters(
                    candidate.id, start=probe_start, end=probe_end
                )
                if not chapters:
                    log.warning(
                        f"'{candidate.title}' [DIAG:NO_CHAPTERS_IN_RANGE] "
                        f"get_chapters(slug={candidate.id!r}, start={probe_start}, "
                        f"end={probe_end}) returned an empty list. Trying next..."
                    )
                    continue

                first_chapter = None
                page_count = 0
                for ch in chapters:
                    pc = ch.page_count
                    if pc == 0 and isinstance(source, (MangakakalotSource, AsuraSource)):
                        try:
                            from bs4 import BeautifulSoup
                            import re as _re
                            url = f"{source.base}/{ch.id.lstrip('/')}"
                            async with source._client() as client:
                                resp = await client.get(url)
                                resp.raise_for_status()
                            soup = BeautifulSoup(resp.text, 'html.parser')
                            if isinstance(source, AsuraSource):
                                pages_match = _re.search(r"&quot;pages&quot;:\[1,\[(.*?)\]\]", resp.text)
                                if not pages_match:
                                    pages_match = _re.search(r'"pages":\[1,\[(.*?)\]\]', resp.text)
                                if pages_match:
                                    url_matches = _re.findall(r"https?://[^\s\"'&]+\.(?:webp|jpg|jpeg|png)", pages_match.group(1))
                                    pc = len(url_matches)
                                else:
                                    img_tags = [img for img in soup.find_all('img') if '/chapters/' in (img.get('data-src') or img.get('src', ''))]
                                    pc = len(img_tags)
                            else:
                                img_tags = soup.find_all('img', class_='js-page')
                                if not img_tags:
                                    img_tags = soup.find_all('img', data_src=True)
                                if not img_tags:
                                    img_tags = soup.find_all('img', src=_re.compile(r'/file/mangap/'))
                                pc = len(img_tags)
                            ch.page_count = pc
                        except Exception as e:
                            log.warning(f"Failed to resolve page count for chapter {ch.chapter_number}: {e}")
                    if pc > 0:
                        first_chapter = ch
                        page_count = pc
                        break

                if first_chapter is None:
                    log.warning(
                        f"'{candidate.title}' [DIAG:ZERO_PAGES] no chapter in "
                        f"range [{probe_start},{probe_end}] had downloadable pages "
                        f"(likely all externally-hosted). Trying next..."
                    )
                    continue

                log.info(
                    f"Auto-selected: {candidate.title} "
                    f"(ch{first_chapter.chapter_number} has {page_count} pages)"
                )
                return await source.get_manga_details(candidate.id)
            except Exception as e:
                log.warning(
                    f"'{candidate.title}' [DIAG:EXCEPTION] {type(e).__name__}: {e}\n"
                    f"{traceback.format_exc()}"
                )
                continue

        raise RuntimeError(
            "None of the top candidates have readable chapters on MangaDex. "
            "Try --manga with a specific title, or use a different source."
        )

    raise ValueError("Provide --manga, --manga-id, --trending, or --full-color")


async def step_download_panels(
    source: MangaSource,
    manga: MangaInfo,
    chapter_start: int = 1,
    chapter_end: int = 3,
    content_mode: str = "manhwa",
) -> list[PanelImage]:
    """Step 2: Download panels from specified chapter range.

    content_mode='manga' (--trending/original style, stage-2 restoration)
    skips page segmentation entirely — that machinery didn't exist at this
    stage, so whole downloaded pages are passed straight through.
    """
    slug = _slugify(manga.title)
    panel_dir = config.PANELS_DIR / slug

    log.info(f"Fetching chapters {chapter_start}-{chapter_end}...")
    chapters = await source.get_chapters(
        manga.id, start=chapter_start, end=chapter_end
    )

    if not chapters:
        raise RuntimeError(
            f"No English chapters found for '{manga.title}' "
            f"in range {chapter_start}-{chapter_end}"
        )

    log.info(f"Found {len(chapters)} chapters")

    all_panels: list[PanelImage] = []
    for ch in chapters:
        log.info(f"Downloading chapter {ch.chapter_number} ({ch.page_count} pages)...")
        panels = await source.download_panels(ch, panel_dir)
        all_panels.extend(panels)
        log.info(f"  Downloaded {len(panels)} panels")

    log.info(f"Total panels downloaded: {len(all_panels)}")

    if content_mode == "manga":
        # stage-2/--trending restoration: page segmentation didn't exist at
        # this stage — operate on whole downloaded pages directly.
        return all_panels

    # Split any multi-panel pages into individual panel images so scoring,
    # hook selection, and the Ken Burns crop all operate on ONE panel at a
    # time (matching the reference video) instead of a whole page.
    segment_dir = panel_dir / "segmented"
    all_panels = panel_selector.expand_pages_into_panels(all_panels, segment_dir)

    return all_panels




async def step_generate_script(
    manga: MangaInfo,
    retries: int | None = None,
    series_intro: str | None = None,
    target_beat_count: int | None = None,
) -> scriptgen.RecapScript:
    """Step 3: Generate recap script.

    target_beat_count is no longer tied to panel count — panels are now allocated
    independently downstream based on spoken duration (see panel_selector.py). Leave
    this as None to let scriptgen derive a sensible beat count from the word budget.
    """
    log.info(f"Generating script for '{manga.title}'...")
    script = await scriptgen.generate_script(
        manga, retries=retries, series_intro=series_intro,
        target_beat_count=target_beat_count,
    )
    log.info(f"Script: {script.word_count} words, score={script.score:.1f}")
    print(f"\n  Script preview:")
    print(f"  HOOK: {script.hook[:100]}...")
    print(f"  WORDS: {script.word_count} | TWISTS: {script.twist_count}")
    print()
    return script


async def step_generate_audio(
    script: scriptgen.RecapScript,
    output_path: str | Path | None = None,
    voice: str | None = None,
) -> tuple[Path, list[float]]:
    """Step 5: Generate TTS audio + sentence-boundary cut timestamps."""
    log.info(f"Generating TTS audio (voice={voice or 'default'})...")
    audio_path, cut_timestamps = await tts.generate_audio_with_cuts(
        script.full_text,
        output_path=output_path,
        voice=voice,
    )
    log.info(f"Audio saved: {audio_path} ({len(cut_timestamps)} cut points)")
    return audio_path, cut_timestamps


def step_generate_thumbnail(
    manga_title: str,
    manga_cover_url: str | None = None,
    panels_fallback: list[Path] | None = None,
    synopsis_fallback: str | None = None,
) -> Path | None:
    """Generate a dramatic close-up thumbnail PNG for the given manga title.

    Tries cover art in fallback order:
      1. AniList resolution → MangaDex cover API
      2. MangaDex direct title/slug search (fuzzy)
      3. Mangakakalot's own page cover image (``manga_cover_url``)
      4. First face-detected panel from the manga panels (``panels_fallback``)

    Returns the path to the saved PNG, or None on failure (pipeline continues
    without a first-frame thumbnail flash).
    """
    log.info(f"Generating dramatic close-up thumbnail for '{manga_title}'...")
    try:
        paths = find_dramatic_closeups(
            manga_title,
            manga_cover_url=manga_cover_url,
            panels_fallback=[str(p) for p in panels_fallback] if panels_fallback else None,
            synopsis_fallback=synopsis_fallback,
            overlay_tagline=True,
        )
        if paths:
            log.info(f"Thumbnail saved: {paths[0]}")
            return paths[0]
        log.error(
            "find_dramatic_closeups returned no results (pipeline continues "
            "without a thumbnail intro frame) — this usually means either no "
            "cover cleared MIN_FACE_AREA_RATIO, or Gemini rejected every "
            "candidate during identity/drama ranking. Run "
            "`python find_dramatic_closeups.py \"<title>\"` standalone to see "
            "the step-by-step [1/5]..[5/5] output and find which stage failed."
        )
    except Exception:
        log.error(
            "Thumbnail generation failed (continuing without intro frame):",
            exc_info=True,
        )
    return None


def step_generate_subtitles(
    audio_path: Path,
    output_path: str | Path | None = None,
    manga_title: str | None = None,
    hook_text: str | None = None,
) -> Path:
    """Step 6: Generate word-level subtitles with optional 3-second hook card."""
    log.info("Generating subtitles...")
    sub_path = subtitles.generate_subtitles(
        audio_path, output_path, manga_title=manga_title, hook_text=hook_text
    )
    log.info(f"Subtitles saved: {sub_path}")
    return sub_path


def step_build_video(
    panel_paths: list[Path],
    audio_path: Path,
    subtitle_path: Path | None = None,
    output_path: str | Path | None = None,
    panel_types: list[str] | None = None,
    cut_timestamps: list[float] | None = None,
    content_mode: str = "manhwa",
    subject_labels: list[str] | None = None,
    focus_points: list[tuple[float, float]] | None = None,
    visual_targets: list[str] | None = None,
    thumbnail_frame_path: Path | None = None,
    sfx_tags: list[dict] | None = None,
    source_name: str = "mangadex",
    erase_text: bool = False,
    panels_preprocessed: bool = False,
) -> Path:
    """Step 7: Assemble final video."""
    log.info(f"Building video (content_mode={content_mode}, source={source_name}, cuts={len(cut_timestamps or [])})...")

    # Direct/custom callers hand us raw images, while the full pipeline has
    # already erased text and colorized its opening panels. Never run those
    # destructive transforms twice: a second neural colorization pass can
    # amplify artifacts, and was producing names such as
    # *_colorized_erased_colorized.png in normal runs.
    if not panels_preprocessed:
        if erase_text:
            panel_paths = text_eraser.erase_text_panel_paths(panel_paths)
        panel_paths = colorizer.colorize_panel_paths(panel_paths, count=3)

    result = video.build_video(
        panel_paths=[str(p) for p in panel_paths],
        audio_path=str(audio_path),
        subtitle_path=str(subtitle_path) if subtitle_path else None,
        output_path=output_path,
        panel_types=panel_types,
        cut_timestamps=cut_timestamps,
        content_mode=content_mode,
        subject_labels=subject_labels,
        focus_points=focus_points,
        visual_targets=visual_targets,
        thumbnail_frame_path=str(thumbnail_frame_path) if thumbnail_frame_path else None,
        sfx_tags=sfx_tags,
        source_name=source_name,
    )
    log.info(f"Video saved: {result}")
    return result



# ── Centralized Cache Cleanup ──────────────────────────────────────────────────

def _cleanup_run_cache(
    slug: str | None = None,
    suffix: str = "",
    selected_panels: list | None = None,
    manual_hook_dir: Path | None = None,
) -> None:
    """Clean up all temporary and cached assets produced during a pipeline run."""
    import shutil

    # 1. Clean up manual hook handoff directory if active
    if manual_hook_dir:
        try:
            hook_animator.cleanup_manual_hook_dir(manual_hook_dir)
        except Exception as e:
            log.warning(f"Failed to clean up manual hook handoff directory {manual_hook_dir}: {e}")

    # 2. Clean up panel download directory for this slug
    if slug:
        run_panel_dir = config.PANELS_DIR / slug
        try:
            if run_panel_dir.exists():
                shutil.rmtree(run_panel_dir)
                log.info(f"Cleaned up panel cache: {run_panel_dir}")
        except Exception as e:
            log.warning(f"Failed to clean up panel cache {run_panel_dir}: {e}")

    # 3. Clean up all colorized panel images in config.CACHE_DIR / "colorized"
    colorized_cache_dir = config.CACHE_DIR / "colorized"
    try:
        if colorized_cache_dir.exists():
            for f in colorized_cache_dir.glob("*"):
                if f.is_file():
                    try:
                        f.unlink()
                    except Exception as e:
                        log.warning(f"Failed to remove colorized cache file {f}: {e}")
    except Exception as e:
        log.warning(f"Failed to clean up colorized cache directory {colorized_cache_dir}: {e}")

    # 3b. Clean up all text-erased panel images in config.CACHE_DIR / "text_erased"
    text_erased_cache_dir = config.CACHE_DIR / "text_erased"
    try:
        if text_erased_cache_dir.exists():
            for f in text_erased_cache_dir.glob("*"):
                if f.is_file():
                    try:
                        f.unlink()
                    except Exception as e:
                        log.warning(f"Failed to remove text-erased cache file {f}: {e}")
    except Exception as e:
        log.warning(f"Failed to clean up text-erased cache directory {text_erased_cache_dir}: {e}")

    # Also check selected_panels explicitly if any panel_path survived
    if selected_panels:
        for p in selected_panels:
            panel_path = getattr(p, "path", None)
            if panel_path and isinstance(panel_path, Path):
                try:
                    if panel_path.parent == colorized_cache_dir and panel_path.exists():
                        panel_path.unlink()
                except Exception as e:
                    log.warning(f"Failed to clean up colorized cache entry {panel_path}: {e}")

    # 4. Clean up audio (.mp3) and subtitle (.ass, .srt) files matching slug and suffix
    if slug and config.AUDIO_DIR.exists():
        try:
            for f in config.AUDIO_DIR.glob(f"{slug}{suffix}*"):
                if f.is_file() and f.suffix.lower() in (".mp3", ".ass", ".srt", ".wav"):
                    try:
                        f.unlink()
                    except Exception as e:
                        log.warning(f"Failed to remove audio/subtitle cache file {f}: {e}")
        except Exception as e:
            log.warning(f"Failed to clean up audio directory {config.AUDIO_DIR}: {e}")

    # 5. Clean up script JSON files matching slug and suffix
    if slug and config.SCRIPTS_DIR.exists():
        try:
            for f in config.SCRIPTS_DIR.glob(f"{slug}{suffix}*.json"):
                if f.is_file():
                    try:
                        f.unlink()
                    except Exception as e:
                        log.warning(f"Failed to remove script cache file {f}: {e}")
        except Exception as e:
            log.warning(f"Failed to clean up scripts directory {config.SCRIPTS_DIR}: {e}")


# ── Full Pipeline ──────────────────────────────────────────────────────────────

# Voice used for the default generation
DEFAULT_VOICE = config.TTS_VOICE


async def run_pipeline(
    manga_name: str | None = None,
    manga_id: str | None = None,
    trending: bool = False,
    full_color: bool = False,
    recommended: bool = False,
    chapter_start: int = 1,
    chapter_end: int = 3,
    from_script: str | None = None,
    from_panels: str | None = None,
    output: str | None = None,
    retries: int | None = None,
    run_index: int | None = None,
    no_history: bool = False,
    _batch_used_ids: set[str] | None = None,
    series_intro: str | None = None,
    source_name: str = "mangadex",
    skip_thumbnail: bool = False,
    animate_hook: bool = False,
    manual_hook: bool = False,
    erase_text: bool = False,
):
    """Run the full manga recap pipeline end-to-end.

    Args:
        run_index: Optional 1-based index when running in batch mode.
                   Appended to output filenames to keep them unique.
    """
    if source_name == "asura":
        source = AsuraSource()
    elif source_name == "mangakakalot":
        source = MangakakalotSource()
    else:
        source = MangaDexSource()
    slug: str | None = None
    suffix = f"_{run_index}" if run_index is not None else ""
    manual_hook_dir: Path | None = None
    selected_panels: list | None = None
    manga = None

    # --trending reverts to the original/looser manga zoom style (see
    # config.py + video.py + panel_selector.py content_mode handling).
    # Everything else keeps the current aggressive close-up ("manhwa") style
    # for now — flag this to Oliver if --manga/--recommended/--full-color
    # should also get the manga treatment later.
    content_mode = "manga" if trending else "manhwa"

    # ── Handle pre-built inputs ────────────────────────────────────────────

    if from_script and not from_panels:
        log.warning(
            "Only --from-script was provided, but --from-panels is missing. "
            "The pipeline will download manga panels automatically, but will "
            "use your loaded script instead of generating a new one."
        )
    elif from_panels and not from_script:
        log.warning(
            "Only --from-panels was provided, but --from-script is missing. "
            "The pipeline will ignore --from-panels and download/select panels "
            "automatically from MangaDex."
        )

    try:
        if from_script and from_panels:
            # Skip scraping and script gen — use provided inputs
            slug = "custom"
            script = scriptgen.load_script(from_script)
            panel_dir = Path(from_panels)
            panel_files = sorted(
                list(panel_dir.glob("*.jpg")) +
                list(panel_dir.glob("*.png")) +
                list(panel_dir.glob("*.webp"))
            )
            if not panel_files:
                raise ValueError(f"No images found in {panel_dir}")

            # Generate audio + cut timestamps
            audio_path, cut_timestamps = await step_generate_audio(
                script,
                output_path=config.AUDIO_DIR / f"{slug}{suffix}.mp3",
                voice=DEFAULT_VOICE,
            )
            manga_title = getattr(script, "manga_title", None)
            sub_path = step_generate_subtitles(
                audio_path,
                output_path=config.AUDIO_DIR / f"{slug}{suffix}.ass",
                manga_title=manga_title,
            )
            video_path = step_build_video(
                panel_files, audio_path, sub_path,
                output_path=output,
                cut_timestamps=cut_timestamps,
                content_mode=content_mode,
            )
            print(f"\n  Video saved: {video_path}")
            return video_path

        # ── Full pipeline ─────────────────────────────────────────────────────

        # Step 1: Select manga
        manga = await step_select_manga(
            source,
            manga_name=manga_name,
            manga_id=manga_id,
            trending=trending,
            full_color=full_color,
            recommended=recommended,
            no_history=no_history,
            _batch_used_ids=_batch_used_ids,
        )
        slug = _slugify(manga.title)

        # Track this manga so subsequent batch runs won't pick it again
        if _batch_used_ids is not None:
            _batch_used_ids.add(manga.id)
        print(f"\n  Selected: {manga.title}")
        print(f"  Genres: {', '.join(manga.genres)}")
        print(f"  URL: {manga.url}")
        print()

        # Step 2: Download panels
        all_panels = await step_download_panels(
            source, manga,
            chapter_start=chapter_start,
            chapter_end=chapter_end,
            content_mode=content_mode,
        )

        # Layer 1 ad defense: source-agnostic pre-filter removes ad banners,
        # title cards, credit pages, and duplicates BEFORE they can reach the
        # Gemini shortlist or any scoring pipeline.
        all_panels = panel_selector.pre_filter_panels(all_panels)

        # Thumbnail generation runs in parallel with script gen + audio gen.
        # Pass manga.cover_url + downloaded panels so find_dramatic_closeups has full access.
        thumb_task = None
        if not skip_thumbnail:
            fallback_panel_paths = [p.path for p in all_panels] if all_panels else None
            thumb_task = asyncio.create_task(
                asyncio.to_thread(
                    step_generate_thumbnail,
                    manga.title,
                    getattr(manga, "cover_url", None) or None,
                    fallback_panel_paths,
                    getattr(manga, "description", None) or None,
                )
            )

        # Step 3: Generate script
        if from_script:
            script = scriptgen.load_script(from_script)
        else:
            try:
                script = await step_generate_script(manga, retries=retries, series_intro=series_intro)
            except RuntimeError as e:
                raise
            # Save script for reuse
            script_path = config.SCRIPTS_DIR / f"{slug}{suffix}.json"
            try:
                scriptgen.save_script(script, str(script_path))
            except Exception as e:
                log.error(f"Failed to save script to {script_path}: {e}")

        # Only auto-detect "full color" from tags when we're in the default
        # manhwa close-up style. content_mode == "manga" (i.e. --trending) is an
        # explicit request for the looser, whole-page trending style, so a
        # "Full Color" tag on the picked title (common even on plain manhwa)
        # should not silently flip it back to the tight full-color/alt-source
        # crop. Explicit --full-color still always wins.
        is_full_color = full_color or (
            content_mode != "manga"
            and any("full color" in t.lower() for t in manga.tags + manga.genres)
        )
        # target_count is no longer passed here — select_panels_for_script now derives
        # it from the script's actual spoken duration + a calibrated panel-cut rate,
        # instead of always using the flat config.TARGET_PANEL_COUNT. Pass
        # target_count=N explicitly here if you want to force a specific total again.
        selected_panels = panel_selector.select_panels_for_script(
            all_panels, script, is_full_color=is_full_color, content_mode=content_mode,
        )

        # Composite eligible same-page adjacent pairs into split-screen frames —
        # matches the reference video's dominant top/bottom stacked-panel pattern.
        # Purely a post-process on framing; doesn't change which panels were chosen.
        selected_panels = panel_selector.stack_eligible_pairs(selected_panels)
        if erase_text:
            selected_panels = text_eraser.erase_text_panels(selected_panels)

        # Optional AI Animated Video Hook: replace hook panel with animated MP4
        # Pre-declared (rather than only assigned inside the block below) so they're
        # safely referenceable later as a thumbnail fallback whether or not
        # animate_hook/manual_hook ran, and whether or not it succeeded.
        anim_clip_path: Path | None = None
        female_hook_panel: PanelImage | None = None
        if animate_hook or manual_hook:
            try:
                log.info("Selecting top 6 female protagonist hook panels for manual AI video animation...")
                female_hook_candidates = panel_selector.select_female_hook_panel(
                    all_panels, is_full_color=is_full_color, content_mode=content_mode, count=6
                )
                # wait_for_manual_hook_async handles copying all candidates and waiting for the MP4
                anim_clip_path, manual_hook_dir = await hook_animator.wait_for_manual_hook_async(
                    [p.path for p in female_hook_candidates], slug
                )
                # Use the first candidate as the metadata source (ch#, page#)
                female_hook_panel = female_hook_candidates[0]
                
                if anim_clip_path and anim_clip_path.exists():
                    log.info(f"Replacing hook panel with AI animated video: {anim_clip_path.name}")
                    # Create updated PanelImage for position 0 with video clip path
                    selected_panels[0] = PanelImage(
                        path=anim_clip_path,
                        chapter_number=female_hook_panel.chapter_number,
                        page_index=female_hook_panel.page_index,
                        panel_type="video_clip",
                        subject_label="ai_animated_hook",
                    )
                else:
                    log.warning("Manual AI hook animation failed — using standard hook panel.")
            except Exception as anim_err:
                log.warning(f"AI hook animation failed: {anim_err}. Falling back to static hook panel.")

        # Colorize the opening static panels for opening hook impact
        selected_panels = colorizer.colorize_panels(selected_panels, count=3)


        # Step 5: Generate audio + cut timestamps
        audio_path, cut_timestamps = await step_generate_audio(
            script,
            output_path=config.AUDIO_DIR / f"{slug}{suffix}.mp3",
            voice=DEFAULT_VOICE,
        )

        # Step 6: Generate subtitles (with hook card from script opening line)
        sub_path = step_generate_subtitles(
            audio_path,
            output_path=config.AUDIO_DIR / f"{slug}{suffix}.ass",
            # Prefer the script's resolved title (AniList English title when available,
            # set in scriptgen.generate_script) over the raw scraped manga.title, so the
            # end-card never shows a romaji/native name when an English one exists.
            manga_title=getattr(script, "manga_title", None) or manga.title,
            hook_text=script.hook,
        )

        thumbnail_path = None
        if thumb_task is not None:
            thumbnail_path = await thumb_task
            if thumbnail_path:
                log.info(f"Thumbnail task completed: {thumbnail_path.name}")
            else:
                log.warning("Thumbnail task returned None — no thumbnail image generated.")

        # Step 7: Build video
        if output is None:
            title_name = getattr(script, "manga_title", None) or (manga.title if manga else "video")
            output_name = _safe_filename(title_name)
            output = str(config.OUTPUT_DIR / f"{output_name}{suffix}.mp4")

        # Build per-panel SFX tags from the script's beat flags.
        # Flags are 1:1 with script segments (hook + body + cliffhanger); map them
        # onto selected_panels, padding/truncating to match panel count.
        susp_flags = getattr(script, "is_suspicious_flags", [])
        funny_flags = getattr(script, "is_funny_flags", [])
        n_panels = len(selected_panels)
        sfx_tags = []
        for i in range(n_panels):
            sfx_tags.append({
                "is_suspicious": susp_flags[i] if i < len(susp_flags) else False,
                "is_funny": funny_flags[i] if i < len(funny_flags) else False,
            })

        video_path = step_build_video(
            panel_paths=[p.path for p in selected_panels],
            audio_path=audio_path,
            subtitle_path=sub_path,
            output_path=output,
            panel_types=[p.panel_type for p in selected_panels],
            cut_timestamps=cut_timestamps,
            content_mode=content_mode,
            subject_labels=[getattr(p, "subject_label", "") or "" for p in selected_panels],
            focus_points=[(getattr(p, "focus_x", 0.5), getattr(p, "focus_y", 0.35)) for p in selected_panels],
            visual_targets=getattr(script, "visual_targets", None),
            thumbnail_frame_path=None,
            sfx_tags=sfx_tags,
            source_name=source_name,
            erase_text=erase_text,
            panels_preprocessed=True,
        )

        if not no_history and manga is not None:
            _save_processed_title(manga.id, manga.title)

        print(f"\n  {'='*50}")
        print(f"  Video saved: {video_path}")
        print(f"  Duration: ~{script.word_count / 3.5:.0f}s")
        print(f"  Panels: {len(selected_panels)}")
        print(f"  {'='*50}")

        return video_path

    finally:
        _cleanup_run_cache(
            slug=slug,
            suffix=suffix,
            selected_panels=selected_panels,
            manual_hook_dir=manual_hook_dir,
        )


async def run_pipeline_prechosen(source_name: str = "mangadex", **kwargs):
    """Process all titles listed in prechosen_titles.txt.

    For each title:
      1. Search MangaDex by name
      2. Run the full pipeline
      3. Remove the title from the file on success
    """
    titles = _load_prechosen_titles()
    if not titles:
        print(f"\n  No titles found in {PRECHOSEN_TITLES_PATH}")
        print(f"  Add one manga title per line and run again.")
        return []

    total = len(titles)
    print(f"\n  Found {total} prechosen title(s):")
    for i, t in enumerate(titles, 1):
        print(f"    {i}. {t}")
    print()

    results: list[Path] = []
    batch_used_ids: set[str] = set()

    for i, title in enumerate(titles, 1):
        print(f"\n{'#'*60}")
        print(f"  PRECHOSEN {i}/{total}: {title}")
        print(f"{'#'*60}")

        # Cooldown between runs to avoid API rate-limit spikes
        if i > 1:
            cooldown = 10
            log.info(f"Cooling down {cooldown}s between prechosen runs...")
            time.sleep(cooldown)

        try:
            video_path = await run_pipeline(
                manga_name=title,
                run_index=i,
                _batch_used_ids=batch_used_ids,
                source_name=source_name,
                **kwargs,
            )
            results.append(video_path)
            # Remove title from file only on success
            _remove_prechosen_title(title)
            print(f"  ✓ Completed and removed '{title}' from prechosen list")
        except Exception as e:
            log.error(f"Prechosen '{title}' failed: {e}")
            import traceback
            traceback.print_exc()
            print(f"  ✗ Failed — '{title}' kept in prechosen list for retry")
            continue

    print(f"\n{'='*60}")
    print(f"  PRECHOSEN COMPLETE — {len(results)}/{total} videos created")
    for idx, path in enumerate(results, 1):
        print(f"    {idx}. {path}")
    if len(results) < total:
        remaining = _load_prechosen_titles()
        if remaining:
            print(f"  ⚠ {len(remaining)} title(s) remaining in prechosen_titles.txt")
    print(f"{'='*60}")

    return results


async def run_pipeline_series(
    series_theme: str,
    chapter_start: int = 1,
    chapter_end: int = 3,
    from_panels: str | None = None,
    retries: int | None = None,
    no_history: bool = False,
    source_name: str = "mangadex",
):
    """Run the individual series pipeline for all titles in prechosen_titles.txt."""
    titles = _load_prechosen_titles()
    if not titles:
        print(f"\n  No titles found in {PRECHOSEN_TITLES_PATH}")
        print(f"  Add one manga title per line and run again.")
        return []

    total = len(titles)
    print(f"\n  Found {total} prechosen title(s) for series: '{series_theme}'")
    for i, t in enumerate(titles, 1):
        print(f"    {i}. {t}")
    print()

    results: list[Path] = []
    batch_used_ids: set[str] = set()

    for i, title in enumerate(titles, 1):
        print(f"\n{'#'*60}")
        print(f"  SERIES PART {i}/{total}: {title}")
        print(f"{'#'*60}")

        # Cooldown between runs to avoid API rate-limit spikes
        if i > 1:
            cooldown = 10
            log.info(f"Cooling down {cooldown}s between series runs...")
            time.sleep(cooldown)

        try:
            series_intro = f"Part {i} of {series_theme}"
            video_path = await run_pipeline(
                manga_name=title,
                run_index=i,
                _batch_used_ids=batch_used_ids,
                series_intro=series_intro,
                chapter_start=chapter_start,
                chapter_end=chapter_end,
                from_panels=from_panels,
                retries=retries,
                no_history=no_history,
                source_name=source_name,
            )
            results.append(video_path)
            # Remove title from file only on success
            _remove_prechosen_title(title)
            print(f"  ✓ Completed and removed '{title}' from prechosen list")
        except Exception as e:
            log.error(f"Series part '{title}' failed: {e}")
            import traceback
            traceback.print_exc()
            print(f"  ✗ Failed — '{title}' kept in prechosen list for retry")
            continue

    print(f"\n{'='*60}")
    print(f"  SERIES COMPLETE — {len(results)}/{total} videos created")
    for idx, path in enumerate(results, 1):
        print(f"    {idx}. {path}")
    if len(results) < total:
        remaining = _load_prechosen_titles()
        if remaining:
            print(f"  ⚠ {len(remaining)} title(s) remaining in prechosen_titles.txt")
    print(f"{'='*60}")

    return results


async def run_pipeline_batch(
    num_runs: int = 3,
    source_name: str = "mangadex",
    **kwargs,
):
    """Run the pipeline multiple times, producing a separate video each run.

    Supports:
    1. Queuing specific titles passed as a list in `manga_name` (e.g. --manga "Title 1" "Title 2")
    2. Auto-picking random trending manga when using --trending
    """
    results: list[Path] = []
    batch_used_ids: set[str] = set()  # Track manga IDs used in this batch

    manga_input = kwargs.get("manga_name")

    if isinstance(manga_input, (list, tuple)):
        titles_queue = [t for t in manga_input if t]
        total_runs = len(titles_queue)
        print(f"\n{'='*60}")
        print(f"  QUEUING {total_runs} SPECIFIC TITLE(S):")
        for idx, t in enumerate(titles_queue, 1):
            print(f"    {idx}. {t}")
        print(f"{'='*60}")

        for i, title in enumerate(titles_queue, 1):
            print(f"\n{'#'*60}")
            print(f"  QUEUE RUN {i}/{total_runs}: {title}")
            print(f"{'#'*60}")

            if i > 1:
                cooldown = 10
                log.info(f"Cooling down {cooldown}s between runs to avoid API rate limits...")
                time.sleep(cooldown)

            run_kwargs = kwargs.copy()
            run_kwargs["manga_name"] = title

            try:
                video_path = await run_pipeline(
                    run_index=i,
                    _batch_used_ids=batch_used_ids,
                    source_name=source_name,
                    **run_kwargs,
                )
                results.append(video_path)
            except Exception as e:
                log.error(f"Run {i}/{total_runs} ('{title}') failed: {e}")
                import traceback
                traceback.print_exc()
                continue
    else:
        for i in range(1, num_runs + 1):
            print(f"\n{'#'*60}")
            print(f"  BATCH RUN {i}/{num_runs}")
            print(f"{'#'*60}")

            if i > 1:
                cooldown = 10
                log.info(f"Cooling down {cooldown}s between batch runs to avoid API rate limits...")
                time.sleep(cooldown)

            try:
                video_path = await run_pipeline(
                    run_index=i,
                    _batch_used_ids=batch_used_ids,
                    source_name=source_name,
                    **kwargs,
                )
                results.append(video_path)
            except Exception as e:
                log.error(f"Run {i}/{num_runs} failed: {e}")
                import traceback
                traceback.print_exc()
                continue

    print(f"\n{'='*60}")
    print(f"  BATCH COMPLETE — {len(results)} videos created")
    for idx, path in enumerate(results, 1):
        print(f"    {idx}. {path}")
    print(f"{'='*60}")

    return results


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Manga Recap Pipeline — Generate TikTok/Reels recap videos",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python main.py --trending                     # Auto-pick from MangaDex trending pool
  python main.py --trending --source mangakakalot  # Auto-pick from Mangakakalot
  python main.py --manga "solo leveling"        # Search by title
  python main.py --trending --full-color        # Force full-color editing style
  python main.py --trending --runs 5            # Generate 5 videos in one batch
  python main.py --trending --no-history        # Ignore history; re-process seen titles
        """,
    )

    # ── Core flags ─────────────────────────────────────────────────────────
    parser.add_argument(
        "--source", type=str, default="mangadex",
        choices=["mangadex", "mangakakalot", "asura"],
        help="Manga backend to use. Default: mangadex",
    )
    parser.add_argument(
        "--manga", type=str, nargs="+", default=None,
        help="Search and process specific manga by title. Provide one or multiple titles (e.g. --manga 'Solo Leveling' 'Naruto' or --manga 'Solo Leveling, Naruto')",
    )
    parser.add_argument(
        "--runs", type=int, default=3,
        help="Number of videos to generate per invocation when using --trending. Default: 3",
    )
    parser.add_argument(
        "--trending", action="store_true",
        help=(
            "Auto-select from top 200 trending manga. "
            "Combine with --manga to keep manual selection but apply trending editing style."
        ),
    )
    parser.add_argument(
        "--no-history", action="store_true",
        help="Ignore history file and allow re-processing of previously seen titles",
    )
    parser.add_argument(
        "--full-color", action="store_true",
        help="Force full-color editing style (tighter crops, vibrant color treatment)",
    )
    parser.add_argument(
        "--animate-hook", action="store_true",
        help="Enable manual AI video hook animation (pauses to let you animate the best panel)",
    )
    parser.add_argument(
        "--manual-hook", action="store_true",
        help="Alias for --animate-hook (manual process is now the default for animated hooks)",
    )
    parser.add_argument(
        "--erase-text", action="store_true",
        help="Enable text erasing on panels before colorization/video build (default: off)",
    )
    parser.add_argument(
        "--dummy-tts", "--fast-tts", action="store_true",
        dest="dummy_tts",
        help="Bypass heavy TTS generation with fast silent audio + auto-aligned captions for instant test runs",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Enable debug logging",
    )

    args = parser.parse_args()

    manga_arg = None
    if args.manga:
        parsed_titles = []
        for item in args.manga:
            for sub_title in item.split(","):
                cleaned = sub_title.strip()
                if cleaned:
                    parsed_titles.append(cleaned)
        if len(parsed_titles) == 1:
            manga_arg = parsed_titles[0]
        elif len(parsed_titles) > 1:
            manga_arg = parsed_titles

    if args.dummy_tts:
        config.TTS_PROVIDER = "dummy"

    if not manga_arg and not args.trending:
        parser.error("Provide --manga <title> to select a specific title, or --trending to auto-pick.")

    # ── Logging ────────────────────────────────────────────────────────────
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for logger_name in ["httpcore", "httpx", "PIL", "asyncio", "urllib3"]:
        logging.getLogger(logger_name).setLevel(logging.WARNING)

    # ── Dispatch ───────────────────────────────────────────────────────────
    try:
        asyncio.run(run_pipeline_batch(
            num_runs=args.runs,
            manga_name=manga_arg,
            manga_id=None,
            trending=args.trending,
            full_color=args.full_color,
            recommended=False,
            chapter_start=1,
            chapter_end=8,
            from_script=None,
            from_panels=None,
            output=None,
            retries=config.SCRIPT_RETRIES,
            no_history=args.no_history,
            source_name=args.source,
            skip_thumbnail=False,
            animate_hook=args.animate_hook,
            manual_hook=args.manual_hook,
            erase_text=args.erase_text,
        ))
    except KeyboardInterrupt:
        print("\n  Pipeline cancelled.")
        sys.exit(1)
    except Exception as e:
        log.error(f"Pipeline failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
