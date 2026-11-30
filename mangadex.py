"""MangaDex API source — no scraping required."""

import asyncio
import json
import logging
import time
from pathlib import Path

import httpx
from PIL import Image

from modules.sources.base import MangaSource, MangaInfo, ChapterInfo, PanelImage
import config

log = logging.getLogger(__name__)

# How many titles to pull for the trending / recommended pool.
# Two paginated requests of 100 each covers this ceiling (MangaDex caps at 100/request).
TRENDING_POOL_SIZE = 200

# Disk-cache TTL in seconds.
# Override via TRENDING_CACHE_TTL_HOURS in .env (default 12 h). Set to 0 to disable.
_CACHE_TTL_SECONDS = int(
    float(getattr(config, "TRENDING_CACHE_TTL_HOURS", 12)) * 3600
)
_TRENDING_CACHE_PATH = config.CACHE_DIR / "trending_pool.json"
_RECOMMENDED_CACHE_PATH = config.CACHE_DIR / "recommended_pool.json"

# MangaDex tag UUIDs for NSFW/ecchi content to exclude at the API level.
# These are stable MangaDex tag IDs — they won't change.
_EXCLUDED_TAG_IDS = [
    "b29d6a3d-1569-4e7a-8caf-7557bc92cd5d",  # Gore
    "97893a4c-12af-4dac-b6be-0dffb353568e",  # Sexual Violence
    "5bd0e105-4481-44ca-b6e7-7544f56b95a5",  # Reverse Harem
    "aafb99c1-7f60-43e4-bbc8-0234c5d8bbf5",  # Harem
    "2d1f5d56-a1e5-4d0d-a961-2193588b08ec",  # Loli
    "ddefd648-5140-4e5f-ba18-4eca4071d19b",  # Shota
    "a3c67850-4684-404e-9b7f-c69850ee5da6",  # Girls' Love (optional, keep clean)
    "5920b825-4181-4a17-beeb-9918b0ff7a30",  # Boys' Love (optional, keep clean)
]


class MangaDexSource(MangaSource):
    """Fetch manga data via the MangaDex public REST API."""

    def __init__(self):
        self.base = config.MANGADEX_API_BASE
        self.headers = {
            "User-Agent": "manga-recap-pipeline/1.0 (educational project)",
        }
        self._delay = config.MANGADEX_RATE_LIMIT_DELAY

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base,
            headers=self.headers,
            timeout=30.0,
            follow_redirects=True,
        )

    _full_color_tag_id: str | None = None  # class-level cache across instances

    async def _resolve_full_color_tag_id(self, client: httpx.AsyncClient) -> str:
        """Resolve and cache the MangaDex tag UUID for the 'Full Color' format tag."""
        if MangaDexSource._full_color_tag_id:
            return MangaDexSource._full_color_tag_id

        resp = await client.get("/manga/tag")
        resp.raise_for_status()
        data = resp.json()

        for tag in data.get("data", []):
            attrs = tag.get("attributes", {})
            name = attrs.get("name", {}).get("en", "")
            group = attrs.get("group", "")
            if group == "format" and name.lower() == "full color":
                MangaDexSource._full_color_tag_id = tag["id"]
                return tag["id"]

        raise RuntimeError(
            "Could not resolve 'Full Color' tag ID from MangaDex /manga/tag"
        )

    _long_strip_tag_id: str | None = None  # class-level cache across instances

    async def _resolve_long_strip_tag_id(self, client: httpx.AsyncClient) -> str:
        """Resolve and cache the MangaDex tag UUID for the 'Long Strip' format tag.

        'Long Strip' is MangaDex's tag for true webtoon-style vertical-scroll
        titles — each page is a tall continuous strip with no printed-page
        panel grid or gutters. This is what makes the tight, full-bleed,
        face-filling crops in the reference video possible without building
        a panel-segmentation model: the source art is already shaped that way.
        'Full Color' alone does NOT guarantee this — many Full Color titles on
        MangaDex are colorized reprints of regular grid-layout manga and will
        still show multiple panels + white gutters per page.
        """
        if MangaDexSource._long_strip_tag_id:
            return MangaDexSource._long_strip_tag_id

        resp = await client.get("/manga/tag")
        resp.raise_for_status()
        data = resp.json()

        for tag in data.get("data", []):
            attrs = tag.get("attributes", {})
            name = attrs.get("name", {}).get("en", "")
            group = attrs.get("group", "")
            if group == "format" and name.lower() == "long strip":
                MangaDexSource._long_strip_tag_id = tag["id"]
                return tag["id"]

        raise RuntimeError(
            "Could not resolve 'Long Strip' tag ID from MangaDex /manga/tag"
        )

    # ── Cache helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _load_pool_cache(cache_path: Path) -> "list[dict] | None":
        """Return cached pool data if it exists and is still fresh, else None."""
        if _CACHE_TTL_SECONDS <= 0:
            return None
        if not cache_path.exists():
            return None
        age = time.time() - cache_path.stat().st_mtime
        if age > _CACHE_TTL_SECONDS:
            log.info(
                f"Pool cache expired ({age/3600:.1f}h old, "
                f"TTL={_CACHE_TTL_SECONDS/3600:.1f}h): {cache_path.name}"
            )
            return None
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            log.info(
                f"Loaded {len(data)} titles from cache "
                f"({age/3600:.1f}h old): {cache_path.name}"
            )
            return data
        except Exception as e:
            log.warning(f"Failed to read pool cache {cache_path.name}: {e}")
            return None

    @staticmethod
    def _save_pool_cache(cache_path: Path, items: "list[dict]") -> None:
        """Persist pool data to disk for future runs."""
        if _CACHE_TTL_SECONDS <= 0:
            return
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
            log.info(f"Saved {len(items)} titles to pool cache: {cache_path.name}")
        except Exception as e:
            log.warning(f"Failed to write pool cache {cache_path.name}: {e}")

    # ── Trending / Popular ─────────────────────────────────────────────────

    async def get_trending(self, limit: int = TRENDING_POOL_SIZE) -> list[MangaInfo]:
        """Get the top-``limit`` manga ordered by follow count.

        Primary popularity signal: ``order[followedCount]=desc`` on the
        MangaDex ``GET /manga`` endpoint.  Two paginated requests of 100 each
        cover the top 200 titles (MangaDex hard-caps at 100/request).

        Content ratings include both ``safe`` **and** ``suggestive`` so that
        mainstream series (e.g. Solo Leveling, Tower of God) — which MangaDex
        often tags ``suggestive`` — are not silently excluded.

        Results are cached to disk for ``TRENDING_CACHE_TTL_HOURS`` hours
        (default 12 h) to avoid hammering the API on every pipeline run.
        """
        # ── Try disk cache first ───────────────────────────────────────────
        cached_raw = self._load_pool_cache(_TRENDING_CACHE_PATH)
        if cached_raw is not None:
            results = [self._parse_manga_item(item) for item in cached_raw]
            return results[:limit]

        # ── Fetch from API — two requests of 100 to cover top 200 ─────────
        raw_items: list[dict] = []
        offset = 0
        target = min(limit, TRENDING_POOL_SIZE)   # never fetch more than pool size
        num_batches = (target + 99) // 100         # ceil(target / 100)

        async with self._client() as client:
            for batch_num in range(num_batches):
                if len(raw_items) >= target:
                    break
                batch_limit = min(100, target - len(raw_items))
                resp = await client.get("/manga", params={
                    "order[followedCount]": "desc",
                    "limit": batch_limit,
                    "offset": offset,
                    "includes[]": ["cover_art"],
                    "availableTranslatedLanguage[]": ["en"],
                    # Include 'suggestive' so mainstream series aren't silently dropped.
                    # Explicit NSFW is still gated by _EXCLUDED_TAG_IDS below.
                    "contentRating[]": ["safe", "suggestive"],
                    "hasAvailableChapters": "true",
                    "excludedTags[]": _EXCLUDED_TAG_IDS,
                    "excludedTagsMode": "OR",
                })
                resp.raise_for_status()
                data = resp.json()

                items = data.get("data", [])
                if not items:
                    break

                raw_items.extend(items)
                offset += len(items)
                if len(items) < batch_limit:
                    break
                if batch_num < num_batches - 1:
                    await asyncio.sleep(self._delay)

        log.info(
            f"Fetched {len(raw_items)} trending titles from MangaDex API "
            f"(pool target={target})"
        )

        # Cache raw API dicts (parsed objects are not JSON-serialisable)
        self._save_pool_cache(_TRENDING_CACHE_PATH, raw_items)

        results = [self._parse_manga_item(item) for item in raw_items]

        # Print top-20 for sanity-check (visible at INFO level)
        log.info("Top 20 trending titles from new pool:")
        for i, m in enumerate(results[:20], 1):
            log.info(f"  {i:>2}. {m.title}")

        return results[:limit]

    async def get_recommended(self, limit: int = TRENDING_POOL_SIZE) -> list[MangaInfo]:
        """Fetch MangaDex's "recommended / featured" pool.

        Uses ``order[relevance]=desc`` — the ranking MangaDex's own front-page
        "Featured" carousel surfaces.  Intentionally distinct from raw
        follow-count trending so you can A/B the two pools.

        Selectable via ``--recommended`` CLI flag or ``recommended=True`` in
        ``step_select_manga``.  Results are cached separately from the
        trending pool.
        """
        # ── Try disk cache first ───────────────────────────────────────────
        cached_raw = self._load_pool_cache(_RECOMMENDED_CACHE_PATH)
        if cached_raw is not None:
            results = [self._parse_manga_item(item) for item in cached_raw]
            return results[:limit]

        # ── Fetch from API ─────────────────────────────────────────────────
        raw_items: list[dict] = []
        offset = 0
        target = min(limit, TRENDING_POOL_SIZE)
        num_batches = (target + 99) // 100

        async with self._client() as client:
            for batch_num in range(num_batches):
                if len(raw_items) >= target:
                    break
                batch_limit = min(100, target - len(raw_items))
                resp = await client.get("/manga", params={
                    "order[relevance]": "desc",
                    "limit": batch_limit,
                    "offset": offset,
                    "includes[]": ["cover_art"],
                    "availableTranslatedLanguage[]": ["en"],
                    "contentRating[]": ["safe", "suggestive"],
                    "hasAvailableChapters": "true",
                    "excludedTags[]": _EXCLUDED_TAG_IDS,
                    "excludedTagsMode": "OR",
                })
                resp.raise_for_status()
                data = resp.json()

                items = data.get("data", [])
                if not items:
                    break

                raw_items.extend(items)
                offset += len(items)
                if len(items) < batch_limit:
                    break
                if batch_num < num_batches - 1:
                    await asyncio.sleep(self._delay)

        log.info(
            f"Fetched {len(raw_items)} recommended titles from MangaDex API "
            f"(pool target={target})"
        )
        self._save_pool_cache(_RECOMMENDED_CACHE_PATH, raw_items)

        results = [self._parse_manga_item(item) for item in raw_items]

        # Print top-20 for sanity-check
        log.info("Top 20 recommended titles from new pool:")
        for i, m in enumerate(results[:20], 1):
            log.info(f"  {i:>2}. {m.title}")

        return results[:limit]

    async def get_highest_rated(self, limit: int = 5) -> list[MangaInfo]:
        """Get top manga ordered by rating (supplementary signal)."""
        results = []
        offset = 0

        async with self._client() as client:
            while len(results) < limit:
                batch_limit = min(100, limit - len(results))
                resp = await client.get("/manga", params={
                    "order[rating]": "desc",
                    "limit": batch_limit,
                    "offset": offset,
                    "includes[]": ["cover_art"],
                    "availableTranslatedLanguage[]": ["en"],
                    "contentRating[]": ["safe", "suggestive"],
                    "hasAvailableChapters": "true",
                    "excludedTags[]": _EXCLUDED_TAG_IDS,
                    "excludedTagsMode": "OR",
                })
                resp.raise_for_status()
                data = resp.json()

                items = data.get("data", [])
                if not items:
                    break

                for item in items:
                    results.append(self._parse_manga_item(item))

                offset += len(items)
                if len(items) < batch_limit:
                    break
                if len(results) < limit:
                    await asyncio.sleep(self._delay)

        return results[:limit]

    async def get_newest(self, limit: int = 5) -> list[MangaInfo]:
        """Get newest manga (recently created)."""
        results = []
        offset = 0

        async with self._client() as client:
            while len(results) < limit:
                batch_limit = min(100, limit - len(results))
                resp = await client.get("/manga", params={
                    "order[createdAt]": "desc",
                    "limit": batch_limit,
                    "offset": offset,
                    "includes[]": ["cover_art"],
                    "availableTranslatedLanguage[]": ["en"],
                    "contentRating[]": ["safe", "suggestive"],
                    "hasAvailableChapters": "true",
                    "excludedTags[]": _EXCLUDED_TAG_IDS,
                    "excludedTagsMode": "OR",
                })
                resp.raise_for_status()
                data = resp.json()

                items = data.get("data", [])
                if not items:
                    break

                for item in items:
                    results.append(self._parse_manga_item(item))

                offset += len(items)
                if len(items) < batch_limit:
                    break
                if len(results) < limit:
                    await asyncio.sleep(self._delay)

        return results[:limit]

    async def get_webtoon(self, limit: int = 200, require_full_color: bool = True) -> list[MangaInfo]:
        """Get top true webtoon (Long Strip) titles ordered by follow count.

        This is the pool that should back the CLI's former '--full-color'
        behavior. Long Strip guarantees vertical-scroll art with no printed
        panel grid/gutters — Full Color alone does not. By default we require
        BOTH tags (most popular webtoons are colored anyway), which gives the
        closest match to the reference video's tight, gutter-free crops.

        Fetched in paginated requests of up to 100 each (MangaDex's
        per-request cap) to build a pool of up to `limit` titles.
        """
        results: list[MangaInfo] = []

        async with self._client() as client:
            long_strip_id = await self._resolve_long_strip_tag_id(client)
            await asyncio.sleep(self._delay)
            included_tags = [long_strip_id]
            if require_full_color:
                full_color_id = await self._resolve_full_color_tag_id(client)
                await asyncio.sleep(self._delay)
                included_tags.append(full_color_id)

            offset = 0
            num_batches = 2
            for batch_num in range(num_batches):
                if len(results) >= limit:
                    break
                batch_limit = min(100, limit - len(results))
                resp = await client.get("/manga", params={
                    "order[followedCount]": "desc",
                    "limit": batch_limit,
                    "offset": offset,
                    "includes[]": ["cover_art"],
                    "availableTranslatedLanguage[]": ["en"],
                    "contentRating[]": ["safe", "suggestive"],
                    "hasAvailableChapters": "true",
                    "includedTags[]": included_tags,
                    "includedTagsMode": "AND",
                    "excludedTags[]": _EXCLUDED_TAG_IDS,
                    "excludedTagsMode": "OR",
                })
                resp.raise_for_status()
                data = resp.json()

                items = data.get("data", [])
                if not items:
                    break

                for item in items:
                    results.append(self._parse_manga_item(item))

                offset += len(items)
                if len(items) < batch_limit:
                    break
                if batch_num < num_batches - 1:
                    await asyncio.sleep(self._delay)

        log.info(f"Fetched {len(results)} Long Strip webtoon titles (full_color required={require_full_color})")
        log.info("Top 20 webtoon titles from new pool:")
        for i, m in enumerate(results[:20], 1):
            log.info(f"  {i:>2}. {m.title}")

        return results[:limit]

    async def get_full_color(self, limit: int = 200) -> list[MangaInfo]:
        """Get top Full Color manga ordered by follow count.

        Fetched in 2 paginated requests of up to 100 each (MangaDex's
        per-request cap) to build a pool of up to `limit` titles.

        NOTE: Full Color does not guarantee Long Strip/gutter-free layout.
        Use get_webtoon() if you specifically want the reference video's
        tight, single-panel-per-frame look.
        """
        results: list[MangaInfo] = []

        async with self._client() as client:
            tag_id = await self._resolve_full_color_tag_id(client)
            await asyncio.sleep(self._delay)

            offset = 0
            num_batches = 2  # split into 2 requests, ~100 each, to cover top 200
            for batch_num in range(num_batches):
                if len(results) >= limit:
                    break
                batch_limit = min(100, limit - len(results))
                resp = await client.get("/manga", params={
                    "order[followedCount]": "desc",
                    "limit": batch_limit,
                    "offset": offset,
                    "includes[]": ["cover_art"],
                    "availableTranslatedLanguage[]": ["en"],
                    "contentRating[]": ["safe"],
                    "hasAvailableChapters": "true",
                    "includedTags[]": [tag_id],
                    "includedTagsMode": "AND",
                    "excludedTags[]": _EXCLUDED_TAG_IDS,
                    "excludedTagsMode": "OR",
                })
                resp.raise_for_status()
                data = resp.json()

                items = data.get("data", [])
                if not items:
                    break

                for item in items:
                    results.append(self._parse_manga_item(item))

                offset += len(items)
                if len(items) < batch_limit:
                    break
                if batch_num < num_batches - 1:
                    await asyncio.sleep(self._delay)

        log.info(f"Fetched {len(results)} Full Color manga (target limit={limit})")
        return results[:limit]

    def _parse_manga_item(self, item: dict) -> MangaInfo:
        """Helper to parse a MangaDex API item into MangaInfo."""
        attrs = item["attributes"]
        # Extract English title (fallback to first available)
        title = None
        for alt in attrs.get("altTitles", []):
            if "en" in alt:
                title = alt["en"]
                break
        if not title:
            title = (
                attrs.get("title", {}).get("en")
                or next(iter(attrs.get("title", {}).values()), "Unknown")
            )
        # Extract description
        desc = (
            attrs.get("description", {}).get("en")
            or next(iter(attrs.get("description", {}).values()), "")
        )
        # Extract cover filename
        cover_url = ""
        for rel in item.get("relationships", []):
            if rel["type"] == "cover_art":
                fn = rel.get("attributes", {}).get("fileName", "")
                if fn:
                    cover_url = f"{config.MANGADEX_CDN_BASE}/covers/{item['id']}/{fn}"
                break

        # Tags and genres
        tags = []
        genres = []
        for tag in attrs.get("tags", []):
            tag_name = tag["attributes"]["name"].get("en", "")
            tag_group = tag["attributes"].get("group", "")
            if tag_group == "genre":
                genres.append(tag_name)
            else:
                tags.append(tag_name)

        return MangaInfo(
            id=item["id"],
            title=title,
            description=desc[:500],
            genres=genres,
            tags=tags,
            status=attrs.get("status", ""),
            cover_url=cover_url,
            url=f"https://mangadex.org/title/{item['id']}",
            source="mangadex",
        )

    # ── Manga Details ──────────────────────────────────────────────────────

    async def get_manga_details(self, manga_id: str) -> MangaInfo:
        """Fetch full details for a specific manga by its MangaDex UUID."""
        async with self._client() as client:
            resp = await client.get(f"/manga/{manga_id}", params={
                "includes[]": ["cover_art"],
            })
            resp.raise_for_status()
            item = resp.json()["data"]

        return self._parse_manga_item(item)

    # ── Search ─────────────────────────────────────────────────────────────

    async def search(self, query: str, limit: int = 5) -> list[MangaInfo]:
        """Search manga by title with base query injection and relevance weights."""
        injected_query = f"{query} colored chapters high school romance panels"
        log.info(f"Injecting base query for search: {injected_query}")

        # Try searching with the injected query first
        async with self._client() as client:
            resp = await client.get("/manga", params={
                "title": injected_query,
                "limit": limit,
                "includes[]": ["cover_art"],
                "availableTranslatedLanguage[]": ["en"],
                "order[relevance]": "desc",
            })
            resp.raise_for_status()
            data = resp.json()

        # If no results found, fallback to original query
        if not data.get("data"):
            log.info(f"Injected query returned no results. Falling back to original query: {query}")
            async with self._client() as client:
                resp = await client.get("/manga", params={
                    "title": query,
                    "limit": limit,
                    "includes[]": ["cover_art"],
                    "availableTranslatedLanguage[]": ["en"],
                    "order[relevance]": "desc",
                })
                resp.raise_for_status()
                data = resp.json()

        scored_results = []
        for item in data.get("data", []):
            manga = self._parse_manga_item(item)
            
            # Scraper Weights: Multiply relevance score by 2.5 if tags match romance, high school, or colored
            relevance = 1.0
            
            all_tags = {t.lower() for t in manga.tags} | {g.lower() for g in manga.genres}
            target_tags = {"high school", "romance", "colored"}
            
            if all_tags & target_tags:
                relevance *= 2.5
                log.info(f"Manga '{manga.title}' matched curation tags {all_tags & target_tags}. Multiplying relevance by 2.5 (new relevance: {relevance})")
            
            scored_results.append((relevance, manga))

        # Sort by relevance score descending
        scored_results.sort(key=lambda x: x[0], reverse=True)
        return [r[1] for r in scored_results]

    # ── Chapters ───────────────────────────────────────────────────────────

    async def get_chapters(
        self, manga_id: str, start: int = 1, end: int = 3, language: str = "en"
    ) -> list[ChapterInfo]:
        """Fetch English chapters within the given range."""
        async with self._client() as client:
            all_chapters: list[ChapterInfo] = []
            offset = 0
            limit = 100

            while True:
                resp = await client.get(f"/manga/{manga_id}/feed", params={
                    "translatedLanguage[]": [language],
                    "order[chapter]": "asc",
                    "limit": limit,
                    "offset": offset,
                    "includes[]": ["scanlation_group"],
                })
                resp.raise_for_status()
                data = resp.json()

                for item in data.get("data", []):
                    attrs = item["attributes"]
                    ch_num_str = attrs.get("chapter")
                    if ch_num_str is None:
                        continue
                    try:
                        ch_num = float(ch_num_str)
                    except (ValueError, TypeError):
                        continue

                    if ch_num < start or ch_num > end:
                        continue

                    all_chapters.append(ChapterInfo(
                        id=item["id"],
                        chapter_number=ch_num,
                        title=attrs.get("title", "") or "",
                        page_count=attrs.get("pages", 0),
                        language=language,
                    ))

                total = data.get("total", 0)
                offset += limit
                if offset >= total:
                    break
                await asyncio.sleep(self._delay)

        # Deduplicate: keep the chapter with most pages for each chapter number
        seen: dict[float, ChapterInfo] = {}
        for ch in all_chapters:
            existing = seen.get(ch.chapter_number)
            if existing is None or ch.page_count > existing.page_count:
                seen[ch.chapter_number] = ch

        return sorted(seen.values(), key=lambda c: c.chapter_number)

    # ── Panel Download ─────────────────────────────────────────────────────

    async def download_panels(
        self, chapter: ChapterInfo, output_dir: Path, max_pages: int | None = None
    ) -> list[PanelImage]:
        """Download all pages for a chapter using the at-home API."""
        output_dir.mkdir(parents=True, exist_ok=True)

        async with self._client() as client:
            # Get image server and hash
            resp = await client.get(f"/at-home/server/{chapter.id}")
            resp.raise_for_status()
            server_data = resp.json()

            base_url = server_data["baseUrl"]
            ch_hash = server_data["chapter"]["hash"]
            # Use data (full quality) not dataSaver
            filenames = server_data["chapter"]["data"]
            if max_pages is not None:
                filenames = filenames[:max_pages]

            panels: list[PanelImage] = []
            semaphore = asyncio.Semaphore(8)

            async def _download_one(idx: int, fname: str):
                img_url = f"{base_url}/data/{ch_hash}/{fname}"
                ext = Path(fname).suffix or ".jpg"
                local_path = output_dir / f"ch{chapter.chapter_number:05.1f}_p{idx:03d}{ext}"

                if local_path.exists():
                    log.debug(f"Cached: {local_path.name}")
                else:
                    async with semaphore:
                        await asyncio.sleep(self._delay)
                        try:
                            img_resp = await client.get(
                                img_url,
                                follow_redirects=True,
                                timeout=60.0,
                            )
                            img_resp.raise_for_status()
                            local_path.write_bytes(img_resp.content)
                            log.info(f"Downloaded: {local_path.name}")
                        except Exception as e:
                            log.warning(f"Failed to download {fname}: {e}")
                            return None

                # Get dimensions
                try:
                    with Image.open(local_path) as img:
                        w, h = img.size
                except Exception:
                    w, h = 0, 0

                return PanelImage(
                    path=local_path,
                    chapter_number=chapter.chapter_number,
                    page_index=idx,
                    width=w,
                    height=h,
                    file_size=local_path.stat().st_size,
                )

            tasks = [asyncio.create_task(_download_one(idx, fname)) for idx, fname in enumerate(filenames)]
            results = await asyncio.gather(*tasks)
            panels = [panel for panel in results if panel is not None]

        return panels


# ── Standalone runner ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="MangaDex source module")
    sub = parser.add_subparsers(dest="cmd")

    tp = sub.add_parser("trending", help="Show top trending manga (followedCount desc)")
    tp.add_argument("--top", type=int, default=20,
                    help="How many titles to show (default: 20 for sanity-check)")
    tp.add_argument("--no-cache", action="store_true",
                    help="Ignore disk cache and always re-fetch from API")

    rp = sub.add_parser("recommended", help="Show recommended/featured manga (relevance desc)")
    rp.add_argument("--top", type=int, default=20)
    rp.add_argument("--no-cache", action="store_true")

    sub.add_parser("full-color", help="Show top Full Color manga")

    search_p = sub.add_parser("search", help="Search manga by title")
    search_p.add_argument("query")

    dl_p = sub.add_parser("download", help="Download panels")
    dl_p.add_argument("manga_id", help="MangaDex manga UUID")
    dl_p.add_argument("--start", type=int, default=1)
    dl_p.add_argument("--end", type=int, default=3)
    dl_p.add_argument("--output", type=str, default=None)

    args = parser.parse_args()
    source = MangaDexSource()

    async def main():
        if args.cmd == "trending":
            # Bust cache if requested
            if getattr(args, "no_cache", False) and _TRENDING_CACHE_PATH.exists():
                _TRENDING_CACHE_PATH.unlink()
                print("[cache busted — fetching fresh data from API]")
            top_n = getattr(args, "top", 20)
            results = await source.get_trending(limit=top_n)
            print(f"\n── Top {min(top_n, len(results))} TRENDING titles (followedCount desc) ──")
            for i, m in enumerate(results[:top_n], 1):
                genres = ", ".join(m.genres[:3]) if m.genres else "N/A"
                print(f"  {i:>3}. {m.title}  [{genres}]")
                print(f"       {m.id}")
            print()

        elif args.cmd == "recommended":
            if getattr(args, "no_cache", False) and _RECOMMENDED_CACHE_PATH.exists():
                _RECOMMENDED_CACHE_PATH.unlink()
                print("[cache busted — fetching fresh data from API]")
            top_n = getattr(args, "top", 20)
            results = await source.get_recommended(limit=top_n)
            print(f"\n── Top {min(top_n, len(results))} RECOMMENDED titles (relevance desc) ──")
            for i, m in enumerate(results[:top_n], 1):
                genres = ", ".join(m.genres[:3]) if m.genres else "N/A"
                print(f"  {i:>3}. {m.title}  [{genres}]")
                print(f"       {m.id}")
            print()

        elif args.cmd == "full-color":
            results = await source.get_full_color()
            for i, m in enumerate(results, 1):
                print(f"{i}. {m.title} ({', '.join(m.genres[:3])})")
                print(f"   ID: {m.id}")
                print()

        elif args.cmd == "search":
            results = await source.search(args.query)
            for i, m in enumerate(results, 1):
                print(f"{i}. {m.title} — {m.id}")

        elif args.cmd == "download":
            chapters = await source.get_chapters(
                args.manga_id, args.start, args.end
            )
            print(f"Found {len(chapters)} chapters")
            out = Path(args.output) if args.output else config.PANELS_DIR / args.manga_id
            for ch in chapters:
                print(f"Downloading chapter {ch.chapter_number}...")
                panels = await source.download_panels(ch, out)
                print(f"  → {len(panels)} panels")

        else:
            parser.print_help()

    asyncio.run(main())

