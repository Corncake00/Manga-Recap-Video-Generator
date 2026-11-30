"""Asura Scans source for webtoon / manhwa content using static HTML + JSON API."""

import asyncio
import json
import logging
import re
import time
from io import BytesIO
from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from PIL import Image
import numpy as np

from modules.sources.base import MangaSource, MangaInfo, ChapterInfo, PanelImage
import config

log = logging.getLogger(__name__)

# Cache configuration matching MangaDex / Mangakakalot source structure
_CACHE_TTL_SECONDS = int(
    float(getattr(config, "TRENDING_CACHE_TTL_HOURS", 12)) * 3600
)
_TRENDING_CACHE_PATH = config.CACHE_DIR / "asura_trending_pool.json"


def _trim_player_chrome(img: Image.Image) -> Image.Image:
    """Detect and crop out video player UI (play/pause controls, seek bar, timestamps)
    baked into top or bottom margins of captured frames."""
    try:
        w, h = img.size
        if h < 100 or w < 100:
            return img

        gray = np.array(img.convert("L"), dtype=np.uint8)
        
        # Check bottom 12% for player control/seek bar
        bottom_strip_h = int(h * 0.12)
        if bottom_strip_h > 10:
            bottom_strip = gray[-bottom_strip_h:, :]
            row_means = np.mean(bottom_strip, axis=1)
            row_stds = np.std(bottom_strip, axis=1)
            dark_bar_rows = np.where((row_means < 45) & (row_stds < 25))[0]
            if len(dark_bar_rows) > 0 and dark_bar_rows[-1] == bottom_strip_h - 1:
                crop_bottom_idx = bottom_strip_h - dark_bar_rows[0]
                if 0 < crop_bottom_idx < h * 0.2:
                    img = img.crop((0, 0, w, h - crop_bottom_idx))
                    w, h = img.size
                    gray = np.array(img.convert("L"), dtype=np.uint8)

        # Check top 10% for player header bar
        top_strip_h = int(h * 0.10)
        if top_strip_h > 10:
            top_strip = gray[:top_strip_h, :]
            top_means = np.mean(top_strip, axis=1)
            top_stds = np.std(top_strip, axis=1)
            dark_top_rows = np.where((top_means < 45) & (top_stds < 25))[0]
            if len(dark_top_rows) > 0 and dark_top_rows[0] == 0:
                crop_top_idx = dark_top_rows[-1] + 1
                if 0 < crop_top_idx < h * 0.15:
                    img = img.crop((0, crop_top_idx, w, h))
    except Exception as e:
        log.debug(f"_trim_player_chrome failed: {e}")
    return img


def _trim_asura_panel_margins(img: Image.Image, white_thresh: int = 240, black_thresh: int = 15) -> Image.Image:
    """Trim blank top/bottom/side margins and player chrome from an Asura panel slice."""
    img = _trim_player_chrome(img)
    try:
        gray = np.array(img.convert("L"), dtype=np.uint8)
        h, w = gray.shape
        row_means = np.mean(gray, axis=1)
        row_stds = np.std(gray, axis=1)
        is_blank_row = (row_means >= white_thresh) | (row_means <= black_thresh) | (row_stds <= 5.0)

        top = 0
        while top < h - 50 and is_blank_row[top]:
            top += 1

        bottom = h
        while bottom > top + 50 and is_blank_row[bottom - 1]:
            bottom -= 1

        if (bottom - top) >= max(50, int(h * 0.25)) and (top > 0 or bottom < h):
            return img.crop((0, top, w, bottom))
    except Exception as e:
        log.debug(f"Failed to trim Asura panel margins: {e}")
    return img


class AsuraSource(MangaSource):
    """Scrape manhwa/webtoon data from Asura Scans."""

    def __init__(self):
        self.base = "https://asurascans.com"
        self.api_base = "https://api.asurascans.com/api"
        self.headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        self._delay = 0.5

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base,
            headers=self.headers,
            timeout=30.0,
            follow_redirects=True,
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

    # ── Trending / Recommended ─────────────────────────────────────────────

    async def get_trending(self, limit: int = 50) -> list[MangaInfo]:
        """Get top trending webtoons/manhwa from Asura Scans API."""
        cached_raw = self._load_pool_cache(_TRENDING_CACHE_PATH)
        if cached_raw is not None:
            results = []
            for item in cached_raw:
                results.append(MangaInfo(
                    id=item["id"],
                    title=item["title"],
                    description=item["description"],
                    genres=item["genres"],
                    tags=item["tags"],
                    status=item["status"],
                    cover_url=item["cover_url"],
                    url=item["url"],
                    source=item["source"]
                ))
            return results[:limit]

        excluded_genres = [g.lower() for g in getattr(config, "ASURA_EXCLUDED_GENRES", [])]
        results = []

        async with httpx.AsyncClient(headers=self.headers, timeout=30.0, follow_redirects=True) as client:
            log.info("Fetching trending manhwa from Asura API...")
            url = f"{self.api_base}/series?page=1&order=rating&count=100"
            resp = await client.get(url)
            resp.raise_for_status()
            data = resp.json().get("data") or []

            for item in data:
                if len(results) >= limit:
                    break
                
                # Check genre exclusions
                genres = [g.get("name", "") for g in item.get("genres", [])]
                has_excluded = any(g.lower() in excluded_genres for g in genres)
                if has_excluded:
                    log.info(f"Excluding manhwa '{item.get('title')}' due to genre filter")
                    continue

                m_id = item.get("public_url", "").strip("/")
                if not m_id:
                    slug = item.get("slug", "")
                    m_id = f"comics/{slug}" if slug else str(item.get("id"))
                else:
                    m_id = m_id.replace("comics/", "")

                desc = item.get("description", "")
                if desc:
                    # Strip HTML tags
                    desc = BeautifulSoup(desc, "html.parser").get_text().strip()

                manga = MangaInfo(
                    id=m_id,
                    title=item.get("title", "Unknown"),
                    description=desc[:500],
                    genres=genres,
                    tags=[],
                    status=item.get("status", ""),
                    cover_url=item.get("cover", ""),
                    url=f"{self.base}/comics/{m_id}",
                    source="asura",
                )
                results.append(manga)

        # Save to pool cache
        raw_to_cache = [
            {
                "id": r.id,
                "title": r.title,
                "description": r.description,
                "genres": r.genres,
                "tags": r.tags,
                "status": r.status,
                "cover_url": r.cover_url,
                "url": r.url,
                "source": r.source,
            }
            for r in results
        ]
        self._save_pool_cache(_TRENDING_CACHE_PATH, raw_to_cache)

        return results[:limit]

    # ── Search ─────────────────────────────────────────────────────────────

    async def search(self, query: str, limit: int = 5) -> list[MangaInfo]:
        """Search manhwa by title via Asura API."""
        results = []
        async with httpx.AsyncClient(headers=self.headers, timeout=30.0, follow_redirects=True) as client:
            resp = await client.get(f"{self.api_base}/series?search={query}")
            resp.raise_for_status()
            data = resp.json().get("data") or []

            for item in data[:limit]:
                genres = [g.get("name", "") for g in item.get("genres", [])]
                m_id = item.get("public_url", "").strip("/")
                if not m_id:
                    slug = item.get("slug", "")
                    m_id = f"comics/{slug}" if slug else str(item.get("id"))
                else:
                    m_id = m_id.replace("comics/", "")

                desc = item.get("description", "")
                if desc:
                    desc = BeautifulSoup(desc, "html.parser").get_text().strip()

                results.append(MangaInfo(
                    id=m_id,
                    title=item.get("title", "Unknown"),
                    description=desc[:500],
                    genres=genres,
                    tags=[],
                    status=item.get("status", ""),
                    cover_url=item.get("cover", ""),
                    url=f"{self.base}/comics/{m_id}",
                    source="asura",
                ))

        return results

    # ── Manga Details ──────────────────────────────────────────────────────

    async def get_manga_details(self, manga_id: str) -> MangaInfo:
        """Fetch details for a specific manhwa title."""
        clean_id = manga_id.strip("/")
        if clean_id.startswith("comics/"):
            clean_id = clean_id.replace("comics/", "")

        # Try API search first for structured metadata using sanitized search term
        search_query = re.sub(r"-[a-f0-9]{8,}$", "", clean_id).replace("-", " ")
        search_res = await self.search(search_query, limit=10)
        for cand in search_res:
            if cand.id == clean_id or clean_id in cand.url or cand.id in clean_id:
                return cand
        if search_res:
            return search_res[0]

        # Fall back to HTML scraping
        url = f"/comics/{clean_id}"
        async with self._client() as client:
            resp = await client.get(url)
            resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")
        title_el = soup.find("h1")
        title = title_el.text.strip() if title_el else clean_id.replace("-", " ").title()

        desc_el = soup.find("meta", {"name": "description"}) or soup.find("p")
        desc = desc_el.get("content", "") if desc_el else ""

        genres = [a.text.strip() for a in soup.find_all("a", href=re.compile(r"/genre/"))]

        return MangaInfo(
            id=clean_id,
            title=title,
            description=desc[:500],
            genres=genres,
            tags=[],
            status="ongoing",
            cover_url="",
            url=f"{self.base}/comics/{clean_id}",
            source="asura",
        )

    # ── Chapters ───────────────────────────────────────────────────────────

    async def get_chapters(
        self, manga_id: str, start: int = 1, end: int = 3, language: str = "en"
    ) -> list[ChapterInfo]:
        """Fetch available chapters within range."""
        clean_id = manga_id.strip("/")
        if clean_id.startswith("comics/"):
            clean_id = clean_id.replace("comics/", "")

        url = f"/comics/{clean_id}"
        async with self._client() as client:
            resp = await client.get(url)
            resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")
        chapter_links = soup.find_all("a", href=re.compile(rf"/comics/{re.escape(clean_id)}/chapter/\d+"))
        if not chapter_links:
            chapter_links = soup.find_all("a", href=re.compile(r"/chapter/\d+"))

        all_chapters = []
        for link in chapter_links:
            href = link["href"]
            text = link.text.strip()

            match = re.search(r"/chapter/([0-9.]+)", href)
            if not match:
                match = re.search(r"chapter\s*([0-9.]+)", text, re.IGNORECASE)

            if match:
                try:
                    ch_num = float(match.group(1))
                except ValueError:
                    continue
            else:
                continue

            if ch_num < start or ch_num > end:
                continue

            all_chapters.append(ChapterInfo(
                id=href,
                chapter_number=ch_num,
                title=f"Chapter {ch_num:g}",
                page_count=0,
                language="en",
            ))

        seen = {}
        for ch in all_chapters:
            seen[ch.chapter_number] = ch

        return sorted(seen.values(), key=lambda c: c.chapter_number)


    # ── Panel Download (Webtoon Strip Handling) ───────────────────────────

    async def download_panels(
        self, chapter: ChapterInfo, output_dir: Path, max_pages: int | None = None
    ) -> list[PanelImage]:
        """Download and slice webtoon strips into panel-sized images."""
        output_dir.mkdir(parents=True, exist_ok=True)

        ch_url = chapter.id if chapter.id.startswith("/") else f"/{chapter.id.lstrip('/')}"
        async with self._client() as client:
            resp = await client.get(ch_url)
            resp.raise_for_status()

        # Extract image page URLs from Astro SSR state props
        raw_html = resp.text
        pages_match = re.search(r"&quot;pages&quot;:\[1,\[(.*?)\]\]", raw_html)
        if not pages_match:
            pages_match = re.search(r'"pages":\[1,\[(.*?)\]\]', raw_html)

        image_urls = []
        if pages_match:
            url_matches = re.findall(r"https?://[^\s\"'&]+\.(?:webp|jpg|jpeg|png)(?:\?[^\s\"'&]+)?", pages_match.group(1))
            # Clean backslash escapes
            for u in url_matches:
                u_clean = u.replace("\\&quot;", "").replace("&quot;", "")
                if u_clean not in image_urls:
                    image_urls.append(u_clean)

        if not image_urls:
            # Fallback to general CDN image URL extraction
            img_tags = BeautifulSoup(raw_html, "html.parser").find_all("img")
            for img in img_tags:
                src = img.get("data-src") or img.get("src", "")
                if "/chapters/" in src:
                    if src.startswith("//"):
                        src = "https:" + src
                    elif src.startswith("/"):
                        src = self.base + src
                    if src not in image_urls:
                        image_urls.append(src)

        if max_pages is not None:
            image_urls = image_urls[:max_pages]

        img_headers = dict(self.headers)
        img_headers["Referer"] = f"{self.base}/"

        panels = []
        global_page_idx = 0
        semaphore = asyncio.Semaphore(8)

        async def _download_strip(strip_idx: int, img_url: str):
            async with semaphore:
                await asyncio.sleep(self._delay)
                try:
                    img_resp = await client.get(img_url)
                    img_resp.raise_for_status()
                    return img_resp.content
                except Exception as e:
                    log.warning(f"Failed to download strip {strip_idx} from {img_url}: {e}")
                    return None

        async with httpx.AsyncClient(headers=img_headers, timeout=60.0, follow_redirects=True) as client:
            tasks = [asyncio.create_task(_download_strip(strip_idx, img_url)) for strip_idx, img_url in enumerate(image_urls)]
            strip_results = await asyncio.gather(*tasks)

            for strip_idx, img_bytes in enumerate(strip_results):
                if img_bytes is None:
                    continue

                try:
                    with Image.open(BytesIO(img_bytes)) as pil_img:
                        pil_img = pil_img.convert("RGB")
                        w, h = pil_img.size
                        aspect = h / w if w > 0 else 1.0

                        # Slicing logic: if tall webtoon strip (aspect > 2.0 or h > 2500), slice into panel height chunks
                        if aspect > 2.0 or h > 2500:
                            arr = np.array(pil_img, dtype=np.float32)
                            row_var = np.var(arr, axis=(1, 2))
                            target_h = int(w * 1.4)

                            y = 0
                            slice_sub_idx = 0
                            while y < h:
                                ideal_y = y + target_h
                                if ideal_y >= h:
                                    y_end = h
                                else:
                                    search_start = max(y + 300, ideal_y - 250)
                                    search_end = min(h - 1, ideal_y + 250)
                                    window_var = row_var[search_start:search_end]
                                    if len(window_var) > 0 and np.min(window_var) < 100.0:
                                        best_offset = np.argmin(window_var)
                                        y_end = search_start + best_offset
                                    else:
                                        y_end = ideal_y

                                if h - y_end < 300:
                                    y_end = h

                                crop_box = (0, y, w, y_end)
                                slice_crop = pil_img.crop(crop_box)
                                slice_crop = _trim_asura_panel_margins(slice_crop)
                                crop_w, crop_h = slice_crop.size

                                local_path = (
                                    output_dir
                                    / f"ch{chapter.chapter_number:05.1f}_p{global_page_idx:03d}_s{slice_sub_idx:02d}.jpg"
                                )
                                slice_crop.save(local_path, "JPEG", quality=95)

                                panels.append(PanelImage(
                                    path=local_path,
                                    chapter_number=chapter.chapter_number,
                                    page_index=global_page_idx,
                                    width=crop_w,
                                    height=crop_h,
                                    file_size=local_path.stat().st_size,
                                    source="asura",
                                ))

                                global_page_idx += 1
                                slice_sub_idx += 1
                                y = y_end
                        else:
                            trimmed_img = _trim_asura_panel_margins(pil_img)
                            t_w, t_h = trimmed_img.size
                            local_path = (
                                output_dir
                                / f"ch{chapter.chapter_number:05.1f}_p{global_page_idx:03d}.jpg"
                            )
                            trimmed_img.save(local_path, "JPEG", quality=95)

                            panels.append(PanelImage(
                                path=local_path,
                                chapter_number=chapter.chapter_number,
                                page_index=global_page_idx,
                                width=t_w,
                                height=t_h,
                                file_size=local_path.stat().st_size,
                                source="asura",
                            ))
                            global_page_idx += 1

                except Exception as e:
                    log.warning(f"Error processing image strip {strip_idx}: {e}")
                    continue

        return panels



# ── Standalone runner ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Asura Scans source module")
    sub = parser.add_subparsers(dest="cmd")

    tp = sub.add_parser("trending", help="Show top trending manhwa")
    tp.add_argument("--top", type=int, default=20, help="How many titles to show")
    tp.add_argument("--no-cache", action="store_true", help="Ignore cache")

    search_p = sub.add_parser("search", help="Search manhwa by title")
    search_p.add_argument("query")

    dl_p = sub.add_parser("download", help="Download panels")
    dl_p.add_argument("manga_id", help="Manhwa ID or slug")
    dl_p.add_argument("--start", type=int, default=1)
    dl_p.add_argument("--end", type=int, default=1)
    dl_p.add_argument("--output", type=str, default=None)

    args = parser.parse_args()
    source = AsuraSource()

    async def main():
        if args.cmd == "trending":
            if getattr(args, "no_cache", False) and _TRENDING_CACHE_PATH.exists():
                _TRENDING_CACHE_PATH.unlink()
                print("[cache busted — fetching fresh data]")
            top_n = getattr(args, "top", 20)
            results = await source.get_trending(limit=top_n)
            print(f"\n── Top {min(top_n, len(results))} TRENDING titles ──")
            for i, m in enumerate(results[:top_n], 1):
                genres = ", ".join(m.genres[:3]) if m.genres else "N/A"
                print(f"  {i:>3}. {m.title}  [{genres}]")
                print(f"       ID: {m.id}")
            print()

        elif args.cmd == "search":
            results = await source.search(args.query)
            for i, m in enumerate(results, 1):
                print(f"{i}. {m.title} — ID: {m.id}")

        elif args.cmd == "download":
            chapters = await source.get_chapters(
                args.manga_id, args.start, args.end
            )
            print(f"Found {len(chapters)} chapters")
            out = Path(args.output) if args.output else config.PANELS_DIR / args.manga_id.replace("/", "_")
            for ch in chapters:
                print(f"Downloading chapter {ch.chapter_number}...")
                panels = await source.download_panels(ch, out)
                print(f"  → {len(panels)} panels")
        else:
            parser.print_help()

    asyncio.run(main())
