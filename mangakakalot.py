"""Mangakakalot (Mangapill backend) source using HTML scraping."""

import asyncio
import json
import logging
import re
import time
from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from PIL import Image

from modules.sources.base import MangaSource, MangaInfo, ChapterInfo, PanelImage
import config

log = logging.getLogger(__name__)

# Cache configuration matching MangaDex source structure
_CACHE_TTL_SECONDS = int(
    float(getattr(config, "TRENDING_CACHE_TTL_HOURS", 12)) * 3600
)
_TRENDING_CACHE_PATH = config.CACHE_DIR / "mangakakalot_trending_pool.json"

class MangakakalotSource(MangaSource):
    """Scrape manga data from Mangapill.com (serving as Mangakakalot source)."""

    def __init__(self):
        self.base = "https://mangapill.com"
        self.headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        # Standard rate-limit delay to avoid getting IP blocked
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
        """Get the top-limit trending manga.
        
        Fetches the homepage trending section and combines it with paginated search
        results of common keywords (e.g. search?q=a) to fulfill pool requirements.
        Filtered against MANGAKAKALOT_EXCLUDED_GENRES.
        """
        # Try disk cache first
        cached_raw = self._load_pool_cache(_TRENDING_CACHE_PATH)
        if cached_raw is not None:
            results = []
            for item in cached_raw:
                # Reconstruct MangaInfo from dict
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

        raw_candidates = []
        seen_ids = set()

        async with self._client() as client:
            # 1. Fetch homepage
            log.info("Fetching homepage for trending titles...")
            resp = await client.get("/")
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, 'html.parser')

            # Find "Trending Mangas" grid
            trending_h4 = None
            for h4 in soup.find_all('h4'):
                if "trending mangas" in h4.text.lower():
                    trending_h4 = h4
                    break

            if trending_h4:
                grid = trending_h4.parent.find_next_sibling('div')
                if grid:
                    links = grid.find_all('a', href=re.compile(r'^/manga/\d+'))
                    for a in links:
                        href = a['href']
                        match = re.match(r'^/manga/(\d+)', href)
                        if match:
                            m_id = match.group(1)
                            if m_id not in seen_ids:
                                seen_ids.add(m_id)
                                raw_candidates.append(href)

            # 2. If we need more candidates to build a decent pool, fetch search?q=a
            page = 1
            while len(raw_candidates) < min(100, limit * 2) and page <= 3:
                log.info(f"Fetching search results page {page} to expand pool...")
                search_resp = await client.get(f"/search?q=a&page={page}")
                search_resp.raise_for_status()
                search_soup = BeautifulSoup(search_resp.text, 'html.parser')
                search_links = search_soup.find_all('a', href=re.compile(r'^/manga/\d+'))
                if not search_links:
                    break
                for a in search_links:
                    href = a['href']
                    match = re.match(r'^/manga/(\d+)', href)
                    if match:
                        m_id = match.group(1)
                        if m_id not in seen_ids:
                            seen_ids.add(m_id)
                            raw_candidates.append(href)
                page += 1
                await asyncio.sleep(self._delay)

        log.info(f"Gathered {len(raw_candidates)} candidate IDs. Fetching detail metadata...")

        # 3. Fetch detailed metadata for candidates to filter out excluded genres
        results = []
        excluded_genres = [g.lower() for g in getattr(config, "MANGAKAKALOT_EXCLUDED_GENRES", [])]

        for href in raw_candidates:
            if len(results) >= limit:
                break
            try:
                m_id = href.split('/')[2]
                details = await self.get_manga_details(m_id)
                # Check genre exclusions
                has_excluded = False
                for g in details.genres:
                    if g.lower() in excluded_genres:
                        has_excluded = True
                        log.info(f"Excluding manga '{details.title}' due to genre: {g}")
                        break
                if not has_excluded:
                    results.append(details)
                await asyncio.sleep(self._delay)
            except Exception as e:
                log.warning(f"Failed to fetch details for {href}: {e}")
                continue

        # Save to pool cache as dict list
        raw_to_cache = []
        for r in results:
            raw_to_cache.append({
                "id": r.id,
                "title": r.title,
                "description": r.description,
                "genres": r.genres,
                "tags": r.tags,
                "status": r.status,
                "cover_url": r.cover_url,
                "url": r.url,
                "source": r.source
            })
        self._save_pool_cache(_TRENDING_CACHE_PATH, raw_to_cache)

        return results[:limit]

    async def get_recommended(self, limit: int = 5) -> list[MangaInfo]:
        """Flagged: No true recommendation equivalent exists on Mangapill."""
        raise NotImplementedError("get_recommended relevance ranking does not exist on Mangapill")

    async def get_full_color(self, limit: int = 200) -> list[MangaInfo]:
        """Flagged: No true Full Color filter/tag equivalent exists on Mangapill."""
        raise NotImplementedError("get_full_color tag-based filtering does not exist on Mangapill")

    # ── Manga Details ──────────────────────────────────────────────────────

    async def get_manga_details(self, manga_id: str) -> MangaInfo:
        """Fetch full details for a specific manga."""
        m_id = manga_id.strip('/')
        url = f"/manga/{m_id}"
        
        async with self._client() as client:
            resp = await client.get(url)
            resp.raise_for_status()
            
        soup = BeautifulSoup(resp.text, 'html.parser')
        
        # Title
        title_el = soup.find('h1', class_=re.compile(r'font-bold'))
        title = title_el.text.strip() if title_el else "Unknown"
        
        # Cover image
        img_el = soup.find('img', class_=re.compile(r'lazy')) or soup.find('img', alt=title)
        cover_url = img_el.get('data-src') or img_el.get('src') if img_el else ""
        if cover_url and cover_url.startswith('/'):
            cover_url = self.base + cover_url
            
        # Description
        desc = ""
        p_tags = soup.find_all('p')
        for p in p_tags:
            p_class = p.get('class', [])
            if any('text-sm' in c or 'secondary' in c for c in p_class) and not p.get('hidden') and not p.get('data-filter-empty-state'):
                desc = p.text.strip()
                break
        if not desc:
            for p in p_tags:
                if not p.get('hidden') and not p.get('data-filter-empty-state') and len(p.text.strip()) > 20:
                    desc = p.text.strip()
                    break
                    
        # Genres
        genres = []
        genre_links = soup.find_all('a', href=re.compile(r'/search\?genre='))
        for link in genre_links:
            genres.append(link.text.strip())
            
        # Status
        status = ""
        status_label = soup.find(lambda tag: tag.name == 'label' and 'status' in tag.text.lower())
        if status_label:
            parent = status_label.parent
            status_text = parent.text.replace(status_label.text, '').strip()
            status = status_text.lower()
            
        # Standardized return
        return MangaInfo(
            id=m_id,
            title=title,
            description=desc[:500],
            genres=genres,
            tags=[],
            status=status,
            cover_url=cover_url,
            url=self.base + f"/manga/{m_id}",
            source="mangakakalot"
        )

    # ── Search ─────────────────────────────────────────────────────────────

    async def search(self, query: str, limit: int = 5) -> list[MangaInfo]:
        """Search manga by title."""
        async with self._client() as client:
            resp = await client.get(f"/search?q={query}")
            resp.raise_for_status()
            
        soup = BeautifulSoup(resp.text, 'html.parser')
        
        # Find all manga links starting with /manga/
        links = soup.find_all('a', href=re.compile(r'^/manga/\d+'))
        
        candidates = []
        seen = set()
        for link in links:
            href = link['href']
            match = re.match(r'^/manga/(\d+)', href)
            if match:
                m_id = match.group(1)
                if m_id not in seen:
                    seen.add(m_id)
                    candidates.append(m_id)
                    
        results = []
        # Populate full details for the top candidate search results
        for m_id in candidates[:limit]:
            try:
                details = await self.get_manga_details(m_id)
                results.append(details)
                await asyncio.sleep(self._delay)
            except Exception as e:
                log.warning(f"Failed to fetch details for search result {m_id}: {e}")
                continue
                
        return results

    # ── Chapters ───────────────────────────────────────────────────────────

    async def get_chapters(
        self, manga_id: str, start: int = 1, end: int = 3, language: str = "en"
    ) -> list[ChapterInfo]:
        """Fetch chapters within range."""
        m_id = manga_id.strip('/')
        url = f"/manga/{m_id}"
        
        async with self._client() as client:
            resp = await client.get(url)
            resp.raise_for_status()
            
        soup = BeautifulSoup(resp.text, 'html.parser')
        
        # Find all chapter links
        chapter_links = soup.find_all('a', href=re.compile(r'^/chapters/'))
        
        all_chapters = []
        for link in chapter_links:
            href = link['href']
            text = link.text.strip()
            title = link.get('title', '')
            
            # Extract chapter number
            match = re.search(r'(?:chapter|ch\.?)\s*([0-9.]+)', text.lower())
            if not match:
                match = re.search(r'(?:chapter|ch\.?)\s*([0-9.]+)', title.lower())
            if not match:
                match = re.search(r'([0-9.]+)', text)
                
            if match:
                try:
                    ch_num = float(match.group(1).rstrip('.'))
                except ValueError:
                    continue
            else:
                ch_num = 0.0
                
            if ch_num < start or ch_num > end:
                continue
                
            all_chapters.append(ChapterInfo(
                id=href,
                chapter_number=ch_num,
                title=text,
                page_count=0, # Filled during downloading if needed
                language="en"
            ))
            
        # Keep the one with highest resolution/info if duplicates, but Mangapill is unique
        seen = {}
        for ch in all_chapters:
            seen[ch.chapter_number] = ch
            
        return sorted(seen.values(), key=lambda c: c.chapter_number)

    # ── Panel Download ─────────────────────────────────────────────────────

    async def download_panels(
        self, chapter: ChapterInfo, output_dir: Path, max_pages: int | None = None
    ) -> list[PanelImage]:
        """Download all pages for a chapter."""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # chapter.id is the path /chapters/...
        ch_path = chapter.id.lstrip('/')
        url = f"/{ch_path}"
        
        async with self._client() as client:
            resp = await client.get(url)
            resp.raise_for_status()
            
        soup = BeautifulSoup(resp.text, 'html.parser')
        
        # Find all image tags
        img_tags = soup.find_all('img', class_='js-page')
        if not img_tags:
            img_tags = soup.find_all('img', data_src=True)
        if not img_tags:
            img_tags = soup.find_all('img', src=re.compile(r'/file/mangap/'))
            
        urls = []
        for img in img_tags:
            src = img.get('data-src') or img.get('src', '')
            if src:
                if src.startswith('//'):
                    src = "https:" + src
                elif src.startswith('/'):
                    src = self.base + src
                urls.append(src)
                
        if max_pages is not None:
            urls = urls[:max_pages]
            
        panels = []
        # Download images using Referer to avoid 403 hotlinking restrictions
        img_headers = dict(self.headers)
        img_headers["Referer"] = self.base + "/"
        semaphore = asyncio.Semaphore(8)

        async def _download_one(idx: int, img_url: str):
            ext = Path(img_url).suffix or ".jpg"
            if '?' in ext:
                ext = ext.split('?')[0]
            local_path = output_dir / f"ch{chapter.chapter_number:05.1f}_p{idx:03d}{ext}"

            if local_path.exists():
                log.debug(f"Cached: {local_path.name}")
            else:
                async with semaphore:
                    await asyncio.sleep(self._delay)
                    try:
                        img_resp = await client.get(img_url, follow_redirects=True)
                        img_resp.raise_for_status()
                        local_path.write_bytes(img_resp.content)
                        log.info(f"Downloaded: {local_path.name}")
                    except Exception as e:
                        log.warning(f"Failed to download panel {idx} from {img_url}: {e}")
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
                file_size=local_path.stat().st_size
            )

        async with httpx.AsyncClient(headers=img_headers, timeout=60.0) as client:
            tasks = [asyncio.create_task(_download_one(idx, img_url)) for idx, img_url in enumerate(urls)]
            results = await asyncio.gather(*tasks)
            panels = [panel for panel in results if panel is not None]
                
        return panels


# ── Standalone runner ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Mangakakalot source module")
    sub = parser.add_subparsers(dest="cmd")

    tp = sub.add_parser("trending", help="Show top trending manga")
    tp.add_argument("--top", type=int, default=20, help="How many titles to show")
    tp.add_argument("--no-cache", action="store_true", help="Ignore cache")

    search_p = sub.add_parser("search", help="Search manga by title")
    search_p.add_argument("query")

    dl_p = sub.add_parser("download", help="Download panels")
    dl_p.add_argument("manga_id", help="Manga ID")
    dl_p.add_argument("--start", type=int, default=1)
    dl_p.add_argument("--end", type=int, default=3)
    dl_p.add_argument("--output", type=str, default=None)

    args = parser.parse_args()
    source = MangakakalotSource()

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
            out = Path(args.output) if args.output else config.PANELS_DIR / args.manga_id.replace('/', '_')
            for ch in chapters:
                print(f"Downloading chapter {ch.chapter_number}...")
                panels = await source.download_panels(ch, out)
                print(f"  → {len(panels)} panels")
        else:
            parser.print_help()

    asyncio.run(main())
