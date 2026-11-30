"""Abstract base class for manga sources."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class MangaInfo:
    """Metadata about a manga title."""
    id: str
    title: str
    description: str
    genres: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    status: str = ""           # ongoing, completed, hiatus
    cover_url: str = ""
    url: str = ""
    chapter_count: int = 0
    follow_count: int = 0      # proxy for popularity
    source: str = ""


@dataclass
class ChapterInfo:
    """Metadata about a single chapter."""
    id: str
    chapter_number: float       # e.g. 1.0, 2.5
    title: str = ""
    page_count: int = 0
    language: str = "en"


@dataclass
class PanelImage:
    """A downloaded panel image with metadata."""
    path: Path
    chapter_number: float
    page_index: int            # 0-indexed position in chapter
    width: int = 0
    height: int = 0
    file_size: int = 0
    panel_type: str = "single_panel"  # "single_panel" (zoom) or "full_page" (slide)
    is_suspicious: bool = False
    is_funny: bool = False
    source: str = ""
    subject_label: str = ""
    focus_x: float = 0.5
    focus_y: float = 0.35


class MangaSource(ABC):
    """Abstract interface for manga data sources."""

    @abstractmethod
    async def get_trending(self, limit: int = 5) -> list[MangaInfo]:
        """Fetch top trending/popular manga titles."""
        ...

    async def get_full_color(self, limit: int = 200) -> list[MangaInfo]:
        """Fetch manga tagged as Full Color, ordered by popularity.

        Not abstract — sources that don't support this can skip it.
        Override in concrete sources that support tag-based filtering.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support get_full_color()"
        )

    @abstractmethod
    async def get_manga_details(self, manga_id: str) -> MangaInfo:
        """Fetch full details for a specific manga."""
        ...

    @abstractmethod
    async def get_chapters(
        self, manga_id: str, start: int = 1, end: int = 3, language: str = "en"
    ) -> list[ChapterInfo]:
        """Fetch chapter list within a range."""
        ...

    @abstractmethod
    async def download_panels(
        self, chapter: ChapterInfo, output_dir: Path, max_pages: int | None = None
    ) -> list[PanelImage]:
        """Download all page images for a chapter."""
        ...
