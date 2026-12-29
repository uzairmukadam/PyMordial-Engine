"""Chapter metadata for the Masala Odyssey journey."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Chapter:
    chapter_id: str
    title: str
    tagline: str
    objective: str
    number: int = 0
    available: bool = False


CHAPTERS: tuple[Chapter, ...] = (
    Chapter(
        "village",
        "Saanjh Village",
        "Where the dream begins",
        "Find the golden film reel at the well",
        number=1,
        available=True,
    ),
    Chapter("bazaar", "Rang Bazaar", "A riot of colour", "Coming in a later phase", number=2),
    Chapter("station", "Toofan Station", "The midnight express", "Coming in a later phase", number=3),
    Chapter("ghat", "Mandir Ghat", "Steps to the river", "Coming in a later phase", number=4),
    Chapter("palace", "Shahi Mahal", "The grand premiere", "Coming in a later phase", number=5),
    Chapter("finale", "Festival Finale", "Dance till dawn", "Coming in a later phase", number=6),
)

CHAPTER_BY_ID: dict[str, Chapter] = {chapter.chapter_id: chapter for chapter in CHAPTERS}


def get_chapter(chapter_id: str) -> Chapter:
    return CHAPTER_BY_ID[str(chapter_id)]


__all__ = ["Chapter", "CHAPTERS", "CHAPTER_BY_ID", "get_chapter"]
