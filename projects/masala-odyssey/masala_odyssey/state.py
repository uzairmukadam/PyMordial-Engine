"""In-memory world state for Masala Odyssey.

The demo intentionally keeps progression simple and memory-only: the current
chapter, collected film reels, per-chapter completion and checkpoint flags.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class WorldState:
    """Mutable progression state for one journey."""

    current_chapter: str = "village"
    collected_reels: set[str] = field(default_factory=set)
    completed_chapters: set[str] = field(default_factory=set)
    checkpoint_flags: dict[str, bool] = field(default_factory=dict)

    @property
    def reel_count(self) -> int:
        return len(self.collected_reels)

    def collect_reel(self, reel_id: str) -> bool:
        """Record a film reel pickup. Returns False if already collected."""
        key = str(reel_id)
        if key in self.collected_reels:
            return False
        self.collected_reels.add(key)
        return True

    def has_reel(self, reel_id: str) -> bool:
        return str(reel_id) in self.collected_reels

    def complete_chapter(self, chapter_id: str) -> None:
        self.completed_chapters.add(str(chapter_id))
        self.current_chapter = str(chapter_id)

    def is_chapter_complete(self, chapter_id: str) -> bool:
        return str(chapter_id) in self.completed_chapters

    def set_checkpoint(self, checkpoint_id: str, reached: bool = True) -> None:
        self.checkpoint_flags[str(checkpoint_id)] = bool(reached)

    def reset_chapter(self, chapter_id: str) -> None:
        """Reset chapter completion and its checkpoint flags."""
        key = str(chapter_id)
        self.completed_chapters.discard(key)
        for flag in list(self.checkpoint_flags):
            if flag.startswith(f"{key}:"):
                self.checkpoint_flags.pop(flag, None)


__all__ = ["WorldState"]
