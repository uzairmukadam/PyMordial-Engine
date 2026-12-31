"""State interface used by the game shell."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from game_template.shell import GameShell


class GameState:
    """A game state hosted by a single Application shell."""

    def enter(self, shell: "GameShell") -> None:
        pass

    def exit(self, shell: "GameShell") -> None:
        pass

    def update(self, shell: "GameShell", dt: float) -> None:
        pass

    def render(self, shell: "GameShell", dt: float) -> None:
        pass


__all__ = ["GameState"]
