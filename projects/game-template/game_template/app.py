"""Application entry for the game template."""

from __future__ import annotations

from game_template.config import GameConfig
from game_template.shell import GameShell


def run(config: GameConfig | None = None) -> None:
    """Create the shell and run the game until closed."""
    config = config if config is not None else GameConfig()
    GameShell(config).run(config.frames)


__all__ = ["run"]
