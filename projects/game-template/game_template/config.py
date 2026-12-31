"""Configuration defaults for the game template."""

from __future__ import annotations

from dataclasses import dataclass

import engine


@dataclass(frozen=True, slots=True)
class GameConfig:
    """User-facing configuration for the template app."""

    title: str = "PyMordial Game Template"
    width: int = 1280
    height: int = 720
    headless: bool = False
    frames: int | None = None

    def to_app_config(self) -> engine.AppConfig:
        """Convert this configuration to the Core Application config."""
        return engine.AppConfig(name="game-template", headless=self.headless)


__all__ = ["GameConfig"]
