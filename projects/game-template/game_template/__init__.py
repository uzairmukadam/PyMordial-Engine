"""Minimal PyMordial game template (Core only, no modules)."""

from game_template.app import run
from game_template.config import GameConfig

__all__ = ["GameConfig", "run", "__version__"]

__version__ = "0.1.0"
