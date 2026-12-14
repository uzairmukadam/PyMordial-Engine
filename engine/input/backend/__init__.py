"""Input backends (NC-4B).

The pygame backend is the default production input backend.
"""

from engine.input.backend.pygame import PygameInputDevice

__all__ = ["PygameInputDevice"]
