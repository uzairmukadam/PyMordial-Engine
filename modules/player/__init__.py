"""Player Module — reusable minimal capsule character controller.

Public API::

    from modules.player import Player, PlayerConfig, MODULE_MANIFEST

The Module owns its configuration schema and lifecycle. The Project chooses
configuration values and whether to load the Module.
"""

from __future__ import annotations

from .config import PlayerConfig
from .manifest import MODULE_MANIFEST
from .module import Player

__all__ = [
    "Player",
    "PlayerConfig",
    "MODULE_MANIFEST",
]
