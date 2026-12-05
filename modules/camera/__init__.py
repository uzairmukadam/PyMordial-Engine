"""Camera Module — first production Module for PyMordial Engine.

Provides FlyCamera, a first-person free-flight camera built on public Engine
Core APIs (Input, Camera, Time).

Public API::

    from modules.camera import FlyCamera, FlyCameraConfig

The Module owns its configuration schema and lifecycle. The Project chooses
configuration values and whether to load the Module.
"""

from __future__ import annotations

from .manifest import MODULE_MANIFEST
from .module import FlyCamera, FlyCameraConfig

__all__ = [
    "FlyCamera",
    "FlyCameraConfig",
    "MODULE_MANIFEST",
]
