"""Earth Sky Module — reusable physically based Earth atmosphere capability.

Public API::

    from modules.sky import EarthSky, EarthSkyConfig, MODULE_MANIFEST

The Module owns its configuration schema and lifecycle. The Project chooses
configuration values and whether to load the Module.
"""

from __future__ import annotations

from .config import EarthSkyConfig
from .manifest import MODULE_MANIFEST
from .module import EarthSky

__all__ = [
    "EarthSky",
    "EarthSkyConfig",
    "MODULE_MANIFEST",
]
