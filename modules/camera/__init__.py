"""Camera Module — production camera behaviors for PyMordial Engine.

Provides two camera behaviors built on public Engine Core APIs (Input, Camera,
Time):

- ``FlyCamera`` — first-person free-flight camera.
- ``ThirdPersonCamera`` — basic orbit/follow camera around a target entity.

Public API::

    from modules.camera import FlyCamera, FlyCameraConfig
    from modules.camera import ThirdPersonCamera, ThirdPersonCameraConfig

Each Module owns its configuration schema and lifecycle. The Project chooses
configuration values and whether to load the Module.
"""

from __future__ import annotations

from .actions import CAMERA_CONTEXT_NAME, build_camera_actions
from .manifest import MODULE_MANIFEST
from .module import FlyCamera, FlyCameraConfig
from .third_person import ThirdPersonCamera, ThirdPersonCameraConfig

__all__ = [
    "FlyCamera",
    "FlyCameraConfig",
    "ThirdPersonCamera",
    "ThirdPersonCameraConfig",
    "CAMERA_CONTEXT_NAME",
    "build_camera_actions",
    "MODULE_MANIFEST",
]
