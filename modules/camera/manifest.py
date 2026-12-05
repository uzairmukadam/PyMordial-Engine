"""Camera Module manifest.

Declares the Module Standard v1 metadata for the FlyCamera Module using the
existing engine.app.module_manifest infrastructure.
"""

from __future__ import annotations

from engine.app.module_manifest import ModuleRole, build_manifest

MODULE_MANIFEST = build_manifest(
    "pymordial.camera",
    version="1.0.0",
    role=ModuleRole.GAMEPLAY,
    entry="modules.camera.module:FlyCamera",
    dependencies=(),
    capabilities=("camera.fly",),
    config_schema={
        "speed": {"type": "float", "default": 6.0, "description": "Movement speed in units per second"},
        "sensitivity": {"type": "float", "default": 0.002, "description": "Mouse look sensitivity"},
    },
    description="First-person free-flight camera module using public Core Input, Camera, and Time APIs.",
)
