"""Player Module manifest.

Declares the Module Standard v1 metadata for the Player Module using the
existing engine.app.module_manifest infrastructure.
"""

from __future__ import annotations

from engine.app.module_manifest import ModuleRole, build_manifest

MODULE_MANIFEST = build_manifest(
    "pymordial.player",
    version="1.0.0",
    role=ModuleRole.GAMEPLAY,
    entry="modules.player.module:Player",
    dependencies=(),
    capabilities=("gameplay.player", "character.controller"),
    config_schema={
        "move_speed": {"type": "float", "default": 6.0, "description": "Horizontal movement speed (units/s)"},
        "jump_speed": {"type": "float", "default": 6.5, "description": "Upward velocity applied on a grounded jump"},
        "capsule_half_height": {"type": "float", "default": 0.6, "description": "Capsule cylindrical half-height"},
        "capsule_radius": {"type": "float", "default": 0.35, "description": "Capsule radius"},
        "gravity": {"type": "float", "default": 20.0, "description": "Downward acceleration while airborne (units/s^2)"},
        "ground_check_distance": {"type": "float", "default": 0.15, "description": "Ground ray length below the capsule"},
    },
    description="Minimal capsule character controller with camera-relative movement and grounded jump.",
)
