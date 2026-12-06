"""Earth Sky Module manifest.

Declares the Module Standard v1 metadata for the Earth Sky Module using the
existing engine.app.module_manifest infrastructure.
"""

from __future__ import annotations

from engine.app.module_manifest import ModuleRole, build_manifest

MODULE_MANIFEST = build_manifest(
    "pymordial.sky",
    version="1.0.0",
    role=ModuleRole.GAMEPLAY,
    entry="modules.sky.module:EarthSky",
    dependencies=(),
    capabilities=("render.sky", "lighting.environment", "celestial.earth"),
    config_schema={
        "time_of_day": {"type": "float", "default": 12.0, "description": "Local solar time in hours [0, 24)"},
        "latitude_degrees": {"type": "float", "default": 35.0, "description": "Observer latitude in degrees"},
        "day_of_year": {"type": "int", "default": 172, "description": "Day of year [1, 366]"},
        "time_scale": {"type": "float", "default": 0.0, "description": "Simulated hours per real second (0 = static)"},
        "ground_albedo": {"type": "float", "default": 0.15, "description": "Diffuse ground reflectance"},
        "exposure_compensation": {"type": "float", "default": 1.0, "description": "Sky radiance multiplier"},
    },
    description="Physically based Earth atmosphere, Sun, Moon, and directional lighting.",
)
