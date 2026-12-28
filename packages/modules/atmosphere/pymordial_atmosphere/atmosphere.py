"""Atmosphere module: procedural sky, moving clouds and sun lighting.

Separation of responsibilities:

- Core owns the rendering mechanism (the procedural sky/cloud background pass
  inside the built-in renderer) and the lighting primitive (``RenderLight``).
- This module owns the artistic/game policy: sun elevation/azimuth, sky and
  cloud colors, cloud animation, and driving a Core directional light from the
  same sun parameters (optional via ``drive_sun_light``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from engine import Module, build_manifest
from engine.graphics.renderer import RenderLight, SkySettings


@dataclass(slots=True)
class AtmosphereSettings:
    """Sun, sky and cloud policy for an AtmosphereModule."""

    # Sun position in degrees. Azimuth 0 points toward -Z.
    sun_elevation: float = 35.0
    sun_azimuth: float = 35.0
    # When True the module creates and updates a Core directional RenderLight.
    drive_sun_light: bool = True
    sun_light_color: tuple[float, float, float] = (1.0, 0.95, 0.85)
    sun_light_intensity: float = 3.0
    sun_light_cast_shadow: bool = True
    # Cloud drift.
    animate_clouds: bool = True
    cloud_speed: float = 0.012
    cloud_wind_direction: tuple[float, float] = (1.0, 0.35)
    # Optional renderer sky parameters; defaults to a fresh SkySettings().
    sky: SkySettings | None = None


class AtmosphereModule(Module):
    MODULE_MANIFEST = build_manifest(
        "pymordial.atmosphere",
        entry="pymordial_atmosphere.atmosphere:AtmosphereModule",
        description="Procedural sky, clouds and sun lighting",
    )

    def __init__(self, settings: AtmosphereSettings | None = None) -> None:
        self.settings = settings if settings is not None else AtmosphereSettings()
        self.sky = (
            self.settings.sky
            if self.settings.sky is not None
            else SkySettings()
        )
        self.sky.enabled = True
        self.renderer = None
        self.sun_light: RenderLight | None = None
        self._cloud_offset: list[float] = [
            float(self.sky.cloud_offset[0]),
            float(self.sky.cloud_offset[1]),
        ]

    # ------------------------------------------------------------------ sun
    def sun_direction(self) -> tuple[float, float, float]:
        """Unit direction from the scene toward the sun."""
        elevation = math.radians(float(self.settings.sun_elevation))
        azimuth = math.radians(float(self.settings.sun_azimuth))
        cos_elev = math.cos(elevation)
        return (
            cos_elev * math.sin(azimuth),
            math.sin(elevation),
            -cos_elev * math.cos(azimuth),
        )

    def set_sun(self, elevation: float | None = None, azimuth: float | None = None) -> None:
        if elevation is not None:
            self.settings.sun_elevation = float(elevation)
        if azimuth is not None:
            self.settings.sun_azimuth = float(azimuth)
        self.sync()

    # ------------------------------------------------------------------ renderer
    def bind_renderer(self, renderer):
        """Attach to a renderer: install sky settings and the sun light."""
        self.renderer = renderer
        renderer.sky_settings = self.sky
        if self.settings.drive_sun_light and self.sun_light is None:
            self.sun_light = RenderLight(kind="directional")
            renderer.register_scene_light(self.sun_light)
        self.sync()
        return renderer

    def sync(self) -> None:
        """Push current settings to the sky and the optional sun light."""
        direction = self.sun_direction()
        self.sky.enabled = True
        self.sky.sun_direction = direction
        self.sky.cloud_offset = (self._cloud_offset[0], self._cloud_offset[1])
        if self.sun_light is not None:
            # RenderLight.direction is the light travel direction (toward scene).
            self.sun_light.direction = (
                -direction[0],
                -direction[1],
                -direction[2],
            )
            self.sun_light.color = tuple(
                float(v) for v in self.settings.sun_light_color
            )
            self.sun_light.intensity = (
                float(self.settings.sun_light_intensity)
                if self.settings.drive_sun_light
                else 0.0
            )
            self.sun_light.cast_shadow = bool(
                self.settings.sun_light_cast_shadow
            )

    def on_update(self, app, dt: float) -> None:
        if self.settings.animate_clouds:
            wx, wy = self.settings.cloud_wind_direction
            speed = float(self.settings.cloud_speed) * float(dt)
            self._cloud_offset[0] += float(wx) * speed
            self._cloud_offset[1] += float(wy) * speed
        self.sync()
