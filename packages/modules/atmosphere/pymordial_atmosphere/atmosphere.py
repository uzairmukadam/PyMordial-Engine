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

import numpy as np

from engine import Module, build_manifest
from engine.graphics.renderer import RenderLight
from engine.graphics.renderer.volumetrics import CloudSource, VolumeMaterial

from pymordial_atmosphere.sky import SKY_SHADER, SkySettings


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
    # Derive sun/ambient light color and intensity from the physical sky.
    physical_lighting: bool = True
    ambient_intensity: float = 0.34
    # Whether the procedural sky/cloud background is rendered.
    sky_enabled: bool = True
    # Cloud drift.
    animate_clouds: bool = True
    cloud_speed: float = 0.012
    cloud_wind_direction: tuple[float, float] = (1.0, 0.35)
    # Volumetric cloud layer policy.
    clouds_enabled: bool = True
    cloud_altitude_min: float = 60.0
    cloud_altitude_max: float = 140.0
    cloud_coverage: float = 0.56
    cloud_density_threshold: float = 0.5
    cloud_density: float = 0.05
    cloud_noise_scale: float = 0.015
    cloud_contrast: float = 3.0
    cloud_noise_octaves: int = 4
    cloud_wind_direction_3d: tuple[float, float, float] = (1.0, 0.0, 0.35)
    cloud_wind_speed: float = 2.0
    cloud_scattering_color: tuple[float, float, float] = (0.92, 0.95, 1.0)
    cloud_absorption_color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    cloud_anisotropy: float = 0.35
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
        self.sky.enabled = bool(self.settings.sky_enabled)
        self.renderer = None
        self.sun_light: RenderLight | None = None
        self.cloud_source: CloudSource | None = None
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

    def set_sky_enabled(self, enabled: bool) -> None:
        self.settings.sky_enabled = bool(enabled)
        self.sync()

    # ------------------------------------------------------------------ renderer
    def shader_source(self) -> str:
        """Background pass shader source consumed by the Core renderer."""
        return SKY_SHADER

    def apply_uniforms(self, device, program) -> None:
        """Upload module-owned sky uniforms to the deferred background pass."""
        sky = self.sky
        sun = np.asarray(sky.sun_direction, dtype=np.float32)
        length = float(np.linalg.norm(sun))
        if length < 1e-6:
            sun = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        else:
            sun = sun / length
        device.set_uniform(program, "u_SkyEnabled", 1 if sky.enabled else 0)
        device.set_uniform(program, "u_SkySunDirection", tuple(float(v) for v in sun))
        device.set_uniform(program, "u_SkySunColor", tuple(float(v) for v in sky.sun_color))
        device.set_uniform(program, "u_SkyZenithColor", tuple(float(v) for v in sky.zenith_color))
        device.set_uniform(program, "u_SkyHorizonColor", tuple(float(v) for v in sky.horizon_color))
        device.set_uniform(program, "u_SkyGroundColor", tuple(float(v) for v in sky.ground_color))
        device.set_uniform(program, "u_SkyNightColor", tuple(float(v) for v in sky.night_color))
        device.set_uniform(program, "u_SkySunDiscIntensity", float(sky.sun_disc_intensity))
        device.set_uniform(program, "u_SkySunDiscCos", float(sky.sun_disc_cos))
        device.set_uniform(program, "u_SkyHaloIntensity", float(sky.halo_intensity))
        device.set_uniform(program, "u_SkyHaloPower", float(sky.halo_power))
        device.set_uniform(program, "u_SkyTurbidity", float(sky.turbidity))
        device.set_uniform(program, "u_SkyRayleigh", float(sky.rayleigh_strength))
        device.set_uniform(program, "u_SkyMie", float(sky.mie_strength))
        device.set_uniform(program, "u_SkyMieG", float(sky.mie_directional_g))
        device.set_uniform(program, "u_SkyAtmosphereDistance", float(sky.atmosphere_distance))
        device.set_uniform(program, "u_SkyExposure", float(sky.exposure))

    def bind_renderer(self, renderer):
        """Attach to a renderer: install the background pass and sun light."""
        self.renderer = renderer
        set_background = getattr(renderer, "set_background_pass", None)
        if callable(set_background):
            set_background(self)
        else:
            renderer.sky_settings = self.sky
        if self.settings.drive_sun_light and self.sun_light is None:
            self.sun_light = RenderLight(kind="directional")
            renderer.register_scene_light(self.sun_light)
        self._sync_cloud_source(renderer)
        self.sync()
        return renderer

    def _sync_cloud_source(self, renderer) -> None:
        enabled = bool(self.settings.clouds_enabled and self.sky.enabled)
        if not self.settings.clouds_enabled:
            if self.cloud_source is not None:
                self.cloud_source.enabled = False
            return
        wind = self.settings.cloud_wind_direction_3d
        if self.cloud_source is None:
            self.cloud_source = CloudSource(
                source_id="atmosphere_clouds",
                enabled=enabled,
                density=float(self.settings.cloud_density),
                altitude_min=float(self.settings.cloud_altitude_min),
                altitude_max=float(self.settings.cloud_altitude_max),
                coverage=float(self.settings.cloud_coverage),
                density_threshold=float(self.settings.cloud_density_threshold),
                noise_scale=float(self.settings.cloud_noise_scale),
                contrast=float(self.settings.cloud_contrast),
                noise_octaves=int(self.settings.cloud_noise_octaves),
                wind_direction=(float(wind[0]), float(wind[1]), float(wind[2])),
                wind_speed=float(self.settings.cloud_wind_speed),
                material=VolumeMaterial(
                    density_multiplier=1.0,
                    scattering_color=tuple(float(v) for v in self.settings.cloud_scattering_color),
                    absorption_color=tuple(float(v) for v in self.settings.cloud_absorption_color),
                    anisotropy=float(self.settings.cloud_anisotropy),
                ),
            )
            register = getattr(renderer, "register_volume_source", None)
            if callable(register):
                register(self.cloud_source)
        else:
            source = self.cloud_source
            source.enabled = enabled
            source.density = float(self.settings.cloud_density)
            source.altitude_min = float(self.settings.cloud_altitude_min)
            source.altitude_max = float(self.settings.cloud_altitude_max)
            source.bounds = (
                -1e4, source.altitude_min, -1e4,
                1e4, source.altitude_max, 1e4,
            )
            source.coverage = float(self.settings.cloud_coverage)
            source.density_threshold = float(self.settings.cloud_density_threshold)
            source.noise_scale = float(self.settings.cloud_noise_scale)
            source.contrast = float(self.settings.cloud_contrast)
            source.noise_octaves = int(self.settings.cloud_noise_octaves)
            source.wind_direction = (float(wind[0]), float(wind[1]), float(wind[2]))
            source.wind_speed = float(self.settings.cloud_wind_speed)
            source.material.scattering_color = tuple(
                float(v) for v in self.settings.cloud_scattering_color
            )
            source.material.absorption_color = tuple(
                float(v) for v in self.settings.cloud_absorption_color
            )
            source.material.anisotropy = float(self.settings.cloud_anisotropy)

    def sun_lighting(self) -> tuple[tuple[float, float, float], float]:
        """Derive directional sun color/intensity from the sky model."""
        direction = np.asarray(self.sun_direction(), dtype=np.float64)
        if not self.settings.physical_lighting:
            return (
                tuple(float(v) for v in self.settings.sun_light_color),
                float(self.settings.sun_light_intensity),
            )
        elevation = max(float(direction[1]), 0.0)
        if elevation <= 0.0:
            return (float(self.settings.sun_light_color[0]),
                    float(self.settings.sun_light_color[1]),
                    float(self.settings.sun_light_color[2])), 0.0
        air_mass = 1.0 / (elevation + 0.12)
        turbidity = max(float(self.sky.turbidity), 0.1)
        mie = max(float(self.sky.mie_strength), 0.0)
        extinction = np.exp(
            -air_mass
            * (0.045 * turbidity + 0.03 * mie)
            * np.array([0.55, 0.85, 1.6], dtype=np.float64)
        )
        base = np.asarray(self.settings.sun_light_color, dtype=np.float64)
        color = np.clip(base * extinction, 0.0, 1.0)
        day_factor = max(0.0, min(1.0, elevation * 2.3))
        intensity = float(self.settings.sun_light_intensity) * day_factor
        return (
            (float(color[0]), float(color[1]), float(color[2])),
            intensity,
        )

    def ambient_color(self) -> tuple[float, float, float]:
        """Derive an ambient sky-light color from the current sky state."""
        direction = np.asarray(self.sun_direction(), dtype=np.float64)
        elevation = max(float(direction[1]), 0.0)
        day_factor = max(0.0, min(1.0, elevation * 2.2))
        zenith = np.asarray(self.sky.zenith_color, dtype=np.float64)
        horizon = np.asarray(self.sky.horizon_color, dtype=np.float64)
        base = zenith * 0.45 + horizon * 0.55
        color = np.clip(
            base * day_factor * float(self.settings.ambient_intensity),
            0.0,
            1.0,
        )
        return (float(color[0]), float(color[1]), float(color[2]))

    def sync(self) -> None:
        """Push current settings to the sky, sun light and ambient light."""
        direction = self.sun_direction()
        self.sky.enabled = bool(self.settings.sky_enabled)
        self.sky.sun_direction = direction
        self.sky.cloud_offset = (self._cloud_offset[0], self._cloud_offset[1])
        sun_color, sun_intensity = self.sun_lighting()
        if self.sun_light is not None:
            # RenderLight.direction is the light travel direction (toward scene).
            self.sun_light.direction = (
                -direction[0],
                -direction[1],
                -direction[2],
            )
            self.sun_light.color = sun_color
            self.sun_light.intensity = (
                sun_intensity if self.settings.drive_sun_light else 0.0
            )
            self.sun_light.cast_shadow = bool(
                self.settings.sun_light_cast_shadow
            )
        if self.renderer is not None:
            set_ambient = getattr(self.renderer, "set_ambient_light", None)
            if callable(set_ambient):
                try:
                    set_ambient(self.ambient_color())
                except Exception:
                    pass
        if self.cloud_source is not None:
            self._sync_cloud_source(self.renderer) if self.renderer is not None else None

    def on_update(self, app, dt: float) -> None:
        if app is not None and bool(getattr(app, "paused", False)):
            return
        steps = max(0.0, float(dt))
        if self.settings.animate_clouds:
            wx, wy = self.settings.cloud_wind_direction
            speed = float(self.settings.cloud_speed) * steps
            self._cloud_offset[0] += float(wx) * speed
            self._cloud_offset[1] += float(wy) * speed
        if self.cloud_source is not None:
            self.cloud_source.animated_offset += steps
        self.sync()
