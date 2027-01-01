"""Atmosphere module: physical sky, volumetric clouds and lighting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from engine import Module, build_manifest
from engine.graphics.renderer import RenderLight
from engine.graphics.renderer.volumetrics import CloudSource, FogSource, VolumeMaterial

from pymordial_atmosphere.fog import FogSettings
from pymordial_atmosphere.sky import SKY_SHADER, SkySettings


@dataclass(slots=True)
class AtmosphereSettings:
    """Sun, sky, lighting and cloud policy for the Atmosphere module."""

    sun_elevation: float = 35.0
    sun_azimuth: float = 35.0
    drive_sun_light: bool = True
    sun_light_color: tuple[float, float, float] = (1.0, 0.95, 0.85)
    sun_light_intensity: float = 3.0
    sun_light_cast_shadow: bool = True
    drive_moon_light: bool = True
    moon_light_intensity: float = 0.8
    moon_light_cast_shadow: bool = True
    physical_lighting: bool = True
    ambient_intensity: float = 0.34
    night_ambient_boost: float = 1.8
    sky_enabled: bool = True
    day_cycle_speed: float = 0.0  # hours per second; 0 disables
    animate_clouds: bool = True
    cloud_speed: float = 0.012
    cloud_wind_direction: tuple[float, float] = (1.0, 0.35)
    clouds_enabled: bool = True
    cloud_pattern: str = "cumulus"
    cloud_coverage_percent: float = 35.0
    cloud_thickness_percent: float = 50.0
    cloud_altitude_min: float = 15.0
    cloud_altitude_max: float = 45.0
    cloud_density: float = 0.055
    cloud_noise_scale: float = 0.02
    cloud_contrast: float = 3.0
    cloud_noise_octaves: int = 4
    cloud_warp_strength: float = 0.55
    cloud_detail_strength: float = 0.1
    cloud_erosion_strength: float = 0.06
    cloud_vertical_bias: float = 0.0
    cloud_vertical_softness: float = 0.3
    cloud_ambient_multiplier: float = 1.0
    cloud_lighting_scale: float = 1.0
    cloud_shadows_enabled: bool = True
    cloud_shadow_strength: float = 0.6
    cloud_wind_direction_3d: tuple[float, float, float] = (1.0, 0.0, 0.35)
    cloud_wind_speed: float = 1.5
    cloud_scattering_color: tuple[float, float, float] = (0.92, 0.95, 1.0)
    cloud_absorption_color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    cloud_anisotropy: float = 0.35
    cloud_steps: int = 56
    cloud_view_distance: float = 420.0
    sky: SkySettings | None = None
    fog: FogSettings | None = None


class AtmosphereModule(Module):
    MODULE_MANIFEST = build_manifest(
        "pymordial.atmosphere",
        entry="pymordial_atmosphere.atmosphere:AtmosphereModule",
        description="Physical sky, volumetric clouds and atmosphere lighting",
    )

    def __init__(self, settings: AtmosphereSettings | None = None) -> None:
        self.settings = settings if settings is not None else AtmosphereSettings()
        self.sky = (
            self.settings.sky
            if self.settings.sky is not None
            else SkySettings()
        )
        self.sky.enabled = bool(self.settings.sky_enabled)
        self.fog = (
            self.settings.fog
            if self.settings.fog is not None
            else FogSettings()
        )
        self.renderer = None
        self.fog_source: FogSource | None = None
        # Core integrates a single shadow-casting directional light, so the
        # sun and moon share one RenderLight that represents the active body.
        self.sun_light: RenderLight | None = None
        self.cloud_sources: list[CloudSource] = []
        self._cloud_layers: list[dict[str, Any]] = [self._legacy_cloud_layer()]
        self._cloud_offset: list[float] = [
            float(self.sky.cloud_offset[0]),
            float(self.sky.cloud_offset[1]),
        ]
        self.time_of_day_hours: float | None = None
        self.quality_profile: dict[str, Any] = {}

    # ------------------------------------------------------------------ sun
    @staticmethod
    def _direction_from(
        elevation_degrees: float, azimuth_degrees: float
    ) -> tuple[float, float, float]:
        elevation = math.radians(float(elevation_degrees))
        azimuth = math.radians(float(azimuth_degrees))
        cos_elev = math.cos(elevation)
        return (
            cos_elev * math.sin(azimuth),
            math.sin(elevation),
            -cos_elev * math.cos(azimuth),
        )

    def sun_direction(self) -> tuple[float, float, float]:
        return self._direction_from(
            self.settings.sun_elevation, self.settings.sun_azimuth
        )

    def moon_direction(self) -> tuple[float, float, float]:
        return tuple(float(v) for v in self.sky.moon_direction)

    def set_sun(self, elevation: float | None = None, azimuth: float | None = None) -> None:
        if elevation is not None:
            self.settings.sun_elevation = float(elevation)
        if azimuth is not None:
            self.settings.sun_azimuth = float(azimuth)
        self.sync()

    def set_sky_enabled(self, enabled: bool) -> None:
        self.settings.sky_enabled = bool(enabled)
        self.sync()

    def set_time_of_day(self, hours: float) -> None:
        """Set a simple sunrise-to-sunset sun arc from 0..24 hours."""
        hours = float(hours) % 24.0
        self.time_of_day_hours = hours
        daylight = math.sin((hours - 6.0) / 12.0 * math.pi)
        self.settings.sun_elevation = 65.0 * daylight
        self.settings.sun_azimuth = 90.0 + (hours - 12.0) * 15.0
        # The moon rises where the sun sets and arcs across the night sky.
        moon_elevation = 65.0 * math.sin((hours - 18.0) / 12.0 * math.pi)
        moon_azimuth = 90.0 + (hours - 12.0) * 15.0
        self.sky.moon_direction = self._direction_from(
            moon_elevation, moon_azimuth
        )
        self.sync()

    def set_night_settings(
        self,
        *,
        moon_phase: float | None = None,
        moon_intensity: float | None = None,
        star_density: float | None = None,
    ) -> None:
        """Edit night-sky look at runtime.

        ``moon_phase`` is the illuminated fraction (0 = new, 1 = full),
        ``moon_intensity`` scales the moon disc and halo, and ``star_density``
        is the fraction of sky cells containing a star (0..1).
        """
        if moon_phase is not None:
            self.sky.moon_phase = float(max(0.0, min(1.0, moon_phase)))
        if moon_intensity is not None:
            self.sky.moon_intensity = float(max(0.0, moon_intensity))
        if star_density is not None:
            self.sky.star_density = float(max(0.0, min(1.0, star_density)))
        self.sync()

    def set_content_parameters(self, parameters: dict[str, Any]) -> None:
        """Apply content/look parameters (e.g. a map biome) to the atmosphere.

        Performance quality parameters (step counts, view distances, cloud
        shadows) are intentionally ignored here; use ``set_quality_profile``.
        """
        if not parameters:
            return
        cloud_updates: dict[str, Any] = {}
        night_updates: dict[str, Any] = {}
        fog_updates: dict[str, Any] = {}
        sun_updated = False
        cloud_map = {
            "cloud_pattern": ("pattern", str),
            "cloud_coverage_percent": ("coverage_percent", float),
            "cloud_coverage": ("coverage_percent", float),
            "cloud_thickness_percent": ("thickness_percent", float),
            "cloud_thickness": ("thickness_percent", float),
            "cloud_wind_speed": ("wind_speed", float),
            "cloud_speed": ("wind_speed", float),
            "cloud_wind_direction": ("wind_direction", float),
            "cloud_wind_direction_degrees": ("wind_direction", float),
            "cloud_shadow_strength": ("shadow_strength", float),
        }
        night_map = {
            "moon_phase": "moon_phase",
            "moon_intensity": "moon_intensity",
            "star_density": "star_density",
        }
        fog_map = {
            "fog_enabled": ("enabled", bool),
            "fog": ("enabled", bool),
            "fog_density": ("density", float),
            "fog_base_height": ("base_height", float),
            "fog_falloff": ("falloff", float),
            "fog_start_distance": ("start_distance", float),
            "fog_shadow_strength": ("shadow_strength", float),
            "fog_noise_strength": ("noise_strength", float),
            "fog_noise_scale": ("noise_scale", float),
            "fog_wind_speed": ("wind_speed", float),
            "fog_sun_scatter": ("sun_scatter", float),
            "fog_ambient_multiplier": ("ambient_multiplier", float),
            "fog_anisotropy": ("anisotropy", float),
        }
        for key, value in parameters.items():
            name = str(key)
            if name in ("time_of_day", "time_of_day_hours"):
                self.set_time_of_day(float(value))
            elif name == "day_cycle_speed":
                self.settings.day_cycle_speed = float(value)
            elif name == "sun_elevation":
                self.settings.sun_elevation = float(value)
                sun_updated = True
            elif name == "sun_azimuth":
                self.settings.sun_azimuth = float(value)
                sun_updated = True
            elif name == "ambient_intensity":
                self.settings.ambient_intensity = float(value)
            elif name == "night_ambient_boost":
                self.settings.night_ambient_boost = float(value)
            elif name == "sky_exposure":
                self.sky.exposure = float(value)
            elif name in cloud_map:
                target, cast = cloud_map[name]
                cloud_updates[target] = cast(value)
            elif name in night_map:
                night_updates[night_map[name]] = float(value)
            elif name in fog_map:
                target, cast = fog_map[name]
                fog_updates[target] = cast(value)
        if cloud_updates:
            self.set_cloud_settings(**cloud_updates)
        if night_updates:
            self.set_night_settings(**night_updates)
        if fog_updates:
            self.set_fog(**fog_updates)
        if sun_updated:
            self.sync()

    def set_quality_profile(self, parameters: dict[str, Any]) -> None:
        """Apply global performance quality parameters (game-owned).

        Kept separate from biome/content payloads so quality stays consistent
        across the whole world. Re-applied by ``apply_quality_profile()``.
        """
        profile = dict(getattr(self, "quality_profile", {}) or {})
        profile.update(dict(parameters or {}))
        self.quality_profile = profile
        cloud_updates: dict[str, Any] = {}
        fog_updates: dict[str, Any] = {}
        for key, value in profile.items():
            name = str(key)
            if name in ("cloud_steps",):
                cloud_updates["steps"] = int(value)
            elif name in ("cloud_view_distance",):
                cloud_updates["view_distance"] = float(value)
            elif name in ("cloud_shadows_enabled", "cloud_shadows"):
                cloud_updates["shadows_enabled"] = bool(value)
            elif name in ("fog_steps",):
                fog_updates["steps"] = int(value)
            elif name in ("fog_max_distance",):
                fog_updates["max_distance"] = float(value)
        if cloud_updates:
            self.set_cloud_settings(**cloud_updates)
        if fog_updates:
            self.set_fog(**fog_updates)

    def apply_quality_profile(self) -> None:
        """Re-apply the last quality profile (e.g. after biome changes)."""
        profile = getattr(self, "quality_profile", None)
        if profile:
            self.set_quality_profile(profile)

    def set_fog(self, **values: Any) -> None:
        """Update volumetric fog settings at runtime."""
        for key, value in values.items():
            if not hasattr(self.fog, key):
                raise AttributeError(f"Unknown fog setting '{key}'")
            setattr(self.fog, key, value)
        self.sync()

    # ------------------------------------------------------------------ debug options
    def register_debug_options(self, options) -> None:
        """Expose atmosphere parameters to the Core F3 debug menu."""
        section = "ATMOSPHERE"

        def _set_flag(attr: str, value: bool) -> None:
            setattr(self.settings, attr, bool(value))
            self.sync()

        options.add_toggle(
            section,
            "CLOUDS",
            lambda: bool(self.settings.clouds_enabled),
            lambda value: _set_flag("clouds_enabled", value),
        )
        options.add_toggle(
            section,
            "SKY",
            lambda: bool(self.settings.sky_enabled),
            lambda value: _set_flag("sky_enabled", value),
        )

        options.add_choice(
            section,
            "CLOUD PATTERN",
            ("cumulus", "stratus", "cirrus", "storm"),
            lambda: self.cloud_pattern,
            lambda value: self.set_cloud_settings(pattern=str(value)),
            formatter=lambda value: str(value).upper(),
        )
        options.add_number(
            section,
            "CLOUD COVERAGE",
            0.0,
            100.0,
            lambda: self.cloud_coverage_percent,
            lambda value: self.set_cloud_settings(coverage_percent=float(value)),
            step=5.0,
            formatter=lambda value: f"{int(round(float(value)))}%",
        )
        options.add_number(
            section,
            "CLOUD THICKNESS",
            0.0,
            100.0,
            lambda: self.cloud_thickness_percent,
            lambda value: self.set_cloud_settings(thickness_percent=float(value)),
            step=5.0,
            formatter=lambda value: f"{int(round(float(value)))}%",
        )
        options.add_number(
            section,
            "CLOUD SPEED",
            0.0,
            10.0,
            lambda: self.cloud_wind_speed,
            lambda value: self.set_cloud_settings(wind_speed=float(value)),
            step=0.1,
            formatter=lambda value: f"{float(value):.1f}",
        )
        options.add_number(
            section,
            "CLOUD DIRECTION",
            0.0,
            360.0,
            lambda: self.cloud_wind_direction,
            lambda value: self.set_cloud_settings(wind_direction=float(value)),
            step=5.0,
            formatter=lambda value: f"{int(round(float(value)))} DEG",
        )
        options.add_number(
            section,
            "CLOUD STEPS",
            8,
            128,
            lambda: float(self.cloud_steps),
            lambda value: self.set_cloud_settings(steps=int(round(float(value)))),
            step=4.0,
            integer=True,
            formatter=lambda value: str(int(round(float(value)))),
        )
        options.add_number(
            section,
            "CLOUD VIEW DISTANCE",
            50.0,
            1000.0,
            lambda: self.cloud_view_distance,
            lambda value: self.set_cloud_settings(view_distance=float(value)),
            step=25.0,
            formatter=lambda value: f"{int(round(float(value)))} M",
        )
        options.add_toggle(
            section,
            "CLOUD SHADOWS",
            lambda: bool(self.cloud_shadows_enabled),
            lambda value: self.set_cloud_settings(shadows_enabled=bool(value)),
        )
        options.add_number(
            section,
            "SHADOW STRENGTH",
            0.0,
            1.0,
            lambda: self.cloud_shadow_strength,
            lambda value: self.set_cloud_settings(shadow_strength=float(value)),
            step=0.05,
            formatter=lambda value: f"{float(value):.2f}",
        )
        options.add_number(
            section,
            "TIME OF DAY",
            0.0,
            24.0,
            lambda: (
                float(self.time_of_day_hours)
                if self.time_of_day_hours is not None
                else 12.0
            ),
            lambda value: self.set_time_of_day(float(value)),
            step=0.5,
            formatter=lambda value: (
                f"{int(float(value)) % 24:02d}:"
                f"{int(round((float(value) % 1.0) * 60)):02d}"
            ),
        )
        options.add_number(
            section,
            "DAY CYCLE",
            0.0,
            2.0,
            lambda: float(self.settings.day_cycle_speed),
            lambda value: self._set_day_cycle_speed(float(value)),
            step=0.05,
            formatter=lambda value: (
                "OFF" if float(value) <= 0.0 else f"{float(value):.2f} H/S"
            ),
        )
        options.add_number(
            section,
            "MOON PHASE",
            0.0,
            1.0,
            lambda: float(self.sky.moon_phase),
            lambda value: self.set_night_settings(moon_phase=float(value)),
            step=0.05,
            formatter=lambda value: f"{int(round(float(value) * 100))}%",
        )
        options.add_number(
            section,
            "MOON BRIGHTNESS",
            0.0,
            2.0,
            lambda: float(self.sky.moon_intensity),
            lambda value: self.set_night_settings(moon_intensity=float(value)),
            step=0.1,
            formatter=lambda value: f"{float(value):.1f}",
        )
        options.add_number(
            section,
            "STAR DENSITY",
            0.0,
            0.1,
            lambda: float(self.sky.star_density),
            lambda value: self.set_night_settings(star_density=float(value)),
            step=0.005,
            formatter=lambda value: f"{float(value) * 100.0:.1f}%",
        )
        options.add_number(
            section,
            "MOONLIGHT",
            0.0,
            3.0,
            lambda: float(self.settings.moon_light_intensity),
            lambda value: self._set_setting("moon_light_intensity", float(value)),
            step=0.1,
            formatter=lambda value: f"{float(value):.2f}",
        )
        options.add_number(
            section,
            "SUN ELEVATION",
            -10.0,
            90.0,
            lambda: float(self.settings.sun_elevation),
            lambda value: self.set_sun(elevation=float(value)),
            step=1.0,
            formatter=lambda value: f"{float(value):.1f} DEG",
        )
        options.add_number(
            section,
            "SUN AZIMUTH",
            0.0,
            360.0,
            lambda: float(self.settings.sun_azimuth),
            lambda value: self.set_sun(azimuth=float(value)),
            step=5.0,
            formatter=lambda value: f"{int(round(float(value)))} DEG",
        )
        options.add_number(
            section,
            "AMBIENT",
            0.0,
            1.0,
            lambda: float(self.settings.ambient_intensity),
            lambda value: self._set_setting("ambient_intensity", float(value)),
            step=0.01,
            formatter=lambda value: f"{float(value):.2f}",
        )
        options.add_number(
            section,
            "SKY EXPOSURE",
            0.1,
            3.0,
            lambda: float(self.sky.exposure),
            lambda value: self._set_sky("exposure", float(value)),
            step=0.05,
            formatter=lambda value: f"{float(value):.2f}",
        )

        fog_section = "VOLUMETRIC FOG"
        options.add_toggle(
            fog_section,
            "FOG",
            lambda: bool(self.fog.enabled),
            lambda value: self.set_fog(enabled=bool(value)),
        )
        options.add_number(
            fog_section,
            "DENSITY",
            0.0,
            0.2,
            lambda: float(self.fog.density),
            lambda value: self.set_fog(density=float(value)),
            step=0.005,
            formatter=lambda value: f"{float(value):.3f}",
        )
        options.add_number(
            fog_section,
            "BASE HEIGHT",
            -50.0,
            100.0,
            lambda: float(self.fog.base_height),
            lambda value: self.set_fog(base_height=float(value)),
            step=1.0,
            formatter=lambda value: f"{float(value):.1f}",
        )
        options.add_number(
            fog_section,
            "FALLOFF",
            0.0,
            1.0,
            lambda: float(self.fog.falloff),
            lambda value: self.set_fog(falloff=float(value)),
            step=0.01,
            formatter=lambda value: f"{float(value):.2f}",
        )
        options.add_number(
            fog_section,
            "MAX DISTANCE",
            10.0,
            1000.0,
            lambda: float(self.fog.max_distance),
            lambda value: self.set_fog(max_distance=float(value)),
            step=10.0,
            formatter=lambda value: f"{int(round(float(value)))} M",
        )
        options.add_number(
            fog_section,
            "FOG STEPS",
            8,
            96,
            lambda: float(self.fog.steps),
            lambda value: self.set_fog(steps=int(round(float(value)))),
            step=4.0,
            integer=True,
            formatter=lambda value: str(int(round(float(value)))),
        )
        options.add_number(
            fog_section,
            "START DISTANCE",
            0.0,
            100.0,
            lambda: float(self.fog.start_distance),
            lambda value: self.set_fog(start_distance=float(value)),
            step=1.0,
            formatter=lambda value: f"{float(value):.1f} M",
        )
        options.add_number(
            fog_section,
            "LIGHT SHAFTS",
            0.0,
            1.0,
            lambda: float(self.fog.shadow_strength),
            lambda value: self.set_fog(shadow_strength=float(value)),
            step=0.05,
            formatter=lambda value: f"{float(value):.2f}",
        )
        options.add_number(
            fog_section,
            "SUN SCATTER",
            0.0,
            4.0,
            lambda: float(self.fog.sun_scatter),
            lambda value: self.set_fog(sun_scatter=float(value)),
            step=0.1,
            formatter=lambda value: f"{float(value):.2f}",
        )
        options.add_number(
            fog_section,
            "AMBIENT",
            0.0,
            3.0,
            lambda: float(self.fog.ambient_multiplier),
            lambda value: self.set_fog(ambient_multiplier=float(value)),
            step=0.1,
            formatter=lambda value: f"{float(value):.2f}",
        )
        options.add_number(
            fog_section,
            "ANISOTROPY",
            -0.9,
            0.9,
            lambda: float(self.fog.anisotropy),
            lambda value: self.set_fog(anisotropy=float(value)),
            step=0.05,
            formatter=lambda value: f"{float(value):.2f}",
        )
        options.add_number(
            fog_section,
            "NOISE",
            0.0,
            1.0,
            lambda: float(self.fog.noise_strength),
            lambda value: self.set_fog(noise_strength=float(value)),
            step=0.05,
            formatter=lambda value: f"{float(value):.2f}",
        )
        options.add_number(
            fog_section,
            "NOISE SCALE",
            0.005,
            0.2,
            lambda: float(self.fog.noise_scale),
            lambda value: self.set_fog(noise_scale=float(value)),
            step=0.005,
            formatter=lambda value: f"{float(value):.3f}",
        )
        options.add_number(
            fog_section,
            "WIND SPEED",
            0.0,
            5.0,
            lambda: float(self.fog.wind_speed),
            lambda value: self.set_fog(wind_speed=float(value)),
            step=0.1,
            formatter=lambda value: f"{float(value):.1f}",
        )
        options.add_number(
            fog_section,
            "WIND DIRECTION",
            0.0,
            360.0,
            lambda: float(self.fog.wind_direction_degrees),
            lambda value: self.set_fog(wind_direction_degrees=float(value)),
            step=5.0,
            formatter=lambda value: f"{int(round(float(value)))} DEG",
        )

    def _set_setting(self, attr: str, value: float) -> None:
        setattr(self.settings, attr, value)
        self.sync()

    def _set_sky(self, attr: str, value: float) -> None:
        setattr(self.sky, attr, value)
        self.sync()

    def _set_day_cycle_speed(self, value: float) -> None:
        self.settings.day_cycle_speed = float(max(0.0, value))
        self.sync()

    # ------------------------------------------------------------------ lighting
    def sun_lighting(self) -> tuple[tuple[float, float, float], float]:
        direction = np.asarray(self.sun_direction(), dtype=np.float64)
        if not self.settings.physical_lighting:
            return (
                tuple(float(v) for v in self.settings.sun_light_color),
                float(self.settings.sun_light_intensity),
            )
        elevation = max(float(direction[1]), 0.0)
        if elevation <= 0.0:
            return (
                float(self.settings.sun_light_color[0]),
                float(self.settings.sun_light_color[1]),
                float(self.settings.sun_light_color[2]),
            ), 0.0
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

    def _moon_visibility(self) -> float:
        """Moon light strength from elevation, night time and moon phase."""
        moon = np.asarray(self.moon_direction(), dtype=np.float64)
        elevation = max(float(moon[1]), 0.0)
        elevation_factor = max(0.0, min(1.0, elevation * 2.3))
        sun_elevation = math.sin(math.radians(float(self.settings.sun_elevation)))
        night_factor = max(0.0, min(1.0, (-sun_elevation + 0.05) * 3.0))
        phase = max(0.0, min(1.0, float(self.sky.moon_phase)))
        return (
            elevation_factor
            * night_factor
            * phase
            * max(0.0, float(self.sky.moon_intensity))
        )

    def moon_lighting(self) -> tuple[tuple[float, float, float], float]:
        visibility = self._moon_visibility()
        color = tuple(float(v) for v in self.sky.moon_color)
        return color, float(self.settings.moon_light_intensity) * visibility

    @staticmethod
    def _unit(vector) -> np.ndarray:
        array = np.asarray(vector, dtype=np.float64)
        length = float(np.linalg.norm(array))
        if length < 1e-6:
            return np.array([0.0, 1.0, 0.0], dtype=np.float64)
        return array / length

    def celestial_lighting(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float], float, bool]:
        """Pick/blend the sun and moon into Core's single directional light.

        Returns ``(direction_to_body, color, intensity, cast_shadow)`` where
        the direction points from the scene toward the emitting body.
        """
        sun_dir = self._unit(self.sun_direction())
        sun_color, sun_intensity = self.sun_lighting()
        if not self.settings.drive_sun_light:
            sun_intensity = 0.0
        moon_dir = self._unit(self.moon_direction())
        moon_color, moon_intensity = self.moon_lighting()
        if not self.settings.drive_moon_light:
            moon_intensity = 0.0
        total = float(sun_intensity) + float(moon_intensity)
        if total <= 1e-6:
            return (
                tuple(float(v) for v in sun_dir),
                tuple(float(v) for v in sun_color),
                0.0,
                bool(self.settings.sun_light_cast_shadow),
            )
        sun_weight = float(sun_intensity) / total
        direction = self._unit(sun_dir * sun_weight + moon_dir * (1.0 - sun_weight))
        color = tuple(
            float(sun_color[i] * sun_weight + moon_color[i] * (1.0 - sun_weight))
            for i in range(3)
        )
        cast_shadow = (
            bool(self.settings.moon_light_cast_shadow)
            if sun_weight < 0.5
            else bool(self.settings.sun_light_cast_shadow)
        )
        return tuple(float(v) for v in direction), color, total, cast_shadow

    def ambient_color(self) -> tuple[float, float, float]:
        direction = np.asarray(self.sun_direction(), dtype=np.float64)
        elevation = float(direction[1])
        day_factor = max(0.0, min(1.0, max(elevation, 0.0) * 2.2))
        night_factor = max(0.0, min(1.0, (-elevation + 0.05) * 3.0))
        zenith = np.asarray(self.sky.zenith_color, dtype=np.float64)
        horizon = np.asarray(self.sky.horizon_color, dtype=np.float64)
        night_zenith = np.asarray(self.sky.night_zenith_color, dtype=np.float64)
        night_horizon = np.asarray(self.sky.night_horizon_color, dtype=np.float64)
        day_base = zenith * 0.45 + horizon * 0.55
        night_base = night_zenith * 0.45 + night_horizon * 0.55
        intensity = float(self.settings.ambient_intensity)
        moon_base = (
            np.asarray(self.sky.moon_color, dtype=np.float64)
            * self._moon_visibility()
        )
        color = np.clip(
            day_base * day_factor * intensity
            + night_base * night_factor * intensity * float(self.settings.night_ambient_boost)
            + moon_base * float(self.settings.moon_light_intensity) * 0.25,
            0.0,
            1.0,
        )
        return (float(color[0]), float(color[1]), float(color[2]))

    # ------------------------------------------------------------------ background pass
    def shader_source(self) -> str:
        return SKY_SHADER

    def apply_uniforms(self, device, program) -> None:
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
        device.set_uniform(
            program, "u_SkyNightZenithColor", tuple(float(v) for v in sky.night_zenith_color)
        )
        device.set_uniform(
            program, "u_SkyNightHorizonColor", tuple(float(v) for v in sky.night_horizon_color)
        )
        device.set_uniform(program, "u_SkyStarIntensity", float(sky.star_intensity))
        device.set_uniform(program, "u_SkyStarDensity", float(sky.star_density))
        moon = np.asarray(sky.moon_direction, dtype=np.float32)
        moon_length = float(np.linalg.norm(moon))
        if moon_length < 1e-6:
            moon = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        else:
            moon = moon / moon_length
        device.set_uniform(program, "u_SkyMoonDirection", tuple(float(v) for v in moon))
        device.set_uniform(program, "u_SkyMoonColor", tuple(float(v) for v in sky.moon_color))
        device.set_uniform(program, "u_SkyMoonIntensity", float(sky.moon_intensity))
        device.set_uniform(program, "u_SkyMoonDiscIntensity", float(sky.moon_disc_intensity))
        device.set_uniform(program, "u_SkyMoonDiscCos", float(sky.moon_disc_cos))
        device.set_uniform(program, "u_SkyMoonHaloIntensity", float(sky.moon_halo_intensity))
        device.set_uniform(program, "u_SkyMoonHaloPower", float(sky.moon_halo_power))
        device.set_uniform(program, "u_SkyMoonPhase", float(sky.moon_phase))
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

    # ------------------------------------------------------------------ cloud layers
    def _legacy_cloud_layer(self) -> dict[str, Any]:
        s = self.settings
        return {
            "layer_id": "clouds",
            "enabled": True,
            "pattern": str(s.cloud_pattern),
            "coverage_percent": float(s.cloud_coverage_percent),
            "thickness_percent": float(s.cloud_thickness_percent),
            "altitude_min": float(s.cloud_altitude_min),
            "altitude_max": float(s.cloud_altitude_max),
            "density": float(s.cloud_density),
            "noise_scale": float(s.cloud_noise_scale),
            "contrast": float(s.cloud_contrast),
            "noise_octaves": int(s.cloud_noise_octaves),
            "warp_strength": float(s.cloud_warp_strength),
            "detail_strength": float(s.cloud_detail_strength),
            "erosion_strength": float(s.cloud_erosion_strength),
            "vertical_bias": float(s.cloud_vertical_bias),
            "vertical_softness": float(s.cloud_vertical_softness),
            "ambient_multiplier": float(s.cloud_ambient_multiplier),
            "lighting_scale": float(s.cloud_lighting_scale),
            "shadows_enabled": bool(s.cloud_shadows_enabled),
            "shadow_strength": float(s.cloud_shadow_strength),
            "wind_direction": tuple(float(v) for v in s.cloud_wind_direction_3d),
            "wind_speed": float(s.cloud_wind_speed),
            "scattering_color": tuple(float(v) for v in s.cloud_scattering_color),
            "absorption_color": tuple(float(v) for v in s.cloud_absorption_color),
            "anisotropy": float(s.cloud_anisotropy),
            "steps": int(s.cloud_steps),
            "view_distance": float(s.cloud_view_distance),
        }

    @staticmethod
    def _cloud_noise_style(layer: dict[str, Any]) -> int:
        pattern = str(layer.get("pattern", "cumulus")).lower()
        return {"cumulus": 0, "stratus": 1, "cirrus": 2, "storm": 3}.get(
            pattern, int(layer.get("noise_style", 0))
        )

    def _make_cloud_source(self, index: int, layer: dict[str, Any]) -> CloudSource:
        return CloudSource(
            source_id=f"atmosphere_cloud_{index}_{layer.get('layer_id', 'clouds')}",
            enabled=bool(layer.get("enabled", True)),
            density=float(layer.get("density", 0.055)),
            altitude_min=float(layer.get("altitude_min", 15.0)),
            altitude_max=float(layer.get("altitude_max", 45.0)),
            coverage_percent=float(layer.get("coverage_percent", 35.0)),
            thickness_percent=float(layer.get("thickness_percent", 50.0)),
            noise_scale=float(layer.get("noise_scale", 0.02)),
            contrast=float(layer.get("contrast", 3.0)),
            noise_octaves=int(layer.get("noise_octaves", 4)),
            warp_strength=float(layer.get("warp_strength", 0.55)),
            detail_strength=float(layer.get("detail_strength", 0.1)),
            erosion_strength=float(layer.get("erosion_strength", 0.06)),
            vertical_bias=float(layer.get("vertical_bias", 0.0)),
            vertical_softness=float(layer.get("vertical_softness", 0.3)),
            noise_style=self._cloud_noise_style(layer),
            ambient_multiplier=float(layer.get("ambient_multiplier", 1.0)),
            lighting_scale=float(layer.get("lighting_scale", 1.0)),
            shadow_strength=(
                float(layer.get("shadow_strength", 0.0))
                if bool(layer.get("shadows_enabled", True))
                else 0.0
            ),
            wind_direction=tuple(float(v) for v in layer.get("wind_direction", (1.0, 0.0, 0.35))),
            wind_speed=float(layer.get("wind_speed", 1.5)),
            steps=max(1, int(layer.get("steps", 56))),
            view_distance=float(layer.get("view_distance", 420.0)),
            material=VolumeMaterial(
                density_multiplier=1.0,
                scattering_color=tuple(float(v) for v in layer.get("scattering_color", (0.92, 0.95, 1.0))),
                absorption_color=tuple(float(v) for v in layer.get("absorption_color", (0.0, 0.0, 0.0))),
                anisotropy=float(layer.get("anisotropy", 0.35)),
            ),
        )

    def _update_cloud_source(self, source: CloudSource, layer: dict[str, Any]) -> None:
        source.enabled = bool(layer.get("enabled", True))
        source.density = float(layer.get("density", 0.055))
        source.altitude_min = float(layer.get("altitude_min", 15.0))
        source.altitude_max = float(layer.get("altitude_max", 45.0))
        source.bounds = (-1e4, source.altitude_min, -1e4, 1e4, source.altitude_max, 1e4)
        source.coverage_percent = float(layer.get("coverage_percent", 35.0))
        source.thickness_percent = float(layer.get("thickness_percent", 50.0))
        source.noise_scale = float(layer.get("noise_scale", 0.02))
        source.contrast = float(layer.get("contrast", 3.0))
        source.noise_octaves = int(layer.get("noise_octaves", 4))
        source.warp_strength = float(layer.get("warp_strength", 0.55))
        source.detail_strength = float(layer.get("detail_strength", 0.1))
        source.erosion_strength = float(layer.get("erosion_strength", 0.06))
        source.vertical_bias = float(layer.get("vertical_bias", 0.0))
        source.vertical_softness = float(layer.get("vertical_softness", 0.3))
        source.noise_style = self._cloud_noise_style(layer)
        source.ambient_multiplier = float(layer.get("ambient_multiplier", 1.0))
        source.lighting_scale = float(layer.get("lighting_scale", 1.0))
        source.shadow_strength = (
            float(layer.get("shadow_strength", 0.0))
            if bool(layer.get("shadows_enabled", True))
            else 0.0
        )
        source.wind_direction = tuple(float(v) for v in layer.get("wind_direction", (1.0, 0.0, 0.35)))
        source.wind_speed = float(layer.get("wind_speed", 1.5))
        source.steps = max(1, int(layer.get("steps", 56)))
        source.view_distance = float(layer.get("view_distance", 420.0))
        source.material.scattering_color = tuple(
            float(v) for v in layer.get("scattering_color", (0.92, 0.95, 1.0))
        )
        source.material.absorption_color = tuple(
            float(v) for v in layer.get("absorption_color", (0.0, 0.0, 0.0))
        )
        source.material.anisotropy = float(layer.get("anisotropy", 0.35))

    def _apply_cloud_layers(self, layers: list[dict[str, Any]]) -> None:
        self._cloud_layers = [dict(layer) for layer in layers] or [self._legacy_cloud_layer()]
        renderer = self.renderer
        if renderer is None:
            return
        needed = len(self._cloud_layers)
        if len(self.cloud_sources) != needed:
            previous_offsets = [
                float(getattr(source, "animated_offset", 0.0))
                for source in self.cloud_sources
            ]
            unregister = getattr(renderer, "unregister_volume_source", None)
            if callable(unregister):
                for source in self.cloud_sources:
                    try:
                        unregister(source.source_id)
                    except Exception:
                        pass
            self.cloud_sources = []
            register = getattr(renderer, "register_volume_source", None)
            for index, layer in enumerate(self._cloud_layers):
                source = self._make_cloud_source(index, layer)
                if index < len(previous_offsets):
                    source.animated_offset = previous_offsets[index]
                self.cloud_sources.append(source)
                if callable(register):
                    try:
                        register(source)
                    except Exception:
                        pass
        else:
            for source, layer in zip(self.cloud_sources, self._cloud_layers):
                self._update_cloud_source(source, layer)
        self._refresh_cloud_enabled()

    def _refresh_cloud_enabled(self) -> None:
        allowed = bool(self.settings.clouds_enabled and self.sky.enabled)
        for source, layer in zip(self.cloud_sources, self._cloud_layers):
            source.enabled = allowed and bool(layer.get("enabled", True))
        if self.fog_source is not None:
            self._sync_fog_source()

    def _sync_fog_source(self) -> None:
        source = self.fog_source
        if source is None:
            return
        f = self.fog
        source.density = float(max(0.0, f.density))
        source.base_height = float(f.base_height)
        source.falloff = float(max(0.0, f.falloff))
        source.start_distance = float(max(0.0, f.start_distance))
        source.max_distance = float(max(1.0, f.max_distance))
        source.shadow_strength = float(max(0.0, min(1.0, f.shadow_strength)))
        source.scattering_color = tuple(float(v) for v in f.scattering_color)
        source.anisotropy = float(max(-0.9, min(0.9, f.anisotropy)))
        source.sun_scatter = float(max(0.0, f.sun_scatter))
        source.ambient_multiplier = float(max(0.0, f.ambient_multiplier))
        source.noise_strength = float(max(0.0, min(1.0, f.noise_strength)))
        source.noise_scale = float(max(0.001, f.noise_scale))
        source.wind_speed = float(max(0.0, f.wind_speed))
        source.wind_direction = self._wind_vector(f.wind_direction_degrees)
        source.steps = max(1, int(f.steps))
        source.enabled = bool(
            f.enabled and self.sky.enabled and source.density > 0.0
        )
        source.material.scattering_color = source.scattering_color
        source.material.anisotropy = source.anisotropy

    def bind_renderer(self, renderer):
        self.renderer = renderer
        set_background = getattr(renderer, "set_background_pass", None)
        if callable(set_background):
            set_background(self)
        else:
            renderer.sky_settings = self.sky
        if (
            self.settings.drive_sun_light or self.settings.drive_moon_light
        ) and self.sun_light is None:
            self.sun_light = RenderLight(kind="directional")
            renderer.register_scene_light(self.sun_light)
        if self.fog_source is None:
            register_source = getattr(renderer, "register_volume_source", None)
            if callable(register_source):
                try:
                    self.fog_source = FogSource(source_id="atmosphere_fog")
                    register_source(self.fog_source)
                except Exception:
                    self.fog_source = None
        self._apply_cloud_layers(self._cloud_layers)
        self.sync()
        return renderer

    # ------------------------------------------------------------------ cloud settings API
    @property
    def cloud_pattern(self) -> str:
        if self._cloud_layers:
            return str(self._cloud_layers[0].get("pattern", "cumulus"))
        return str(self.settings.cloud_pattern)

    @property
    def cloud_coverage_percent(self) -> float:
        if self._cloud_layers:
            return float(self._cloud_layers[0].get("coverage_percent", 35.0))
        return float(self.settings.cloud_coverage_percent)

    @property
    def cloud_thickness_percent(self) -> float:
        if self._cloud_layers:
            return float(self._cloud_layers[0].get("thickness_percent", 50.0))
        return float(self.settings.cloud_thickness_percent)

    @property
    def cloud_steps(self) -> int:
        if self._cloud_layers:
            return int(self._cloud_layers[0].get("steps", 56))
        return int(self.settings.cloud_steps)

    @property
    def cloud_view_distance(self) -> float:
        if self._cloud_layers:
            return float(self._cloud_layers[0].get("view_distance", 420.0))
        return float(self.settings.cloud_view_distance)

    @property
    def cloud_shadows_enabled(self) -> bool:
        if self._cloud_layers:
            return bool(
                self._cloud_layers[0].get(
                    "shadows_enabled", self.settings.cloud_shadows_enabled
                )
            )
        return bool(self.settings.cloud_shadows_enabled)

    @property
    def cloud_shadow_strength(self) -> float:
        if self._cloud_layers:
            return float(
                self._cloud_layers[0].get(
                    "shadow_strength", self.settings.cloud_shadow_strength
                )
            )
        return float(self.settings.cloud_shadow_strength)

    @property
    def cloud_wind_speed(self) -> float:
        if self._cloud_layers:
            return float(
                self._cloud_layers[0].get(
                    "wind_speed", self.settings.cloud_wind_speed
                )
            )
        return float(self.settings.cloud_wind_speed)

    @property
    def cloud_wind_direction(self) -> float:
        """Cloud drift direction in degrees (0 = +Z, 90 = +X)."""
        if self._cloud_layers:
            vector = self._cloud_layers[0].get(
                "wind_direction", self.settings.cloud_wind_direction_3d
            )
        else:
            vector = self.settings.cloud_wind_direction_3d
        return float(math.degrees(math.atan2(float(vector[0]), float(vector[2]))) % 360.0)

    @staticmethod
    def _wind_vector(direction_degrees: float) -> tuple[float, float, float]:
        angle = math.radians(float(direction_degrees))
        return (math.sin(angle), 0.0, math.cos(angle))

    def set_cloud_settings(
        self,
        *,
        pattern: str | None = None,
        coverage_percent: float | None = None,
        thickness_percent: float | None = None,
        wind_speed: float | None = None,
        wind_direction: float | None = None,
        steps: int | None = None,
        view_distance: float | None = None,
        shadow_strength: float | None = None,
        shadows_enabled: bool | None = None,
    ) -> None:
        """Edit cloud formation parameters at runtime.

        ``wind_direction`` is in degrees where 0 blows toward +Z and 90 toward
        +X; ``wind_speed`` is in world units per second.
        """
        if pattern is not None:
            self.settings.cloud_pattern = str(pattern)
        if coverage_percent is not None:
            self.settings.cloud_coverage_percent = float(
                max(0.0, min(100.0, coverage_percent))
            )
        if thickness_percent is not None:
            self.settings.cloud_thickness_percent = float(
                max(0.0, min(100.0, thickness_percent))
            )
        if wind_speed is not None:
            self.settings.cloud_wind_speed = float(max(0.0, wind_speed))
        if wind_direction is not None:
            self.settings.cloud_wind_direction_3d = self._wind_vector(wind_direction)
        if steps is not None:
            self.settings.cloud_steps = int(max(1, steps))
        if view_distance is not None:
            self.settings.cloud_view_distance = float(max(1.0, view_distance))
        if shadow_strength is not None:
            self.settings.cloud_shadow_strength = float(
                max(0.0, min(1.0, shadow_strength))
            )
        if shadows_enabled is not None:
            self.settings.cloud_shadows_enabled = bool(shadows_enabled)
        for layer in self._cloud_layers:
            if pattern is not None:
                layer["pattern"] = str(pattern)
            if coverage_percent is not None:
                layer["coverage_percent"] = float(
                    max(0.0, min(100.0, coverage_percent))
                )
            if thickness_percent is not None:
                layer["thickness_percent"] = float(
                    max(0.0, min(100.0, thickness_percent))
                )
            if wind_speed is not None:
                layer["wind_speed"] = float(max(0.0, wind_speed))
            if wind_direction is not None:
                layer["wind_direction"] = self._wind_vector(wind_direction)
            if steps is not None:
                layer["steps"] = int(max(1, steps))
            if view_distance is not None:
                layer["view_distance"] = float(max(1.0, view_distance))
            if shadow_strength is not None:
                layer["shadow_strength"] = float(max(0.0, min(1.0, shadow_strength)))
            if shadows_enabled is not None:
                layer["shadows_enabled"] = bool(shadows_enabled)
        if self.renderer is not None:
            self._apply_cloud_layers(self._cloud_layers)
        self.sync()

    # ------------------------------------------------------------------ update
    def sync(self) -> None:
        direction = self.sun_direction()
        self.sky.enabled = bool(self.settings.sky_enabled)
        self.sky.sun_direction = direction
        self.sky.cloud_offset = (self._cloud_offset[0], self._cloud_offset[1])
        if self.sun_light is not None:
            light_direction, light_color, light_intensity, cast_shadow = (
                self.celestial_lighting()
            )
            self.sun_light.direction = (
                -light_direction[0],
                -light_direction[1],
                -light_direction[2],
            )
            self.sun_light.color = light_color
            self.sun_light.intensity = light_intensity
            self.sun_light.cast_shadow = cast_shadow
        if self.renderer is not None:
            set_ambient = getattr(self.renderer, "set_ambient_light", None)
            if callable(set_ambient):
                try:
                    set_ambient(self.ambient_color())
                except Exception:
                    pass
        self._refresh_cloud_enabled()

    def on_update(self, app, dt: float) -> None:
        if app is not None and bool(getattr(app, "paused", False)):
            return
        dt = max(0.0, float(dt))
        if self.settings.day_cycle_speed > 0.0 and self.time_of_day_hours is not None:
            self.set_time_of_day(
                self.time_of_day_hours + float(self.settings.day_cycle_speed) * dt
            )
        if self.settings.animate_clouds:
            wx, wy = self.settings.cloud_wind_direction
            speed = float(self.settings.cloud_speed) * dt
            self._cloud_offset[0] += float(wx) * speed
            self._cloud_offset[1] += float(wy) * speed
        for source in self.cloud_sources:
            source.animated_offset += dt
        if self.fog_source is not None and self.fog.enabled:
            self.fog_source.animated_offset += dt
        self.sync()
