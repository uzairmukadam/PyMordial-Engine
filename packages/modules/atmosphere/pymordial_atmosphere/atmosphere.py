"""Atmosphere module: physical sky, volumetric clouds and weather."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from engine import Module, build_manifest
from engine.graphics.renderer import RenderLight
from engine.graphics.renderer.volumetrics import CloudSource, VolumeMaterial

from pymordial_atmosphere.sky import SKY_SHADER, SkySettings
from pymordial_atmosphere.weather import WEATHER_PRESETS, WEATHER_PRESETS_BY_NAME, WeatherPreset


@dataclass(slots=True)
class AtmosphereSettings:
    """Sun, sky, lighting and cloud policy for the Atmosphere module."""

    sun_elevation: float = 35.0
    sun_azimuth: float = 35.0
    drive_sun_light: bool = True
    sun_light_color: tuple[float, float, float] = (1.0, 0.95, 0.85)
    sun_light_intensity: float = 3.0
    sun_light_cast_shadow: bool = True
    physical_lighting: bool = True
    ambient_intensity: float = 0.34
    sky_enabled: bool = True
    animate_clouds: bool = True
    cloud_speed: float = 0.012
    cloud_wind_direction: tuple[float, float] = (1.0, 0.35)
    clouds_enabled: bool = True
    cloud_pattern: str = "cumulus"
    cloud_coverage_percent: float = 35.0
    cloud_thickness_percent: float = 50.0
    cloud_altitude_min: float = 15.0
    cloud_altitude_max: float = 45.0
    cloud_coverage: float = 0.58
    cloud_density_threshold: float = 0.5
    cloud_density: float = 0.055
    cloud_noise_scale: float = 0.02
    cloud_contrast: float = 3.0
    cloud_noise_octaves: int = 4
    cloud_warp_strength: float = 0.55
    cloud_detail_strength: float = 0.1
    cloud_erosion_strength: float = 0.06
    cloud_vertical_bias: float = 0.0
    cloud_vertical_softness: float = 0.3
    cloud_noise_style: int = 0
    cloud_ambient_multiplier: float = 1.0
    cloud_wind_direction_3d: tuple[float, float, float] = (1.0, 0.0, 0.35)
    cloud_wind_speed: float = 1.5
    cloud_scattering_color: tuple[float, float, float] = (0.92, 0.95, 1.0)
    cloud_absorption_color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    cloud_anisotropy: float = 0.35
    cloud_quality: str = "medium"
    sky: SkySettings | None = None


class AtmosphereModule(Module):
    MODULE_MANIFEST = build_manifest(
        "pymordial.atmosphere",
        entry="pymordial_atmosphere.atmosphere:AtmosphereModule",
        description="Physical sky, volumetric weather and atmosphere lighting",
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
        self.cloud_sources: list[CloudSource] = []
        self._cloud_layers: list[dict[str, Any]] = [self._legacy_cloud_layer()]
        self._weather_transition: dict[str, Any] | None = None
        self.weather_name: str | None = None
        self._cloud_offset: list[float] = [
            float(self.sky.cloud_offset[0]),
            float(self.sky.cloud_offset[1]),
        ]

    # ------------------------------------------------------------------ sun
    def sun_direction(self) -> tuple[float, float, float]:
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

    def ambient_color(self) -> tuple[float, float, float]:
        direction = np.asarray(self.sun_direction(), dtype=np.float64)
        elevation = max(float(direction[1]), 0.0)
        day_factor = max(0.0, min(1.0, elevation * 2.2))
        zenith = np.asarray(self.sky.zenith_color, dtype=np.float64)
        horizon = np.asarray(self.sky.horizon_color, dtype=np.float64)
        base = zenith * 0.45 + horizon * 0.55
        color = np.clip(
            base * day_factor * float(self.settings.ambient_intensity), 0.0, 1.0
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
            "coverage": float(s.cloud_coverage),
            "density_threshold": float(s.cloud_density_threshold),
            "density": float(s.cloud_density),
            "noise_scale": float(s.cloud_noise_scale),
            "contrast": float(s.cloud_contrast),
            "noise_octaves": int(s.cloud_noise_octaves),
            "warp_strength": float(s.cloud_warp_strength),
            "detail_strength": float(s.cloud_detail_strength),
            "erosion_strength": float(s.cloud_erosion_strength),
            "vertical_bias": float(s.cloud_vertical_bias),
            "vertical_softness": float(s.cloud_vertical_softness),
            "noise_style": int(s.cloud_noise_style),
            "ambient_multiplier": float(s.cloud_ambient_multiplier),
            "wind_direction": tuple(float(v) for v in s.cloud_wind_direction_3d),
            "wind_speed": float(s.cloud_wind_speed),
            "scattering_color": tuple(float(v) for v in s.cloud_scattering_color),
            "absorption_color": tuple(float(v) for v in s.cloud_absorption_color),
            "anisotropy": float(s.cloud_anisotropy),
            "quality": str(s.cloud_quality),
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
            coverage=float(layer.get("coverage", 0.58)),
            density_threshold=float(layer.get("density_threshold", 0.5)),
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
            wind_direction=tuple(float(v) for v in layer.get("wind_direction", (1.0, 0.0, 0.35))),
            wind_speed=float(layer.get("wind_speed", 1.5)),
            quality=str(layer.get("quality", "medium")),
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
        source.coverage = float(layer.get("coverage", 0.58))
        source.density_threshold = float(layer.get("density_threshold", 0.5))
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
        source.wind_direction = tuple(float(v) for v in layer.get("wind_direction", (1.0, 0.0, 0.35)))
        source.wind_speed = float(layer.get("wind_speed", 1.5))
        source.quality = str(layer.get("quality", "medium"))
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

    def bind_renderer(self, renderer):
        self.renderer = renderer
        set_background = getattr(renderer, "set_background_pass", None)
        if callable(set_background):
            set_background(self)
        else:
            renderer.sky_settings = self.sky
        if self.settings.drive_sun_light and self.sun_light is None:
            self.sun_light = RenderLight(kind="directional")
            renderer.register_scene_light(self.sun_light)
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

    def set_cloud_settings(
        self,
        *,
        pattern: str | None = None,
        coverage_percent: float | None = None,
        thickness_percent: float | None = None,
    ) -> None:
        """Edit cloud formation parameters at runtime."""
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
        for layer in self._cloud_layers:
            if pattern is not None:
                layer["pattern"] = str(pattern)
                layer["noise_style"] = self._cloud_noise_style(layer)
            if coverage_percent is not None:
                layer["coverage_percent"] = float(
                    max(0.0, min(100.0, coverage_percent))
                )
            if thickness_percent is not None:
                layer["thickness_percent"] = float(
                    max(0.0, min(100.0, thickness_percent))
                )
        if self.renderer is not None:
            self._apply_cloud_layers(self._cloud_layers)
        self.sync()

    # ------------------------------------------------------------------ weather
    @staticmethod
    def weather_names() -> tuple[str, ...]:
        return tuple(preset.name for preset in WEATHER_PRESETS)

    def _preset_state(self, preset: WeatherPreset) -> dict[str, Any]:
        return {
            "sky": dict(preset.sky),
            "sun_elevation": preset.sun_elevation,
            "sun_azimuth": preset.sun_azimuth,
            "ambient_intensity": preset.ambient_intensity,
            "sun_light_intensity": preset.sun_light_intensity,
            "clouds": [layer.as_dict() for layer in preset.clouds]
            or [self._legacy_cloud_layer()],
        }

    def _current_state_for_transition(self, target: dict[str, Any]) -> dict[str, Any]:
        state = {"sky": {}, "clouds": []}
        for key in target.get("sky", {}):
            state["sky"][key] = getattr(self.sky, key, target["sky"][key])
        state["sun_elevation"] = float(self.settings.sun_elevation)
        state["sun_azimuth"] = float(self.settings.sun_azimuth)
        state["ambient_intensity"] = float(self.settings.ambient_intensity)
        state["sun_light_intensity"] = float(self.settings.sun_light_intensity)
        target_layers = target.get("clouds", [])
        if len(self._cloud_layers) == len(target_layers):
            state["clouds"] = [dict(layer) for layer in self._cloud_layers]
        else:
            state["clouds"] = [dict(layer) for layer in target_layers]
        return state

    def _apply_weather_state(self, state: dict[str, Any]) -> None:
        for key, value in (state.get("sky") or {}).items():
            if hasattr(self.sky, key):
                setattr(self.sky, key, value)
        if state.get("sun_elevation") is not None:
            self.settings.sun_elevation = float(state["sun_elevation"])
        if state.get("sun_azimuth") is not None:
            self.settings.sun_azimuth = float(state["sun_azimuth"])
        if state.get("ambient_intensity") is not None:
            self.settings.ambient_intensity = float(state["ambient_intensity"])
        if state.get("sun_light_intensity") is not None:
            self.settings.sun_light_intensity = float(state["sun_light_intensity"])
        clouds = state.get("clouds")
        if clouds:
            self._apply_cloud_layers([dict(layer) for layer in clouds])
        self.sync()

    @classmethod
    def _blend(cls, a: Any, b: Any, t: float) -> Any:
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return float(a) + (float(b) - float(a)) * t
        if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)) and len(a) == len(b):
            return type(a)(cls._blend(x, y, t) for x, y in zip(a, b))
        if isinstance(a, dict) and isinstance(b, dict):
            keys = set(a) | set(b)
            return {k: cls._blend(a.get(k), b.get(k), t) for k in keys}
        return a if t < 0.5 else b

    def set_weather(self, name: str, duration: float = 0.0) -> None:
        preset = WEATHER_PRESETS_BY_NAME.get(str(name))
        if preset is None:
            raise KeyError(f"Unknown weather preset '{name}'")
        self.weather_name = preset.name
        target = self._preset_state(preset)
        if duration <= 0.0:
            self._weather_transition = None
            self._apply_weather_state(target)
            return
        self._weather_transition = {
            "from": self._current_state_for_transition(target),
            "to": target,
            "elapsed": 0.0,
            "duration": float(duration),
        }

    def transition_to_weather(self, name: str, duration: float = 1.5) -> None:
        self.set_weather(name, duration=duration)

    # ------------------------------------------------------------------ update
    def sync(self) -> None:
        direction = self.sun_direction()
        self.sky.enabled = bool(self.settings.sky_enabled)
        self.sky.sun_direction = direction
        self.sky.cloud_offset = (self._cloud_offset[0], self._cloud_offset[1])
        sun_color, sun_intensity = self.sun_lighting()
        if self.sun_light is not None:
            self.sun_light.direction = (
                -direction[0],
                -direction[1],
                -direction[2],
            )
            self.sun_light.color = sun_color
            self.sun_light.intensity = (
                sun_intensity if self.settings.drive_sun_light else 0.0
            )
            self.sun_light.cast_shadow = bool(self.settings.sun_light_cast_shadow)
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
        if self._weather_transition is not None:
            tr = self._weather_transition
            tr["elapsed"] = float(tr["elapsed"]) + dt
            duration = max(float(tr["duration"]), 0.001)
            t = min(1.0, float(tr["elapsed"]) / duration)
            blended = self._blend(tr["from"], tr["to"], t)
            self._apply_weather_state(blended)
            if t >= 1.0:
                self._apply_weather_state(tr["to"])
                self._weather_transition = None
        if self.settings.animate_clouds:
            wx, wy = self.settings.cloud_wind_direction
            speed = float(self.settings.cloud_speed) * dt
            self._cloud_offset[0] += float(wx) * speed
            self._cloud_offset[1] += float(wy) * speed
        for source in self.cloud_sources:
            source.animated_offset += dt
        self.sync()
