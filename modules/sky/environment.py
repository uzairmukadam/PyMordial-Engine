"""Earth Sky environment provider.

Implements the Core ``EnvironmentProvider`` contract (``engine.gfx.environment``)
by owning the Earth atmosphere LUT pass, the celestial model, and the resolve
shader uniform upload. The render pipeline consumes this provider and never
reaches into the sky configuration directly.
"""

from __future__ import annotations

from typing import Any

import moderngl

from .atmosphere import EarthAtmospherePass
from .celestial import CelestialState, compute_celestial_state
from .config import EarthSkyConfig

# Earth atmosphere implementation constants (not project tunables).
_EARTH_ATMOSPHERE = {
    "planet_radius": 6360000.0,
    "atmosphere_radius": 6460000.0,
    "h_r": 8000.0,
    "h_m": 1200.0,
    "ozone_center": 25000.0,
    "ozone_width": 15000.0,
    "rayleigh_beta": (5.802e-6, 13.558e-6, 33.100e-6),
    "mie_beta": 2.2e-6,
    "mie_asymmetry": 0.80,
    "ozone_beta": (0.650e-6, 1.881e-6, 0.085e-6),
    "turbidity": 1.0,
}

# Sunset colour ramp bounds (sun elevation in sin units).
_SUNSET_RAMP_LOW = -0.05
_SUNSET_RAMP_HIGH = 0.30
_SUNSET_COLOR = (1.0, 0.60, 0.30)
_NOON_COLOR = (1.0, 0.98, 0.92)


class _AtmoParams:
    """Adapter exposing Earth constants + config values to the LUT pass."""

    __slots__ = ("_cfg", "_consts")

    def __init__(self, cfg: EarthSkyConfig) -> None:
        self._cfg = cfg
        self._consts = _EARTH_ATMOSPHERE

    def __getattr__(self, name: str) -> Any:
        if name == "ground_albedo":
            return self._cfg.ground_albedo
        return self._consts[name]


class EarthSkyEnvironment:
    """Physically based Earth sky, Sun, Moon, and directional lighting."""

    __slots__ = (
        "ctx",
        "enabled",
        "config",
        "atmosphere",
        "_params",
        "_state",
        "_prev_atmo_key",
        "_atmo_sun_tuple",
        "_atmo_moon_tuple",
    )

    def __init__(self, ctx: moderngl.Context, config: EarthSkyConfig | None = None) -> None:
        self.ctx = ctx
        self.enabled = True
        self.config = config if config is not None else EarthSkyConfig()
        self.atmosphere = EarthAtmospherePass(ctx)
        self._params = _AtmoParams(self.config)
        self._state: CelestialState = compute_celestial_state(self.config)
        self._prev_atmo_key: tuple | None = None
        self._atmo_sun_tuple: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._atmo_moon_tuple: tuple[float, float, float] = (0.0, 0.0, 0.0)

    # ---------------- Simulation ----------------

    def update(self, dt: float) -> None:
        """Advances time of day when time_scale > 0 (hours per real second)."""
        if self.config.time_scale > 0.0:
            self.config.time_of_day = (self.config.time_of_day + dt * self.config.time_scale) % 24.0
        self._state = compute_celestial_state(self.config)

    @property
    def celestial_state(self) -> CelestialState:
        return self._state

    def compute_sun_vector(self) -> tuple[float, float, float]:
        return self._state.sun_direction

    def compute_moon_vector(self) -> tuple[float, float, float]:
        return self._state.moon_direction

    @property
    def moon_phase(self) -> float:
        return self._state.moon_phase

    def compute_lighting(self) -> tuple[tuple[float, float, float], float, tuple[float, float, float], float]:
        """Returns ``(light_dir, lux, light_color, ambient_factor)`` for the Sun."""
        st = self._state
        elevation = st.sun_elevation
        ramp = max(0.0, min(1.0, (elevation - _SUNSET_RAMP_LOW) / (_SUNSET_RAMP_HIGH - _SUNSET_RAMP_LOW)))
        color = (
            _NOON_COLOR[0] * ramp + _SUNSET_COLOR[0] * (1.0 - ramp),
            _NOON_COLOR[1] * ramp + _SUNSET_COLOR[1] * (1.0 - ramp),
            _NOON_COLOR[2] * ramp + _SUNSET_COLOR[2] * (1.0 - ramp),
        )
        lux = 4.0 * max(0.05, min(1.0, elevation * 1.5)) if elevation > 0.0 else 0.0
        ambient = 0.02 + 0.03 * max(0.0, elevation)
        return (st.sun_direction, lux, color, ambient)

    # ---------------- GPU ----------------

    @property
    def sky_view_lut(self) -> moderngl.Texture:
        return self.atmosphere.sky_view_lut

    @property
    def transmittance_lut(self) -> moderngl.Texture:
        return self.atmosphere.transmittance_lut

    @property
    def multiscattering_lut(self) -> moderngl.Texture:
        return self.atmosphere.multiscattering_lut

    def render_sky(
        self,
        camera_pos: tuple[float, float, float],
        sun_dir: tuple[float, float, float],
        sun_color: tuple[float, float, float],
        sun_intensity: float,
    ) -> None:
        self.atmosphere.update(
            atmo=self._params,
            camera_pos=camera_pos,
            sun_dir=sun_dir,
            sun_color=sun_color,
            sun_intensity=sun_intensity,
        )

    def render_clouds(self, *args: Any, **kwargs: Any) -> None:
        """Clouds are deferred; this is a no-op hook for future weather modules."""
        return None

    def apply_resolve_uniforms(self, program: moderngl.Program) -> None:
        """Uploads the atmosphere uniforms the deferred resolve shader needs."""
        atmo = self._params
        key = (
            atmo.rayleigh_beta,
            atmo.mie_beta,
            atmo.mie_asymmetry,
            atmo.ozone_beta,
            atmo.turbidity,
            atmo.ground_albedo,
            self.config.exposure_compensation,
        )
        if key == self._prev_atmo_key:
            return
        self._prev_atmo_key = key

        def _set(name: str, value: Any) -> None:
            u = program.get(name, None)
            if u is not None:
                u.value = value

        self.atmosphere._set_common_uniforms(program, atmo)
        mie = float(atmo.mie_beta)
        _set("u_MieBeta", (mie, mie, mie))
        _set("u_SkyMode", 0)
        _set("u_SSunDiscSize", 0.00465)
        _set("u_SunDiscSize", 0.00465)
        _set("u_MoonDiscSize", 0.00450)
        _set("u_MoonColor", (0.70, 0.82, 1.0))
        _set("u_MoonIntensity", 0.40)
        _set("u_StarIntensity", 1.0)
        _set("u_StarDensity", 1.0)
        _set("u_SkyExposure", self.config.exposure_compensation)
        _set("u_SkySaturation", 1.0)

    def apply_sun_direction(self, program: moderngl.Program, sun_dir: tuple[float, float, float]) -> None:
        """Uploads the celestial sun + moon directions, skipping redundant writes."""
        sx, sy, sz = float(sun_dir[0]), float(sun_dir[1]), float(sun_dir[2])
        if (sx, sy, sz) != self._atmo_sun_tuple:
            self._atmo_sun_tuple = (sx, sy, sz)
            u = program.get("u_AtmosphereSunDir", None)
            if u is not None:
                u.value = self._atmo_sun_tuple
        mx, my, mz = self._state.moon_direction
        moon = (float(mx), float(my), float(mz))
        if moon != self._atmo_moon_tuple:
            self._atmo_moon_tuple = moon
            u = program.get("u_AtmosphereMoonDir", None)
            if u is not None:
                u.value = moon

    def bind_luts(self, sky_view_unit: int, transmittance_unit: int) -> None:
        self.atmosphere.sky_view_lut.use(location=sky_view_unit)
        self.atmosphere.transmittance_lut.use(location=transmittance_unit)

    def destroy(self) -> None:
        self.atmosphere.destroy()


__all__ = ["EarthSkyEnvironment"]
