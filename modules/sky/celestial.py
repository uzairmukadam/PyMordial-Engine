"""Earth celestial model: Sun and Moon directions from Earth parameters.

Pure CPU math with no GPU dependency, so it is unit-testable headlessly. The
model derives a single authoritative celestial state from the Earth-oriented
configuration (time of day, latitude, day of year, north direction). The Sun and
Moon trace celestial arcs; the Moon uses its own orbital plane so it is not
forced to remain exactly antipodal to the Sun.
"""

from __future__ import annotations

import math

from .config import EarthSkyConfig

# Lunar orbital plane inclination relative to the ecliptic (~5.14 deg) plus the
# nodal regression is not modelled; a fixed offset gives a plausible independent
# arc without a full ephemeris.
_MOON_DECLINATION_OFFSET_DEG = 5.14
# The Moon lags the Sun by roughly half a day per synodic month; a fixed offset
# keeps it on its own rise/set cycle rather than locked antipodal.
_MOON_HOUR_OFFSET = 12.0


def hour_angle_for(time_of_day: float) -> float:
    """Solar hour angle in radians: 12:00 = 0, 06:00 = -pi/2, 18:00 = +pi/2."""
    return ((time_of_day - 12.0) / 12.0) * math.pi


def _sky_vector(
    hour_angle: float,
    lat_rad: float,
    decl_rad: float,
    north_rad: float,
) -> tuple[float, float, float]:
    """Unit vector pointing from the observer toward a body (world space).

    Uses East-North-Up geometry. ``north_rad`` rotates the compass frame so the
    world's celestial north can be oriented arbitrarily.
    """
    cos_decl = math.cos(decl_rad)
    sin_decl = math.sin(decl_rad)
    cos_lat = math.cos(lat_rad)
    sin_lat = math.sin(lat_rad)
    cos_hour = math.cos(hour_angle)

    x_east = -cos_decl * math.sin(hour_angle)
    y_north = sin_decl * cos_lat - cos_decl * sin_lat * cos_hour
    z_up = sin_decl * sin_lat + cos_decl * cos_lat * cos_hour

    elevation = math.asin(max(-1.0, min(1.0, z_up)))
    total_az = math.atan2(x_east, y_north) + north_rad

    cos_elevation = math.cos(elevation)
    return (
        cos_elevation * math.sin(total_az),
        math.sin(elevation),
        cos_elevation * math.cos(total_az),
    )


class CelestialState:
    """Authoritative Earth celestial state derived from an ``EarthSkyConfig``."""

    __slots__ = (
        "sun_direction",
        "sun_elevation",
        "sun_azimuth",
        "moon_direction",
        "moon_elevation",
        "moon_phase",
        "above_horizon",
    )

    def __init__(self) -> None:
        self.sun_direction: tuple[float, float, float] = (0.0, -1.0, 0.0)
        self.sun_elevation: float = -1.0
        self.sun_azimuth: float = 0.0
        self.moon_direction: tuple[float, float, float] = (0.0, 1.0, 0.0)
        self.moon_elevation: float = 1.0
        self.moon_phase: float = 1.0
        self.above_horizon: bool = False


def compute_celestial_state(config: EarthSkyConfig) -> CelestialState:
    """Derives the Sun/Moon celestial state from Earth parameters."""
    state = CelestialState()

    lat_rad = math.radians(config.latitude_degrees)
    decl_rad = math.radians(config.solar_declination_degrees)

    # North direction -> compass rotation. north_direction is a world vector; its
    # horizontal heading defines where compass north points.
    nx, _ny, nz = config.north_direction
    north_rad = math.atan2(nx, nz)

    sun_sky = _sky_vector(hour_angle_for(config.time_of_day), lat_rad, decl_rad, north_rad)
    moon_sky = _sky_vector(
        hour_angle_for(config.time_of_day + _MOON_HOUR_OFFSET),
        lat_rad,
        decl_rad + math.radians(_MOON_DECLINATION_OFFSET_DEG),
        north_rad,
    )

    # Light directions point from the body into the scene (downward when overhead).
    state.sun_direction = (-sun_sky[0], -sun_sky[1], -sun_sky[2])
    state.moon_direction = (-moon_sky[0], -moon_sky[1], -moon_sky[2])

    state.sun_elevation = sun_sky[1]
    state.moon_elevation = moon_sky[1]
    state.sun_azimuth = math.atan2(sun_sky[0], sun_sky[2])

    # Phase from the sun-moon angular separation: 0 at conjunction (new moon),
    # 1 at opposition (full moon).
    separation = math.acos(
        max(-1.0, min(1.0, sun_sky[0] * moon_sky[0] + sun_sky[1] * moon_sky[1] + sun_sky[2] * moon_sky[2]))
    )
    state.moon_phase = 0.5 * (1.0 - math.cos(separation))
    state.above_horizon = state.sun_elevation > 0.0

    return state


__all__ = ["CelestialState", "compute_celestial_state", "hour_angle_for"]
