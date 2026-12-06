"""Earth Sky Module configuration.

A deliberately small, Earth-specific public configuration surface. The physical
atmosphere constants (Rayleigh/Mie/ozone coefficients, planet radius, scale
heights) are implementation constants owned by the module, not project tunables.
Projects configure *observable* Earth parameters: time of day, latitude, day of
year, orientation, and time scale.
"""

from __future__ import annotations

import math


class EarthSkyConfig:
    """Project-facing Earth sky configuration.

    Attributes:
        time_of_day: Local solar time in hours [0, 24). 12.0 = solar noon.
        latitude_degrees: Observer latitude in degrees [-90, 90].
        day_of_year: Day of year [1, 366] used to derive solar declination.
        north_direction: World-space direction of celestial north (normalized).
        time_scale: Hours of simulated time per real second. 0.0 = static sky.
        ground_albedo: Diffuse ground reflectance used by the atmosphere model.
        exposure_compensation: Linear multiplier on sky radiance (grading).
    """

    __slots__ = (
        "time_of_day",
        "latitude_degrees",
        "day_of_year",
        "north_direction",
        "time_scale",
        "ground_albedo",
        "exposure_compensation",
    )

    def __init__(
        self,
        time_of_day: float = 12.0,
        latitude_degrees: float = 35.0,
        day_of_year: int = 172,
        north_direction: tuple[float, float, float] = (0.0, 0.0, -1.0),
        time_scale: float = 0.0,
        ground_albedo: float = 0.15,
        exposure_compensation: float = 1.0,
    ) -> None:
        self.time_of_day = float(time_of_day) % 24.0
        self.latitude_degrees = max(-90.0, min(90.0, float(latitude_degrees)))
        self.day_of_year = max(1, min(366, int(day_of_year)))
        self.north_direction = _normalize3(north_direction)
        self.time_scale = float(time_scale)
        self.ground_albedo = max(0.0, min(1.0, float(ground_albedo)))
        self.exposure_compensation = float(exposure_compensation)

    @property
    def solar_declination_degrees(self) -> float:
        """Approximate solar declination from day of year (Earth axial tilt 23.44 deg)."""
        # Standard approximation: declination = -23.44 * cos(360/365 * (N + 10))
        return -23.44 * math.cos(math.radians((360.0 / 365.0) * (self.day_of_year + 10)))


def _normalize3(v: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    n = math.sqrt(x * x + y * y + z * z)
    if n <= 1e-8:
        return (0.0, 0.0, -1.0)
    return (x / n, y / n, z / n)


__all__ = ["EarthSkyConfig"]
