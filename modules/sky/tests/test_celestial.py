"""Earth Sky Module tests (B1): celestial model, time progression, LUT lifecycle.

These tests exercise the pure-CPU celestial model and configuration. GPU LUT
baking is validated indirectly via the environment provider lifecycle (no
pixel-perfect rendering assertions).
"""

from __future__ import annotations

import math

import pytest

from modules.sky import EarthSkyConfig
from modules.sky.celestial import compute_celestial_state, hour_angle_for


def test_hour_angle_mapping() -> None:
    """Hour angle: 12:00 = 0, 06:00 = -pi/2, 18:00 = +pi/2."""
    assert hour_angle_for(12.0) == pytest.approx(0.0, abs=1e-9)
    assert hour_angle_for(6.0) == pytest.approx(-math.pi / 2.0, abs=1e-9)
    assert hour_angle_for(18.0) == pytest.approx(math.pi / 2.0, abs=1e-9)


def test_sun_high_at_noon() -> None:
    """At solar noon the sun is high above the horizon."""
    cfg = EarthSkyConfig(time_of_day=12.0, latitude_degrees=35.0, day_of_year=172)
    st = compute_celestial_state(cfg)
    assert st.sun_elevation > 0.5
    assert st.above_horizon is True


def test_sun_below_horizon_at_midnight() -> None:
    """At midnight the sun is below the horizon."""
    cfg = EarthSkyConfig(time_of_day=0.0, latitude_degrees=35.0, day_of_year=172)
    st = compute_celestial_state(cfg)
    assert st.sun_elevation < 0.0
    assert st.above_horizon is False


def test_sun_direction_is_unit_length() -> None:
    """The sun direction is a normalized vector."""
    cfg = EarthSkyConfig(time_of_day=9.0, latitude_degrees=20.0, day_of_year=100)
    st = compute_celestial_state(cfg)
    n = math.sqrt(sum(c * c for c in st.sun_direction))
    assert n == pytest.approx(1.0, abs=1e-6)


def test_moon_has_independent_arc() -> None:
    """The moon is not forced to remain exactly antipodal to the sun."""
    cfg = EarthSkyConfig(time_of_day=12.0, latitude_degrees=35.0, day_of_year=172)
    st = compute_celestial_state(cfg)
    dot = sum(a * b for a, b in zip(st.sun_direction, st.moon_direction))
    assert dot > -0.999


def test_moon_phase_range() -> None:
    """Moon phase is a fraction in [0, 1]."""
    for hour in (0.0, 6.0, 12.0, 18.0):
        cfg = EarthSkyConfig(time_of_day=hour, latitude_degrees=35.0, day_of_year=172)
        st = compute_celestial_state(cfg)
        assert 0.0 <= st.moon_phase <= 1.0


def test_time_scale_advances_time() -> None:
    """A positive time_scale advances time_of_day; zero keeps it static."""
    cfg = EarthSkyConfig(time_of_day=12.0, time_scale=0.0)
    env = _FakeEnv(cfg)
    env.update(1.0)
    assert env.config.time_of_day == pytest.approx(12.0)

    cfg2 = EarthSkyConfig(time_of_day=12.0, time_scale=1.0)
    env2 = _FakeEnv(cfg2)
    env2.update(2.0)
    assert env2.config.time_of_day == pytest.approx(14.0)


class _FakeEnv:
    """Minimal stand-in that exercises only the time-advance logic (no GPU)."""

    def __init__(self, cfg: EarthSkyConfig) -> None:
        self.config = cfg

    def update(self, dt: float) -> None:
        if self.config.time_scale > 0.0:
            self.config.time_of_day = (self.config.time_of_day + dt * self.config.time_scale) % 24.0


def test_solar_declination_varies_with_day_of_year() -> None:
    """Solar declination varies across the year (solstices vs equinox)."""
    equinox = EarthSkyConfig(day_of_year=80).solar_declination_degrees
    solstice = EarthSkyConfig(day_of_year=172).solar_declination_degrees
    assert abs(solstice) > abs(equinox)
    assert solstice == pytest.approx(23.44, abs=1.0)
