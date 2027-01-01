"""Tests for the first-party Atmosphere module."""

import math

from pymordial_atmosphere import AtmosphereModule, AtmosphereSettings


class _FakeRenderer:
    def __init__(self):
        self.background_pass = None
        self.ambient_color = None
        self.lights = []

    def set_background_pass(self, background_pass):
        self.background_pass = background_pass

    def set_ambient_light(self, color):
        self.ambient_color = tuple(color)

    def register_scene_light(self, light):
        self.lights.append(light)


def test_sun_direction_from_elevation_and_azimuth():
    module = AtmosphereModule(
        AtmosphereSettings(sun_elevation=90.0, sun_azimuth=0.0)
    )
    d = module.sun_direction()
    assert math.isclose(d[0], 0.0, abs_tol=1e-6)
    assert math.isclose(d[1], 1.0, abs_tol=1e-6)
    assert math.isclose(d[2], 0.0, abs_tol=1e-6)

    module.set_sun(elevation=0.0, azimuth=0.0)
    d = module.sun_direction()
    assert math.isclose(d[0], 0.0, abs_tol=1e-6)
    assert math.isclose(d[1], 0.0, abs_tol=1e-6)
    assert math.isclose(d[2], -1.0, abs_tol=1e-6)

    module.set_sun(azimuth=90.0)
    d = module.sun_direction()
    assert math.isclose(d[0], 1.0, abs_tol=1e-6)
    assert math.isclose(d[2], 0.0, abs_tol=1e-6)


def test_bind_renderer_installs_sky_and_directional_sun_light():
    module = AtmosphereModule(
        AtmosphereSettings(
            sun_elevation=30.0,
            sun_azimuth=45.0,
            drive_sun_light=True,
            sun_light_intensity=2.5,
            sun_light_color=(1.0, 0.9, 0.8),
            physical_lighting=False,
        )
    )
    renderer = _FakeRenderer()
    module.bind_renderer(renderer)
    try:
        assert renderer.background_pass is module
        assert module.sky.enabled is True
        assert len(renderer.lights) == 1
        light = renderer.lights[0]
        assert light.kind == "directional"
        direction = module.sun_direction()
        assert light.direction == (-direction[0], -direction[1], -direction[2])
        assert light.intensity == 2.5
        assert light.color == (1.0, 0.9, 0.8)
        assert light.cast_shadow is True
        assert module.sky.sun_direction == direction

        module.settings.drive_sun_light = False
        module.sync()
        assert light.intensity == 0.0
    finally:
        # Light reference is owned by the module only; no cleanup needed.
        pass


def test_physical_lighting_derives_sun_and_ambient_from_sky():
    low = AtmosphereModule(
        AtmosphereSettings(
            sun_elevation=15.0,
            sun_azimuth=0.0,
            physical_lighting=True,
        )
    )
    renderer = _FakeRenderer()
    low.bind_renderer(renderer)
    light = renderer.lights[0]
    assert 0.0 < light.intensity < 3.0
    assert all(0.0 <= c <= 1.0 for c in light.color)
    assert renderer.ambient_color is not None
    assert any(c > 0.0 for c in renderer.ambient_color)

    high = AtmosphereModule(
        AtmosphereSettings(
            sun_elevation=90.0,
            sun_azimuth=0.0,
            physical_lighting=True,
        )
    )
    high.bind_renderer(_FakeRenderer())
    high_color, high_intensity = high.sun_lighting()
    assert high_intensity > light.intensity
    assert all(0.0 <= c <= 1.0 for c in high_color)

    night = AtmosphereModule(
        AtmosphereSettings(
            sun_elevation=-15.0,
            sun_azimuth=0.0,
            physical_lighting=True,
        )
    )
    _, night_intensity = night.sun_lighting()
    assert night_intensity == 0.0
    assert all(c == 0.0 for c in night.ambient_color())


def test_clouds_animate_over_time():
    module = AtmosphereModule(
        AtmosphereSettings(
            cloud_speed=0.5,
            cloud_wind_direction=(2.0, -1.0),
        )
    )
    module.on_update(None, 1.0)
    assert math.isclose(module.sky.cloud_offset[0], 1.0, abs_tol=1e-6)
    assert math.isclose(module.sky.cloud_offset[1], -0.5, abs_tol=1e-6)


def test_weather_presets_and_transitions():
    from types import SimpleNamespace

    module = AtmosphereModule(AtmosphereSettings())
    renderer = _FakeRenderer()
    module.bind_renderer(renderer)
    assert "Storm" in module.weather_names()
    assert "Clear Day" in module.weather_names()

    module.set_weather("Storm")
    assert module.weather_name == "Storm"
    assert module.sky.turbidity == 5.5
    assert len(module.cloud_sources) == 1
    assert module.cloud_sources[0].noise_style == 3
    assert renderer.ambient_color is not None

    module.transition_to_weather("Festival Sunset", duration=1.0)
    app = SimpleNamespace(paused=False)
    module.on_update(app, 0.5)
    assert module.weather_name == "Festival Sunset"
    module.on_update(app, 0.5)
    assert len(module.cloud_sources) == 2
    assert module.sky.turbidity == 3.0


def test_cloud_settings_api_updates_live_sources():
    module = AtmosphereModule(AtmosphereSettings())
    renderer = _FakeRenderer()
    module.bind_renderer(renderer)
    module.set_cloud_settings(
        pattern="stratus",
        coverage_percent=70.0,
        thickness_percent=85.0,
    )
    source = module.cloud_sources[0]
    assert source.noise_style == 1
    assert source.coverage_percent == 70.0
    assert source.thickness_percent == 85.0
    assert module.cloud_pattern == "stratus"
    assert module.cloud_coverage_percent == 70.0
    assert module.cloud_thickness_percent == 85.0


def test_atmosphere_animation_pauses_with_application():
    from types import SimpleNamespace

    module = AtmosphereModule(
        AtmosphereSettings(cloud_speed=0.5, cloud_wind_direction=(2.0, -1.0))
    )
    before_x = module._cloud_offset[0]
    module.on_update(SimpleNamespace(paused=True), 1.0)
    assert module._cloud_offset[0] == before_x
    module.on_update(SimpleNamespace(paused=False), 1.0)
    assert module._cloud_offset[0] > before_x
