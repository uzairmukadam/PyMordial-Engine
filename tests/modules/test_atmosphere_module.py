"""Tests for the first-party Atmosphere module."""

import math

from pymordial_atmosphere import AtmosphereModule, AtmosphereSettings, SkySettings


class _FakeRenderer:
    def __init__(self):
        self.background_pass = None
        self.ambient_color = None
        self.lights = []
        self.volume_sources = {}

    def set_background_pass(self, background_pass):
        self.background_pass = background_pass

    def set_ambient_light(self, color):
        self.ambient_color = tuple(color)

    def register_scene_light(self, light):
        self.lights.append(light)

    def register_volume_source(self, source):
        self.volume_sources[source.source_id] = source

    def unregister_volume_source(self, source_id):
        return self.volume_sources.pop(source_id, None) is not None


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
        # Sun and moon share Core's single directional light.
        assert light.cast_shadow is True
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
    night_ambient = night.ambient_color()
    # Night keeps a dim blue ambient fill instead of going fully black.
    assert all(0.0 < c < 0.3 for c in night_ambient)
    assert night_ambient[2] > night_ambient[0]
    assert all(c > 0.0 for c in night_ambient)
    assert sum(night_ambient) < sum(high.ambient_color())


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


def test_night_settings_control_moon_and_stars():
    module = AtmosphereModule(AtmosphereSettings())
    module.set_night_settings(
        moon_phase=0.25, moon_intensity=1.8, star_density=0.05
    )
    assert module.sky.moon_phase == 0.25
    assert module.sky.moon_intensity == 1.8
    assert module.sky.star_density == 0.05

    module.set_night_settings(moon_phase=2.0, moon_intensity=-1.0, star_density=-1.0)
    assert module.sky.moon_phase == 1.0
    assert module.sky.moon_intensity == 0.0
    assert module.sky.star_density == 0.0

    # Moon rises where the sun sets.
    module.set_time_of_day(18.0)
    sun = module.sun_direction()
    moon = module.sky.moon_direction
    assert math.isclose(moon[0], sun[0], abs_tol=1e-6)
    assert math.isclose(moon[1], 0.0, abs_tol=1e-6)
    assert math.isclose(moon[2], sun[2], abs_tol=1e-6)
    # Midnight puts the moon high overhead.
    module.set_time_of_day(0.0)
    assert module.sky.moon_direction[1] > 0.5


def test_moon_casts_ambient_and_shadow_lighting():
    module = AtmosphereModule(AtmosphereSettings())
    renderer = _FakeRenderer()
    module.bind_renderer(renderer)
    light = renderer.lights[0]

    module.set_time_of_day(12.0)
    _, noon_moon_intensity = module.moon_lighting()
    assert noon_moon_intensity == 0.0
    assert light.intensity > 0.0  # Sun owns the light during the day.
    day_ambient = module.ambient_color()

    module.set_night_settings(moon_phase=1.0, moon_intensity=1.0)
    module.set_time_of_day(0.0)
    night_ambient = module.ambient_color()
    assert light.intensity > 0.0
    assert light.cast_shadow is True
    # Light now comes from the moon, so it points opposite the moon sky dir.
    moon = module.sky.moon_direction
    assert math.isclose(light.direction[0], -moon[0], abs_tol=1e-6)
    assert math.isclose(light.direction[1], -moon[1], abs_tol=1e-6)
    assert sum(night_ambient) > 0.0

    _, full_intensity = module.moon_lighting()
    module.set_night_settings(moon_phase=0.0)
    _, new_intensity = module.moon_lighting()
    assert new_intensity == 0.0
    assert full_intensity > 0.0
    assert day_ambient is not None

    module.set_night_settings(moon_phase=1.0)
    module.sync()
    assert light.intensity > 0.0
    module.settings.drive_moon_light = False
    module.sync()
    assert light.intensity == 0.0


def test_cloud_wind_controls_live_sources():
    module = AtmosphereModule(AtmosphereSettings())
    renderer = _FakeRenderer()
    module.bind_renderer(renderer)
    module.set_cloud_settings(wind_speed=4.0, wind_direction=90.0)
    source = module.cloud_sources[0]
    assert math.isclose(module.cloud_wind_speed, 4.0, abs_tol=1e-6)
    assert math.isclose(module.cloud_wind_direction, 90.0, abs_tol=1e-6)
    assert source.wind_speed == 4.0
    assert math.isclose(source.wind_direction[0], 1.0, abs_tol=1e-6)
    assert math.isclose(source.wind_direction[2], 0.0, abs_tol=1e-6)
    assert module.sky.turbidity == SkySettings().turbidity


def test_time_of_day_controls_sun_arc():
    module = AtmosphereModule(AtmosphereSettings())
    module.set_time_of_day(12.0)
    assert math.isclose(module.settings.sun_elevation, 65.0, abs_tol=1e-6)
    module.set_time_of_day(0.0)
    assert module.settings.sun_elevation < 0.0
    module.set_time_of_day(6.0)
    assert math.isclose(module.settings.sun_elevation, 0.0, abs_tol=1e-6)


def test_cloud_settings_api_updates_live_sources():
    module = AtmosphereModule(AtmosphereSettings())
    renderer = _FakeRenderer()
    module.bind_renderer(renderer)
    module.set_cloud_settings(
        pattern="stratus",
        coverage_percent=70.0,
        thickness_percent=85.0,
        steps=64,
        view_distance=600.0,
        shadow_strength=0.4,
        shadows_enabled=True,
    )
    source = module.cloud_sources[0]
    assert source.noise_style == 1
    assert source.coverage_percent == 70.0
    assert source.thickness_percent == 85.0
    assert source.steps == 64
    assert source.view_distance == 600.0
    assert source.shadow_strength == 0.4
    assert module.cloud_pattern == "stratus"
    assert module.cloud_coverage_percent == 70.0
    assert module.cloud_thickness_percent == 85.0
    assert module.cloud_steps == 64
    assert module.cloud_view_distance == 600.0
    assert module.cloud_shadow_strength == 0.4

    module.set_cloud_settings(shadows_enabled=False)
    assert source.shadow_strength == 0.0
    module.set_cloud_settings(shadows_enabled=True)
    assert source.shadow_strength == 0.4


def test_content_and_quality_parameter_separation():
    module = AtmosphereModule(AtmosphereSettings())
    module.set_quality_profile(
        {
            "cloud_steps": 32,
            "cloud_view_distance": 300.0,
            "cloud_shadows_enabled": False,
            "fog_steps": 24,
        }
    )
    assert module.cloud_steps == 32
    assert module.cloud_view_distance == 300.0
    assert module.cloud_shadows_enabled is False
    assert module.fog.steps == 24

    # Content payloads must not change performance quality parameters.
    module.set_content_parameters(
        {
            "cloud_coverage_percent": 80,
            "cloud_steps": 128,
            "cloud_shadows_enabled": True,
            "fog_enabled": True,
            "fog_density": 0.06,
            "fog_steps": 96,
            "sun_elevation": 12,
            "unknown_key": 123,
        }
    )
    assert module.cloud_coverage_percent == 80.0
    assert module.cloud_steps == 32
    assert module.cloud_shadows_enabled is False
    assert module.fog.steps == 24
    assert module.fog.enabled is True
    assert module.fog.density == 0.06
    assert module.settings.sun_elevation == 12.0


def test_volumetric_fog_source_registers_and_tracks_settings():
    module = AtmosphereModule(AtmosphereSettings())
    renderer = _FakeRenderer()
    module.bind_renderer(renderer)
    source = module.fog_source
    assert source is not None
    assert renderer.volume_sources["atmosphere_fog"] is source
    assert source.enabled is False

    module.set_fog(
        enabled=True,
        density=0.08,
        falloff=0.3,
        noise_strength=0.6,
        wind_direction_degrees=90.0,
    )
    assert source.enabled is True
    assert source.density == 0.08
    assert source.falloff == 0.3
    assert source.noise_strength == 0.6
    assert math.isclose(source.wind_direction[0], 1.0, abs_tol=1e-6)
    assert source.source_type.value == "fog"

    # Fog stays off while the sky is hidden (e.g. main menu).
    module.set_sky_enabled(False)
    assert source.enabled is False
    module.set_sky_enabled(True)
    assert source.enabled is True


def test_register_debug_options_exposes_live_parameters():
    from engine.debug import DebugOptions

    module = AtmosphereModule(AtmosphereSettings())
    options = DebugOptions()
    module.register_debug_options(options)
    labels = {option.label for _section, option in options.flatten()}
    assert {
        "CLOUDS",
        "SKY",
        "CLOUD PATTERN",
        "CLOUD COVERAGE",
        "CLOUD THICKNESS",
        "CLOUD SPEED",
        "CLOUD DIRECTION",
        "TIME OF DAY",
        "DAY CYCLE",
        "MOON PHASE",
        "MOON BRIGHTNESS",
        "STAR DENSITY",
        "SUN ELEVATION",
        "SUN AZIMUTH",
    } <= labels

    def _option(label):
        return next(option for _s, option in options.flatten() if option.label == label)

    coverage = _option("CLOUD COVERAGE")
    assert coverage.maximum == 100.0
    before = module.cloud_coverage_percent
    coverage.activate(1)
    assert module.cloud_coverage_percent == min(100.0, before + 5.0)

    # External changes are reflected by the debug row text.
    module.set_cloud_settings(coverage_percent=80.0)
    assert "80%" in coverage.display_value()

    _option("CLOUD PATTERN").set_value("stratus")
    assert module.cloud_pattern == "stratus"

    _option("SUN ELEVATION").set_value(10.0)
    assert module.settings.sun_elevation == 10.0
    _option("MOON PHASE").set_value(0.5)
    assert module.sky.moon_phase == 0.5

    _option("FOG").set_value(True)
    assert module.fog.enabled is True
    _option("DENSITY").set_value(0.05)
    assert module.fog.density == 0.05

    # Cloud shadow toggle.
    _option("CLOUD SHADOWS").set_value(False)
    assert module.cloud_shadows_enabled is False
    module.set_cloud_settings(shadows_enabled=True, shadow_strength=0.5)
    assert module.cloud_shadow_strength == 0.5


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
