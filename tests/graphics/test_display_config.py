"""Essential display / window / scaling contract tests."""

from engine.graphics.device import (
    DisplayConfig,
    DisplayMetrics,
    ScalingMode,
    WindowMode,
    compute_letterbox_viewport,
    compute_render_size,
    resolve_effective_scale,
    resolve_render_size,
    resolve_vsync_mode,
)
from engine.graphics.graphics import Graphics


def test_compute_render_size_and_letterbox():
    assert compute_render_size(1280, 720, 1.0) == (1280, 720)
    assert compute_render_size(1280, 720, 0.75) == (960, 540)
    assert compute_render_size(0, 0, 1.0) == (1, 1)
    w, h = compute_render_size(1280, 720, 0.75, align=16)
    assert w % 16 == 0 and h % 16 == 0
    assert compute_letterbox_viewport(1920, 1080, 1600, 900) == (0, 0, 1920, 1080)


def test_scaling_and_vsync_resolution():
    assert resolve_effective_scale(ScalingMode(kind="none", scale=0.5)) == 1.0
    assert resolve_effective_scale(ScalingMode(kind="fractional", scale=0.75)) == 0.75
    assert resolve_vsync_mode(True, "off") == "off"
    assert resolve_vsync_mode(False, "") == "off"
    assert WindowMode(fullscreen=True, exclusive=True).kind == "fullscreen"
    assert WindowMode(borderless=True).kind == "borderless"


def test_resolve_render_size_modes():
    assert resolve_render_size(1920, 1080, ScalingMode(kind="none")) == (1920, 1080)
    assert resolve_render_size(
        1920, 1080, ScalingMode(kind="fractional", scale=0.5)
    ) == (960, 540)
    main = ScalingMode(kind="resolution", reference_resolution=(1280, 720))
    assert resolve_render_size(3840, 2160, main) == (1280, 720)
    scaled = ScalingMode(
        kind="resolution", scale=0.75, reference_resolution=(1920, 1080)
    )
    assert resolve_render_size(3840, 2160, scaled) == (1440, 810)
    assert ScalingMode(kind="resolution", reference_resolution=(0, 0)).reference_resolution is None


def test_display_config_refresh_hz_and_updates():
    cfg = DisplayConfig(refresh_hz=144.0)
    assert cfg.refresh_hz == 144.0
    assert cfg.with_updates(refresh_hz=240.0).refresh_hz == 240.0
    assert DisplayConfig(refresh_hz=-5.0).refresh_hz == 0.0


class _ApplyPresenter:
    def apply_display_config(self, config: DisplayConfig) -> DisplayMetrics:
        return DisplayMetrics(
            window_size=(config.window_width, config.window_height),
            drawable_size=(config.window_width, config.window_height),
            render_size=(config.window_width, config.window_height),
            generation=1,
            active_vsync=config.effective_vsync_mode,
            active_window_mode=config.window_mode.kind,
        )


def test_graphics_display_scaling_and_main_resolution(monkeypatch):
    import engine

    app = engine.Application(engine.AppConfig(name="display-scale", headless=True))
    gfx = app.start_graphics(width=1280, height=720, headless=True)
    gfx._presenter = _ApplyPresenter()
    try:
        metrics = gfx.apply_display_config(
            DisplayConfig(
                window_width=1280,
                window_height=720,
                scaling=ScalingMode(kind="fractional", scale=0.75),
            )
        )
        assert metrics.render_size == (960, 540)
        assert gfx.render_width == 960
        assert gfx.render_height == 540

        main = gfx.set_main_resolution(1920, 1080, scale=1.0)
        assert main.render_size == (1920, 1080)
        scaled = gfx.set_render_scale(0.5)
        assert scaled.render_size == (960, 540)
        assert gfx.display_config.scaling.reference_resolution == (1920, 1080)

        gfx.set_output_refresh_rate(144.0)
        assert gfx.display_config.refresh_hz == 144.0
    finally:
        gfx.shutdown()
        app.shutdown()
