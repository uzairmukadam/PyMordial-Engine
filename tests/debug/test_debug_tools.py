"""Tests for Core developer debug tools (F1/F2/F3 menus)."""

from types import SimpleNamespace

import numpy as np
import pytest

import engine
from engine.debug import (
    DebugMenuSystem,
    DebugOptions,
    MENU_CUSTOM,
    MENU_GRAPHICS,
    MENU_OFF,
    MENU_PERF,
    PerformanceMonitor,
    debug_menu_enabled_from_env,
    format_bytes,
)
from engine.graphics.renderer import FirstPartyRenderer, RendererSettings
from engine.graphics.renderer.overlay import (
    LINE_HEIGHT,
    PANEL_PADDING,
    compute_panel_rects,
)
from engine.input.types import Key, MouseButton


class _FakeInput:
    def __init__(self) -> None:
        self.down: set = set()
        self.pressed: set = set()
        self.mouse_pos = (0.0, 0.0)
        self.mouse_pressed: set = set()
        self.mouse_scroll_value = (0.0, 0.0)
        self.mouse_captured = False
        self.capture_calls: list[bool] = []

    def key_down(self, key) -> bool:
        return key in self.down

    def key_pressed(self, key) -> bool:
        return key in self.pressed

    def mouse_position(self):
        return self.mouse_pos

    def mouse_button_pressed(self, button) -> bool:
        return button in self.mouse_pressed

    def mouse_scroll(self):
        return self.mouse_scroll_value

    def set_mouse_captured(self, captured: bool) -> None:
        self.mouse_captured = bool(captured)
        self.capture_calls.append(bool(captured))


class _FakeApp:
    def __init__(self, input_service: _FakeInput) -> None:
        self.input = input_service
        self.loop = SimpleNamespace(frame_time_ms=16.0)


def _press(input_service: _FakeInput, *keys) -> None:
    input_service.pressed = set(keys)


def _clear_press(input_service: _FakeInput) -> None:
    input_service.pressed = set()


def _make_renderer_settings() -> SimpleNamespace:
    return SimpleNamespace(
        settings=RendererSettings(),
        diagnostics=SimpleNamespace(),
    )


# --------------------------------------------------------------------------- #
# Activation
# --------------------------------------------------------------------------- #


def test_debug_menu_env_activation():
    assert debug_menu_enabled_from_env({}) is False
    assert debug_menu_enabled_from_env({"PYMORDIAL_DEBUG_MENU": "1"}) is True
    assert debug_menu_enabled_from_env({"PYMORDIAL_DEBUG_MENU": "TRUE"}) is True
    assert debug_menu_enabled_from_env({"PYMORDIAL_DEBUG": "yes"}) is True
    assert debug_menu_enabled_from_env({"PYMORDIAL_DEBUG_MENU": "0"}) is False
    assert debug_menu_enabled_from_env({"PYMORDIAL_DEBUG": "off"}) is False


def test_application_creates_debug_menu_only_when_enabled(monkeypatch):
    monkeypatch.delenv("PYMORDIAL_DEBUG_MENU", raising=False)
    monkeypatch.delenv("PYMORDIAL_DEBUG", raising=False)

    off = engine.Application(engine.AppConfig(name="dbg-off"))
    assert off.debug_menu is None
    off.shutdown()

    on = engine.Application(engine.AppConfig(name="dbg-on", debug_menu=True))
    assert isinstance(on.debug_menu, DebugMenuSystem)
    on.shutdown()


def test_application_debug_menu_enabled_by_env(monkeypatch):
    monkeypatch.setenv("PYMORDIAL_DEBUG_MENU", "1")
    app = engine.Application(engine.AppConfig(name="dbg-env"))
    try:
        assert app.debug_menu is not None
    finally:
        app.shutdown()


# --------------------------------------------------------------------------- #
# Menu navigation
# --------------------------------------------------------------------------- #


def test_f1_cycles_performance_menu_modes():
    menu = DebugMenuSystem()
    inp = _FakeInput()
    app = _FakeApp(inp)
    context = {"framebuffer_width": 960, "framebuffer_height": 540}

    menu.update(app, 1.0 / 60.0)
    assert not menu.is_open
    assert menu.overlay_submission(context) is None

    _press(inp, Key.F1)
    menu.update(app, 1.0 / 60.0)
    assert menu.active == MENU_PERF
    assert menu.perf_mode == "basic"
    snapshot = menu.overlay_submission(context)
    assert snapshot is not None
    assert "BASIC" in snapshot.panels[0].title
    assert any(line.startswith("FPS:") for line in snapshot.panels[0].lines)

    _clear_press(inp)
    menu.update(app, 1.0 / 60.0)
    _press(inp, Key.F1)
    menu.update(app, 1.0 / 60.0)
    assert menu.active == MENU_PERF
    assert menu.perf_mode == "extended"
    snapshot = menu.overlay_submission(context)
    assert "EXTENDED" in snapshot.panels[0].title
    assert any("AVG/MIN/MAX" in line for line in snapshot.panels[0].lines)
    assert any("RAM" in line for line in snapshot.panels[0].lines)
    assert any("VRAM" in line for line in snapshot.panels[0].lines)

    _clear_press(inp)
    _press(inp, Key.F1)
    menu.update(app, 1.0 / 60.0)
    assert menu.active == MENU_OFF
    assert menu.overlay_submission(context) is None


def test_f2_graphics_menu_toggles_features():
    menu = DebugMenuSystem()
    fake = _make_renderer_settings()
    menu.bind_renderer(fake)
    inp = _FakeInput()
    app = _FakeApp(inp)

    _press(inp, Key.F2)
    menu.update(app, 1.0 / 60.0)
    assert menu.active == MENU_GRAPHICS

    settings = fake.settings
    assert settings.ssrt.enabled is True
    _press(inp, Key.RETURN)
    menu.update(app, 1.0 / 60.0)
    assert settings.ssrt.enabled is False

    # Move down to GI and toggle with right arrow (Enter toggles too).
    _press(inp, Key.DOWN)
    menu.update(app, 1.0 / 60.0)
    _press(inp, Key.RIGHT)
    menu.update(app, 1.0 / 60.0)
    assert settings.gi.enabled is False

    # Toggle back with left arrow.
    _press(inp, Key.LEFT)
    menu.update(app, 1.0 / 60.0)
    assert settings.gi.enabled is True

    # Escape closes.
    _press(inp, Key.ESCAPE)
    menu.update(app, 1.0 / 60.0)
    assert menu.active == MENU_OFF

    _clear_press(inp)
    menu.update(app, 1.0 / 60.0)
    _press(inp, Key.F2)
    menu.update(app, 1.0 / 60.0)
    assert menu.active == MENU_GRAPHICS
    _press(inp, Key.F2)
    menu.update(app, 1.0 / 60.0)
    assert menu.active == MENU_OFF


def test_f3_custom_options_registration_and_interaction():
    menu = DebugMenuSystem()
    inp = _FakeInput()
    app = _FakeApp(inp)

    state = {"enabled": False, "calls": 0}

    class Contributor:
        def register_debug_options(self, options: DebugOptions) -> None:
            options.add_toggle(
                "GAMEPLAY",
                "AUTO AIM",
                lambda: state["enabled"],
                lambda value: state.__setitem__("enabled", bool(value)),
            )
            options.add_action(
                "GAMEPLAY",
                "FIRE",
                lambda: state.__setitem__("calls", state["calls"] + 1),
            )
            options.add_number(
                "AUDIO",
                "MASTER VOL",
                0.0,
                1.0,
                lambda: 0.5,
                lambda value: None,
                step=0.1,
            )

    menu.register_contributor(Contributor())
    assert menu.active == MENU_OFF

    _press(inp, Key.F3)
    menu.update(app, 1.0 / 60.0)
    assert menu.active == MENU_CUSTOM

    snapshot = menu.overlay_submission({"framebuffer_width": 960, "framebuffer_height": 540})
    assert snapshot is not None
    titles = [panel.title for panel in snapshot.panels]
    assert any("GAMEPLAY" in title for title in titles)
    assert any("AUDIO" in title for title in titles)
    assert snapshot.panels[0].highlight == 0

    _press(inp, Key.RETURN)
    menu.update(app, 1.0 / 60.0)
    assert state["enabled"] is True

    _press(inp, Key.DOWN)
    menu.update(app, 1.0 / 60.0)
    _press(inp, Key.SPACE)
    menu.update(app, 1.0 / 60.0)
    assert state["calls"] == 1

    _press(inp, Key.F3)
    menu.update(app, 1.0 / 60.0)
    assert menu.active == MENU_OFF


def test_custom_option_types_adjust_values():
    options = DebugOptions()
    values = {"toggle": False, "choice": "b", "number": 2.0}
    choices = ("a", "b", "c")

    options.add_toggle(
        "S", "TOGGLE",
        lambda: values["toggle"],
        lambda value: values.__setitem__("toggle", value),
    )
    options.add_choice(
        "S", "CHOICE", choices,
        lambda: values["choice"],
        lambda value: values.__setitem__("choice", value),
    )
    options.add_number(
        "S", "NUMBER", 0.0, 10.0,
        lambda: values["number"],
        lambda value: values.__setitem__("number", value),
        step=1.0,
    )
    rows = options.interactive_options()
    toggles, choices_opt, number = rows

    toggles.activate(0)
    assert values["toggle"] is True
    assert toggles.row_text() == "TOGGLE: ON"

    choices_opt.activate(1)
    assert values["choice"] == "c"
    choices_opt.activate(-1)
    assert values["choice"] == "b"

    number.activate(1)
    assert values["number"] == 3.0
    number.activate(-1)
    number.activate(-1)
    number.activate(-1)
    assert values["number"] == 0.0  # clamped at minimum


# --------------------------------------------------------------------------- #
# Mouse capture + mouse interaction
# --------------------------------------------------------------------------- #


def test_menu_releases_and_restores_mouse_capture():
    menu = DebugMenuSystem()
    inp = _FakeInput()
    inp.mouse_captured = True
    app = _FakeApp(inp)

    _press(inp, Key.F2)
    menu.update(app, 1.0 / 60.0)
    assert menu.active == MENU_GRAPHICS
    assert inp.mouse_captured is False
    assert inp.capture_calls == [False]

    _clear_press(inp)
    _press(inp, Key.ESCAPE)
    menu.update(app, 1.0 / 60.0)
    assert menu.active == MENU_OFF
    assert inp.mouse_captured is True
    assert inp.capture_calls == [False, True]


def test_menu_mouse_hover_and_click():
    menu = DebugMenuSystem()
    fake = _make_renderer_settings()
    menu.bind_renderer(fake)
    inp = _FakeInput()
    app = _FakeApp(inp)
    context = {"framebuffer_width": 960, "framebuffer_height": 540}

    _press(inp, Key.F2)
    menu.update(app, 1.0 / 60.0)
    _clear_press(inp)
    snapshot = menu.overlay_submission(context)
    assert snapshot is not None
    rects = compute_panel_rects(snapshot, 960, 540)
    px, py, pw, ph = rects[0]

    # Hover the second row (line index 1) -> selection 1 (GI).
    row_y = py + PANEL_PADDING + LINE_HEIGHT * (1 + 1) + LINE_HEIGHT // 2
    inp.mouse_pos = (px + 20.0, float(row_y))
    menu.update(app, 1.0 / 60.0)
    assert menu._selection == 1

    settings = fake.settings
    before = settings.gi.enabled
    inp.mouse_pressed = {MouseButton.LEFT}
    menu.update(app, 1.0 / 60.0)
    assert settings.gi.enabled is not before


# --------------------------------------------------------------------------- #
# Performance metrics
# --------------------------------------------------------------------------- #


def test_performance_monitor_statistics():
    monitor = PerformanceMonitor(window=10)
    for _ in range(10):
        monitor.record_frame(1.0 / 60.0)
    metrics = monitor.collect(now=100.0)
    assert metrics.fps == pytest.approx(60.0, rel=0.01)
    assert metrics.frame_time_ms == pytest.approx(1000.0 / 60.0, rel=0.01)
    assert metrics.frame_count == 10
    assert metrics.frame_min_ms == pytest.approx(metrics.frame_max_ms)
    assert metrics.frame_low1_ms >= metrics.frame_avg_ms


def test_format_bytes():
    assert format_bytes(0) == "0 B"
    assert format_bytes(1024) == "1.0 KB"
    assert format_bytes(1024 * 1024) == "1.0 MB"
    assert format_bytes(None) == "--"


# --------------------------------------------------------------------------- #
# Headless renderer integration
# --------------------------------------------------------------------------- #


def test_debug_menu_renders_through_headless_renderer():
    app = engine.Application(
        engine.AppConfig(name="dbg-render", headless=True, debug_menu=True)
    )
    try:
        gfx = app.start_graphics(headless=True, width=320, height=180)
        renderer = FirstPartyRenderer(gfx, app.ecs, RendererSettings())
        renderer.initialize()
        menu = app.debug_menu
        assert menu is not None
        assert renderer.overlay_provider is menu
        assert menu.renderer is renderer

        menu.open_menu(MENU_GRAPHICS)
        menu.update(_FakeApp(_FakeInput()), 1.0 / 60.0)

        renderer.extract_scene()
        camera = engine.PerspectiveCamera(
            position=np.array([0.0, 2.0, 6.0], dtype=np.float32),
            target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        )
        view = renderer.create_view(camera)
        renderer.render_frame(view)
        submission = renderer.last_overlay_submission
        assert submission is not None
        assert submission.mode == MENU_GRAPHICS
        assert submission.panels

        # GPU resource memory tracking is reported for the perf menu.
        stats = gfx.device.memory_stats()
        assert set(stats) >= {"total_bytes", "texture_bytes", "buffer_bytes", "mesh_bytes"}
        assert stats["total_bytes"] > 0
        renderer.shutdown()
    finally:
        app.shutdown()
