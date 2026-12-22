from pymordial_developer import (
    DeveloperModule,
    DeveloperOverlayPanel,
    DeveloperOverlaySnapshot,
    DiagnosticRegistry,
    DeveloperConsole,
)
from engine import CVar, ConfigRegistry, Application, AppConfig


def test_diagnostic_registration_snapshot_and_failure_isolation():
    registry = DiagnosticRegistry()
    registry.register("character", lambda: {"grounded": True})
    registry.register("broken", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    result = registry.collect()
    assert result["character"]["grounded"]
    assert "boom" in result["broken"]["message"]
    assert registry.unregister("character")
    assert "character" not in registry.collect()


def test_console_commands_history_and_cvars():
    config = ConfigRegistry()
    config.register(CVar("game.speed", 1.0))
    console = DeveloperConsole(config)
    console.register("hello", lambda args: "world")
    assert console.execute("hello").success
    assert console.execute("set game.speed 2.5").success
    assert console.execute("get game.speed").text == "2.5"
    assert console.execute("missing").success is False
    assert console.history == ["hello", "set game.speed 2.5", "get game.speed", "missing"]


def test_developer_snapshot_application():
    app = Application(AppConfig(name="debug"))
    module = DeveloperModule(app)
    module.register("character", lambda: {"speed": 3.0})
    snapshot = module.snapshot()
    assert snapshot.application["started"] is False
    assert snapshot.character == {"speed": 3.0}


def test_developer_module_dev_disabled_blocks_actions():
    """DeveloperModule(dev_enabled=False) blocks F1/F2/F3 actions."""
    module = DeveloperModule(dev_enabled=False)
    assert module.dev_enabled is False
    assert module.overlay_mode == "off"
    assert module.graphics_panel_open is False
    assert module.module_panel_open is False

    # F1 cycle must be a safe no-op keeping overlay "off".
    module.cycle_overlay()
    assert module.overlay_mode == "off"

    # F2 toggle must be a safe no-op keeping panel closed.
    module.toggle_graphics_panel()
    assert module.graphics_panel_open is False

    # F3 toggle must be a safe no-op keeping panel closed.
    module.toggle_module_panel()
    assert module.module_panel_open is False


def test_developer_module_dev_enabled_cycles_and_toggles():
    """DeveloperModule(dev_enabled=True) cycles F1 and toggles F2/F3."""
    module = DeveloperModule(dev_enabled=True)
    assert module.dev_enabled is True
    assert module.overlay_mode == "off"

    # F1 cycle: off -> basic -> detailed -> off
    assert module.cycle_overlay() == "basic"
    assert module.overlay_mode == "basic"
    assert module.cycle_overlay() == "detailed"
    assert module.overlay_mode == "detailed"
    assert module.cycle_overlay() == "off"
    assert module.overlay_mode == "off"

    # F2 toggle
    assert module.toggle_graphics_panel() is True
    assert module.graphics_panel_open is True
    assert module.toggle_graphics_panel() is False
    assert module.graphics_panel_open is False

    # F3 toggle
    assert module.toggle_module_panel() is True
    assert module.module_panel_open is True
    assert module.toggle_module_panel() is False
    assert module.module_panel_open is False


def test_developer_module_default_dev_disabled():
    """DeveloperModule() defaults to dev_enabled=False."""
    module = DeveloperModule()
    assert module.dev_enabled is False
    assert module.overlay_mode == "off"
    assert module.graphics_panel_open is False
    assert module.module_panel_open is False


def _overlay_context():
    return {
        "fps": 60.0,
        "frame_time_ms": 16.67,
        "display_width": 1280,
        "display_height": 720,
        "framebuffer_width": 1280,
        "framebuffer_height": 720,
        "render_width": 960,
        "render_height": 540,
        "render_scale": 0.75,
        "vsync": True,
        "color_space": "srgb",
        "window_mode": "windowed",
        "refresh_hz": 60.0,
        "backend": "OpenGL",
        "debug_view": "none",
        "presentation_mode": "hdr_input",
        "features": ["ssrt:1", "gi:1"],
        "draw_calls": 12,
        "triangle_count": 240,
        "render_graph_passes": 4,
        "game": {"level": "a", "scheme": "KeyboardMouse", "checkpoint": "start"},
        "modules": ["pymordial.gameplay", "pymordial.level"],
    }


def test_overlay_submission_release_mode_is_none():
    """Dev-disabled module yields no overlay data even if internal flags set."""
    module = DeveloperModule(dev_enabled=False)
    module._overlay_mode = "detailed"
    module._graphics_panel_open = True
    module._module_panel_open = True
    assert module.overlay_submission(_overlay_context()) is None
    assert module.build_overlay_snapshot(_overlay_context()) is None


def test_overlay_submission_off_mode_is_none():
    """Enabled dev module with F1/F2/F3 all off submits nothing."""
    module = DeveloperModule(dev_enabled=True)
    assert module.overlay_submission(_overlay_context()) is None


def test_overlay_submission_f1_basic_and_detailed():
    """F1 basic/detailed produce explicit snapshots with expected status."""
    module = DeveloperModule(dev_enabled=True)
    module.cycle_overlay()  # basic
    basic = module.overlay_submission(_overlay_context())
    assert isinstance(basic, DeveloperOverlaySnapshot)
    assert basic.mode == "basic"
    assert not basic.is_empty
    assert len(basic.panels) == 1
    panel = basic.panels[0]
    assert isinstance(panel, DeveloperOverlayPanel)
    assert "BASIC" in panel.title
    text = "\n".join(panel.lines)
    assert "FPS: 60.0" in text
    assert "RESOLUTION: 1280X720" in text
    assert "DRAW CALLS: 12" in text
    assert "SCALE:" not in text

    module.cycle_overlay()  # detailed
    detailed = module.overlay_submission(_overlay_context())
    assert detailed is not None
    assert detailed.mode == "detailed"
    assert "DETAILED" in detailed.panels[0].title
    detailed_text = "\n".join(detailed.panels[0].lines)
    assert "SCALE: 0.75X" in detailed_text
    assert "VSYNC: ON" in detailed_text
    assert "COLOR SPACE: SRGB" in detailed_text
    assert "BACKEND: OPENGL" in detailed_text
    assert "FRAMEBUFFER: 1280X720" in detailed_text
    assert "RENDER: 960X540" in detailed_text
    assert len(detailed.panels[0].lines) > len(panel.lines)

    module.cycle_overlay()  # off
    assert module.overlay_submission(_overlay_context()) is None


def test_overlay_submission_f2_graphics_panel():
    """F2 produces graphics/resolution/scale status panel."""
    module = DeveloperModule(dev_enabled=True)
    assert module.toggle_graphics_panel() is True
    snapshot = module.overlay_submission(_overlay_context())
    assert snapshot is not None
    assert snapshot.mode == "off"
    assert len(snapshot.panels) == 1
    panel = snapshot.panels[0]
    assert "GRAPHICS" in panel.title
    text = "\n".join(panel.lines)
    assert "DISPLAY: 1280X720" in text
    assert "FRAMEBUFFER: 1280X720" in text
    assert "RENDER: 960X540" in text
    assert "RENDER SCALE: 0.75X" in text
    assert "VSYNC: ON" in text
    assert "COLOR SPACE: SRGB" in text


def test_overlay_submission_f3_module_panel():
    """F3 produces module/game debug status panel."""
    module = DeveloperModule(dev_enabled=True)
    assert module.toggle_module_panel() is True
    snapshot = module.overlay_submission(_overlay_context())
    assert snapshot is not None
    assert len(snapshot.panels) == 1
    panel = snapshot.panels[0]
    assert "MODULE" in panel.title
    text = "\n".join(panel.lines)
    assert "LEVEL: a" in text
    assert "SCHEME: KeyboardMouse" in text
    assert "CHECKPOINT: start" in text
    assert "MODULES (2):" in text
    assert "  pymordial.gameplay" in text
    assert "  pymordial.level" in text


def test_overlay_submission_combines_active_panels():
    """F1+F2+F3 active simultaneously yields three panels."""
    module = DeveloperModule(dev_enabled=True)
    module.cycle_overlay()
    module.toggle_graphics_panel()
    module.toggle_module_panel()
    snapshot = module.overlay_submission(_overlay_context())
    assert snapshot is not None
    assert snapshot.mode == "basic"
    assert len(snapshot.panels) == 3
    titles = " | ".join(panel.title for panel in snapshot.panels)
    assert "DEV OVERLAY" in titles
    assert "GRAPHICS" in titles
    assert "MODULE" in titles
    assert snapshot.line_count == sum(len(p.lines) for p in snapshot.panels)
