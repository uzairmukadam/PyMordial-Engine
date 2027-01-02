"""Headless smoke and state tests for the minimal game template project."""

from game_template.app import run
from game_template.config import GameConfig
from game_template.shell import GameShell
from game_template.states import GameplayState, MainMenuState
from game_template.ui_style import build_menu_style, display_font


def test_game_template_runs_headless():
    # Runs a few deterministic frames using only Core services.
    run(GameConfig(headless=True, frames=3, width=320, height=180))


def test_template_atmosphere_is_wired():
    shell = GameShell(GameConfig(headless=True, width=320, height=180))
    try:
        assert shell.atmosphere is not None
        assert shell.renderer.background_pass is shell.atmosphere
        # Fixed clear early-afternoon sky with moderate cumulus cover.
        assert shell.atmosphere.time_of_day_hours == 14.0
        assert shell.atmosphere.settings.day_cycle_speed == 0.0
        assert shell.atmosphere.cloud_pattern == "cumulus"
        assert 40.0 <= shell.atmosphere.cloud_coverage_percent <= 60.0
    finally:
        shell.app.shutdown()


def test_template_map_builds_grid_cells_and_prefabs():
    from game_template.world import build_template_map

    definition = build_template_map()
    assert len(definition.chunk_ids()) == 101  # 10x10 grid cells + vault
    assert definition.grid is not None
    assert definition.cell_at((0.0, 0.0, 0.0)) == "0_0"
    assert definition.default_biome == "clear"
    assert {"clear", "forest", "snow", "dusk"} <= set(definition.biomes)
    assert definition.layers["always"]["mode"] == "always"
    assert definition.layers["quest"]["mode"] == "trigger_only"
    scene = definition.load_chunk_scene("0_0")
    assert scene.nodes
    names = [node.name for node in scene.nodes]
    assert any("ground" in name for name in names)
    assert any("tree" in name for name in names)
    assert any(trigger.biome == "dusk" for trigger in definition.triggers)


def test_template_custom_font_and_style_load():
    font = display_font()
    style = build_menu_style()
    assert font.atlas_width > 0
    assert font.atlas_height > 0
    assert style.title.font is font


def test_state_switching_reuses_single_application():
    shell = GameShell(GameConfig(headless=True, width=320, height=180))
    app = shell.app
    app.start()
    try:
        assert isinstance(shell.state, MainMenuState)
        assert shell.atmosphere.sky.enabled is False
        assert shell.input_actions.has_context("menu")
        app.step(frame_time=app.time.fixed_dt)

        shell.switch_state(GameplayState())
        assert isinstance(shell.state, GameplayState)
        assert shell.atmosphere.sky.enabled is True
        assert shell.map_module.streamers  # streamer is active in gameplay
        assert shell.input_actions.has_context("gameplay")
        assert not shell.input_actions.has_context("menu")
        app.step(frame_time=app.time.fixed_dt)
        assert shell.atmosphere.sky.enabled is True

        shell.switch_state(MainMenuState())
        assert isinstance(shell.state, MainMenuState)
        assert shell.atmosphere.sky.enabled is False
        assert not shell.map_module.streamers  # map unloaded in the menu
        app.step(frame_time=app.time.fixed_dt)
        assert shell.atmosphere.sky.enabled is False
        assert shell.app is app
    finally:
        app.shutdown()
