"""Headless smoke and state tests for the minimal game template project."""

from game_template.app import run
from game_template.config import GameConfig
from game_template.shell import GameShell
from game_template.states import GameplayState, MainMenuState


def test_game_template_runs_headless():
    # Runs a few deterministic frames using only Core services.
    run(GameConfig(headless=True, frames=3, width=320, height=180))


def test_state_switching_reuses_single_application():
    shell = GameShell(GameConfig(headless=True, width=320, height=180))
    app = shell.app
    app.start()
    try:
        assert isinstance(shell.state, MainMenuState)
        app.step(frame_time=app.time.fixed_dt)

        shell.switch_state(GameplayState())
        assert isinstance(shell.state, GameplayState)
        app.step(frame_time=app.time.fixed_dt)

        shell.switch_state(MainMenuState())
        assert isinstance(shell.state, MainMenuState)
        app.step(frame_time=app.time.fixed_dt)
        assert shell.app is app
    finally:
        app.shutdown()
