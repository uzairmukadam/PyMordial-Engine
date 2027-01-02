"""Single-Application shell that switches between game states."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import engine
from engine.graphics.renderer import Renderer, RendererSettings
from pymordial_atmosphere import AtmosphereModule, AtmosphereSettings
from pymordial_input_actions import InputActionsModule
from pymordial_map import MapModule
from pymordial_menu import MenuModule

from game_template.controls import build_action_set, load_bindings

from game_template.config import GameConfig
from game_template.states.base import GameState
from game_template.states.main_menu import MainMenuState
from game_template.ui_style import build_menu_style, draw_cursor

if TYPE_CHECKING:
    pass


class _StateUpdateModule(engine.Module):
    """Forwards variable updates to the active game state."""

    def __init__(self, shell: "GameShell") -> None:
        self.shell = shell

    def on_update(self, app, dt: float) -> None:
        self.shell.update(dt)


class GameShell:
    """Owns the single Application and switches between game states."""

    def __init__(self, config: GameConfig | None = None) -> None:
        self.config = config if config is not None else GameConfig()

        self.app = engine.Application(self.config.to_app_config())
        self.gfx = self.app.start_window(
            width=self.config.width,
            height=self.config.height,
            title=self.config.title,
            headless=self.config.headless,
        )
        if not self.config.headless:
            # The shell owns the capture request. Focus loss and interactive
            # debug menus temporarily release the effective capture state.
            try:
                self.app.input.set_mouse_captured(True)
            except Exception:
                pass

        self.renderer = Renderer(self.gfx, self.app.ecs, RendererSettings())
        self.renderer.initialize()
        self.camera = engine.PerspectiveCamera(
            position=np.array([0.0, 1.0, 4.0], dtype=np.float32),
            target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            near=0.1,
            far=100.0,
        )

        # Template-owned modern style and software cursor.
        self.menu_style = build_menu_style()
        self.menu_module = MenuModule(self.menu_style)
        self.menu_module.set_cursor_drawer(draw_cursor)
        # Fixed, pleasant early-afternoon sky: no day/night cycle.
        self.atmosphere = AtmosphereModule(
            AtmosphereSettings(
                sun_light_color=(1.0, 0.93, 0.82),
                sun_light_intensity=3.2,
                sun_light_cast_shadow=True,
                animate_clouds=True,
                cloud_pattern="cumulus",
                cloud_coverage_percent=50.0,
                cloud_thickness_percent=50.0,
                cloud_density=0.055,
                cloud_noise_scale=0.02,
                cloud_wind_speed=1.5,
                day_cycle_speed=0.0,
            )
        )
        self.map_module = MapModule()
        self.input_actions = build_action_set()
        load_bindings(self.input_actions)
        self.input_actions_module = InputActionsModule(self.input_actions)
        self.menu_module.bind_input_actions(self.input_actions, "menu")
        self.app.add_module_instance(self.input_actions_module)
        self.app.add_module_instance(self.menu_module)
        self.app.add_module_instance(self.atmosphere)
        self.app.add_module_instance(self.map_module)
        self.app.add_module_instance(_StateUpdateModule(self))

        self.state: GameState | None = None
        self.app.loop.on_render = self._render
        self.atmosphere.sky.zenith_color = (0.07, 0.14, 0.34)
        self.atmosphere.sky.horizon_color = (0.56, 0.72, 0.92)
        self.atmosphere.sky.ground_color = (0.05, 0.07, 0.1)
        self.atmosphere.sky.sun_color = (1.0, 0.9, 0.72)
        self.atmosphere.sky.sun_disc_intensity = 4.0
        self.atmosphere.bind_renderer(self.renderer)
        self.atmosphere.set_time_of_day(14.0)

        self.switch_state(MainMenuState())

    # ------------------------------------------------------------------ states
    def switch_state(self, state: GameState) -> None:
        if self.state is not None:
            self.state.exit(self)
        self.state = state
        if self.state is not None:
            self.state.enter(self)

    def update(self, dt: float) -> None:
        if self.state is not None:
            self.state.update(self, dt)

    # ------------------------------------------------------------------ rendering
    def _render(self, dt: float) -> None:
        if self.state is not None:
            self.state.render(self, dt)
        self.renderer.render_camera(self.camera)

    # ------------------------------------------------------------------ loop
    def run(self, frames: int | None = None) -> None:
        self.app.start()
        try:
            if frames is None:
                self.app.loop.run(max_frames=self.app.config.max_frames)
            else:
                for _ in range(int(frames)):
                    self.app.step(frame_time=self.app.time.fixed_dt)
        finally:
            if self.state is not None:
                self.state.exit(self)
            self.renderer.shutdown()
            self.app.shutdown()


__all__ = ["GameShell"]
