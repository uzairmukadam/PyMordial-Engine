"""Simple 3D gameplay state with a fly camera."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

import engine
from engine.graphics.renderer import RendererMaterial, RenderLight
from pymordial_menu import Menu, MenuItem

from game_template.states.base import GameState

if TYPE_CHECKING:
    from game_template.shell import GameShell


class GameplayState(GameState):
    """A floor and two cubes viewed with a simple fly camera."""

    def __init__(self) -> None:
        self._shell: "GameShell | None" = None
        self._entities: list[object] = []
        self._box_mesh = None
        self._light: RenderLight | None = None
        self._yaw = 0.0
        self._pitch = -0.35
        self._mouse_captured = False

    # ------------------------------------------------------------------ setup
    def enter(self, shell: "GameShell") -> None:
        self._shell = shell
        shell.app.start_world()
        app = shell.app
        renderer = shell.renderer
        self._entities = []
        self._box_mesh = renderer.create_box_mesh()

        def add_box(position, half_extents, color) -> None:
            entity = app.world.create_entity()
            app.ecs.add_transform(entity)
            app.ecs.set_trs(
                entity,
                position,
                (0.0, 0.0, 0.0, 1.0),
                half_extents,
            )
            renderer.register_entity(
                entity,
                self._box_mesh,
                RendererMaterial(
                    f"box_{len(self._entities)}",
                    base_color=color,
                    roughness=0.6,
                ),
            )
            self._entities.append(entity)

        # Floor and two cubes.
        add_box((0.0, -0.1, 0.0), (10.0, 0.1, 10.0), (0.18, 0.22, 0.28, 1.0))
        add_box((-1.5, 0.5, 0.0), (0.5, 0.5, 0.5), (0.9, 0.25, 0.2, 1.0))
        add_box((1.5, 0.5, -1.5), (0.5, 0.5, 0.5), (0.2, 0.65, 0.9, 1.0))

        self._light = RenderLight(
            kind="directional",
            direction=(0.4, -1.0, 0.3),
            color=(1.0, 0.97, 0.9),
            intensity=3.0,
        )
        renderer.register_scene_light(self._light)

        self._yaw = 0.0
        self._pitch = -0.35
        shell.camera.position = np.array([0.0, 3.0, 8.0], dtype=np.float32)
        self._sync_camera(shell)

        def _back_to_menu() -> None:
            shell.menu_module.close()
            from game_template.states.main_menu import MainMenuState

            shell.switch_state(MainMenuState())

        pause_menu = Menu(
            "PAUSED",
            [
                MenuItem(
                    "resume",
                    "Resume",
                    action=shell.menu_module.close,
                ),
                MenuItem(
                    "menu",
                    "Back to Main Menu",
                    action=_back_to_menu,
                ),
            ],
            footer_text="UP/DOWN MOVE   ENTER SELECT   ESC RESUME",
        )
        shell.menu_module.set_toggle_menu(pause_menu)
        self._set_mouse_captured(shell, True)

    def exit(self, shell: "GameShell") -> None:
        shell.menu_module.set_toggle_menu(None)
        if shell.menu_module.is_open:
            shell.menu_module.close()
        self._set_mouse_captured(shell, False)

        renderer = shell.renderer
        for entity in self._entities:
            renderer.unregister_entity(entity)
            if shell.app.ecs.is_alive(entity):
                shell.app.world.destroy_entity(entity)
        self._entities = []
        if self._box_mesh is not None:
            shell.gfx.destroy_mesh(self._box_mesh)
            self._box_mesh = None
        if self._light is not None:
            try:
                renderer.scene.lights.remove(self._light)
            except ValueError:
                pass
            self._light = None
        self._shell = None

    # ------------------------------------------------------------------ update
    @staticmethod
    def _forward(yaw: float, pitch: float) -> np.ndarray:
        cp = math.cos(pitch)
        return np.array(
            [
                math.sin(yaw) * cp,
                math.sin(pitch),
                -math.cos(yaw) * cp,
            ],
            dtype=np.float32,
        )

    def _sync_camera(self, shell: "GameShell") -> None:
        forward = self._forward(self._yaw, self._pitch)
        shell.camera.target = (
            np.asarray(shell.camera.position, dtype=np.float32) + forward
        )

    def _set_mouse_captured(self, shell: "GameShell", captured: bool) -> None:
        if shell.config.headless:
            return
        if self._mouse_captured == captured:
            return
        try:
            shell.app.input.set_mouse_captured(captured)
            self._mouse_captured = captured
        except Exception:
            pass

    def update(self, shell: "GameShell", dt: float) -> None:
        if shell.menu_module.is_open:
            self._set_mouse_captured(shell, False)
            return
        if shell.app.input_blocked:
            return
        self._set_mouse_captured(shell, True)
        input_service = shell.app.input
        if input_service is None:
            return

        dx, dy = input_service.mouse_delta()
        self._yaw += float(dx) * 0.003
        self._pitch = max(-1.4, min(1.4, self._pitch - float(dy) * 0.003))

        forward = self._forward(self._yaw, self._pitch)
        right = np.array(
            [math.cos(self._yaw), 0.0, math.sin(self._yaw)],
            dtype=np.float32,
        )
        move_forward = (
            float(input_service.key_down(engine.Key.W))
            - float(input_service.key_down(engine.Key.S))
        )
        move_right = (
            float(input_service.key_down(engine.Key.D))
            - float(input_service.key_down(engine.Key.A))
        )
        move_up = (
            float(input_service.key_down(engine.Key.SPACE))
            - float(input_service.key_down(engine.Key.LCTRL))
        )
        direction = (
            forward * move_forward
            + right * move_right
            + np.array([0.0, move_up, 0.0], dtype=np.float32)
        )
        length = float(np.linalg.norm(direction))
        if length > 0.0:
            direction = direction / length
            speed = 6.0
            shell.camera.position = (
                np.asarray(shell.camera.position, dtype=np.float32)
                + direction * (speed * max(0.0, float(dt)))
            )
        self._sync_camera(shell)

    # ------------------------------------------------------------------ render
    def render(self, shell: "GameShell", dt: float) -> None:
        shell.menu_module.render(
            shell.renderer.ui_renderer,
            shell.gfx.framebuffer_width,
            shell.gfx.framebuffer_height,
        )


__all__ = ["GameplayState"]
