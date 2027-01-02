"""Simple 3D gameplay state: streamed test map with a fly camera."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

import engine
from engine.graphics.renderer import RendererMaterial
from pymordial_map import GridNeighborhoodPolicy, MapAnchor
from pymordial_menu import Menu, MenuItem

from game_template.states.base import GameState
from game_template.world import build_template_map

if TYPE_CHECKING:
    from game_template.shell import GameShell


_COMPONENT = "template:box"


class GameplayState(GameState):
    """Streamed grid map viewed with a simple fly camera."""

    def __init__(self) -> None:
        self._shell: "GameShell | None" = None
        self._streamer = None
        self._box_mesh = None
        self._materials: dict[tuple, RendererMaterial] = {}
        self._yaw = 0.0
        self._pitch = -0.35

    # ------------------------------------------------------------------ setup
    def enter(self, shell: "GameShell") -> None:
        self._shell = shell
        shell.app.set_paused(False)
        if getattr(shell, "input_actions", None) is not None:
            shell.input_actions.set_context_stack(["gameplay"])
        if getattr(shell, "atmosphere", None) is not None:
            shell.atmosphere.set_sky_enabled(True)
        shell.app.start_world()
        renderer = shell.renderer
        self._materials = {}
        self._box_mesh = renderer.create_box_mesh()

        def _bind_box(app, entity, value, node) -> None:
            color = tuple(
                float(c) for c in value.get("color", (0.7, 0.7, 0.7, 1.0))
            )
            roughness = float(value.get("roughness", 0.6))
            key = (color, roughness)
            material = self._materials.get(key)
            if material is None:
                material = RendererMaterial(
                    f"map_box_{len(self._materials)}",
                    base_color=color,
                    roughness=roughness,
                )
                self._materials[key] = material
            renderer.register_entity(
                entity,
                self._box_mesh,
                material,
                cast_shadow=bool(value.get("cast_shadow", True)),
            )

        def _unbind_box(app, entity, value, node) -> None:
            renderer.unregister_entity(entity)

        shell.map_module.register_component(
            _COMPONENT, _bind_box, detach=_unbind_box
        )

        definition = build_template_map()
        anchor = MapAnchor(
            lambda: tuple(float(v) for v in shell.camera.position)
        )
        policy = GridNeighborhoodPolicy(
            anchors=[anchor],
            load_radius_cells=1,
            unload_radius_cells=2,
            max_active=12,
        )
        self._streamer = shell.map_module.create_streamer(
            shell.app,
            definition,
            policy=policy,
            max_concurrent_loads=2,
        )
        self._streamer.pin_chunk("0_0")

        # Biomes drive the atmosphere: cell biomes + trigger biome overrides.
        def _apply_biome(event=None, trigger=None, streamer=None) -> None:
            params = (streamer or self._streamer).biome_parameters()
            if params:
                shell.atmosphere.set_content_parameters(params)
                shell.atmosphere.apply_quality_profile()

        self._apply_biome = _apply_biome
        self._streamer.add_event_listener("biome_changed", _apply_biome)
        _apply_biome()

        self._yaw = 0.0
        self._pitch = -0.12
        shell.camera.position = np.array([0.0, 6.0, 12.0], dtype=np.float32)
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

    def exit(self, shell: "GameShell") -> None:
        shell.app.set_paused(False)
        shell.menu_module.set_toggle_menu(None)
        if shell.menu_module.is_open:
            shell.menu_module.close()
        # Shut the streamer down first so detach hooks can still unbind the
        # renderer before the component binder is removed.
        if self._streamer is not None:
            map_id = self._streamer.definition.map_id
            self._streamer.shutdown()
            shell.map_module.streamers.pop(map_id, None)
            self._streamer = None
        shell.map_module.unregister_component(_COMPONENT)
        if self._box_mesh is not None:
            shell.gfx.destroy_mesh(self._box_mesh)
            self._box_mesh = None
        self._materials = {}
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

    def update(self, shell: "GameShell", dt: float) -> None:
        actions = shell.input_actions
        if shell.menu_module.is_open:
            if not actions.has_context("menu"):
                actions.push_context("menu")
            shell.app.set_paused(True)
            return
        if actions.has_context("menu"):
            actions.pop_context("menu")
        shell.app.set_paused(False)
        if shell.app.input_blocked:
            return
        input_service = shell.app.input
        if input_service is None:
            return

        look_x, look_y = actions.axis2d("look")
        if not shell.config.headless and not input_service.mouse_captured:
            # Window unfocused or a debug menu temporarily released capture.
            look_x = 0.0
            look_y = 0.0
        self._yaw += float(look_x)
        self._pitch = max(-1.4, min(1.4, self._pitch - float(look_y)))

        forward = self._forward(self._yaw, self._pitch)
        right = np.array(
            [math.cos(self._yaw), 0.0, math.sin(self._yaw)],
            dtype=np.float32,
        )
        move_x, move_y = actions.axis2d("move")
        move_up = actions.axis("up_down")
        direction = (
            forward * move_y
            + right * move_x
            + np.array([0.0, move_up, 0.0], dtype=np.float32)
        )
        length = float(np.linalg.norm(direction))
        if length > 0.0:
            direction = direction / length
            speed = 12.0
            if actions.held("sprint"):
                speed *= 1.8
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
