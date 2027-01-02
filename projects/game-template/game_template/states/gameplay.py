"""Gameplay state: streamed showcase map with a third-person test character."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

import engine
from engine.graphics.renderer import RendererMaterial
from pymordial_camera import CameraRig
from pymordial_map import GridNeighborhoodPolicy, MapAnchor
from pymordial_menu import Menu, MenuItem

from game_template.skinned_demo import build_basic_clips, build_procedural_character
from game_template.states.base import GameState
from game_template.world import build_template_map

if TYPE_CHECKING:
    from game_template.shell import GameShell


_COMPONENT = "template:box"
_CHARACTER_ASSET = Path(__file__).resolve().parent.parent / "assets" / "character.glb"
# Local forward axis of the character mesh ("+Z" is the glTF convention).
CHARACTER_FORWARD_AXIS = "+Z"


def _yaw_for_direction(dir_x: float, dir_z: float, forward_axis: str) -> float:
    """Yaw around Y that maps the model's local forward axis to (dir_x, dir_z)."""
    axis = str(forward_axis).upper()
    if axis == "+Z":
        return math.atan2(dir_x, dir_z)
    if axis == "-Z":
        return math.atan2(dir_x, -dir_z)
    if axis == "+X":
        return math.atan2(-dir_z, dir_x)
    if axis == "-X":
        return math.atan2(dir_z, -dir_x)
    raise ValueError(f"Unsupported forward axis '{forward_axis}'")


class GameplayState(GameState):
    """Streamed grid map explored with a third-person character."""

    def __init__(self) -> None:
        self._shell: "GameShell | None" = None
        self._streamer = None
        self._box_mesh = None
        self._materials: dict[tuple, RendererMaterial] = {}
        # Character + FK animation state
        self._entity = None
        self._character_mesh = None
        self._character_material: RendererMaterial | None = None
        self._skeleton = None
        self._clips: dict = {}
        self._anim_time = 0.0
        self._facing_yaw = 0.0
        self._rig: CameraRig | None = None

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
        gfx = shell.gfx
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
        anchor = MapAnchor(lambda: tuple(float(v) for v in shell.camera.position))
        policy = GridNeighborhoodPolicy(
            anchors=[anchor],
            load_radius_cells=1,
            unload_radius_cells=2,
            max_active=20,
        )
        self._streamer = shell.map_module.create_streamer(
            shell.app,
            definition,
            policy=policy,
            max_concurrent_loads=2,
        )
        self._streamer.pin_chunk("0_0")

        def _apply_biome(event=None, trigger=None, streamer=None) -> None:
            params = (streamer or self._streamer).biome_parameters()
            if params:
                shell.atmosphere.set_content_parameters(params)
                shell.atmosphere.apply_quality_profile()

        self._apply_biome = _apply_biome
        self._streamer.add_event_listener("biome_changed", _apply_biome)
        _apply_biome()

        # ---------------------------------------------------------- test character
        self._forward_axis = CHARACTER_FORWARD_AXIS
        if _CHARACTER_ASSET.exists():
            imported = engine.load_gltf_character(_CHARACTER_ASSET)
            skeleton = imported.skeleton
            clips = dict(imported.clips)
            if not clips:
                clips = build_basic_clips(skeleton)
            cpu_mesh = imported.mesh
        else:
            skeleton, clips, cpu_mesh = build_procedural_character()
        self._skeleton = skeleton
        self._clips = clips
        self._character_mesh = gfx.create_mesh_from_cpu(cpu_mesh)
        self._character_material = RendererMaterial(
            "template_character",
            base_color=(0.78, 0.60, 0.45, 1.0),
            roughness=0.65,
        )
        self._anim_time = 0.0
        self._facing_yaw = 0.0
        character = shell.app.world.create_entity()
        shell.app.ecs.add_transform(character)
        # Spawn facing away from the camera (towards -Z).
        initial_yaw = _yaw_for_direction(0.0, -1.0, self._forward_axis)
        initial_half = initial_yaw * 0.5
        shell.app.ecs.set_trs(
            character,
            (0.0, 0.0, 0.0),
            (0.0, math.sin(initial_half), 0.0, math.cos(initial_half)),
            (1.0, 1.0, 1.0),
        )
        initial_clip = clips.get("idle") or next(iter(clips.values()), None)
        initial_palette = engine.Pose(
            skeleton, engine.sample_pose(initial_clip, skeleton, 0.0)
        ).skin_palette()
        renderer.register_entity(
            character,
            self._character_mesh,
            self._character_material,
            skinned=True,
            skin_palette=initial_palette,
        )
        self._entity = character

        # Third-person camera rig follows the character.
        self._rig = CameraRig(
            camera=shell.camera,
            ecs=shell.app.ecs,
            target_entity=character,
            focus_offset=(0.0, 1.2, 0.0),
            distance=6.0,
            yaw=0.0,
            pitch=-0.25,
            actions=shell.input_actions,
            look_action="look",
            sensitivity=1.0,
        )
        self._rig.snap_to_target()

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
        if self._entity is not None:
            shell.renderer.unregister_entity(self._entity)
            if shell.app.ecs.is_alive(self._entity):
                shell.app.world.destroy_entity(self._entity)
            self._entity = None
        if self._character_mesh is not None:
            shell.gfx.destroy_mesh(self._character_mesh)
            self._character_mesh = None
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
        self._rig = None
        self._shell = None

    # ------------------------------------------------------------------ update
    def _select_clip(self, moving: bool):
        if moving and "walk" in self._clips:
            return self._clips["walk"]
        if not moving and "idle" in self._clips:
            return self._clips["idle"]
        return next(iter(self._clips.values()), None)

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

        # Camera look/rig update (look action already scaled for mouse sensitivity).
        if self._rig is not None:
            self._rig.update(dt)

        move_x, move_y = actions.axis2d("move")
        yaw = self._rig.yaw if self._rig is not None else self._facing_yaw
        forward_x = math.sin(yaw)
        forward_z = -math.cos(yaw)
        right_x = math.cos(yaw)
        right_z = math.sin(yaw)
        dir_x = right_x * move_x + forward_x * move_y
        dir_z = right_z * move_x + forward_z * move_y
        mag = math.hypot(dir_x, dir_z)
        if mag > 1.0:
            dir_x /= mag
            dir_z /= mag
            mag = 1.0

        if self._entity is not None and mag > 1e-4:
            speed = 6.0 * (1.6 if actions.held("sprint") else 1.0)
            transform = shell.app.ecs.get_transform(self._entity)
            if transform is not None:
                pos = np.asarray(transform.position, dtype=np.float32)
                pos[0] += dir_x * speed * max(0.0, float(dt))
                pos[2] += dir_z * speed * max(0.0, float(dt))
                entity_yaw = _yaw_for_direction(dir_x, dir_z, self._forward_axis)
                self._facing_yaw = entity_yaw
                half = entity_yaw * 0.5
                shell.app.ecs.set_trs(
                    self._entity,
                    tuple(float(v) for v in pos),
                    (0.0, math.sin(half), 0.0, math.cos(half)),
                    (1.0, 1.0, 1.0),
                )

        # FK animation update + skin palette upload.
        if self._entity is not None and self._skeleton is not None and self._clips:
            self._anim_time += max(0.0, float(dt))
            clip = self._select_clip(mag > 0.05)
            pose = engine.Pose(
                self._skeleton,
                engine.sample_pose(clip, self._skeleton, self._anim_time),
            )
            registration = shell.renderer.registrations.get(self._entity)
            if registration is not None:
                registration["skin_palette"] = pose.skin_palette()

    # ------------------------------------------------------------------ render
    def render(self, shell: "GameShell", dt: float) -> None:
        shell.menu_module.render(
            shell.renderer.ui_renderer,
            shell.gfx.framebuffer_width,
            shell.gfx.framebuffer_height,
        )


__all__ = ["GameplayState"]
