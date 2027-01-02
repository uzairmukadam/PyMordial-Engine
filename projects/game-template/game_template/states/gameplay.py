"""Gameplay state: streamed showcase map with a third-person test character."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

import engine
from engine.graphics.renderer import RendererMaterial
from pymordial_camera import CameraRig
from pymordial_character import AnimationPlayer
from pymordial_map import GridNeighborhoodPolicy, MapAnchor
from engine.animation import AnimationClip
from pymordial_menu import Menu, MenuItem

from game_template.skinned_demo import build_basic_clips, build_procedural_character
from game_template.states.base import GameState
from game_template.world import build_template_map

if TYPE_CHECKING:
    from game_template.shell import GameShell


_COMPONENT = "template:box"
_ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
# Prefer an asset with uncompressed animation clips.
_CHARACTER_ASSETS = (
    _ASSETS_DIR / "character.glb",
    _ASSETS_DIR / "humanoid_motions.glb",
)
# Pre-baked compact library (Quaternius UAL 1 + 2 clips retargeted to the
# template character skeleton). Faster than decoding the 40 MB source GLBs.
_CLIP_LIBRARY = _ASSETS_DIR / "animation_library.json"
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
        self._anim_player: AnimationPlayer | None = None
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
        character_asset = next(
            (path for path in _CHARACTER_ASSETS if path.exists()), None
        )
        clips: dict = {}
        if character_asset is not None:
            imported = engine.load_gltf_character(character_asset)
            skeleton = imported.skeleton
            cpu_mesh = imported.mesh
            # Quaternius Universal Animation Library (UAL 1 + 2) is the only
            # locomotion source. Fast path: pre-baked compact clip library.
            if _CLIP_LIBRARY.exists():
                try:
                    import json

                    payload = json.loads(_CLIP_LIBRARY.read_text(encoding="utf-8"))
                    for clip_name, clip_data in (payload.get("clips") or {}).items():
                        clips[str(clip_name)] = AnimationClip.from_dict(clip_data)
                except Exception:
                    pass
            if not clips:
                ual_paths = [
                    path
                    for path in (_ASSETS_DIR / "ual1.glb", _ASSETS_DIR / "ual2.glb")
                    if path.exists()
                ]
                if ual_paths:
                    try:
                        clips.update(engine.load_animation_packs(skeleton, ual_paths))
                    except Exception:
                        pass
            # Normalise clip naming to the template's canonical clip names.
            for canonical, aliases in (
                ("idle", ("Idle_Loop", "idle-loop", "idle-a", "idle")),
                ("walk", ("Walk_Loop", "walk-loop", "walk")),
                ("sprint", ("Sprint_Loop", "run-loop", "sprint")),
                ("jog", ("Jog_Fwd_Loop", "jog-loop")),
                ("strafe_left", ("Walk_L_Loop", "strafe_left")),
                ("strafe_right", ("Walk_R_Loop", "strafe_right")),
                ("turn_left_90", ("Turn90_L", "turn_left_90")),
                ("turn_right_90", ("Turn90_R", "turn_right_90")),
                ("turn_left_180", ("Turn180_L", "turn_left_180")),
                ("turn_right_180", ("Turn180_R", "turn_right_180")),
            ):
                if canonical not in clips:
                    for alias in aliases:
                        if alias in clips:
                            clips[canonical] = clips[alias]
                            break
            if "idle" not in clips or "walk" not in clips:
                basic = build_basic_clips(skeleton)
                clips.setdefault("idle", basic.get("idle"))
                clips.setdefault("walk", basic.get("walk"))
                clips = {k: v for k, v in clips.items() if v is not None}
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
        self._anim_player = AnimationPlayer(skeleton, clips)
        initial_clip_name = (
            "idle" if "idle" in clips else (next(iter(clips), None))
        )
        if initial_clip_name is not None:
            self._anim_player.play(initial_clip_name)
        self._facing_yaw = _yaw_for_direction(0.0, -1.0, self._forward_axis)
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
        initial_palette = self._anim_player.skin_palette()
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
        self._anim_player = None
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

        moving = mag > 1e-4
        facing_target = _yaw_for_direction(
            forward_x, forward_z, self._forward_axis
        )
        delta_yaw = math.atan2(
            math.sin(facing_target - self._facing_yaw),
            math.cos(facing_target - self._facing_yaw),
        )
        turning = not moving and abs(delta_yaw) > 0.35

        if self._entity is not None:
            speed = 6.0 * (1.6 if actions.held("sprint") else 1.0)
            transform = shell.app.ecs.get_transform(self._entity)
            if transform is not None:
                pos = np.asarray(transform.position, dtype=np.float32)
                if moving:
                    pos[0] += dir_x * speed * max(0.0, float(dt))
                    pos[2] += dir_z * speed * max(0.0, float(dt))
                    # Face camera forward; strafe clips handle lateral movement.
                    self._facing_yaw = facing_target
                elif turning:
                    max_step = 5.0 * max(0.0, float(dt))
                    self._facing_yaw += max(-max_step, min(max_step, delta_yaw))
                half = self._facing_yaw * 0.5
                shell.app.ecs.set_trs(
                    self._entity,
                    tuple(float(v) for v in pos),
                    (0.0, math.sin(half), 0.0, math.cos(half)),
                    (1.0, 1.0, 1.0),
                )

        # Animation playback with crossfade + skin palette upload.
        player = self._anim_player
        if self._entity is not None and player is not None and self._clips:
            desired = None
            if moving:
                sprinting = actions.held("sprint")
                if sprinting and "sprint" in self._clips:
                    desired = "sprint"
                elif "walk" in self._clips:
                    desired = "walk"
            elif turning:
                if abs(delta_yaw) > math.pi * 0.5:
                    desired = "turn_left_180" if delta_yaw > 0 else "turn_right_180"
                else:
                    desired = "turn_left_90" if delta_yaw > 0 else "turn_right_90"
            if desired is None or desired not in self._clips:
                desired = "idle" if "idle" in self._clips else player.current_name
            if desired is not None and player.current_name != desired:
                player.play(desired, blend=0.2)
            player.update(max(0.0, float(dt)))
            registration = shell.renderer.registrations.get(self._entity)
            if registration is not None:
                registration["skin_palette"] = player.skin_palette()

    # ------------------------------------------------------------------ render
    def render(self, shell: "GameShell", dt: float) -> None:
        shell.menu_module.render(
            shell.renderer.ui_renderer,
            shell.gfx.framebuffer_width,
            shell.gfx.framebuffer_height,
        )


__all__ = ["GameplayState"]
