"""Phase 0 vertical slice: Saanjh Village.

The village can run standalone (``build_village_game``) or as a reusable
session hosted inside the single-Application launcher (see ``launcher.py``).
"""

from __future__ import annotations

import argparse
import math

import numpy as np

import engine
from engine import Module
from engine.graphics.renderer import (
    FirstPartyRenderer,
    RendererMaterial,
    RendererSettings,
    RenderLight,
    ShadowSettings,
)

from pymordial_atmosphere import AtmosphereModule, AtmosphereSettings
from pymordial_camera import CameraRig, CameraRigModule
from pymordial_character import CharacterController, CharacterModule, CharacterSettings
from pymordial_input_actions import (
    ActionBinding,
    ActionMap,
    ActionSet,
    ActionValueType,
    InputActionsModule,
)
from pymordial_map import (
    MapAnchor,
    MapComponentRegistry,
    MapModule,
    MapStreamer,
    RadiusPolicy,
)
from pymordial_menu import Menu, MenuItem, MenuModule

from masala_odyssey.chapters import Chapter, get_chapter
from masala_odyssey.interactions import Interaction, InteractionManager
from masala_odyssey.meshes import capsule_cpu_mesh, sphere_cpu_mesh
from masala_odyssey.prefabs.village import village_materials
from masala_odyssey.state import WorldState
from masala_odyssey.triggers import AreaTrigger
from masala_odyssey.ui import HudRenderer, masala_menu_theme
from masala_odyssey.ui_art import UIAssets
from masala_odyssey.zones import (
    VILLAGE_REEL_ID,
    VILLAGE_REEL_POSITION,
    VILLAGE_SPAWN_POSITION,
    build_village_definition,
)


# --------------------------------------------------------------------------- #
# Input actions
# --------------------------------------------------------------------------- #


def build_actions() -> ActionSet:
    gameplay = ActionMap("gameplay")
    gameplay.bind(
        "move",
        ActionValueType.AXIS_2D,
        ActionBinding.key_composite(engine.Key.W, engine.Key.S, axis="y"),
        ActionBinding.key_composite(engine.Key.D, engine.Key.A, axis="x"),
        ActionBinding.gamepad_axis(engine.GamepadAxis.LEFT_X),
        ActionBinding.gamepad_axis(engine.GamepadAxis.LEFT_Y),
    )
    gameplay.bind(
        "camera",
        ActionValueType.AXIS_2D,
        ActionBinding.mouse_delta("delta"),
        ActionBinding.gamepad_axis(engine.GamepadAxis.RIGHT_X),
        ActionBinding.gamepad_axis(engine.GamepadAxis.RIGHT_Y),
    )
    gameplay.bind(
        "jump",
        ActionValueType.DIGITAL,
        ActionBinding.key_binding(engine.Key.SPACE),
        ActionBinding.gamepad_button(engine.GamepadButton.SOUTH),
    )
    gameplay.bind(
        "sprint",
        ActionValueType.DIGITAL,
        ActionBinding.key_binding(engine.Key.LSHIFT),
        ActionBinding.gamepad_button(engine.GamepadButton.LEFT_BUMPER),
    )
    gameplay.bind(
        "interact",
        ActionValueType.DIGITAL,
        ActionBinding.key_binding(engine.Key.E),
        ActionBinding.gamepad_button(engine.GamepadButton.WEST),
    )
    return ActionSet([gameplay])


# --------------------------------------------------------------------------- #
# Objective module
# --------------------------------------------------------------------------- #


class VillageObjectiveModule(Module):
    """Spins the reel, shows prompts and completes the village chapter.

    The module is persistent for the lifetime of the Application; a village
    session binds/unbinds its live objects.
    """

    def __init__(self) -> None:
        self._bound = False
        self.state: WorldState | None = None
        self.chapter: Chapter | None = None
        self.character: CharacterController | None = None
        self.actions: ActionSet | None = None
        self.interactions: InteractionManager | None = None
        self.reel_entity = None
        self.reel_mesh = None
        self.reel_material: RendererMaterial | None = None
        self.renderer: FirstPartyRenderer | None = None
        self.pause_menu: MenuModule | None = None
        self.camera_rig = None
        self.reel_id = VILLAGE_REEL_ID
        self.spawn_position = VILLAGE_SPAWN_POSITION
        self.reel_position = VILLAGE_REEL_POSITION
        self.reel_scale = (0.42, 0.42, 0.14)
        self.interaction: Interaction | None = None
        self.elapsed = 0.0
        self.prompt = ""
        self._collected = False
        self._menu_was_open = False

    # ------------------------------------------------------------------ binding
    def bind(
        self,
        *,
        state: WorldState,
        chapter: Chapter,
        character: CharacterController,
        actions: ActionSet,
        interactions: InteractionManager,
        reel_entity,
        reel_mesh,
        reel_material: RendererMaterial,
        renderer: FirstPartyRenderer,
        pause_menu: MenuModule,
        camera_rig,
        spawn_position=VILLAGE_SPAWN_POSITION,
        reel_position=VILLAGE_REEL_POSITION,
        reel_id: str = VILLAGE_REEL_ID,
    ) -> None:
        self.state = state
        self.chapter = chapter
        self.character = character
        self.actions = actions
        self.interactions = interactions
        self.reel_entity = reel_entity
        self.reel_mesh = reel_mesh
        self.reel_material = reel_material
        self.renderer = renderer
        self.pause_menu = pause_menu
        self.camera_rig = camera_rig
        self.reel_id = str(reel_id)
        self.spawn_position = tuple(float(v) for v in spawn_position)
        self.reel_position = tuple(float(v) for v in reel_position)
        self.elapsed = 0.0
        self.prompt = ""
        self._collected = False
        self._menu_was_open = bool(pause_menu.is_open)
        self.interaction = Interaction(
            self.reel_id,
            AreaTrigger(self.reel_id, self.reel_position, radius=3.0),
            "Collect the golden film reel",
            self._collect,
        )
        self.interactions.add(self.interaction)
        self._bound = True

    def unbind(self) -> None:
        self._bound = False
        self.interaction = None
        self.state = None
        self.chapter = None
        self.character = None
        self.actions = None
        self.interactions = None
        self.reel_entity = None
        self.reel_mesh = None
        self.reel_material = None
        self.renderer = None
        self.pause_menu = None
        self.camera_rig = None
        self.prompt = ""
        self._collected = False

    @property
    def title_card_alpha(self) -> float:
        t = self.elapsed
        if t < 0.6:
            return t / 0.6
        if t < 2.8:
            return 1.0
        if t < 3.8:
            return max(0.0, 1.0 - (t - 2.8))
        return 0.0

    def _collect(self) -> None:
        if not self._bound:
            return
        if self._collected or self.state.is_chapter_complete(self.chapter.chapter_id):
            return
        self._collected = True
        self.state.collect_reel(self.reel_id)
        self.state.complete_chapter(self.chapter.chapter_id)
        if self.interaction is not None:
            self.interaction.enabled = False
        self.renderer.unregister_entity(self.reel_entity)
        self.prompt = ""

    def restart_checkpoint(self, app) -> None:
        """Reset the chapter objective and return the player to the spawn."""
        if not self._bound:
            return
        self._collected = False
        self.state.collected_reels.discard(self.reel_id)
        self.state.reset_chapter(self.chapter.chapter_id)
        if self.interaction is not None:
            self.interaction.enabled = True
        self.prompt = ""
        self.elapsed = 0.0

        self.renderer.register_entity(
            self.reel_entity,
            self.reel_mesh,
            self.reel_material,
            cast_shadow=False,
        )
        app.ecs.set_trs(
            self.reel_entity,
            self.reel_position,
            (0.0, 0.0, 0.0, 1.0),
            self.reel_scale,
        )
        if app.physics is not None and self.character.body is not None:
            app.physics.set_body_transform(
                self.character.body, self.spawn_position, (0.0, 0.0, 0.0, 1.0)
            )
            app.physics.set_body_linear_velocity(self.character.body, (0.0, 0.0, 0.0))
        if self.character.entity is not None and app.ecs.is_alive(self.character.entity):
            app.ecs.set_trs(
                self.character.entity,
                self.spawn_position,
                (0.0, 0.0, 0.0, 1.0),
                (1.0, 1.0, 1.0),
            )
        self.camera_rig.snap_to_target()

    # ------------------------------------------------------------------ update
    def on_update(self, app, dt: float) -> None:
        if not self._bound:
            return
        self.elapsed += max(0.0, float(dt))

        menu_open = self.pause_menu.is_open
        if menu_open != self._menu_was_open:
            try:
                if app.input is not None and not getattr(app.config, "headless", False):
                    app.input.set_mouse_captured(not menu_open)
            except Exception:
                pass
            self._menu_was_open = menu_open

        if app.input_blocked:
            self.prompt = ""
            return

        if not self._collected:
            angle = self.elapsed * 1.6
            half = angle * 0.5
            bob = 0.10 * math.sin(self.elapsed * 2.2)
            app.ecs.set_trs(
                self.reel_entity,
                (
                    self.reel_position[0],
                    self.reel_position[1] + bob,
                    self.reel_position[2],
                ),
                (0.0, math.sin(half), 0.0, math.cos(half)),
                self.reel_scale,
            )

        position = self.character.position(app)
        interaction = self.interactions.update(position, self.actions)
        if self._collected or interaction is None:
            self.prompt = ""
        else:
            self.prompt = interaction.prompt


# --------------------------------------------------------------------------- #
# Renderer helpers
# --------------------------------------------------------------------------- #


def _renderer_settings() -> RendererSettings:
    return RendererSettings(
        shadow=ShadowSettings(
            enabled=True,
            cascade_count=2,
            cascade_splits=(32.0,),
            cascade_resolutions=(1024, 1024),
            update_intervals=(1, 1),
            max_distance=110.0,
            filter_mode="pcf",
            cascade_filter_modes=("pcss", "pcf"),
            pcf_kernel=3,
            max_shadowed_spot_lights=1,
            max_shadowed_point_lights=1,
            spot_shadow_resolution=512,
            point_shadow_resolution=256,
            static_shadow_chunk_size=24.0,
            local_shadow_updates_per_frame=0,
        )
    )


def _make_mesh_factory(gfx, renderer: FirstPartyRenderer):
    box_mesh = renderer.create_box_mesh()
    cache: dict[tuple, object] = {}

    def sphere_mesh():
        mesh = cache.get(("sphere",))
        if mesh is None:
            mesh = gfx.create_mesh_from_cpu(sphere_cpu_mesh(1.0))
            cache[("sphere",)] = mesh
        return mesh

    def capsule_mesh(radius: float, half_height: float):
        key = ("capsule", round(float(radius), 4), round(float(half_height), 4))
        mesh = cache.get(key)
        if mesh is None:
            mesh = gfx.create_mesh_from_cpu(
                capsule_cpu_mesh(float(radius), float(half_height))
            )
            cache[key] = mesh
        return mesh

    return box_mesh, sphere_mesh, capsule_mesh


def configure_village_atmosphere(atmosphere: AtmosphereModule, renderer) -> None:
    """Apply the warm sunset sky and bind the atmosphere to a renderer."""
    atmosphere.sky.zenith_color = (0.10, 0.16, 0.42)
    atmosphere.sky.horizon_color = (0.95, 0.48, 0.28)
    atmosphere.sky.ground_color = (0.08, 0.05, 0.06)
    atmosphere.sky.cloud_coverage = 0.45
    atmosphere.sky.cloud_color = (1.0, 0.74, 0.58)
    atmosphere.sky.cloud_shadow_color = (0.35, 0.18, 0.28)
    atmosphere.sky.cloud_scale = 1.6
    atmosphere.sky.sun_color = (1.0, 0.82, 0.5)
    atmosphere.sky.sun_disc_intensity = 4.0
    atmosphere.bind_renderer(renderer)


# --------------------------------------------------------------------------- #
# Pause menu
# --------------------------------------------------------------------------- #


def _build_pause_menu(
    pause_module: MenuModule,
    *,
    on_restart,
    on_back_to_menu,
) -> Menu:
    controls_menu = Menu(
        "CONTROLS",
        [
            MenuItem("move", "Move", description="WASD or left stick"),
            MenuItem("camera", "Look", description="Mouse or right stick"),
            MenuItem("jump", "Jump", description="Space or gamepad South"),
            MenuItem("sprint", "Sprint", description="Left Shift or left bumper"),
            MenuItem("interact", "Interact", description="E or gamepad West"),
            MenuItem(
                "back", "Back", description="Return to pause", action=pause_module.back
            ),
        ],
        footer_text="ESC BACK",
    )
    settings_menu = Menu(
        "SETTINGS",
        [
            MenuItem(
                "controls",
                "Controls",
                description="View keyboard and gamepad bindings",
                submenu=controls_menu,
            ),
            MenuItem(
                "back",
                "Back",
                description="Return to pause menu",
                action=pause_module.back,
            ),
        ],
        footer_text="UP/DOWN MOVE   ENTER SELECT   ESC BACK",
    )
    pause_menu = Menu(
        "PAUSED",
        [
            MenuItem(
                "resume",
                "Resume",
                description="Return to Saanjh Village",
                action=pause_module.close,
            ),
            MenuItem(
                "restart",
                "Restart Checkpoint",
                description="Return to the village entrance and reset the objective",
                action=on_restart,
            ),
            MenuItem(
                "settings",
                "Settings",
                description="Controls and options",
                submenu=settings_menu,
            ),
            MenuItem(
                "back",
                "Back to Main Menu",
                description="Leave the journey",
                action=on_back_to_menu,
            ),
        ],
        footer_text="UP/DOWN MOVE   ENTER SELECT   ESC RESUME",
    )
    return pause_menu


# --------------------------------------------------------------------------- #
# Village session (reusable inside one Application)
# --------------------------------------------------------------------------- #


class VillageSession:
    """One active visit to Saanjh Village inside a running Application."""

    def __init__(
        self,
        app,
        *,
        gfx,
        renderer: FirstPartyRenderer,
        actions: ActionSet,
        character_module: CharacterModule,
        camera_module: CameraRigModule,
        map_module: MapModule,
        atmosphere: AtmosphereModule,
        pause_module: MenuModule,
        objective_module: VillageObjectiveModule,
        ui_assets: UIAssets,
        state: WorldState | None = None,
        chapter: Chapter | None = None,
        on_back_to_menu=None,
    ) -> None:
        self.app = app
        self.gfx = gfx
        self.renderer = renderer
        self.actions = actions
        self.character_module = character_module
        self.camera_module = camera_module
        self.map_module = map_module
        self.atmosphere = atmosphere
        self.pause_module = pause_module
        self.objective_module = objective_module
        self.ui_assets = ui_assets
        self.state = state if state is not None else WorldState(current_chapter="village")
        self.chapter = chapter if chapter is not None else get_chapter("village")
        self._on_back_to_menu = on_back_to_menu
        self._active = True
        self.menu_state = {"back_to_menu": False}

        # --- Player -------------------------------------------------------
        self.character = CharacterController(CharacterSettings())
        self.player = self.character.spawn(app, position=VILLAGE_SPAWN_POSITION)
        self.character.set_actions(actions)
        character_module.add_character(self.character)

        self.materials = village_materials()
        self.box_mesh, self.sphere_mesh, self.capsule_mesh = _make_mesh_factory(
            gfx, renderer
        )

        # --- Chunk binder and streamer -----------------------------------
        materials = self.materials
        box_mesh = self.box_mesh

        def bind_shape(app_, entity, value, node):
            kind = value["kind"]
            pos = tuple(float(v) for v in node.position)
            rot = tuple(float(v) for v in node.rotation)
            if kind == "box":
                half = tuple(float(v) for v in value["half_extents"])
                app_.ecs.set_trs(entity, pos, rot, half)
                collider = engine.ColliderDescription(
                    shape=engine.ColliderShape.BOX, dimensions=half
                )
                mesh = box_mesh
            elif kind == "sphere":
                radius = float(value["radius"])
                app_.ecs.set_trs(entity, pos, rot, (radius, radius, radius))
                collider = engine.ColliderDescription(
                    shape=engine.ColliderShape.SPHERE, dimensions=(radius,)
                )
                mesh = self.sphere_mesh()
            elif kind == "capsule":
                radius = float(value["radius"])
                half_height = float(value["half_height"])
                app_.ecs.set_trs(entity, pos, rot, (1.0, 1.0, 1.0))
                collider = engine.ColliderDescription(
                    shape=engine.ColliderShape.CAPSULE,
                    dimensions=(half_height, radius),
                )
                mesh = self.capsule_mesh(radius, half_height)
            else:
                return
            app_.world.create_body_for_entity(
                entity,
                engine.BodyDescription(
                    body_type=engine.BodyType.STATIC, position=pos, rotation=rot
                ),
                collider,
            )
            material = materials.get(value["material"], materials["earth"])
            renderer.register_entity(
                entity,
                mesh,
                material,
                cast_shadow=bool(value.get("cast_shadow", True)),
            )

        binder = MapComponentRegistry()
        binder.register("shape", bind_shape)

        self.definition = build_village_definition()
        self.streamer: MapStreamer = map_module.create_streamer(
            app,
            self.definition,
            policy=RadiusPolicy(
                anchors=[MapAnchor.from_entity(app, self.player)],
                load_radius=26.0,
                unload_radius=40.0,
                max_active=4,
            ),
            component_binder=binder,
            max_concurrent_loads=2,
        )

        # --- Player avatar ------------------------------------------------
        self.player_mesh = gfx.create_mesh_from_cpu(
            capsule_cpu_mesh(
                self.character.settings.radius, self.character.settings.half_height
            )
        )
        renderer.register_entity(
            self.player,
            self.player_mesh,
            RendererMaterial(
                "hero",
                base_color=(0.95, 0.42, 0.12, 1.0),
                metallic=0.1,
                roughness=0.35,
            ),
        )

        # --- Golden film reel collectible ---------------------------------
        self.reel_entity = app.world.create_entity()
        app.ecs.add_transform(self.reel_entity)
        app.ecs.set_trs(
            self.reel_entity,
            VILLAGE_REEL_POSITION,
            (0.0, 0.0, 0.0, 1.0),
            (0.42, 0.42, 0.14),
        )
        self.reel_mesh = self.sphere_mesh()
        self.reel_material = materials["reel_gold"]
        renderer.register_entity(
            self.reel_entity, self.reel_mesh, self.reel_material, cast_shadow=False
        )

        # --- Warm local light near the well -------------------------------
        self.point_light = RenderLight(
            kind="point",
            position=(0.0, 3.0, -6.0),
            color=(1.0, 0.65, 0.25),
            intensity=3.0,
            radius=12.0,
            cast_shadow=False,
        )
        renderer.register_scene_light(self.point_light)

        # --- Third-person camera ------------------------------------------
        self.camera = engine.PerspectiveCamera(
            position=np.array([0.0, 4.0, 23.0], dtype=np.float32),
            target=np.array([0.0, 1.0, 16.0], dtype=np.float32),
            aspect=float(max(gfx.framebuffer_width, 1))
            / float(max(gfx.framebuffer_height, 1)),
            near=0.1,
            far=300.0,
        )
        self.rig = CameraRig(
            camera=self.camera,
            ecs=app.ecs,
            target_entity=self.player,
            distance=7.0,
            pitch=-0.35,
            focus_offset=(0.0, 0.7, 0.0),
        )
        self.rig.set_actions(actions)
        self.character.set_camera_rig(self.rig)
        camera_module.add_rig(self.rig)
        self.rig.snap_to_target()

        # --- Objective, interactions and HUD ------------------------------
        self.interactions = InteractionManager()
        objective_module.bind(
            state=self.state,
            chapter=self.chapter,
            character=self.character,
            actions=actions,
            interactions=self.interactions,
            reel_entity=self.reel_entity,
            reel_mesh=self.reel_mesh,
            reel_material=self.reel_material,
            renderer=renderer,
            pause_menu=pause_module,
            camera_rig=self.rig,
        )
        self.hud = HudRenderer(self.chapter, assets=ui_assets, total_reels=1)

        def _restart_checkpoint() -> None:
            pause_module.close()
            objective_module.restart_checkpoint(app)

        def _back_to_menu() -> None:
            self.menu_state["back_to_menu"] = True
            pause_module.close()
            if self._on_back_to_menu is not None:
                self._on_back_to_menu()

        self.pause_menu = _build_pause_menu(
            pause_module,
            on_restart=_restart_checkpoint,
            on_back_to_menu=_back_to_menu,
        )
        pause_module.set_toggle_menu(self.pause_menu)

    # ------------------------------------------------------------------ lifecycle
    def load_initial_chunks(self) -> None:
        self.streamer.update(0.0)
        self.streamer.wait_for_pending(5.0)

    def shutdown(self) -> None:
        if not self._active:
            return
        self._active = False
        self.pause_module.set_toggle_menu(None)
        if self.pause_module.is_open:
            self.pause_module.close()
        self.objective_module.unbind()

        try:
            self.character_module.characters.remove(self.character)
        except ValueError:
            pass
        try:
            self.camera_module.rigs.remove(self.rig)
        except ValueError:
            pass

        # Remove renderer registrations for owned entities and chunk entities.
        self.renderer.unregister_entity(self.player)
        self.renderer.unregister_entity(self.reel_entity)
        for chunk in list(self.streamer.chunks.values()):
            for entity in list(chunk.entities):
                self.renderer.unregister_entity(entity)

        self.map_module.streamers.pop(self.definition.map_id, None)
        self.streamer.shutdown()

        for entity in (self.player, self.reel_entity):
            try:
                if self.app.ecs.is_alive(entity):
                    self.app.world.destroy_entity(entity)
            except Exception:
                pass

        try:
            self.renderer.scene.lights.remove(self.point_light)
        except ValueError:
            pass

    # ------------------------------------------------------------------ rendering
    def draw(self) -> None:
        if not self._active:
            return
        width = self.gfx.framebuffer_width
        height = self.gfx.framebuffer_height
        self.pause_module.render(self.renderer.ui_renderer, width, height)
        if not self.pause_module.is_open:
            self.hud.render(
                self.renderer.ui_renderer,
                width,
                height,
                state=self.state,
                prompt=self.objective_module.prompt,
                title_alpha=self.objective_module.title_card_alpha,
            )
        self.renderer.extract_scene()
        view = self.renderer.create_view(self.camera)
        self.renderer.render_frame(view)


# --------------------------------------------------------------------------- #
# Standalone bootstrap (tests / direct village launch)
# --------------------------------------------------------------------------- #


def build_village_game(
    *,
    headless: bool = False,
    width: int = 960,
    height: int = 540,
    display_config=None,
):
    state = WorldState(current_chapter="village")
    chapter = get_chapter("village")

    app = engine.Application(
        engine.AppConfig(name="masala-odyssey-village", headless=headless)
    )
    actions = build_actions()

    app.start_input()
    gfx = app.start_graphics(width=width, height=height, headless=headless)
    if not headless and display_config is not None:
        gfx.apply_display_config(display_config)
    if not headless:
        app.input.set_mouse_captured(True)
    app.start_physics()
    app.start_world()

    actions_module = InputActionsModule(actions)
    character_module = CharacterModule()
    camera_module = CameraRigModule()
    atmosphere = AtmosphereModule(
        AtmosphereSettings(
            sun_elevation=20.0,
            sun_azimuth=38.0,
            sun_light_color=(1.0, 0.72, 0.45),
            sun_light_intensity=3.4,
            sun_light_cast_shadow=True,
        )
    )
    map_module = MapModule()
    pause_module = MenuModule(masala_menu_theme(panel_width=380.0, max_visible_items=5))
    objective_module = VillageObjectiveModule()
    for module in (
        actions_module,
        character_module,
        camera_module,
        atmosphere,
        map_module,
        pause_module,
        objective_module,
    ):
        app.add_module_instance(module)

    renderer = FirstPartyRenderer(gfx, app.ecs, _renderer_settings())
    renderer.initialize()
    configure_village_atmosphere(atmosphere, renderer)
    ui_assets = UIAssets(gfx)

    session = VillageSession(
        app,
        gfx=gfx,
        renderer=renderer,
        actions=actions,
        character_module=character_module,
        camera_module=camera_module,
        map_module=map_module,
        atmosphere=atmosphere,
        pause_module=pause_module,
        objective_module=objective_module,
        ui_assets=ui_assets,
        state=state,
        chapter=chapter,
    )

    def _draw(_dt: float) -> None:
        session.draw()

    app.loop.on_render = _draw
    app.start()
    session.load_initial_chunks()
    return app, {
        "gfx": gfx,
        "renderer": renderer,
        "definition": session.definition,
        "map_streamer": session.streamer,
        "kit": session.definition.kit,
        "player": session.player,
        "character": session.character,
        "state": session.state,
        "chapter": session.chapter,
        "gameplay": objective_module,
        "hud": session.hud,
        "ui_assets": ui_assets,
        "interactions": session.interactions,
        "pause_menu": pause_module,
        "pause_menu_object": session.pause_menu,
        "menu_state": session.menu_state,
        "camera": session.camera,
        "camera_rig": session.rig,
        "atmosphere": atmosphere,
        "actions": actions,
        "session": session,
    }


def run(
    *,
    headless: bool = False,
    frames: int | None = None,
    width: int = 960,
    height: int = 540,
    display_config=None,
):
    app, context = build_village_game(
        headless=headless,
        width=width,
        height=height,
        display_config=display_config,
    )
    latest_display_config = None
    try:
        if frames is None:
            app.run()
        else:
            for _ in range(int(frames)):
                app.step(frame_time=1.0 / 60.0)
    finally:
        latest_display_config = context["gfx"].display_config
        app.shutdown()
    context["display_config"] = latest_display_config
    return context


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Masala Odyssey - Saanjh Village")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    args = parser.parse_args(argv)
    run(headless=args.headless, frames=args.frames, width=args.width, height=args.height)


if __name__ == "__main__":
    main()
