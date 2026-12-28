"""Small medieval town built from the modular kit, loaded all at once.

No map streaming: every prefab placement is expanded and instantiated at
startup through the same MapKit/MapComponentRegistry pipeline.

Run interactively:
    python -m core_demo.town_demo
"""

from __future__ import annotations

import argparse

import numpy as np

import engine
from engine.graphics.renderer import (
    FirstPartyRenderer,
    RendererMaterial,
    RendererSettings,
    RenderLight,
    ShadowSettings,
)

from pymordial_atmosphere import AtmosphereModule, AtmosphereSettings
from pymordial_camera import CameraMode, CameraRig, CameraRigModule
from pymordial_character import CharacterController, CharacterModule, CharacterSettings
from pymordial_input_actions import InputActionsModule
from pymordial_map import (
    ChunkDefinition,
    MapComponentRegistry,
    MapDefinition,
)

from core_demo.city_demo import (
    _actions,
    _capsule_cpu_mesh,
    _make_mesh_factory,
    build_city_kit,
    city_materials,
)
from core_demo.menus import attach_pause_menu


def build_town_definition() -> MapDefinition:
    """Build the entire small town as one non-streamed map definition."""
    kit = build_city_kit()
    nodes: list[dict] = []

    def place(prefab, position, *, rotation=(0.0, 0.0, 0.0, 1.0), repeat=None):
        node = {
            "prefab": prefab,
            "position": [float(v) for v in position],
            "rotation": [float(v) for v in rotation],
        }
        if repeat is not None:
            node["repeat"] = repeat
        nodes.append(node)

    # 72 x 72 flat cobblestone plane (3 x 3 ground tiles).
    for gx in (-24.0, 0.0, 24.0):
        for gz in (-24.0, 0.0, 24.0):
            place("ground_tile", (gx, 0.0, gz))

    # Central square centrepiece and market.
    place("well", (0.0, 0.0, 0.0))
    place("market_stall", (-6.0, 0.0, 6.0))
    place("market_stall", (6.0, 0.0, 6.0), rotation=(0.0, 1.0, 0.0, 0.0))
    place("market_stall", (-6.0, 0.0, -6.0), rotation=(0.0, 1.0, 0.0, 0.0))
    place("quest_board", (-9.5, 0.0, -2.0))
    place("banner_pole", (-10.0, 0.0, 10.0))
    place("banner_pole", (10.0, 0.0, 10.0))
    place("banner_pole", (-10.0, 0.0, -10.0))
    place("banner_pole", (10.0, 0.0, -10.0))

    # Buildings around the town.
    place("tavern", (-26.0, 0.0, -16.0))
    place("house_timber", (-17.0, 0.0, -24.0))
    place("guard_tower", (-30.0, 0.0, -28.0))
    place("house_stone", (-26.0, 0.0, 0.0))
    place("house_small", (-24.0, 0.0, 16.0))
    place("house_timber", (-14.0, 0.0, 24.0))
    place("guard_tower", (-30.0, 0.0, 28.0))

    place("house_timber", (0.0, 0.0, -24.0))
    place("house_stone", (14.0, 0.0, -24.0))
    place("tavern", (26.0, 0.0, -16.0))
    place("guard_tower", (30.0, 0.0, -28.0))
    place("house_timber", (26.0, 0.0, 0.0))
    place("house_stone", (24.0, 0.0, 16.0))
    place("tavern", (14.0, 0.0, 24.0))
    place("house_small", (0.0, 0.0, 24.0))
    place("house_small", (30.0, 0.0, 26.0))

    # Hanging signs near taverns / shops.
    place("tavern_sign", (-26.0, 0.0, -13.85))
    place("tavern_sign", (26.0, 0.0, -13.85))
    place("tavern_sign", (14.0, 0.0, 21.85), rotation=(0.0, 1.0, 0.0, 0.0))
    place("merchant_sign", (-17.0, 0.0, -21.85))
    place("merchant_sign", (14.0, 0.0, -21.85))
    place("merchant_sign", (24.0, 0.0, 13.85), rotation=(0.0, 1.0, 0.0, 0.0))

    # Streets: torch posts and cobble markers.
    for x in (-28.0, -18.0, -8.0, 8.0, 18.0, 28.0):
        place("torch_post", (x, 0.0, -4.2))
        place("torch_post", (x, 0.0, 4.2), rotation=(0.0, 1.0, 0.0, 0.0))
    for z in (-20.0, -12.0, 12.0, 20.0):
        place("torch_post", (-4.2, 0.0, z))
        place("torch_post", (4.2, 0.0, z), rotation=(0.0, 1.0, 0.0, 0.0))
    place(
        "cobble_stripe",
        (-28.0, 0.0, 0.0),
        repeat={"count": 15, "step": [4.0, 0.0, 0.0]},
    )

    # Street decorations and props.
    for x in (-12.0, 12.0):
        for z in (-12.0, 12.0):
            place("torch_post", (x, 0.0, z))
    for position in ((-9.0, 0.0, 8.0), (-8.2, 0.0, 8.4), (8.6, 0.0, 8.4), (9.4, 0.0, 8.0)):
        place("barrel", position)
    for position in ((-8.0, 0.0, -8.5), (-7.2, 0.0, -8.8), (8.0, 0.0, -8.6)):
        place("crate", position)
    place("hay_bale", (16.0, 0.0, -8.5))
    place("hay_bale", (17.0, 0.0, -8.3))
    place("wooden_fence", (-18.0, 0.0, 9.0))
    place("wooden_fence", (-18.0, 0.0, 11.0))
    place("wooden_fence", (18.0, 0.0, -10.0))

    # Road signs and town-gate blocks.
    for position in ((-3.2, 0.0, -3.2), (3.2, 0.0, -3.2), (-3.2, 0.0, 3.2), (3.2, 0.0, 3.2)):
        place("road_sign", position)
    place("wood_barricade", (-32.0, 0.0, -2.2))
    place("wood_barricade", (32.0, 0.0, 2.2), rotation=(0.0, 1.0, 0.0, 0.0))
    place("stone_barricade", (-14.0, 0.0, 2.6))
    place("stone_barricade", (14.0, 0.0, -2.6))
    place("spike_barrier", (2.2, 0.0, 2.6))
    place("spike_barrier", (-2.2, 0.0, -2.6))

    return MapDefinition(
        map_id="small_town",
        chunks={
            "town": ChunkDefinition(
                "town",
                bounds=(-40.0, -1.0, -40.0, 40.0, 16.0, 40.0),
                nodes=tuple(nodes),
            )
        },
        kit=kit,
    )


def _instantiate_scene(app, scene, binder) -> list:
    ecs = app.ecs
    created = []

    def visit(node, parent):
        entity = app.world.create_entity()
        ecs.add_transform(entity)
        ecs.set_trs(entity, node.position, node.rotation, node.scale)
        if parent is not None:
            ecs.set_parent(entity, parent)
        binder(app, entity, node)
        created.append(entity)
        for child in node.children:
            visit(child, entity)

    for node in scene.nodes:
        visit(node, None)
    return created


def build_town_demo(*, headless: bool = False, width: int = 960, height: int = 540):
    app = engine.Application(engine.AppConfig(name="town-demo", headless=headless))
    actions = _actions()

    app.start_input()
    gfx = app.start_graphics(width=width, height=height, headless=headless)
    if not headless:
        app.input.set_mouse_captured(True)
    app.start_physics()
    app.start_world()

    actions_module = InputActionsModule(actions)
    character_module = CharacterModule()
    camera_module = CameraRigModule()
    atmosphere = AtmosphereModule(AtmosphereSettings(sun_elevation=42.0, sun_azimuth=25.0))
    for module in (actions_module, character_module, camera_module, atmosphere):
        app.add_module_instance(module)

    character = CharacterController(CharacterSettings())
    spawn_position = (0.0, 1.05, 29.0)
    player = character.spawn(app, position=spawn_position)
    character_module.add_character(character)

    renderer_settings = RendererSettings(
        shadow=ShadowSettings(
            enabled=True,
            cascade_count=2,
            cascade_splits=(32.0,),
            cascade_resolutions=(1024, 1024),
            update_intervals=(1, 1),
            max_distance=140.0,
            filter_mode="pcf",
            cascade_filter_modes=("pcss", "pcf"),
            pcf_kernel=3,
            max_shadowed_spot_lights=2,
            max_shadowed_point_lights=1,
            spot_shadow_resolution=512,
            point_shadow_resolution=256,
            static_shadow_chunk_size=24.0,
            local_shadow_updates_per_frame=0,
        )
    )
    renderer = FirstPartyRenderer(gfx, app.ecs, renderer_settings)
    renderer.initialize()
    materials = city_materials()
    box_mesh, sphere_mesh, capsule_mesh = _make_mesh_factory(gfx, renderer)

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
            mesh = sphere_mesh()
        elif kind == "capsule":
            radius = float(value["radius"])
            half_height = float(value["half_height"])
            app_.ecs.set_trs(entity, pos, rot, (1.0, 1.0, 1.0))
            collider = engine.ColliderDescription(
                shape=engine.ColliderShape.CAPSULE,
                dimensions=(half_height, radius),
            )
            mesh = capsule_mesh(radius, half_height)
        else:
            return
        app_.world.create_body_for_entity(
            entity,
            engine.BodyDescription(
                body_type=engine.BodyType.STATIC, position=pos, rotation=rot
            ),
            collider,
        )
        material = materials.get(value["material"], materials["stone_wall"])
        renderer.register_entity(
            entity,
            mesh,
            material,
            cast_shadow=bool(value.get("cast_shadow", True)),
        )

    binder = MapComponentRegistry()
    binder.register("shape", bind_shape)

    # Load the entire town at once (no streaming).
    definition = build_town_definition()
    scene = definition.load_chunk_scene("town")
    town_entities = _instantiate_scene(app, scene, binder)

    player_mesh = gfx.create_mesh_from_cpu(
        _capsule_cpu_mesh(character.settings.radius, character.settings.half_height)
    )
    renderer.register_entity(
        player,
        player_mesh,
        RendererMaterial("player", base_color=(0.95, 0.55, 0.12, 1.0), roughness=0.35),
    )

    atmosphere.sky.zenith_color = (0.06, 0.18, 0.46)
    atmosphere.sky.horizon_color = (0.60, 0.72, 0.90)
    atmosphere.sky.ground_color = (0.03, 0.035, 0.04)
    atmosphere.sky.cloud_coverage = 0.35
    atmosphere.bind_renderer(renderer)

    renderer.register_scene_light(
        RenderLight(
            kind="point",
            position=(0.0, 3.5, 0.0),
            color=(1.0, 0.72, 0.4),
            intensity=4.0,
            radius=18.0,
            cast_shadow=True,
        )
    )

    camera = engine.PerspectiveCamera(
        position=np.array([0.0, 4.0, 34.0], dtype=np.float32),
        target=np.array([0.0, 1.0, 29.0], dtype=np.float32),
        aspect=float(max(gfx.framebuffer_width, 1))
        / float(max(gfx.framebuffer_height, 1)),
        near=0.1,
        far=300.0,
    )
    rig = CameraRig(
        camera=camera,
        ecs=app.ecs,
        target_entity=player,
        distance=7.5,
        pitch=-0.4,
        focus_offset=(0.0, 0.7, 0.0),
    )
    rig.set_actions(actions)
    camera_module.add_rig(rig)
    rig.snap_to_target()

    menu_state = {"back_to_menu": False}

    def _back_to_menu() -> None:
        menu_state["back_to_menu"] = True
        app.loop.stop()

    pause_menu = attach_pause_menu(app, on_back=_back_to_menu)

    def _draw(_dt: float) -> None:
        pause_menu.render(
            renderer.ui_renderer,
            gfx.framebuffer_width,
            gfx.framebuffer_height,
        )
        renderer.extract_scene()
        view = renderer.create_view(camera)
        renderer.render_frame(view)

    app.loop.on_render = _draw
    app.start()
    return app, {
        "gfx": gfx,
        "renderer": renderer,
        "definition": definition,
        "scene": scene,
        "entities": town_entities,
        "player": player,
        "character": character,
        "kit": definition.kit,
        "pause_menu": pause_menu,
        "menu_state": menu_state,
    }


def run(*, headless: bool = False, frames: int | None = None, width: int = 960, height: int = 540):
    app, context = build_town_demo(headless=headless, width=width, height=height)
    try:
        if frames is None:
            app.run()
        else:
            for _ in range(int(frames)):
                app.step(frame_time=1.0 / 60.0)
    finally:
        app.shutdown()
    return context


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="PyMordial modular medieval town demo")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    args = parser.parse_args(argv)
    run(headless=args.headless, frames=args.frames, width=args.width, height=args.height)


if __name__ == "__main__":
    main()
