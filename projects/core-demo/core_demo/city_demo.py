"""Modular-kit city block demo for the Map module.

A flat city plane is built from four streamed chunks. All geometry references
reusable prefabs from a MapKit (building parts/buildings, street decorations,
sign boards and road blocks) rather than duplicating node data.

Run interactively:
    python -m core_demo.city_demo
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
    ShadingModel,
    ShadowSettings,
)

from pymordial_atmosphere import AtmosphereModule, AtmosphereSettings
from pymordial_camera import CameraMode, CameraRig, CameraRigModule
from pymordial_character import CharacterController, CharacterModule, CharacterSettings

from core_demo.main import _capsule_cpu_mesh, _sphere_cpu_mesh
from pymordial_input_actions import (
    ActionBinding,
    ActionMap,
    ActionSet,
    ActionValueType,
    InputActionsModule,
)
from pymordial_map import (
    ChunkDefinition,
    MapAnchor,
    MapComponentRegistry,
    MapDefinition,
    MapKit,
    MapModule,
    RadiusPolicy,
)


def _box(name, position, half_extents, material):
    return engine.SceneNode(
        name=name,
        position=tuple(float(v) for v in position),
        components={
            "shape": {
                "kind": "box",
                "half_extents": tuple(float(v) for v in half_extents),
                "material": material,
            }
        },
    )


def _sphere(name, position, radius, material):
    return engine.SceneNode(
        name=name,
        position=tuple(float(v) for v in position),
        components={
            "shape": {
                "kind": "sphere",
                "radius": float(radius),
                "material": material,
            }
        },
    )


def _capsule(name, position, radius, half_height, material):
    return engine.SceneNode(
        name=name,
        position=tuple(float(v) for v in position),
        components={
            "shape": {
                "kind": "capsule",
                "radius": float(radius),
                "half_height": float(half_height),
                "material": material,
            }
        },
    )


def _building_nodes(
    *,
    half_x: float,
    half_z: float,
    height: float,
    wall_material: str,
    roof_material: str = "roof_dark",
    window_material: str = "window_glass",
) -> list[engine.SceneNode]:
    nodes = [
        _box("body", (0, height / 2, 0), (half_x, height / 2, half_z), wall_material),
        _box(
            "roof",
            (0, height + 0.12, 0),
            (half_x + 0.18, 0.12, half_z + 0.18),
            roof_material,
        ),
        _box(
            "door",
            (0, 0.95, half_z + 0.02),
            (0.45, 0.95, 0.06),
            "door_wood",
        ),
    ]
    floors = max(1, int(height // 1.8))
    for floor_index in range(floors):
        y = 1.4 + floor_index * 1.6
        if y > height - 0.5:
            break
        for x in (-half_x * 0.5, half_x * 0.5):
            nodes.append(
                _box(
                    f"window_{floor_index}_{x}",
                    (x, y, half_z + 0.03),
                    (0.36, 0.42, 0.05),
                    window_material,
                )
            )
    return nodes


def build_city_kit() -> MapKit:
    """Define reusable city-kit prefabs once."""
    kit = MapKit("city_kit")

    # ---- building parts ----
    kit.add_prefab(
        "building_part_wall",
        [_box("wall", (0, 1.5, 0), (1.8, 1.5, 0.12), "brick")],
    )
    kit.add_prefab(
        "building_part_window",
        [
            _box("wall_low", (0, 0.5, 0), (1.8, 0.5, 0.12), "brick"),
            _box("wall_top", (0, 2.5, 0), (1.8, 0.5, 0.12), "brick"),
            _box("pillar_l", (-1.45, 1.5, 0), (0.35, 0.5, 0.12), "brick"),
            _box("pillar_r", (1.45, 1.5, 0), (0.35, 0.5, 0.12), "brick"),
            _box("glass", (0, 1.5, 0.02), (1.1, 0.5, 0.06), "window_glass"),
        ],
    )
    kit.add_prefab(
        "building_part_door",
        [
            _box("wall_l", (-1.25, 1.5, 0), (0.55, 1.5, 0.12), "brick"),
            _box("wall_r", (1.25, 1.5, 0), (0.55, 1.5, 0.12), "brick"),
            _box("wall_top", (0, 2.55, 0), (0.7, 0.45, 0.12), "brick"),
            _box("door", (0, 0.95, 0.02), (0.6, 0.95, 0.06), "door_wood"),
        ],
    )
    kit.add_prefab(
        "building_part_roof",
        [_box("roof", (0, 0.12, 0), (2.0, 0.12, 2.0), "roof_dark")],
    )

    # ---- assembled buildings ----
    kit.add_prefab(
        "building_small",
        _building_nodes(half_x=2.0, half_z=2.0, height=3.4, wall_material="brick"),
    )
    kit.add_prefab(
        "building_tall",
        _building_nodes(half_x=2.0, half_z=2.0, height=6.2, wall_material="concrete"),
    )
    kit.add_prefab(
        "building_shop",
        _building_nodes(half_x=2.2, half_z=2.0, height=3.2, wall_material="brick_alt"),
    )

    # ---- street decorations ----
    kit.add_prefab(
        "lamp_post",
        [
            _box("base", (0, 0.1, 0), (0.25, 0.1, 0.25), "metal"),
            _box("pole", (0, 1.9, 0), (0.08, 1.8, 0.08), "metal"),
            _box("arm", (0.35, 3.65, 0), (0.45, 0.06, 0.06), "metal"),
            _box("lamp", (0.75, 3.5, 0), (0.24, 0.12, 0.24), "lamp_emissive"),
        ],
    )
    kit.add_prefab(
        "bench",
        [
            _box("seat", (0, 0.5, 0), (1.0, 0.08, 0.35), "wood"),
            _box("back", (0, 0.88, -0.3), (1.0, 0.32, 0.08), "wood"),
            _box("leg_l", (-0.8, 0.25, 0), (0.08, 0.25, 0.28), "metal"),
            _box("leg_r", (0.8, 0.25, 0), (0.08, 0.25, 0.28), "metal"),
        ],
    )
    kit.add_prefab(
        "planter",
        [
            _box("planter", (0, 0.25, 0), (0.8, 0.25, 0.5), "concrete"),
            _box("soil", (0, 0.52, 0), (0.7, 0.04, 0.4), "sand_dark"),
            _box("trunk", (0, 1.05, 0), (0.09, 0.55, 0.09), "tree_trunk"),
            _sphere("leaves", (0, 1.95, 0), 0.62, "tree_leaf"),
        ],
    )
    kit.add_prefab(
        "trash_can",
        [
            _box("body", (0, 0.38, 0), (0.2, 0.38, 0.2), "metal"),
            _box("lid", (0, 0.8, 0), (0.23, 0.05, 0.23), "roof_dark"),
        ],
    )

    # ---- sign boards ----
    kit.add_prefab(
        "street_sign",
        [
            _box("pole", (0, 1.4, 0), (0.06, 1.4, 0.06), "metal"),
            _box("board", (0, 2.65, 0), (0.55, 0.2, 0.05), "sign_green"),
            _box("arrow", (0.15, 2.65, 0.06), (0.2, 0.06, 0.02), "sign_yellow"),
        ],
    )
    kit.add_prefab(
        "shop_sign",
        [
            _box("bracket", (0, 3.6, -0.35), (0.08, 0.08, 0.4), "metal"),
            _box("board", (0, 3.55, 0.05), (1.05, 0.32, 0.08), "sign_red"),
            _box("stripe", (0, 3.55, 0.13), (0.75, 0.08, 0.02), "sign_yellow"),
        ],
    )

    # ---- road blocks ----
    kit.add_prefab(
        "barricade",
        [
            _box("board", (0, 0.9, 0), (1.1, 0.2, 0.08), "road_orange"),
            _box("stripe", (0, 0.9, 0.09), (0.7, 0.07, 0.02), "road_white"),
            _box("leg_l", (-0.85, 0.45, 0), (0.08, 0.45, 0.22), "road_white"),
            _box("leg_r", (0.85, 0.45, 0), (0.08, 0.45, 0.22), "road_white"),
        ],
    )
    kit.add_prefab(
        "traffic_cone",
        [
            _capsule("cone", (0, 0.43, 0), 0.17, 0.25, "road_orange"),
            _box("band", (0, 0.46, 0), (0.2, 0.04, 0.2), "road_white"),
            _box("foot", (0, 0.03, 0), (0.28, 0.03, 0.28), "road_orange"),
        ],
    )
    kit.add_prefab(
        "road_block",
        [
            _box("block", (0, 0.45, 0), (1.8, 0.45, 0.45), "concrete"),
            _box("stripe", (0, 0.75, 0.46), (1.3, 0.12, 0.03), "road_orange"),
        ],
    )
    kit.add_prefab(
        "road_stripe",
        [_box("stripe", (0, 0.012, 0), (0.55, 0.012, 0.12), "road_white")],
    )
    kit.add_prefab(
        "ground_tile",
        [
            engine.SceneNode(
                name="tile",
                position=(0, -0.25, 0),
                components={
                    "shape": {
                        "kind": "box",
                        "half_extents": (12.0, 0.25, 12.0),
                        "material": "asphalt",
                        "cast_shadow": False,
                    }
                },
            )
        ],
    )
    return kit


def build_city_definition() -> MapDefinition:
    """Assemble the city block chunks using kit prefab placements."""
    kit = build_city_kit()
    chunks_bounds = {
        "nw": (-24.0, -1.0, -24.0, 0.0, 12.0, 0.0),
        "ne": (0.0, -1.0, -24.0, 24.0, 12.0, 0.0),
        "sw": (-24.0, -1.0, 0.0, 0.0, 12.0, 24.0),
        "se": (0.0, -1.0, 0.0, 24.0, 12.0, 24.0),
    }
    centers = {
        "nw": (-12.0, 0.0, -12.0),
        "ne": (12.0, 0.0, -12.0),
        "sw": (-12.0, 0.0, 12.0),
        "se": (12.0, 0.0, 12.0),
    }
    nodes_by_chunk: dict[str, list[dict]] = {key: [] for key in chunks_bounds}

    def chunk_for(position) -> str:
        x, _y, z = position
        if x < 0.0 and z < 0.0:
            return "nw"
        if x >= 0.0 and z < 0.0:
            return "ne"
        if x < 0.0 and z >= 0.0:
            return "sw"
        return "se"

    def place(prefab, position, *, rotation=(0.0, 0.0, 0.0, 1.0), repeat=None):
        node = {
            "prefab": prefab,
            "position": [float(v) for v in position],
            "rotation": [float(v) for v in rotation],
        }
        if repeat is not None:
            node["repeat"] = repeat
        nodes_by_chunk[chunk_for(position)].append(node)

    # Ground tile per chunk (flat city plane).
    for chunk_id, center in centers.items():
        place("ground_tile", center, repeat=None)

    # Buildings on the four blocks.
    place("building_shop", (-12.0, 0.0, -12.0))
    place("building_tall", (-19.0, 0.0, -18.0))
    place("building_small", (-5.0, 0.0, -18.0))
    place("building_tall", (12.0, 0.0, -12.0))
    place("building_small", (19.0, 0.0, -18.0))
    place("building_shop", (5.0, 0.0, -18.0))
    place("building_shop", (-12.0, 0.0, 12.0))
    place("building_small", (-19.0, 0.0, 18.0))
    place("building_tall", (-5.0, 0.0, 18.0))
    place("building_small", (12.0, 0.0, 12.0))
    place("building_tall", (19.0, 0.0, 18.0))
    place("building_shop", (5.0, 0.0, 18.0))

    # Shop sign boards mounted on shop fronts.
    place("shop_sign", (-12.0, 0.0, -9.85))
    place("shop_sign", (5.0, 0.0, -15.85))
    place("shop_sign", (-12.0, 0.0, 9.85), rotation=(0.0, 1.0, 0.0, 0.0))
    place("shop_sign", (5.0, 0.0, 15.85), rotation=(0.0, 1.0, 0.0, 0.0))

    # Street lamps along the central east-west road.
    for x in (-18.0, -9.0, 0.0, 9.0, 18.0):
        place("lamp_post", (x, 0.0, -4.2))
        place("lamp_post", (x, 0.0, 4.2), rotation=(0.0, 1.0, 0.0, 0.0))

    # Road center line stripes (using repeat, kept inside one chunk each).
    place(
        "road_stripe",
        (-20.0, 0.0, 0.0),
        repeat={"count": 4, "step": [4.0, 0.0, 0.0]},
    )
    place(
        "road_stripe",
        (4.0, 0.0, 0.0),
        repeat={"count": 5, "step": [4.0, 0.0, 0.0]},
    )

    # Street decorations near sidewalk corners / building fronts.
    for position in (
        (-15.5, 0.0, -7.0),
        (-8.0, 0.0, -7.0),
        (8.0, 0.0, -7.0),
        (15.5, 0.0, -7.0),
        (-15.5, 0.0, 7.0),
        (-8.0, 0.0, 7.0),
        (8.0, 0.0, 7.0),
        (15.5, 0.0, 7.0),
    ):
        place("planter", position)
    for position in (
        (-14.0, 0.0, -8.0),
        (14.0, 0.0, -8.0),
        (-14.0, 0.0, 8.0),
        (14.0, 0.0, 8.0),
    ):
        place("bench", position)
    place("trash_can", (-9.0, 0.0, -8.0))
    place("trash_can", (9.0, 0.0, 8.0))

    # Street signs at the central intersection corners.
    for position in ((-3.2, 0.0, -3.2), (3.2, 0.0, -3.2), (-3.2, 0.0, 3.2), (3.2, 0.0, 3.2)):
        place("street_sign", position)

    # Road blocks and traffic cones.
    place("barricade", (-22.0, 0.0, -2.2))
    place("barricade", (22.0, 0.0, 2.2), rotation=(0.0, 1.0, 0.0, 0.0))
    place("road_block", (-10.0, 0.0, 2.6))
    place("road_block", (10.0, 0.0, -2.6))
    for position in (
        (2.2, 0.0, 2.6),
        (-2.2, 0.0, -2.6),
        (7.0, 0.0, 2.2),
        (-7.0, 0.0, -2.2),
    ):
        place("traffic_cone", position)

    chunks = {
        chunk_id: ChunkDefinition(
            chunk_id,
            bounds=bounds,
            nodes=tuple(nodes_by_chunk[chunk_id]),
        )
        for chunk_id, bounds in chunks_bounds.items()
    }
    return MapDefinition(map_id="city_block", chunks=chunks, kit=kit)


# --------------------------------------------------------------------------- #
# Materials + binder
# --------------------------------------------------------------------------- #


def city_materials() -> dict[str, RendererMaterial]:
    return {
        "asphalt": RendererMaterial("asphalt", base_color=(0.07, 0.075, 0.085, 1.0), roughness=0.92),
        "concrete": RendererMaterial("concrete", base_color=(0.55, 0.55, 0.53, 1.0), roughness=0.85),
        "brick": RendererMaterial("brick", base_color=(0.55, 0.25, 0.18, 1.0), roughness=0.82),
        "brick_alt": RendererMaterial("brick_alt", base_color=(0.62, 0.42, 0.28, 1.0), roughness=0.8),
        "roof_dark": RendererMaterial("roof_dark", base_color=(0.16, 0.16, 0.18, 1.0), roughness=0.7),
        "wood": RendererMaterial("wood", base_color=(0.35, 0.22, 0.12, 1.0), roughness=0.82),
        "door_wood": RendererMaterial("door_wood", base_color=(0.28, 0.16, 0.08, 1.0), roughness=0.78),
        "window_glass": RendererMaterial(
            "window_glass", base_color=(0.10, 0.22, 0.32, 1.0), metallic=0.45, roughness=0.12
        ),
        "metal": RendererMaterial("metal", base_color=(0.58, 0.60, 0.64, 1.0), metallic=0.9, roughness=0.25),
        "sand_dark": RendererMaterial("sand_dark", base_color=(0.28, 0.22, 0.16, 1.0), roughness=0.8),
        "tree_trunk": RendererMaterial("tree_trunk", base_color=(0.22, 0.14, 0.08, 1.0), roughness=0.85),
        "tree_leaf": RendererMaterial("tree_leaf", base_color=(0.18, 0.42, 0.18, 1.0), roughness=0.9),
        "lamp_emissive": RendererMaterial(
            "lamp_emissive",
            shading_model=ShadingModel.UNLIT,
            base_color=(0.05, 0.04, 0.02, 1.0),
            emissive=(1.6, 1.2, 0.5),
        ),
        "sign_green": RendererMaterial("sign_green", base_color=(0.08, 0.45, 0.22, 1.0), roughness=0.5),
        "sign_red": RendererMaterial("sign_red", base_color=(0.65, 0.10, 0.08, 1.0), roughness=0.5),
        "sign_yellow": RendererMaterial("sign_yellow", base_color=(0.85, 0.70, 0.12, 1.0), roughness=0.5),
        "road_orange": RendererMaterial("road_orange", base_color=(0.90, 0.36, 0.06, 1.0), roughness=0.7),
        "road_white": RendererMaterial("road_white", base_color=(0.90, 0.90, 0.88, 1.0), roughness=0.7),
    }


def _make_mesh_factory(gfx, renderer):
    box_mesh = renderer.create_box_mesh()
    cache: dict[tuple, object] = {}

    def sphere_mesh():
        mesh = cache.get(("sphere",))
        if mesh is None:
            mesh = gfx.create_mesh_from_cpu(_sphere_cpu_mesh(1.0))
            cache[("sphere",)] = mesh
        return mesh

    def capsule_mesh(radius, half_height):
        key = ("capsule", round(float(radius), 4), round(float(half_height), 4))
        mesh = cache.get(key)
        if mesh is None:
            mesh = gfx.create_mesh_from_cpu(_capsule_cpu_mesh(radius, half_height))
            cache[key] = mesh
        return mesh

    return box_mesh, sphere_mesh, capsule_mesh


def _actions() -> ActionSet:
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
    return ActionSet([gameplay])


def build_city_demo(*, headless: bool = False, width: int = 960, height: int = 540):
    app = engine.Application(engine.AppConfig(name="city-demo", headless=headless))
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
    map_module = MapModule()
    for module in (actions_module, character_module, camera_module, atmosphere, map_module):
        app.add_module_instance(module)

    character = CharacterController(CharacterSettings())
    spawn_position = (0.0, 1.05, 21.0)
    player = character.spawn(app, position=spawn_position)
    character_module.add_character(character)

    renderer_settings = RendererSettings(
        shadow=ShadowSettings(
            resolution=1024,
            cascade_count=2,
            cascade_splits=(32.0,),
            cascade_resolutions=(1024, 1024),
            update_intervals=(1, 1),
            max_distance=120.0,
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
        material = materials.get(value["material"], materials["concrete"])
        renderer.register_entity(
            entity,
            mesh,
            material,
            cast_shadow=bool(value.get("cast_shadow", True)),
        )

    binder = MapComponentRegistry()
    binder.register("shape", bind_shape)

    definition = build_city_definition()
    streamer = map_module.create_streamer(
        app,
        definition,
        policy=RadiusPolicy(
            anchors=[MapAnchor.from_entity(app, player)],
            load_radius=30.0,
            unload_radius=44.0,
            max_active=4,
        ),
        component_binder=binder,
        max_concurrent_loads=2,
    )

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
            position=(0.0, 4.0, 0.0),
            color=(1.0, 0.8, 0.55),
            intensity=4.0,
            radius=16.0,
            cast_shadow=False,
        )
    )

    camera = engine.PerspectiveCamera(
        position=np.array([0.0, 4.0, 27.0], dtype=np.float32),
        target=np.array([0.0, 1.0, 21.0], dtype=np.float32),
        aspect=float(max(gfx.framebuffer_width, 1))
        / float(max(gfx.framebuffer_height, 1)),
        near=0.1,
        far=300.0,
    )
    rig = CameraRig(
        camera=camera,
        ecs=app.ecs,
        target_entity=player,
        distance=7.0,
        pitch=-0.4,
        focus_offset=(0.0, 0.7, 0.0),
    )
    rig.set_actions(actions)
    camera_module.add_rig(rig)
    rig.snap_to_target()

    def _draw(_dt: float) -> None:
        renderer.extract_scene()
        view = renderer.create_view(camera)
        renderer.render_frame(view)

    app.loop.on_render = _draw
    app.start()
    streamer.update(0.0)
    streamer.wait_for_pending(5.0)
    return app, {
        "gfx": gfx,
        "renderer": renderer,
        "definition": definition,
        "map_streamer": streamer,
        "player": player,
        "character": character,
        "kit": definition.kit,
    }


def run(*, headless: bool = False, frames: int | None = None, width: int = 960, height: int = 540):
    app, context = build_city_demo(headless=headless, width=width, height=height)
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
    parser = argparse.ArgumentParser(description="PyMordial modular city block demo")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    args = parser.parse_args(argv)
    run(headless=args.headless, frames=args.frames, width=args.width, height=args.height)


if __name__ == "__main__":
    main()
