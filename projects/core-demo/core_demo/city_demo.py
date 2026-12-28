"""Medieval village quarter demo for the Map module.

A flat medieval square is built from four streamed chunks. All geometry
references reusable prefabs from a MapKit (building parts/buildings, street
decorations, sign boards and road blocks) rather than duplicating node data.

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

from core_demo.menus import attach_pause_menu

from core_demo.main import _capsule_cpu_mesh, _sphere_cpu_mesh


def _box(name, position, half_extents, material, *, rotation=None):
    node = engine.SceneNode(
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
    if rotation is not None:
        node.rotation = tuple(float(v) for v in rotation)
    return node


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


def _house_nodes(
    *,
    half_x: float,
    half_z: float,
    height: float,
    wall_material: str,
    roof_material: str,
    timber: bool,
    chimney: bool = True,
) -> list[engine.SceneNode]:
    """Medieval house: stone foundation, plaster/stone body, timber frame, roof."""
    nodes = [
        _box(
            "foundation",
            (0, 0.35, 0),
            (half_x + 0.06, 0.35, half_z + 0.06),
            "stone_wall",
        ),
        _box(
            "body",
            (0, 0.7 + (height - 0.7) / 2, 0),
            (half_x, (height - 0.7) / 2, half_z),
            wall_material,
        ),
        _box(
            "roof",
            (0, height + 0.18, 0),
            (half_x + 0.3, 0.18, half_z + 0.3),
            roof_material,
        ),
        _box("ridge", (0, height + 0.42, 0), (half_x + 0.1, 0.08, 0.12), "timber"),
        _box(
            "door",
            (0, 0.95, half_z + 0.035),
            (0.45, 0.95, 0.07),
            "door_wood",
        ),
    ]
    if timber:
        front_z = half_z + 0.02
        for x in (-half_x + 0.12, 0.0, half_x - 0.12):
            nodes.append(
                _box(
                    f"timber_post_{x}",
                    (x, 0.7 + (height - 0.7) / 2, front_z),
                    (0.08, (height - 0.7) / 2, 0.05),
                    "timber",
                )
            )
        for y in (0.75, height * 0.55, height - 0.05):
            nodes.append(
                _box(
                    f"timber_beam_{y}",
                    (0, y, front_z + 0.01),
                    (half_x, 0.08, 0.05),
                    "timber",
                )
            )
    floors = max(1, int(height // 1.7))
    for floor_index in range(floors):
        y = 1.45 + floor_index * 1.55
        if y > height - 0.6:
            break
        for x in (-half_x * 0.55, half_x * 0.55):
            if floor_index == 0 and abs(x) < 0.8:
                continue
            nodes.append(
                _box(
                    f"window_{floor_index}_{x}",
                    (x, y, half_z + 0.04),
                    (0.32, 0.42, 0.05),
                    "window_glass",
                )
            )
    if chimney:
        nodes.append(
            _box(
                "chimney",
                (half_x * 0.55, height - 0.1, -half_z * 0.45),
                (0.22, 0.9, 0.22),
                "stone_wall",
            )
        )
    return nodes


def _watchtower_nodes(half: float, height: float) -> list[engine.SceneNode]:
    nodes = [
        _box("body", (0, height / 2, 0), (half, height / 2, half), "stone_wall"),
        _box("base", (0, 0.35, 0), (half + 0.15, 0.35, half + 0.15), "stone_dark"),
        _box("top_band", (0, height, 0), (half + 0.18, 0.2, half + 0.18), "stone_dark"),
        _box("door", (0, 0.95, half + 0.04), (0.45, 0.95, 0.08), "door_wood"),
    ]
    for x in (-half + 0.3, 0.0, half - 0.3):
        for z in (-half + 0.3, half - 0.3):
            nodes.append(
                _box(
                    f"merlon_{x}_{z}",
                    (x, height + 0.48, z),
                    (0.28, 0.3, 0.28),
                    "stone_dark",
                )
            )
    for x in (-half + 0.3, half - 0.3):
        nodes.append(
            _box(f"merlon_side_{x}", (x, height + 0.48, 0), (0.28, 0.3, 0.28), "stone_dark")
        )
    for y in (height * 0.45, height * 0.75):
        nodes.append(
            _box(f"slit_{y}", (0, y, half + 0.04), (0.12, 0.42, 0.05), "window_glass")
        )
    return nodes


def build_city_kit() -> MapKit:
    """Define the medieval village kit: parts, buildings, decoration, signs, blocks."""
    kit = MapKit("medieval_kit")

    # ---- building parts ----
    kit.add_prefab(
        "building_part_wall",
        [_box("wall", (0, 1.5, 0), (1.8, 1.5, 0.14), "stone_wall")],
    )
    kit.add_prefab(
        "building_part_timber",
        [
            _box("plaster", (0, 1.5, 0), (1.8, 1.5, 0.10), "plaster"),
            _box("beam_l", (-1.7, 1.5, 0.12), (0.12, 1.5, 0.06), "timber"),
            _box("beam_r", (1.7, 1.5, 0.12), (0.12, 1.5, 0.06), "timber"),
            _box("beam_bottom", (0, 0.12, 0.12), (1.8, 0.12, 0.06), "timber"),
            _box("beam_top", (0, 2.88, 0.12), (1.8, 0.12, 0.06), "timber"),
            _box("brace", (0, 1.5, 0.13), (0.08, 1.4, 0.05), "timber"),
        ],
    )
    kit.add_prefab(
        "building_part_window",
        [
            _box("wall_low", (0, 0.45, 0), (1.8, 0.45, 0.14), "stone_wall"),
            _box("wall_top", (0, 2.55, 0), (1.8, 0.45, 0.14), "stone_wall"),
            _box("pillar_l", (-1.45, 1.5, 0), (0.35, 0.6, 0.14), "stone_wall"),
            _box("pillar_r", (1.45, 1.5, 0), (0.35, 0.6, 0.14), "stone_wall"),
            _box("shutter_l", (-0.62, 1.5, 0.05), (0.5, 0.5, 0.05), "timber"),
            _box("shutter_r", (0.62, 1.5, 0.05), (0.5, 0.5, 0.05), "timber"),
            _box("window", (0, 1.5, 0.02), (0.55, 0.5, 0.06), "window_glass"),
        ],
    )
    kit.add_prefab(
        "building_part_door",
        [
            _box("wall_l", (-1.25, 1.5, 0), (0.55, 1.5, 0.14), "stone_wall"),
            _box("wall_r", (1.25, 1.5, 0), (0.55, 1.5, 0.14), "stone_wall"),
            _box("wall_top", (0, 2.55, 0), (0.7, 0.45, 0.14), "stone_wall"),
            _box("door", (0, 0.95, 0.03), (0.55, 0.95, 0.07), "door_wood"),
            _box("hinge", (0, 1.6, 0.11), (0.5, 0.08, 0.03), "iron"),
        ],
    )
    kit.add_prefab(
        "building_part_roof",
        [_box("roof", (0, 0.12, 0), (2.05, 0.12, 2.05), "slate_roof")],
    )

    # ---- assembled medieval buildings ----
    kit.add_prefab(
        "house_small",
        _house_nodes(
            half_x=2.0, half_z=2.0, height=3.2,
            wall_material="plaster", roof_material="thatch", timber=True,
        ),
    )
    kit.add_prefab(
        "house_timber",
        _house_nodes(
            half_x=2.0, half_z=2.0, height=4.6,
            wall_material="plaster", roof_material="slate_roof", timber=True,
        ),
    )
    kit.add_prefab(
        "house_stone",
        _house_nodes(
            half_x=2.1, half_z=2.0, height=4.0,
            wall_material="stone_wall", roof_material="slate_roof", timber=False,
        ),
    )
    kit.add_prefab(
        "tavern",
        _house_nodes(
            half_x=2.3, half_z=2.0, height=4.8,
            wall_material="plaster", roof_material="thatch", timber=True,
        ),
    )
    kit.add_prefab("guard_tower", _watchtower_nodes(half=2.0, height=7.2))

    # ---- street decorations ----
    kit.add_prefab(
        "torch_post",
        [
            _box("foot", (0, 0.12, 0), (0.22, 0.12, 0.22), "stone_dark"),
            _box("pole", (0, 1.5, 0), (0.08, 1.45, 0.08), "timber"),
            _box("bracket", (0.18, 2.85, 0), (0.26, 0.06, 0.06), "iron"),
            _box("bowl", (0.4, 2.86, 0), (0.22, 0.08, 0.22), "iron"),
            _box("flame", (0.4, 3.08, 0), (0.15, 0.2, 0.15), "torch_emissive"),
        ],
    )
    kit.add_prefab(
        "well",
        [
            _box("ring_w", (-0.62, 0.45, 0), (0.2, 0.45, 0.78), "stone_wall"),
            _box("ring_e", (0.62, 0.45, 0), (0.2, 0.45, 0.78), "stone_wall"),
            _box("ring_n", (0, 0.45, -0.62), (0.42, 0.45, 0.2), "stone_wall"),
            _box("ring_s", (0, 0.45, 0.62), (0.42, 0.45, 0.2), "stone_wall"),
            _box("water", (0, 0.22, 0), (0.46, 0.06, 0.46), "water_dark"),
            _box("post_l", (-0.72, 1.35, 0), (0.07, 1.0, 0.07), "timber"),
            _box("post_r", (0.72, 1.35, 0), (0.07, 1.0, 0.07), "timber"),
            _box("beam", (0, 2.3, 0), (0.9, 0.07, 0.07), "timber"),
            _box("roof", (0, 2.55, 0), (0.95, 0.1, 0.7), "thatch"),
        ],
    )
    kit.add_prefab(
        "barrel",
        [
            _capsule("body", (0, 0.55, 0), 0.3, 0.25, "wood"),
            _box("hoop_top", (0, 0.72, 0), (0.31, 0.04, 0.31), "iron"),
            _box("hoop_bottom", (0, 0.36, 0), (0.31, 0.04, 0.31), "iron"),
        ],
    )
    kit.add_prefab(
        "crate",
        [
            _box("body", (0, 0.45, 0), (0.45, 0.45, 0.45), "wood"),
            _box("brace", (0, 0.45, 0.46), (0.38, 0.07, 0.03), "timber"),
            _box("brace_v", (0, 0.45, 0.47), (0.07, 0.38, 0.02), "timber"),
        ],
    )
    kit.add_prefab(
        "market_stall",
        [
            _box("table", (0, 0.8, 0), (1.2, 0.14, 0.55), "wood"),
            _box("post_lf", (-1.1, 0.8, 0.45), (0.06, 0.8, 0.06), "timber"),
            _box("post_rf", (1.1, 0.8, 0.45), (0.06, 0.8, 0.06), "timber"),
            _box("post_lb", (-1.1, 0.8, -0.45), (0.06, 0.8, 0.06), "timber"),
            _box("post_rb", (1.1, 0.8, -0.45), (0.06, 0.8, 0.06), "timber"),
            _box("canopy", (0, 1.75, 0), (1.3, 0.08, 0.7), "banner_red"),
            _box("goods", (0, 1.0, 0), (0.8, 0.12, 0.35), "hay"),
        ],
    )
    kit.add_prefab(
        "banner_pole",
        [
            _box("base", (0, 0.15, 0), (0.22, 0.15, 0.22), "stone_dark"),
            _box("pole", (0, 2.2, 0), (0.06, 2.05, 0.06), "timber"),
            _box("banner", (0.42, 3.5, 0), (0.42, 0.38, 0.04), "banner_red"),
            _box("emblem", (0.42, 3.5, 0.05), (0.16, 0.16, 0.02), "gold"),
        ],
    )
    kit.add_prefab(
        "hay_bale",
        [
            _box("hay", (0, 0.4, 0), (0.6, 0.4, 0.4), "hay"),
            _box("strap", (0, 0.4, 0), (0.06, 0.42, 0.42), "timber"),
        ],
    )
    kit.add_prefab(
        "wooden_fence",
        [
            _box("post_l", (-0.95, 0.55, 0), (0.08, 0.55, 0.08), "timber"),
            _box("post_r", (0.95, 0.55, 0), (0.08, 0.55, 0.08), "timber"),
            _box("rail_top", (0, 0.85, 0), (0.95, 0.06, 0.05), "wood"),
            _box("rail_low", (0, 0.45, 0), (0.95, 0.06, 0.05), "wood"),
        ],
    )

    # ---- sign boards ----
    kit.add_prefab(
        "tavern_sign",
        [
            _box("bracket", (0, 3.75, -0.35), (0.06, 0.06, 0.42), "iron"),
            _box("board", (0, 3.55, 0.05), (0.85, 0.34, 0.07), "sign_wood"),
            _box("emblem", (0, 3.55, 0.12), (0.2, 0.2, 0.04), "gold"),
            _box("cup", (0, 3.55, 0.14), (0.08, 0.14, 0.03), "sign_red"),
        ],
    )
    kit.add_prefab(
        "merchant_sign",
        [
            _box("bracket", (0, 3.4, -0.32), (0.06, 0.06, 0.38), "iron"),
            _box("board", (0, 3.25, 0.05), (0.78, 0.3, 0.07), "sign_red"),
            _box("stripe", (0, 3.25, 0.12), (0.58, 0.08, 0.02), "sign_gold"),
        ],
    )
    kit.add_prefab(
        "road_sign",
        [
            _box("post", (0, 1.35, 0), (0.06, 1.35, 0.06), "timber"),
            _box("board", (0.28, 2.55, 0), (0.58, 0.2, 0.05), "sign_wood"),
            _box("arrow", (0.85, 2.55, 0), (0.18, 0.12, 0.045), "sign_wood", rotation=(0.0, 0.0, 0.7071, 0.7071)),
        ],
    )
    kit.add_prefab(
        "quest_board",
        [
            _box("post_l", (-0.9, 0.8, 0), (0.07, 0.8, 0.07), "timber"),
            _box("post_r", (0.9, 0.8, 0), (0.07, 0.8, 0.07), "timber"),
            _box("board", (0, 1.55, 0), (1.05, 0.65, 0.08), "sign_wood"),
            _box("notice_a", (-0.45, 1.55, 0.09), (0.22, 0.28, 0.02), "parchment"),
            _box("notice_b", (0.15, 1.55, 0.09), (0.28, 0.2, 0.02), "parchment"),
            _box("notice_c", (0.62, 1.55, 0.09), (0.16, 0.24, 0.02), "parchment"),
            _box("roof", (0, 2.32, 0), (1.15, 0.07, 0.24), "thatch"),
        ],
    )

    # ---- medieval road blocks ----
    kit.add_prefab(
        "wood_barricade",
        [
            _box("post_l", (-0.85, 0.55, 0), (0.09, 0.55, 0.09), "timber"),
            _box("post_r", (0.85, 0.55, 0), (0.09, 0.55, 0.09), "timber"),
            _box("plank_top", (0, 0.95, 0), (1.05, 0.16, 0.07), "wood"),
            _box("plank_mid", (0, 0.6, 0), (0.95, 0.12, 0.06), "wood"),
            _box("spike_l", (-0.55, 0.8, 0.09), (0.06, 0.24, 0.04), "iron", rotation=(0.0, 0.0, 0.7071, 0.7071)),
            _box("spike_r", (0.55, 0.8, 0.09), (0.06, 0.24, 0.04), "iron", rotation=(0.0, 0.0, 0.7071, -0.7071)),
        ],
    )
    kit.add_prefab(
        "spike_barrier",
        [
            _box("log", (0, 0.35, 0), (1.15, 0.16, 0.18), "timber"),
            _box("spike_l", (-0.65, 0.65, 0.0), (0.06, 0.28, 0.06), "iron"),
            _box("spike_m", (0.0, 0.68, 0.0), (0.06, 0.3, 0.06), "iron"),
            _box("spike_r", (0.65, 0.65, 0.0), (0.06, 0.28, 0.06), "iron"),
        ],
    )
    kit.add_prefab(
        "stone_barricade",
        [
            _box("block", (0, 0.45, 0), (1.5, 0.45, 0.45), "stone_wall"),
            _box("cap", (0, 0.95, 0), (1.6, 0.12, 0.52), "stone_dark"),
            _box("notch_l", (-0.9, 1.15, 0), (0.28, 0.16, 0.5), "stone_dark"),
            _box("notch_r", (0.9, 1.15, 0), (0.28, 0.16, 0.5), "stone_dark"),
        ],
    )

    # ---- flat medieval ground / paths ----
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
                        "material": "cobblestone",
                        "cast_shadow": False,
                    }
                },
            )
        ],
    )
    kit.add_prefab(
        "cobble_stripe",
        [_box("stripe", (0, 0.012, 0), (0.55, 0.012, 0.12), "path_stone")],
    )
    return kit


def build_city_definition() -> MapDefinition:
    """Assemble the medieval quarter chunks using kit prefab placements."""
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

    for chunk_id, center in centers.items():
        place("ground_tile", center)

    # Medieval buildings on the four blocks.
    place("tavern", (-12.0, 0.0, -12.0))
    place("guard_tower", (-19.0, 0.0, -18.0))
    place("house_timber", (-5.0, 0.0, -18.0))
    place("house_stone", (12.0, 0.0, -12.0))
    place("house_small", (19.0, 0.0, -18.0))
    place("house_timber", (5.0, 0.0, -18.0))
    place("house_timber", (-12.0, 0.0, 12.0))
    place("house_small", (-19.0, 0.0, 18.0))
    place("house_stone", (-5.0, 0.0, 18.0))
    place("house_small", (12.0, 0.0, 12.0))
    place("guard_tower", (19.0, 0.0, 18.0))
    place("tavern", (5.0, 0.0, 18.0))

    # Hanging signs on the tavern/shop fronts.
    place("tavern_sign", (-12.0, 0.0, -9.85))
    place("tavern_sign", (5.0, 0.0, 15.85), rotation=(0.0, 1.0, 0.0, 0.0))
    place("merchant_sign", (5.0, 0.0, -15.85))
    place("merchant_sign", (-12.0, 0.0, 9.85), rotation=(0.0, 1.0, 0.0, 0.0))

    # Torch posts along the central lane.
    for x in (-18.0, -9.0, 0.0, 9.0, 18.0):
        place("torch_post", (x, 0.0, -4.2))
        place("torch_post", (x, 0.0, 4.2), rotation=(0.0, 1.0, 0.0, 0.0))

    # Cobble path markers.
    place(
        "cobble_stripe",
        (-20.0, 0.0, 0.0),
        repeat={"count": 4, "step": [4.0, 0.0, 0.0]},
    )
    place(
        "cobble_stripe",
        (4.0, 0.0, 0.0),
        repeat={"count": 5, "step": [4.0, 0.0, 0.0]},
    )

    # Town square centrepiece: well.
    place("well", (0.0, 0.0, 0.0))

    # Market stalls, barrels, crates, hay and banners.
    place("market_stall", (-7.0, 0.0, 7.5))
    place("market_stall", (7.0, 0.0, 7.5), rotation=(0.0, 1.0, 0.0, 0.0))
    place("market_stall", (-7.0, 0.0, -7.5), rotation=(0.0, 1.0, 0.0, 0.0))
    for pos in ((9.0, 0.0, 8.5), (9.8, 0.0, 8.5), (10.5, 0.0, 8.2)):
        place("barrel", pos)
    for pos in ((-9.0, 0.0, -8.5), (-8.2, 0.0, -8.9), (8.6, 0.0, -8.5)):
        place("crate", pos)
    place("hay_bale", (13.5, 0.0, -8.5))
    place("hay_bale", (14.5, 0.0, -8.2))
    for pos in ((-14.0, 0.0, -8.0), (14.0, 0.0, -8.0), (-14.0, 0.0, 8.0), (14.0, 0.0, 8.0)):
        place("banner_pole", pos)

    # Sign posts and notice board.
    for position in ((-3.2, 0.0, -3.2), (3.2, 0.0, -3.2), (-3.2, 0.0, 3.2), (3.2, 0.0, 3.2)):
        place("road_sign", position)
    place("quest_board", (-5.5, 0.0, -5.5))

    # Wooden fences around small plots.
    place("wooden_fence", (-15.5, 0.0, -7.0))
    place("wooden_fence", (15.5, 0.0, 7.0))
    place("wooden_fence", (-8.0, 0.0, 15.0))

    # Medieval road blocks.
    place("wood_barricade", (-22.0, 0.0, -2.2))
    place("wood_barricade", (22.0, 0.0, 2.2), rotation=(0.0, 1.0, 0.0, 0.0))
    place("stone_barricade", (-10.0, 0.0, 2.6))
    place("stone_barricade", (10.0, 0.0, -2.6))
    for position in ((2.2, 0.0, 2.6), (-2.2, 0.0, -2.6)):
        place("spike_barrier", position)

    chunks = {
        chunk_id: ChunkDefinition(
            chunk_id,
            bounds=bounds,
            nodes=tuple(nodes_by_chunk[chunk_id]),
        )
        for chunk_id, bounds in chunks_bounds.items()
    }
    return MapDefinition(map_id="medieval_quarter", chunks=chunks, kit=kit)


# --------------------------------------------------------------------------- #
# Materials + binder
# --------------------------------------------------------------------------- #


def city_materials() -> dict[str, RendererMaterial]:
    return {
        "cobblestone": RendererMaterial("cobblestone", base_color=(0.28, 0.27, 0.25, 1.0), roughness=0.95),
        "path_stone": RendererMaterial("path_stone", base_color=(0.40, 0.38, 0.34, 1.0), roughness=0.9),
        "stone_wall": RendererMaterial("stone_wall", base_color=(0.48, 0.47, 0.44, 1.0), roughness=0.9),
        "stone_dark": RendererMaterial("stone_dark", base_color=(0.30, 0.29, 0.27, 1.0), roughness=0.88),
        "plaster": RendererMaterial("plaster", base_color=(0.72, 0.68, 0.58, 1.0), roughness=0.9),
        "timber": RendererMaterial("timber", base_color=(0.22, 0.13, 0.07, 1.0), roughness=0.85),
        "thatch": RendererMaterial("thatch", base_color=(0.55, 0.43, 0.20, 1.0), roughness=0.95),
        "slate_roof": RendererMaterial("slate_roof", base_color=(0.17, 0.20, 0.24, 1.0), roughness=0.72),
        "wood": RendererMaterial("wood", base_color=(0.35, 0.22, 0.12, 1.0), roughness=0.85),
        "door_wood": RendererMaterial("door_wood", base_color=(0.24, 0.13, 0.06, 1.0), roughness=0.82),
        "iron": RendererMaterial("iron", base_color=(0.35, 0.36, 0.38, 1.0), metallic=0.8, roughness=0.4),
        "gold": RendererMaterial("gold", base_color=(0.82, 0.64, 0.24, 1.0), metallic=0.9, roughness=0.2),
        "window_glass": RendererMaterial(
            "window_glass",
            base_color=(0.16, 0.13, 0.08, 1.0),
            roughness=0.45,
            emissive=(0.65, 0.32, 0.08),
        ),
        "torch_emissive": RendererMaterial(
            "torch_emissive",
            shading_model=ShadingModel.UNLIT,
            base_color=(0.06, 0.03, 0.01, 1.0),
            emissive=(1.8, 0.7, 0.15),
        ),
        "banner_red": RendererMaterial("banner_red", base_color=(0.48, 0.08, 0.07, 1.0), roughness=0.9),
        "sign_wood": RendererMaterial("sign_wood", base_color=(0.38, 0.25, 0.12, 1.0), roughness=0.82),
        "sign_red": RendererMaterial("sign_red", base_color=(0.60, 0.10, 0.08, 1.0), roughness=0.75),
        "sign_gold": RendererMaterial("sign_gold", base_color=(0.82, 0.64, 0.24, 1.0), metallic=0.6, roughness=0.4),
        "parchment": RendererMaterial("parchment", base_color=(0.82, 0.76, 0.60, 1.0), roughness=0.9),
        "hay": RendererMaterial("hay", base_color=(0.62, 0.52, 0.22, 1.0), roughness=0.95),
        "water_dark": RendererMaterial("water_dark", base_color=(0.04, 0.07, 0.10, 1.0), roughness=0.1, metallic=0.3),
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
    app = engine.Application(engine.AppConfig(name="medieval-demo", headless=headless))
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
            enabled=True,
            cascade_count=2,
            cascade_splits=(32.0,),
            cascade_resolutions=(1024, 1024),
            update_intervals=(1, 1),
            max_distance=120.0,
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
            position=(0.0, 3.5, 0.0),
            color=(1.0, 0.72, 0.4),
            intensity=4.0,
            radius=16.0,
            cast_shadow=True,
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
        "pause_menu": pause_menu,
        "menu_state": menu_state,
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
    parser = argparse.ArgumentParser(description="PyMordial modular medieval quarter demo")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    args = parser.parse_args(argv)
    run(headless=args.headless, frames=args.frames, width=args.width, height=args.height)


if __name__ == "__main__":
    main()
