"""Saanjh Village prefab kit and Bollywood-inspired materials."""

from __future__ import annotations

from engine import SceneNode
from engine.graphics.renderer import RendererMaterial, ShadingModel
from pymordial_map import MapKit


# --------------------------------------------------------------------------- #
# Scene node helpers
# --------------------------------------------------------------------------- #


def _box(
    name: str,
    position,
    half_extents,
    material: str,
    *,
    rotation=None,
    cast_shadow: bool = True,
) -> SceneNode:
    shape = {
        "kind": "box",
        "half_extents": tuple(float(v) for v in half_extents),
        "material": material,
    }
    if not cast_shadow:
        shape["cast_shadow"] = False
    node = SceneNode(
        name=name,
        position=tuple(float(v) for v in position),
        components={"shape": shape},
    )
    if rotation is not None:
        node.rotation = tuple(float(v) for v in rotation)
    return node


def _sphere(
    name: str,
    position,
    radius: float,
    material: str,
    *,
    cast_shadow: bool = True,
) -> SceneNode:
    shape = {
        "kind": "sphere",
        "radius": float(radius),
        "material": material,
    }
    if not cast_shadow:
        shape["cast_shadow"] = False
    return SceneNode(
        name=name,
        position=tuple(float(v) for v in position),
        components={"shape": shape},
    )


def _capsule(
    name: str,
    position,
    radius: float,
    half_height: float,
    material: str,
    *,
    cast_shadow: bool = True,
) -> SceneNode:
    shape = {
        "kind": "capsule",
        "radius": float(radius),
        "half_height": float(half_height),
        "material": material,
    }
    if not cast_shadow:
        shape["cast_shadow"] = False
    return SceneNode(
        name=name,
        position=tuple(float(v) for v in position),
        components={"shape": shape},
    )


# --------------------------------------------------------------------------- #
# Prefab builders
# --------------------------------------------------------------------------- #


def _house_nodes(
    *,
    half_x: float,
    half_z: float,
    body_height: float,
    wall_material: str,
    roof_material: str,
    accent_material: str,
    dome_material: str | None = None,
) -> list[SceneNode]:
    """Colourful village haveli: foundation, body, roof, awning, garland."""
    base_h = 0.45
    top_y = base_h + body_height
    front_z = half_z + 0.04
    nodes = [
        _box(
            "foundation",
            (0.0, base_h * 0.5, 0.0),
            (half_x + 0.12, base_h * 0.5, half_z + 0.12),
            "stone_light",
        ),
        _box(
            "body",
            (0.0, base_h + body_height * 0.5, 0.0),
            (half_x, body_height * 0.5, half_z),
            wall_material,
        ),
        _box(
            "roof",
            (0.0, top_y + 0.18, 0.0),
            (half_x + 0.32, 0.18, half_z + 0.32),
            roof_material,
        ),
        _box(
            "roof_step",
            (0.0, top_y + 0.48, 0.0),
            (half_x * 0.72, 0.12, half_z * 0.72),
            roof_material,
        ),
        _box(
            "door",
            (0.0, base_h + 0.85, front_z),
            (0.42, 0.85, 0.06),
            "door",
        ),
        _box(
            "awning",
            (0.0, base_h + body_height * 0.82, front_z + 0.38),
            (half_x + 0.38, 0.06, 0.5),
            accent_material,
        ),
    ]
    for index, x in enumerate((-half_x * 0.55, half_x * 0.55)):
        nodes.append(
            _box(
                f"window_{index}",
                (x, base_h + body_height * 0.58, front_z),
                (0.32, 0.34, 0.05),
                "window_glow",
            )
        )
    for index in range(-2, 3):
        nodes.append(
            _box(
                f"garland_{index}",
                (index * 0.65, top_y - 0.08, front_z + 0.12),
                (0.11, 0.11, 0.08),
                "marigold_glow",
                cast_shadow=False,
            )
        )
    if dome_material is not None:
        nodes.append(
            _sphere(
                "dome",
                (0.0, top_y + 1.05, 0.0),
                0.7,
                dome_material,
            )
        )
        nodes.append(
            _box(
                "dome_finial",
                (0.0, top_y + 1.95, 0.0),
                (0.07, 0.25, 0.07),
                "gold",
            )
        )
    return nodes


def _well_nodes() -> list[SceneNode]:
    return [
        _box("ring_w", (-0.7, 0.45, 0.0), (0.22, 0.45, 0.9), "stone"),
        _box("ring_e", (0.7, 0.45, 0.0), (0.22, 0.45, 0.9), "stone"),
        _box("ring_n", (0.0, 0.45, -0.7), (0.48, 0.45, 0.22), "stone"),
        _box("ring_s", (0.0, 0.45, 0.7), (0.48, 0.45, 0.22), "stone"),
        _box("water", (0.0, 0.22, 0.0), (0.48, 0.06, 0.48), "water", cast_shadow=False),
        _box("post_l", (-0.82, 1.4, 0.0), (0.08, 1.0, 0.08), "wood_dark"),
        _box("post_r", (0.82, 1.4, 0.0), (0.08, 1.0, 0.08), "wood_dark"),
        _box("beam", (0.0, 2.4, 0.0), (1.0, 0.07, 0.07), "wood_dark"),
        _box("canopy", (0.0, 2.68, 0.0), (1.05, 0.1, 0.8), "roof_terracotta"),
        _box("canopy_gold", (0.0, 2.82, 0.0), (0.32, 0.08, 0.32), "gold"),
    ]


def _tree_nodes(foliage_material: str) -> list[SceneNode]:
    return [
        _box("trunk", (0.0, 1.4, 0.0), (0.2, 1.4, 0.2), "wood_dark"),
        _sphere("crown", (0.0, 3.35, 0.0), 1.25, foliage_material),
        _sphere("crown_side_a", (0.75, 2.9, 0.25), 0.8, foliage_material),
        _sphere("crown_side_b", (-0.65, 2.85, -0.3), 0.72, foliage_material),
    ]


def _lantern_post_nodes() -> list[SceneNode]:
    return [
        _box("base", (0.0, 0.12, 0.0), (0.24, 0.12, 0.24), "stone"),
        _box("pole", (0.0, 1.9, 0.0), (0.07, 1.78, 0.07), "wood_dark"),
        _box("arm", (0.32, 3.66, 0.0), (0.38, 0.055, 0.055), "wood_dark"),
        _box("lantern_cap", (0.68, 3.58, 0.0), (0.17, 0.05, 0.17), "gold"),
        _box(
            "lantern",
            (0.68, 3.28, 0.0),
            (0.16, 0.24, 0.16),
            "lantern_glow",
            cast_shadow=False,
        ),
        _box("lantern_base", (0.68, 3.02, 0.0), (0.12, 0.04, 0.12), "gold"),
    ]


def _banner_pole_nodes(banner_material: str) -> list[SceneNode]:
    return [
        _box("base", (0.0, 0.15, 0.0), (0.22, 0.15, 0.22), "stone"),
        _box("pole", (0.0, 2.2, 0.0), (0.06, 2.05, 0.06), "wood"),
        _box("banner", (0.44, 3.45, 0.0), (0.44, 0.42, 0.04), banner_material),
        _box("emblem", (0.44, 3.45, 0.055), (0.17, 0.17, 0.02), "gold"),
    ]


def _festive_arch_nodes() -> list[SceneNode]:
    nodes = [
        _box("pillar_l", (-2.8, 2.2, 0.0), (0.26, 2.2, 0.26), "plaster_saffron"),
        _box("pillar_r", (2.8, 2.2, 0.0), (0.26, 2.2, 0.26), "plaster_saffron"),
        _box("beam", (0.0, 4.45, 0.0), (3.15, 0.22, 0.28), "gold"),
        _box("banner_strip", (0.0, 4.08, 0.0), (3.0, 0.16, 0.06), "banner_magenta"),
        _sphere("dome_l", (-2.8, 4.9, 0.0), 0.42, "gold"),
        _sphere("dome_r", (2.8, 4.9, 0.0), 0.42, "gold"),
    ]
    for index in range(-3, 4):
        nodes.append(
            _sphere(
                f"marigold_{index}",
                (index * 0.72, 3.78, 0.12),
                0.15,
                "marigold_glow",
                cast_shadow=False,
            )
        )
    return nodes


def build_village_kit() -> MapKit:
    """Create the Saanjh Village prefab kit."""
    kit = MapKit("saanjh_village_kit")

    # Ground and path pieces (chunk-sized 24m tiles).
    kit.add_prefab(
        "ground_tile",
        [
            _box(
                "ground",
                (0.0, -0.5, 0.0),
                (12.0, 0.5, 12.0),
                "earth",
                cast_shadow=False,
            )
        ],
    )
    kit.add_prefab(
        "path_tile",
        [
            _box(
                "path",
                (0.0, 0.01, 0.0),
                (1.7, 0.02, 3.0),
                "path",
                cast_shadow=False,
            )
        ],
    )

    # Colourful houses.
    kit.add_prefab(
        "house_saffron",
        _house_nodes(
            half_x=2.5,
            half_z=2.1,
            body_height=3.1,
            wall_material="plaster_saffron",
            roof_material="roof_terracotta",
            accent_material="banner_magenta",
            dome_material="gold",
        ),
    )
    kit.add_prefab(
        "house_teal",
        _house_nodes(
            half_x=2.4,
            half_z=2.0,
            body_height=3.3,
            wall_material="plaster_teal",
            roof_material="roof_teal",
            accent_material="banner_saffron",
            dome_material="gold",
        ),
    )
    kit.add_prefab(
        "house_magenta",
        _house_nodes(
            half_x=2.6,
            half_z=2.1,
            body_height=3.2,
            wall_material="plaster_magenta",
            roof_material="roof_terracotta",
            accent_material="banner_teal",
            dome_material="gold",
        ),
    )
    kit.add_prefab(
        "house_cream",
        _house_nodes(
            half_x=2.3,
            half_z=2.0,
            body_height=2.9,
            wall_material="plaster_cream",
            roof_material="roof_teal",
            accent_material="banner_saffron",
            dome_material=None,
        ),
    )
    kit.add_prefab(
        "house_small",
        _house_nodes(
            half_x=1.8,
            half_z=1.6,
            body_height=2.4,
            wall_material="plaster_cream",
            roof_material="roof_terracotta",
            accent_material="banner_magenta",
            dome_material=None,
        ),
    )

    # Landmarks and decorations.
    kit.add_prefab("well", _well_nodes())
    kit.add_prefab("festive_arch", _festive_arch_nodes())
    kit.add_prefab("tree", _tree_nodes("foliage"))
    kit.add_prefab("tree_marigold", _tree_nodes("foliage_marigold"))
    kit.add_prefab("lantern_post", _lantern_post_nodes())
    kit.add_prefab("banner_saffron", _banner_pole_nodes("banner_saffron"))
    kit.add_prefab("banner_magenta", _banner_pole_nodes("banner_magenta"))
    kit.add_prefab("banner_teal", _banner_pole_nodes("banner_teal"))
    kit.add_prefab(
        "crate",
        [
            _box("body", (0.0, 0.45, 0.0), (0.45, 0.45, 0.45), "wood"),
            _box("brace", (0.0, 0.45, 0.46), (0.38, 0.07, 0.03), "wood_dark"),
        ],
    )
    kit.add_prefab(
        "barrel",
        [
            _capsule("body", (0.0, 0.5, 0.0), 0.3, 0.2, "wood"),
            _box("hoop_top", (0.0, 0.66, 0.0), (0.31, 0.04, 0.31), "gold"),
            _box("hoop_bottom", (0.0, 0.32, 0.0), (0.31, 0.04, 0.31), "gold"),
        ],
    )
    kit.add_prefab(
        "hay_bale",
        [
            _box("hay", (0.0, 0.4, 0.0), (0.6, 0.4, 0.4), "hay"),
            _box("strap", (0.0, 0.4, 0.0), (0.06, 0.42, 0.42), "wood_dark"),
        ],
    )
    kit.add_prefab(
        "fence",
        [
            _box("post_l", (-0.95, 0.55, 0.0), (0.08, 0.55, 0.08), "wood"),
            _box("post_r", (0.95, 0.55, 0.0), (0.08, 0.55, 0.08), "wood"),
            _box("rail_top", (0.0, 0.85, 0.0), (0.95, 0.06, 0.05), "wood"),
            _box("rail_low", (0.0, 0.45, 0.0), (0.95, 0.06, 0.05), "wood"),
        ],
    )
    return kit


# --------------------------------------------------------------------------- #
# Materials
# --------------------------------------------------------------------------- #


def village_materials() -> dict[str, RendererMaterial]:
    """Saturated teal, saffron, magenta, marigold and royal gold palette."""
    return {
        "earth": RendererMaterial(
            "earth", base_color=(0.42, 0.30, 0.18, 1.0), roughness=0.95
        ),
        "path": RendererMaterial(
            "path", base_color=(0.70, 0.55, 0.34, 1.0), roughness=0.9
        ),
        "stone_light": RendererMaterial(
            "stone_light", base_color=(0.72, 0.66, 0.55, 1.0), roughness=0.9
        ),
        "stone": RendererMaterial(
            "stone", base_color=(0.45, 0.42, 0.38, 1.0), roughness=0.9
        ),
        "plaster_cream": RendererMaterial(
            "plaster_cream", base_color=(0.86, 0.78, 0.60, 1.0), roughness=0.9
        ),
        "plaster_saffron": RendererMaterial(
            "plaster_saffron", base_color=(0.95, 0.48, 0.12, 1.0), roughness=0.85
        ),
        "plaster_teal": RendererMaterial(
            "plaster_teal", base_color=(0.06, 0.48, 0.50, 1.0), roughness=0.85
        ),
        "plaster_magenta": RendererMaterial(
            "plaster_magenta", base_color=(0.70, 0.10, 0.42, 1.0), roughness=0.85
        ),
        "roof_terracotta": RendererMaterial(
            "roof_terracotta", base_color=(0.72, 0.24, 0.12, 1.0), roughness=0.85
        ),
        "roof_teal": RendererMaterial(
            "roof_teal", base_color=(0.04, 0.30, 0.36, 1.0), roughness=0.8
        ),
        "wood": RendererMaterial(
            "wood", base_color=(0.34, 0.20, 0.10, 1.0), roughness=0.85
        ),
        "wood_dark": RendererMaterial(
            "wood_dark", base_color=(0.18, 0.10, 0.05, 1.0), roughness=0.85
        ),
        "door": RendererMaterial(
            "door", base_color=(0.25, 0.12, 0.08, 1.0), roughness=0.82
        ),
        "gold": RendererMaterial(
            "gold",
            base_color=(0.93, 0.68, 0.20, 1.0),
            metallic=0.9,
            roughness=0.2,
        ),
        "window_glow": RendererMaterial(
            "window_glow",
            base_color=(0.10, 0.05, 0.02, 1.0),
            roughness=0.45,
            emissive=(1.15, 0.52, 0.12),
        ),
        "lantern_glow": RendererMaterial(
            "lantern_glow",
            shading_model=ShadingModel.UNLIT,
            base_color=(0.08, 0.03, 0.01, 1.0),
            emissive=(1.8, 0.72, 0.14),
        ),
        "marigold_glow": RendererMaterial(
            "marigold_glow",
            shading_model=ShadingModel.UNLIT,
            base_color=(0.12, 0.05, 0.01, 1.0),
            emissive=(1.7, 0.78, 0.10),
        ),
        "banner_saffron": RendererMaterial(
            "banner_saffron", base_color=(0.95, 0.52, 0.08, 1.0), roughness=0.85
        ),
        "banner_magenta": RendererMaterial(
            "banner_magenta", base_color=(0.68, 0.08, 0.36, 1.0), roughness=0.85
        ),
        "banner_teal": RendererMaterial(
            "banner_teal", base_color=(0.04, 0.45, 0.48, 1.0), roughness=0.85
        ),
        "foliage": RendererMaterial(
            "foliage", base_color=(0.10, 0.38, 0.12, 1.0), roughness=0.9
        ),
        "foliage_marigold": RendererMaterial(
            "foliage_marigold", base_color=(0.78, 0.34, 0.07, 1.0), roughness=0.9
        ),
        "water": RendererMaterial(
            "water", base_color=(0.04, 0.32, 0.38, 1.0), roughness=0.1, metallic=0.25
        ),
        "hay": RendererMaterial(
            "hay", base_color=(0.72, 0.58, 0.20, 1.0), roughness=0.95
        ),
        "reel_gold": RendererMaterial(
            "reel_gold",
            shading_model=ShadingModel.UNLIT,
            base_color=(0.16, 0.09, 0.01, 1.0),
            emissive=(2.0, 1.3, 0.18),
        ),
    }


__all__ = ["build_village_kit", "village_materials"]
