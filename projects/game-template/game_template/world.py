"""Procedural showcase world streamed through the Map module.

A 10x10 grid of 32 m cells (320 x 320 m) exercises the whole map feature set:
world-partition grid + neighbor-ring streaming, data layers (streamed / always /
trigger_only), prefab inheritance and nesting, per-instance overrides, trigger
volumes (events, state, cooldown, chunk load/unload, biome overrides) and
biomes with atmosphere parameter payloads.
"""

from __future__ import annotations

import random

from pymordial_map import (
    BiomeDefinition,
    ChunkDefinition,
    MapDefinition,
    MapGrid,
    MapKit,
    MapTrigger,
)

CELL_SIZE = 32.0
GRID_MIN = -5
GRID_MAX = 4  # 10 x 10 cells, 320 x 320 m

_COMPONENT = "template:box"

_BIOME_PALETTE = {
    "clear": (0.27, 0.32, 0.40, 1.0),
    "forest": (0.18, 0.36, 0.22, 1.0),
    "snow": (0.76, 0.82, 0.88, 1.0),
    "dusk": (0.26, 0.20, 0.34, 1.0),
}

_BIOME_PARAMETERS = {
    "clear": {
        "cloud_coverage_percent": 45.0,
        "cloud_thickness_percent": 45.0,
        "fog_enabled": False,
        "sun_elevation": 56.0,
        "sun_azimuth": 120.0,
        "ambient_intensity": 0.34,
        "sky_exposure": 1.25,
    },
    "forest": {
        "cloud_coverage_percent": 55.0,
        "cloud_thickness_percent": 55.0,
        "fog_enabled": True,
        "fog_density": 0.015,
        "fog_falloff": 0.12,
        "fog_noise_strength": 0.35,
        "fog_noise_scale": 0.03,
        "sun_elevation": 46.0,
        "sun_azimuth": 120.0,
        "ambient_intensity": 0.30,
    },
    "snow": {
        "cloud_coverage_percent": 70.0,
        "cloud_thickness_percent": 70.0,
        "fog_enabled": True,
        "fog_density": 0.03,
        "fog_falloff": 0.05,
        "fog_noise_strength": 0.5,
        "fog_noise_scale": 0.025,
        "sun_elevation": 34.0,
        "sun_azimuth": 120.0,
        "ambient_intensity": 0.38,
    },
    "dusk": {
        "cloud_coverage_percent": 65.0,
        "cloud_thickness_percent": 55.0,
        "fog_enabled": True,
        "fog_density": 0.022,
        "fog_falloff": 0.08,
        "fog_noise_strength": 0.3,
        "fog_noise_scale": 0.02,
        "sun_elevation": 8.0,
        "sun_azimuth": 250.0,
        "ambient_intensity": 0.24,
        "sky_exposure": 0.95,
    },
}

_BLOCK_COLORS = (
    (0.90, 0.25, 0.20, 1.0),
    (0.20, 0.65, 0.90, 1.0),
    (0.95, 0.75, 0.20, 1.0),
    (0.35, 0.80, 0.45, 1.0),
    (0.70, 0.45, 0.85, 1.0),
)


def _box(component_color, **extra) -> dict:
    data = {"color": component_color}
    data.update(extra)
    return {_COMPONENT: data}


def _biome_for(cx: int, cz: int) -> str:
    if -1 <= cx <= 0 and -1 <= cz <= 0:
        return "forest"
    if cz >= 3:
        return "snow"
    if cx <= -4 or cz <= -4:
        return "dusk"
    return "clear"


def _build_kit() -> MapKit:
    kit = MapKit("template_kit")

    kit.add_prefab(
        "ground",
        [
            {
                "name": "tile",
                "position": (0.0, -0.1, 0.0),
                "scale": (CELL_SIZE * 0.5, 0.1, CELL_SIZE * 0.5),
                "components": _box((0.27, 0.32, 0.40, 1.0), roughness=0.8, cast_shadow=False),
            }
        ],
    )
    kit.add_prefab(
        "block",
        [
            {
                "name": "block",
                "components": _box((0.9, 0.25, 0.2, 1.0), roughness=0.6),
            }
        ],
    )
    kit.add_prefab(
        "post",
        [
            {
                "name": "shaft",
                "position": (0.0, 1.5, 0.0),
                "scale": (0.4, 1.5, 0.4),
                "components": _box((0.62, 0.64, 0.68, 1.0), roughness=0.5),
            }
        ],
    )
    # Prefab inheritance: a taller variant with an extra cap node.
    kit.add_prefab(
        "tall_post",
        {
            "extends": "post",
            "overrides": {
                "shaft": {"position": (0.0, 2.2, 0.0), "scale": (0.5, 2.2, 0.5)}
            },
        },
    )
    # Nested prefab: gate built from two inherited posts + a lintel.
    kit.add_prefab(
        "gate",
        [
            {"prefab": "tall_post", "name": "left", "position": (-2.5, 0.0, 0.0)},
            {"prefab": "tall_post", "name": "right", "position": (2.5, 0.0, 0.0)},
            {
                "name": "lintel",
                "position": (0.0, 4.6, 0.0),
                "scale": (3.0, 0.4, 0.5),
                "components": _box((0.85, 0.75, 0.35, 1.0), roughness=0.4),
            },
        ],
    )
    kit.add_prefab(
        "tree",
        [
            {
                "name": "trunk",
                "position": (0.0, 1.0, 0.0),
                "scale": (0.25, 1.0, 0.25),
                "components": _box((0.30, 0.20, 0.12, 1.0), roughness=0.8),
            },
            {
                "name": "crown",
                "position": (0.0, 2.7, 0.0),
                "scale": (1.1, 1.0, 1.1),
                "components": _box((0.16, 0.46, 0.22, 1.0), roughness=0.7),
            },
        ],
    )
    kit.add_prefab(
        "rock",
        [
            {
                "name": "rock",
                "position": (0.0, 0.4, 0.0),
                "scale": (0.9, 0.5, 0.7),
                "components": _box((0.45, 0.47, 0.50, 1.0), roughness=0.9),
            }
        ],
    )
    kit.add_prefab(
        "pillar",
        [
            {
                "name": "body",
                "position": (0.0, 2.0, 0.0),
                "scale": (0.6, 2.0, 0.6),
                "components": _box((0.78, 0.80, 0.84, 1.0), roughness=0.5),
            },
            {
                "name": "cap",
                "position": (0.0, 4.2, 0.0),
                "scale": (0.9, 0.25, 0.9),
                "components": _box((0.95, 0.75, 0.20, 1.0), roughness=0.4),
            },
        ],
    )
    kit.add_prefab(
        "tower",
        [
            {
                "name": "base",
                "position": (0.0, 2.0, 0.0),
                "scale": (2.4, 2.0, 2.4),
                "components": _box((0.42, 0.44, 0.52, 1.0), roughness=0.6),
            },
            {
                "name": "mid",
                "position": (0.0, 5.0, 0.0),
                "scale": (1.8, 1.0, 1.8),
                "components": _box((0.52, 0.50, 0.58, 1.0), roughness=0.6),
            },
            {
                "name": "top",
                "position": (0.0, 6.9, 0.0),
                "scale": (1.2, 0.9, 1.2),
                "components": _box((0.72, 0.64, 0.56, 1.0), roughness=0.5),
            },
            {
                "name": "spire",
                "position": (0.0, 8.4, 0.0),
                "scale": (0.3, 1.2, 0.3),
                "components": _box((0.95, 0.80, 0.30, 1.0), roughness=0.35),
            },
        ],
    )
    return kit


def build_template_map() -> MapDefinition:
    """Build the template's streamed showcase world definition."""
    grid = MapGrid(cell_size=(CELL_SIZE, CELL_SIZE), origin=(0.0, 0.0))
    kit = _build_kit()

    chunks: dict[str, ChunkDefinition] = {}
    landmark_coords = (0, -2)
    for cz in range(GRID_MIN, GRID_MAX + 1):
        for cx in range(GRID_MIN, GRID_MAX + 1):
            coords = (cx, cz)
            bounds = grid.cell_bounds(coords)
            center_x = (bounds[0] + bounds[3]) * 0.5
            center_z = (bounds[2] + bounds[5]) * 0.5
            biome = _biome_for(cx, cz)
            rng = random.Random(cx * 73856093 ^ cz * 19349663)
            layer = "always" if coords == landmark_coords else "gameplay"

            nodes: list[dict] = [
                {
                    "prefab": "ground",
                    "name": "ground",
                    "position": (center_x, 0.0, center_z),
                    "overrides": {
                        "tile": {
                            "components": {
                                _COMPONENT: {"color": _BIOME_PALETTE[biome]}
                            }
                        }
                    },
                }
            ]

            if coords == landmark_coords:
                nodes.append(
                    {
                        "prefab": "tower",
                        "name": "landmark_tower",
                        "position": (center_x, 0.0, center_z),
                    }
                )
                nodes.append(
                    {
                        "prefab": "gate",
                        "name": "north_gate",
                        "position": (center_x, 0.0, center_z - 10.0),
                    }
                )
            elif biome == "forest":
                for index in range(5):
                    x = center_x + rng.uniform(-12.0, 12.0)
                    z = center_z + rng.uniform(-12.0, 12.0)
                    scale = rng.uniform(0.8, 1.4)
                    nodes.append(
                        {
                            "prefab": "tree",
                            "name": f"tree_{index}",
                            "position": (x, 0.0, z),
                            "scale": (scale, scale, scale),
                        }
                    )
                for index in range(2):
                    nodes.append(
                        {
                            "prefab": "block",
                            "name": f"block_{index}",
                            "position": (
                                center_x + rng.uniform(-10, 10),
                                rng.uniform(0.5, 1.5),
                                center_z + rng.uniform(-10, 10),
                            ),
                            "scale": (0.8, 0.8, 0.8),
                            "overrides": {
                                "block": {
                                    "components": {
                                        _COMPONENT: {
                                            "color": _BLOCK_COLORS[rng.randrange(len(_BLOCK_COLORS))]
                                        }
                                    }
                                }
                            },
                        }
                    )
            elif biome == "snow":
                for index in range(4):
                    nodes.append(
                        {
                            "prefab": "rock",
                            "name": f"rock_{index}",
                            "position": (
                                center_x + rng.uniform(-12, 12),
                                0.0,
                                center_z + rng.uniform(-12, 12),
                            ),
                            "scale": tuple(
                                rng.uniform(0.7, 1.6) for _ in range(3)
                            ),
                        }
                    )
                nodes.append(
                    {
                        "prefab": "pillar",
                        "name": "pillar",
                        "position": (
                            center_x + rng.uniform(-10, 10),
                            0.0,
                            center_z + rng.uniform(-10, 10),
                        ),
                    }
                )
            elif biome == "dusk":
                for index in range(3):
                    nodes.append(
                        {
                            "prefab": "pillar",
                            "name": f"pillar_{index}",
                            "position": (
                                center_x + rng.uniform(-11, 11),
                                0.0,
                                center_z + rng.uniform(-11, 11),
                            ),
                        }
                    )
                for index in range(3):
                    nodes.append(
                        {
                            "prefab": "block",
                            "name": f"block_{index}",
                            "position": (
                                center_x + rng.uniform(-10, 10),
                                rng.uniform(0.6, 1.8),
                                center_z + rng.uniform(-10, 10),
                            ),
                            "scale": (0.9, 0.9, 0.9),
                            "overrides": {
                                "block": {
                                    "components": {
                                        _COMPONENT: {"color": (0.55, 0.35, 0.85, 1.0)}
                                    }
                                }
                            },
                        }
                    )
            else:
                for index in range(3):
                    nodes.append(
                        {
                            "prefab": "block",
                            "name": f"block_{index}",
                            "position": (
                                center_x + rng.uniform(-11, 11),
                                rng.uniform(0.5, 1.6),
                                center_z + rng.uniform(-11, 11),
                            ),
                            "scale": (1.0, 1.0, 1.0),
                            "overrides": {
                                "block": {
                                    "components": {
                                        _COMPONENT: {
                                            "color": _BLOCK_COLORS[rng.randrange(len(_BLOCK_COLORS))]
                                        }
                                    }
                                }
                            },
                        }
                    )

            chunks[grid.cell_id(coords)] = ChunkDefinition.grid_cell(
                grid,
                coords,
                nodes=tuple(nodes),
                layer=layer,
                biome=biome,
            )

    # Trigger-only "vault" cell loaded when the player enters the gate volume.
    vault_nodes: tuple[dict, ...] = (
        {
            "prefab": "ground",
            "name": "vault_floor",
            "position": (16.0, 0.0, 16.0),
            "overrides": {
                "tile": {
                    "components": {
                        _COMPONENT: {"color": (0.80, 0.68, 0.28, 1.0)}
                    }
                }
            },
        },
        {
            "prefab": "tower",
            "name": "vault_tower",
            "position": (16.0, 0.0, 16.0),
        },
    )
    chunks["vault"] = ChunkDefinition(
        "vault",
        bounds=(0.0, 0.0, 0.0, 32.0, 20.0, 32.0),
        nodes=vault_nodes,
        layer="quest",
        biome="dusk",
    )

    triggers = (
        MapTrigger(
            "welcome",
            bounds=(-10, -5, 0, 10, 20, 24),
            events=("dialog:welcome",),
            once=True,
        ),
        MapTrigger(
            "gate",
            bounds=(-5, -5, -8, 5, 14, -2),
            events=("gate:open",),
            set_state={"gate_open": True},
            load_chunks=("vault",),
            unload_on_exit=("vault",),
        ),
        MapTrigger(
            "shrine",
            shape="sphere",
            center=(-112.0, 5.0, 112.0),
            radius=14.0,
            biome="dusk",
        ),
        MapTrigger(
            "wind_gust",
            bounds=(40, -5, 40, 60, 20, 60),
            events=("weather:gust",),
            cooldown=4.0,
        ),
    )

    biomes = {
        name: BiomeDefinition(name, parameters)
        for name, parameters in _BIOME_PARAMETERS.items()
    }

    return MapDefinition(
        map_id="template_world",
        grid=grid,
        kit=kit,
        chunks=chunks,
        layers={
            "gameplay": {"mode": "streamed"},
            "always": {"mode": "always"},
            "quest": {"mode": "trigger_only"},
        },
        biomes=biomes,
        default_biome="clear",
        triggers=triggers,
    )


__all__ = ["build_template_map", "CELL_SIZE", "GRID_MIN", "GRID_MAX"]
