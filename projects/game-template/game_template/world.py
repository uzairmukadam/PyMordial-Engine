"""Procedural test world streamed through the Map module.

The template uses a 6x6 grid of 32 m cells (192 x 192 m) with modular prefabs
and deterministic scatter, streamed around the fly camera with ``RadiusPolicy``.
Every prefab component uses the template's ``big:box`` component binder.
"""

from __future__ import annotations

import random

from pymordial_map import ChunkDefinition, MapDefinition, MapGrid, MapKit

CELL_SIZE = 32.0
GRID_MIN = -3
GRID_MAX = 2  # 6 x 6 cells centred on the origin

_COMPONENT = "template:box"
_BLOCK_COLORS = (
    (0.90, 0.25, 0.20, 1.0),
    (0.20, 0.65, 0.90, 1.0),
    (0.95, 0.75, 0.20, 1.0),
    (0.35, 0.80, 0.45, 1.0),
    (0.70, 0.45, 0.85, 1.0),
)


def build_template_map() -> MapDefinition:
    """Build the template's streamed test world definition."""
    grid = MapGrid(cell_size=(CELL_SIZE, CELL_SIZE), origin=(0.0, 0.0))

    kit = MapKit("template_kit")
    kit.add_prefab(
        "ground",
        [
            {
                "name": "tile",
                "position": (0.0, -0.1, 0.0),
                "scale": (CELL_SIZE * 0.5, 0.1, CELL_SIZE * 0.5),
                "components": {
                    _COMPONENT: {
                        "color": (0.27, 0.32, 0.40, 1.0),
                        "roughness": 0.8,
                        "cast_shadow": False,
                    }
                },
            }
        ],
    )
    kit.add_prefab(
        "block",
        [
            {
                "name": "block",
                "components": {
                    _COMPONENT: {"color": (0.9, 0.25, 0.2, 1.0), "roughness": 0.6}
                },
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
                "components": {
                    _COMPONENT: {"color": (0.78, 0.80, 0.84, 1.0), "roughness": 0.5}
                },
            },
            {
                "name": "cap",
                "position": (0.0, 4.2, 0.0),
                "scale": (0.9, 0.25, 0.9),
                "components": {
                    _COMPONENT: {"color": (0.95, 0.75, 0.20, 1.0), "roughness": 0.4}
                },
            },
        ],
    )

    chunks: dict[str, ChunkDefinition] = {}
    for cz in range(GRID_MIN, GRID_MAX + 1):
        for cx in range(GRID_MIN, GRID_MAX + 1):
            coords = (cx, cz)
            bounds = grid.cell_bounds(coords)
            center_x = (bounds[0] + bounds[3]) * 0.5
            center_z = (bounds[2] + bounds[5]) * 0.5
            rng = random.Random(cx * 73856093 ^ cz * 19349663)

            nodes: list[dict] = [
                {
                    "prefab": "ground",
                    "name": "ground",
                    "position": (center_x, 0.0, center_z),
                }
            ]

            # Deterministic scatter of coloured blocks per cell.
            scatter = 6 if (cx + cz) % 3 else 3
            for index in range(scatter):
                half_height = rng.uniform(0.5, 2.2)
                half_width = rng.uniform(0.5, 1.2)
                x = center_x + rng.uniform(-CELL_SIZE * 0.35, CELL_SIZE * 0.35)
                z = center_z + rng.uniform(-CELL_SIZE * 0.35, CELL_SIZE * 0.35)
                color = _BLOCK_COLORS[rng.randrange(len(_BLOCK_COLORS))]
                nodes.append(
                    {
                        "prefab": "block",
                        "name": f"block_{index}",
                        "position": (x, half_height, z),
                        "scale": (half_width, half_height, half_width),
                        "overrides": {
                            "block": {
                                "components": {
                                    _COMPONENT: {"color": color},
                                }
                            }
                        },
                    }
                )

            if rng.random() < 0.45:
                x = center_x + rng.uniform(-CELL_SIZE * 0.3, CELL_SIZE * 0.3)
                z = center_z + rng.uniform(-CELL_SIZE * 0.3, CELL_SIZE * 0.3)
                nodes.append(
                    {
                        "prefab": "pillar",
                        "name": "pillar",
                        "position": (x, 0.0, z),
                    }
                )

            chunks[grid.cell_id(coords)] = ChunkDefinition.grid_cell(
                grid, coords, nodes=tuple(nodes), layer="gameplay"
            )

    return MapDefinition(
        map_id="template_world",
        grid=grid,
        kit=kit,
        chunks=chunks,
        layers={"gameplay": {}},
    )


__all__ = ["build_template_map", "CELL_SIZE", "GRID_MIN", "GRID_MAX"]
