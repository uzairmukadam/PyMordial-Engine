"""Zone map definitions for Masala Odyssey.

Phase 0 implements Saanjh Village as a 2x2 streamed chunk cluster built from
the reusable village MapKit.
"""

from __future__ import annotations

from pymordial_map import ChunkDefinition, MapDefinition

from masala_odyssey.prefabs.village import build_village_kit

VILLAGE_SPAWN_POSITION = (0.0, 1.05, 16.0)
VILLAGE_REEL_POSITION = (0.0, 2.0, -6.0)
VILLAGE_REEL_ID = "village_golden_reel"

_ROT_90_Y = (0.0, 0.70710678, 0.0, 0.70710678)
_ROT_NEG_90_Y = (0.0, -0.70710678, 0.0, 0.70710678)
_ROT_180_Y = (0.0, 1.0, 0.0, 0.0)


def build_village_definition() -> MapDefinition:
    """Assemble the Saanjh Village map definition from prefab placements."""
    kit = build_village_kit()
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

    # Ground: one 24x24 tile per streamed chunk.
    for chunk_id, center in centers.items():
        place("ground_tile", center)

    # Main village road (north-south) and cross lane (east-west).
    for z in (18.0, 12.0, 6.0, 0.0, -6.0, -12.0, -18.0):
        place("path_tile", (0.0, 0.0, z))
    for x in (-18.0, -12.0, -6.0, 6.0, 12.0, 18.0):
        place("path_tile", (x, 0.0, 0.0), rotation=_ROT_90_Y)

    # Colourful village havelis around the square.
    place("house_saffron", (-14.0, 0.0, -12.0), rotation=_ROT_90_Y)
    place("house_teal", (14.0, 0.0, -12.0), rotation=_ROT_NEG_90_Y)
    place("house_magenta", (-14.0, 0.0, 6.0), rotation=_ROT_90_Y)
    place("house_cream", (14.0, 0.0, 6.0), rotation=_ROT_NEG_90_Y)
    place("house_small", (-14.0, 0.0, 18.0), rotation=_ROT_180_Y)
    place("house_small", (14.0, 0.0, 18.0), rotation=_ROT_180_Y)

    # Central landmark: the village well, home of the golden film reel.
    place("well", (0.0, 0.0, -6.0))

    # Entrance archway behind the player spawn.
    place("festive_arch", (0.0, 0.0, 12.0))

    # Trees and flowering marigold trees.
    for position in (
        (-8.0, 0.0, -18.0),
        (8.0, 0.0, -18.0),
        (-8.0, 0.0, 14.0),
        (8.0, 0.0, 14.0),
        (-19.0, 0.0, 0.0),
        (19.0, 0.0, 0.0),
    ):
        place("tree", position)
    place("tree_marigold", (-7.0, 0.0, -6.0))
    place("tree_marigold", (7.0, 0.0, -6.0))

    # Lantern posts lining the road.
    for position in (
        (-3.2, 0.0, 8.0),
        (3.2, 0.0, 8.0),
        (-3.2, 0.0, -2.0),
        (3.2, 0.0, -2.0),
        (-3.2, 0.0, -12.0),
        (3.2, 0.0, -12.0),
    ):
        place("lantern_post", position)

    # Festive banners.
    place("banner_saffron", (-5.5, 0.0, 14.0))
    place("banner_magenta", (5.5, 0.0, 14.0))
    place("banner_teal", (-5.5, 0.0, -15.0))
    place("banner_magenta", (5.5, 0.0, -15.0))

    # Everyday village clutter.
    for position in (
        (-10.5, 0.0, 3.2),
        (-9.8, 0.0, 3.0),
        (10.5, 0.0, 2.8),
        (-10.0, 0.0, -8.5),
    ):
        place("crate", position)
    for position in ((11.4, 0.0, 2.4), (10.7, 0.0, 2.0), (-11.4, 0.0, -8.5)):
        place("barrel", position)
    place("hay_bale", (18.0, 0.0, 10.0))
    place("hay_bale", (19.0, 0.0, 10.4))
    place("fence", (-6.0, 0.0, 17.5))
    place("fence", (6.0, 0.0, 17.5))

    chunks = {
        chunk_id: ChunkDefinition(
            chunk_id,
            bounds=bounds,
            nodes=tuple(nodes_by_chunk[chunk_id]),
        )
        for chunk_id, bounds in chunks_bounds.items()
    }
    return MapDefinition(map_id="saanjh_village", chunks=chunks, kit=kit)


__all__ = [
    "VILLAGE_SPAWN_POSITION",
    "VILLAGE_REEL_POSITION",
    "VILLAGE_REEL_ID",
    "build_village_definition",
]
