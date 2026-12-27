"""Verification layout for the Phase 1 kit-sandbox sandbox.

Contains:
  - one light-lock airlock (AIRLOCK_DOOR)
  - one sealed dark passage with emissive props (EMISSIVE_MARKER)
  - reference pieces: arch_gate, colonnade_bay, basin_deck
  - a void_occluder piece (must carry no emissive / ambient-leak marker)

Geometry notes
--------------
The sealed dark corridor occupies ``x in [-4, 4]``, ``y in [0, 4]`` and
``z in [-18, -12]``.  ``passage_wall_a`` is the corridor's front wall (its
interior-facing back face sits at ``z == -12.25``).  ``passage_floor`` is the
corridor floor, ``passage_wall_left`` / ``passage_wall_right`` are the side
walls, ``passage_ceiling`` caps the top and ``passage_rear`` closes the back,
so zero-ambient GI tests are protected from sky / CSM leaks.

Emissive markers (glow strips / exit signs) are placed proud of
``passage_wall_a``'s interior-facing back face (``z == -12.70``) so none of
their AABBs intersect the wall or any other wall / occluder slab.
"""

from __future__ import annotations

from .kit import KitLayout, KitPiece, MaterialRole, Socket


def _piece(
    piece_id: str,
    role: MaterialRole,
    mesh_key: str,
    half_size,
    position,
    rotation=(0.0, 0.0, 0.0, 1.0),
    sockets=None,
) -> KitPiece:
    return KitPiece(
        piece_id=piece_id,
        role=role,
        mesh_key=mesh_key,
        half_size=tuple(half_size),
        position=tuple(position),
        rotation=tuple(rotation),
        sockets=sockets or {},
    )


def build_kit_layout() -> KitLayout:
    layout = KitLayout()

    # --- Light-lock airlock -------------------------------------------
    layout.add(
        _piece(
            "airlock_inner",
            MaterialRole.AIRLOCK_DOOR,
            "door_slab",
            (1.2, 2.4, 0.25),
            (0.0, 1.2, -6.0),
            sockets={"outer_frame": Socket("outer_frame", (0.0, 1.2, -6.25))},
        )
    )

    # --- Sealed dark passage with emissive props ----------------------
    # passage_wall_a is the front wall of the sealed dark corridor (z <= -12).
    # Floor-to-ceiling (y in [0, 4]); its interior-facing back face is at
    # z == -12.25.
    layout.add(
        _piece(
            "passage_wall_a",
            MaterialRole.PASSAGE_WALL,
            "wall_panel",
            (4.0, 2.0, 0.25),
            (0.0, 2.0, -12.0),
            sockets={
                "left_edge": Socket("left_edge", (-4.0, 2.0, -12.0)),
                "right_edge": Socket("right_edge", (4.0, 2.0, -12.0)),
                "top_center": Socket("top_center", (0.0, 4.0, -12.0)),
                "bottom_center": Socket("bottom_center", (0.0, 0.0, -12.0)),
                "rear_face_center": Socket("rear_face_center", (0.0, 2.0, -12.25)),
            },
        )
    )
    layout.add(
        _piece(
            "passage_floor",
            MaterialRole.PASSAGE_FLOOR,
            "floor_tile",
            (4.0, 0.2, 6.0),
            (0.0, -0.2, -12.0),
            sockets={
                "center": Socket("center", (0.0, -0.2, -12.0)),
                "front": Socket("front", (0.0, -0.2, -6.0)),
                "rear": Socket("rear", (0.0, -0.2, -18.0)),
                "left_edge": Socket("left_edge", (-4.0, -0.2, -12.0)),
                "right_edge": Socket("right_edge", (4.0, -0.2, -12.0)),
            },
        )
    )
    # Emissive markers along the passage (glow strips / exit signs), proud of
    # passage_wall_a's interior-facing back face (z == -12.25).
    for i, x in enumerate((-1.5, -0.5, 0.5, 1.5)):
        layout.add(
            _piece(
                f"emissive_strip_{i}",
                MaterialRole.EMISSIVE_MARKER,
                "glow_strip",
                (0.1, 0.1, 0.4),
                (x, 1.0, -12.70),
                sockets={"next": Socket("next", (x, 1.0, -13.10))},
            )
        )

    # --- Enclosure slabs sealing the dark corridor (z in [-18, -12]) -------
    # Side walls run floor (y == 0) to ceiling (y == 4).
    layout.add(
        _piece(
            "passage_wall_left",
            MaterialRole.PASSAGE_WALL,
            "wall_panel",
            (0.25, 2.0, 3.0),
            (-4.0, 2.0, -15.0),
            sockets={"top_center": Socket("top_center", (-4.0, 4.0, -15.0))},
        )
    )
    layout.add(
        _piece(
            "passage_wall_right",
            MaterialRole.PASSAGE_WALL,
            "wall_panel",
            (0.25, 2.0, 3.0),
            (4.0, 2.0, -15.0),
            sockets={"top_center": Socket("top_center", (4.0, 4.0, -15.0))},
        )
    )
    layout.add(
        _piece(
            "passage_ceiling",
            MaterialRole.PASSAGE_WALL,
            "ceiling_panel",
            (4.0, 0.125, 3.0),
            (0.0, 4.125, -15.0),
            sockets={"center": Socket("center", (0.0, 4.0, -15.0))},
        )
    )
    layout.add(
        _piece(
            "passage_rear",
            MaterialRole.PASSAGE_WALL,
            "rear_slab",
            (4.0, 2.0, 0.25),
            (0.0, 2.0, -18.0),
            sockets={"center": Socket("center", (0.0, 2.0, -18.25))},
        )
    )

    # --- Reference pieces --------------------------------------------
    layout.add(
        _piece(
            "arch_gate",
            MaterialRole.REFERENCE_ARCH,
            "arch_gate",
            (2.0, 3.0, 0.5),
            (0.0, 1.5, -20.0),
            sockets={
                "apex": Socket("apex", (0.0, 3.0, -20.0)),
                "left_base": Socket("left_base", (-2.0, 0.0, -20.0)),
                "right_base": Socket("right_base", (2.0, 0.0, -20.0)),
            },
        )
    )
    layout.add(
        _piece(
            "colonnade_bay",
            MaterialRole.REFERENCE_COLONNADE,
            "colonnade",
            (3.0, 4.0, 1.0),
            (6.0, 2.0, -20.0),
            sockets={
                "top_center": Socket("top_center", (6.0, 4.0, -20.0)),
                "bottom_center": Socket("bottom_center", (6.0, 0.0, -20.0)),
            },
        )
    )
    layout.add(
        _piece(
            "basin_deck",
            MaterialRole.REFERENCE_BASIN,
            "basin",
            (3.0, 0.4, 4.0),
            (-6.0, 0.2, -20.0),
            sockets={
                "center": Socket("center", (-6.0, 0.2, -20.0)),
                "rim_front": Socket("rim_front", (-6.0, 0.4, -18.0)),
            },
        )
    )

    # --- Void occluder (must carry no emissive / ambient-leak marker) --
    layout.add(
        _piece(
            "void_occluder",
            MaterialRole.VOID_OCCLUDER,
            "occluder_slab",
            (5.0, 6.0, 0.25),
            (0.0, 3.0, -26.0),
            sockets={"top_center": Socket("top_center", (0.0, 6.0, -26.0))},
        )
    )

    layout.spawn_points["start"] = (0.0, 1.6, -2.0)
    layout.spawn_points["passage"] = (0.0, 1.6, -15.0)
    layout.spawn_points["inspection_anchor"] = (0.0, 2.0, -10.0)
    return layout
