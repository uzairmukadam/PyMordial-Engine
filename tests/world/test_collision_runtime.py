"""W2A2 runtime collision tests: convex, trimesh, compound single-body, none.

Uses the real ECS + Rapier managers with a minimal app stub (no GPU/window).
"""

from __future__ import annotations

from engine.core.ecs import EntityManager
from engine.physics.rapier_world import PhysicsManager
from engine.world.mapping.map_manager import MapManager
from engine.world.mapping.schema import (
    CollisionDef,
    EntityDef,
    SectorDef,
    SubColliderDef,
    TransformDef,
    VisualDef,
)
from engine.world.mapping.sector import SectorInstance

_CUBE = [
    [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
    [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
]
_FLOOR_V = [[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]]
_FLOOR_I = [[0, 1, 2], [0, 2, 3]]


class _StubApp:
    def __init__(self) -> None:
        self.ecs = EntityManager(max_entities=1_000)
        self.physics = PhysicsManager()
        self.map_manager = MapManager(self)


def _activate(entities):
    app = _StubApp()
    sector = SectorInstance(sector_def=SectorDef(name="lab", entities=entities))
    sector.activate(app)
    return app, sector


# ---------------------------------------------------------------------------
# C. Runtime convex
# ---------------------------------------------------------------------------


def test_runtime_convex_collision_and_unload():
    app, sector = _activate([
        EntityDef(id="convex", transform=TransformDef(position=(0, 0, 0)),
                  visual=VisualDef(shape="cube"),
                  collision=CollisionDef(shape="convex", vertices=_CUBE)),
    ])
    assert app.physics.raycast((0, 5, 0), (0, -1, 0)) is not None
    sector.deactivate(app)
    assert app.physics.raycast((0, 5, 0), (0, -1, 0)) is None
    assert app.ecs.active_count == 0


# ---------------------------------------------------------------------------
# D. Runtime trimesh
# ---------------------------------------------------------------------------


def test_runtime_trimesh_collision_and_unload():
    app, sector = _activate([
        EntityDef(id="floor", transform=TransformDef(position=(0, 0, 0)),
                  visual=VisualDef(shape="cube"),
                  collision=CollisionDef(shape="trimesh", vertices=_FLOOR_V, indices=_FLOOR_I)),
    ])
    assert app.physics.raycast((0, 5, 0), (0, -1, 0)) is not None
    sector.deactivate(app)
    assert app.physics.raycast((0, 5, 0), (0, -1, 0)) is None


# ---------------------------------------------------------------------------
# E. Compound single body
# ---------------------------------------------------------------------------


def test_compound_uses_one_body_with_multiple_colliders():
    app, sector = _activate([
        EntityDef(id="comp", transform=TransformDef(position=(0, 0, 0)),
                  visual=VisualDef(shape="cube"),
                  collision=CollisionDef(shape="compound", compound=[
                      SubColliderDef(shape="box", offset=(1.0, 0.0, 0.0), dimensions=(0.5, 0.5, 0.5)),
                      SubColliderDef(shape="sphere", offset=(-1.0, 0.0, 0.0), dimensions=(0.5,)),
                  ])),
    ])
    node = sector.find_entity("comp")
    # One rigid body, no separate compound bodies.
    assert node.has_rigid_body is True
    assert node.compound_body_ids == []
    assert len(app.physics._tracked_entities) == 1
    # Both child colliders are present at their local offsets.
    assert app.physics.raycast((1.0, 5, 0), (0, -1, 0)) is not None
    assert app.physics.raycast((-1.0, 5, 0), (0, -1, 0)) is not None
    # A point between the children (x=0) misses.
    assert app.physics.raycast((0.0, 5, 0), (0, -1, 0)) is None
    # Unload removes the single body and all colliders.
    sector.deactivate(app)
    assert len(app.physics._tracked_entities) == 0
    assert app.physics.raycast((1.0, 5, 0), (0, -1, 0)) is None


# ---------------------------------------------------------------------------
# F. Explicit none
# ---------------------------------------------------------------------------


def test_explicit_none_suppresses_auto_collision():
    app, sector = _activate([
        EntityDef(id="deco", transform=TransformDef(position=(0, 0, 0)),
                  visual=VisualDef(shape="cube"),
                  collision=CollisionDef(shape="none")),
    ])
    # Visual exists but no collision body was created solely for collision.
    assert app.ecs.active_count == 1
    assert len(app.physics._tracked_entities) == 0
    assert app.physics.raycast((0, 5, 0), (0, -1, 0)) is None


# ---------------------------------------------------------------------------
# G. Legacy primitive regression
# ---------------------------------------------------------------------------


def test_primitive_collision_still_works():
    app, sector = _activate([
        EntityDef(id="box", transform=TransformDef(position=(0, 0, 0)),
                  visual=VisualDef(shape="cube"),
                  collision=CollisionDef(shape="box", dimensions=(0.5, 0.5, 0.5))),
    ])
    assert app.physics.raycast((0, 5, 0), (0, -1, 0)) is not None
    sector.deactivate(app)
    assert app.physics.raycast((0, 5, 0), (0, -1, 0)) is None


# ---------------------------------------------------------------------------
# H. Translated inline geometry
# ---------------------------------------------------------------------------


def test_translated_inline_convex_collides_at_entity_position():
    # Asymmetric convex geometry so translation is observable.
    verts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    app, sector = _activate([
        EntityDef(id="moved_convex", transform=TransformDef(position=(5.0, 2.0, -3.0)),
                  visual=VisualDef(shape="cube"),
                  collision=CollisionDef(shape="convex", vertices=verts)),
    ])
    # Collision should occur at the entity's world position, not at world origin.
    assert app.physics.raycast((5.0, 5.0, -3.0), (0.0, -1.0, 0.0)) is not None
    # Origin should miss (geometry translated away).
    assert app.physics.raycast((0.0, 5.0, 0.0), (0.0, -1.0, 0.0)) is None
    sector.deactivate(app)


def test_translated_inline_trimesh_collides_at_entity_position():
    verts = [
        [-0.5, 0.0, -0.5],
        [0.5, 0.0, -0.5],
        [0.5, 0.0, 0.5],
        [-0.5, 0.0, 0.5],
    ]
    indices = [[0, 1, 2], [0, 2, 3]]
    app, sector = _activate([
        EntityDef(id="moved_trimesh", transform=TransformDef(position=(-4.0, 1.0, 6.0)),
                  visual=VisualDef(shape="cube"),
                  collision=CollisionDef(shape="trimesh", vertices=verts, indices=indices)),
    ])
    assert app.physics.raycast((-4.0, 5.0, 6.0), (0.0, -1.0, 0.0)) is not None
    assert app.physics.raycast((0.0, 5.0, 0.0), (0.0, -1.0, 0.0)) is None
    sector.deactivate(app)


# ---------------------------------------------------------------------------
# I. Rotated inline geometry
# ---------------------------------------------------------------------------


def test_rotated_inline_convex_collides_at_rotated_location():
    # A long thin convex along local +X so 90 degree Y rotation is observable.
    # Local X extends from 0 to 1; after 90 degree Y rotation, local +X -> world -Z.
    verts = [
        [0.0, -0.1, -0.1],
        [1.0, -0.1, -0.1],
        [1.0, 0.1, -0.1],
        [0.0, 0.1, -0.1],
        [0.0, -0.1, 0.1],
        [1.0, -0.1, 0.1],
        [1.0, 0.1, 0.1],
        [0.0, 0.1, 0.1],
    ]
    # 90 degrees around Y: [0, sin(45), 0, cos(45)]
    rot = (0.0, 0.70710678, 0.0, 0.70710678)
    app, sector = _activate([
        EntityDef(id="rotated_convex", transform=TransformDef(position=(0.0, 0.0, 0.0), rotation=rot),
                  visual=VisualDef(shape="cube"),
                  collision=CollisionDef(shape="convex", vertices=verts)),
    ])
    # After rotation, the geometry extends toward world -Z (local +X).
    # Raycast at world Z=-0.5 should hit; world Z=+0.5 should miss.
    assert app.physics.raycast((0.0, 5.0, -0.5), (0.0, -1.0, 0.0)) is not None
    assert app.physics.raycast((0.0, 5.0, 0.5), (0.0, -1.0, 0.0)) is None
    sector.deactivate(app)


# ---------------------------------------------------------------------------
# J. Rotated compound parent + child-local transform
# ---------------------------------------------------------------------------


def test_rotated_compound_child_follows_body_rotation():
    # Body rotated 90° around Y; child offset at local +X should appear at
    # world -Z (body_rotation * child_offset), not at world +X.
    rot = (0.0, 0.70710678, 0.0, 0.70710678)
    app, sector = _activate([
        EntityDef(id="rot_comp", transform=TransformDef(position=(0.0, 0.0, 0.0), rotation=rot),
                  visual=VisualDef(shape="cube"),
                  collision=CollisionDef(shape="compound", compound=[
                      SubColliderDef(shape="box", offset=(1.0, 0.0, 0.0), dimensions=(0.2, 0.2, 0.2)),
                  ])),
    ])
    node = sector.find_entity("rot_comp")
    assert node is not None
    assert node.has_rigid_body is True
    # Child at local +X, rotated 90° Y -> world position near (0, 0, -1).
    assert app.physics.raycast((0.0, 5.0, -1.0), (0.0, -1.0, 0.0)) is not None
    # Unrotated world +X should miss.
    assert app.physics.raycast((1.0, 5.0, 0.0), (0.0, -1.0, 0.0)) is None
    sector.deactivate(app)
