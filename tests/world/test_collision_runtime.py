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
