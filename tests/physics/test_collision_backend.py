"""W2A1 physics backend tests: convex hull, trimesh, multiple colliders, lifetime.

These exercise the PhysicsManager boundary against the real native Rapier world.
No GPU, no map/mapping layer, no production mesh assets.
"""

from __future__ import annotations

import numpy as np
import pytest

from engine.physics.rapier_world import PhysicsManager


def _cube_vertices() -> list[float]:
    """8 corners of a unit cube centered at origin (valid convex volume)."""
    return [
        -0.5, -0.5, -0.5,
        0.5, -0.5, -0.5,
        0.5, 0.5, -0.5,
        -0.5, 0.5, -0.5,
        -0.5, -0.5, 0.5,
        0.5, -0.5, 0.5,
        0.5, 0.5, 0.5,
        -0.5, 0.5, 0.5,
    ]


def _floor_mesh():
    """A tiny 2-triangle floor quad at y=0 spanning [-1,1] in X/Z."""
    verts = [
        -1.0, 0.0, -1.0,
        1.0, 0.0, -1.0,
        1.0, 0.0, 1.0,
        -1.0, 0.0, 1.0,
    ]
    indices = [0, 1, 2, 0, 2, 3]
    return verts, indices


# ---------------------------------------------------------------------------
# A. Convex hull
# ---------------------------------------------------------------------------


def test_convex_hull_attach_and_remove():
    phys = PhysicsManager()
    phys.create_body(1, body_type="fixed", position=(0.0, 0.0, 0.0))
    phys.attach_convex_hull_collider(1, _cube_vertices(), friction=0.8)
    hit = phys.raycast((0.0, 5.0, 0.0), (0.0, -1.0, 0.0), max_distance=100.0)
    assert hit is not None
    assert hit[0] == 1
    assert phys.remove_body(1) is True
    assert phys.raycast((0.0, 5.0, 0.0), (0.0, -1.0, 0.0, ), max_distance=100.0) is None


def test_convex_hull_accepts_nx3_array():
    phys = PhysicsManager()
    phys.create_body(2, body_type="fixed")
    verts = np.asarray(_cube_vertices(), dtype=np.float32).reshape(-1, 3)
    phys.attach_convex_hull_collider(2, verts)
    assert phys.raycast((0.0, 5.0, 0.0), (0.0, -1.0, 0.0)) is not None


def test_convex_hull_malformed_vertices_rejected():
    phys = PhysicsManager()
    phys.create_body(3, body_type="fixed")
    with pytest.raises(ValueError):
        phys.attach_convex_hull_collider(3, [0.0, 0.0, 0.0])  # too few vertices
    with pytest.raises(ValueError):
        phys.attach_convex_hull_collider(3, [0.0, 0.0])  # not divisible by 3
    with pytest.raises(ValueError):
        phys.attach_convex_hull_collider(3, [0.0, 0.0, float("nan")] * 4)  # non-finite


def test_convex_hull_degenerate_vertices_rejected():
    phys = PhysicsManager()
    phys.create_body(4, body_type="fixed")
    # All points collinear -> no valid 3D hull.
    with pytest.raises(ValueError):
        phys.attach_convex_hull_collider(4, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# B. TriMesh
# ---------------------------------------------------------------------------


def test_trimesh_attach_and_remove():
    phys = PhysicsManager()
    phys.create_body(10, body_type="fixed", position=(0.0, 0.0, 0.0))
    verts, indices = _floor_mesh()
    phys.attach_trimesh_collider(10, verts, indices, friction=0.9)
    hit = phys.raycast((0.0, 5.0, 0.0), (0.0, -1.0, 0.0), max_distance=100.0)
    assert hit is not None
    assert hit[0] == 10
    assert phys.remove_body(10) is True
    assert phys.raycast((0.0, 5.0, 0.0), (0.0, -1.0, 0.0), max_distance=100.0) is None


def test_trimesh_accepts_nx3_and_mx3_arrays():
    phys = PhysicsManager()
    phys.create_body(11, body_type="fixed")
    verts, indices = _floor_mesh()
    phys.attach_trimesh_collider(
        11,
        np.asarray(verts, dtype=np.float32).reshape(-1, 3),
        np.asarray(indices, dtype=np.int64).reshape(-1, 3),
    )
    assert phys.raycast((0.0, 5.0, 0.0), (0.0, -1.0, 0.0)) is not None


def test_trimesh_invalid_indices_rejected():
    phys = PhysicsManager()
    phys.create_body(12, body_type="fixed")
    verts, _ = _floor_mesh()
    with pytest.raises(ValueError):
        phys.attach_trimesh_collider(12, verts, [0, 1, 99])  # out of range
    with pytest.raises(ValueError):
        phys.attach_trimesh_collider(12, verts, [0, 1])  # incomplete triangle
    with pytest.raises(ValueError):
        phys.attach_trimesh_collider(12, verts, [])  # empty


def test_trimesh_malformed_vertices_rejected():
    phys = PhysicsManager()
    phys.create_body(13, body_type="fixed")
    with pytest.raises(ValueError):
        phys.attach_trimesh_collider(13, [0.0, 0.0], [0, 1, 2])  # not divisible by 3
    with pytest.raises(ValueError):
        phys.attach_trimesh_collider(13, [0.0, 0.0, float("inf")] * 3, [0, 1, 2])


# ---------------------------------------------------------------------------
# D. Multiple colliders on one body
# ---------------------------------------------------------------------------


def test_multiple_colliders_on_one_body():
    phys = PhysicsManager()
    phys.create_body(20, body_type="fixed", position=(0.0, 0.0, 0.0))
    # Two separate primitive colliders on the SAME body.
    phys.attach_box_collider(20, 0.5, 0.5, 0.5)
    phys.attach_sphere_collider(20, 0.5)
    # A convex hull on the same body too.
    phys.attach_convex_hull_collider(20, _cube_vertices())
    hit = phys.raycast((0.0, 5.0, 0.0), (0.0, -1.0, 0.0), max_distance=100.0)
    assert hit is not None
    assert hit[0] == 20
    # Removing the single body removes all its colliders.
    assert phys.remove_body(20) is True
    assert phys.raycast((0.0, 5.0, 0.0), (0.0, -1.0, 0.0), max_distance=100.0) is None


def test_local_offset_collider():
    phys = PhysicsManager()
    phys.create_body(21, body_type="fixed", position=(0.0, 0.0, 0.0))
    # Box at origin; convex hull offset +2 in X. A ray at x=2 hits the hull,
    # a ray at x=5 misses everything.
    phys.attach_box_collider(21, 0.5, 0.5, 0.5)
    phys.attach_convex_hull_collider(21, _cube_vertices(), offset=(2.0, 0.0, 0.0))
    assert phys.raycast((2.0, 5.0, 0.0), (0.0, -1.0, 0.0), max_distance=100.0) is not None
    assert phys.raycast((5.0, 5.0, 0.0), (0.0, -1.0, 0.0), max_distance=100.0) is None


# ---------------------------------------------------------------------------
# E. Regression: existing primitives still work
# ---------------------------------------------------------------------------


def test_existing_primitives_still_work():
    phys = PhysicsManager()
    phys.create_body(30, body_type="fixed")
    phys.attach_box_collider(30, 0.5, 0.5, 0.5)
    assert phys.raycast((0.0, 5.0, 0.0), (0.0, -1.0, 0.0)) is not None
    phys.remove_body(30)

    phys.create_body(31, body_type="fixed")
    phys.attach_sphere_collider(31, 1.0)
    assert phys.raycast((0.0, 5.0, 0.0), (0.0, -1.0, 0.0)) is not None
    phys.remove_body(31)

    phys.create_body(32, body_type="fixed")
    phys.attach_capsule_collider(32, 0.5, 0.5)
    assert phys.raycast((0.0, 5.0, 0.0), (0.0, -1.0, 0.0)) is not None
    phys.remove_body(32)
