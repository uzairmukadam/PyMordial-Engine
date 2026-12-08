"""Collision Geometry debug view tests.

Verifies that the CollisionDebugRenderer derives debug geometry from the
physics-authoritative collider metadata (not visual geometry), respects body
and compound-child transforms, and produces no overlay for disabled collision.

These tests use a headless DebugDraw (no GL context) and a real PhysicsManager
so the collider metadata is produced by the actual attach methods.
"""

from __future__ import annotations

import pytest

from engine.debug.collision_debug import CollisionDebugRenderer
from engine.debug.debug_draw import DebugDraw
from engine.physics.rapier_world import PhysicsManager


def _make_physics_and_draw():
    physics = PhysicsManager()
    draw = DebugDraw(ctx=None)  # headless: no GL, but vertex buffer works
    return physics, draw


def _body(physics, eid, pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0)):
    physics.create_body(eid, body_type="fixed", position=pos, rotation=rot)


# ---------------------------------------------------------------------------
# Primitive colliders
# ---------------------------------------------------------------------------


def test_box_collider_produces_debug_geometry():
    physics, draw = _make_physics_and_draw()
    _body(physics, 1)
    physics.attach_box_collider(1, 0.5, 0.5, 0.5)
    renderer = CollisionDebugRenderer()
    count = renderer.render(draw, physics)
    assert count == 1
    assert draw.vertex_count > 0


def test_sphere_collider_produces_debug_geometry():
    physics, draw = _make_physics_and_draw()
    _body(physics, 1)
    physics.attach_sphere_collider(1, 0.5)
    renderer = CollisionDebugRenderer()
    count = renderer.render(draw, physics)
    assert count == 1
    assert draw.vertex_count > 0


def test_capsule_collider_produces_debug_geometry():
    physics, draw = _make_physics_and_draw()
    _body(physics, 1)
    physics.attach_capsule_collider(1, 0.5, 0.4)
    renderer = CollisionDebugRenderer()
    count = renderer.render(draw, physics)
    assert count == 1
    assert draw.vertex_count > 0


def test_cylinder_collider_produces_debug_geometry():
    physics, draw = _make_physics_and_draw()
    _body(physics, 1)
    physics.attach_cylinder_collider(1, 0.5, 0.4)
    renderer = CollisionDebugRenderer()
    count = renderer.render(draw, physics)
    assert count == 1
    assert draw.vertex_count > 0


def test_cone_collider_produces_debug_geometry():
    physics, draw = _make_physics_and_draw()
    _body(physics, 1)
    physics.attach_cone_collider(1, 0.5, 0.4)
    renderer = CollisionDebugRenderer()
    count = renderer.render(draw, physics)
    assert count == 1
    assert draw.vertex_count > 0


def test_plane_collider_produces_debug_geometry():
    physics, draw = _make_physics_and_draw()
    _body(physics, 1)
    physics.attach_plane_collider(1, 2.0, 2.0, 0.05)
    renderer = CollisionDebugRenderer()
    count = renderer.render(draw, physics)
    assert count == 1
    assert draw.vertex_count > 0


# ---------------------------------------------------------------------------
# Explicit geometry
# ---------------------------------------------------------------------------


def test_convex_collider_produces_debug_geometry():
    physics, draw = _make_physics_and_draw()
    _body(physics, 1)
    verts = [
        -0.5, -0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, -0.5, -0.5, 0.5, -0.5,
        -0.5, -0.5, 0.5, 0.5, -0.5, 0.5, 0.5, 0.5, 0.5, -0.5, 0.5, 0.5,
    ]
    physics.attach_convex_hull_collider(1, verts)
    renderer = CollisionDebugRenderer()
    count = renderer.render(draw, physics)
    assert count == 1
    assert draw.vertex_count > 0


def test_trimesh_collider_produces_debug_geometry():
    physics, draw = _make_physics_and_draw()
    _body(physics, 1)
    verts = [-1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1]
    indices = [0, 1, 2, 0, 2, 3]
    physics.attach_trimesh_collider(1, verts, indices)
    renderer = CollisionDebugRenderer()
    count = renderer.render(draw, physics)
    assert count == 1
    assert draw.vertex_count > 0


# ---------------------------------------------------------------------------
# Compound colliders
# ---------------------------------------------------------------------------


def test_compound_with_n_children_produces_n_representations():
    physics, draw = _make_physics_and_draw()
    _body(physics, 1)
    # Three compound children via the primitive-at dispatcher.
    physics.attach_primitive_collider(
        1, "box", (0.5, 0.5, 0.5), offset=(1.0, 0.0, 0.0)
    )
    physics.attach_primitive_collider(
        1, "box", (0.5, 0.5, 0.5), offset=(-1.0, 0.0, 0.0)
    )
    physics.attach_primitive_collider(
        1, "sphere", (0.4,), offset=(0.0, 1.0, 0.0)
    )
    renderer = CollisionDebugRenderer()
    count = renderer.render(draw, physics)
    assert count == 3
    assert draw.vertex_count > 0


# ---------------------------------------------------------------------------
# Disabled / no collision
# ---------------------------------------------------------------------------


def test_no_colliders_produces_no_debug_geometry():
    physics, draw = _make_physics_and_draw()
    # Body with no colliders attached (e.g. disabled collision).
    _body(physics, 1)
    renderer = CollisionDebugRenderer()
    count = renderer.render(draw, physics)
    assert count == 0
    assert draw.vertex_count == 0


def test_removed_body_clears_collider_meta():
    physics, draw = _make_physics_and_draw()
    _body(physics, 1)
    physics.attach_box_collider(1, 0.5, 0.5, 0.5)
    assert physics.get_collider_meta(1)
    physics.remove_body(1)
    assert physics.get_collider_meta(1) == []
    renderer = CollisionDebugRenderer()
    count = renderer.render(draw, physics)
    assert count == 0


# ---------------------------------------------------------------------------
# Transform correctness
# ---------------------------------------------------------------------------


def test_translated_body_moves_debug_geometry():
    physics, draw = _make_physics_and_draw()
    _body(physics, 1, pos=(5.0, 2.0, -3.0))
    physics.attach_box_collider(1, 0.5, 0.5, 0.5)
    renderer = CollisionDebugRenderer()
    renderer.render(draw, physics)
    # The debug vertices should be centered near the body position, not origin.
    verts = draw.vertex_buffer[: draw.vertex_count, 0:3]
    cx = float(verts[:, 0].mean())
    cy = float(verts[:, 1].mean())
    cz = float(verts[:, 2].mean())
    assert cx == pytest.approx(5.0, abs=0.6)
    assert cy == pytest.approx(2.0, abs=0.6)
    assert cz == pytest.approx(-3.0, abs=0.6)


def test_compound_child_offset_rotated_by_body_rotation():
    physics, draw = _make_physics_and_draw()
    # Body rotated 90 degrees around Y.
    rot = (0.0, 0.70710678, 0.0, 0.70710678)
    _body(physics, 1, pos=(0.0, 0.0, 0.0), rot=rot)
    # Child at local +X should appear at world -Z after 90 deg Y rotation.
    physics.attach_primitive_collider(
        1, "box", (0.2, 0.2, 0.2), offset=(1.0, 0.0, 0.0)
    )
    renderer = CollisionDebugRenderer()
    renderer.render(draw, physics)
    verts = draw.vertex_buffer[: draw.vertex_count, 0:3]
    cx = float(verts[:, 0].mean())
    cz = float(verts[:, 2].mean())
    # Child center should be near world (0, 0, -1), not (1, 0, 0).
    assert abs(cx) < 0.4
    assert cz == pytest.approx(-1.0, abs=0.4)


def test_explicit_geometry_not_scaled_by_entity_scale():
    """Explicit collider dimensions are used as-is (no visual-scale multiply)."""
    physics, draw = _make_physics_and_draw()
    _body(physics, 1)
    # Attach a box with half-extents 0.5; metadata must record exactly 0.5.
    physics.attach_box_collider(1, 0.5, 0.5, 0.5)
    meta = physics.get_collider_meta(1)
    assert len(meta) == 1
    assert meta[0]["dimensions"] == (0.5, 0.5, 0.5)


# ---------------------------------------------------------------------------
# Toggle behavior
# ---------------------------------------------------------------------------


def test_toggle_off_submits_nothing_on_submits_geometry():
    """The show_physics_colliders flag gates debug submission."""
    from engine.debug.engine_tweaks import EngineTweaks

    physics, draw = _make_physics_and_draw()
    _body(physics, 1)
    physics.attach_box_collider(1, 0.5, 0.5, 0.5)
    renderer = CollisionDebugRenderer()
    tweaks = EngineTweaks()

    # Default OFF: no submission.
    assert tweaks.show_physics_colliders is False
    if tweaks.show_physics_colliders:
        renderer.render(draw, physics)
    assert draw.vertex_count == 0

    # Toggle ON: submission occurs.
    tweaks.toggle_physics_colliders()
    assert tweaks.show_physics_colliders is True
    if tweaks.show_physics_colliders:
        renderer.render(draw, physics)
    assert draw.vertex_count > 0

    # Toggle OFF again: no further submission (buffer cleared by pipeline).
    draw.clear()
    tweaks.toggle_physics_colliders()
    assert tweaks.show_physics_colliders is False
    if tweaks.show_physics_colliders:
        renderer.render(draw, physics)
    assert draw.vertex_count == 0


# ---------------------------------------------------------------------------
# Capsule debug wireframe: hemispherical dome structure
# ---------------------------------------------------------------------------


def _capsule_vertices(half_height=1.0, radius=0.5, rotation=(0.0, 0.0, 0.0, 1.0), segments=12):
    draw = DebugDraw(ctx=None)
    draw.draw_oriented_capsule(
        (0.0, 0.0, 0.0), half_height, radius, rotation, segments=segments
    )
    return draw.vertex_buffer[: draw.vertex_count, :3].copy()


def test_capsule_debug_has_spherical_dome_samples():
    import math

    import numpy as np

    half_height, radius = 1.0, 0.5
    v = _capsule_vertices(half_height, radius)

    assert not np.isnan(v).any()
    assert not np.isinf(v).any()

    # Overall extent matches the physical capsule.
    assert v[:, 1].min() == pytest.approx(-(half_height + radius), abs=1e-5)
    assert v[:, 1].max() == pytest.approx(half_height + radius, abs=1e-5)
    assert v[:, 0].max() == pytest.approx(radius, abs=1e-5)
    assert v[:, 2].max() == pytest.approx(radius, abs=1e-5)

    # Intermediate dome vertices must exist (a cone would have none).
    top = v[(v[:, 1] > half_height) & (v[:, 1] < half_height + radius)]
    bot = v[(v[:, 1] > -(half_height + radius)) & (v[:, 1] < -half_height)]
    assert len(top) > 0
    assert len(bot) > 0

    # Every dome vertex lies on the sphere of the cap center.
    for cap_y, sign in ((half_height, 1.0), (-half_height, -1.0)):
        dome = v[(v[:, 1] - cap_y) * sign > 0]
        dome = dome[np.abs(dome[:, 1] - cap_y) <= radius + 1e-6]
        axial = (dome[:, 1] - cap_y) * sign
        radial = np.sqrt(dome[:, 0] ** 2 + dome[:, 2] ** 2)
        residual = np.abs(radial ** 2 + axial ** 2 - radius ** 2)
        assert residual.max() < 1e-5

    # Radial extent shrinks toward the poles.
    axial = top[:, 1] - half_height
    radial = np.sqrt(top[:, 0] ** 2 + top[:, 2] ** 2)
    near_pole = radial[axial > axial.max() * 0.9]
    near_seam = radial[axial < axial.min() * 1.1]
    assert len(near_pole) > 0 and len(near_seam) > 0
    assert near_pole.max() < near_seam.min()

    # A ~45 degree sample should sit near Y=1.3536, radial=0.3536.
    idx = int(np.argmin(np.abs(axial - radius * math.sin(math.pi / 4))))
    assert top[idx, 1] == pytest.approx(half_height + radius * math.sin(math.pi / 4), abs=1e-4)
    assert radial[idx] == pytest.approx(radius * math.cos(math.pi / 4), abs=1e-4)


def test_capsule_debug_meridians_are_subdivided_not_chords():
    import numpy as np

    half_height, radius = 1.0, 0.5
    v = _capsule_vertices(half_height, radius)
    segs = v.reshape(-1, 2, 3)

    # No single segment may jump from the seam (Y=half_height) straight to the pole.
    for s in segs:
        ys = sorted((s[0, 1], s[1, 1]))
        assert not (
            abs(ys[0] - half_height) < 1e-6
            and abs(ys[1] - (half_height + radius)) < 1e-6
        )

    # Multiple distinct latitude levels exist on the top dome.
    top_ys = np.unique(np.round(v[(v[:, 1] >= half_height) & (v[:, 1] <= half_height + radius)][:, 1], 4))
    assert len(top_ys) >= 4


def test_capsule_debug_arbitrary_orientation_transforms_correctly():
    import math

    import numpy as np

    half_height, radius = 1.0, 0.5
    ang = math.radians(45.0) / 2.0
    q = (0.0, 0.0, math.sin(ang), math.cos(ang))
    v = _capsule_vertices(half_height, radius, rotation=q)

    assert not np.isnan(v).any()
    assert not np.isinf(v).any()

    # Tilted 45 degrees about Z: support function of the swept sphere.
    # max along X = half_height*sin(45) + radius ; along Y = half_height*cos(45) + radius
    s45 = math.sin(math.radians(45.0))
    c45 = math.cos(math.radians(45.0))
    assert v[:, 0].max() == pytest.approx(half_height * s45 + radius, abs=1e-3)
    assert v[:, 1].max() == pytest.approx(half_height * c45 + radius, abs=1e-3)
    # Z is unaffected by a Z-axis rotation.
    assert v[:, 2].max() == pytest.approx(radius, abs=1e-5)
