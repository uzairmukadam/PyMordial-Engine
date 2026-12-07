"""W2A2.5 player collision/movement correctness tests.

Exercises the collision-aware kinematic character controller path directly
through PhysicsManager (no GPU/window).
"""

from __future__ import annotations

from engine.physics.rapier_world import PhysicsManager


def _make_world():
    phys = PhysicsManager()
    # Static box at x=2 (spans 1.5..2.5), resting on ground.
    phys.create_body(1, body_type="fixed", position=(2.0, 0.5, 0.0))
    phys.attach_box_collider(1, 0.5, 0.5, 0.5)
    # Player capsule at origin.
    phys.create_character_controller(2, half_height=0.6, radius=0.35, position=(0.0, 0.95, 0.0))
    return phys


def _step(phys, dx, dz, n=60, dt=1.0 / 60.0):
    for _ in range(n):
        phys.move_character(2, dx, 0.0, dz, dt)


# ---------------------------------------------------------------------------
# A. Horizontal player collision
# ---------------------------------------------------------------------------


def test_player_stops_at_box():
    phys = _make_world()
    _step(phys, 0.1, 0.0)
    tx, _ty, _tz, *_ = phys.get_transform(2)
    # Box near face at x=1.5; capsule radius 0.35 -> stop around 1.15.
    assert tx < 1.5, f"player penetrated box (x={tx})"
    assert tx > 1.0, f"player stopped too early (x={tx})"


def test_player_stops_at_sphere():
    phys = PhysicsManager()
    # Sphere radius 0.5 at x=2 (near face at 1.5).
    phys.create_body(1, body_type="fixed", position=(2.0, 0.5, 0.0))
    phys.attach_sphere_collider(1, 0.5)
    phys.create_character_controller(2, half_height=0.6, radius=0.35, position=(0.0, 0.95, 0.0))
    _step(phys, 0.1, 0.0)
    tx, _ty, _tz, *_ = phys.get_transform(2)
    assert tx < 1.5, f"player penetrated sphere (x={tx})"


def test_player_can_move_away():
    phys = _make_world()
    _step(phys, 0.1, 0.0)
    x_blocked, *_ = phys.get_transform(2)
    _step(phys, -0.1, 0.0, n=30)
    x_away, *_ = phys.get_transform(2)
    assert x_away < x_blocked


def test_player_slides_along_wall():
    """Moving diagonally into a wall should still allow tangential motion."""
    phys = PhysicsManager()
    # Long wall along Z at x=2 (long enough the player cannot go around it).
    phys.create_body(1, body_type="fixed", position=(2.0, 0.5, 0.0))
    phys.attach_box_collider(1, 0.5, 0.5, 50.0)
    phys.create_character_controller(2, half_height=0.6, radius=0.35, position=(0.0, 0.95, 0.0))
    # Push diagonally (+x, +z).
    _step(phys, 0.1, 0.1)
    tx, _ty, tz, *_ = phys.get_transform(2)
    assert tx < 1.5, f"player penetrated wall (x={tx})"
    assert tz > 0.5, f"player did not slide along wall (z={tz})"


# ---------------------------------------------------------------------------
# B. Vertical movement regression
# ---------------------------------------------------------------------------


def test_player_falls_and_lands_on_ground():
    phys = PhysicsManager()
    # Ground slab top at y=0.
    phys.create_body(1, body_type="fixed", position=(0.0, -0.5, 0.0))
    phys.attach_box_collider(1, 10.0, 0.5, 10.0)
    # Player starts above ground.
    phys.create_character_controller(2, half_height=0.6, radius=0.35, position=(0.0, 3.0, 0.0))
    grounded = False
    for _ in range(120):
        _edx, _edy, _edz, grounded, _sliding = phys.move_character(2, 0.0, -0.1, 0.0, 1.0 / 60.0)
    _tx, ty, _tz, *_ = phys.get_transform(2)
    assert grounded, "player never became grounded"
    # Capsule bottom (half_height + radius = 0.95) should rest near y=0.
    assert ty < 1.2, f"player did not land (y={ty})"


def test_player_lands_on_box_top():
    phys = PhysicsManager()
    # Box top at y=1.0 (center 0.5, half 0.5).
    phys.create_body(1, body_type="fixed", position=(0.0, 0.5, 0.0))
    phys.attach_box_collider(1, 0.5, 0.5, 0.5)
    phys.create_character_controller(2, half_height=0.6, radius=0.35, position=(0.0, 3.0, 0.0))
    for _ in range(120):
        _edx, _edy, _edz, grounded, _sliding = phys.move_character(2, 0.0, -0.1, 0.0, 1.0 / 60.0)
    _tx, ty, _tz, *_ = phys.get_transform(2)
    # Should rest on top of the box (y ~ 1.0 + 0.95 = 1.95).
    assert ty > 1.5, f"player fell through box (y={ty})"
