"""Player Module tests (B2): config, movement vector, grounding/jump transitions.

These tests exercise the Player's pure logic against a lightweight fake app so
they stay deterministic and do not require a GPU or a real Rapier world.
"""

from __future__ import annotations

import math

import pytest

from modules.player import PlayerConfig, Player


class _FakeProxy:
    def __init__(self, pos):
        self._pos = list(pos)

    @property
    def position(self):
        return self._pos

    @position.setter
    def position(self, val):
        self._pos = [float(val[0]), float(val[1]), float(val[2])]


class _FakeECS:
    def __init__(self, pos):
        self.proxy = _FakeProxy(pos)

    def get_transform_proxy(self, entity_id):
        return self.proxy


class _FakePhysics:
    def __init__(self, ground_y=None):
        self.ground_y = ground_y
        self.transforms = {}
        self._pos = {}

    def create_character_controller(self, entity_id, half_height=0.5, radius=0.4,
                                    max_slope_deg=45.0, step_height=0.3,
                                    snap_to_ground=0.2, position=(0.0, 0.0, 0.0)):
        self._pos[entity_id] = tuple(float(v) for v in position)

    def move_character(self, entity_id, dx, dy, dz, dt):
        """Fake KCC: apply desired movement, clamp to ground, report grounded."""
        px, py, pz = self._pos.get(entity_id, (0.0, 0.0, 0.0))
        nx, ny, nz = px + dx, py + dy, pz + dz
        grounded = False
        if self.ground_y is not None and ny <= self.ground_y + 1e-6:
            ny = self.ground_y
            grounded = True
        self._pos[entity_id] = (nx, ny, nz)
        self.transforms[entity_id] = (nx, ny, nz)
        return (dx, ny - py, dz, grounded, False)

    def get_transform(self, entity_id):
        x, y, z = self._pos.get(entity_id, (0.0, 0.0, 0.0))
        return (x, y, z, 0.0, 0.0, 0.0, 1.0)

    def raycast(self, origin, direction, max_distance=1000.0, solid=True):
        if self.ground_y is None:
            return None
        if direction[1] >= 0.0:
            return None
        dist = origin[1] - self.ground_y
        if 0.0 <= dist <= max_distance:
            return (999, dist, (0.0, 1.0, 0.0))
        return None

    def set_transform(self, entity_id, position, rotation=(0.0, 0.0, 0.0, 1.0)):
        self.transforms[entity_id] = tuple(float(v) for v in position)
        self._pos[entity_id] = tuple(float(v) for v in position)

    def create_body(self, *a, **k):
        pass

    def attach_primitive_collider(self, *a, **k):
        pass

    def remove_body(self, entity_id):
        return True


class _FakeInput:
    def __init__(self, axes=None, pressed=None):
        self._axes = axes or {}
        self._pressed = pressed or set()

    def get_axis(self, name):
        return self._axes.get(name, 0.0)

    def is_action_pressed(self, name):
        return name in self._pressed


class _FakeCamera:
    def get_horizontal_forward(self):
        return (0.0, 0.0, -1.0)

    def get_horizontal_right(self):
        return (1.0, 0.0, 0.0)


class _FakeApp:
    def __init__(self, pos=(0.0, 1.0, 0.0), ground_y=0.0, axes=None, pressed=None):
        self.ecs = _FakeECS(pos)
        self.physics = _FakePhysics(ground_y)
        self.input_manager = _FakeInput(axes, pressed)
        self._modules = [_FakeCamera()]


def _make_player(app, entity_id=1):
    p = Player(PlayerConfig())
    p._entity_id = entity_id
    p._attached = True
    # Seed the fake physics body position from the ECS proxy (as on_attach would).
    app.physics._pos[entity_id] = tuple(float(v) for v in app.ecs.proxy.position)
    return p


def test_config_defaults() -> None:
    cfg = PlayerConfig()
    assert cfg.move_speed == pytest.approx(6.0)
    assert cfg.jump_speed == pytest.approx(6.5)
    assert cfg.capsule_half_height == pytest.approx(0.6)
    assert cfg.capsule_radius == pytest.approx(0.35)
    assert cfg.gravity == pytest.approx(20.0)


def test_grounded_when_ray_hits_floor() -> None:
    app = _FakeApp(pos=(0.0, 0.0, 0.0), ground_y=0.0)
    p = _make_player(app)
    p.on_fixed_update(app, 1.0 / 60.0)
    assert p.grounded is True


def test_not_grounded_when_airborne() -> None:
    app = _FakeApp(pos=(0.0, 5.0, 0.0), ground_y=0.0)
    p = _make_player(app)
    p.on_fixed_update(app, 1.0 / 60.0)
    assert p.grounded is False


def test_gravity_pulls_down_when_airborne() -> None:
    app = _FakeApp(pos=(0.0, 5.0, 0.0), ground_y=0.0)
    p = _make_player(app)
    p.on_fixed_update(app, 0.1)
    # vy = -gravity * dt = -2.0; y = 5.0 - 0.2
    assert app.physics.transforms[1][1] == pytest.approx(5.0 - 20.0 * 0.1 * 0.1)


def test_jump_only_when_grounded() -> None:
    app = _FakeApp(pos=(0.0, 0.0, 0.0), ground_y=0.0, pressed={"jump"})
    p = _make_player(app)
    # First tick establishes grounded state; second tick applies the jump.
    p.on_fixed_update(app, 1.0 / 60.0)
    p.on_fixed_update(app, 1.0 / 60.0)
    assert p._vy == pytest.approx(6.5)


def test_no_air_jump() -> None:
    app = _FakeApp(pos=(0.0, 5.0, 0.0), ground_y=0.0, pressed={"jump"})
    p = _make_player(app)
    p.on_fixed_update(app, 1.0 / 60.0)
    # Airborne: jump must not apply; vy is negative from gravity.
    assert p._vy < 0.0


def test_forward_movement_follows_camera() -> None:
    app = _FakeApp(pos=(0.0, 1.0, 0.0), ground_y=0.0, axes={"move_forward": 1.0})
    p = _make_player(app)
    p.on_fixed_update(app, 0.1)
    # Camera forward is -Z, so the player moves toward -Z.
    assert app.physics.transforms[1][2] < 0.0


def test_diagonal_speed_is_bounded() -> None:
    app = _FakeApp(
        pos=(0.0, 1.0, 0.0),
        ground_y=0.0,
        axes={"move_forward": 1.0, "move_right": 1.0},
    )
    p = _make_player(app)
    p.on_fixed_update(app, 0.1)
    x, _, z = app.physics.transforms[1]
    planar = math.hypot(x, z)
    # Diagonal must not exceed move_speed * dt.
    assert planar <= 6.0 * 0.1 + 1e-6
    assert planar == pytest.approx(6.0 * 0.1, rel=1e-3)
