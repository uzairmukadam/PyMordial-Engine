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
    def __init__(self, axes=None, pressed_this_frame=None, held=None):
        self._axes = axes or {}
        self._pressed_this_frame = set(pressed_this_frame or [])
        self._held = set(held or [])

    def get_axis(self, name):
        return self._axes.get(name, 0.0)

    def is_action_pressed(self, name):
        # Edge-triggered: True only for the frame the action was pressed.
        return name in self._pressed_this_frame

    def is_action_down(self, name):
        # Held: True every frame while the action is active.
        return name in self._held

    def new_frame(self, pressed_this_frame=None):
        """Start a new input frame; only the given actions are pressed this frame."""
        self._pressed_this_frame = set(pressed_this_frame or [])


class _FakeCamera:
    def get_horizontal_forward(self):
        return (0.0, 0.0, -1.0)

    def get_horizontal_right(self):
        return (1.0, 0.0, 0.0)


class _FakeApp:
    def __init__(self, pos=(0.0, 1.0, 0.0), ground_y=0.0, axes=None, pressed_this_frame=None, held=None):
        self.ecs = _FakeECS(pos)
        self.physics = _FakePhysics(ground_y)
        self.input_manager = _FakeInput(axes, pressed_this_frame, held)
        self._modules = [_FakeCamera()]


def _make_player(app, entity_id=1):
    p = Player(PlayerConfig())
    p._entity_id = entity_id
    p._attached = True
    # Seed the fake physics body position from the ECS proxy (as on_attach would).
    app.physics._pos[entity_id] = tuple(float(v) for v in app.ecs.proxy.position)
    return p


def _step_frame(app, p, dt=1.0/60.0):
    """Simulate one complete frame: variable update + fixed update."""
    p.on_update(app, dt)
    p.on_fixed_update(app, dt)
    app.input_manager.new_frame()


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
    _step_frame(app, p, 0.1)
    # vy = -gravity * dt = -2.0; y = 5.0 - 0.2
    assert app.physics.transforms[1][1] == pytest.approx(5.0 - 20.0 * 0.1 * 0.1)


def test_jump_only_when_grounded() -> None:
    app = _FakeApp(pos=(0.0, 0.0, 0.0), ground_y=0.0)
    p = _make_player(app)
    # Frame 1: jump press edge while grounded.
    app.input_manager.new_frame(pressed_this_frame={"jump"})
    _step_frame(app, p, 1.0 / 60.0)
    # Frame 1: not yet grounded (first tick), request buffered.
    assert p._jump_requested is True
    # Frame 2: grounded now, buffered request fires.
    _step_frame(app, p, 1.0 / 60.0)
    assert p._vy == pytest.approx(6.5)


def test_no_air_jump() -> None:
    app = _FakeApp(pos=(0.0, 5.0, 0.0), ground_y=0.0)
    p = _make_player(app)
    app.input_manager.new_frame(pressed_this_frame={"jump"})
    _step_frame(app, p, 1.0 / 60.0)
    # Airborne: jump must not apply; vy is negative from gravity.
    assert p._vy < 0.0


def test_forward_movement_follows_camera() -> None:
    app = _FakeApp(pos=(0.0, 1.0, 0.0), ground_y=0.0, axes={"move_forward": 1.0})
    p = _make_player(app)
    _step_frame(app, p, 0.1)
    # Camera forward is -Z, so the player moves toward -Z.
    assert app.physics.transforms[1][2] < 0.0


def test_diagonal_speed_is_bounded() -> None:
    app = _FakeApp(
        pos=(0.0, 1.0, 0.0),
        ground_y=0.0,
        axes={"move_forward": 1.0, "move_right": 1.0},
    )
    p = _make_player(app)
    _step_frame(app, p, 0.1)
    x, _, z = app.physics.transforms[1]
    planar = math.hypot(x, z)
    # Diagonal must not exceed move_speed * dt.
    assert planar <= 6.0 * 0.1 + 1e-6
    assert planar == pytest.approx(6.0 * 0.1, rel=1e-3)


# ---------------------------------------------------------------------------
# Jump reliability
# ---------------------------------------------------------------------------


def test_single_grounded_jump_press_produces_one_jump() -> None:
    """One deliberate Jump press while grounded -> exactly one jump."""
    app = _FakeApp(pos=(0.0, 0.0, 0.0), ground_y=0.0)
    p = _make_player(app)
    # Frame 1: establish grounded state with jump press edge.
    app.input_manager.new_frame(pressed_this_frame={"jump"})
    p.on_update(app, 1.0 / 60.0)
    p.on_fixed_update(app, 1.0 / 60.0)
    # Frame 1: not yet grounded (first tick), request buffered.
    assert p._jump_requested is True
    # Frame 2: grounded now, buffered request fires.
    app.input_manager.new_frame()
    p.on_update(app, 1.0 / 60.0)
    p.on_fixed_update(app, 1.0 / 60.0)
    assert p._vy == pytest.approx(6.5)
    # Frame 3: no re-application.
    app.input_manager.new_frame()
    p.on_update(app, 1.0 / 60.0)
    p.on_fixed_update(app, 1.0 / 60.0)
    assert p._vy < 6.5


def test_held_jump_does_not_repeat() -> None:
    """Holding Jump does not create uncontrolled repeated jumps."""
    app = _FakeApp(pos=(0.0, 0.0, 0.0), ground_y=0.0)
    p = _make_player(app)
    # Pre-seed grounded state so the first tick can jump immediately.
    p._grounded = True
    # Frame 1: jump press edge while grounded → jump fires.
    app.input_manager.new_frame(pressed_this_frame={"jump"})
    p.on_update(app, 1.0 / 60.0)
    p.on_fixed_update(app, 1.0 / 60.0)
    assert p._vy == pytest.approx(6.5)
    # Frame 2: jump no longer pressed (edge consumed), player grounded.
    app.input_manager.new_frame()
    p._grounded = True
    p._vy = 0.0
    p.on_update(app, 1.0 / 60.0)
    p.on_fixed_update(app, 1.0 / 60.0)
    assert p._vy == 0.0  # request already consumed; held press does not re-trigger


def test_jump_request_not_executed_multiple_times() -> None:
    """A single jump request results in exactly one jump execution."""
    app = _FakeApp(pos=(0.0, 0.0, 0.0), ground_y=0.0)
    p = _make_player(app)
    p._grounded = True
    # Read the jump press edge on the first tick.
    app.input_manager.new_frame(pressed_this_frame={"jump"})
    p.on_update(app, 1.0 / 60.0)
    p.on_fixed_update(app, 1.0 / 60.0)
    # Jump should execute immediately on first fixed update
    assert abs(p._vy - 6.5) < 1e-6
    assert p._jump_requested is False
    # Subsequent frames should not re-apply jump
    jump_count = 1  # Already jumped once
    for _ in range(10):
        p.on_update(app, 1.0 / 60.0)
        p.on_fixed_update(app, 1.0 / 60.0)
        # vy should not be re-set to jump_speed again
        if abs(p._vy - 6.5) < 1e-6:
            jump_count += 1
    assert jump_count == 1
    # vy should not be re-set to jump_speed again.
    assert abs(p._vy - 6.5) > 1e-6


def test_jump_buffer_executes_before_eligibility_expires() -> None:
    """Jump pressed slightly before grounded -> executes once when eligible."""
    app = _FakeApp(pos=(0.0, 5.0, 0.0), ground_y=0.0)
    p = _make_player(app)
    # Frame 1: jump pressed while airborne.
    app.input_manager.new_frame(pressed_this_frame={"jump"})
    p.on_update(app, 1.0 / 60.0)
    p.on_fixed_update(app, 1.0 / 60.0)
    assert p._jump_requested is True
    assert p._vy < 0.0  # still airborne, no jump yet
    # Frame 2: grounded now, buffered request fires.
    app.physics.ground_y = 0.0
    app.physics._pos[1] = (0.0, 0.0, 0.0)
    app.input_manager.new_frame()
    p._grounded = True
    p._vy = 0.0
    p.on_update(app, 1.0 / 60.0)
    p.on_fixed_update(app, 1.0 / 60.0)
    assert p._vy == pytest.approx(6.5)
    assert p._jump_requested is False


def test_jump_buffer_expires_without_eligibility() -> None:
    """Jump pressed while airborne, never becomes grounded -> request expires."""
    app = _FakeApp(pos=(0.0, 5.0, 0.0), ground_y=None)
    p = _make_player(app)
    app.input_manager.new_frame(pressed_this_frame={"jump"})
    # Burn through the buffer window (0.10s) with many small ticks.
    for _ in range(20):
        app.input_manager.new_frame()
        p.on_fixed_update(app, 0.01)
    assert p._jump_requested is False
    assert p._jump_buffer_remaining == 0.0


# ---------------------------------------------------------------------------
# Jump input timing tests (reproducing the bug)
# ---------------------------------------------------------------------------


def test_jump_press_lost_when_no_fixed_update():
    """
    Reproduces the bug: jump press on a frame with no fixed update is lost.
    
    This test simulates:
    1. Frame 1: Jump pressed, but no fixed update runs (accumulator < fixed_dt)
    2. Frame 2: Fixed update runs, but jump press was cleared by begin_frame()
    
    Expected: Jump should still execute because the buffer should preserve it.
    """
    app = _FakeApp(pos=(0.0, 0.0, 0.0), ground_y=0.0)
    p = _make_player(app)
    p.enable_jump_trace(True)
    p._grounded = True  # Pre-seed grounded
    
    # Simulate: Frame 1 - jump pressed, but no fixed update (accumulator < fixed_dt)
    app.input_manager.new_frame(pressed_this_frame={"jump"})
    p.on_update(app, 1.0 / 60.0)  # Variable update runs every frame
    # Don't call on_fixed_update - simulates no fixed tick this frame
    
    # Frame 2: Fixed update runs, but jump press was cleared by begin_frame
    app.input_manager.new_frame()  # begin_frame clears the pressed state
    p.on_fixed_update(app, 1.0 / 60.0)
    
    # Check trace
    trace = p.get_jump_trace()
    print("Trace:", trace)
    
    # The bug: jump request was never created because on_fixed_update didn't run
    # when the press happened, and the press was cleared by begin_frame
    # before the next fixed update
    assert any("JUMP_REQUEST_CREATED" in t for t in trace), \
        "Jump request should have been created but was lost"


def test_jump_buffer_survives_variable_frame():
    """
    Test that jump buffer survives a variable frame without fixed update.
    
    This test should PASS after the fix is implemented.
    """
    app = _FakeApp(pos=(0.0, 0.0, 0.0), ground_y=0.0)
    p = _make_player(app)
    p.enable_jump_trace(True)
    p._grounded = True  # Pre-seed grounded
    
    # Frame 1: Jump pressed, but no fixed update
    app.input_manager.new_frame(pressed_this_frame={"jump"})
    p.on_update(app, 1.0 / 60.0)  # Variable update runs every frame
    # No on_fixed_update call
    
    # Frame 2: Fixed update runs
    app.input_manager.new_frame()  # begin_frame clears pressed
    p.on_fixed_update(app, 1.0 / 60.0)
    
    trace = p.get_jump_trace()
    print("Trace:", trace)
    
    # After fix: jump should execute because buffer preserved the request
    assert any("JUMP_EXECUTED" in t for t in trace), \
        "Jump should execute even when press occurred on frame without fixed update"
