"""Camera Module tests for FlyCamera.

Tests live under modules/camera/tests/ per the Module Standard v1 test
ownership rule. They use only public Core APIs and the Module's own public
API; no Project is required. Input is generated through the public
InputManager event/binding API, then evaluated into semantic actions exactly
as the runtime does, so the camera is exercised through its real input path.
"""

from __future__ import annotations

import numpy as np
import pygame
import pytest

from engine.camera.camera import VirtualCamera
from engine.input import InputActions, InputManager
from engine.input.codes import Key

from modules.camera import FlyCamera, FlyCameraConfig, build_camera_actions


class _FakeApp:
    """Minimal stand-in for ProjectApp sufficient for FlyCamera lifecycle."""

    def __init__(self, camera: VirtualCamera) -> None:
        self.camera_manager = type("CM", (), {"active_camera": camera})()
        self.input_manager = InputManager(register_defaults=True)
        self.input_actions = InputActions(self.input_manager)
        self.input_actions.add_context(build_camera_actions())


def _press(keys: list[int], app: _FakeApp) -> None:
    """Simulate key press events, recompute axes, and evaluate actions."""
    for k in keys:
        event = pygame.event.Event(pygame.KEYDOWN, key=k)
        app.input_manager.process_event(event)
    app.input_manager.update_axes()
    app.input_actions.update()


def _release(keys: list[int], app: _FakeApp) -> None:
    """Simulate key release events, recompute axes, and evaluate actions."""
    for k in keys:
        event = pygame.event.Event(pygame.KEYUP, key=k)
        app.input_manager.process_event(event)
    app.input_manager.update_axes()
    app.input_actions.update()


def _mouse_motion(rel_x: int, rel_y: int, app: _FakeApp) -> None:
    """Simulate mouse motion and evaluate actions from the new delta."""
    event = pygame.event.Event(
        pygame.MOUSEMOTION, pos=(0, 0), rel=(rel_x, rel_y), buttons=(0, 0, 0)
    )
    app.input_manager.process_event(event)
    app.input_actions.update()


@pytest.fixture
def camera() -> VirtualCamera:
    return VirtualCamera(position=(0.0, 3.0, 8.0), target=(0.0, 1.0, 0.0), fov=60.0)


@pytest.fixture
def app(camera: VirtualCamera) -> _FakeApp:
    return _FakeApp(camera)


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


def test_flycamera_attach_detach(camera: VirtualCamera, app: _FakeApp) -> None:
    """FlyCamera attaches to the active camera and detaches cleanly."""
    cam = FlyCamera()
    cam.on_attach(app)
    assert cam._camera is camera
    assert cam._attached is True
    cam.on_detach(app)
    assert cam._camera is None
    assert cam._attached is False
    assert cam._actions is None
    assert cam._mouse_grabbed is False


def test_flycamera_requires_active_camera() -> None:
    """FlyCamera raises when no active camera exists."""
    app = _FakeApp(VirtualCamera())
    app.camera_manager = type("CM", (), {"active_camera": None})()
    cam = FlyCamera()
    with pytest.raises(RuntimeError):
        cam.on_attach(app)


def test_flycamera_config_specialization() -> None:
    """Project-chosen config values are honored without editing Module source."""
    cfg = FlyCameraConfig(speed=12.0, boost_multiplier=3.0)
    cam = FlyCamera()
    cam.config = cfg
    assert cam.config.speed == 12.0
    assert cam.config.boost_multiplier == 3.0


def test_flycamera_attach_no_orientation_jump(camera: VirtualCamera, app: _FakeApp) -> None:
    """Attachment initializes yaw/pitch from current camera orientation."""
    cam = FlyCamera()
    cam.on_attach(app)
    fwd = camera.get_forward_vector()
    expected_yaw, expected_pitch = FlyCamera._yaw_pitch_from_forward(fwd)
    assert abs(cam._yaw - expected_yaw) < 1e-4
    assert abs(cam._pitch - expected_pitch) < 1e-4
    cam.on_detach(app)


# ---------------------------------------------------------------------------
# Movement
# ---------------------------------------------------------------------------


def test_flycamera_w_moves_forward(camera: VirtualCamera, app: _FakeApp) -> None:
    """W moves the camera forward along its look direction."""
    cam = FlyCamera()
    cam.config = FlyCameraConfig(speed=10.0)
    cam.on_attach(app)

    start = camera.position.copy()
    _press([Key.W], app)
    cam.on_update(app, 0.1)
    _release([Key.W], app)

    fwd = camera.get_forward_vector()
    fwd[1] = 0.0
    fwd = fwd / float(np.linalg.norm(fwd))
    expected = start + fwd * 10.0 * 0.1
    assert np.allclose(camera.position, expected, atol=1e-3)
    cam.on_detach(app)


def test_flycamera_s_moves_backward(camera: VirtualCamera, app: _FakeApp) -> None:
    """S moves the camera backward along its look direction."""
    cam = FlyCamera()
    cam.config = FlyCameraConfig(speed=10.0)
    cam.on_attach(app)

    start = camera.position.copy()
    _press([Key.S], app)
    cam.on_update(app, 0.1)
    _release([Key.S], app)

    fwd = camera.get_forward_vector()
    fwd[1] = 0.0
    fwd = fwd / float(np.linalg.norm(fwd))
    expected = start - fwd * 10.0 * 0.1
    assert np.allclose(camera.position, expected, atol=1e-3)
    cam.on_detach(app)


def test_flycamera_a_d_strafe(camera: VirtualCamera, app: _FakeApp) -> None:
    """A/D strafe left/right."""
    cam = FlyCamera()
    cam.config = FlyCameraConfig(speed=10.0)
    cam.on_attach(app)

    start = camera.position.copy()
    _press([Key.D], app)
    cam.on_update(app, 0.1)
    _release([Key.D], app)

    fwd = camera.get_forward_vector()
    fwd[1] = 0.0
    fwd = fwd / float(np.linalg.norm(fwd))
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, world_up)
    right = right / float(np.linalg.norm(right))
    expected = start + right * 10.0 * 0.1
    assert np.allclose(camera.position, expected, atol=1e-3)
    cam.on_detach(app)


def test_flycamera_space_lctrl_vertical(camera: VirtualCamera, app: _FakeApp) -> None:
    """Space moves up, LCTRL moves down."""
    cam = FlyCamera()
    cam.config = FlyCameraConfig(speed=10.0)
    cam.on_attach(app)

    start = camera.position.copy()
    _press([Key.SPACE], app)
    cam.on_update(app, 0.1)
    _release([Key.SPACE], app)
    assert camera.position[1] > start[1]

    raised = camera.position[1]
    _press([Key.LCTRL], app)
    cam.on_update(app, 0.1)
    _release([Key.LCTRL], app)
    assert camera.position[1] < raised
    cam.on_detach(app)


def test_flycamera_boost_increases_speed(camera: VirtualCamera, app: _FakeApp) -> None:
    """Holding boost moves farther than the same input without boost."""
    cam = FlyCamera()
    cam.config = FlyCameraConfig(speed=10.0, boost_multiplier=2.0)
    cam.on_attach(app)

    start = camera.position.copy()
    _press([Key.W], app)
    cam.on_update(app, 0.1)
    _release([Key.W], app)
    normal = float(np.linalg.norm(camera.position - start))

    start = camera.position.copy()
    _press([Key.W, Key.LSHIFT], app)
    cam.on_update(app, 0.1)
    _release([Key.W, Key.LSHIFT], app)
    boosted = float(np.linalg.norm(camera.position - start))

    assert boosted > normal * 1.5
    cam.on_detach(app)


# ---------------------------------------------------------------------------
# Mouse look
# ---------------------------------------------------------------------------


def test_flycamera_mouse_yaw(camera: VirtualCamera, app: _FakeApp) -> None:
    """Mouse yaw changes the camera's forward direction (right -> look right)."""
    cam = FlyCamera()
    cam.config = FlyCameraConfig(speed=0.0)
    cam.on_attach(app)
    app.input_manager.is_mouse_grabbed = True

    start_fwd = camera.get_forward_vector().copy()
    _mouse_motion(50, 0, app)
    cam.on_update(app, 0.016)

    new_fwd = camera.get_forward_vector()
    assert new_fwd[0] > start_fwd[0]
    cam.on_detach(app)


def test_flycamera_mouse_up_looks_up(camera: VirtualCamera, app: _FakeApp) -> None:
    """Mouse up looks up (Y corrected through the action binding)."""
    cam = FlyCamera()
    cam.config = FlyCameraConfig(speed=0.0)
    cam.on_attach(app)
    app.input_manager.is_mouse_grabbed = True

    start_fwd = camera.get_forward_vector().copy()
    # Screen-space up is negative rel_y.
    _mouse_motion(0, -50, app)
    cam.on_update(app, 0.016)
    assert camera.get_forward_vector()[1] > start_fwd[1]
    cam.on_detach(app)


def test_flycamera_mouse_down_looks_down(camera: VirtualCamera, app: _FakeApp) -> None:
    """Mouse down looks down."""
    cam = FlyCamera()
    cam.config = FlyCameraConfig(speed=0.0)
    cam.on_attach(app)
    app.input_manager.is_mouse_grabbed = True

    start_fwd = camera.get_forward_vector().copy()
    _mouse_motion(0, 50, app)
    cam.on_update(app, 0.016)
    assert camera.get_forward_vector()[1] < start_fwd[1]
    cam.on_detach(app)


def test_flycamera_mouse_ignored_when_not_captured(camera: VirtualCamera, app: _FakeApp) -> None:
    """Mouse motion must not rotate the camera while the mouse is not captured."""
    cam = FlyCamera()
    cam.config = FlyCameraConfig(speed=0.0)
    cam.on_attach(app)
    app.input_manager.is_mouse_grabbed = False

    start_fwd = camera.get_forward_vector().copy()
    _mouse_motion(100, 100, app)
    cam.on_update(app, 0.016)

    assert np.allclose(camera.get_forward_vector(), start_fwd)
    cam.on_detach(app)


def test_flycamera_pitch_clamped(camera: VirtualCamera, app: _FakeApp) -> None:
    """Pitch is clamped so the camera cannot flip over the poles."""
    cam = FlyCamera()
    cam.config = FlyCameraConfig(speed=0.0)
    cam.on_attach(app)
    app.input_manager.is_mouse_grabbed = True

    _mouse_motion(0, 10000, app)
    cam.on_update(app, 0.016)
    fwd = camera.get_forward_vector()
    assert fwd[1] < 1.0
    cam.on_detach(app)


# ---------------------------------------------------------------------------
# Timestep
# ---------------------------------------------------------------------------


def test_flycamera_dt_controls_displacement(camera: VirtualCamera, app: _FakeApp) -> None:
    """Equal input for equal simulated duration yields equal displacement
    regardless of update rate (dt is the canonical timestep)."""
    cam = FlyCamera()
    cam.config = FlyCameraConfig(speed=10.0)
    cam.on_attach(app)

    def displacement(dt: float) -> float:
        start = camera.position.copy()
        _press([Key.W], app)
        cam.on_update(app, dt)
        _release([Key.W], app)
        return float(np.linalg.norm(camera.position - start))

    d_small = displacement(0.016)
    d_large = displacement(0.032)
    assert abs(d_large - 2.0 * d_small) < 0.02
    cam.on_detach(app)


# ---------------------------------------------------------------------------
# Lifecycle idempotency
# ---------------------------------------------------------------------------


def test_flycamera_repeated_attach_detach(camera: VirtualCamera, app: _FakeApp) -> None:
    """Repeated attach/detach cycles leave the Module in a clean state."""
    cam = FlyCamera()
    cam.on_attach(app)
    cam.on_detach(app)
    cam.on_attach(app)
    assert cam._camera is camera
    assert cam._attached is True
    cam.on_detach(app)
    assert cam._camera is None
    assert cam._attached is False


def test_flycamera_detach_cleans_module_state(camera: VirtualCamera, app: _FakeApp) -> None:
    """Detach clears Module-owned references and releases mouse grab."""
    cam = FlyCamera()
    cam.on_attach(app)
    assert cam._camera is camera
    assert cam._actions is app.input_actions
    cam.on_detach(app)
    assert cam._camera is None
    assert cam._actions is None
    assert cam._mouse_grabbed is False


# ---------------------------------------------------------------------------
# Active camera reaches render-facing path
# ---------------------------------------------------------------------------


def test_flycamera_updated_camera_reaches_render_path(camera: VirtualCamera, app: _FakeApp) -> None:
    """The normal render path reads CameraManager.active_camera after FlyCamera
    updates it, not hard-coded values."""
    cam = FlyCamera()
    cam.config = FlyCameraConfig(speed=10.0)
    cam.on_attach(app)

    start = camera.position.copy()
    _press([Key.W], app)
    cam.on_update(app, 0.1)
    _release([Key.W], app)

    active = app.camera_manager.active_camera
    assert active is camera
    assert not np.allclose(active.position, start)
    cam.on_detach(app)
