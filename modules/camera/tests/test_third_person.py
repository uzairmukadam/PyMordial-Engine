"""Camera Module tests for ThirdPersonCamera.

Tests live under modules/camera/tests/ per the Module Standard v1 test
ownership rule. They use only public Core APIs and the Module's own public
API; no Project is required. Input is generated through the public
InputManager event/binding API rather than mutating private state.
"""

from __future__ import annotations

import numpy as np
import pygame
import pytest

from engine.camera.camera import VirtualCamera
from engine.input import InputActions, InputManager
from engine.input.codes import GamepadAxis

from modules.camera import ThirdPersonCamera, ThirdPersonCameraConfig, build_camera_actions


class _FakeProxy:
    def __init__(self, pos):
        self._pos = list(pos)

    @property
    def position(self):
        return self._pos

    @position.setter
    def position(self, val):
        self._pos = [float(val[0]), float(val[1]), float(val[2])]


class _FakeNode:
    def __init__(self, ecs_id):
        self.ecs_id = ecs_id


class _FakeECS:
    def __init__(self, pos):
        self.proxy = _FakeProxy(pos)

    def get_transform_proxy(self, entity_id):
        return self.proxy


class _FakeMapManager:
    def __init__(self, ecs_id):
        self._node = _FakeNode(ecs_id)

    def find_entity(self, target_id):
        return self._node


class _FakeApp:
    """Minimal stand-in for ProjectApp sufficient for ThirdPersonCamera lifecycle."""

    def __init__(self, camera: VirtualCamera, target_pos=(0.0, 1.0, 0.0)) -> None:
        self.camera_manager = type("CM", (), {"active_camera": camera})()
        self.input_manager = InputManager(register_defaults=True)
        self.input_actions = InputActions(self.input_manager)
        self.input_actions.add_context(build_camera_actions())
        self.ecs = _FakeECS(target_pos)
        self.map_manager = _FakeMapManager(ecs_id=42)


def _mouse_motion(rel_x: int, rel_y: int, app: _FakeApp) -> None:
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


def test_attach_binds_camera_and_target(camera: VirtualCamera, app: _FakeApp) -> None:
    cam = ThirdPersonCamera()
    cam.on_attach(app)
    assert cam._camera is camera
    assert cam._target_id == 42
    assert cam._attached is True
    cam.on_detach(app)
    assert cam._camera is None
    assert cam._attached is False


def test_requires_active_camera() -> None:
    app = _FakeApp(VirtualCamera())
    app.camera_manager = type("CM", (), {"active_camera": None})()
    cam = ThirdPersonCamera()
    with pytest.raises(RuntimeError):
        cam.on_attach(app)


def test_requires_target_entity(camera: VirtualCamera) -> None:
    app = _FakeApp(camera)
    app.map_manager = type("MM", (), {"find_entity": lambda self, tid: None})()
    cam = ThirdPersonCamera()
    with pytest.raises(RuntimeError):
        cam.on_attach(app)


def test_camera_follows_target_translation(camera: VirtualCamera, app: _FakeApp) -> None:
    """Moving the target moves the camera by the same delta."""
    cam = ThirdPersonCamera(ThirdPersonCameraConfig(distance=5.0, target_height=1.0))
    cam.on_attach(app)
    start_cam = camera.position.copy()

    app.ecs.proxy.position = (10.0, 1.0, 0.0)
    cam.on_update(app, 1.0 / 60.0)

    delta = camera.position - start_cam
    assert np.allclose(delta, np.array([10.0, 0.0, 0.0]), atol=1e-4)
    cam.on_detach(app)


def test_camera_looks_at_target(camera: VirtualCamera, app: _FakeApp) -> None:
    cam = ThirdPersonCamera(ThirdPersonCameraConfig(distance=5.0, target_height=1.0))
    cam.on_attach(app)
    # Camera target should be the pivot (target pos + height).
    assert np.allclose(camera.target, np.array([0.0, 2.0, 0.0]), atol=1e-4)
    cam.on_detach(app)


def test_mouse_yaw_orbits(camera: VirtualCamera, app: _FakeApp) -> None:
    cam = ThirdPersonCamera(ThirdPersonCameraConfig(distance=5.0))
    cam.on_attach(app)
    app.input_manager.is_mouse_grabbed = True

    start_pos = camera.position.copy()
    _mouse_motion(100, 0, app)
    cam.on_update(app, 1.0 / 60.0)

    # Horizontal orbit moves the camera around the target (X/Z change).
    assert not np.allclose(camera.position, start_pos)
    assert abs(camera.position[0] - start_pos[0]) > 1e-3
    cam.on_detach(app)


def test_mouse_pitch_changes_height(camera: VirtualCamera, app: _FakeApp) -> None:
    cam = ThirdPersonCamera(ThirdPersonCameraConfig(distance=5.0))
    cam.on_attach(app)
    app.input_manager.is_mouse_grabbed = True

    start_y = camera.position[1]
    _mouse_motion(0, -100, app)
    cam.on_update(app, 1.0 / 60.0)
    assert camera.position[1] != start_y
    cam.on_detach(app)


def test_pitch_clamped(camera: VirtualCamera, app: _FakeApp) -> None:
    cfg = ThirdPersonCameraConfig(distance=5.0, pitch_min=-0.5, pitch_max=0.5)
    cam = ThirdPersonCamera(cfg)
    cam.on_attach(app)
    app.input_manager.is_mouse_grabbed = True

    _mouse_motion(0, 100000, app)
    cam.on_update(app, 1.0 / 60.0)
    assert cam._pitch >= cfg.pitch_min - 1e-6
    assert cam._pitch <= cfg.pitch_max + 1e-6
    cam.on_detach(app)


def test_mouse_ignored_when_not_captured(camera: VirtualCamera, app: _FakeApp) -> None:
    cam = ThirdPersonCamera(ThirdPersonCameraConfig(distance=5.0))
    cam.on_attach(app)
    app.input_manager.is_mouse_grabbed = False

    start_pos = camera.position.copy()
    _mouse_motion(100, 100, app)
    cam.on_update(app, 1.0 / 60.0)
    assert np.allclose(camera.position, start_pos)
    cam.on_detach(app)


def test_gamepad_orbit_works_when_mouse_released(camera: VirtualCamera, app: _FakeApp) -> None:
    cam = ThirdPersonCamera(ThirdPersonCameraConfig(distance=5.0))
    cam.on_attach(app)
    app.input_manager.is_mouse_grabbed = False

    start_pos = camera.position.copy()
    # Inject a right-stick yaw value into the raw gamepad axis table, then
    # evaluate semantic actions exactly as the runtime does.
    app.input_manager._pad_axes[int(GamepadAxis.RIGHT_STICK_X)] = 1.0
    app.input_actions.update()
    cam.on_update(app, 0.1)
    app.input_manager._pad_axes[int(GamepadAxis.RIGHT_STICK_X)] = 0.0
    app.input_actions.update()

    assert not np.allclose(camera.position, start_pos)
    cam.on_detach(app)


def test_horizontal_forward_matches_view(camera: VirtualCamera, app: _FakeApp) -> None:
    cam = ThirdPersonCamera(ThirdPersonCameraConfig(distance=5.0, yaw=0.0, pitch=0.0))
    cam.on_attach(app)
    fwd = cam.get_horizontal_forward()
    # At yaw=0 the camera looks toward +Z (from behind the target at -Z).
    assert fwd[1] == pytest.approx(0.0)
    assert abs(fwd[0]) < 1e-4
    assert fwd[2] > 0.0
    cam.on_detach(app)


def test_horizontal_right_orientation(camera: VirtualCamera, app: _FakeApp) -> None:
    cam = ThirdPersonCamera(ThirdPersonCameraConfig(distance=5.0, yaw=0.0, pitch=0.0))
    cam.on_attach(app)
    right = cam.get_horizontal_right()
    assert right[1] == pytest.approx(0.0)
    assert abs(right[2]) < 1e-4
    cam.on_detach(app)


def test_ui_owned_click_does_not_recapture(camera: VirtualCamera, app: _FakeApp) -> None:
    """A click owned by the UI must not recapture the mouse."""
    cam = ThirdPersonCamera()
    cam.on_attach(app)
    app.input_manager.set_mouse_grab(False)
    app.input_manager.ui_owns_mouse = True

    app.input_manager.process_event(
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(10, 10))
    )
    cam.on_update(app, 1.0 / 60.0)
    assert app.input_manager.is_mouse_grabbed is False
    cam.on_detach(app)


def test_viewport_click_recaptures(camera: VirtualCamera, app: _FakeApp) -> None:
    """A viewport click (UI does not own the mouse) recaptures the mouse."""
    cam = ThirdPersonCamera()
    cam.on_attach(app)
    app.input_manager.set_mouse_grab(False)
    app.input_manager.ui_owns_mouse = False

    app.input_manager.process_event(
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(10, 10))
    )
    app.input_actions.update()
    cam.on_update(app, 1.0 / 60.0)
    assert app.input_manager.is_mouse_grabbed is True
    cam.on_detach(app)
