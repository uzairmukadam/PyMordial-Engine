"""Tests for the first-party Camera module."""

import numpy as np

import engine
from pymordial_camera import CameraMode, CameraRig, CameraRigModule


class _FakeActions:
    def __init__(self, value=(0.0, 0.0)):
        self.value = value
        self.active_control_scheme = "keyboard_mouse"

    def axis2d(self, name):
        return self.value


def _make_world_with_target():
    ecs = engine.World()
    entity = ecs.create_entity()
    ecs.add_transform(entity)
    ecs.set_trs(entity, (3.0, 2.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
    return ecs, entity


def test_camera_rig_follows_target_and_snaps():
    ecs, target = _make_world_with_target()
    camera = engine.PerspectiveCamera(
        position=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
    )
    rig = CameraRig(camera=camera, ecs=ecs, target_entity=target, distance=5.0)
    rig.update(1.0 / 60.0)
    assert np.isfinite(camera.position).all()
    # Focus is target + default focus offset (0, 1.2, 0).
    assert camera.target[0] == 3.0
    assert camera.target[1] == 3.2


def test_camera_rig_orbit_input_changes_yaw():
    ecs, target = _make_world_with_target()
    camera = engine.PerspectiveCamera(
        position=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
    )
    rig = CameraRig(camera=camera, ecs=ecs, target_entity=target)
    rig.set_actions(_FakeActions((0.5, 0.0)))
    yaw = rig.yaw
    for _ in range(3):
        rig.update(1.0 / 60.0)
    assert rig.yaw != yaw


class _FlyActions:
    def __init__(self, move=(0.0, 0.0), up=False, down=False, sprint=False):
        self.move = move
        self.up = up
        self.down = down
        self.sprint = sprint
        self.active_control_scheme = "keyboard_mouse"

    def axis2d(self, name):
        return self.move if name == "move" else (0.0, 0.0)

    def held(self, name):
        if name == "jump":
            return self.up
        if name == "descend":
            return self.down
        if name == "sprint":
            return self.sprint
        return False


def test_camera_rig_flycam_moves_and_looks():
    ecs, target = _make_world_with_target()
    camera = engine.PerspectiveCamera(
        position=np.array([0.0, 5.0, 10.0], dtype=np.float32),
        target=np.array([0.0, 5.0, 9.0], dtype=np.float32),
    )
    rig = CameraRig(camera=camera, ecs=ecs, target_entity=target, mode=CameraMode.FLYCAM)
    rig.set_actions(_FlyActions(move=(0.0, 1.0)))
    start = camera.position.copy()
    rig.update(0.1)
    # yaw=0, pitch=-0.35 -> forward is mostly -Z with slight downward pitch.
    assert camera.position[2] < start[2] - 0.5
    assert abs(camera.position[0] - start[0]) < 1e-4

    # Vertical input moves up.
    rig.set_actions(_FlyActions(up=True))
    before_y = camera.position[1]
    rig.update(0.1)
    assert camera.position[1] > before_y + 0.3


def test_camera_rig_toggle_mode_between_third_person_and_flycam():
    ecs, target = _make_world_with_target()
    camera = engine.PerspectiveCamera(
        position=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
    )
    rig = CameraRig(camera=camera, ecs=ecs, target_entity=target)
    assert rig.mode is CameraMode.THIRD_PERSON
    rig.update(1.0 / 60.0)
    orbit_position = camera.position.copy()
    assert rig.toggle_mode() is CameraMode.FLYCAM
    assert np.allclose(rig.fly_position, orbit_position)
    rig.set_actions(_FlyActions())
    rig.update(1.0 / 60.0)
    assert np.allclose(camera.position, orbit_position)
    rig.toggle_mode()
    assert rig.mode is CameraMode.THIRD_PERSON
    rig.update(1.0 / 60.0)
    assert camera.target[0] == 3.0


def test_camera_rig_module_updates_rigs():
    ecs, target = _make_world_with_target()
    camera = engine.PerspectiveCamera(
        position=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
    )
    rig = CameraRig(camera=camera, ecs=ecs, target_entity=target)
    module = CameraRigModule()
    module.add_rig(rig)
    app = engine.Application(engine.AppConfig(name="camera-test", headless=True))
    app.add_module_instance(module)
    app.start()
    try:
        app.step(frame_time=1.0 / 60.0)
        assert np.isfinite(camera.position).all()
    finally:
        app.shutdown()
