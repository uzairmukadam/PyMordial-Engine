"""Tests for the first-party Camera module."""

import numpy as np

import engine
from pymordial_camera import CameraRig, CameraRigModule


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
