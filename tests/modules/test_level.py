"""Tests for the first-party Level module."""

import time

import numpy as np

import engine
from pymordial_level import Level, LevelManager, SpawnPoint


def _make_app():
    app = engine.Application(engine.AppConfig(name="level-test", headless=True))
    app.start_physics()
    app.start_world()
    return app


def test_level_boxes_trimesh_and_cleanup():
    app = _make_app()
    try:
        level = Level("demo")
        level.add_spawn_point(SpawnPoint("start", position=(0.0, 1.0, 4.0)))
        level.activate(app)

        box = level.add_box(app, (0.0, -0.5, 0.0), (10.0, 0.5, 10.0), name="ground")
        assert app.ecs.is_alive(box)
        assert app.ecs.has_component(box, engine.PhysicsBody)

        verts = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32
        )
        idx = np.array([0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3], dtype=np.uint32)
        tri = level.add_trimesh(app, verts, idx, position=(5.0, 0.0, 0.0), name="tetra")
        assert app.ecs.is_alive(tri)
        assert app.ecs.has_component(tri, engine.PhysicsBody)

        assert len(level.shapes) == 2
        assert level.active_spawn.name == "start"

        level.deactivate(app)
        assert not app.ecs.is_alive(box)
        assert not app.ecs.is_alive(tri)
        assert level.shapes == []
    finally:
        app.shutdown()


def test_level_sphere_capsule_and_convex_hull_helpers():
    app = _make_app()
    try:
        level = Level("shapes")
        level.activate(app)
        sphere = level.add_sphere(app, (0.0, 1.0, 0.0), 0.5, name="sphere")
        capsule = level.add_capsule(app, (2.0, 1.0, 0.0), 0.3, 0.5, name="capsule")
        hull = level.add_convex_hull(
            app,
            (4.0, 1.0, 0.0),
            [
                [0.5, 0.0, 0.0],
                [-0.5, 0.0, 0.0],
                [0.0, 0.5, 0.0],
                [0.0, -0.5, 0.0],
                [0.0, 0.0, 0.5],
                [0.0, 0.0, -0.5],
            ],
            name="hull",
        )
        for entity in (sphere, capsule, hull):
            assert app.ecs.is_alive(entity)
            assert app.ecs.has_component(entity, engine.PhysicsBody)
        kinds = [shape.kind for shape in level.shapes]
        assert kinds == ["sphere", "capsule", "convex_hull"]

        level.deactivate(app)
        for entity in (sphere, capsule, hull):
            assert not app.ecs.is_alive(entity)
    finally:
        app.shutdown()


def test_level_manager_async_transition_and_spawns():
    app = _make_app()
    app.start()
    try:
        manager = LevelManager()
        level = Level("next")
        level.add_spawn_point(SpawnPoint("entry", position=(1.0, 2.0, 3.0)))
        manager.register(level)
        result = {}

        def prepare():
            time.sleep(0.01)
            return {"ready": True}

        manager.transition_to(
            app,
            level,
            prepare=prepare,
            on_ready=lambda lv, res: result.update(level=lv.level_id, res=res),
        )
        deadline = time.monotonic() + 2.0
        while not result and time.monotonic() < deadline:
            app.step(frame_time=1.0 / 60.0)
            time.sleep(0.001)
        assert result == {"level": "next", "res": {"ready": True}}
        assert manager.current is level
        assert level.state == "active"
    finally:
        app.shutdown()
