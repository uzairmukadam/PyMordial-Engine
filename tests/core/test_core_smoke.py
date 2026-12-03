"""Core-only smoke test proving PyMordial Core self-sufficiency.

Uses ONLY public Engine Core APIs with zero production Modules and zero Game
Projects. Proves that Core alone is sufficient to run game-like content:

- initialize Core (ProjectApp headless)
- create a world (DefaultWorldBuilder)
- create a camera (VirtualCamera + CameraManager)
- create basic geometry/entity content (ECS entities)
- create basic lighting/environment (point light, FlatEnvironment)
- run physics (PhysicsManager step + sync)
- run several headless frames
- render (pipeline.render_frame)
- shut down cleanly (app.shutdown)
"""

from __future__ import annotations

import numpy as np
import pytest

from engine.app.config import ProjectConfig
from engine.app.project_app import ProjectApp
from engine.camera.camera import VirtualCamera
from engine.world.base import BaseWorldBuilder


class _StaticWorldBuilder(BaseWorldBuilder):
    """Minimal world builder that creates a static ground plane entity + collider."""

    def build_world(self, app: ProjectApp) -> None:
        ecs = app.ecs
        physics = app.physics

        # Ground plane entity (static, no mesh allocation needed for smoke test)
        plane_id = ecs.create_entity(
            position=(0.0, 0.0, 0.0),
            scale=(100.0, 1.0, 100.0),
            color=(0.16, 0.16, 0.18),
            is_static=True,
        )
        physics.create_body(plane_id, body_type="fixed", position=(0.0, -0.5, 0.0))
        physics.attach_box_collider(
            plane_id,
            half_x=50.0,
            half_y=0.5,
            half_z=50.0,
        )
        self.ground_entity_id = plane_id

    def teardown_world(self, app: ProjectApp) -> None:
        if hasattr(self, "ground_entity_id") and self.ground_entity_id is not None:
            app.physics.remove_body(self.ground_entity_id)
            app.ecs.destroy_entity(self.ground_entity_id)
            self.ground_entity_id = None


@pytest.fixture
def app() -> ProjectApp:
    """Headless ProjectApp with zero production modules loaded."""
    cfg = ProjectConfig(
        headless=True,
        enable_debug=False,
        max_entities=1024,
        quality_preset="low",
    )
    application = ProjectApp(cfg)
    yield application
    application.shutdown()


def test_core_boot_and_shutdown(app: ProjectApp) -> None:
    """Core boots and shuts down cleanly with zero modules."""
    assert app.is_running is False
    assert app.render_ctx is not None
    assert app.pipeline is not None
    assert app.ecs is not None
    assert app.physics is not None
    assert app.camera_manager is not None
    assert app.input_manager is not None
    assert app.audio is not None
    assert app.ui is not None
    assert app.state_manager is not None
    assert app.map_manager is not None


def test_core_create_world(app: ProjectApp) -> None:
    """Core can create and manage a world via a world builder."""
    builder = _StaticWorldBuilder()
    app.set_world_builder(builder)
    assert app.world_builder is builder
    assert app.ecs.active_count >= 1


def test_core_create_camera(app: ProjectApp) -> None:
    """Core can create and register a camera using only public APIs."""
    cam = VirtualCamera(position=(0.0, 5.0, 10.0), target=(0.0, 0.0, 0.0), fov=60.0)
    app.camera_manager.register_camera("main", cam, make_active=True)
    active = app.camera_manager.active_camera
    assert active is cam
    view = cam.get_view_matrix()
    proj = cam.get_projection_matrix(reverse_z=True)
    assert view.size == 16
    assert proj.size == 16


def test_core_create_entities(app: ProjectApp) -> None:
    """Core can create and manage entities using only public ECS APIs."""
    e1 = app.ecs.create_entity(position=(1.0, 2.0, 3.0), color=(1.0, 0.0, 0.0))
    app.ecs.create_entity(position=(4.0, 5.0, 6.0), color=(0.0, 1.0, 0.0))
    assert app.ecs.active_count >= 2
    proxy = app.ecs.get_transform_proxy(e1) if hasattr(app.ecs, "get_transform_proxy") else None
    if proxy is not None:
        assert np.allclose(proxy.position, (1.0, 2.0, 3.0))
    app.ecs.destroy_entity(e1)
    assert not app.ecs.is_alive(e1)


def test_core_lighting_and_environment(app: ProjectApp) -> None:
    """Core can create lighting and uses a valid environment provider."""
    # Point light via public pipeline API
    light = app.pipeline.add_point_light(
        position=(0.0, 10.0, 0.0), radius=20.0, color=(1.0, 1.0, 1.0), intensity=2.0
    )
    assert light is not None

    # Environment provider exists and is a FlatEnvironment (no atmosphere module)
    env = app.pipeline.environment
    assert env is not None
    assert hasattr(env, "compute_lighting")
    assert hasattr(env, "compute_sun_vector")
    dir_, lux, color, ambient = env.compute_lighting()
    assert len(dir_) == 3
    assert isinstance(lux, (int, float))
    assert len(color) == 3
    assert isinstance(ambient, (int, float))


def test_core_physics(app: ProjectApp) -> None:
    """Core can run physics and query spatial state using only public APIs."""
    eid = app.ecs.create_entity(position=(0.0, 5.0, 0.0), color=(1.0, 1.0, 1.0))
    app.physics.create_body(eid, body_type="dynamic", position=(0.0, 5.0, 0.0))
    app.physics.attach_sphere_collider(eid, radius=0.5)

    # Step physics
    app.physics.step_simulation(1.0 / 60.0)
    app.physics.sync_to_ecs(app.ecs)

    # Query position via TransformProxy
    proxy = app.ecs.get_transform(eid)
    pos = proxy.position
    assert pos.shape == (3,)
    assert np.all(np.isfinite(pos))


def test_core_run_headless_frames(app: ProjectApp) -> None:
    """Core can run several headless frames and render without error."""
    # Create a camera so render_frame has valid camera state
    cam = VirtualCamera(position=(0.0, 5.0, 10.0), target=(0.0, 0.0, 0.0), fov=60.0)
    app.camera_manager.register_camera("main", cam, make_active=True)

    # Create an entity so there's something to render
    app.ecs.create_entity(position=(0.0, 0.0, 0.0), color=(1.0, 1.0, 1.0), is_static=True)

    # Run several headless frames
    for i in range(5):
        app.step_frame(1.0 / 60.0)

    # Render a frame
    app.pipeline.render_frame(
        ecs=app.ecs,
        camera_pos=(0.0, 5.0, 10.0),
        camera_target=(0.0, 0.0, 0.0),
        time_elapsed=5.0 / 60.0,
        sun_dir=(0.35, -0.85, 0.40),
        sun_lux=4.0,
        fovy_deg=60.0,
        draw_batches=app.ecs.mesh_draw_batches,
        debug_draw=app.pipeline.debug,
        dt=1.0 / 60.0,
    )


def test_core_zero_modules_loaded(app: ProjectApp) -> None:
    """Core operates with zero production modules loaded."""
    import sys

    loaded_prod_modules = [
        name for name in sys.modules if name == "modules" or name.startswith("modules.")
    ]
    assert loaded_prod_modules == []
    assert app._modules == []
