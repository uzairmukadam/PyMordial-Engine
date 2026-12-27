"""Focused tests for testbed shadow controls and validation-scene collision."""

from __future__ import annotations

import numpy as np

import pymordial
from pymordial_renderer import (
    FirstPartyRenderer,
    RendererSettings,
    RenderLight,
    ShadowSettings,
    SSRTSettings,
    VolumetricSettings,
)
from playability_testbed.game import PlayabilityTestbed, make_actions


def _setup(shadow: ShadowSettings, *, install_scene: bool = True, size: int = 128):
    tb = PlayabilityTestbed()
    physics = tb.app.start_physics()
    tb.app.start_world()
    gfx = tb.app.start_graphics(width=size, height=size, headless=True)
    tb.gfx = gfx
    renderer = FirstPartyRenderer(
        gfx,
        tb.app.world.ecs,
        RendererSettings(
            shadow_resolution=shadow.effective_resolutions()[0],
            shadow=shadow,
            ssrt=SSRTSettings(enabled=False),
            volumetric=VolumetricSettings(enabled=False),
        ),
    )
    tb.renderer = renderer
    tb.renderer_box_mesh = renderer.create_box_mesh()
    renderer.register_scene_light(
        RenderLight(
            kind="directional",
            direction=(0.35, -1.0, 0.25),
            color=(1.0, 0.94, 0.82),
            intensity=3.0,
            cast_shadow=True,
        )
    )
    renderer.initialize()
    if install_scene:
        tb._install_shadow_validation_scene()
    tb.camera.position = np.array([0.0, 8.0, -8.0], dtype=np.float32)
    tb.camera.target = np.array([0.0, 2.0, 20.0], dtype=np.float32)
    return tb, physics


def _shutdown(tb) -> None:
    if tb.renderer is not None:
        tb.renderer.shutdown()
    tb.app.shutdown()


def _spy_targets(gfx):
    state = {"created": [], "destroyed": []}
    original_create = gfx.create_render_target
    original_destroy = gfx.destroy_render_target

    def create(width, height, color_format, depth_format=None):
        target = original_create(width, height, color_format, depth_format)
        state["created"].append((target, width, height))
        return target

    def destroy(target):
        state["destroyed"].append(target)
        return original_destroy(target)

    gfx.create_render_target = create
    gfx.destroy_render_target = destroy
    return state, original_create, original_destroy


def test_validation_scene_collision_matches_solid_objects_and_skips_decorative_markers():
    shadow = ShadowSettings(
        cascade_count=4,
        cascade_splits=(16.0, 32.0, 64.0),
        cascade_resolutions=(256, 256, 128, 256),
        max_distance=512.0,
    )
    tb, physics = _setup(shadow, install_scene=True)
    try:
        assert len(tb._validation_entities) == 19
        assert len(tb._validation_bodies) == 16
        bodies = {name: (entity, body) for name, entity, body in tb._validation_bodies}
        expected_solid = {
            "ground_receiver",
            "caster_8",
            "caster_16",
            "caster_32",
            "caster_64",
            "caster_128",
            "caster_256",
            "caster_512",
            "marker_8",
            "marker_16",
            "marker_32",
            "marker_64",
            "elevated_12",
            "elevated_24",
            "elevated_48",
            "elevated_96",
        }
        assert set(bodies) == expected_solid
        for name, (entity, body) in bodies.items():
            assert tb.app.world.body_for_entity(entity) == body, name
            assert physics.is_body_valid(body), name
        for decorative in ("marker_128", "marker_256", "marker_512"):
            assert decorative not in bodies

        # Ground receiver: ray from above lands on its top face (y = -0.05).
        ground_body = bodies["ground_receiver"][1]
        hit = physics.raycast((10.0, 5.0, 100.0), (0.0, -1.0, 0.0), 10.0)
        assert hit is not None
        assert hit.body == ground_body
        assert abs(hit.position[1] - (-0.05)) < 0.02

        # Caster at distance 8: front face is at z = 6.5.
        caster8_body = bodies["caster_8"][1]
        hit = physics.raycast((0.0, 3.0, 2.0), (0.0, 0.0, 1.0), 10.0)
        assert hit is not None
        assert hit.body == caster8_body
        assert abs(hit.position[2] - 6.5) < 0.02

        # Elevated caster at distance 12: near face is at z = 10.8.
        elevated_body = bodies["elevated_12"][1]
        hit = physics.raycast((-4.0, 6.0, 5.0), (0.0, 0.0, 1.0), 10.0)
        assert hit is not None
        assert hit.body == elevated_body
        assert abs(hit.position[2] - 10.8) < 0.02

        # Near marker post is solid; far decorative marker post is not.
        marker8_body = bodies["marker_8"][1]
        hit = physics.raycast((2.0, 0.5, 5.0), (0.0, 0.0, 1.0), 5.0)
        assert hit is not None
        assert hit.body == marker8_body
        assert abs(hit.position[2] - 7.85) < 0.02
        assert physics.raycast((2.0, 2.56, 120.0), (0.0, 0.0, 1.0), 20.0) is None

        # Static scenery does not move under simulation.
        before = {
            name: physics.get_body_transform(body)[0]
            for name, (_, body) in bodies.items()
        }
        for _ in range(30):
            physics.step(1.0 / 60.0)
        after = {
            name: physics.get_body_transform(body)[0]
            for name, (_, body) in bodies.items()
        }
        for name in bodies:
            assert np.allclose(before[name], after[name], atol=1e-6), name

        # A player-sized dynamic capsule pushed toward caster_8 is blocked by
        # its collider instead of passing through the solid box.
        capsule = physics.create_body(
            pymordial.BodyDescription(
                body_type=pymordial.BodyType.DYNAMIC,
                position=(0.0, 3.0, 4.0),
                gravity_scale=0.0,
                linear_damping=0.0,
                angular_damping=0.0,
                can_sleep=False,
            )
        )
        try:
            physics.create_collider(
                capsule,
                pymordial.ColliderDescription(
                    shape=pymordial.ColliderShape.CAPSULE,
                    dimensions=(0.45, 0.30),
                    friction=0.0,
                ),
            )
            physics.set_body_linear_velocity(capsule, (0.0, 0.0, 10.0))
            for _ in range(120):
                physics.step(1.0 / 60.0)
            position = physics.get_body_transform(capsule)[0]
            assert 4.0 < position[2] < 6.5
            assert abs(position[0]) < 0.2
            assert 1.0 < position[1] < 4.5
        finally:
            physics.destroy_body(capsule)
    finally:
        _shutdown(tb)
