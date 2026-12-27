"""Runtime S2 shadow configuration and safe GPU resource rebuild tests."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import engine
from engine.graphics.renderer import (
    FirstPartyRenderer,
    RendererMaterial,
    RendererSettings,
    RenderLight,
    ShadowSettings,
    SSRTSettings,
    VolumetricSettings,
)


def _make_renderer(shadow: ShadowSettings, size: int = 128):
    app = engine.Application(
        engine.AppConfig(name="s2-runtime-shadow-test", headless=True, max_frames=0)
    )
    gfx = app.start_graphics(width=size, height=size, headless=True)
    ecs = engine.World()
    settings = RendererSettings(
        ssrt=SSRTSettings(enabled=False),
        volumetric=VolumetricSettings(enabled=False),
        shadow=shadow,
    )
    renderer = FirstPartyRenderer(gfx, ecs, settings)
    return app, gfx, ecs, renderer


def _add_box(renderer, ecs, half, position, *, cast=True, receive=True):
    entity = ecs.create_entity()
    ecs.add_transform(entity)
    ecs.set_trs(entity, position, (0.0, 0.0, 0.0, 1.0), half)
    mesh = renderer.create_box_mesh()
    material = RendererMaterial(
        "pbr", base_color=(0.8, 0.8, 0.8, 1.0), roughness=0.6
    )
    bounds = (
        float(position[0]),
        float(position[1]),
        float(position[2]),
        float(half[0]),
        float(half[1]),
        float(half[2]),
    )
    renderer.register_entity(
        entity,
        mesh,
        material,
        cast_shadow=cast,
        receive_shadow=receive,
        bounds=bounds,
    )
    return entity


def _camera(position=(0.0, 8.0, 8.0), target=(0.0, 1.0, 10.0)):
    return engine.PerspectiveCamera(
        position=np.asarray(position, dtype=np.float32),
        target=np.asarray(target, dtype=np.float32),
        aspect=1.0,
        near=0.1,
        far=1000.0,
    )


def _render(renderer, camera):
    renderer.initialize()
    scene = renderer.extract_scene()
    view = scene.create_view(camera, (128, 128))
    renderer.render_frame(view)


def _basic_scene(renderer, ecs):
    _add_box(renderer, ecs, (30.0, 0.2, 30.0), (0.0, 0.0, 0.0), cast=False)
    _add_box(renderer, ecs, (1.0, 1.0, 1.0), (0.0, 3.0, 10.0))
    renderer.register_scene_light(
        RenderLight(
            kind="directional",
            direction=(0.5, -1.0, 0.3),
            color=(1.0, 1.0, 1.0),
            intensity=3.0,
            cast_shadow=True,
        )
    )


def _spy_target_lifecycle(gfx):
    created = []
    destroyed = []
    original_create = gfx.create_render_target
    original_destroy = gfx.destroy_render_target

    def create(width, height, color_format, depth_format=None):
        target = original_create(width, height, color_format, depth_format)
        created.append((target, width, height))
        return target

    def destroy(target):
        destroyed.append(target)
        return original_destroy(target)

    gfx.create_render_target = create
    gfx.destroy_render_target = destroy
    return created, destroyed, original_create, original_destroy


def _depth(gfx, target, resolution):
    data = gfx.readback(target)
    return (
        np.frombuffer(data, dtype=np.uint8)
        .reshape(resolution, resolution, 4)[..., 0]
        .astype(np.float32)
        / 255.0
    )


def test_shader_only_runtime_changes_update_settings_without_reallocating():
    shadow = ShadowSettings(
        cascade_count=4,
        cascade_splits=(8.0, 16.0, 32.0),
        cascade_resolutions=(128, 128, 64, 128),
        max_distance=64.0,
        filter_mode="pcf",
        pcf_kernel=3,
        pcss_samples=16,
        pcss_light_size=1.5,
        cascade_blend=0.1,
    )
    app, gfx, ecs, renderer = _make_renderer(shadow)
    original_create = gfx.create_render_target
    original_destroy = gfx.destroy_render_target
    try:
        _basic_scene(renderer, ecs)
        _render(renderer, _camera())
        old_targets = list(renderer._shadow_targets)
        old_memory = renderer._shadow_memory_bytes
        created, destroyed, _, _ = _spy_target_lifecycle(gfx)

        updated = replace(
            renderer.settings.shadow,
            filter_mode="hard",
            pcf_kernel=5,
            pcss_samples=8,
            pcss_light_size=2.5,
            cascade_blend=0.2,
            cascade_splits=(10.0, 20.0, 40.0),
            max_distance=80.0,
        )
        renderer.apply_shadow_settings(updated)

        assert created == []
        assert destroyed == []
        assert renderer._shadow_targets == old_targets
        assert renderer._shadow_target is old_targets[0]
        assert renderer._shadow_memory_bytes == old_memory
        assert renderer.settings.shadow is updated
        assert renderer.shadow_manager.settings is updated
        assert renderer._cascade_splits == (10.0, 20.0, 40.0, 80.0)
        assert renderer._cascade_resolutions == (128, 128, 64, 128)
        assert renderer.shadow_manager.cascade_splits() == (10.0, 20.0, 40.0, 80.0)
        assert renderer.diagnostics.shadow_filter_mode == "hard"
        assert renderer.diagnostics.shadow_cascade_splits == (10.0, 20.0, 40.0, 80.0)

        _render(renderer, _camera())
        snapshot = renderer.shadow_debug_snapshot()
        assert snapshot["filter_mode"] == "hard"
        assert snapshot["pcf_kernel"] == 5
        assert snapshot["pcss_samples"] == 8
        assert snapshot["cascade_blend"] == 0.2
        assert snapshot["splits"] == (10.0, 20.0, 40.0, 80.0)
        assert renderer.diagnostics.shadow_cascades == 4
        assert renderer.diagnostics.shadow_draw_calls == 4
    finally:
        gfx.create_render_target = original_create
        gfx.destroy_render_target = original_destroy
        renderer.shutdown()
        app.shutdown()


def test_runtime_resolution_and_cascade_changes_rebuild_and_release_targets():
    shadow = ShadowSettings(
        cascade_count=4,
        cascade_splits=(8.0, 16.0, 32.0),
        cascade_resolutions=(128, 128, 64, 128),
        max_distance=64.0,
    )
    app, gfx, ecs, renderer = _make_renderer(shadow)
    original_create = gfx.create_render_target
    original_destroy = gfx.destroy_render_target
    try:
        _basic_scene(renderer, ecs)
        _render(renderer, _camera())
        old_targets = list(renderer._shadow_targets)
        created, destroyed, _, _ = _spy_target_lifecycle(gfx)

        updated = replace(
            renderer.settings.shadow,
            cascade_count=2,
            cascade_splits=(12.0,),
            cascade_resolutions=(64, 32),
            cascade_blend=0.25,
            max_distance=64.0,
            update_intervals=(1, 1),
        )
        renderer.apply_shadow_settings(updated)

        assert [(w, h) for _, w, h in created] == [(64, 64), (32, 32)]
        assert set(destroyed) == set(old_targets)
        assert len(renderer._shadow_targets) == 2
        assert set(renderer._shadow_targets) == {target for target, _, _ in created}
        assert renderer._shadow_target is renderer._shadow_targets[0]
        assert renderer._cascade_resolutions == (64, 32)
        assert renderer._cascade_splits == (12.0, 64.0)
        assert renderer._shadow_memory_bytes == 64 * 64 * 8 + 32 * 32 * 8
        assert renderer.diagnostics.shadow_memory_bytes == renderer._shadow_memory_bytes
        assert renderer.shadow_manager.cascade_resolutions() == (64, 32)

        _render(renderer, _camera())
        assert renderer.diagnostics.shadow_cascades == 2
        assert renderer.diagnostics.shadow_draw_calls == 2
        assert renderer.shadow_manager.cascade_splits() == (12.0, 64.0)
        assert len(renderer.shadow_manager.cascade_matrices()) == 2
        assert _depth(gfx, renderer._shadow_targets[0], 64).shape == (64, 64)
        assert _depth(gfx, renderer._shadow_targets[1], 32).shape == (32, 32)
    finally:
        gfx.create_render_target = original_create
        gfx.destroy_render_target = original_destroy
        renderer.shutdown()
        app.shutdown()


def test_invalid_and_failed_runtime_configuration_preserve_previous_state():
    shadow = ShadowSettings(
        cascade_count=4,
        cascade_splits=(8.0, 16.0, 32.0),
        cascade_resolutions=(128, 128, 64, 128),
        max_distance=64.0,
        filter_mode="pcf",
    )
    app, gfx, ecs, renderer = _make_renderer(shadow)
    original_create = gfx.create_render_target
    original_destroy = gfx.destroy_render_target
    try:
        _basic_scene(renderer, ecs)
        camera = _camera()
        _render(renderer, camera)
        old_settings = renderer.settings.shadow
        old_targets = list(renderer._shadow_targets)
        old_memory = renderer._shadow_memory_bytes
        created, destroyed, _, _ = _spy_target_lifecycle(gfx)

        # Bypass dataclass construction validation to prove the renderer
        # rejects a mutated invalid configuration before touching resources.
        invalid = replace(old_settings)
        invalid.cascade_splits = (32.0, 16.0, 64.0)
        with pytest.raises(ValueError):
            renderer.apply_shadow_settings(invalid)
        assert renderer.settings.shadow is old_settings
        assert renderer._shadow_targets == old_targets
        assert renderer._shadow_memory_bytes == old_memory
        assert created == []
        assert destroyed == []

        invalid_resolution = replace(old_settings)
        invalid_resolution.cascade_resolutions = (128, 128, 100, 128)
        with pytest.raises(ValueError):
            renderer.apply_shadow_settings(invalid_resolution)
        assert renderer.settings.shadow is old_settings
        assert renderer._shadow_targets == old_targets
        assert created == []
        assert destroyed == []

        # Fail the third allocation in a valid rebuild: the two already-created
        # new targets must be released and every old resource retained.
        candidate = replace(
            old_settings,
            cascade_splits=(10.0, 20.0, 40.0),
            cascade_resolutions=(256, 128, 64, 128),
            max_distance=80.0,
        )
        calls = {"create": 0}

        spy_create = gfx.create_render_target

        def failing_create(width, height, color_format, depth_format=None):
            calls["create"] += 1
            if calls["create"] == 3:
                raise RuntimeError("simulated shadow target allocation failure")
            return spy_create(width, height, color_format, depth_format)

        gfx.create_render_target = failing_create
        with pytest.raises(RuntimeError):
            renderer.apply_shadow_settings(candidate)
        partial = [target for target, _, _ in created]
        assert len(partial) == 2
        assert set(destroyed) == set(partial)
        assert renderer.settings.shadow is old_settings
        assert renderer._shadow_targets == old_targets
        assert renderer._shadow_target is old_targets[0]
        assert renderer._shadow_memory_bytes == old_memory
        assert renderer._cascade_resolutions == (128, 128, 64, 128)
        assert renderer._cascade_splits == (8.0, 16.0, 32.0, 64.0)
        assert renderer.diagnostics.shadow_memory_bytes == old_memory
        assert renderer.diagnostics.shadow_filter_mode == "pcf"

        # Rendering continues with the retained configuration.
        _render(renderer, camera)
        assert float(_depth(gfx, old_targets[0], 128).max()) > 0.05
        assert renderer.diagnostics.shadow_cascades == 4
    finally:
        gfx.create_render_target = original_create
        gfx.destroy_render_target = original_destroy
        renderer.shutdown()
        app.shutdown()


def _runtime_luminance(shadow: ShadowSettings):
    app, gfx, ecs, renderer = _make_renderer(shadow)
    _basic_scene(renderer, ecs)
    camera = _camera(position=(0.0, 9.0, 1.0), target=(0.0, 1.0, 8.0))
    _render(renderer, camera)
    return app, gfx, renderer, camera


def _hdr_luminance(gfx, renderer):
    data = gfx.readback(renderer._hdr_target)
    img = (
        np.frombuffer(data, dtype=np.uint8)
        .reshape(128, 128, 4)[..., :3]
        .astype(np.float32)
        / 255.0
    )
    return img.mean(axis=2)


def test_filtering_modes_differ_when_switched_at_runtime():
    shadow = ShadowSettings.single(
        256,
        filter_mode="pcf",
        pcf_kernel=3,
        pcss_samples=16,
        pcss_light_size=1.5,
    )
    app, gfx, renderer, camera = _runtime_luminance(shadow)
    try:
        pcf_lum = _hdr_luminance(gfx, renderer).copy()
        assert renderer._cascade_resolutions == (256,)

        hard_settings = replace(renderer.settings.shadow, filter_mode="hard")
        renderer.apply_shadow_settings(hard_settings)
        _render(renderer, camera)
        hard_lum = _hdr_luminance(gfx, renderer).copy()
        assert not np.allclose(pcf_lum, hard_lum, atol=1e-4)

        pcss_settings = replace(
            renderer.settings.shadow,
            filter_mode="pcss",
            pcss_samples=16,
            pcss_light_size=1.5,
        )
        renderer.apply_shadow_settings(pcss_settings)
        _render(renderer, camera)
        pcss_lum = _hdr_luminance(gfx, renderer).copy()
        assert not np.allclose(pcss_lum, hard_lum, atol=1e-4)
        assert not np.allclose(pcss_lum, pcf_lum, atol=1e-4)
        assert renderer.shadow_debug_snapshot()["filter_mode"] == "pcss"
    finally:
        renderer.shutdown()
        app.shutdown()
