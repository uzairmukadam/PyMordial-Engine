"""Deterministic S2 cascade / filtering / coverage tests.

All checks compare actual shadow depth/map and final rendered pixels via
headless framebuffer readback, not only draw submissions.
"""

from __future__ import annotations

import numpy as np
import pytest

import engine
from engine.graphics.renderer import (
    DebugView,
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
        engine.AppConfig(name="s2-shadow-test", headless=True, max_frames=0)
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


def _add_box(
    renderer,
    ecs,
    half,
    position,
    *,
    cast=True,
    receive=True,
    provide_bounds=True,
):
    entity = ecs.create_entity()
    ecs.add_transform(entity)
    ecs.set_trs(entity, position, (0.0, 0.0, 0.0, 1.0), half)
    mesh = renderer.create_box_mesh()
    material = RendererMaterial("pbr", base_color=(0.8, 0.8, 0.8, 1.0), roughness=0.6)
    bounds = None
    if provide_bounds:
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


def _light(direction=(0.5, -1.0, 0.3), intensity=3.0):
    return RenderLight(
        kind="directional",
        direction=direction,
        color=(1.0, 1.0, 1.0),
        intensity=intensity,
        cast_shadow=True,
    )


def _camera(position, target=(0.0, 0.0, 0.0)):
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
    return view


def _hdr_luminance(gfx, renderer):
    w, h = gfx.width, gfx.height
    data = gfx.readback(renderer._hdr_target)
    img = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 4)[..., :3].astype(np.float32) / 255.0
    return img.mean(axis=2)


def _hdr_rgb(gfx, renderer):
    w, h = gfx.width, gfx.height
    data = gfx.readback(renderer._hdr_target)
    return np.frombuffer(data, dtype=np.uint8).reshape(h, w, 4)[..., :3].astype(np.float32) / 255.0


def _luminance_at(lum, camera, world_point):
    h, w = lum.shape
    clip = camera.view_projection_matrix() @ np.append(
        np.asarray(world_point, dtype=np.float32), 1.0
    )
    ndc = clip[:3] / clip[3]
    px = int((ndc[0] * 0.5 + 0.5) * (w - 1))
    py = int((ndc[1] * 0.5 + 0.5) * (h - 1))
    if not (0 <= px < w and 0 <= py < h):
        return None
    x0, x1 = max(0, px - 1), min(w, px + 2)
    y0, y1 = max(0, py - 1), min(h, py + 2)
    return float(lum[y0:y1, x0:x1].mean())


def _shadow_uv(matrix, point):
    clip = matrix @ np.append(np.asarray(point, dtype=np.float32), 1.0)
    ndc = clip[:3] / clip[3]
    return ndc * 0.5 + 0.5


def _box_shadowed(point, light_dir, center, half):
    to_light = -np.asarray(light_dir, dtype=np.float32)
    to_light = to_light / np.linalg.norm(to_light)
    point = np.asarray(point, dtype=np.float32)
    tmin, tmax = 0.0, 1e9
    for i in range(3):
        lo = center[i] - half[i]
        hi = center[i] + half[i]
        if abs(to_light[i]) < 1e-8:
            if point[i] < lo or point[i] > hi:
                return False
        else:
            t1 = (lo - point[i]) / to_light[i]
            t2 = (hi - point[i]) / to_light[i]
            tmin = max(tmin, min(t1, t2))
            tmax = min(tmax, max(t1, t2))
            if tmin > tmax:
                return False
    return tmax > 1e-4


def _view_depth(camera, point):
    position, forward, _right, _up = FirstPartyRenderer._camera_basis(camera)
    return float(np.dot(np.asarray(point, dtype=np.float32) - position, forward))


def _target_depth(gfx, target, resolution):
    data = gfx.readback(target)
    return (
        np.frombuffer(data, dtype=np.uint8)
        .reshape(resolution, resolution, 4)[..., 0]
        .astype(np.float32)
        / 255.0
    )


# ------------------------------------------------------------------ settings
def test_shadow_settings_defaults_and_validation():
    settings = ShadowSettings()
    assert settings.cascade_count == 4
    assert settings.effective_splits() == (16.0, 32.0, 64.0, 512.0)
    assert settings.effective_resolutions() == (2048, 2048, 1024, 2048)
    assert settings.filter_mode == "pcf"
    assert settings.pcf_kernel == 3
    assert settings.effective_filter_mode() == "pcf"
    assert settings.cascade_blend == 0.1
    assert settings.update_intervals == (1, 1, 2, 4)
    assert settings.pcf_enabled is True
    assert settings.effective_filter_mode() == "pcf"

    hard_legacy = ShadowSettings(pcf_enabled=False)
    assert hard_legacy.effective_filter_mode() == "hard"

    single = ShadowSettings.single(512)
    assert single.cascade_count == 1
    assert single.effective_splits() == (512.0,)
    assert single.effective_resolutions() == (512,)

    base = dict(
        cascade_count=4,
        cascade_splits=(16.0, 32.0, 64.0),
        cascade_resolutions=(2048, 2048, 1024, 2048),
        max_distance=512.0,
    )
    invalid_changes = [
        {"cascade_count": 0},
        {"cascade_count": 5},
        {"cascade_splits": (16.0, 16.0, 64.0)},
        {"cascade_splits": (32.0, 16.0, 64.0)},
        {"cascade_splits": (16.0, 32.0)},
        {"cascade_resolutions": (2048, 2048, 1024)},
        {"cascade_resolutions": (2048, 2048, 1000, 2048)},
        {"cascade_resolutions": (2048, 2048, 0, 2048)},
        {"max_distance": 60.0},
        {"filter_mode": "bogus"},
        {"pcf_kernel": 7},
        {"pcss_samples": 64},
        {"cascade_blend": 1.0},
        {"cascade_blend": -0.1},
        {"update_intervals": (1, 1, 2)},
        {"update_intervals": (1, 0, 2, 4)},
    ]
    for changes in invalid_changes:
        kwargs = dict(base)
        kwargs.update(changes)
        with pytest.raises(ValueError):
            ShadowSettings(**kwargs)


def test_project_settings_override_defaults_and_allocate_cascades():
    shadow = ShadowSettings(
        cascade_count=2,
        cascade_splits=(4.0,),
        cascade_resolutions=(128, 64),
        max_distance=32.0,
        filter_mode="hard",
        cascade_blend=0.25,
        update_intervals=(1, 2),
    )
    app, gfx, ecs, renderer = _make_renderer(shadow)
    try:
        assert renderer.shadow_manager.settings is shadow
        assert renderer.settings.shadow_resolution == 128
        renderer.initialize()
        assert renderer._cascade_resolutions == (128, 64)
        assert len(renderer._shadow_targets) == 2
        assert renderer._shadow_memory_bytes == 128 * 128 * 8 + 64 * 64 * 8
        assert renderer.shadow_manager.cascade_resolutions() == ()
    finally:
        renderer.shutdown()
        app.shutdown()


def test_single_cascade_s1_fallback_matrix_and_target():
    shadow = ShadowSettings.single(256)
    app, gfx, ecs, renderer = _make_renderer(shadow)
    try:
        _add_box(renderer, ecs, (20.0, 0.2, 20.0), (0.0, 0.0, 0.0), cast=False)
        _add_box(renderer, ecs, (1.0, 1.0, 1.0), (0.0, 3.0, 0.0))
        renderer.register_scene_light(_light())
        camera = _camera((0.0, 8.0, 12.0))
        _render(renderer, camera)
        assert len(renderer._shadow_targets) == 1
        assert renderer._shadow_target is renderer._shadow_targets[0]
        matrices = renderer.shadow_manager.cascade_matrices()
        assert len(matrices) == 1
        assert np.array_equal(
            renderer.shadow_manager.shadow_matrix(), matrices[0]
        )
        assert renderer._cascade_index_for_depth(10.0) == 0
        assert renderer._cascade_index_for_depth(999.0) is None
        assert renderer.shadow_manager.cascade_splits() == (512.0,)
        depth = _target_depth(gfx, renderer._shadow_target, 256)
        assert float(depth.max()) > 0.05
    finally:
        renderer.shutdown()
        app.shutdown()


# ------------------------------------------------------------------ cascades
def test_cascade_selection_and_projection_matrices():
    shadow = ShadowSettings(
        cascade_count=4,
        cascade_splits=(8.0, 16.0, 32.0),
        cascade_resolutions=(128, 128, 128, 128),
        max_distance=64.0,
    )
    app, gfx, ecs, renderer = _make_renderer(shadow)
    try:
        _add_box(renderer, ecs, (30.0, 0.2, 30.0), (0.0, 0.0, 0.0), cast=False)
        _add_box(renderer, ecs, (1.0, 1.0, 1.0), (0.0, 3.0, 0.0))
        renderer.register_scene_light(_light())
        camera = _camera((0.0, 8.0, 12.0))
        _render(renderer, camera)
        assert renderer._cascade_index_for_depth(4.0) == 0
        assert renderer._cascade_index_for_depth(12.0) == 1
        assert renderer._cascade_index_for_depth(24.0) == 2
        assert renderer._cascade_index_for_depth(48.0) == 3
        assert renderer._cascade_index_for_depth(80.0) is None
        matrices = renderer.shadow_manager.cascade_matrices()
        assert len(matrices) == 4
        for index, matrix in enumerate(matrices):
            assert np.isfinite(matrix).all()
            assert np.array_equal(
                matrix, renderer.shadow_manager.cascade_matrix(index)
            )
        assert not np.allclose(matrices[0], matrices[3])
        assert renderer.shadow_manager.cascade_splits() == (8.0, 16.0, 32.0, 64.0)
        assert renderer.diagnostics.shadow_cascades == 4
        assert renderer.diagnostics.shadow_draw_calls == 4
    finally:
        renderer.shutdown()
        app.shutdown()


def test_casters_and_receivers_covered_across_all_cascade_splits():
    shadow = ShadowSettings(
        cascade_count=4,
        cascade_splits=(8.0, 16.0, 32.0),
        cascade_resolutions=(256, 256, 256, 256),
        max_distance=64.0,
    )
    app, gfx, ecs, renderer = _make_renderer(shadow)
    try:
        _add_box(renderer, ecs, (30.0, 0.2, 60.0), (0.0, 0.0, 20.0), cast=False)
        light_dir = np.array([0.5, -1.0, 0.3], dtype=np.float32)
        light_dir /= np.linalg.norm(light_dir)
        caster_specs = [
            (4.0, (0.0, 2.0, 4.0)),
            (12.0, (0.0, 2.0, 12.0)),
            (24.0, (0.0, 2.0, 24.0)),
            (48.0, (0.0, 2.0, 48.0)),
        ]
        half = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        for _z, position in caster_specs:
            _add_box(renderer, ecs, tuple(half), position)
        renderer.register_scene_light(_light(tuple(light_dir)))
        camera = _camera((0.0, 6.0, 0.0), (0.0, 0.0, 30.0))
        _render(renderer, camera)

        ground_y = 0.2
        lit_point = (6.0, ground_y, 26.0)
        lum = _hdr_luminance(gfx, renderer)
        lit = _luminance_at(lum, camera, lit_point)
        assert lit is not None and lit > 0.1

        matrices = renderer.shadow_manager.cascade_matrices()
        resolutions = renderer._cascade_resolutions
        for index, (resolution, matrix) in enumerate(zip(resolutions, matrices)):
            depth = _target_depth(gfx, renderer._shadow_targets[index], resolution)
            assert float(depth.max()) > 0.05, f"cascade {index} depth map is empty"

        seen_cascades = set()
        covered_samples = 0
        for _z, position in caster_specs:
            center = np.asarray(position, dtype=np.float32)
            shadow_points = []
            for gx in np.linspace(-4.0, 2.0, 25):
                for gz in np.linspace(position[2] - 4.0, position[2] + 2.0, 25):
                    point = (float(gx), ground_y, float(gz))
                    if _box_shadowed(point, light_dir, center, half):
                        shadow_points.append(point)
            assert shadow_points, f"no geometric shadow for caster at {position}"
            # Sample a deterministic subset spanning the shadow interior.
            for point in shadow_points[:: max(1, len(shadow_points) // 12)]:
                depth_value = _view_depth(camera, point)
                cascade = renderer._cascade_index_for_depth(depth_value)
                assert cascade is not None
                seen_cascades.add(cascade)
                uv = _shadow_uv(matrices[cascade], point)
                assert np.all(uv >= -0.02) and np.all(uv <= 1.02), (
                    f"receiver {point} outside cascade {cascade} frustum: {uv}"
                )
                sample = _luminance_at(lum, camera, point)
                if sample is None:
                    continue
                covered_samples += 1
                assert sample < lit * 0.85, (
                    f"receiver {point} in cascade {cascade} not shadowed: "
                    f"{sample} vs lit {lit}"
                )
        assert seen_cascades == {0, 1, 2, 3}
        assert covered_samples >= 12
    finally:
        renderer.shutdown()
        app.shutdown()


def test_static_shadow_stable_across_repeated_frames_and_camera_motion():
    shadow = ShadowSettings(
        cascade_count=4,
        cascade_splits=(8.0, 16.0, 32.0),
        cascade_resolutions=(256, 256, 256, 256),
        max_distance=64.0,
    )
    app, gfx, ecs, renderer = _make_renderer(shadow)
    try:
        _add_box(renderer, ecs, (30.0, 0.2, 30.0), (0.0, 0.0, 0.0), cast=False)
        _add_box(renderer, ecs, (1.5, 1.5, 1.5), (0.0, 3.0, 10.0))
        renderer.register_scene_light(_light())
        camera_a = _camera((0.0, 8.0, 8.0), (0.0, 0.5, 10.0))
        _render(renderer, camera_a)
        matrices_first = [
            m.copy() for m in renderer.shadow_manager.cascade_matrices()
        ]
        depths_first = [
            _target_depth(gfx, t, r)
            for t, r in zip(renderer._shadow_targets, renderer._cascade_resolutions)
        ]
        lum_first = _hdr_luminance(gfx, renderer)

        _render(renderer, camera_a)
        for first, second in zip(
            matrices_first, renderer.shadow_manager.cascade_matrices()
        ):
            assert np.array_equal(first, second)
        for first, second in zip(
            depths_first,
            [
                _target_depth(gfx, t, r)
                for t, r in zip(
                    renderer._shadow_targets, renderer._cascade_resolutions
                )
            ],
        ):
            assert np.array_equal(first, second)
        assert np.allclose(lum_first, _hdr_luminance(gfx, renderer), atol=1e-6)

        # Small camera drift: the same world-space shadow points remain dark
        # relative to a lit reference and no cascade loses its caster.
        light_dir = np.array([0.5, -1.0, 0.3], dtype=np.float32)
        light_dir /= np.linalg.norm(light_dir)
        center = np.array([0.0, 3.0, 10.0], dtype=np.float32)
        half = np.array([1.5, 1.5, 1.5], dtype=np.float32)
        shadow_points = [
            (float(gx), 0.2, float(gz))
            for gx in np.linspace(-4.0, 2.0, 13)
            for gz in np.linspace(6.0, 11.0, 13)
            if _box_shadowed((float(gx), 0.2, float(gz)), light_dir, center, half)
        ][::7]
        assert shadow_points
        for offset in ((0.02, 0.0, 0.03), (-0.04, 0.02, -0.02)):
            camera_b = _camera(
                (0.0 + offset[0], 8.0 + offset[1], 8.0 + offset[2]),
                (0.0, 0.5, 10.0),
            )
            _render(renderer, camera_b)
            lum = _hdr_luminance(gfx, renderer)
            lit = _luminance_at(lum, camera_b, (3.5, 0.2, 8.0))
            assert lit is not None and lit > 0.1
            for point in shadow_points:
                assert np.all(np.isfinite(point))
                sample = _luminance_at(lum, camera_b, point)
                if sample is not None:
                    assert sample < lit * 0.85
    finally:
        renderer.shutdown()
        app.shutdown()


def test_moving_caster_updates_shadow_coverage():
    shadow = ShadowSettings(
        cascade_count=4,
        cascade_splits=(8.0, 16.0, 32.0),
        cascade_resolutions=(256, 256, 256, 256),
        max_distance=64.0,
    )
    app, gfx, ecs, renderer = _make_renderer(shadow)
    try:
        _add_box(renderer, ecs, (30.0, 0.2, 30.0), (0.0, 0.0, 0.0), cast=False)
        caster = _add_box(renderer, ecs, (1.0, 1.0, 1.0), (0.0, 3.0, 6.0))
        renderer.register_scene_light(_light())
        camera = _camera((0.0, 8.0, 0.0), (0.0, 0.0, 14.0))
        _render(renderer, camera)
        lum = _hdr_luminance(gfx, renderer)
        lit = _luminance_at(lum, camera, (6.0, 0.2, 14.0))
        old_shadow_point = (1.4, 0.2, 6.8)
        new_shadow_point = (1.4, 0.2, 14.8)
        light_dir = np.array([0.5, -1.0, 0.3], dtype=np.float32)
        light_dir /= np.linalg.norm(light_dir)
        half = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        assert _box_shadowed(
            old_shadow_point, light_dir, np.array([0.0, 3.0, 6.0]), half
        )
        assert _box_shadowed(
            new_shadow_point, light_dir, np.array([0.0, 3.0, 14.0]), half
        )
        before_old = _luminance_at(lum, camera, old_shadow_point)
        assert before_old is not None and before_old < lit * 0.85

        ecs.set_trs(caster, (0.0, 3.0, 14.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
        _render(renderer, camera)
        lum_after = _hdr_luminance(gfx, renderer)
        lit_after = _luminance_at(lum_after, camera, (6.0, 0.2, 14.0))
        after_old = _luminance_at(lum_after, camera, old_shadow_point)
        after_new = _luminance_at(lum_after, camera, new_shadow_point)
        assert after_old is not None and after_old > lit_after * 0.85
        assert after_new is not None and after_new < lit_after * 0.85
    finally:
        renderer.shutdown()
        app.shutdown()


def test_different_cascade_resolutions_and_memory_report():
    shadow = ShadowSettings(
        cascade_count=4,
        cascade_splits=(8.0, 16.0, 32.0),
        cascade_resolutions=(256, 128, 64, 128),
        max_distance=64.0,
    )
    app, gfx, ecs, renderer = _make_renderer(shadow)
    try:
        _add_box(renderer, ecs, (30.0, 0.2, 30.0), (0.0, 0.0, 0.0), cast=False)
        _add_box(renderer, ecs, (1.0, 1.0, 1.0), (0.0, 3.0, 10.0))
        renderer.register_scene_light(_light())
        _render(renderer, _camera((0.0, 8.0, 8.0)))
        assert renderer._cascade_resolutions == (256, 128, 64, 128)
        expected_memory = sum(r * r * 8 for r in (256, 128, 64, 128))
        assert renderer.diagnostics.shadow_memory_bytes == expected_memory
        for target, resolution in zip(
            renderer._shadow_targets, renderer._cascade_resolutions
        ):
            depth = _target_depth(gfx, target, resolution)
            assert depth.shape == (resolution, resolution)
            assert float(depth.max()) > 0.05
        snapshot = renderer.shadow_debug_snapshot()
        assert snapshot["resolutions"] == (256, 128, 64, 128)
        assert snapshot["memory_bytes"] == expected_memory
    finally:
        renderer.shutdown()
        app.shutdown()


# ------------------------------------------------------------------ filtering
def _render_filter_scene(mode: str, kernel: int = 3):
    shadow = ShadowSettings.single(
        256,
        filter_mode=mode,
        pcf_kernel=kernel,
        pcss_samples=16,
        pcss_light_size=1.5,
    )
    app, gfx, ecs, renderer = _make_renderer(shadow)
    _add_box(renderer, ecs, (30.0, 0.2, 30.0), (0.0, 0.0, 0.0), cast=False)
    _add_box(renderer, ecs, (2.0, 2.0, 2.0), (0.0, 3.0, 6.0))
    renderer.register_scene_light(_light())
    camera = _camera((0.0, 9.0, 1.0), (0.0, 1.0, 8.0))
    _render(renderer, camera)
    depth = _target_depth(gfx, renderer._shadow_target, 256)
    lum = _hdr_luminance(gfx, renderer)
    return app, gfx, renderer, depth, lum


def _intermediate_count(lum: np.ndarray) -> int:
    lit = float(np.percentile(lum, 95))
    return int(((lum > 0.35 * lit) & (lum < 0.85 * lit)).sum())


def test_filter_modes_preserve_depth_map_and_soften_edges():
    results = {}
    for label, mode, kernel in (
        ("hard", "hard", 3),
        ("pcf3", "pcf", 3),
        ("pcf5", "pcf", 5),
        ("pcss", "pcss", 3),
    ):
        app, gfx, renderer, depth, lum = _render_filter_scene(mode, kernel)
        try:
            results[label] = (depth, lum, renderer.shadow_debug_snapshot())
        finally:
            renderer.shutdown()
            app.shutdown()

    hard_depth = results["hard"][0]
    for label in ("pcf3", "pcf5", "pcss"):
        assert np.array_equal(hard_depth, results[label][0]), (
            f"{label} filtering changed the caster depth map"
        )
    assert results["hard"][2]["filter_mode"] == "hard"
    assert results["pcf3"][2]["filter_mode"] == "pcf"
    assert results["pcf5"][2]["pcf_kernel"] == 5
    assert results["pcss"][2]["filter_mode"] == "pcss"

    hard_lum = results["hard"][1]
    lit = float(np.percentile(hard_lum, 95))
    assert float(hard_lum.min()) < 0.35 * lit, "no shadowed pixels rendered"
    hard_intermediate = _intermediate_count(hard_lum)
    pcf3_intermediate = _intermediate_count(results["pcf3"][1])
    pcf5_intermediate = _intermediate_count(results["pcf5"][1])
    pcss_intermediate = _intermediate_count(results["pcss"][1])

    assert pcf3_intermediate > hard_intermediate, (
        f"PCF 3x3 did not soften edges: {pcf3_intermediate} vs {hard_intermediate}"
    )
    assert pcf5_intermediate >= pcf3_intermediate, (
        f"PCF 5x5 not at least as soft as 3x3: {pcf5_intermediate} vs {pcf3_intermediate}"
    )
    assert pcss_intermediate > hard_intermediate, (
        f"PCSS did not produce filtered penumbra: {pcss_intermediate} vs {hard_intermediate}"
    )


# ------------------------------------------------------------------ blending / debug
def test_cascade_blend_has_no_bright_seam_across_split():
    shadow = ShadowSettings(
        cascade_count=2,
        cascade_splits=(32.0,),
        cascade_resolutions=(256, 256),
        max_distance=128.0,
        filter_mode="pcf",
        pcf_kernel=3,
        cascade_blend=0.25,
        update_intervals=(1, 1),
    )
    app, gfx, ecs, renderer = _make_renderer(shadow)
    try:
        _add_box(renderer, ecs, (30.0, 0.2, 60.0), (0.0, 0.0, 20.0), cast=False)
        # A long overhead beam whose ground shadow crosses the split depth.
        _add_box(renderer, ecs, (2.0, 0.5, 9.0), (0.0, 3.0, 16.0))
        renderer.register_scene_light(_light(direction=(0.0, -1.0, 0.0)))
        # Side camera so the ground under the overhead beam is not occluded.
        camera = _camera((24.0, 12.0, 0.0), (0.0, 0.0, 20.0))
        _render(renderer, camera)
        assert renderer.diagnostics.shadow_cascades == 2
        lum = _hdr_luminance(gfx, renderer)
        lit = _luminance_at(lum, camera, (0.0, 0.2, 26.0))
        assert lit is not None and lit > 0.1
        seam_crossing_points = [
            (0.0, 0.2, z) for z in np.linspace(12.0, 20.0, 17)
        ]
        depths = [_view_depth(camera, p) for p in seam_crossing_points]
        assert min(depths) < 32.0 < max(depths)
        for point in seam_crossing_points:
            sample = _luminance_at(lum, camera, point)
            assert sample is not None, f"shadow seam point not visible: {point}"
            assert sample < lit * 0.85, (
                f"bright seam at {point} depth={_view_depth(camera, point)}: "
                f"{sample} vs lit {lit}"
            )
        snapshot = renderer.shadow_debug_snapshot()
        assert snapshot["cascade_blend"] == 0.25
        assert snapshot["splits"] == (32.0, 128.0)
    finally:
        renderer.shutdown()
        app.shutdown()


def test_shadow_debug_modes_expose_cascade_coverage_and_transition():
    shadow = ShadowSettings(
        cascade_count=4,
        cascade_splits=(8.0, 16.0, 32.0),
        cascade_resolutions=(256, 256, 256, 256),
        max_distance=64.0,
        cascade_blend=0.25,
        update_intervals=(1, 1, 2, 4),
    )
    app, gfx, ecs, renderer = _make_renderer(shadow)
    try:
        _add_box(renderer, ecs, (30.0, 0.2, 60.0), (0.0, 0.0, 20.0), cast=False)
        _add_box(renderer, ecs, (2.0, 0.5, 10.0), (0.0, 3.0, 20.0))
        renderer.register_scene_light(_light(direction=(0.0, -1.0, 0.0)))
        camera = _camera((0.0, 6.0, 0.0), (0.0, 0.0, 30.0))

        renderer.settings.presentation.debug_view = DebugView.SHADOW_CASCADE_INDEX
        _render(renderer, camera)
        rgb = _hdr_rgb(gfx, renderer)
        spread = rgb.max(axis=2) - rgb.min(axis=2)
        assert float(spread.max()) > 0.1, "cascade index debug mode produced no colors"
        red_dominant = (rgb[..., 0] > rgb[..., 1] + 0.1) & (rgb[..., 0] > rgb[..., 2] + 0.1)
        blue_dominant = (rgb[..., 2] > rgb[..., 0] + 0.1)
        assert int(red_dominant.sum()) > 0, "near cascade index color missing"
        assert int(blue_dominant.sum()) > 0, "distant cascade index color missing"

        renderer.settings.presentation.debug_view = DebugView.SHADOW_COVERAGE
        _render(renderer, camera)
        coverage_rgb = _hdr_rgb(gfx, renderer)
        channel_spread = coverage_rgb.max(axis=2) - coverage_rgb.min(axis=2)
        assert float(channel_spread.mean()) < 0.05, "coverage debug is not grayscale"
        assert float(coverage_rgb.min()) < float(coverage_rgb.max()) - 0.05

        renderer.settings.presentation.debug_view = DebugView.SHADOW_TRANSITION
        _render(renderer, camera)
        transition_rgb = _hdr_rgb(gfx, renderer)
        assert float(transition_rgb.max() - transition_rgb.min()) > 0.02
        snapshot = renderer.shadow_debug_snapshot()
        assert snapshot["debug_view"] == DebugView.SHADOW_TRANSITION.value
        assert snapshot["cascade_count"] == 4
        for key in (
            "splits",
            "resolutions",
            "filter_mode",
            "memory_bytes",
            "draw_calls",
            "update_intervals",
        ):
            assert key in snapshot
    finally:
        renderer.shutdown()
        app.shutdown()


# ------------------------------------------------------------------ cleanup
def test_shadow_targets_are_released_on_shutdown():
    shadow = ShadowSettings(
        cascade_count=2,
        cascade_splits=(8.0,),
        cascade_resolutions=(128, 64),
        max_distance=32.0,
        update_intervals=(1, 1),
    )
    app, gfx, ecs, renderer = _make_renderer(shadow)
    try:
        _add_box(renderer, ecs, (20.0, 0.2, 20.0), (0.0, 0.0, 0.0), cast=False)
        _add_box(renderer, ecs, (1.0, 1.0, 1.0), (0.0, 3.0, 4.0))
        renderer.register_scene_light(_light())
        _render(renderer, _camera((0.0, 8.0, 0.0), (0.0, 0.0, 1.0)))
        assert len(renderer._shadow_targets) == 2
        assert renderer._shadow_memory_bytes > 0
    finally:
        renderer.shutdown()
        app.shutdown()
    assert renderer._shadow_targets == []
    assert renderer._shadow_target is None
    assert renderer._shadow_memory_bytes == 0
    assert renderer._cascade_matrices == []
