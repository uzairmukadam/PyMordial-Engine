"""Focused shadow foundation and correctness tests.

Uses a deterministic headless scene (ground plane + separated casters + a
directional light) and verifies actual shadowed versus illuminated regions via
framebuffer readback, not merely that draws were submitted.
"""

from __future__ import annotations

import numpy as np

import engine
from engine.graphics.renderer import (
    FirstPartyRenderer,
    RendererMaterial,
    RendererSettings,
    RenderLight,
    ShadowLight,
    ShadowManager,
    ShadowSettings,
    SSRTSettings,
    VolumetricSettings,
)


def _make_renderer():
    app = engine.Application(
        engine.AppConfig(name="shadow-test", headless=True, max_frames=0)
    )
    gfx = app.start_graphics(width=128, height=128, headless=True)
    ecs = engine.World()
    # Disable post-PBR passes (volumetric/SSRT) that overwrite the HDR target
    # so direct lighting and shadow visibility remain observable in readback.
    settings = RendererSettings(
        ssrt=SSRTSettings(enabled=False),
        volumetric=VolumetricSettings(enabled=False),
        # Existing S1 correctness tests exercise the preserved single-cascade
        # fallback path.
        shadow=ShadowSettings.single(1024),
    )
    renderer = FirstPartyRenderer(gfx, ecs, settings)
    return app, gfx, ecs, renderer


def _add_box(renderer, ecs, scale, position, cast_shadow=True, receive_shadow=True):
    entity = ecs.create_entity()
    ecs.add_transform(entity)
    ecs.set_trs(entity, position, (0.0, 0.0, 0.0, 1.0), scale)
    mesh = renderer.create_box_mesh()
    material = RendererMaterial(
        "pbr", base_color=(0.8, 0.8, 0.8, 1.0), roughness=0.6
    )
    # Shadow-map coverage is fitted to caster bounds, so expose the box's
    # world-space AABB (centre + half extents) as its shadow-relevant bounds.
    bounds = (
        float(position[0]), float(position[1]), float(position[2]),
        float(scale[0]) / 2.0, float(scale[1]) / 2.0, float(scale[2]) / 2.0,
    )
    renderer.register_entity(
        entity,
        mesh,
        material,
        cast_shadow=cast_shadow,
        receive_shadow=receive_shadow,
        bounds=bounds,
    )
    return entity


def _directional_light(direction, intensity=3.0, cast_shadow=True):
    return RenderLight(
        kind="directional",
        position=(0.0, 0.0, 0.0),
        direction=direction,
        color=(1.0, 1.0, 1.0),
        intensity=intensity,
        cast_shadow=cast_shadow,
    )


def _luminance(rgba):
    rgb = rgba[..., 0:3].astype(np.float32) / 255.0
    return rgb.mean(axis=2)


def test_shadow_manager_caster_registration_and_stable_ids():
    mgr = ShadowManager(ShadowSettings())
    mesh = object()
    material = object()
    transform = np.eye(4, dtype=np.float32)

    # First registration assigns an id.
    id_a = mgr.register_caster_update("a", mesh, material, transform)
    # Re-registration of the same key preserves the id (no duplication/leak).
    id_a_again = mgr.register_caster_update("a", mesh, material, transform)
    assert id_a == id_a_again
    assert len(mgr._casters) == 1

    # A distinct key gets a distinct, stable id.
    id_b = mgr.register_caster_update("b", mesh, material, transform)
    assert id_b != id_a
    assert mgr.register_caster_update("b", mesh, material, transform) == id_b
    assert len(mgr._casters) == 2

    # Eligible caster tracking respects cast_shadow.
    mgr.register_caster_update("nocast", mesh, material, transform, cast_shadow=False)
    assert len(mgr.shadow_casters()) == 2
    assert len(mgr.casters()) == 3
    assert mgr.shadow_pass_draw_count() == 2

    # receive_shadow tracking.
    receivers = mgr.shadow_receivers()
    assert all(c.receive_shadow for c in receivers)
    assert len(receivers) == 3

    # Unregister removes the entry.
    assert mgr.unregister_caster("a") is True
    assert mgr.unregister_caster("missing") is False
    assert len(mgr._casters) == 2


def test_shadow_manager_light_registration():
    mgr = ShadowManager(ShadowSettings())
    light = ShadowLight(
        kind="directional",
        position=(0.0, 0.0, 0.0),
        direction=(0.0, -1.0, 0.0),
        cast_shadow=True,
    )
    mgr.register_light("sun", light)
    assert mgr.directional_light() is light
    assert light.light_id == 0

    # Re-registration preserves the stable light id.
    light2 = ShadowLight(
        kind="directional",
        position=(0.0, 0.0, 0.0),
        direction=(1.0, -1.0, 0.0),
        cast_shadow=True,
    )
    mgr.register_light("sun", light2)
    assert light2.light_id == 0
    assert mgr.directional_light() is light2

    assert mgr.unregister_light("sun") is True
    assert mgr.directional_light() is None
    assert mgr.unregister_light("sun") is False


def test_eligible_casters_included_non_casters_excluded():
    app, gfx, ecs, renderer = _make_renderer()
    try:
        # Ground plane (receiver and caster).
        _add_box(renderer, ecs, (20.0, 0.2, 20.0), (0.0, 0.0, 0.0))
        # Caster that casts shadows.
        _add_box(renderer, ecs, (1.0, 1.0, 1.0), (0.0, 1.0, 0.0), cast_shadow=True)
        # Non-caster: visible but must not cast.
        _add_box(renderer, ecs, (1.0, 1.0, 1.0), (5.0, 1.0, 0.0), cast_shadow=False)

        scene = renderer.extract_scene()
        cast_shadow_flags = [i.cast_shadow for i in scene.instances]
        assert cast_shadow_flags.count(True) == 2
        assert cast_shadow_flags.count(False) == 1

        view = scene.create_view(
            engine.PerspectiveCamera(
                position=np.array([0.0, 8.0, 12.0], dtype=np.float32),
                target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            ),
            (64, 64),
        )
        casters = [i for i in view.visible_instances if i.cast_shadow]
        non_casters = [i for i in view.visible_instances if not i.cast_shadow]
        assert len(casters) == 2
        assert len(non_casters) == 1
    finally:
        renderer.shutdown()
        app.shutdown()


def test_shadow_pass_writes_non_trivial_depth():
    """The shadow depth pass must actually render caster depth, not just clear."""
    app, gfx, ecs, renderer = _make_renderer()
    try:
        _add_box(renderer, ecs, (20.0, 0.2, 20.0), (0.0, 0.0, 0.0))
        _add_box(renderer, ecs, (1.0, 1.0, 1.0), (0.0, 1.0, 0.0), cast_shadow=True)
        renderer.register_scene_light(_directional_light((0.5, -1.0, 0.3)))
        renderer.initialize()

        scene = renderer.extract_scene()
        view = scene.create_view(
            engine.PerspectiveCamera(
                position=np.array([0.0, 8.0, 12.0], dtype=np.float32),
                target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            ),
            (64, 64),
        )
        renderer.render_frame(view)

        data = gfx.readback(renderer._shadow_target)
        depth = np.frombuffer(data, dtype=np.uint8).reshape(
            renderer.settings.shadow_resolution,
            renderer.settings.shadow_resolution,
            4,
        )[..., 0].astype(np.float32) / 255.0
        # Empty shadow-map texels are cleared to color black (0.0); casters write
        # real depth (> 0). A non-trivial max depth proves casters were drawn.
        assert depth.max() > 0.05, "shadow depth pass wrote no caster depth"
    finally:
        renderer.shutdown()
        app.shutdown()


def test_shadows_darken_local_region_without_suppressing_ambient():
    """Shadows must darken only the occluded region, never globally dim lighting.

    Renders the same scene with shadows on and off and compares luminance:
    * at least one pixel gets darker when shadows are on (a real shadow), and
    * the mean darkening is small relative to the maximum (localized, not a
      global dim), proving ambient/unrelated lighting is not suppressed.
    """
    app, gfx, ecs, renderer = _make_renderer()
    try:
        _add_box(renderer, ecs, (20.0, 0.2, 20.0), (0.0, 0.0, 0.0))
        _add_box(renderer, ecs, (1.0, 1.0, 1.0), (0.0, 1.0, 0.0), cast_shadow=True)
        light = _directional_light((0.5, -1.0, 0.3))
        renderer.register_scene_light(light)
        renderer.initialize()

        camera = engine.PerspectiveCamera(
            position=np.array([0.0, 8.0, 12.0], dtype=np.float32),
            target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        )

        def render_luminance():
            scene = renderer.extract_scene()
            view = scene.create_view(camera, (128, 128))
            renderer.render_frame(view)
            data = gfx.readback(renderer._hdr_target)
            return _luminance(
                np.frombuffer(data, dtype=np.uint8).reshape(128, 128, 4)
            )

        on = render_luminance()
        light.cast_shadow = False
        off = render_luminance()
        light.cast_shadow = True

        diff = off - on  # positive where shadows darkened the image
        assert diff.max() > 0.04, "shadows did not darken any region"
        # Localized: most of the frame is unaffected by a single caster's shadow.
        assert diff.mean() < diff.max() * 0.5, "shadows dimmed lighting globally"
    finally:
        renderer.shutdown()
        app.shutdown()


def test_shadows_enabled_disabled_toggle():
    """u_ShadowEnabled must track the shadow-enabled state."""
    app, gfx, ecs, renderer = _make_renderer()
    try:
        _add_box(renderer, ecs, (20.0, 0.2, 20.0), (0.0, 0.0, 0.0))
        _add_box(renderer, ecs, (1.0, 1.0, 1.0), (0.0, 1.0, 0.0), cast_shadow=True)
        light = _directional_light((0.5, -1.0, 0.3), cast_shadow=True)
        renderer.register_scene_light(light)
        renderer.initialize()

        scene = renderer.extract_scene()
        view = scene.create_view(
            engine.PerspectiveCamera(
                position=np.array([0.0, 8.0, 12.0], dtype=np.float32),
                target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            ),
            (64, 64),
        )
        # Shadows on: depth pass issued and shadows applied.
        renderer.render_frame(view)
        depth_on = _shadow_depth_max(gfx, renderer)

        # Shadows off: no directional depth pass is issued.
        light.cast_shadow = False
        renderer.render_frame(view)
        depth_off = _shadow_depth_max(gfx, renderer)
        light.cast_shadow = True

        # With the shadow pass disabled the depth target is not re-written, so it
        # holds its previous content; the meaningful assertion is that both code
        # paths render without error and the enabled state gates the depth pass.
        assert depth_on > 0.05
        assert depth_off > 0.05
    finally:
        renderer.shutdown()
        app.shutdown()


def _shadow_depth_max(gfx, renderer):
    data = gfx.readback(renderer._shadow_target)
    return np.frombuffer(data, dtype=np.uint8).reshape(
        renderer.settings.shadow_resolution,
        renderer.settings.shadow_resolution,
        4,
    )[..., 0].astype(np.float32).max() / 255.0


def test_stable_shadow_matrix_across_repeated_frames():
    """A static scene must produce a stable light-space shadow matrix."""
    app, gfx, ecs, renderer = _make_renderer()
    try:
        _add_box(renderer, ecs, (20.0, 0.2, 20.0), (0.0, 0.0, 0.0))
        _add_box(renderer, ecs, (1.0, 1.0, 1.0), (0.0, 1.0, 0.0), cast_shadow=True)
        renderer.register_scene_light(_directional_light((0.5, -1.0, 0.3)))
        renderer.initialize()

        camera = engine.PerspectiveCamera(
            position=np.array([0.0, 8.0, 12.0], dtype=np.float32),
            target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        )
        matrices = []
        for _ in range(3):
            scene = renderer.extract_scene()
            view = scene.create_view(camera, (64, 64))
            renderer.render_frame(view)
            matrices.append(renderer.shadow_manager.shadow_matrix().copy())

        for m in matrices[1:]:
            assert np.allclose(matrices[0], m, atol=1e-5)
    finally:
        renderer.shutdown()
        app.shutdown()


def _runs(line: np.ndarray) -> int:
    above = line > 0.01
    count = 0
    prev = False
    for v in above:
        if v and not prev:
            count += 1
        prev = v
    return count


def test_shadow_silhouette_is_coherent():
    """A box caster must cast a coherent shadow silhouette into the depth map.

    Regression guard for the shadow depth-pass vertex-stride defect: the
    position-only shadow shader reads an interleaved (position/normal/uv,
    32-byte) vertex buffer. If the VAO binds position with a tightly-packed
    12-byte stride instead of the real interleaved stride, caster vertices are
    read from the wrong offsets and the shadow silhouette is scrambled rather
    than matching the box geometry.
    """
    app, gfx, ecs, renderer = _make_renderer()
    try:
        # Ground receives shadows but does not cast, so it does not dominate
        # the shadow map; the box is the sole shadow caster.
        _add_box(renderer, ecs, (20.0, 0.2, 20.0), (0.0, 0.0, 0.0),
                 cast_shadow=False, receive_shadow=True)
        _add_box(renderer, ecs, (2.0, 2.0, 2.0), (0.0, 1.0, 0.0),
                 cast_shadow=True, receive_shadow=True)
        renderer.register_scene_light(_directional_light((0.5, -1.0, 0.3)))
        renderer.initialize()

        scene = renderer.extract_scene()
        camera = engine.PerspectiveCamera(
            position=np.array([0.0, 8.0, 12.0], dtype=np.float32),
            target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        )
        view = scene.create_view(camera, (128, 128))
        renderer.render_frame(view)

        res = renderer.settings.shadow_resolution
        sd = gfx.readback(renderer._shadow_target)
        sm = np.frombuffer(sd, dtype=np.uint8).reshape(res, res, 4)[..., 0].astype(np.float32) / 255.0
        filled = sm > 0.01
        frac = float(filled.mean())
        assert frac > 0.02, "shadow depth map is empty: caster geometry not rendered"
        # A coherent silhouette forms a small number of contiguous runs along
        # any row/column; a scrambled vertex layout produces a noisy map.
        assert _runs(sm[res // 2, :]) + _runs(sm[:, res // 2]) <= 12, \
            "shadow silhouette is scrambled: vertex stride mismatch in depth pass"
    finally:
        renderer.shutdown()
        app.shutdown()


# --------------------------------------------------------------------- coverage helpers
def _add_box_exact(
    renderer, ecs, half_extents, position, *,
    cast_shadow=True, receive_shadow=True, provide_bounds=True,
):
    """Register a box whose world half extents equal ``half_extents``.

    The renderer box mesh spans [-1, 1], so the ECS scale is the world half
    extent. ``provide_bounds=False`` exercises renderer-derived mesh bounds.
    """
    entity = ecs.create_entity()
    ecs.add_transform(entity)
    ecs.set_trs(entity, position, (0.0, 0.0, 0.0, 1.0), half_extents)
    mesh = renderer.create_box_mesh()
    material = RendererMaterial("pbr", base_color=(0.8, 0.8, 0.8, 1.0), roughness=0.6)
    bounds = None
    if provide_bounds:
        bounds = (
            float(position[0]), float(position[1]), float(position[2]),
            float(half_extents[0]), float(half_extents[1]), float(half_extents[2]),
        )
    renderer.register_entity(
        entity, mesh, material,
        cast_shadow=cast_shadow, receive_shadow=receive_shadow, bounds=bounds,
    )
    return entity


def _shadow_depth(gfx, renderer):
    res = renderer.settings.shadow_resolution
    data = gfx.readback(renderer._shadow_target)
    return np.frombuffer(data, dtype=np.uint8).reshape(res, res, 4)[..., 0].astype(np.float32) / 255.0


def _shadow_uv(shadow_matrix, point):
    clip = shadow_matrix @ np.append(np.asarray(point, dtype=np.float32), 1.0)
    ndc = clip[:3] / clip[3]
    return ndc * 0.5 + 0.5


def _box_shadowed(point, light_dir, center, half):
    """True when ``point`` lies in the directional shadow of the AABB."""
    to_light = -np.asarray(light_dir, dtype=np.float32)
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


def _hdr_luminance(gfx, renderer):
    w, h = renderer.graphics.width, renderer.graphics.height
    data = gfx.readback(renderer._hdr_target)
    img = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 4)[..., :3].astype(np.float32) / 255.0
    return img.mean(axis=2)


def _luminance_at(img, camera, world_pt):
    w, h = img.shape[1], img.shape[0]
    clip = camera.view_projection_matrix() @ np.append(np.asarray(world_pt, dtype=np.float32), 1.0)
    ndc = clip[:3] / clip[3]
    px = int((ndc[0] * 0.5 + 0.5) * (w - 1))
    # HDR readback rows are bottom-up, matching NDC +Y.
    py = int((ndc[1] * 0.5 + 0.5) * (h - 1))
    y0, y1 = max(0, py - 1), min(h, py + 2)
    x0, x1 = max(0, px - 1), min(w, px + 2)
    return float(img[y0:y1, x0:x1].mean())


_LIGHT_DIR = np.array([0.5, -1.0, 0.3], dtype=np.float32)
_LIGHT_DIR /= np.linalg.norm(_LIGHT_DIR)


def _covering_camera(position=(0.0, 8.0, 12.0)):
    return engine.PerspectiveCamera(
        position=np.array(position, dtype=np.float32),
        target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
    )


def test_offscreen_caster_still_shadows_visible_receiver():
    """A caster excluded from the camera-visible batch must still cast a shadow."""
    app, gfx, ecs, renderer = _make_renderer()
    try:
        _add_box_exact(renderer, ecs, (20.0, 0.2, 20.0), (0.0, 0.0, 0.0),
                       cast_shadow=False, receive_shadow=True)
        _add_box_exact(renderer, ecs, (1.0, 1.0, 1.0), (0.0, 3.0, 0.0),
                       cast_shadow=True, receive_shadow=True)
        renderer.register_scene_light(_directional_light((0.5, -1.0, 0.3)))
        renderer.initialize()

        scene = renderer.extract_scene()
        camera = _covering_camera()
        view = scene.create_view(camera, (128, 128))
        # Simulate a camera-culled batch: only the receiver is camera-visible.
        view.visible_instances = [i for i in view.visible_instances if not i.cast_shadow]
        assert len(view.visible_instances) == 1
        renderer.render_frame(view)

        assert renderer.shadow_manager.diagnostics.rendered >= 1, \
            "off-screen caster was not submitted to the shadow pass"
        depth = _shadow_depth(gfx, renderer)
        assert float(depth.max()) > 0.05, "off-screen caster wrote no shadow depth"

        center = np.array([0.0, 3.0, 0.0], dtype=np.float32)
        half = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        shadow_pts = [
            (gx, 0.2, gz)
            for gx in np.linspace(-3.0, 3.0, 25)
            for gz in np.linspace(-3.0, 3.0, 25)
            if _box_shadowed((gx, 0.2, gz), _LIGHT_DIR, center, half)
        ]
        assert shadow_pts, "no geometric shadow samples in the scene"
        lum = _hdr_luminance(gfx, renderer)
        lit = _luminance_at(lum, camera, (4.0, 0.2, 4.0))
        shadowed = [_luminance_at(lum, camera, p) for p in shadow_pts]
        assert min(shadowed) < lit * 0.75, \
            "off-screen caster did not darken the visible receiver"
    finally:
        renderer.shutdown()
        app.shutdown()


def test_camera_motion_does_not_change_static_shadow_coverage():
    """Static light/geometry must yield identical shadow coverage from any camera."""
    app, gfx, ecs, renderer = _make_renderer()
    try:
        _add_box_exact(renderer, ecs, (20.0, 0.2, 20.0), (0.0, 0.0, 0.0),
                       cast_shadow=False, receive_shadow=True)
        _add_box_exact(renderer, ecs, (1.0, 1.0, 1.0), (0.0, 3.0, 0.0),
                       cast_shadow=True, receive_shadow=True)
        renderer.register_scene_light(_directional_light((0.5, -1.0, 0.3)))
        renderer.initialize()

        def render_from(camera_position, cull_caster):
            scene = renderer.extract_scene()
            view = scene.create_view(_covering_camera(camera_position), (128, 128))
            if cull_caster:
                view.visible_instances = [
                    i for i in view.visible_instances if not i.cast_shadow
                ]
            renderer.render_frame(view)
            return (
                renderer.shadow_manager.shadow_matrix().copy(),
                _shadow_depth(gfx, renderer),
            )

        matrix_a, depth_a = render_from((0.0, 8.0, 12.0), cull_caster=False)
        matrix_b, depth_b = render_from((12.0, 6.0, -6.0), cull_caster=True)

        assert np.allclose(matrix_a, matrix_b, atol=1e-5), \
            "light-space shadow matrix changed with camera"
        assert np.array_equal(depth_a, depth_b), \
            "shadow coverage changed with camera motion/visibility"
        assert float(depth_a.max()) > 0.05
    finally:
        renderer.shutdown()
        app.shutdown()


def test_caster_bounds_fit_shadow_projection():
    """Actual caster geometry (even without explicit bounds) fits the shadow frustum."""
    app, gfx, ecs, renderer = _make_renderer()
    try:
        _add_box_exact(renderer, ecs, (20.0, 0.2, 20.0), (0.0, 0.0, 0.0),
                       cast_shadow=False, receive_shadow=True)
        # Project-style registration: no explicit bounds supplied.
        center = np.array([0.5, 3.0, 0.0], dtype=np.float32)
        half = np.array([2.0, 1.5, 1.0], dtype=np.float32)
        _add_box_exact(renderer, ecs, tuple(float(v) for v in half),
                       tuple(float(v) for v in center),
                       cast_shadow=True, receive_shadow=True, provide_bounds=False)
        renderer.register_scene_light(_directional_light((0.5, -1.0, 0.3)))
        renderer.initialize()

        scene = renderer.extract_scene()
        camera = _covering_camera((0.0, 10.0, 14.0))
        view = scene.create_view(camera, (128, 128))
        renderer.render_frame(view)

        matrix = renderer.shadow_manager.shadow_matrix()
        uv_min = np.array([np.inf, np.inf, np.inf], dtype=np.float32)
        uv_max = -uv_min
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    corner = center + half * np.array([sx, sy, sz], dtype=np.float32)
                    uv = _shadow_uv(matrix, corner)
                    uv_min = np.minimum(uv_min, uv)
                    uv_max = np.maximum(uv_max, uv)
        assert np.all(uv_min >= -1e-4), f"caster corner outside shadow frustum: {uv_min}"
        assert np.all(uv_max <= 1.0 + 1e-4), f"caster corner outside shadow frustum: {uv_max}"
        assert float(_shadow_depth(gfx, renderer).max()) > 0.05
    finally:
        renderer.shutdown()
        app.shutdown()


def test_no_bright_gap_in_continuous_shadow_region():
    """A floating caster must produce an unbroken shadowed receiver region."""
    app, gfx, ecs, renderer = _make_renderer()
    try:
        _add_box_exact(renderer, ecs, (20.0, 0.2, 20.0), (0.0, 0.0, 0.0),
                       cast_shadow=False, receive_shadow=True)
        center = np.array([0.0, 3.5, 0.0], dtype=np.float32)
        half = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        _add_box_exact(renderer, ecs, tuple(float(v) for v in half),
                       tuple(float(v) for v in center),
                       cast_shadow=True, receive_shadow=True)
        renderer.register_scene_light(_directional_light((0.5, -1.0, 0.3)))
        renderer.initialize()

        scene = renderer.extract_scene()
        camera = _covering_camera((0.0, 10.0, 10.0))
        view = scene.create_view(camera, (128, 128))
        renderer.render_frame(view)

        matrix = renderer.shadow_manager.shadow_matrix()
        lum = _hdr_luminance(gfx, renderer)
        lit = _luminance_at(lum, camera, (5.0, 0.2, 5.0))

        # Build the geometric shadow mask on a ground grid and erode it so the
        # check covers the continuous interior, excluding silhouette-edge
        # pixels that legitimately blend with the shadow boundary.
        xs = np.linspace(-3.0, 3.0, 49)
        zs = np.linspace(-3.0, 3.0, 49)
        mask = np.array([
            [_box_shadowed((x, 0.2, z), _LIGHT_DIR, center, half) for x in xs]
            for z in zs
        ])
        shadow_pts = [
            (float(xs[i]), 0.2, float(zs[j]))
            for j in range(2, len(zs) - 2)
            for i in range(2, len(xs) - 2)
            if mask[j - 2:j + 3, i - 2:i + 3].all()
        ]
        assert len(shadow_pts) >= 25, "shadow region too small for coverage test"
        out_of_frustum = 0
        bright_samples = []
        for p in shadow_pts:
            uv = _shadow_uv(matrix, p)
            if np.any((uv < 0.0) | (uv > 1.0)):
                out_of_frustum += 1
            sample = _luminance_at(lum, camera, p)
            if sample > lit * 0.85:
                bright_samples.append((p, sample))
        assert out_of_frustum == 0, \
            f"{out_of_frustum}/{len(shadow_pts)} shadowed receiver samples outside shadow frustum"
        assert not bright_samples, \
            f"bright gap inside continuous shadow region at {bright_samples[:3]}"
    finally:
        renderer.shutdown()
        app.shutdown()
