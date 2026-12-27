"""Focused PCSS correctness, quality and regression tests.

All visibility assertions read back the actual rendered framebuffer in the
shadow-coverage debug view (``shadowFactor = mix(0.25, 1.0, visibility)``);
they do not assert draw submissions or shader internals.
"""

from __future__ import annotations

import numpy as np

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

LIGHT_DIRECTION = (0.5, -1.0, 0.3)
_LIGHT_UNIT = np.asarray(LIGHT_DIRECTION, dtype=np.float32)
_LIGHT_UNIT = _LIGHT_UNIT / np.linalg.norm(_LIGHT_UNIT)
GROUND_TOP = 0.2


def _make_renderer(shadow: ShadowSettings, size: int):
    app = engine.Application(
        engine.AppConfig(name="pcss-shadow-test", headless=True, max_frames=0)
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


def _visibility_from_hdr(gfx, renderer):
    width, height = gfx.width, gfx.height
    data = gfx.readback(renderer._hdr_target)
    rgb = (
        np.frombuffer(data, dtype=np.uint8)
        .reshape(height, width, 4)[..., :3]
        .astype(np.float32)
        / 255.0
    )
    return (rgb[..., 0] - 0.25) / 0.75


def _render_scene(
    *,
    mode: str = "pcss",
    caster_y: float | None = 3.25,
    resolution: int = 256,
    size: int = 192,
    light_size: float = 1.5,
    samples: int = 16,
    capture_depth: bool = False,
):
    shadow = ShadowSettings.single(
        resolution,
        filter_mode=mode,
        pcf_kernel=3,
        pcss_samples=samples,
        pcss_light_size=light_size,
    )
    app, gfx, ecs, renderer = _make_renderer(shadow, size)
    try:
        _add_box(
            renderer,
            ecs,
            (30.0, 0.2, 30.0),
            (0.0, 0.0, 6.0),
            cast=False,
            receive=True,
        )
        if caster_y is not None:
            # The caster must cast but not receive, so every partial pixel is
            # ground penumbra rather than a shaded caster face.
            _add_box(
                renderer,
                ecs,
                (1.0, 1.0, 1.0),
                (0.0, caster_y, 10.0),
                cast=True,
                receive=False,
            )
        renderer.register_scene_light(
            RenderLight(
                kind="directional",
                direction=LIGHT_DIRECTION,
                color=(1.0, 1.0, 1.0),
                intensity=3.0,
                cast_shadow=True,
            )
        )
        renderer.settings.presentation.debug_view = DebugView.SHADOW_COVERAGE
        camera = engine.PerspectiveCamera(
            position=np.asarray((0.0, 8.0, 4.0), dtype=np.float32),
            target=np.asarray((0.0, 0.5, 9.0), dtype=np.float32),
            aspect=1.0,
            near=0.1,
            far=1000.0,
        )
        renderer.initialize()
        scene = renderer.extract_scene()
        view = scene.create_view(camera, (size, size))
        renderer.render_frame(view)
        visibility = _visibility_from_hdr(gfx, renderer)
        depth = None
        if capture_depth:
            data = gfx.readback(renderer._shadow_target)
            depth = (
                np.frombuffer(data, dtype=np.uint8)
                .reshape(resolution, resolution, 4)[..., 0]
                .astype(np.float32)
                / 255.0
            )
        return visibility, camera, depth
    finally:
        renderer.shutdown()
        app.shutdown()


def _sample_world(visibility: np.ndarray, camera, point, radius: int = 0):
    height, width = visibility.shape
    clip = camera.view_projection_matrix() @ np.append(
        np.asarray(point, dtype=np.float32), 1.0
    )
    ndc = clip[:3] / clip[3]
    px = int(round((ndc[0] * 0.5 + 0.5) * (width - 1)))
    py = int(round((ndc[1] * 0.5 + 0.5) * (height - 1)))
    assert 0 <= px < width and 0 <= py < height, (point, px, py)
    if radius <= 0:
        return float(visibility[py, px])
    return float(
        visibility[
            max(0, py - radius) : py + radius + 1,
            max(0, px - radius) : px + radius + 1,
        ].mean()
    )


def _intermediate_mask(visibility: np.ndarray) -> np.ndarray:
    return (visibility > 0.05) & (visibility < 0.95)


def _assert_bounded(visibility: np.ndarray) -> None:
    assert np.isfinite(visibility).all()
    assert float(visibility.min()) >= -0.02
    assert float(visibility.max()) <= 1.02


def _box_shadowed(point, center, half) -> bool:
    to_light = -_LIGHT_UNIT
    point = np.asarray(point, dtype=np.float32)
    tmin, tmax = 0.0, 1e9
    for axis in range(3):
        lo = float(center[axis] - half[axis])
        hi = float(center[axis] + half[axis])
        if abs(float(to_light[axis])) < 1e-8:
            if point[axis] < lo or point[axis] > hi:
                return False
        else:
            t1 = (lo - point[axis]) / to_light[axis]
            t2 = (hi - point[axis]) / to_light[axis]
            tmin = max(tmin, min(t1, t2))
            tmax = min(tmax, max(t1, t2))
            if tmin > tmax:
                return False
    return tmax > 1e-4


def _shadow_center_on_ground(caster_y: float) -> np.ndarray:
    center = np.asarray((0.0, caster_y, 10.0), dtype=np.float32)
    travel = (caster_y - GROUND_TOP) / abs(float(_LIGHT_UNIT[1]))
    return center + travel * _LIGHT_UNIT


def _right_shadow_edge_x(caster_y: float) -> tuple[float, float]:
    """Geometric right shadow edge and z on the ground plane."""
    center = np.asarray((0.0, caster_y, 10.0), dtype=np.float32)
    half = np.ones(3, dtype=np.float32)
    ground_shadow = _shadow_center_on_ground(caster_y)
    z = float(ground_shadow[2])
    xs = np.linspace(ground_shadow[0] - 3.0, ground_shadow[0] + 3.0, 1201)
    inside = [
        _box_shadowed((float(x), GROUND_TOP, z), center, half) for x in xs
    ]
    edges = [
        float(xs[i]) for i in range(1, len(xs)) if inside[i] != inside[i - 1]
    ]
    assert len(edges) >= 2, f"missing geometric shadow edge: {edges}"
    return edges[-1], z


# ------------------------------------------------------------------ correctness
def test_pcss_lit_occluded_penumbra_and_no_blocker_visibility():
    visibility, camera, _ = _render_scene(
        mode="pcss", caster_y=3.25, resolution=256, size=192
    )
    _assert_bounded(visibility)
    assert float(visibility.min()) < 0.05, "fully occluded pixels not dark"
    assert float(visibility.max()) > 0.95, "fully illuminated pixels not lit"
    partial = int(_intermediate_mask(visibility).sum())
    assert partial > 100, f"PCSS rendered no penumbra: {partial} partial pixels"

    edge_x, z = _right_shadow_edge_x(3.25)
    edge_point = (edge_x, GROUND_TOP, z)
    occluded_point = (edge_x - 0.4, GROUND_TOP, z)
    lit_point = (edge_x + 0.5, GROUND_TOP, z)
    assert _box_shadowed(
        occluded_point, np.asarray((0.0, 3.25, 10.0)), np.ones(3)
    )
    assert not _box_shadowed(
        lit_point, np.asarray((0.0, 3.25, 10.0)), np.ones(3)
    )

    occluded = _sample_world(visibility, camera, occluded_point)
    lit = _sample_world(visibility, camera, lit_point)
    boundary = _sample_world(visibility, camera, edge_point, radius=1)
    assert occluded < 0.08, f"occluded probe not near 0: {occluded}"
    assert lit > 0.92, f"lit probe not near 1: {lit}"
    assert 0.05 < boundary < 0.95, f"boundary probe not partial: {boundary}"

    empty, empty_camera, _ = _render_scene(
        mode="pcss", caster_y=None, resolution=256, size=192
    )
    _assert_bounded(empty)
    assert float(empty.min()) > 0.98, (
        f"no-blocker scene darkened by PCSS: min={float(empty.min())}"
    )
    empty_probe = _sample_world(empty, empty_camera, lit_point)
    assert empty_probe > 0.98


def test_pcss_contact_hardening_and_no_contact_halo():
    low_visibility, low_camera, _ = _render_scene(
        mode="pcss", caster_y=1.25, resolution=128, size=192
    )
    high_visibility, _, _ = _render_scene(
        mode="pcss", caster_y=5.25, resolution=128, size=192
    )
    _assert_bounded(low_visibility)
    _assert_bounded(high_visibility)

    low_partial = int(_intermediate_mask(low_visibility).sum())
    high_partial = int(_intermediate_mask(high_visibility).sum())
    assert high_partial > low_partial * 2, (
        "distant blocker penumbra did not expand relative to contact shadow: "
        f"{high_partial} vs {low_partial}"
    )

    edge_x, z = _right_shadow_edge_x(1.25)
    lit_near_contact = (edge_x + 0.3, GROUND_TOP, z)
    occluded_near_contact = (edge_x - 0.3, GROUND_TOP, z)
    assert not _box_shadowed(
        lit_near_contact, np.asarray((0.0, 1.25, 10.0)), np.ones(3)
    )
    assert _box_shadowed(
        occluded_near_contact, np.asarray((0.0, 1.25, 10.0)), np.ones(3)
    )
    lit_value = _sample_world(low_visibility, low_camera, lit_near_contact, 1)
    occluded_value = _sample_world(
        low_visibility, low_camera, occluded_near_contact, 1
    )
    assert lit_value > 0.9, f"dark halo beside contact shadow: {lit_value}"
    assert occluded_value < 0.08, (
        f"contact shadow not sharp/dark: {occluded_value}"
    )


def test_pcss_light_size_and_sample_settings_remain_configurable():
    normal, _, _ = _render_scene(
        mode="pcss", caster_y=3.25, resolution=256, size=192, light_size=1.5
    )
    small_light, _, _ = _render_scene(
        mode="pcss", caster_y=3.25, resolution=256, size=192, light_size=0.05
    )
    normal_partial = int(_intermediate_mask(normal).sum())
    small_partial = int(_intermediate_mask(small_light).sum())
    assert normal_partial > small_partial * 2, (
        "pcss_light_size did not widen penumbra: "
        f"{normal_partial} vs {small_partial}"
    )

    one_sample, _, _ = _render_scene(
        mode="pcss", caster_y=3.25, resolution=256, size=192, samples=1
    )
    four_samples, _, _ = _render_scene(
        mode="pcss", caster_y=3.25, resolution=256, size=192, samples=4
    )
    one_partial = int(_intermediate_mask(one_sample).sum())
    four_partial = int(_intermediate_mask(four_samples).sum())
    assert one_partial == 0, f"single-tap PCSS cannot be partial: {one_partial}"
    assert normal_partial > four_partial > 0, (
        "pcss_samples did not change penumbra quality: "
        f"{normal_partial}, {four_partial}, {one_partial}"
    )

    for light_size, samples in ((1e-6, 16), (1e6, 16), (1e6, 1)):
        extreme, _, _ = _render_scene(
            mode="pcss",
            caster_y=3.25,
            resolution=256,
            size=192,
            light_size=light_size,
            samples=samples,
        )
        _assert_bounded(extreme)
        assert float(extreme.min()) < 0.05
        assert float(extreme.max()) > 0.95


# ------------------------------------------------------------------ cascades
def test_pcss_cascade_transition_has_no_bright_or_dark_seam():
    shadow = ShadowSettings(
        cascade_count=2,
        cascade_splits=(32.0,),
        cascade_resolutions=(256, 256),
        max_distance=128.0,
        filter_mode="pcss",
        pcf_kernel=3,
        pcss_samples=16,
        pcss_light_size=1.5,
        cascade_blend=0.25,
        update_intervals=(1, 1),
    )
    size = 192
    app, gfx, ecs, renderer = _make_renderer(shadow, size)
    try:
        _add_box(
            renderer,
            ecs,
            (30.0, 0.2, 60.0),
            (0.0, 0.0, 20.0),
            cast=False,
            receive=True,
        )
        # Long overhead beam whose straight-down shadow crosses the split.
        _add_box(
            renderer,
            ecs,
            (2.0, 0.5, 9.0),
            (0.0, 3.0, 16.0),
            cast=True,
            receive=False,
        )
        renderer.register_scene_light(
            RenderLight(
                kind="directional",
                direction=(0.0, -1.0, 0.0),
                color=(1.0, 1.0, 1.0),
                intensity=3.0,
                cast_shadow=True,
            )
        )
        renderer.settings.presentation.debug_view = DebugView.SHADOW_COVERAGE
        camera = engine.PerspectiveCamera(
            position=np.asarray((24.0, 12.0, 0.0), dtype=np.float32),
            target=np.asarray((0.0, 0.0, 20.0), dtype=np.float32),
            aspect=1.0,
            near=0.1,
            far=1000.0,
        )
        renderer.initialize()
        scene = renderer.extract_scene()
        view = scene.create_view(camera, (size, size))
        renderer.render_frame(view)
        visibility = _visibility_from_hdr(gfx, renderer)
    finally:
        renderer.shutdown()
        app.shutdown()

    # Background clear color is not a PCSS sample; only ground probes are
    # interpreted as visibility values in the cascade scene.
    assert np.isfinite(visibility).all()
    position, forward, _, _ = FirstPartyRenderer._camera_basis(camera)
    zs = np.linspace(12.0, 20.0, 17)
    depths = [
        float(np.dot(np.asarray((0.0, GROUND_TOP, float(z))) - position, forward))
        for z in zs
    ]
    assert min(depths) < 32.0 < max(depths), "test line did not cross split"

    center = [_sample_world(visibility, camera, (0.0, GROUND_TOP, float(z))) for z in zs]
    lit = [_sample_world(visibility, camera, (4.0, GROUND_TOP, float(z))) for z in zs]
    penumbra = [
        _sample_world(visibility, camera, (1.8, GROUND_TOP, float(z)))
        for z in zs
    ]
    probes = center + lit + penumbra
    assert all(-0.02 <= value <= 1.02 for value in probes), probes
    assert max(center) < 0.12, f"bright seam in shadow center: {center}"
    assert min(lit) > 0.9, f"dark seam in lit region: {lit}"
    assert all(0.05 < value < 0.95 for value in penumbra), (
        f"penumbra jumps to bright/dark seam: {penumbra}"
    )
    jumps = [abs(b - a) for a, b in zip(penumbra, penumbra[1:])]
    assert max(jumps) < 0.5, f"abrupt penumbra seam across split: {penumbra}"


# ------------------------------------------------------------------ regression
def test_hard_and_pcf_modes_keep_baseline_visibility_and_depth():
    results = {}
    for mode in ("hard", "pcf", "pcss"):
        results[mode] = _render_scene(
            mode=mode,
            caster_y=3.25,
            resolution=256,
            size=192,
            capture_depth=True,
        )
    edge_x, z = _right_shadow_edge_x(3.25)
    occluded_point = (edge_x - 0.4, GROUND_TOP, z)
    lit_point = (edge_x + 0.5, GROUND_TOP, z)

    hard_depth = results["hard"][2]
    for mode in ("pcf", "pcss"):
        assert np.array_equal(hard_depth, results[mode][2]), (
            f"{mode} changed the shadow depth map"
        )

    hard_vis, hard_cam, _ = results["hard"]
    pcf_vis, pcf_cam, _ = results["pcf"]
    pcss_vis, pcss_cam, _ = results["pcss"]
    for label, visibility, camera in (
        ("hard", hard_vis, hard_cam),
        ("pcf", pcf_vis, pcf_cam),
    ):
        assert _sample_world(visibility, camera, occluded_point) < 0.05, label
        assert _sample_world(visibility, camera, lit_point) > 0.95, label

    hard_partial = int(_intermediate_mask(hard_vis).sum())
    pcf_partial = int(_intermediate_mask(pcf_vis).sum())
    pcss_partial = int(_intermediate_mask(pcss_vis).sum())
    assert hard_partial == 0, f"hard shadows should be binary: {hard_partial}"
    assert pcf_partial > 0, "PCF no longer softens shadow edges"
    assert pcss_partial > pcf_partial, (
        f"PCSS penumbra not wider than PCF: {pcss_partial} vs {pcf_partial}"
    )
