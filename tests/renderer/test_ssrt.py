"""Focused tests for W3-3 SSRT transport and effects."""

import numpy as np

from engine.graphics.cameras import PerspectiveCamera

from pymordial_renderer import (
    SSRTHit,
    SSRTTraceParams,
    SSRTTransport,
    SSRTGI,
    SSRTAmbientOcclusion,
    SSRTReflections,
    SSRTRefraction,
    SSRTSettings,
    GISettings,
    AOSettings,
    SSRSettings,
    RefractionSettings,
    jitter_for_pixel,
    depth_to_view_position,
    view_to_world_position,
    world_to_uv,
)
from pymordial_renderer.renderer import PBR_VERTEX, SKINNED_VERTEX
from pymordial_renderer.ssrt_shaders import SSRT_SPECULAR


def _make_transport():
    class FakeGraphics:
        width = 128
        height = 128

    class FakeHiZ:
        mip_count = 5

        def mip_dimensions(self):
            return ((128, 128), (64, 64), (32, 32), (16, 16), (8, 8))

        def __init__(self):
            self._mips = [np.full((128, 128), 0.5, dtype=np.float32)]
            for _ in range(1, 5):
                prev = self._mips[-1]
                h, w = prev.shape
                nh, nw = max(1, (h + 1) // 2), max(1, (w + 1) // 2)
                self._mips.append(np.full((nh, nw), 0.5, dtype=np.float32))

    settings = SSRTSettings(enabled=True, max_steps=32, max_distance=50.0)
    return SSRTTransport(FakeGraphics(), FakeHiZ(), settings)


def test_jitter_is_bounded_and_varies_by_pixel():
    _ = jitter_for_pixel(0, 0, 0.5)
    a = jitter_for_pixel(0, 0, 0.5)
    b = jitter_for_pixel(1, 0, 0.5)
    c = jitter_for_pixel(0, 1, 0.5)
    # All within [-0.5, 0.5]
    for u, v in (a, b, c):
        assert -0.5 <= u <= 0.5
        assert -0.5 <= v <= 0.5
    # Neighboring pixels should not all share identical phase
    assert (a, b, c) != (a, a, a)


def test_transport_hit_and_miss_diagnostics():
    transport = _make_transport()
    inv_proj = np.eye(4, dtype=np.float32)
    inv_view = np.eye(4, dtype=np.float32)

    params = SSRTTraceParams(
        origin_uv=(0.5, 0.5),
        origin_depth=0.5,
        origin_position=(0.0, 0.0, 5.0),
        direction=(0.0, 0.0, -1.0),
        max_steps=32,
        max_distance=50.0,
        start_bias=0.001,
        hit_thickness=0.002,
        refinement_steps=4,
        jitter_strength=0.5,
        inverse_screen_size=(1.0 / 128, 1.0 / 128),
        inv_projection=inv_proj,
        inv_view=inv_view,
    )

    hit = transport.trace(params, None)
    assert isinstance(hit, SSRTHit)
    # Diagnostics should distinguish coarse/fine/candidate/confirmed/miss/skip
    d = transport.diagnostics
    assert d["coarse_tests"] > 0
    assert d["misses"] >= 0


def test_gi_returns_result_when_disabled():
    transport = _make_transport()
    gi = SSRTGI(transport, GISettings(enabled=False))
    inv_proj = np.eye(4, dtype=np.float32)
    inv_view = np.eye(4, dtype=np.float32)
    vp = np.eye(4, dtype=np.float32)

    result = gi.compute(
        (0.5, 0.5), 0.5, (0.0, 1.0, 0.0), (0.0, 0.0, 5.0),
        inv_proj, inv_view, vp, None, (128, 128),
    )
    assert result.indirect_diffuse == (0.0, 0.0, 0.0)
    assert result.confidence == 0.0
    assert result.sample_count == 0


def test_ao_returns_one_when_disabled():
    transport = _make_transport()
    ao = SSRTAmbientOcclusion(transport, AOSettings(enabled=False))
    inv_proj = np.eye(4, dtype=np.float32)
    inv_view = np.eye(4, dtype=np.float32)
    vp = np.eye(4, dtype=np.float32)

    result = ao.compute(
        (0.5, 0.5), 0.5, (0.0, 1.0, 0.0), (0.0, 0.0, 5.0),
        inv_proj, inv_view, vp, None, (128, 128),
    )
    assert result.ao == 1.0


def test_ssr_returns_invalid_when_disabled():
    transport = _make_transport()
    ssr = SSRTReflections(transport, SSRSettings(enabled=False))
    inv_proj = np.eye(4, dtype=np.float32)
    inv_view = np.eye(4, dtype=np.float32)
    vp = np.eye(4, dtype=np.float32)

    result = ssr.compute(
        (0.5, 0.5), 0.5, (0.0, 1.0, 0.0), (0.0, 0.0, -1.0), (0.0, 0.0, 5.0),
        0.5, inv_proj, inv_view, vp, None, (128, 128),
    )
    assert not result.valid
    assert result.confidence == 0.0


def test_refraction_entry_exit_and_tir():
    """Realistic refraction: entry (air -> material) never TIRs at normal
    incidence; exit (material -> air) TIRs at grazing angles. Matches GPU
    ssrt_refraction entry/exit IOR handling."""
    transport = _make_transport()
    refraction = SSRTRefraction(transport, RefractionSettings(enabled=True))
    inv_proj = np.eye(4, dtype=np.float32)
    inv_view = np.eye(4, dtype=np.float32)
    vp = np.eye(4, dtype=np.float32)

    # Entry: viewer outside glass (ior=1.5 > 1), normal toward viewer.
    # view_dir (surface -> viewer) aligned with normal -> entering.
    result_entry = refraction.compute(
        (0.5, 0.5), 0.5, (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 5.0),
        1.5, 0.0, (1.0, 1.0, 1.0), 1.0, 0.0,
        inv_proj, inv_view, vp, None, (128, 128),
    )
    # Entering a denser medium at normal incidence: no TIR.
    assert not result_entry.total_internal_reflection

    # Exit + grazing: viewer inside glass looking nearly parallel to surface.
    # view_dir nearly perpendicular to normal -> exiting, small cos_i -> TIR.
    view_dir_grazing = (0.995, -0.1, 0.0)
    result_exit = refraction.compute(
        (0.5, 0.5), 0.5, (0.0, 1.0, 0.0), view_dir_grazing, (0.0, 0.0, 5.0),
        1.5, 0.0, (1.0, 1.0, 1.0), 1.0, 0.0,
        inv_proj, inv_view, vp, None, (128, 128),
    )
    assert result_exit.total_internal_reflection
    assert not result_exit.valid


def test_gi_normalizes_by_accumulated_weight():
    """GI radiance is a weighted average (divide by accumulated weight), not a
    simple mean over hit count. Matches GPU ssrt_diffuse_transport."""
    transport = _make_transport()
    gi = SSRTGI(transport, GISettings(enabled=True, sample_count=1, indirect_multiplier=1.0))
    inv_proj = np.eye(4, dtype=np.float32)
    inv_view = np.eye(4, dtype=np.float32)
    vp = np.eye(4, dtype=np.float32)
    # Constant depth map: surface just below the origin depth, so the +z ray
    # (hemisphere sample 0 around normal (0,0,1)) confirms a hit.
    depth_map = np.full((128, 128), 0.52, dtype=np.float32)

    result = gi.compute(
        (0.5, 0.5), 0.5, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0),
        inv_proj, inv_view, vp, depth_map, (128, 128),
    )
    assert result.sample_count > 0
    # With constant radiance (0.5 gray), normalized radiance equals 0.5 gray
    # regardless of per-hit weights (weights cancel in the average).
    np.testing.assert_allclose(result.indirect_diffuse, (0.5, 0.5, 0.5), atol=1e-3)


def test_ao_uses_confidence_weighted_visibility():
    """AO = sum(vis * conf) / sum(conf) (normalized), not 1 - avg*strength.
    A near surface yields high occlusion (ao near 1). Matches GPU visibility
    formula (visibility = 1 - sum(vis*conf)/sum(conf))."""
    transport = _make_transport()
    ao = SSRTAmbientOcclusion(
        transport, AOSettings(enabled=True, sample_count=1, radius=1.0)
    )
    inv_proj = np.eye(4, dtype=np.float32)
    inv_view = np.eye(4, dtype=np.float32)
    vp = np.eye(4, dtype=np.float32)
    depth_map = np.full((128, 128), 0.52, dtype=np.float32)

    result = ao.compute(
        (0.5, 0.5), 0.5, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0),
        inv_proj, inv_view, vp, depth_map, (128, 128),
    )
    assert result.sample_count > 0
    # Near surface (distance ~0.04 within radius 1) -> vis ~0.96 -> ao ~0.96.
    # The old unnormalized formula (1 - avg*strength) would give ~0.04 here.
    assert result.ao > 0.9


def test_depth_position_roundtrip():
    inv_proj = np.array([
        [1.0, 0, 0, 0],
        [0, 1.0, 0, 0],
        [0, 0, 1.0, 0],
        [0, 0, 0, 1.0],
    ], dtype=np.float32)
    view_pos = depth_to_view_position((0.5, 0.5), 0.5, inv_proj)
    assert view_pos.shape == (3,)
    world_pos = view_to_world_position(view_pos, np.eye(4, dtype=np.float32))
    assert world_pos.shape == (3,)
    uv = world_to_uv(world_pos, np.eye(4, dtype=np.float32))
    assert 0.0 <= uv[0] <= 1.0
    assert 0.0 <= uv[1] <= 1.0


def test_camera_inverse_matrices_are_true_inverses():
    """Phase A: inv_view/inv_proj must be true matrix inverses (rotation+translation)."""
    cam = PerspectiveCamera(
        fov_y=60.0, near=0.1, far=100.0, aspect=16.0 / 9.0,
        position=np.array([3.0, 2.0, 5.0], dtype=np.float32),
        target=np.array([0.0, 1.0, 0.0], dtype=np.float32),
        up=np.array([0.0, 1.0, 0.0], dtype=np.float32),
    )
    proj = cam.projection_matrix()
    view = cam.view_matrix()

    inv_proj = np.linalg.inv(proj)
    inv_view = np.linalg.inv(view)

    # True inverses round-trip to identity.
    np.testing.assert_allclose(inv_proj @ proj, np.eye(4, dtype=np.float32), atol=1e-5)
    np.testing.assert_allclose(inv_view @ view, np.eye(4, dtype=np.float32), atol=1e-5)

    # inv_view must contain rotation, not just translation: the upper-left 3x3
    # must be the inverse (transpose) of the view rotation.
    rot = view[:3, :3]
    np.testing.assert_allclose(inv_view[:3, :3], rot.T, atol=1e-5)
    # And it must not equal a pure-translation matrix.
    assert not np.allclose(inv_view[:3, :3], np.eye(3, dtype=np.float32), atol=1e-4)


def test_pbr_vertex_uses_inverse_transpose_normal():
    """Phase A: surface normal rendering uses the inverse-transpose transform."""
    assert "transpose(inverse(mat3(u_Model)))" in PBR_VERTEX
    assert "transpose(inverse(mat3(world_transform)))" in SKINNED_VERTEX


def test_ssr_reflection_uses_negative_view_direction():
    """Phase A: SSR reflects -view_dir (toward camera) around the normal."""
    assert "reflect(-v, n)" in SSRT_SPECULAR
    assert "vec3 v = normalize(view_direction)" in SSRT_SPECULAR
