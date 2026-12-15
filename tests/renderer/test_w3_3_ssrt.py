"""Focused tests for W3-3 SSRT transport and effects."""

import numpy as np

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


def test_refraction_tir_when_sin_t2_gt_one():
    transport = _make_transport()
    refraction = SSRTRefraction(transport, RefractionSettings(enabled=True))
    inv_proj = np.eye(4, dtype=np.float32)
    inv_view = np.eye(4, dtype=np.float32)
    vp = np.eye(4, dtype=np.float32)

    # Grazing angle (view nearly parallel to surface) with low IOR -> eta > 1 -> TIR.
    # normal=(0,1,0), view_dir nearly perpendicular to normal -> cos_i ~ 0.
    view_dir = (0.995, 0.1, 0.0)
    result = refraction.compute(
        (0.5, 0.5), 0.5, (0.0, 1.0, 0.0), view_dir, (0.0, 0.0, 5.0),
        0.5, 0.0, (1.0, 1.0, 1.0), 1.0, 0.0,
        inv_proj, inv_view, vp, None, (128, 128),
    )
    assert result.total_internal_reflection
    assert not result.valid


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
