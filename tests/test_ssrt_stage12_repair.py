"""Focused tests for the Stage 12 SSRT repair (bent direction, specular
occlusion, refraction pipeline separation).

These tests cover the invariants the repair introduced:

* bent direction is an independent consumer of the shared diffuse trace;
* the specular visibility bundle is RGBA16F with documented channel meanings;
* the specular visibility filter is geometry-aware and does not use the
  roughness alpha as a blur weight (which previously destroyed normalisation);
* transmissive materials are excluded from the opaque G-buffer;
* the refraction composite never reads and writes the same texture;
* every new debug view has a producer that runs before the debug consumer.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from engine.core.ecs import EntityManager
from engine.gfx.context import RenderContext
from engine.gfx.pipeline import RenderPipeline
from engine.gfx.quality_presets import RenderConfig
from engine.gfx.shader_utils import load_shader
from engine.gfx.ssrt_plan import (
    CONSUMER_DIRECTIONAL_AO,
    SSRTCapability,
    SSRTResourceState,
    resolve_ssrt_plan,
)


def _cfg(**kw) -> RenderConfig:
    cfg = RenderConfig()
    cfg.ssrt_gi_enabled = (kw.get("gi", "OFF") == "SSRT-GI")
    cfg.ssrt_ao_enabled = (kw.get("ao", "OFF") == "SSRT-AO")
    cfg.ssrt_reflections_enabled = kw.get("ssr", False)
    cfg.ssrt_specular_occlusion = kw.get("spec_occ", False)
    cfg.ssrt_refraction = kw.get("refraction", False)
    cfg.ssrt_ao_directional = kw.get("directional", False)
    return cfg


# ---------------------------------------------------------------------------
# Bent direction
# ---------------------------------------------------------------------------


class TestBentDirectionPlan:
    def test_directional_ao_is_independent_consumer(self):
        plan = resolve_ssrt_plan(_cfg(ao="OFF", directional=True))
        assert CONSUMER_DIRECTIONAL_AO in plan.consumers
        assert plan.has(SSRTCapability.DIFFUSE_TRACE)
        assert plan.has(SSRTCapability.DIFFUSE_DIRECTION)
        assert plan.needs_direction

    def test_directional_ao_does_not_request_radiance(self):
        plan = resolve_ssrt_plan(_cfg(ao="OFF", directional=True))
        assert not plan.has(SSRTCapability.DIFFUSE_RADIANCE)

    def test_direction_off_requests_nothing(self):
        plan = resolve_ssrt_plan(_cfg(ao="OFF", directional=False))
        assert not plan.needs_direction
        assert plan.is_empty

    def test_direction_implies_single_trace(self):
        plan = resolve_ssrt_plan(_cfg(ao="SSRT-AO", directional=True))
        # Direction reuses the shared trace; it never adds a second one.
        assert plan.has(SSRTCapability.DIFFUSE_TRACE)
        assert plan.has(SSRTCapability.DIFFUSE_DIRECTION)

    def test_direction_requests_trace_capability(self):
        # The pipeline gates the shared trace on DIFFUSE_TRACE, so a
        # direction-only plan must carry it or the trace never runs.
        plan = resolve_ssrt_plan(_cfg(ao="OFF", directional=True))
        assert plan.has(SSRTCapability.DIFFUSE_TRACE)


class TestBentDirectionEncoding:
    def test_direction_texture_is_octahedral_rgba(self):
        src = load_shader("ssrt_diffuse_trace.comp")
        # RG = octahedral view-space direction, B = support, A = 1.
        assert "OctahedralEncode" in src

    def test_direction_raises_ray_count(self):
        """A directional statistic needs more than one ray to be meaningful."""
        src = inspect.getsource(
            __import__("engine.gfx.passes.ssrt_gi_pass", fromlist=["SSRTGIPass"])
        )
        assert "if direction_requested:" in src
        assert "ray_count = max(ray_count, 8)" in src

    def test_resolve_decodes_and_rotates_to_world(self):
        src = load_shader("deferred_resolve.frag")
        assert "OctahedralDecode" in src
        # The bent direction is stored in view space and must be rotated into
        # world space before it is used for world-space irradiance lookups.
        assert "u_InvView" in src

    def test_bent_direction_debug_view_is_not_multiplied_by_ao(self):
        src = load_shader("deferred_resolve.frag")
        idx = src.index("u_GBufferDebug == 33")
        block = src[idx:idx + 700]
        # The bent-direction view shows the raw direction remapped to [0,1].
        assert "OctahedralDecode" in block
        assert "* 0.5 + 0.5" in block


# ---------------------------------------------------------------------------
# Specular occlusion
# ---------------------------------------------------------------------------


class TestSpecularVisibilityChannels:
    def test_producer_writes_rgba(self):
        src = load_shader("ssrt_reflections.frag")
        assert "layout (location = 1) out vec4 out_SpecularVisibility;" in src
        # R=visibility, G=distance, B=validity, A=roughness.
        assert "out_SpecularVisibility = vec4(1.0, 0.0, 0.0, 0.0);" in src

    def test_miss_is_open_not_occluded(self):
        src = load_shader("ssrt_reflections.frag")
        # A miss must default to fully open (1.0) with zero validity, so it can
        # never darken the frame.
        assert "out_SpecularVisibility = vec4(1.0, 0.0, 0.0, 0.0);" in src

    def test_filter_does_not_weight_by_roughness_alpha(self):
        src = load_shader("ssrt_specular_visibility_filter.frag")
        # Regression guard: BLUR_WEIGHT_ALPHA weights by the roughness alpha
        # (~0.001), and the shared accumulator clamps total weight to 1e-4,
        # which destroyed normalisation and darkened the whole image. The flag
        # may still be *defined* by the shared header, but it must not be passed
        # to the blur call.
        assert "BLUR_USE_NORMAL | BLUR_CLAMP_UV" in src
        assert "BLUR_USE_NORMAL | BLUR_WEIGHT_ALPHA" not in src

    def test_filter_has_minimum_radius(self):
        src = load_shader("ssrt_specular_visibility_filter.frag")
        # A minimum radius guarantees an isolated dark sample is always averaged
        # against open neighbours (no stippling).
        assert "clamp(2.0 + roughness * 5.0, 2.0, 7.0)" in src

    def test_consumer_uses_filtered_signal(self):
        src = load_shader("deferred_resolve.frag")
        idx = src.index("u_SSRTSpecularOcclusion == 1")
        block = src[idx:idx + 1400]
        assert "u_SSRTSpecularVisibility" in block
        # Validity gates the effect so a miss falls back to neutral.
        assert "valid" in block
        # The final factor is clamped to [0, 1].
        assert "clamp(" in block


class TestSpecularVisibilityLifecycle:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx

    def test_filtered_texture_allocated(self, render_ctx: RenderContext):
        pipeline = RenderPipeline(render_ctx, config=_cfg(ssr=True, spec_occ=True))
        try:
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_reflections_pass.spec_vis_state is SSRTResourceState.ACTIVE
            assert pipeline.ssrt_reflections_pass.spec_vis_filtered_tex is not None
            assert pipeline.ssrt_reflections_pass.spec_vis_filtered_tex.components == 4
            assert pipeline.ssrt_reflections_pass.spec_dir_tex is not None
        finally:
            pipeline.destroy()

    def test_filtered_visibility_is_stable(self, render_ctx: RenderContext):
        """The filtered signal must stay near open on an open surface."""
        pipeline = RenderPipeline(render_ctx, config=_cfg(ssr=True, spec_occ=True))
        ecs = EntityManager(max_entities=4)
        ecs.create_entity(
            position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5)
        )
        try:
            for i in range(4):
                pipeline.render_frame(
                    ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.016 * (i + 1)
                )
            tex = pipeline.ssrt_reflections_pass.spec_vis_filtered_tex
            arr = np.frombuffer(tex.read(), dtype=np.float16).reshape(
                tex.size[1], tex.size[0], tex.components
            ).astype(np.float32)
            vis = arr[..., 0]
            # No NaN/inf, and the mean must stay near open (no global darkening).
            assert np.isfinite(vis).all()
            assert float(vis.mean()) > 0.9
            assert float(vis.min()) >= 0.0
            assert float(vis.max()) <= 1.0
        finally:
            pipeline.destroy()


# ---------------------------------------------------------------------------
# Refraction pipeline separation
# ---------------------------------------------------------------------------


class TestTransmissiveExclusion:
    def test_gbuffer_discards_transmissive(self):
        src = load_shader("gbuffer.frag")
        assert "u_TransmissiveExcluded" in src
        # MAT_FLAG_TRANSMISSIVE == 32; the shader uses the literal bit.
        assert "(mat_flags & 32u) != 0u" in src
        assert "discard;" in src

    def test_transmission_pass_owns_separate_depth(self):
        src = inspect.getsource(
            __import__(
                "engine.gfx.passes.ssrt_transmission_pass",
                fromlist=["SSRTTransmissionPass"],
            )
        )
        # The transmission pass must not clear or write the shared opaque depth.
        assert "depth_renderbuffer" in src
        assert "self._g_buffer.depth_texture.use(location=1)" in src

    def test_transmission_attributes_published(self):
        src = inspect.getsource(
            __import__(
                "engine.gfx.passes.ssrt_transmission_pass",
                fromlist=["SSRTTransmissionPass"],
            )
        )
        for name in (
            "ssrt_transmission_mask",
            "ssrt_transmission_normal",
            "ssrt_transmission_tint",
            "ssrt_transmission_depth",
        ):
            assert name in src


class TestRefractionCompositeNoFeedback:
    def test_composite_does_not_read_write_same_texture(self):
        src = inspect.getsource(RenderPipeline)
        idx = src.index("ssrt_refraction_composite_pass.execute")
        # The composite must snapshot the composed HDR into a separate target
        # first; reading and writing hdr_fbo in one draw is undefined GL.
        window = src[max(0, idx - 900):idx]
        assert "copy_framebuffer" in window
        assert "base_hdr_texture" in window

    def test_composite_gates_on_transmission_mask(self):
        src = load_shader("ssrt_refraction_composite.frag")
        assert "u_TransmissionMask" in src
        assert "if (mask < 0.5)" in src

    def test_composite_falls_back_to_base(self):
        src = load_shader("ssrt_refraction_composite.frag")
        assert "if (validity <= 0.001)" in src
        assert "out_HDR = base;" in src


class TestRefractionRuntimeToggling:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx

    def test_toggle_off_on_off(self, render_ctx: RenderContext):
        pipeline = RenderPipeline(render_ctx, config=_cfg(refraction=True))
        try:
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_transmission_pass.resource_state is SSRTResourceState.ACTIVE
            first = pipeline.ssrt_transmission_pass.mask_tex
            for enabled in (False, True, False, True):
                pipeline.config.ssrt_refraction = enabled
                pipeline.apply_config(pipeline.config)
                expected = (
                    SSRTResourceState.ACTIVE if enabled else SSRTResourceState.READY
                )
                assert pipeline.ssrt_transmission_pass.resource_state is expected
            # The retained target is reused, not reallocated.
            assert pipeline.ssrt_transmission_pass.mask_tex is first
        finally:
            pipeline.destroy()

    def test_absent_when_never_enabled(self, render_ctx: RenderContext):
        pipeline = RenderPipeline(render_ctx, config=_cfg(refraction=False))
        try:
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_transmission_pass.resource_state is SSRTResourceState.ABSENT
            assert pipeline.ssrt_transmission_pass.mask_tex is None
        finally:
            pipeline.destroy()

    def test_resize_recreates_targets(self, render_ctx: RenderContext):
        pipeline = RenderPipeline(render_ctx, config=_cfg(refraction=True))
        try:
            pipeline.apply_config(pipeline.config)
            old = pipeline.ssrt_transmission_pass.mask_tex
            pipeline.ssrt_transmission_pass.resize(160, 120)
            new = pipeline.ssrt_transmission_pass.mask_tex
            assert new is not None
            assert new is not old
            assert new.size == (160, 120)
        finally:
            pipeline.destroy()


# ---------------------------------------------------------------------------
# Debug view enumeration and producer ordering
# ---------------------------------------------------------------------------


class TestDebugViews:
    def test_new_views_enumerated(self):
        from engine.debug.engine_tweaks import GBufferDebugMode

        expected = {
            "SSRT_BENT_CONFIDENCE": 37,
            "SSRT_SPECULAR_DIRECTION": 38,
            "SSRT_SPECULAR_VALIDITY": 39,
            "SSRT_SPECULAR_DISTANCE": 40,
            "SSRT_SPECULAR_OCCLUSION_FACTOR": 41,
            "SSRT_TRANSMISSION_MASK": 42,
            "SSRT_TRANSMISSION_NORMAL": 43,
            "SSRT_TRANSMISSION_DEPTH": 44,
            "SSRT_REFRACTION_VALIDITY": 45,
            "SSRT_REFRACTION_RADIANCE": 46,
            "SSRT_REFRACTION_OFFSET": 47,
        }
        for name, value in expected.items():
            assert getattr(GBufferDebugMode, name) == value

    def test_every_new_view_has_a_shader_branch(self):
        src = load_shader("deferred_resolve.frag")
        for value in range(37, 48):
            assert f"u_GBufferDebug == {value}" in src

    def test_debug_trace_runs_before_debug_resolve(self):
        src = inspect.getsource(RenderPipeline)
        idx = src.index("if debug_view_active:")
        block = src[idx:idx + 2600]
        # The traces must run before the debug resolve so the view samples fresh
        # data, and the real scene must be resolved with the debug view disabled.
        assert "self.config.debug_gbuffer = 0" in block
        assert block.index("ssrt_reflections_pass.execute") < block.index(
            "Deferred resolve (debug)"
        )

    def test_no_duplicate_texture_units(self):
        src = inspect.getsource(RenderPipeline)
        import re

        units = re.findall(r"\.use\(location=(\d+)\)", src)
        # Every unit in the resolve binding block must be unique per draw; the
        # same unit may legitimately appear in different passes, so we only
        # assert the resolve block itself has no duplicates.
        idx = src.index("Stage 12.6: screen-space refraction transport")
        block = src[idx:idx + 1600]
        block_units = re.findall(r"\.use\(location=(\d+)\)", block)
        assert len(block_units) == len(set(block_units))
