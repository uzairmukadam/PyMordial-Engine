"""Stage 12.3: specular occlusion.

Specular occlusion consumes a short-range specular visibility signal derived
from the SAME SSR trace. It must work with SSR enabled (sharing the trace) and
independently of GI/AO, and must never darken the frame when unavailable.
"""

from __future__ import annotations

import pytest

from engine.gfx.context import RenderContext
from engine.gfx.quality_presets import RenderConfig
from engine.gfx.ssrt_plan import (
    CONSUMER_SPECULAR_OCCLUSION,
    SSRTCapability,
    SSRTResourceState,
    resolve_ssrt_plan,
)


def _cfg(gi="OFF", ao="OFF", ssr=False, spec_occ=False) -> RenderConfig:
    cfg = RenderConfig()
    cfg.ssrt_gi_enabled = (gi == "SSRT-GI")
    cfg.ssrt_ao_enabled = (ao == "SSRT-AO")
    cfg.ssrt_reflections_enabled = ssr
    cfg.ssrt_specular_occlusion = spec_occ
    return cfg


def _pipeline(render_ctx, **kwargs):
    from engine.gfx.pipeline import RenderPipeline
    return RenderPipeline(render_ctx, config=_cfg(**kwargs))


class TestSpecularOcclusionRequirement:
    def test_off_requests_nothing(self):
        plan = resolve_ssrt_plan(_cfg())
        assert not plan.needs_specular_visibility
        assert not plan.specular_active

    def test_spec_occ_alone_requests_trace_and_visibility(self):
        plan = resolve_ssrt_plan(_cfg(spec_occ=True))
        assert plan.needs_specular_visibility
        assert plan.has(SSRTCapability.SPECULAR_TRACE)
        # It must not force full reflection composition.
        assert not plan.has(SSRTCapability.SPECULAR_RADIANCE)
        assert CONSUMER_SPECULAR_OCCLUSION in plan.consumers

    def test_spec_occ_with_ssr_shares_trace(self):
        plan = resolve_ssrt_plan(_cfg(ssr=True, spec_occ=True))
        assert plan.has(SSRTCapability.SPECULAR_TRACE)
        assert plan.has(SSRTCapability.SPECULAR_RADIANCE)
        assert plan.needs_specular_visibility
        # Exactly one specular trace capability, not two.
        assert plan.capabilities & SSRTCapability.SPECULAR_TRACE

    def test_spec_occ_does_not_require_gi_or_ao(self):
        plan = resolve_ssrt_plan(_cfg(spec_occ=True))
        assert not plan.diffuse_active
        assert not plan.needs_gi_bundle


class TestSpecularOcclusionLifecycle:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx

    def test_absent_when_unused(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, ssr=True)
        try:
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_reflections_pass.spec_vis_state is SSRTResourceState.ABSENT
            assert pipeline.ssrt_reflections_pass.spec_vis_tex is None
            assert "ssrt_specular_visibility_raw" not in pipeline._graph_context.resources
        finally:
            pipeline.destroy()

    def test_allocated_when_enabled(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, ssr=True, spec_occ=True)
        try:
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_reflections_pass.spec_vis_state is SSRTResourceState.ACTIVE
            assert pipeline.ssrt_reflections_pass.spec_vis_tex is not None
            # Stage 12 repair: RGBA16F carries R=visibility, G=distance,
            # B=validity, A=roughness.
            assert pipeline.ssrt_reflections_pass.spec_vis_tex.components == 4
            assert pipeline.ssrt_reflections_pass.spec_vis_filtered_tex is not None
            assert pipeline.ssrt_reflections_pass.spec_vis_filtered_tex.components == 4
        finally:
            pipeline.destroy()

    def test_dormant_and_reused(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, ssr=True, spec_occ=True)
        try:
            pipeline.apply_config(pipeline.config)
            first = pipeline.ssrt_reflections_pass.spec_vis_tex

            pipeline.config.ssrt_specular_occlusion = False
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_reflections_pass.spec_vis_state is SSRTResourceState.READY
            assert pipeline.ssrt_reflections_pass.spec_vis_tex is first

            pipeline.config.ssrt_specular_occlusion = True
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_reflections_pass.spec_vis_state is SSRTResourceState.ACTIVE
            assert pipeline.ssrt_reflections_pass.spec_vis_tex is first
        finally:
            pipeline.destroy()

    def test_resize_skips_absent(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, ssr=True)
        try:
            pipeline.apply_config(pipeline.config)
            pipeline.resize(640, 480)
            assert pipeline.ssrt_reflections_pass.spec_vis_tex is None
        finally:
            pipeline.destroy()

    def test_resize_reallocates_active(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, ssr=True, spec_occ=True)
        try:
            pipeline.apply_config(pipeline.config)
            pipeline.resize(640, 480)
            assert pipeline.ssrt_reflections_pass.spec_vis_tex.size == (
                pipeline.ssrt_reflections_pass.width, pipeline.ssrt_reflections_pass.height
            )
        finally:
            pipeline.destroy()


class TestSpecularOcclusionExecution:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx

    def _render(self, pipeline):
        from engine.core.ecs import EntityManager
        ecs = EntityManager(max_entities=5)
        ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
        pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)

    def test_publishes_visibility_when_enabled(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, ssr=True, spec_occ=True)
        try:
            pipeline.apply_config(pipeline.config)
            self._render(pipeline)
            assert "ssrt_specular_visibility_raw" in pipeline._graph_context.resources
        finally:
            pipeline.destroy()

    def test_no_visibility_when_disabled(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, ssr=True)
        try:
            pipeline.apply_config(pipeline.config)
            self._render(pipeline)
            assert "ssrt_specular_visibility_raw" not in pipeline._graph_context.resources
        finally:
            pipeline.destroy()

    def test_spec_occ_without_ssr_still_traces(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, spec_occ=True)
        try:
            pipeline.apply_config(pipeline.config)
            self._render(pipeline)
            assert pipeline.ssrt_reflections_pass.active_backend == "SSRT-Reflections"
            assert "ssrt_specular_visibility_raw" in pipeline._graph_context.resources
        finally:
            pipeline.destroy()

    def test_toggle_off_on_off(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, ssr=True, spec_occ=True)
        try:
            pipeline.apply_config(pipeline.config)
            first = pipeline.ssrt_reflections_pass.spec_vis_tex
            for enabled in (False, True, False, True):
                pipeline.config.ssrt_specular_occlusion = enabled
                pipeline.apply_config(pipeline.config)
                self._render(pipeline)
                expected = (
                    SSRTResourceState.ACTIVE if enabled else SSRTResourceState.READY
                )
                assert pipeline.ssrt_reflections_pass.spec_vis_state is expected
            assert pipeline.ssrt_reflections_pass.spec_vis_tex is first
        finally:
            pipeline.destroy()


class TestSpecularOcclusionFallback:
    def test_shader_defaults_to_open(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_reflections.frag")
        # Stage 12 repair: RGBA16F default is fully open with zero validity, so
        # a miss or early-out can never darken the frame.
        assert "out_SpecularVisibility = vec4(1.0, 0.0, 0.0, 0.0);" in src

    def test_resolve_uses_continuous_signal(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("deferred_resolve.frag")
        assert "u_SSRTSpecularOcclusion == 1" in src
        # The consumer must use the FILTERED, validity-weighted signal rather
        # than multiplying the raw sparse trace into the specular term.
        assert "u_SSRTSpecularVisibility" in src
        assert "u_SSRTSpecularOcclusionStrength" in src

    def test_debug_view_34_exists(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("deferred_resolve.frag")
        assert "u_GBufferDebug == 34" in src
        assert "u_SSRTSpecularVisibility" in src


class TestSpecularOcclusionIntrospection:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx

    def test_feature_state_reports_bundle(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, ssr=True, spec_occ=True)
        try:
            pipeline.apply_config(pipeline.config)
            state = pipeline.feature_state()["ssrt"]
            assert "SPECULAR_VISIBILITY" in state["active_capabilities"]
            assert state["specular_visibility_bundle"] == "ACTIVE"
        finally:
            pipeline.destroy()
