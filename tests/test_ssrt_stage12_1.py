"""Stage 12.1: bent/open direction transport.

Proves the new DIFFUSE_DIRECTION capability is demand-driven: ordinary GI and
ordinary SSRT AO never allocate it, and enabling a consumer allocates it without
introducing any extra diffuse ray workload.
"""

from __future__ import annotations

import inspect

import pytest

from engine.gfx.context import RenderContext
from engine.gfx.quality_presets import RenderConfig
from engine.gfx.ssrt_plan import SSRTCapability, SSRTResourceState, resolve_ssrt_plan


def _cfg(gi="OFF", ao="OFF", ssr=False, directional=False) -> RenderConfig:
    cfg = RenderConfig()
    cfg.ssrt_gi_enabled = (gi == "SSRT-GI")
    cfg.ssrt_ao_enabled = (ao == "SSRT-AO")
    cfg.ssrt_reflections_enabled = ssr
    cfg.ssrt_ao_directional = directional
    return cfg


def _pipeline(render_ctx, **kwargs):
    from engine.gfx.pipeline import RenderPipeline
    return RenderPipeline(render_ctx, config=_cfg(**kwargs))


class TestDirectionRequirementResolution:
    def test_gi_only_does_not_request_direction(self):
        plan = resolve_ssrt_plan(_cfg(gi="SSRT-GI"))
        assert not plan.has(SSRTCapability.DIFFUSE_DIRECTION)
        assert not plan.needs_direction

    def test_ao_only_does_not_request_direction(self):
        plan = resolve_ssrt_plan(_cfg(ao="SSRT-AO"))
        assert not plan.has(SSRTCapability.DIFFUSE_DIRECTION)
        assert not plan.needs_direction

    def test_gi_plus_ao_does_not_request_direction(self):
        plan = resolve_ssrt_plan(_cfg(gi="SSRT-GI", ao="SSRT-AO"))
        assert not plan.needs_direction

    def test_directional_ao_requests_direction(self):
        plan = resolve_ssrt_plan(_cfg(ao="SSRT-AO", directional=True))
        assert plan.has(SSRTCapability.DIFFUSE_DIRECTION)
        assert plan.needs_direction
        # Direction implies the shared trace, never a second one.
        assert plan.has(SSRTCapability.DIFFUSE_TRACE)

    def test_directional_flag_without_ssrt_ao_requests_direction(self):
        # Stage 12 repair: directional AO is an independent consumer. It must
        # request the shared diffuse trace + bent direction even when SSRT-AO is
        # disabled, otherwise the toggle has no effect at all.
        plan = resolve_ssrt_plan(_cfg(ao="OFF", directional=True))
        assert plan.needs_direction
        assert plan.has(SSRTCapability.DIFFUSE_TRACE)
        assert "DIRECTIONAL_AO" in plan.consumers

    def test_direction_does_not_imply_radiance(self):
        plan = resolve_ssrt_plan(_cfg(ao="SSRT-AO", directional=True))
        assert not plan.has(SSRTCapability.DIFFUSE_RADIANCE)
        assert not plan.needs_gi_bundle


class TestDirectionResourceLifecycle:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx

    def test_absent_when_unused(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, gi="SSRT-GI", ao="SSRT-AO")
        try:
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_gi_pass.direction_state is SSRTResourceState.ABSENT
            assert pipeline.ssrt_gi_pass.direction_tex is None
            assert "ssrt_diffuse_direction_raw" not in pipeline._graph_context.resources
        finally:
            pipeline.destroy()

    def test_allocated_when_consumer_enabled(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, ao="SSRT-AO", directional=True)
        try:
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_gi_pass.direction_state is SSRTResourceState.ACTIVE
            assert pipeline.ssrt_gi_pass.direction_tex is not None
            assert pipeline.ssrt_gi_pass.direction_tex.size == (
                pipeline.ssrt_gi_pass.width, pipeline.ssrt_gi_pass.height
            )
        finally:
            pipeline.destroy()

    def test_dormant_after_disable_and_reused(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, ao="SSRT-AO", directional=True)
        try:
            pipeline.apply_config(pipeline.config)
            first = pipeline.ssrt_gi_pass.direction_tex

            pipeline.config.ssrt_ao_directional = False
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_gi_pass.direction_state is SSRTResourceState.READY
            assert pipeline.ssrt_gi_pass.direction_tex is first

            pipeline.config.ssrt_ao_directional = True
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_gi_pass.direction_state is SSRTResourceState.ACTIVE
            assert pipeline.ssrt_gi_pass.direction_tex is first
        finally:
            pipeline.destroy()

    def test_resize_skips_absent_direction(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, gi="SSRT-GI")
        try:
            pipeline.apply_config(pipeline.config)
            pipeline.resize(640, 480)
            assert pipeline.ssrt_gi_pass.direction_tex is None
        finally:
            pipeline.destroy()

    def test_resize_reallocates_active_direction(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, ao="SSRT-AO", directional=True)
        try:
            pipeline.apply_config(pipeline.config)
            pipeline.resize(640, 480)
            assert pipeline.ssrt_gi_pass.direction_tex.size == (
                pipeline.ssrt_gi_pass.width, pipeline.ssrt_gi_pass.height
            )
        finally:
            pipeline.destroy()


class TestDirectionNoExtraRays:
    def test_shader_derives_direction_from_same_loop(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_diffuse_trace.comp")
        # The direction accumulation lives inside the existing ray loop.
        loop_start = src.index("for (int r = 0; r < rayCount; ++r)")
        dir_accum = src.index("dirSum += rdir * openW;")
        loop_end = src.index("// Normalize by the launched ray count")
        assert loop_start < dir_accum < loop_end
        # No second traversal entry point was added: still exactly three
        # range-continuation calls (near -> mid -> far).
        assert src.count("hit = SSRT_TraceLinear(") == 3

    def test_direction_gated_by_request_flag(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_diffuse_trace.comp")
        assert "u_DirectionRequested" in src
        assert "if (wantDirection)" in src

    def test_neutral_fallback_is_geometric_normal(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_diffuse_trace.comp")
        assert "vec3 bentDir = normalView;" in src
        assert "if (dot(bentDir, normalView) < 0.0) bentDir = normalView;" in src

    def test_octahedral_encoding_used(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_diffuse_trace.comp")
        assert "OctahedralEncode(bentDir)" in src


class TestDirectionDebugView:
    def test_debug_view_33_exists(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("deferred_resolve.frag")
        assert "u_GBufferDebug == 33" in src
        assert "u_SSRTDirectionTexture" in src
        assert "OctahedralDecode(d.rg)" in src

    def test_pipeline_binds_direction_texture(self):
        from engine.gfx.pipeline import RenderPipeline
        src = inspect.getsource(RenderPipeline._run_deferred_resolve)
        assert "ssrt_diffuse_direction_raw" in src
        assert "location=24" in src


class TestExistingVisualsUnchanged:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx

    def test_gi_only_renders_without_direction(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        pipeline = _pipeline(render_ctx, gi="SSRT-GI")
        try:
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            assert pipeline.ssrt_gi_pass.active_backend == "ADAPTIVE"
            assert pipeline.ssrt_gi_pass.direction_tex is None
        finally:
            pipeline.destroy()

    def test_directional_ao_renders_and_publishes_direction(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        pipeline = _pipeline(render_ctx, ao="SSRT-AO", directional=True)
        try:
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            assert pipeline.ao_pass.active_backend == "SSRT-AO"
            assert "ssrt_diffuse_direction_raw" in pipeline._graph_context.resources
        finally:
            pipeline.destroy()
