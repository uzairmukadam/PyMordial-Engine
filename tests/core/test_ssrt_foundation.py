"""Stage 1 tests: shared SSRT shader foundation and SSRTGI migration.

These verify the extraction contract without duplicating whole shader sources:

* the shared SSRT GLSL files exist and load through ``shader_utils``;
* SSRTGI includes them and uses ``SSRT_TraceLinear`` instead of a local march;
* GI-specific logic (cosine hemisphere generation, direct-radiance sampling,
  range scheduling) remains in the SSRTGI shader;
* the shared tracer compiles on a real GL context.
"""

from __future__ import annotations

import pytest

from engine.gfx.context import RenderContext
from engine.gfx.shader_utils import load_shader


@pytest.fixture(scope="module")
def render_ctx():
    ctx = RenderContext.create_headless(width=320, height=240)
    yield ctx
    ctx.destroy()


class TestSSRTFoundationExists:
    def test_ssrt_common_loads(self):
        src = load_shader("shaders/common/ssrt/ssrt_common.glsl")
        assert "SSRT_HashUint" in src
        assert "SSRT_Hash01" in src
        assert "SSRT_BuildBasis" in src
        assert "SSRT_InterleavedGradientNoise" in src

    def test_ssrt_trace_loads(self):
        src = load_shader("shaders/common/ssrt/ssrt_trace.glsl")
        assert "struct SSRT_Hit" in src
        assert "SSRT_TraceLinear" in src

    def test_ssrt_common_has_include_guard(self):
        src = load_shader("shaders/common/ssrt/ssrt_common.glsl")
        assert "#ifndef SSRT_COMMON_GLSL" in src
        assert "#endif" in src

    def test_ssrt_trace_has_include_guard(self):
        src = load_shader("shaders/common/ssrt/ssrt_trace.glsl")
        assert "#ifndef SSRT_TRACE_GLSL" in src
        assert "#endif" in src


class TestSSRTGIUsesSharedTracer:
    def test_ssrt_gi_includes_ssrt_files(self):
        src = load_shader("ssrt_diffuse_trace.comp")
        # The expanded source must contain the shared definitions.
        assert "SSRT_TraceLinear" in src
        assert "SSRT_Hash01" in src
        assert "SSRT_BuildBasis" in src

    def test_local_marchrange_removed(self):
        src = load_shader("ssrt_diffuse_trace.comp")
        # The local traversal function definition must be gone (only the shared
        # SSRT_TraceLinear remains). A bare "MarchRange" identifier would mean a
        # leftover local definition or call.
        assert "Hit MarchRange(" not in src
        assert "MarchRange(origin" not in src

    def test_ssrt_gi_calls_shared_tracer(self):
        src = load_shader("ssrt_diffuse_trace.comp")
        assert "SSRT_TraceLinear(origin, rdir" in src


class TestGISpecificLogicRemainsInSSRTGI:
    def test_cosine_hemisphere_stays_effect_specific(self):
        src = load_shader("ssrt_diffuse_trace.comp")
        assert "vec3 CosineHemisphereRay(vec3 n, float u1, float u2)" in src
        # It must NOT be in the generic common layer.
        common = load_shader("shaders/common/ssrt/ssrt_common.glsl")
        assert "CosineHemisphereRay" not in common

    def test_direct_radiance_sampling_stays_in_ssrtgi(self):
        src = load_shader("ssrt_diffuse_trace.comp")
        assert "texture(u_DirectRadiance, hit.uv)" in src

    def test_range_scheduling_stays_in_ssrtgi(self):
        src = load_shader("ssrt_diffuse_trace.comp")
        assert "wantMid" in src and "wantFar" in src
        assert "u_MidRate" in src and "u_FarRate" in src


class TestSharedTracerCompiles:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx
        ctx.destroy()

    def test_ssrt_gi_trace_compiles(self, render_ctx: RenderContext):
        prog = render_ctx.ctx.compute_shader(load_shader("ssrt_diffuse_trace.comp"))
        try:
            assert prog is not None
        finally:
            prog.release()


class TestGenericHitContract:
    """Stage 2: the shared hit result must be effect-agnostic."""

    def test_hit_has_no_range_class(self):
        src = load_shader("shaders/common/ssrt/ssrt_trace.glsl")
        assert "rangeClass" not in src

    def test_hit_generic_fields(self):
        src = load_shader("shaders/common/ssrt/ssrt_trace.glsl")
        # Stage 14: SSRT_Hit retains only the fields actual callers consume.
        start = src.index("struct SSRT_Hit {")
        end = src.index("};", start)
        hit_struct = src[start:end]
        for field in ("bool  hit;", "vec2  uv;", "float distance;"):
            assert field in hit_struct
        # Proven-dead fields were removed from the hit struct.
        for dead in ("confidence", "stepsTaken", "flags"):
            assert dead not in hit_struct

    def test_trace_config_policies(self):
        src = load_shader("shaders/common/ssrt/ssrt_trace.glsl")
        assert "struct SSRT_TraceConfig" in src
        for flag in ("SSRT_TRACE_REJECT_SELF_ID", "SSRT_TRACE_REJECT_BACKFACE",
                     "SSRT_TRACE_REJECT_PLANE", "SSRT_TRACE_REJECT_CONVEX",
                     "SSRT_TRACE_REJECT_ORIENTATION", "SSRT_TRACE_REFINE_BOUNDED"):
            assert flag in src

    def test_steps_tracked(self):
        src = load_shader("shaders/common/ssrt/ssrt_trace.glsl")
        # Stage 14: step count is no longer part of the canonical hit contract.
        assert "h.stepsTaken" not in src


class TestSSRTGIRangeClassInCaller:
    def test_range_class_assigned_in_ssrtgi(self):
        src = load_shader("ssrt_diffuse_trace.comp")
        # Range classification moved back to the SSRTGI caller.
        assert "hitRange = 1" in src
        assert "hitRange = 2" in src
        assert "hitRange = 3" in src
        assert "rangeClass = hitRange;" in src

    def test_ssrt_gi_config_reproduces_stage1_thickness(self):
        src = load_shader("ssrt_diffuse_trace.comp")
        assert "traceCfg.thicknessStepScale  = 1.35;" in src
        assert "traceCfg.thicknessStepCap    = 1.5;" in src
        assert "traceCfg.thicknessDepthScale = 0.03;" in src
        assert "SSRT_TRACE_REJECT_SELF_ID | SSRT_TRACE_REJECT_BACKFACE" in src


class TestSSRUsesSharedTracer:
    def test_ssr_includes_shared_tracer(self):
        src = load_shader("ssrt_reflections.frag")
        # load_shader expands includes, so the shared tracer body is inlined.
        assert "SSRT_TraceLinear(" in src
        assert "struct SSRT_TraceConfig" in src

    def test_ssr_local_march_removed(self):
        src = load_shader("ssrt_reflections.frag")
        # The independent ray-march loop must be gone.
        assert "for (int s = 1; s <= steps; ++s)" not in src
        assert "adaptive_thickness" not in src
        assert "GetViewPos" not in src

    def test_ssr_retains_reflection_specific_behavior(self):
        src = load_shader("ssrt_reflections.frag")
        assert "vec3 R = reflect(-view_dir, view_normal);" in src
        assert "texture(u_SceneColor, hit_uv).rgb" in src
        assert "u_SSR_MaxRoughness" in src
        assert "rough_fade" in src and "grazing_fade" in src

    def test_ssr_preserves_thickness_and_refinement(self):
        src = load_shader("ssrt_reflections.frag")
        assert "traceCfg.thicknessStepScale   = 0.20;" in src
        assert "traceCfg.thicknessDepthScale  = 0.004;" in src
        assert "traceCfg.thicknessMin         = 0.03;" in src
        assert "traceCfg.thicknessMax         = 0.35;" in src
        assert "traceCfg.refineSteps          = 6;" in src
        assert "SSRT_TRACE_REFINE_BOUNDED" in src

    def test_ssr_orientation_policy_preserved(self):
        src = load_shader("ssrt_reflections.frag")
        assert "traceCfg.planeThreshold       = 0.02;" in src
        assert "traceCfg.convexNormalDot      = 0.65;" in src
        assert "traceCfg.convexNearDist       = 2.5;" in src
        assert "traceCfg.convexPlaneDist      = 1.5;" in src
        assert "traceCfg.orientationThreshold = -0.05;" in src

    def test_ssr_binds_surface_id(self):
        src = load_shader("ssrt_reflections.frag")
        assert "u_GBufferSurfaceID" in src


class TestSSRCompiles:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx
        ctx.destroy()

    def test_ssr_frag_compiles(self, render_ctx: RenderContext):
        vert = load_shader("fullscreen_quad.vert")
        prog = render_ctx.ctx.program(vertex_shader=vert, fragment_shader=load_shader("ssrt_reflections.frag"))
        try:
            assert prog is not None
        finally:
            prog.release()


class TestStage3SharedVisibility:
    """Stage 3: shared local-diffuse visibility feeds SSRT AO without a second trace."""

    def test_ssrt_gi_trace_accumulates_visibility(self):
        src = load_shader("ssrt_diffuse_trace.comp")
        # Visibility is accumulated inside the diffuse trace from the same hit.
        assert "u_OutputVisibility" in src
        assert "visSum" in src and "visCount" in src
        assert "u_AORadius" in src
        # Only near-range hits contribute to AO.
        assert "hitRange == 1" in src

    def test_ssrt_ao_has_no_traversal(self):
        src = load_shader("ssrt_ao_reconstruct.frag")
        # The reconstruct shader must NOT trace rays.
        assert "SSRT_TraceLinear" not in src
        assert "u_Visibility" in src

    def test_ao_pass_has_no_second_trace(self):
        import inspect
        from engine.gfx.passes import ssrt_ao_pass as ao_mod
        src = inspect.getsource(ao_mod)
        assert "SSRT_TraceLinear" not in src
        assert "ssrt_diffuse_visibility_raw" in src
        assert "SSRT" in src

    def test_ssrt_ao_mode_accepted(self):
        from engine.gfx.quality_presets import RenderConfig
        cfg = RenderConfig()
        cfg.ssrt_ao_enabled = True
        assert cfg.ssrt_ao_enabled is True
        assert hasattr(cfg, "ssrt_ao_radius")

    def test_visibility_reconstruct_compiles(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        try:
            vert = load_shader("fullscreen_quad.vert")
            prog = ctx.ctx.program(
                vertex_shader=vert, fragment_shader=load_shader("ssrt_ao_reconstruct.frag")
            )
            assert prog is not None
            prog.release()
        finally:
            ctx.destroy()


class TestSSRTDiffuseTemporal:
    """Prompt 2.2: shared diffuse temporal stabilization; no AO spatial denoiser."""

    def test_no_spatial_ao_denoiser_shader(self):
        from engine.gfx.shader_utils import get_shader_path

        # The Prompt 2 spatial AO denoiser must be gone.
        assert not get_shader_path("ssrt_ao_denoise.frag").exists()

    def test_temporal_shader_exists_and_compiles(self):
        from engine.gfx.context import RenderContext
        from engine.gfx.shader_utils import load_shader

        src = load_shader("ssrt_diffuse_temporal.frag")
        # Scalar visibility stabilization: no radiance reconstruction, no GI inputs.
        assert "u_CurrentVisibility" in src
        assert "u_HistoryVisibility" in src
        assert "u_MotionVectors" in src
        assert "ssrt_gi" not in src.lower()

        ctx = RenderContext.create_headless(width=320, height=240)
        try:
            prog = ctx.ctx.program(
                vertex_shader=load_shader("fullscreen_quad.vert"),
                fragment_shader=src,
            )
            assert prog is not None
            prog.release()
        finally:
            ctx.destroy()

    def test_temporal_history_contract_is_rg16f(self):
        from engine.gfx.shader_utils import load_shader

        src = load_shader("ssrt_diffuse_temporal.frag")
        # RG16F: r = accumulated visibility, g = centre view depth.
        assert "history.g" in src
        assert "out_VisibilityDepth" in src
        assert "vec2(accumulated" in src or "vec2(clamp(accumulated" in src

    def test_temporal_clamps_to_valid_range(self):
        from engine.gfx.shader_utils import load_shader

        src = load_shader("ssrt_diffuse_temporal.frag")
        assert "clamp(accumulated, 0.0, 1.0)" in src

    def test_ao_pass_has_no_spatial_denoiser(self):
        import inspect

        from engine.gfx.passes.ssrt_ao_pass import SSRTAOPass

        src = inspect.getsource(SSRTAOPass)
        assert "ssrt_ao_denoise" not in src
        assert "filtered_visibility" not in src
        assert "ssrt_ao_visibility" not in src
        # It does own the shared diffuse temporal stage.
        assert "ssrt_diffuse_temporal.frag" in src

    def test_raw_visibility_remains_shared(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline

        pipeline = RenderPipeline(render_ctx)
        try:
            ecs = EntityManager()
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0))
            ecs.create_entity(position=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0))
            pipeline.config.ssrt_gi_enabled = False
            pipeline.config.ssrt_ao_enabled = True
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 2.0, 5.0), time_elapsed=0.016)
            assert "ssrt_diffuse_visibility_raw" in pipeline._graph_context.resources
        finally:
            pipeline.destroy()

    def test_temporal_visibility_distinct_from_raw(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline

        pipeline = RenderPipeline(render_ctx)
        try:
            ecs = EntityManager()
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0))
            ecs.create_entity(position=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0))
            pipeline.config.ssrt_gi_enabled = False
            pipeline.config.ssrt_ao_enabled = True
            pipeline.config.ssrt_diffuse_temporal_enabled = True
            pipeline.apply_config(pipeline.config)
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 2.0, 5.0), time_elapsed=0.016)
            assert "ssrt_diffuse_visibility" in pipeline._graph_context.resources
            assert (
                pipeline._graph_context.resources["ssrt_diffuse_visibility"]
                is not pipeline._graph_context.resources["ssrt_diffuse_visibility_raw"]
            )
        finally:
            pipeline.destroy()

    def test_history_valid_after_execution(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline

        pipeline = RenderPipeline(render_ctx)
        try:
            ecs = EntityManager()
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0))
            ecs.create_entity(position=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0))
            pipeline.config.ssrt_gi_enabled = False
            pipeline.config.ssrt_ao_enabled = True
            pipeline.config.ssrt_diffuse_temporal_enabled = True
            pipeline.apply_config(pipeline.config)
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 2.0, 5.0), time_elapsed=0.016)
            assert pipeline.ao_pass._history_valid is True
        finally:
            pipeline.destroy()

    def test_history_resets_when_temporal_disabled(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline

        pipeline = RenderPipeline(render_ctx)
        try:
            ecs = EntityManager()
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0))
            ecs.create_entity(position=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0))
            pipeline.config.ssrt_gi_enabled = False
            pipeline.config.ssrt_ao_enabled = True
            pipeline.config.ssrt_diffuse_temporal_enabled = True
            pipeline.apply_config(pipeline.config)
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 2.0, 5.0), time_elapsed=0.016)
            assert pipeline.ao_pass._history_valid is True

            pipeline.config.ssrt_diffuse_temporal_enabled = False
            pipeline.apply_config(pipeline.config)
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 2.0, 5.0), time_elapsed=0.032)
            assert pipeline.ao_pass._history_valid is False
            assert "ssrt_diffuse_visibility" not in pipeline._graph_context.resources
        finally:
            pipeline.destroy()

    def test_resize_reallocates_history(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline

        pipeline = RenderPipeline(render_ctx)
        try:
            ecs = EntityManager()
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0))
            ecs.create_entity(position=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0))
            pipeline.config.ssrt_gi_enabled = False
            pipeline.config.ssrt_ao_enabled = True
            pipeline.config.ssrt_diffuse_temporal_enabled = True
            pipeline.apply_config(pipeline.config)
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 2.0, 5.0), time_elapsed=0.016)
            assert pipeline.ao_pass._history_valid is True

            pipeline.resize(400, 300)
            assert pipeline.ao_pass.history_tex.size == (400, 300)
            assert pipeline.ao_pass._history_valid is False
        finally:
            pipeline.destroy()

    def test_ao_off_purges_temporal_publication(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline

        pipeline = RenderPipeline(render_ctx)
        try:
            ecs = EntityManager()
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0))
            ecs.create_entity(position=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0))
            pipeline.config.ssrt_gi_enabled = True
            pipeline.config.ssrt_ao_enabled = True
            pipeline.config.ssrt_diffuse_temporal_enabled = True
            pipeline.apply_config(pipeline.config)
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 2.0, 5.0), time_elapsed=0.016)
            assert "ssrt_diffuse_visibility" in pipeline._graph_context.resources

            pipeline.config.ssrt_ao_enabled = False
            pipeline.apply_config(pipeline.config)
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 2.0, 5.0), time_elapsed=0.032)
            assert "ssrt_diffuse_visibility" not in pipeline._graph_context.resources
        finally:
            pipeline.destroy()

    def test_ao_only_does_not_require_gi_reconstruction(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline

        pipeline = RenderPipeline(render_ctx)
        try:
            ecs = EntityManager()
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0))
            ecs.create_entity(position=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0))
            pipeline.config.ssrt_gi_enabled = False
            pipeline.config.ssrt_ao_enabled = True
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 2.0, 5.0), time_elapsed=0.016)
            assert pipeline.ao_pass.active_backend == "SSRT-AO"
            gi_tex = pipeline._graph_context.resources.get("ssrt_gi_texture")
            assert gi_tex is pipeline.ssrt_gi_pass.black_fallback
        finally:
            pipeline.destroy()

    def test_temporal_result_in_range_and_finite(self, render_ctx: RenderContext):
        import numpy as np

        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline

        pipeline = RenderPipeline(render_ctx)
        try:
            ecs = EntityManager()
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0))
            ecs.create_entity(position=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0))
            pipeline.config.ssrt_gi_enabled = False
            pipeline.config.ssrt_ao_enabled = True
            pipeline.config.ssrt_diffuse_temporal_enabled = True
            pipeline.apply_config(pipeline.config)
            for _ in range(4):
                pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 2.0, 5.0), time_elapsed=0.016)
            tex = pipeline._graph_context.resources["ssrt_diffuse_visibility"]
            arr = np.frombuffer(tex.read(), dtype=np.float16).astype(np.float32)[0::2]
            assert np.all(np.isfinite(arr))
            assert arr.min() >= 0.0 and arr.max() <= 1.0
        finally:
            pipeline.destroy()

    def test_gi_temporal_state_untouched_by_ao_temporal(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline

        pipeline = RenderPipeline(render_ctx)
        try:
            ecs = EntityManager()
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0))
            ecs.create_entity(position=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0))
            pipeline.config.ssrt_gi_enabled = True
            pipeline.config.ssrt_ao_enabled = True
            pipeline.config.ssrt_diffuse_temporal_enabled = True
            pipeline.config.ssrt_gi_ray_count = 4
            pipeline.apply_config(pipeline.config)
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 2.0, 5.0), time_elapsed=0.016)
            # GI still owns its own history and shares the one diffuse trace.
            assert pipeline.ssrt_gi_pass.history_tex is not None
            assert pipeline.ssrt_gi_pass._u_trace["u_RadianceRequested"].value == 1
            assert pipeline.ssrt_gi_pass._u_trace["u_VisibilityRequested"].value == 1
            assert pipeline.ssrt_gi_pass._u_trace["u_RayCount"].value == 4
        finally:
            pipeline.destroy()

class TestStage31IndependentSSRTAO:
    """Stage 3.1: SSRT AO runs independently of SSRTGI via a shared diffuse trace.

    The diffuse SSRT workload is a single trace with two independent output
    requests (radiance for SSRTGI, visibility for SSRT AO). These tests verify the
    request plumbing, the removal of the legacy horizon-based AO fallback, and that AO
    intensity reaches the SSRT path exactly once.
    """

    def test_trace_has_output_request_flags(self):
        src = load_shader("ssrt_diffuse_trace.comp")
        assert "u_RadianceRequested" in src
        assert "u_VisibilityRequested" in src
        # Radiance accumulation is gated by the request flag.
        assert "wantRadiance" in src
        assert "wantVisibility" in src

    def test_pass_sets_request_flags(self):
        import inspect
        from engine.gfx.passes import ssrt_gi_pass as ssrt_gi_mod
        src = inspect.getsource(ssrt_gi_mod)
        assert "u_RadianceRequested" in src
        assert "u_VisibilityRequested" in src
        # Stage 11: request flags come from the active SSRT plan, not config strings.
        assert "plan.has(SSRTCapability.DIFFUSE_RADIANCE)" in src
        assert "plan.has(SSRTCapability.DIFFUSE_VISIBILITY)" in src

    def test_visibility_only_does_not_advance_history(self):
        import inspect
        from engine.gfx.passes import ssrt_gi_pass as ssrt_gi_mod
        src = inspect.getsource(ssrt_gi_mod)
        # Reconstruction (and thus history ping-pong) is gated on radiance.
        assert "if radiance_requested and self.gi_state is not SSRTResourceState.ABSENT:" in src
        # Visibility-only path keeps history invalid.
        assert "Visibility-only" in src

    def test_pipeline_runs_trace_for_ssrt_ao_without_ssrtgi(self):
        import inspect
        from engine.gfx import pipeline as pipeline_mod
        src = inspect.getsource(pipeline_mod)
        assert "not ssrt_plan.has(SSRTCapability.DIFFUSE_RADIANCE)" in src
        assert "ssrt_plan.has(SSRTCapability.DIFFUSE_VISIBILITY)" in src

    def test_ao_pass_uses_ssrt_intensity(self):
        import inspect
        from engine.gfx.passes import ssrt_ao_pass as ao_mod
        src = inspect.getsource(ao_mod)
        assert "_u_rs_intensity" in src
        # The legacy fallback must be gone; only a genuine missing-resource
        # safety fallback may remain.
        assert "SSRTGI is not enabled" not in src
        assert "SSRT diffuse visibility unavailable" in src

    def test_reconstruct_applies_intensity_once(self):
        src = load_shader("ssrt_ao_reconstruct.frag")
        assert "u_Intensity" in src
        assert "1.0 - u_Intensity * (1.0 - visibility)" in src

    def test_ssrt_ao_uses_visibility_not_horizon_ao(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline

        pipeline = RenderPipeline(render_ctx)
        try:
            ecs = EntityManager()
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.7, 0.7, 0.7))
            ecs.create_entity(position=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0), color=(0.9, 0.2, 0.2))
            pipeline.config.ssrt_gi_enabled = False
            pipeline.config.ssrt_ao_enabled = True
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 2.0, 5.0), time_elapsed=0.016)
            assert pipeline.ao_pass.active_backend == "SSRT-AO"
            assert pipeline.ao_pass.fallback_reason is None
            # Visibility-only trace must not advance SSRTGI temporal history.
            assert pipeline.ssrt_gi_pass._first_frame is True
        finally:
            pipeline.destroy()

    def test_ssrt_ao_with_gi_disabled(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline

        pipeline = RenderPipeline(render_ctx)
        try:
            ecs = EntityManager()
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.7, 0.7, 0.7))
            ecs.create_entity(position=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0), color=(0.9, 0.2, 0.2))
            pipeline.config.ssrt_gi_enabled = False
            pipeline.config.ssrt_ao_enabled = True
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 2.0, 5.0), time_elapsed=0.016)
            assert pipeline.ao_pass.active_backend == "SSRT-AO"
            assert pipeline.ao_pass.fallback_reason is None
        finally:
            pipeline.destroy()

    def test_ssrt_gi_plus_ssrt_shares_one_trace(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline

        pipeline = RenderPipeline(render_ctx)
        try:
            ecs = EntityManager()
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.7, 0.7, 0.7))
            ecs.create_entity(position=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0), color=(0.9, 0.2, 0.2))
            pipeline.config.ssrt_gi_enabled = True
            pipeline.config.ssrt_ao_enabled = True
            pipeline.config.ssrt_gi_ray_count = 4
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 2.0, 5.0), time_elapsed=0.016)
            # One shared trace: the configured ray count is unchanged by AO.
            assert pipeline.ssrt_gi_pass._u_trace["u_RayCount"].value == 4
            assert pipeline.ssrt_gi_pass._u_trace["u_RadianceRequested"].value == 1
            assert pipeline.ssrt_gi_pass._u_trace["u_VisibilityRequested"].value == 1
            assert pipeline.ao_pass.active_backend == "SSRT-AO"
            # SSRTGI history advances normally in the fused mode.
            assert pipeline.ssrt_gi_pass._first_frame is False
        finally:
            pipeline.destroy()

    def test_ssrt_ao_does_not_increase_ray_count(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline

        pipeline = RenderPipeline(render_ctx)
        try:
            ecs = EntityManager()
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.7, 0.7, 0.7))
            pipeline.config.ssrt_gi_enabled = False
            pipeline.config.ssrt_ao_enabled = True
            pipeline.config.ssrt_gi_ray_count = 2
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 2.0, 5.0), time_elapsed=0.016)
            assert pipeline.ssrt_gi_pass._u_trace["u_RayCount"].value == 2
            assert pipeline.ssrt_gi_pass._u_trace["u_RadianceRequested"].value == 0
            assert pipeline.ssrt_gi_pass._u_trace["u_VisibilityRequested"].value == 1
        finally:
            pipeline.destroy()

    def test_resolution_scale_changes_raw_target_dims(self, render_ctx: RenderContext):
        from engine.gfx.passes.ssrt_gi_pass import SSRTGIPass

        p = SSRTGIPass(render_ctx.ctx, width=320, height=240, resolution_scale=0.5)
        try:
            assert p.raw_radiance_tex.size == (160, 120)
            assert p.visibility_tex.size == (160, 120)
            p.resize(320, 240, resolution_scale=1.0)
            assert p.raw_radiance_tex.size == (320, 240)
            assert p.visibility_tex.size == (320, 240)
        finally:
            p.destroy()


class TestSSRTemporalStabilization:
    """Stage 6: SSR temporal reprojection, history validation, and mode selection."""

    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx
        ctx.destroy()

    def test_temporal_shader_compiles(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        try:
            vert = load_shader("fullscreen_quad.vert")
            prog = ctx.ctx.program(vertex_shader=vert, fragment_shader=load_shader("ssrt_reflections_temporal.frag"))
            assert prog is not None
            prog.release()
        finally:
            ctx.destroy()

    def test_temporal_shader_uses_velocity_and_validation(self):
        src = load_shader("ssrt_reflections_temporal.frag")
        assert "u_VelocityTexture" in src
        assert "hist_uv = v_UV - velocity" in src
        assert "u_HistoryValid" in src
        assert "u_GBufferSurfaceID" in src
        # Output contract preserved: RGB radiance + A confidence.
        assert "out_SSR = vec4" in src

    def test_pass_has_history_pingpong(self, render_ctx: RenderContext):
        from engine.gfx.passes.ssrt_reflections_pass import SSRTReflectionsPass
        p = SSRTReflectionsPass(render_ctx.ctx, width=320, height=240)
        try:
            assert p.hist_a is not p.hist_b
            assert p._read_hist is not p._write_hist
            assert p._history_valid is False
        finally:
            p.destroy()

    def test_first_frame_does_not_use_history(self, render_ctx: RenderContext):
        from engine.gfx.passes.ssrt_reflections_pass import SSRTReflectionsPass
        p = SSRTReflectionsPass(render_ctx.ctx, width=320, height=240)
        try:
            assert p._history_valid is False
        finally:
            p.destroy()

    def test_invalidate_history(self, render_ctx: RenderContext):
        from engine.gfx.passes.ssrt_reflections_pass import SSRTReflectionsPass
        p = SSRTReflectionsPass(render_ctx.ctx, width=320, height=240)
        try:
            p._history_valid = True
            p.invalidate_history()
            assert p._history_valid is False
        finally:
            p.destroy()

    def test_resize_recreates_and_invalidates_history(self, render_ctx: RenderContext):
        from engine.gfx.passes.ssrt_reflections_pass import SSRTReflectionsPass
        p = SSRTReflectionsPass(render_ctx.ctx, width=320, height=240)
        try:
            p._history_valid = True
            old_a = p.hist_a
            p.resize(400, 300)
            assert p._history_valid is False
            assert p.hist_a is not old_a
            # History matches the SSR (scaled) resolution, not the window size.
            assert p.hist_a.size == (p.width, p.height)
        finally:
            p.destroy()

    def test_config_fields_exist(self):
        from engine.gfx.quality_presets import RenderConfig
        cfg = RenderConfig()
        assert hasattr(cfg, "ssrt_reflections_temporal_enabled")
        assert hasattr(cfg, "ssrt_reflections_filter_mode")
        assert hasattr(cfg, "ssrt_reflections_temporal_history_weight")

    def test_ssr_disabled_skips_temporal(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.ssrt_reflections_enabled = False
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            # SSR disabled: history must never become valid.
            assert pipeline.ssrt_reflections_pass._history_valid is False
        finally:
            pipeline.destroy()

    def test_temporal_runs_when_enabled(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.ssrt_reflections_enabled = True
            pipeline.config.ssrt_reflections_temporal_enabled = True
            pipeline.config.ssrt_reflections_filter_mode = 1
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            assert pipeline.ssrt_reflections_pass._history_valid is True
        finally:
            pipeline.destroy()

    def test_legacy_spatial_only_mode(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.ssrt_reflections_enabled = True
            pipeline.config.ssrt_reflections_temporal_enabled = False
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            # Legacy path: no temporal accumulation.
            assert pipeline.ssrt_reflections_pass._history_valid is False
        finally:
            pipeline.destroy()


class TestStage7GIMotionHistory:
    """Stage 7: SSRTGI motion-vector history rejection window."""

    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx
        ctx.destroy()

    def test_config_defaults(self):
        from engine.gfx.quality_presets import RenderConfig
        cfg = RenderConfig()
        assert cfg.ssrt_gi_motion_reject_start == 2.0
        assert cfg.ssrt_gi_motion_reject_end == 24.0
        # Baseline window must remain expressible for A/B comparison.
        assert cfg.ssrt_gi_motion_reject_end > cfg.ssrt_gi_motion_reject_start

    def test_shader_uses_configurable_window(self):
        src = load_shader("ssrt_gi_reconstruct.comp")
        assert "u_MotionRejectStart" in src
        assert "u_MotionRejectEnd" in src
        assert "smoothstep(u_MotionRejectStart, u_MotionRejectEnd, motionPixels)" in src
        # The hardcoded pre-Stage-7 window must be gone.
        assert "smoothstep(1.0, 8.0, motionPixels)" not in src

    def test_pass_exposes_motion_uniforms(self, render_ctx: RenderContext):
        from engine.gfx.passes.ssrt_gi_pass import SSRTGIPass
        p = SSRTGIPass(render_ctx.ctx, width=320, height=240)
        try:
            assert "u_MotionRejectStart" in p._u_recon
            assert "u_MotionRejectEnd" in p._u_recon
        finally:
            p.destroy()

    def test_baseline_window_still_available(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.ssrt_gi_enabled = True
            pipeline.config.ssrt_gi_motion_reject_start = 1.0
            pipeline.config.ssrt_gi_motion_reject_end = 8.0
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            assert pipeline.ssrt_gi_pass._u_recon["u_MotionRejectStart"].value == pytest.approx(1.0)
            assert pipeline.ssrt_gi_pass._u_recon["u_MotionRejectEnd"].value == pytest.approx(8.0)
        finally:
            pipeline.destroy()

    def test_end_clamped_above_start(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.ssrt_gi_enabled = True
            pipeline.config.ssrt_gi_motion_reject_start = 10.0
            pipeline.config.ssrt_gi_motion_reject_end = 2.0
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            start = pipeline.ssrt_gi_pass._u_recon["u_MotionRejectStart"].value
            end = pipeline.ssrt_gi_pass._u_recon["u_MotionRejectEnd"].value
            assert end > start
        finally:
            pipeline.destroy()

    def test_gi_disabled_does_not_run_reconstruct(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.ssrt_gi_enabled = False
            pipeline.config.ssrt_ao_enabled = False
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            # No GI reconstruction => history never advances.
            assert pipeline.ssrt_gi_pass._first_frame is True
        finally:
            pipeline.destroy()


class TestStage81TemporalToggleAndDenoiseHook:
    """Stage 8.1: temporal history toggle + identity denoiser hook."""

    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx
        ctx.destroy()

    def test_config_defaults(self):
        from engine.gfx.quality_presets import RenderConfig
        cfg = RenderConfig()
        assert cfg.ssrt_gi_temporal_enabled is True
        # Stage 9 replaced the boolean denoiser toggle with an iteration count.
        assert cfg.ssrt_gi_denoise_iterations == 1

    def test_shader_has_temporal_uniform(self):
        src = load_shader("ssrt_gi_reconstruct.comp")
        assert "u_TemporalEnabled" in src
        assert "u_TemporalEnabled != 0 && u_HistoryValid != 0" in src

    def test_denoise_shader_compiles(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        try:
            prog = ctx.ctx.compute_shader(load_shader("ssrt_gi_denoise.comp"))
            assert prog is not None
            prog.release()
        finally:
            ctx.destroy()

    def test_denoise_shader_is_production_weighted_geometry(self):
        src = load_shader("ssrt_gi_denoise.comp")
        # Stage 9: Weighted + Geometry is the only path; experimental branches gone.
        assert "u_NeighborMode" not in src
        assert "u_DenoiseFeatures" not in src
        assert "DENOISE_CONFIDENCE" not in src
        assert "DENOISE_LUMINANCE" not in src
        assert "DENOISE_VARIANCE" not in src
        assert "u_RawConfidence" not in src
        # Weighted kernel and geometry guidance remain.
        assert "float BaseWeight(int x, int y)" in src
        assert "u_GBufferSurfaceID" in src
        assert "u_GBufferDepth" in src
        assert "u_GBufferNormalMetallic" in src
        assert "u_HistoryRadiance" not in src
        assert "u_MotionVectors" not in src

    def test_pass_owns_denoise_resources(self, render_ctx: RenderContext):
        from engine.gfx.passes.ssrt_gi_pass import SSRTGIPass
        p = SSRTGIPass(render_ctx.ctx, width=320, height=240)
        try:
            assert p.denoise_prog is not None
            assert p.denoise_tex.size == (320, 240)
            assert "u_TemporalEnabled" in p._u_recon
        finally:
            p.destroy()

    def test_temporal_uniform_reaches_shader(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.ssrt_gi_enabled = True
            pipeline.config.ssrt_gi_temporal_enabled = False
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            assert pipeline.ssrt_gi_pass._u_recon["u_TemporalEnabled"].value == 0
        finally:
            pipeline.destroy()

    def test_temporal_enabled_uniform_is_one(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.ssrt_gi_enabled = True
            pipeline.config.ssrt_gi_temporal_enabled = True
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            assert pipeline.ssrt_gi_pass._u_recon["u_TemporalEnabled"].value == 1
        finally:
            pipeline.destroy()

    def test_denoise_disabled_publishes_reconstructed(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.ssrt_gi_enabled = True
            pipeline.config.ssrt_gi_denoise_iterations = 0
            pipeline.config.ssrt_gi_lone_reject_enabled = False
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            published = pipeline._graph_context.resources.get("ssrt_gi_texture")
            # Iteration 0 + no lone reject: raw reconstruction is published.
            assert published is not pipeline.ssrt_gi_pass.denoise_tex
            assert published is not pipeline.ssrt_gi_pass.lone_reject_tex
        finally:
            pipeline.destroy()

    def test_denoise_enabled_publishes_denoise_output(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.ssrt_gi_enabled = True
            pipeline.config.ssrt_gi_denoise_iterations = 2
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            published = pipeline._graph_context.resources.get("ssrt_gi_texture")
            assert published is pipeline.ssrt_gi_pass.denoise_tex
        finally:
            pipeline.destroy()

    def test_resize_recreates_denoise_target(self, render_ctx: RenderContext):
        from engine.gfx.passes.ssrt_gi_pass import SSRTGIPass
        p = SSRTGIPass(render_ctx.ctx, width=320, height=240)
        try:
            old = p.denoise_tex
            p.resize(400, 300)
            assert p.denoise_tex is not old
            assert p.denoise_tex.size == (400, 300)
        finally:
            p.destroy()

    def test_temporal_off_does_not_advance_history(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.ssrt_gi_enabled = True
            pipeline.config.ssrt_gi_temporal_enabled = False
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            # Current-frame only: no history is consumed, so the shader must be
            # told history is invalid regardless of the ping-pong state.
            assert pipeline.ssrt_gi_pass._u_recon["u_TemporalEnabled"].value == 0
        finally:
            pipeline.destroy()



class TestStage83SupportInstrumentation:
    """Stage 8.3: current-frame SSRT-GI sample support (diagnostic only).

    The dark-hole hypothesis was REJECTED, so no support-aware reconstruction
    was implemented. These tests cover the support instrumentation that proved
    the rejection and remains available for future diagnosis.
    """

    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx
        ctx.destroy()

    def test_trace_shader_emits_support(self):
        src = load_shader("ssrt_diffuse_trace.comp")
        assert "u_OutputSupport" in src
        assert "float support = float(hits) / float(rayCount);" in src
        # Support must be evidence-based, never radiance-based.
        assert "support = dot(" not in src
        assert "support = length(" not in src

    def test_support_is_bounded(self):
        src = load_shader("ssrt_diffuse_trace.comp")
        assert "clamp(support, 0.0, 1.0)" in src

    def test_support_zero_on_background(self):
        src = load_shader("ssrt_diffuse_trace.comp")
        # Background early-out writes zero support.
        assert "imageStore(u_OutputSupport, pixel, vec4(0.0));" in src

    def test_support_requires_no_extra_traversal(self):
        src = load_shader("ssrt_diffuse_trace.comp")
        # Support is derived from the existing `hits` counter, not a new trace.
        assert "hits += 1;" in src
        # Exactly three real traversal *calls* (near, mid, far). The shared
        # header also defines the function, so match call sites only.
        calls = [ln for ln in src.splitlines()
                 if "SSRT_TraceLinear(" in ln
                 and not ln.strip().startswith("//")
                 and "SSRT_Hit SSRT_TraceLinear" not in ln]
        assert len(calls) == 3

    def test_pass_owns_support_texture(self, render_ctx: RenderContext):
        from engine.gfx.passes.ssrt_gi_pass import SSRTGIPass
        p = SSRTGIPass(render_ctx.ctx, width=320, height=240)
        try:
            assert p.support_tex is not None
            # Trace resolution, single channel.
            assert p.support_tex.size == (p.width, p.height)
            assert p.support_tex.components == 1
        finally:
            p.destroy()

    def test_support_published_as_resource(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.ssrt_gi_enabled = True
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            assert pipeline._graph_context.resources.get("ssrt_gi_support_texture") is pipeline.ssrt_gi_pass.support_tex
        finally:
            pipeline.destroy()

    def test_support_resize_recreates(self, render_ctx: RenderContext):
        from engine.gfx.passes.ssrt_gi_pass import SSRTGIPass
        p = SSRTGIPass(render_ctx.ctx, width=320, height=240)
        try:
            old = p.support_tex
            p.resize(400, 300)
            assert p.support_tex is not old
            assert p.support_tex.size == (p.width, p.height)
        finally:
            p.destroy()

    def test_debug_view_32_exists(self):
        src = load_shader("deferred_resolve.frag")
        assert "u_SSRTGISupportTexture" in src
        assert "u_GBufferDebug == 32" in src

    def test_no_support_aware_reconstruction_added(self):
        """Hypothesis rejected: the denoiser must NOT gain a support feature."""
        from engine.gfx.quality_presets import RenderConfig
        cfg = RenderConfig()
        assert not hasattr(cfg, "ssrt_gi_denoise_support")
        src = load_shader("ssrt_gi_denoise.comp")
        assert "DENOISE_SUPPORT" not in src
        assert "u_SupportTexture" not in src

    def test_presets_retired(self):
        """Stage 9 retired the experimental preset machinery entirely."""
        import engine.gfx.quality_presets as qp
        assert not hasattr(qp, "DENOISE_PRESETS")
        assert not hasattr(qp, "apply_denoise_preset")

    def test_temporal_path_untouched(self):
        src = load_shader("ssrt_gi_reconstruct.comp")
        assert "u_TemporalEnabled" in src
        assert "u_HistoryRadiance" in src


class TestStage9ProductionDenoiser:
    """Stage 9: Weighted + Geometry is the production denoiser, 0-8 iterations."""

    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx
        ctx.destroy()

    def test_config_defaults(self):
        from engine.gfx.quality_presets import RenderConfig
        cfg = RenderConfig()
        assert cfg.ssrt_gi_denoise_iterations == 1
        assert cfg.ssrt_gi_denoise_strength == 1.0
        assert cfg.ssrt_gi_denoise_depth_strength == 1.0
        assert cfg.ssrt_gi_denoise_normal_strength == 16.0
        # Experimental fields are gone.
        for gone in ("ssrt_gi_denoise_enabled", "ssrt_gi_denoise_neighbor_mode",
                     "ssrt_gi_denoise_geometry", "ssrt_gi_denoise_confidence",
                     "ssrt_gi_denoise_luminance", "ssrt_gi_denoise_variance",
                     "ssrt_gi_denoise_preset", "ssrt_gi_denoise_confidence_floor",
                     "ssrt_gi_denoise_luminance_sigma", "ssrt_gi_denoise_variance_strength"):
            assert not hasattr(cfg, gone), gone

    def test_shader_compiles(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        try:
            prog = ctx.ctx.compute_shader(load_shader("ssrt_gi_denoise.comp"))
            assert prog is not None
            prog.release()
        finally:
            ctx.destroy()

    def test_shader_has_no_experimental_branches(self):
        src = load_shader("ssrt_gi_denoise.comp")
        for gone in ("u_NeighborMode", "u_DenoiseFeatures", "u_ConfidenceFloor",
                     "u_LuminanceSigma", "u_VarianceStrength", "u_RawConfidence",
                     "DENOISE_GEOMETRY", "DENOISE_CONFIDENCE",
                     "DENOISE_LUMINANCE", "DENOISE_VARIANCE"):
            assert gone not in src, gone

    def test_shader_keeps_weighted_kernel_and_geometry(self):
        src = load_shader("ssrt_gi_denoise.comp")
        assert "float BaseWeight(int x, int y)" in src
        assert "float wx = (x == 0) ? 2.0 : 1.0;" in src
        assert "abs(sid - centerID) >= 0.25" in src
        assert "nd < 0.5" in src
        assert "sBg != centerBg" in src

    def test_shader_preserves_alpha(self):
        src = load_shader("ssrt_gi_denoise.comp")
        assert "vec4(result, center.a)" in src

    def test_iterations_clamped_0_to_5(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        for iters, expected in ((-5, 0), (0, 0), (1, 1), (2, 2), (4, 4), (5, 5), (6, 5), (8, 5), (99, 5)):
            pipeline = RenderPipeline(render_ctx)
            try:
                pipeline.config.ssrt_gi_enabled = True
                pipeline.config.ssrt_gi_denoise_iterations = iters
                pipeline.apply_config(pipeline.config)
                # apply_config enforces the hard runtime bound.
                assert pipeline.config.ssrt_gi_denoise_iterations == expected, iters
                ecs = EntityManager(max_entities=5)
                ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
                pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
                assert pipeline.ssrt_gi_pass.denoise_tex is not None
            finally:
                pipeline.destroy()

    def test_max_step_is_16(self):
        """Iteration 5 -> step 16; no production path reaches step 32+."""
        import inspect
        from engine.gfx.passes.ssrt_gi_pass import SSRTGIPass
        src = inspect.getsource(SSRTGIPass._denoise)
        assert "step = float(1 << it)" in src
        # The only clamp on the iteration count must be 0..5.
        exec_src = inspect.getsource(SSRTGIPass.execute)
        assert "min(5, int(getattr(context.config, \"ssrt_gi_denoise_iterations\"" in exec_src
        assert "min(8, int(getattr(context.config, \"ssrt_gi_denoise_iterations\"" not in exec_src
        # 5 iterations -> steps 1,2,4,8,16 (max 16).
        assert max(1 << it for it in range(5)) == 16

    def test_debug_slider_range_ends_at_5(self):
        import inspect
        from engine.debug import debug_menu
        src = inspect.getsource(debug_menu)
        assert 'imgui.slider_int("Denoiser Iterations"' in src
        line = next(ln for ln in src.splitlines() if 'imgui.slider_int("Denoiser Iterations"' in ln)
        assert line.rstrip().endswith("0, 5)"), line

    def test_iteration_zero_skips_denoise(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.ssrt_gi_enabled = True
            pipeline.config.ssrt_gi_denoise_iterations = 0
            pipeline.config.ssrt_gi_lone_reject_enabled = False
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            published = pipeline._graph_context.resources.get("ssrt_gi_texture")
            assert published is not pipeline.ssrt_gi_pass.denoise_tex
        finally:
            pipeline.destroy()

    def test_step_widths_double(self):
        """Iteration N uses step 2^N (1, 2, 4, 8, ...)."""
        import inspect
        from engine.gfx.passes.ssrt_gi_pass import SSRTGIPass
        src = inspect.getsource(SSRTGIPass._denoise)
        assert "step = float(1 << it)" in src

    def test_pingpong_targets_owned(self, render_ctx: RenderContext):
        from engine.gfx.passes.ssrt_gi_pass import SSRTGIPass
        p = SSRTGIPass(render_ctx.ctx, width=320, height=240)
        try:
            assert p.denoise_tex is not p.denoise_ping_tex
            assert p.denoise_tex.size == (320, 240)
            assert p.denoise_ping_tex.size == (320, 240)
        finally:
            p.destroy()


class TestStage10LoneSampleRejection:
    """Stage 10: conservative geometry-aware lone-sample rejection."""

    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx
        ctx.destroy()

    def test_config_defaults(self):
        from engine.gfx.quality_presets import RenderConfig
        cfg = RenderConfig()
        assert cfg.ssrt_gi_lone_reject_enabled is True
        assert cfg.ssrt_gi_lone_reject_min_support == 2
        assert cfg.ssrt_gi_lone_reject_debug == 0

    def test_shader_compiles(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        try:
            prog = ctx.ctx.compute_shader(load_shader("ssrt_gi_lone_reject.comp"))
            assert prog is not None
            prog.release()
        finally:
            ctx.destroy()

    def test_shader_uses_geometry_not_radiance(self):
        src = load_shader("ssrt_gi_lone_reject.comp")
        # Geometry guidance present.
        assert "u_GBufferSurfaceID" in src
        assert "u_GBufferDepth" in src
        assert "u_GBufferNormalMetallic" in src
        assert "abs(sid - centerID) >= 0.25" in src
        assert "dot(centerN, sn), 0.0) < 0.5" in src
        # No radiance/luminance-based classification.
        assert "Luma(" not in src
        assert "u_RawConfidence" not in src

    def test_support_requires_valid_ssrt_sample(self):
        """Geometry alone is not support: the neighbour must hold a real sample."""
        src = load_shader("ssrt_gi_lone_reject.comp")
        assert "u_SupportTexture" in src
        assert "bool HasSSRTSample(vec2 uv)" in src
        assert "texture(u_SupportTexture, uv).r > 0.0" in src
        # The validity gate must be applied to neighbours before geometry.
        body = src[src.index("for (int y = -1; y <= 1; ++y)"):]
        assert body.index("HasSSRTSample(suv)") < body.index("abs(sid - centerID)")

    def test_only_valid_samples_are_candidates(self):
        """Empty/missing pixels must pass through untouched."""
        src = load_shader("ssrt_gi_lone_reject.comp")
        assert "!HasSSRTSample(uv)" in src
        # Early-out before any support counting.
        early = src[src.index("if (IsBackgroundDepth(centerRawDepth) || !HasSSRTSample(uv))"):]
        assert "imageStore(u_OutputGI, pixel, center);" in early.split("return;")[0]

    def test_shader_invalidates_instead_of_averaging(self):
        """Rejected samples are zeroed, never replaced with a neighbour mean."""
        src = load_shader("ssrt_gi_lone_reject.comp")
        assert "imageStore(u_OutputGI, pixel, vec4(0.0));" in src
        # No accumulation / averaging machinery at all.
        assert "accum" not in src
        assert "wsum" not in src
        assert "result = accum" not in src

    def test_shader_preserves_alpha_for_kept_samples(self):
        src = load_shader("ssrt_gi_lone_reject.comp")
        # Kept samples are written back verbatim (alpha = view depth).
        assert "imageStore(u_OutputGI, pixel, center);" in src

    def test_shader_has_no_temporal_inputs(self):
        src = load_shader("ssrt_gi_lone_reject.comp")
        assert "u_HistoryRadiance" not in src
        assert "u_MotionVectors" not in src
        assert "u_PrevView" not in src

    def test_pass_owns_lone_reject_resources(self, render_ctx: RenderContext):
        from engine.gfx.passes.ssrt_gi_pass import SSRTGIPass
        p = SSRTGIPass(render_ctx.ctx, width=320, height=240)
        try:
            assert p.lone_reject_prog is not None
            assert p.lone_reject_tex.size == (320, 240)
            assert "u_MinSupport" in p._u_lone
        finally:
            p.destroy()

    def test_lone_reject_runs_before_denoise(self):
        """Ordering contract: lone rejection precedes denoising in execute()."""
        import inspect
        from engine.gfx.passes.ssrt_gi_pass import SSRTGIPass
        src = inspect.getsource(SSRTGIPass.execute)
        assert src.index("_lone_reject(") < src.index("_denoise(")

    def test_lone_reject_publishes_when_denoise_off(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.ssrt_gi_enabled = True
            pipeline.config.ssrt_gi_denoise_iterations = 0
            pipeline.config.ssrt_gi_lone_reject_enabled = True
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            published = pipeline._graph_context.resources.get("ssrt_gi_texture")
            assert published is pipeline.ssrt_gi_pass.lone_reject_tex
        finally:
            pipeline.destroy()

    def test_lone_reject_disabled_publishes_raw(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.ssrt_gi_enabled = True
            pipeline.config.ssrt_gi_denoise_iterations = 0
            pipeline.config.ssrt_gi_lone_reject_enabled = False
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            published = pipeline._graph_context.resources.get("ssrt_gi_texture")
            assert published is not pipeline.ssrt_gi_pass.lone_reject_tex
        finally:
            pipeline.destroy()

    def test_resize_recreates_lone_reject_target(self, render_ctx: RenderContext):
        from engine.gfx.passes.ssrt_gi_pass import SSRTGIPass
        p = SSRTGIPass(render_ctx.ctx, width=320, height=240)
        try:
            old = p.lone_reject_tex
            p.resize(400, 300)
            assert p.lone_reject_tex is not old
            assert p.lone_reject_tex.size == (400, 300)
        finally:
            p.destroy()

    def test_support_texture_bound_to_lone_reject(self):
        """The validity source must be bound for the pass to work."""
        import inspect
        from engine.gfx.passes.ssrt_gi_pass import SSRTGIPass
        src = inspect.getsource(SSRTGIPass._lone_reject)
        assert "self.support_tex.use(location=5)" in src

    def test_functional_removal_is_monotonic(self):
        """Higher min_support must invalidate at least as many samples.

        This is the end-to-end proof that support is counted from real SSRT
        samples: if geometry-only neighbours counted, raising the threshold
        would have almost no effect (every neighbour on a flat wall matches).
        """
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        import numpy as np

        def invalidated(min_support):
            ctx = RenderContext.create_headless(width=320, height=240)
            pipeline = RenderPipeline(ctx)
            try:
                pipeline.config.ssrt_gi_enabled = True
                pipeline.config.ssrt_gi_denoise_iterations = 0
                pipeline.config.ssrt_gi_lone_reject_enabled = True
                pipeline.config.ssrt_gi_lone_reject_min_support = min_support
                pipeline.apply_config(pipeline.config)
                ecs = EntityManager(max_entities=12)
                # A floor plus several occluders at different depths so the
                # trace produces a mix of hits and misses (a single flat plane
                # would give every pixel full support and hide the gate).
                ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
                ecs.create_entity(position=(0.0, 1.0, -4.0), scale=(8.0, 4.0, 0.2), color=(0.6, 0.6, 0.6))
                ecs.create_entity(position=(-2.0, 0.0, -1.0), scale=(0.4, 2.0, 0.4), color=(0.8, 0.2, 0.2))
                ecs.create_entity(position=(1.5, 0.2, -2.0), scale=(0.3, 1.2, 0.3), color=(0.2, 0.8, 0.2))
                ecs.create_entity(position=(0.5, 0.5, -3.0), scale=(1.5, 0.3, 1.5), color=(0.9, 0.9, 0.9))
                for _ in range(3):
                    pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 1.5, 4.0), time_elapsed=0.1)
                tex = pipeline._graph_context.resources.get("ssrt_gi_texture")
                w, h = tex.size
                img = np.frombuffer(tex.read(), dtype=np.float16).astype(np.float32).reshape(h, w, 4)
                return int(((img[..., 3] <= 0) & (img[..., :3].max(axis=2) <= 0)).sum())
            finally:
                pipeline.destroy()

        counts = [invalidated(m) for m in (1, 2, 4, 8)]
        assert counts == sorted(counts), f"not monotonic: {counts}"
        # A real validity gate must remove strictly more as the bar rises.
        assert counts[-1] > counts[0], f"no effect from threshold: {counts}"
