"""Stage 1 tests: shared SSRT shader foundation and AMRGI migration.

These verify the extraction contract without duplicating whole shader sources:

* the shared SSRT GLSL files exist and load through ``shader_utils``;
* AMRGI includes them and uses ``SSRT_TraceLinear`` instead of a local march;
* GI-specific logic (cosine hemisphere generation, direct-radiance sampling,
  range scheduling) remains in the AMRGI shader;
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


class TestAMRGIUsesSharedTracer:
    def test_amrgi_includes_ssrt_files(self):
        src = load_shader("amrgi_trace.comp")
        # The expanded source must contain the shared definitions.
        assert "SSRT_TraceLinear" in src
        assert "SSRT_Hash01" in src
        assert "SSRT_BuildBasis" in src

    def test_local_marchrange_removed(self):
        src = load_shader("amrgi_trace.comp")
        # The local traversal function definition must be gone (only the shared
        # SSRT_TraceLinear remains). A bare "MarchRange" identifier would mean a
        # leftover local definition or call.
        assert "Hit MarchRange(" not in src
        assert "MarchRange(origin" not in src

    def test_amrgi_calls_shared_tracer(self):
        src = load_shader("amrgi_trace.comp")
        assert "SSRT_TraceLinear(origin, rdir" in src


class TestGISpecificLogicRemainsInAMRGI:
    def test_cosine_hemisphere_stays_effect_specific(self):
        src = load_shader("amrgi_trace.comp")
        assert "vec3 CosineHemisphereRay(vec3 n, float u1, float u2)" in src
        # It must NOT be in the generic common layer.
        common = load_shader("shaders/common/ssrt/ssrt_common.glsl")
        assert "CosineHemisphereRay" not in common

    def test_direct_radiance_sampling_stays_in_amrgi(self):
        src = load_shader("amrgi_trace.comp")
        assert "texture(u_DirectRadiance, hit.uv)" in src

    def test_range_scheduling_stays_in_amrgi(self):
        src = load_shader("amrgi_trace.comp")
        assert "wantMid" in src and "wantFar" in src
        assert "u_MidRate" in src and "u_FarRate" in src


class TestSharedTracerCompiles:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx
        ctx.destroy()

    def test_amrgi_trace_compiles(self, render_ctx: RenderContext):
        prog = render_ctx.ctx.compute_shader(load_shader("amrgi_trace.comp"))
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
        for field in ("bool  hit;", "vec2  uv;", "float distance;",
                      "float confidence;", "int   stepsTaken;", "uint  flags;"):
            assert field in src

    def test_generic_flags_defined(self):
        src = load_shader("shaders/common/ssrt/ssrt_trace.glsl")
        for flag in ("SSRT_HIT_VALID", "SSRT_MISS_BACKGROUND", "SSRT_MISS_SCREEN_EDGE",
                     "SSRT_MISS_MAX_DISTANCE", "SSRT_REJECT_SELF", "SSRT_REJECT_BACKFACE",
                     "SSRT_REJECT_PLANE", "SSRT_REJECT_CONVEX", "SSRT_REJECT_ORIENTATION"):
            assert flag in src

    def test_trace_config_policies(self):
        src = load_shader("shaders/common/ssrt/ssrt_trace.glsl")
        assert "struct SSRT_TraceConfig" in src
        for flag in ("SSRT_TRACE_REJECT_SELF_ID", "SSRT_TRACE_REJECT_BACKFACE",
                     "SSRT_TRACE_REJECT_PLANE", "SSRT_TRACE_REJECT_CONVEX",
                     "SSRT_TRACE_REJECT_ORIENTATION", "SSRT_TRACE_REFINE_BOUNDED"):
            assert flag in src

    def test_steps_tracked(self):
        src = load_shader("shaders/common/ssrt/ssrt_trace.glsl")
        assert "h.stepsTaken = s + 1;" in src


class TestAMRGIRangeClassInCaller:
    def test_range_class_assigned_in_amrgi(self):
        src = load_shader("amrgi_trace.comp")
        # Range classification moved back to the AMRGI caller.
        assert "hitRange = 1" in src
        assert "hitRange = 2" in src
        assert "hitRange = 3" in src
        assert "rangeClass = hitRange;" in src

    def test_amrgi_config_reproduces_stage1_thickness(self):
        src = load_shader("amrgi_trace.comp")
        assert "traceCfg.thicknessStepScale  = 1.35;" in src
        assert "traceCfg.thicknessStepCap    = 1.5;" in src
        assert "traceCfg.thicknessDepthScale = 0.03;" in src
        assert "SSRT_TRACE_REJECT_SELF_ID | SSRT_TRACE_REJECT_BACKFACE" in src


class TestSSRUsesSharedTracer:
    def test_ssr_includes_shared_tracer(self):
        src = load_shader("ssr.frag")
        # load_shader expands includes, so the shared tracer body is inlined.
        assert "SSRT_TraceLinear(" in src
        assert "struct SSRT_TraceConfig" in src

    def test_ssr_local_march_removed(self):
        src = load_shader("ssr.frag")
        # The independent ray-march loop must be gone.
        assert "for (int s = 1; s <= steps; ++s)" not in src
        assert "adaptive_thickness" not in src
        assert "GetViewPos" not in src

    def test_ssr_retains_reflection_specific_behavior(self):
        src = load_shader("ssr.frag")
        assert "vec3 R = reflect(-view_dir, view_normal);" in src
        assert "texture(u_SceneColor, hit_uv).rgb" in src
        assert "u_SSR_MaxRoughness" in src
        assert "rough_fade" in src and "grazing_fade" in src

    def test_ssr_preserves_thickness_and_refinement(self):
        src = load_shader("ssr.frag")
        assert "traceCfg.thicknessStepScale   = 0.20;" in src
        assert "traceCfg.thicknessDepthScale  = 0.004;" in src
        assert "traceCfg.thicknessMin         = 0.03;" in src
        assert "traceCfg.thicknessMax         = 0.35;" in src
        assert "traceCfg.refineSteps          = 6;" in src
        assert "SSRT_TRACE_REFINE_BOUNDED" in src

    def test_ssr_orientation_policy_preserved(self):
        src = load_shader("ssr.frag")
        assert "traceCfg.planeThreshold       = 0.02;" in src
        assert "traceCfg.convexNormalDot      = 0.65;" in src
        assert "traceCfg.convexNearDist       = 2.5;" in src
        assert "traceCfg.convexPlaneDist      = 1.5;" in src
        assert "traceCfg.orientationThreshold = -0.05;" in src

    def test_ssr_binds_surface_id(self):
        src = load_shader("ssr.frag")
        assert "u_GBufferSurfaceID" in src


class TestSSRCompiles:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx
        ctx.destroy()

    def test_ssr_frag_compiles(self, render_ctx: RenderContext):
        vert = load_shader("fullscreen_quad.vert")
        prog = render_ctx.ctx.program(vertex_shader=vert, fragment_shader=load_shader("ssr.frag"))
        try:
            assert prog is not None
        finally:
            prog.release()


class TestStage3SharedVisibility:
    """Stage 3: shared local-diffuse visibility feeds SSRT AO without a second trace."""

    def test_amrgi_trace_accumulates_visibility(self):
        src = load_shader("amrgi_trace.comp")
        # Visibility is accumulated inside the diffuse trace from the same hit.
        assert "u_OutputVisibility" in src
        assert "visSum" in src and "visCount" in src
        assert "u_AORadius" in src
        # Only near-range hits contribute to AO.
        assert "hitRange == 1" in src

    def test_ssrt_ao_has_no_traversal(self):
        src = load_shader("ssrt_visibility_reconstruct.frag")
        # The reconstruct shader must NOT trace rays.
        assert "SSRT_TraceLinear" not in src
        assert "u_Visibility" in src

    def test_ao_pass_has_no_second_trace(self):
        import inspect
        from engine.gfx.passes import ao_pass as ao_mod
        src = inspect.getsource(ao_mod)
        assert "SSRT_TraceLinear" not in src
        assert "ssrt_diffuse_visibility_raw" in src
        assert "SSRT" in src

    def test_ssrt_ao_mode_accepted(self):
        from engine.gfx.quality_presets import RenderConfig
        cfg = RenderConfig()
        cfg.ao_mode = "SSRT"
        assert cfg.ao_mode == "SSRT"
        assert hasattr(cfg, "ssrt_ao_radius")

    def test_visibility_reconstruct_compiles(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        try:
            vert = load_shader("fullscreen_quad.vert")
            prog = ctx.ctx.program(
                vertex_shader=vert, fragment_shader=load_shader("ssrt_visibility_reconstruct.frag")
            )
            assert prog is not None
            prog.release()
        finally:
            ctx.destroy()


class TestStage31IndependentSSRTAO:
    """Stage 3.1: SSRT AO runs independently of AMRGI via a shared diffuse trace.

    The diffuse SSRT workload is a single trace with two independent output
    requests (radiance for AMRGI, visibility for SSRT AO). These tests verify the
    request plumbing, the removal of the AMRGI-only GTAO fallback, and that AO
    intensity reaches the SSRT path exactly once.
    """

    def test_trace_has_output_request_flags(self):
        src = load_shader("amrgi_trace.comp")
        assert "u_RadianceRequested" in src
        assert "u_VisibilityRequested" in src
        # Radiance accumulation is gated by the request flag.
        assert "wantRadiance" in src
        assert "wantVisibility" in src

    def test_pass_sets_request_flags(self):
        import inspect
        from engine.gfx.passes import amrgi_pass as amrgi_mod
        src = inspect.getsource(amrgi_mod)
        assert "u_RadianceRequested" in src
        assert "u_VisibilityRequested" in src
        assert 'radiance_requested = gi_mode == "AMRGI"' in src
        assert 'visibility_requested = ao_mode == "SSRT"' in src

    def test_visibility_only_does_not_advance_history(self):
        import inspect
        from engine.gfx.passes import amrgi_pass as amrgi_mod
        src = inspect.getsource(amrgi_mod)
        # Reconstruction (and thus history ping-pong) is gated on radiance.
        assert "if radiance_requested:" in src
        # Visibility-only path keeps history invalid.
        assert "Visibility-only" in src

    def test_pipeline_runs_trace_for_ssrt_ao_without_amrgi(self):
        import inspect
        from engine.gfx import pipeline as pipeline_mod
        src = inspect.getsource(pipeline_mod)
        assert 'self.config.gi_mode != "AMRGI"' in src
        assert '"SSRT"' in src

    def test_ao_pass_uses_ssrt_intensity(self):
        import inspect
        from engine.gfx.passes import ao_pass as ao_mod
        src = inspect.getsource(ao_mod)
        assert "_u_ssrt_intensity" in src
        # The AMRGI-disabled fallback must be gone; only a genuine
        # missing-resource safety fallback may remain.
        assert "AMRGI is not enabled" not in src
        assert "SSRT visibility unavailable; using GTAO" in src

    def test_reconstruct_applies_intensity_once(self):
        src = load_shader("ssrt_visibility_reconstruct.frag")
        assert "u_Intensity" in src
        assert "1.0 - u_Intensity * (1.0 - visibility)" in src

    def test_ssrt_ao_uses_visibility_not_gtao(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline

        pipeline = RenderPipeline(render_ctx)
        try:
            ecs = EntityManager()
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.7, 0.7, 0.7))
            ecs.create_entity(position=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0), color=(0.9, 0.2, 0.2))
            pipeline.config.gi_mode = "OFF"
            pipeline.config.ao_mode = "SSRT"
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 2.0, 5.0), time_elapsed=0.016)
            assert pipeline.ao_pass.active_backend == "SSRT"
            assert pipeline.ao_pass.fallback_reason is None
            # Visibility-only trace must not advance AMRGI temporal history.
            assert pipeline.amrgi_pass._first_frame is True
        finally:
            pipeline.destroy()

    def test_rmgi_and_ssgi_with_ssrt_ao(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline

        pipeline = RenderPipeline(render_ctx)
        try:
            ecs = EntityManager()
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.7, 0.7, 0.7))
            ecs.create_entity(position=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0), color=(0.9, 0.2, 0.2))
            for gi in ("RMGI", "SSGI"):
                pipeline.config.gi_mode = gi
                pipeline.config.ao_mode = "SSRT"
                pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 2.0, 5.0), time_elapsed=0.016)
                assert pipeline.ao_pass.active_backend == "SSRT", gi
                assert pipeline.ao_pass.fallback_reason is None, gi
        finally:
            pipeline.destroy()

    def test_amrgi_plus_ssrt_shares_one_trace(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline

        pipeline = RenderPipeline(render_ctx)
        try:
            ecs = EntityManager()
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.7, 0.7, 0.7))
            ecs.create_entity(position=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0), color=(0.9, 0.2, 0.2))
            pipeline.config.gi_mode = "AMRGI"
            pipeline.config.ao_mode = "SSRT"
            pipeline.config.amrgi_ray_count = 4
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 2.0, 5.0), time_elapsed=0.016)
            # One shared trace: the configured ray count is unchanged by AO.
            assert pipeline.amrgi_pass._u_trace["u_RayCount"].value == 4
            assert pipeline.amrgi_pass._u_trace["u_RadianceRequested"].value == 1
            assert pipeline.amrgi_pass._u_trace["u_VisibilityRequested"].value == 1
            assert pipeline.ao_pass.active_backend == "SSRT"
            # AMRGI history advances normally in the fused mode.
            assert pipeline.amrgi_pass._first_frame is False
        finally:
            pipeline.destroy()

    def test_ssrt_ao_does_not_increase_ray_count(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline

        pipeline = RenderPipeline(render_ctx)
        try:
            ecs = EntityManager()
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.7, 0.7, 0.7))
            pipeline.config.gi_mode = "OFF"
            pipeline.config.ao_mode = "SSRT"
            pipeline.config.amrgi_ray_count = 2
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 2.0, 5.0), time_elapsed=0.016)
            assert pipeline.amrgi_pass._u_trace["u_RayCount"].value == 2
            assert pipeline.amrgi_pass._u_trace["u_RadianceRequested"].value == 0
            assert pipeline.amrgi_pass._u_trace["u_VisibilityRequested"].value == 1
        finally:
            pipeline.destroy()

    def test_resolution_scale_changes_raw_target_dims(self, render_ctx: RenderContext):
        from engine.gfx.passes.amrgi_pass import AMRGIPass

        p = AMRGIPass(render_ctx.ctx, width=320, height=240, resolution_scale=0.5)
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
            prog = ctx.ctx.program(vertex_shader=vert, fragment_shader=load_shader("ssr_temporal.frag"))
            assert prog is not None
            prog.release()
        finally:
            ctx.destroy()

    def test_temporal_shader_uses_velocity_and_validation(self):
        src = load_shader("ssr_temporal.frag")
        assert "u_VelocityTexture" in src
        assert "hist_uv = v_UV - velocity" in src
        assert "u_HistoryValid" in src
        assert "u_GBufferSurfaceID" in src
        # Output contract preserved: RGB radiance + A confidence.
        assert "out_SSR = vec4" in src

    def test_pass_has_history_pingpong(self, render_ctx: RenderContext):
        from engine.gfx.passes.ssr_pass import SSRPass
        p = SSRPass(render_ctx.ctx, width=320, height=240)
        try:
            assert p.hist_a is not p.hist_b
            assert p._read_hist is not p._write_hist
            assert p._history_valid is False
        finally:
            p.destroy()

    def test_first_frame_does_not_use_history(self, render_ctx: RenderContext):
        from engine.gfx.passes.ssr_pass import SSRPass
        p = SSRPass(render_ctx.ctx, width=320, height=240)
        try:
            assert p._history_valid is False
        finally:
            p.destroy()

    def test_invalidate_history(self, render_ctx: RenderContext):
        from engine.gfx.passes.ssr_pass import SSRPass
        p = SSRPass(render_ctx.ctx, width=320, height=240)
        try:
            p._history_valid = True
            p.invalidate_history()
            assert p._history_valid is False
        finally:
            p.destroy()

    def test_resize_recreates_and_invalidates_history(self, render_ctx: RenderContext):
        from engine.gfx.passes.ssr_pass import SSRPass
        p = SSRPass(render_ctx.ctx, width=320, height=240)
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
        assert hasattr(cfg, "ssr_temporal_enabled")
        assert hasattr(cfg, "ssr_filter_mode")
        assert hasattr(cfg, "ssr_temporal_history_weight")

    def test_ssr_disabled_skips_temporal(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.ssr_enabled = False
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            # SSR disabled: history must never become valid.
            assert pipeline.ssr_pass._history_valid is False
        finally:
            pipeline.destroy()

    def test_temporal_runs_when_enabled(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.ssr_enabled = True
            pipeline.config.ssr_temporal_enabled = True
            pipeline.config.ssr_filter_mode = 1
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            assert pipeline.ssr_pass._history_valid is True
        finally:
            pipeline.destroy()

    def test_legacy_spatial_only_mode(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.ssr_enabled = True
            pipeline.config.ssr_temporal_enabled = False
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            # Legacy path: no temporal accumulation.
            assert pipeline.ssr_pass._history_valid is False
        finally:
            pipeline.destroy()


class TestStage7GIMotionHistory:
    """Stage 7: AMRGI motion-vector history rejection window."""

    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx
        ctx.destroy()

    def test_config_defaults(self):
        from engine.gfx.quality_presets import RenderConfig
        cfg = RenderConfig()
        assert cfg.amrgi_motion_reject_start == 2.0
        assert cfg.amrgi_motion_reject_end == 24.0
        # Baseline window must remain expressible for A/B comparison.
        assert cfg.amrgi_motion_reject_end > cfg.amrgi_motion_reject_start

    def test_shader_uses_configurable_window(self):
        src = load_shader("amrgi_reconstruct.comp")
        assert "u_MotionRejectStart" in src
        assert "u_MotionRejectEnd" in src
        assert "smoothstep(u_MotionRejectStart, u_MotionRejectEnd, motionPixels)" in src
        # The hardcoded pre-Stage-7 window must be gone.
        assert "smoothstep(1.0, 8.0, motionPixels)" not in src

    def test_pass_exposes_motion_uniforms(self, render_ctx: RenderContext):
        from engine.gfx.passes.amrgi_pass import AMRGIPass
        p = AMRGIPass(render_ctx.ctx, width=320, height=240)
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
            pipeline.config.gi_mode = "AMRGI"
            pipeline.config.amrgi_motion_reject_start = 1.0
            pipeline.config.amrgi_motion_reject_end = 8.0
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            assert pipeline.amrgi_pass._u_recon["u_MotionRejectStart"].value == pytest.approx(1.0)
            assert pipeline.amrgi_pass._u_recon["u_MotionRejectEnd"].value == pytest.approx(8.0)
        finally:
            pipeline.destroy()

    def test_end_clamped_above_start(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.gi_mode = "AMRGI"
            pipeline.config.amrgi_motion_reject_start = 10.0
            pipeline.config.amrgi_motion_reject_end = 2.0
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            start = pipeline.amrgi_pass._u_recon["u_MotionRejectStart"].value
            end = pipeline.amrgi_pass._u_recon["u_MotionRejectEnd"].value
            assert end > start
        finally:
            pipeline.destroy()

    def test_gi_disabled_does_not_run_reconstruct(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.gi_mode = "OFF"
            pipeline.config.ao_mode = "OFF"
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            # No GI reconstruction => history never advances.
            assert pipeline.amrgi_pass._first_frame is True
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
        assert cfg.amrgi_temporal_enabled is True
        assert cfg.amrgi_denoise_enabled is False

    def test_shader_has_temporal_uniform(self):
        src = load_shader("amrgi_reconstruct.comp")
        assert "u_TemporalEnabled" in src
        assert "u_TemporalEnabled != 0 && u_HistoryValid != 0" in src

    def test_denoise_shader_compiles(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        try:
            prog = ctx.ctx.compute_shader(load_shader("amrgi_denoise.comp"))
            assert prog is not None
            prog.release()
        finally:
            ctx.destroy()

    def test_denoise_shader_is_identity(self):
        src = load_shader("amrgi_denoise.comp")
        # Stage 8.2: NONE mode is the exact identity reference path.
        assert "u_NeighborMode == 0" in src
        assert "imageLoad(u_InputGI, pixel)" in src
        assert "imageStore(u_OutputGI, pixel, center)" in src
        assert "u_HistoryRadiance" not in src
        assert "u_MotionVectors" not in src

    def test_pass_owns_denoise_resources(self, render_ctx: RenderContext):
        from engine.gfx.passes.amrgi_pass import AMRGIPass
        p = AMRGIPass(render_ctx.ctx, width=320, height=240)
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
            pipeline.config.gi_mode = "AMRGI"
            pipeline.config.amrgi_temporal_enabled = False
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            assert pipeline.amrgi_pass._u_recon["u_TemporalEnabled"].value == 0
        finally:
            pipeline.destroy()

    def test_temporal_enabled_uniform_is_one(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.gi_mode = "AMRGI"
            pipeline.config.amrgi_temporal_enabled = True
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            assert pipeline.amrgi_pass._u_recon["u_TemporalEnabled"].value == 1
        finally:
            pipeline.destroy()

    def test_denoise_disabled_publishes_reconstructed(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.gi_mode = "AMRGI"
            pipeline.config.amrgi_denoise_enabled = False
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            published = pipeline._graph_context.resources.get("amrgi_texture")
            # Denoiser off: the published texture is the reconstruction output,
            # never the denoiser target.
            assert published is not pipeline.amrgi_pass.denoise_tex
        finally:
            pipeline.destroy()

    def test_denoise_enabled_publishes_denoise_output(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.gi_mode = "AMRGI"
            pipeline.config.amrgi_denoise_enabled = True
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            published = pipeline._graph_context.resources.get("amrgi_texture")
            assert published is pipeline.amrgi_pass.denoise_tex
        finally:
            pipeline.destroy()

    def test_resize_recreates_denoise_target(self, render_ctx: RenderContext):
        from engine.gfx.passes.amrgi_pass import AMRGIPass
        p = AMRGIPass(render_ctx.ctx, width=320, height=240)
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
            pipeline.config.gi_mode = "AMRGI"
            pipeline.config.amrgi_temporal_enabled = False
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            # Current-frame only: no history is consumed, so the shader must be
            # told history is invalid regardless of the ping-pong state.
            assert pipeline.amrgi_pass._u_recon["u_TemporalEnabled"].value == 0
        finally:
            pipeline.destroy()


class TestStage82ModularDenoiser:
    """Stage 8.2: one modular denoiser with selectable features."""

    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx
        ctx.destroy()

    # ---- configuration ----

    def test_config_defaults(self):
        from engine.gfx.quality_presets import RenderConfig
        cfg = RenderConfig()
        assert cfg.amrgi_denoise_neighbor_mode == 0
        assert cfg.amrgi_denoise_geometry is False
        assert cfg.amrgi_denoise_confidence is False
        assert cfg.amrgi_denoise_luminance is False
        assert cfg.amrgi_denoise_variance is False
        assert cfg.amrgi_denoise_iterations == 1
        assert cfg.amrgi_denoise_strength == 1.0
        assert cfg.amrgi_denoise_preset == "CUSTOM"
        # Production defaults unchanged.
        assert cfg.amrgi_temporal_enabled is True
        assert cfg.amrgi_denoise_enabled is False

    def test_feature_flags_independent(self):
        from engine.gfx.quality_presets import RenderConfig
        cfg = RenderConfig()
        cfg.amrgi_denoise_geometry = True
        assert cfg.amrgi_denoise_confidence is False
        assert cfg.amrgi_denoise_luminance is False
        assert cfg.amrgi_denoise_variance is False

    # ---- presets ----

    def test_preset_mappings(self):
        from engine.gfx.quality_presets import RenderConfig, apply_denoise_preset
        expected = {
            "A_SIMPLE": (1, False, False, False, False, 1),
            "B_WEIGHTED": (2, False, False, False, False, 1),
            "C_GEOMETRY": (2, True, False, False, False, 1),
            "D_CONFIDENCE": (2, True, True, False, False, 1),
            "E_LUMINANCE": (2, True, True, True, False, 1),
            "F_VARIANCE": (2, True, True, True, True, 1),
            "G_MULTISCALE": (2, True, True, True, True, 2),
        }
        for name, exp in expected.items():
            cfg = RenderConfig()
            apply_denoise_preset(cfg, name)
            got = (cfg.amrgi_denoise_neighbor_mode, cfg.amrgi_denoise_geometry,
                   cfg.amrgi_denoise_confidence, cfg.amrgi_denoise_luminance,
                   cfg.amrgi_denoise_variance, cfg.amrgi_denoise_iterations)
            assert got == exp, f"{name}: {got} != {exp}"
            assert cfg.amrgi_denoise_preset == name

    def test_custom_preset_is_noop(self):
        from engine.gfx.quality_presets import RenderConfig, apply_denoise_preset
        cfg = RenderConfig()
        cfg.amrgi_denoise_neighbor_mode = 2
        cfg.amrgi_denoise_geometry = True
        apply_denoise_preset(cfg, "CUSTOM")
        assert cfg.amrgi_denoise_neighbor_mode == 2
        assert cfg.amrgi_denoise_geometry is True

    def test_preset_does_not_touch_non_denoise_fields(self):
        from engine.gfx.quality_presets import RenderConfig, apply_denoise_preset
        cfg = RenderConfig()
        cfg.amrgi_ray_count = 7
        cfg.amrgi_resolution_scale = 0.75
        cfg.amrgi_temporal_enabled = False
        apply_denoise_preset(cfg, "G_MULTISCALE")
        assert cfg.amrgi_ray_count == 7
        assert cfg.amrgi_resolution_scale == 0.75
        assert cfg.amrgi_temporal_enabled is False

    # ---- shader ----

    def test_shader_compiles(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        try:
            prog = ctx.ctx.compute_shader(load_shader("amrgi_denoise.comp"))
            assert prog is not None
            prog.release()
        finally:
            ctx.destroy()

    def test_shader_has_no_temporal_inputs(self):
        src = load_shader("amrgi_denoise.comp")
        assert "u_HistoryRadiance" not in src
        assert "u_HistoryLength" not in src
        assert "u_MotionVectors" not in src
        assert "u_PrevView" not in src
        assert "u_PrevJitter" not in src

    def test_shader_feature_bitmask(self):
        src = load_shader("amrgi_denoise.comp")
        assert "DENOISE_GEOMETRY" in src
        assert "DENOISE_CONFIDENCE" in src
        assert "DENOISE_LUMINANCE" in src
        assert "DENOISE_VARIANCE" in src
        assert "u_DenoiseFeatures" in src

    def test_shader_neighbor_modes(self):
        src = load_shader("amrgi_denoise.comp")
        assert "u_NeighborMode == 0" in src
        assert "u_NeighborMode == 2" in src
        # Bounded 3x3 neighborhood only.
        assert "for (int y = -1; y <= 1; ++y)" in src
        assert "y <= 2" not in src

    def test_shader_preserves_alpha(self):
        src = load_shader("amrgi_denoise.comp")
        assert "vec4(result, center.a)" in src

    def test_shader_geometry_grouped(self):
        src = load_shader("amrgi_denoise.comp")
        # One grouped feature covering surface ID, depth and normal.
        assert "u_GBufferSurfaceID" in src
        assert "u_GBufferDepth" in src
        assert "u_GBufferNormalMetallic" in src
        assert "abs(sid - centerID) >= 0.25" in src

    def test_shader_variance_is_current_frame(self):
        src = load_shader("amrgi_denoise.comp")
        assert "meanL2 - meanL * meanL" in src
        # Variance modulates strength only.
        assert "strength = mix(" in src

    # ---- pass wiring ----

    def test_pass_owns_pingpong_targets(self, render_ctx: RenderContext):
        from engine.gfx.passes.amrgi_pass import AMRGIPass
        p = AMRGIPass(render_ctx.ctx, width=320, height=240)
        try:
            assert p.denoise_tex is not p.denoise_ping_tex
            assert p.denoise_tex.size == (320, 240)
            assert p.denoise_ping_tex.size == (320, 240)
            for name in ("u_NeighborMode", "u_DenoiseFeatures", "u_Step",
                         "u_ApplyStrength", "u_OriginalGI"):
                assert name in p._u_denoise
        finally:
            p.destroy()

    def test_iterations_clamped(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        for iters in (0, 1, 2, 3, 99):
            pipeline = RenderPipeline(render_ctx)
            try:
                pipeline.config.gi_mode = "AMRGI"
                pipeline.config.amrgi_denoise_enabled = True
                pipeline.config.amrgi_denoise_neighbor_mode = 2
                pipeline.config.amrgi_denoise_iterations = iters
                pipeline.apply_config(pipeline.config)
                ecs = EntityManager(max_entities=5)
                ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
                pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
                assert pipeline.amrgi_pass.denoise_tex is not None
            finally:
                pipeline.destroy()

    def test_strength_clamped(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        for strength in (-1.0, 0.0, 0.5, 1.0, 5.0):
            pipeline = RenderPipeline(render_ctx)
            try:
                pipeline.config.gi_mode = "AMRGI"
                pipeline.config.amrgi_denoise_enabled = True
                pipeline.config.amrgi_denoise_neighbor_mode = 2
                pipeline.config.amrgi_denoise_strength = strength
                pipeline.apply_config(pipeline.config)
                ecs = EntityManager(max_entities=5)
                ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
                pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
                v = pipeline.amrgi_pass._u_denoise["u_DenoiseStrength"].value
                assert 0.0 <= v <= 1.0
            finally:
                pipeline.destroy()

    def test_feature_bitmask_reaches_shader(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.gi_mode = "AMRGI"
            pipeline.config.amrgi_denoise_enabled = True
            pipeline.config.amrgi_denoise_neighbor_mode = 2
            pipeline.config.amrgi_denoise_geometry = True
            pipeline.config.amrgi_denoise_confidence = True
            pipeline.config.amrgi_denoise_luminance = False
            pipeline.config.amrgi_denoise_variance = False
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            # GEOMETRY (bit0) | CONFIDENCE (bit1) = 3
            assert pipeline.amrgi_pass._u_denoise["u_DenoiseFeatures"].value == 3
        finally:
            pipeline.destroy()

    def test_resize_recreates_pingpong(self, render_ctx: RenderContext):
        from engine.gfx.passes.amrgi_pass import AMRGIPass
        p = AMRGIPass(render_ctx.ctx, width=320, height=240)
        try:
            old_a, old_b = p.denoise_tex, p.denoise_ping_tex
            p.resize(400, 300)
            assert p.denoise_tex is not old_a
            assert p.denoise_ping_tex is not old_b
            assert p.denoise_ping_tex.size == (400, 300)
        finally:
            p.destroy()

    def test_denoise_disabled_preserves_stage81_behavior(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = RenderPipeline(render_ctx)
        try:
            pipeline.config.gi_mode = "AMRGI"
            pipeline.config.amrgi_denoise_enabled = False
            pipeline.config.amrgi_denoise_neighbor_mode = 2
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            published = pipeline._graph_context.resources.get("amrgi_texture")
            assert published is not pipeline.amrgi_pass.denoise_tex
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
        src = load_shader("amrgi_trace.comp")
        assert "u_OutputSupport" in src
        assert "float support = float(hits) / float(rayCount);" in src
        # Support must be evidence-based, never radiance-based.
        assert "support = dot(" not in src
        assert "support = length(" not in src

    def test_support_is_bounded(self):
        src = load_shader("amrgi_trace.comp")
        assert "clamp(support, 0.0, 1.0)" in src

    def test_support_zero_on_background(self):
        src = load_shader("amrgi_trace.comp")
        # Background early-out writes zero support.
        assert "imageStore(u_OutputSupport, pixel, vec4(0.0));" in src

    def test_support_requires_no_extra_traversal(self):
        src = load_shader("amrgi_trace.comp")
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
        from engine.gfx.passes.amrgi_pass import AMRGIPass
        p = AMRGIPass(render_ctx.ctx, width=320, height=240)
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
            pipeline.config.gi_mode = "AMRGI"
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            assert pipeline._graph_context.resources.get("amrgi_support_texture") is pipeline.amrgi_pass.support_tex
        finally:
            pipeline.destroy()

    def test_support_resize_recreates(self, render_ctx: RenderContext):
        from engine.gfx.passes.amrgi_pass import AMRGIPass
        p = AMRGIPass(render_ctx.ctx, width=320, height=240)
        try:
            old = p.support_tex
            p.resize(400, 300)
            assert p.support_tex is not old
            assert p.support_tex.size == (p.width, p.height)
        finally:
            p.destroy()

    def test_debug_view_32_exists(self):
        src = load_shader("deferred_resolve.frag")
        assert "u_AMRGISupportTexture" in src
        assert "u_GBufferDebug == 32" in src

    def test_no_support_aware_reconstruction_added(self):
        """Hypothesis rejected: the denoiser must NOT gain a support feature."""
        from engine.gfx.quality_presets import RenderConfig
        cfg = RenderConfig()
        assert not hasattr(cfg, "amrgi_denoise_support")
        src = load_shader("amrgi_denoise.comp")
        assert "DENOISE_SUPPORT" not in src
        assert "u_SupportTexture" not in src

    def test_presets_unchanged(self):
        from engine.gfx.quality_presets import DENOISE_PRESETS
        assert "H_SUPPORT" not in DENOISE_PRESETS
        assert set(DENOISE_PRESETS.keys()) == {
            "CUSTOM", "A_SIMPLE", "B_WEIGHTED", "C_GEOMETRY",
            "D_CONFIDENCE", "E_LUMINANCE", "F_VARIANCE", "G_MULTISCALE",
        }

    def test_temporal_path_untouched(self):
        src = load_shader("amrgi_reconstruct.comp")
        assert "u_TemporalEnabled" in src
        assert "u_HistoryRadiance" in src
