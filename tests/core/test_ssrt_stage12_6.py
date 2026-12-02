"""Stage 12.6: screen-space refraction.

Refraction is supplementary transport for transmissive materials. Forward+
remains responsible for transparent shading. The pass must be demand-driven and
must never stretch an invalid sample across the screen.
"""

from __future__ import annotations

import pytest

from engine.gfx.context import RenderContext
from engine.gfx.quality_presets import RenderConfig
from engine.gfx.ssrt_plan import (
    CONSUMER_REFRACTION,
    SSRTCapability,
    SSRTResourceState,
    resolve_ssrt_plan,
)


def _cfg(gi="OFF", ao="OFF", ssr=False, refraction=False) -> RenderConfig:
    cfg = RenderConfig()
    cfg.ssrt_gi_enabled = (gi == "SSRT-GI")
    cfg.ssrt_ao_enabled = (ao == "SSRT-AO")
    cfg.ssrt_reflections_enabled = ssr
    cfg.ssrt_refraction = refraction
    return cfg


def _pipeline(render_ctx, **kwargs):
    from engine.gfx.pipeline import RenderPipeline
    return RenderPipeline(render_ctx, config=_cfg(**kwargs))


class TestRefractionRequirement:
    def test_off_requests_nothing(self):
        plan = resolve_ssrt_plan(_cfg())
        assert not plan.refraction_active
        assert not plan.needs_refraction

    def test_refraction_requests_its_own_family(self):
        plan = resolve_ssrt_plan(_cfg(refraction=True))
        assert plan.refraction_active
        assert plan.has(SSRTCapability.REFRACTION_TRACE)
        assert plan.has(SSRTCapability.REFRACTION_RADIANCE)
        assert CONSUMER_REFRACTION in plan.consumers

    def test_refraction_independent_of_other_families(self):
        plan = resolve_ssrt_plan(_cfg(refraction=True))
        assert not plan.diffuse_active
        assert not plan.specular_active

    def test_refraction_coexists_with_all(self):
        plan = resolve_ssrt_plan(
            _cfg(gi="SSRT-GI", ao="SSRT-AO", ssr=True, refraction=True)
        )
        assert plan.diffuse_active
        assert plan.specular_active
        assert plan.refraction_active
        assert plan.family_states()["refraction"] is True


class TestRefractionLifecycle:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx

    def test_absent_when_unused(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, gi="SSRT-GI")
        try:
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_refraction_pass.resource_state is SSRTResourceState.ABSENT
            assert pipeline.ssrt_refraction_pass.refraction_tex is None
        finally:
            pipeline.destroy()

    def test_allocated_when_enabled(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, refraction=True)
        try:
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_refraction_pass.resource_state is SSRTResourceState.ACTIVE
            assert pipeline.ssrt_refraction_pass.refraction_tex is not None
            assert pipeline.ssrt_refraction_pass.refraction_tex.components == 4
        finally:
            pipeline.destroy()

    def test_dormant_and_reused(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, refraction=True)
        try:
            pipeline.apply_config(pipeline.config)
            first = pipeline.ssrt_refraction_pass.refraction_tex

            pipeline.config.ssrt_refraction = False
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_refraction_pass.resource_state is SSRTResourceState.READY
            assert pipeline.ssrt_refraction_pass.refraction_tex is first

            pipeline.config.ssrt_refraction = True
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_refraction_pass.resource_state is SSRTResourceState.ACTIVE
            assert pipeline.ssrt_refraction_pass.refraction_tex is first
        finally:
            pipeline.destroy()

    def test_resize_skips_absent(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, gi="SSRT-GI")
        try:
            pipeline.apply_config(pipeline.config)
            pipeline.resize(640, 480)
            assert pipeline.ssrt_refraction_pass.refraction_tex is None
        finally:
            pipeline.destroy()

    def test_resize_reallocates_active(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, refraction=True)
        try:
            pipeline.apply_config(pipeline.config)
            pipeline.resize(640, 480)
            assert pipeline.ssrt_refraction_pass.refraction_tex.size == (
                pipeline.ssrt_refraction_pass.width,
                pipeline.ssrt_refraction_pass.height,
            )
        finally:
            pipeline.destroy()


class TestRefractionExecution:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx

    def _render(self, pipeline):
        from engine.core.ecs import EntityManager
        ecs = EntityManager(max_entities=5)
        ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
        ecs.create_entity(position=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0), color=(0.8, 0.8, 0.8))
        pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)

    def test_publishes_texture_when_enabled(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, refraction=True)
        try:
            pipeline.apply_config(pipeline.config)
            self._render(pipeline)
            assert pipeline.ssrt_refraction_pass.active_backend == "REFRACTION"
            assert "ssrt_refraction_texture" in pipeline._graph_context.resources
        finally:
            pipeline.destroy()

    def test_no_work_when_disabled(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, gi="SSRT-GI")
        try:
            pipeline.apply_config(pipeline.config)
            self._render(pipeline)
            assert "ssrt_refraction_texture" not in pipeline._graph_context.resources
        finally:
            pipeline.destroy()

    def test_toggle_off_on_off(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, refraction=True)
        try:
            pipeline.apply_config(pipeline.config)
            first = pipeline.ssrt_refraction_pass.refraction_tex
            for enabled in (False, True, False, True):
                pipeline.config.ssrt_refraction = enabled
                pipeline.apply_config(pipeline.config)
                self._render(pipeline)
                expected = (
                    SSRTResourceState.ACTIVE if enabled else SSRTResourceState.READY
                )
                assert pipeline.ssrt_refraction_pass.resource_state is expected
            assert pipeline.ssrt_refraction_pass.refraction_tex is first
        finally:
            pipeline.destroy()


class TestRefractionFallback:
    def test_miss_leaves_zero_alpha(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_refraction.comp")
        # A miss writes zero (no stretched sample).
        assert "imageStore(u_OutputRefraction, pixel, vec4(0.0));" in src
        assert "Never stretch a miss" in src

    def test_neutral_clear_is_zero(self):
        from engine.gfx.passes.ssrt_refraction_pass import SSRTRefractionPass
        import inspect
        src = inspect.getsource(SSRTRefractionPass._create_target)
        assert "fbo.clear(0.0, 0.0, 0.0, 0.0)" in src

    def test_total_internal_reflection_handled(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_refraction.comp")
        # TIR at entry and exit both write zero (no undefined transmission).
        assert "dot(dir1, dir1) < 1e-6" in src
        assert "dot(dir2, dir2) < 1e-6" in src

    def test_physically_based_direction(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_refraction.comp")
        assert "refract(viewDir, normalView, 1.0 / ior)" in src


class TestRefractionOrientation:
    """Regression test: thick spherical refraction must produce lens inversion.

    The previous single-interface UV-displacement model could not invert the
    background image through a sphere. The entry+exit model bends the ray
    toward the normal on entry and away from it on exit, so a sufficiently
    strong spherical/thick object reverses the viewed background orientation.
    """

    def test_entry_and_exit_refraction_present(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_refraction.comp")
        # Entry refraction (air -> glass).
        assert "refract(viewDir, normalView, 1.0 / ior)" in src
        # Exit refraction (glass -> air).
        assert "refract(dir1, normalView, ior)" in src
        # Physical thickness propagation to the exit point.
        assert "exitPos = origin + dir1 * max(u_Thickness" in src
        # Exit-point screen projection.
        assert "exitClip = u_Projection * vec4(exitPos" in src

    def test_no_uv_displacement_only_model(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_refraction.comp")
        # The old model applied a bounded UV offset and sampled directly.
        assert "uvOffset = (refrUV - uv) * clamp(u_Thickness" not in src
        assert "testUV = clamp(uv + uvOffset" not in src


class TestRefractionClassification:
    def test_only_transmissive_pixels_trace(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_refraction.comp")
        # Stage 12.6 repair: classification now comes from the dedicated
        # transmission mask produced by the transmissive surface pass, not from
        # the opaque G-buffer material lookup.
        assert "u_TransmissionMask" in src
        assert "IsTransmissive" in src
        assert "u_TransmissionEnabled" in src

    def test_material_flag_exists(self):
        from engine.core.materials import MAT_FLAG_TRANSMISSIVE, encode_mat_flags
        assert MAT_FLAG_TRANSMISSIVE == 32
        flags = encode_mat_flags(has_texture=False, is_transmissive=True)
        assert int(flags) & MAT_FLAG_TRANSMISSIVE

    def test_transmissive_flag_off_by_default(self):
        from engine.core.materials import MAT_FLAG_TRANSMISSIVE, encode_mat_flags
        flags = encode_mat_flags(has_texture=False)
        assert not (int(flags) & MAT_FLAG_TRANSMISSIVE)


class TestForwardPlusPreserved:
    def test_water_pass_still_exists(self):
        from engine.gfx.pipeline import RenderPipeline
        import inspect
        src = inspect.getsource(RenderPipeline)
        assert "self.water_pass" in src
        assert "render_water" in src

    def test_particle_pass_still_exists(self):
        from engine.gfx.pipeline import RenderPipeline
        import inspect
        src = inspect.getsource(RenderPipeline)
        assert "self.particle_pass" in src

    def test_refraction_does_not_replace_forward(self):
        from engine.gfx.passes.ssrt_refraction_pass import SSRTRefractionPass
        import inspect
        src = inspect.getsource(SSRTRefractionPass)
        # The pass only publishes a texture; it never renders transparent geometry.
        assert "render_water" not in src
        assert "particle" not in src.lower()


class TestRefractionIntrospection:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx

    def test_feature_state_reports_refraction(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, refraction=True)
        try:
            pipeline.apply_config(pipeline.config)
            state = pipeline.feature_state()["ssrt"]
            assert state["refraction_active"] is True
            assert "REFRACTION_TRACE" in state["active_capabilities"]
            assert state["refraction_bundle"] == "ACTIVE"
        finally:
            pipeline.destroy()
