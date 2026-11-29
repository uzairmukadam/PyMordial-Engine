"""Stage 12.5: directed transport + contact shadows.

Contact shadows are the first real consumer of the directed SSRT transport
family. Rays are directed toward the sun, not sampled from a hemisphere. The
family must be inert unless contact shadows are enabled, and a miss must never
darken the frame.
"""

from __future__ import annotations

import pytest

from engine.gfx.context import RenderContext
from engine.gfx.quality_presets import RenderConfig
from engine.gfx.ssrt_plan import (
    CONSUMER_CONTACT_SHADOWS,
    SSRTCapability,
    SSRTResourceState,
    resolve_ssrt_plan,
)


def _cfg(gi="OFF", ao="OFF", ssr=False, contact=False) -> RenderConfig:
    cfg = RenderConfig()
    cfg.gi_mode = gi
    cfg.ao_mode = ao
    cfg.ssr_enabled = ssr
    cfg.ssrt_contact_shadows = contact
    return cfg


def _pipeline(render_ctx, **kwargs):
    from engine.gfx.pipeline import RenderPipeline
    return RenderPipeline(render_ctx, config=_cfg(**kwargs))


class TestDirectedRequirement:
    def test_off_requests_nothing(self):
        plan = resolve_ssrt_plan(_cfg())
        assert not plan.directed_active
        assert not plan.needs_directed

    def test_contact_shadows_activate_directed_family(self):
        plan = resolve_ssrt_plan(_cfg(contact=True))
        assert plan.directed_active
        assert plan.needs_directed
        assert plan.has(SSRTCapability.DIRECTED_TRACE)
        assert plan.has(SSRTCapability.DIRECTED_VISIBILITY)
        assert CONSUMER_CONTACT_SHADOWS in plan.consumers

    def test_directed_is_independent_of_diffuse_and_specular(self):
        plan = resolve_ssrt_plan(_cfg(contact=True))
        assert not plan.diffuse_active
        assert not plan.specular_active

    def test_directed_coexists_with_all_families(self):
        plan = resolve_ssrt_plan(_cfg(gi="AMRGI", ao="SSRT", ssr=True, contact=True))
        assert plan.diffuse_active
        assert plan.specular_active
        assert plan.directed_active
        assert plan.family_states()["directed"] is True


class TestDirectedLifecycle:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx

    def test_absent_when_unused(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, gi="AMRGI")
        try:
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_contact_shadow_pass.resource_state is SSRTResourceState.ABSENT
            assert pipeline.ssrt_contact_shadow_pass.visibility_tex is None
        finally:
            pipeline.destroy()

    def test_allocated_when_enabled(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, contact=True)
        try:
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_contact_shadow_pass.resource_state is SSRTResourceState.ACTIVE
            assert pipeline.ssrt_contact_shadow_pass.visibility_tex is not None
            assert pipeline.ssrt_contact_shadow_pass.visibility_tex.components == 1
        finally:
            pipeline.destroy()

    def test_dormant_and_reused(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, contact=True)
        try:
            pipeline.apply_config(pipeline.config)
            first = pipeline.ssrt_contact_shadow_pass.visibility_tex

            pipeline.config.ssrt_contact_shadows = False
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_contact_shadow_pass.resource_state is SSRTResourceState.READY
            assert pipeline.ssrt_contact_shadow_pass.visibility_tex is first

            pipeline.config.ssrt_contact_shadows = True
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_contact_shadow_pass.resource_state is SSRTResourceState.ACTIVE
            assert pipeline.ssrt_contact_shadow_pass.visibility_tex is first
        finally:
            pipeline.destroy()

    def test_resize_skips_absent(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, gi="AMRGI")
        try:
            pipeline.apply_config(pipeline.config)
            pipeline.resize(640, 480)
            assert pipeline.ssrt_contact_shadow_pass.visibility_tex is None
        finally:
            pipeline.destroy()

    def test_resize_reallocates_active(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, contact=True)
        try:
            pipeline.apply_config(pipeline.config)
            pipeline.resize(640, 480)
            assert pipeline.ssrt_contact_shadow_pass.visibility_tex.size == (
                pipeline.ssrt_contact_shadow_pass.width,
                pipeline.ssrt_contact_shadow_pass.height,
            )
        finally:
            pipeline.destroy()


class TestDirectedExecution:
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

    def test_publishes_visibility_when_enabled(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, contact=True)
        try:
            pipeline.apply_config(pipeline.config)
            self._render(pipeline)
            assert pipeline.ssrt_contact_shadow_pass.active_backend == "DIRECTED"
            assert "ssrt_contact_shadow_visibility" in pipeline._graph_context.resources
        finally:
            pipeline.destroy()

    def test_no_work_when_disabled(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, gi="AMRGI")
        try:
            pipeline.apply_config(pipeline.config)
            self._render(pipeline)
            assert "ssrt_contact_shadow_visibility" not in pipeline._graph_context.resources
        finally:
            pipeline.destroy()

    def test_toggle_off_on_off(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, contact=True)
        try:
            pipeline.apply_config(pipeline.config)
            first = pipeline.ssrt_contact_shadow_pass.visibility_tex
            for enabled in (False, True, False, True):
                pipeline.config.ssrt_contact_shadows = enabled
                pipeline.apply_config(pipeline.config)
                self._render(pipeline)
                expected = (
                    SSRTResourceState.ACTIVE if enabled else SSRTResourceState.READY
                )
                assert pipeline.ssrt_contact_shadow_pass.resource_state is expected
            assert pipeline.ssrt_contact_shadow_pass.visibility_tex is first
        finally:
            pipeline.destroy()


class TestDirectedFallback:
    def test_miss_means_no_shadow(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_contact_shadow.comp")
        # Default is fully visible; only a hit darkens.
        assert "float visibility = 1.0;" in src
        assert "if (hit.hit)" in src

    def test_neutral_clear_is_open(self):
        from engine.gfx.passes.ssrt_contact_shadow_pass import SSRTContactShadowPass
        import inspect
        src = inspect.getsource(SSRTContactShadowPass._create_target)
        assert "fbo.clear(1.0, 0.0, 0.0, 0.0)" in src

    def test_resolve_never_darkens_on_miss(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("deferred_resolve.frag")
        assert "float contact_shadow = 1.0;" in src
        assert "u_SSRTContactShadows == 1" in src

    def test_debug_view_35_exists(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("deferred_resolve.frag")
        assert "u_GBufferDebug == 35" in src
        assert "u_SSRTContactShadowVisibility" in src


class TestDirectedIsNotDiffuseOrSpecular:
    def test_directed_shader_uses_light_direction(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_contact_shadow.comp")
        # The ray direction is the light direction, not a sampled hemisphere.
        assert "vec3 lightDirView = normalize(mat3(u_View) * normalize(-u_SunDirection_Intensity.xyz));" in src
        assert "CosineHemisphereRay" not in src
        assert "reflect(" not in src

    def test_directed_uses_shared_tracer(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_contact_shadow.comp")
        assert "SSRT_TraceLinear(" in src


class TestDirectedIntrospection:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx

    def test_feature_state_reports_directed(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, contact=True)
        try:
            pipeline.apply_config(pipeline.config)
            state = pipeline.feature_state()["ssrt"]
            assert state["directed_active"] is True
            assert "DIRECTED_TRACE" in state["active_capabilities"]
            assert state["directed_bundle"] == "ACTIVE"
        finally:
            pipeline.destroy()

    def test_feature_state_reports_absent_directed(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, gi="AMRGI")
        try:
            pipeline.apply_config(pipeline.config)
            state = pipeline.feature_state()["ssrt"]
            assert state["directed_active"] is False
            assert state["directed_bundle"] == "ABSENT"
        finally:
            pipeline.destroy()
