"""Stage 11: demand-driven shared SSRT transport architecture.

Covers requirement resolution, demand-driven allocation, atomic plan
activation, runtime toggling, dormant reuse, resize safety, neutral fallbacks
and preservation of the validated GI pipeline ordering.
"""

from __future__ import annotations

import inspect

import pytest

from engine.gfx.context import RenderContext
from engine.gfx.quality_presets import RenderConfig
from engine.gfx.ssrt_plan import (
    CONSUMER_AO,
    CONSUMER_GI,
    CONSUMER_SSR,
    SSRTCapability,
    SSRTPlan,
    SSRTResourceState,
    resolve_ssrt_plan,
)


def _cfg(gi="OFF", ao="OFF", ssr=False) -> RenderConfig:
    cfg = RenderConfig()
    cfg.gi_mode = gi
    cfg.ao_mode = ao
    cfg.ssr_enabled = ssr
    return cfg


def _pipeline(render_ctx, gi="OFF", ao="OFF", ssr=False):
    """Builds a pipeline with an isolated config so tests never share state."""
    from engine.gfx.pipeline import RenderPipeline
    return RenderPipeline(render_ctx, config=_cfg(gi, ao, ssr))


# ---------------------------------------------------------------------------
# Requirement resolution
# ---------------------------------------------------------------------------


class TestRequirementResolution:
    def test_all_off_requires_nothing(self):
        plan = resolve_ssrt_plan(_cfg())
        assert plan.is_empty
        assert plan.consumers == frozenset()
        assert not plan.diffuse_active
        assert not plan.specular_active
        assert not plan.directed_active

    def test_gi_only(self):
        plan = resolve_ssrt_plan(_cfg(gi="AMRGI"))
        assert plan.consumers == frozenset({CONSUMER_GI})
        assert plan.has(SSRTCapability.DIFFUSE_TRACE)
        assert plan.has(SSRTCapability.DIFFUSE_RADIANCE)
        assert plan.has(SSRTCapability.DIFFUSE_SUPPORT)
        assert not plan.has(SSRTCapability.DIFFUSE_VISIBILITY)
        assert not plan.specular_active
        assert plan.needs_gi_bundle
        assert not plan.shares_diffuse

    def test_ao_only(self):
        plan = resolve_ssrt_plan(_cfg(ao="SSRT"))
        assert plan.consumers == frozenset({CONSUMER_AO})
        assert plan.has(SSRTCapability.DIFFUSE_TRACE)
        assert plan.has(SSRTCapability.DIFFUSE_VISIBILITY)
        # AO must not pay for GI radiance or the GI bundle.
        assert not plan.has(SSRTCapability.DIFFUSE_RADIANCE)
        assert not plan.needs_gi_bundle
        assert not plan.specular_active

    def test_ssr_only(self):
        plan = resolve_ssrt_plan(_cfg(ssr=True))
        assert plan.consumers == frozenset({CONSUMER_SSR})
        assert plan.has(SSRTCapability.SPECULAR_TRACE)
        assert plan.has(SSRTCapability.SPECULAR_RADIANCE)
        assert not plan.diffuse_active
        assert not plan.needs_diffuse_trace
        assert plan.needs_specular_bundle

    def test_gi_and_ao_share_diffuse(self):
        plan = resolve_ssrt_plan(_cfg(gi="AMRGI", ao="SSRT"))
        assert plan.consumers == frozenset({CONSUMER_GI, CONSUMER_AO})
        assert plan.shares_diffuse
        assert plan.has(SSRTCapability.DIFFUSE_RADIANCE)
        assert plan.has(SSRTCapability.DIFFUSE_VISIBILITY)

    def test_full_combination(self):
        plan = resolve_ssrt_plan(_cfg(gi="AMRGI", ao="SSRT", ssr=True))
        assert plan.consumers == frozenset({CONSUMER_GI, CONSUMER_AO, CONSUMER_SSR})
        assert plan.diffuse_active and plan.specular_active
        assert plan.shares_diffuse

    def test_non_ssrt_gi_and_ao_modes_require_nothing(self):
        # RMGI/SSGI are not SSRT consumers; GTAO/SSAO are not SSRT AO.
        plan = resolve_ssrt_plan(_cfg(gi="RMGI", ao="GTAO"))
        assert plan.is_empty

    def test_directed_family_is_never_active(self):
        plan = resolve_ssrt_plan(_cfg(gi="AMRGI", ao="SSRT", ssr=True))
        assert plan.directed_active is False
        assert plan.family_states()["directed"] is False

    def test_plan_is_immutable(self):
        plan = resolve_ssrt_plan(_cfg(gi="AMRGI"))
        with pytest.raises(Exception):
            plan.capabilities = SSRTCapability.NONE  # type: ignore[misc]

    def test_describe_is_serialisable(self):
        plan = resolve_ssrt_plan(_cfg(gi="AMRGI", ssr=True))
        described = plan.describe()
        assert described["consumers"] == ["GI", "SSR"]
        assert "DIFFUSE_RADIANCE" in described["capabilities"]
        assert described["families"]["diffuse"] is True
        assert described["families"]["specular"] is True


# ---------------------------------------------------------------------------
# Demand-driven allocation
# ---------------------------------------------------------------------------


class TestDemandDrivenAllocation:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx

    def test_never_enabled_families_stay_absent(self, render_ctx: RenderContext):
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            assert pipeline.amrgi_pass.trace_state is SSRTResourceState.ABSENT
            assert pipeline.amrgi_pass.gi_state is SSRTResourceState.ABSENT
            assert pipeline.ssr_pass.resource_state is SSRTResourceState.ABSENT
            assert pipeline.amrgi_pass.raw_radiance_tex is None
            assert pipeline.ssr_pass.raw_ssr_tex is None
        finally:
            pipeline.destroy()

    def test_gi_only_allocates_trace_and_gi_bundles(self, render_ctx: RenderContext):
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.gi_mode = "AMRGI"
            pipeline.config.ao_mode = "OFF"
            pipeline.config.ssr_enabled = False
            pipeline.apply_config(pipeline.config)
            assert pipeline.amrgi_pass.trace_state is SSRTResourceState.ACTIVE
            assert pipeline.amrgi_pass.gi_state is SSRTResourceState.ACTIVE
            assert pipeline.ssr_pass.resource_state is SSRTResourceState.ABSENT
        finally:
            pipeline.destroy()

    def test_ao_only_allocates_trace_but_not_gi_bundle(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, ao="SSRT")
        try:
            pipeline.apply_config(pipeline.config)
            assert pipeline.amrgi_pass.trace_state is SSRTResourceState.ACTIVE
            # AO does not need GI reconstruction/denoise targets.
            assert pipeline.amrgi_pass.gi_state is SSRTResourceState.ABSENT
            assert pipeline.amrgi_pass.resolved_tex is None
            assert pipeline.ssr_pass.resource_state is SSRTResourceState.ABSENT
        finally:
            pipeline.destroy()

    def test_ssr_only_allocates_specular_bundle(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, ssr=True)
        try:
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssr_pass.resource_state is SSRTResourceState.ACTIVE
            assert pipeline.amrgi_pass.trace_state is SSRTResourceState.ABSENT
            assert pipeline.amrgi_pass.gi_state is SSRTResourceState.ABSENT
        finally:
            pipeline.destroy()


# ---------------------------------------------------------------------------
# Runtime toggling and dormant reuse
# ---------------------------------------------------------------------------


class TestRuntimeToggling:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx

    def test_disable_retains_bundle_as_ready(self, render_ctx: RenderContext):
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.gi_mode = "AMRGI"
            pipeline.apply_config(pipeline.config)
            assert pipeline.amrgi_pass.gi_state is SSRTResourceState.ACTIVE

            pipeline.config.gi_mode = "OFF"
            pipeline.apply_config(pipeline.config)
            # Retained, not destroyed.
            assert pipeline.amrgi_pass.gi_state is SSRTResourceState.READY
            assert pipeline.amrgi_pass.resolved_tex is not None
        finally:
            pipeline.destroy()

    def test_reenable_reuses_same_textures(self, render_ctx: RenderContext):
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.gi_mode = "AMRGI"
            pipeline.apply_config(pipeline.config)
            first = pipeline.amrgi_pass.resolved_tex

            pipeline.config.gi_mode = "OFF"
            pipeline.apply_config(pipeline.config)
            pipeline.config.gi_mode = "AMRGI"
            pipeline.apply_config(pipeline.config)

            # No reallocation churn across a toggle cycle.
            assert pipeline.amrgi_pass.resolved_tex is first
            assert pipeline.amrgi_pass.gi_state is SSRTResourceState.ACTIVE
        finally:
            pipeline.destroy()

    def test_ssr_toggle_reuses_bundle(self, render_ctx: RenderContext):
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.ssr_enabled = True
            pipeline.apply_config(pipeline.config)
            first = pipeline.ssr_pass.raw_ssr_tex

            pipeline.config.ssr_enabled = False
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssr_pass.resource_state is SSRTResourceState.READY

            pipeline.config.ssr_enabled = True
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssr_pass.raw_ssr_tex is first
        finally:
            pipeline.destroy()

    def test_shared_diffuse_survives_gi_disable(self, render_ctx: RenderContext):
        """Disabling GI must not deactivate the diffuse trace AO still needs."""
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.gi_mode = "AMRGI"
            pipeline.config.ao_mode = "SSRT"
            pipeline.apply_config(pipeline.config)
            assert pipeline.amrgi_pass.trace_state is SSRTResourceState.ACTIVE

            pipeline.config.gi_mode = "OFF"
            pipeline.apply_config(pipeline.config)
            # AO still requires the shared diffuse trace.
            assert pipeline.amrgi_pass.trace_state is SSRTResourceState.ACTIVE
            assert pipeline.amrgi_pass.gi_state is SSRTResourceState.READY
        finally:
            pipeline.destroy()

    def test_gi_disable_invalidates_gi_history(self, render_ctx: RenderContext):
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.gi_mode = "AMRGI"
            pipeline.apply_config(pipeline.config)
            pipeline.amrgi_pass._first_frame = False
            pipeline.config.gi_mode = "OFF"
            pipeline.apply_config(pipeline.config)
            assert pipeline.amrgi_pass._first_frame is True
        finally:
            pipeline.destroy()

    def test_ssr_disable_invalidates_history(self, render_ctx: RenderContext):
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.ssr_enabled = True
            pipeline.apply_config(pipeline.config)
            pipeline.ssr_pass._history_valid = True
            pipeline.config.ssr_enabled = False
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssr_pass._history_valid is False
        finally:
            pipeline.destroy()


# ---------------------------------------------------------------------------
# Resize safety
# ---------------------------------------------------------------------------


class TestResizeSafety:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx

    def test_resize_does_not_allocate_absent_bundles(self, render_ctx: RenderContext):
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.resize(640, 480)
            assert pipeline.amrgi_pass.trace_state is SSRTResourceState.ABSENT
            assert pipeline.ssr_pass.resource_state is SSRTResourceState.ABSENT
            assert pipeline.amrgi_pass.raw_radiance_tex is None
            assert pipeline.ssr_pass.raw_ssr_tex is None
        finally:
            pipeline.destroy()

    def test_resize_reallocates_active_bundles(self, render_ctx: RenderContext):
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.gi_mode = "AMRGI"
            pipeline.config.ssr_enabled = True
            pipeline.apply_config(pipeline.config)
            pipeline.resize(640, 480)
            assert pipeline.amrgi_pass.raw_radiance_tex.size == (320, 240)
            assert pipeline.amrgi_pass.resolved_tex.size == (640, 480)
            assert pipeline.ssr_pass.raw_ssr_tex.size == (640, 480)
        finally:
            pipeline.destroy()

    def test_resize_reallocates_dormant_bundles(self, render_ctx: RenderContext):
        """A READY bundle must still track the new resolution for fast reuse."""
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.gi_mode = "AMRGI"
            pipeline.apply_config(pipeline.config)
            pipeline.config.gi_mode = "OFF"
            pipeline.apply_config(pipeline.config)
            assert pipeline.amrgi_pass.gi_state is SSRTResourceState.READY

            pipeline.resize(640, 480)
            assert pipeline.amrgi_pass.resolved_tex.size == (640, 480)
        finally:
            pipeline.destroy()


# ---------------------------------------------------------------------------
# Demand-driven execution
# ---------------------------------------------------------------------------


class TestDemandDrivenExecution:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx

    def _render(self, pipeline, ecs):
        pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)

    def test_all_off_dispatches_no_ssrt_work(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            self._render(pipeline, ecs)
            # No SSRT family is dispatched at all when everything is off.
            assert pipeline._active_ssrt_plan.is_empty
            assert pipeline.ssr_pass.active_backend == "OFF"
            assert pipeline._graph_context.resources["ssr_texture"] is pipeline.ssr_pass.black_fallback
            # The diffuse pass is never dispatched, so it publishes nothing.
            assert "amrgi_texture" not in pipeline._graph_context.resources
        finally:
            pipeline.destroy()

    def test_ao_only_runs_visibility_trace_without_gi(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.gi_mode = "OFF"
            pipeline.config.ao_mode = "SSRT"
            pipeline.config.ssr_enabled = False
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            self._render(pipeline, ecs)
            assert pipeline.ao_pass.active_backend == "SSRT"
            # Visibility-only: no GI reconstruction, history stays invalid.
            assert pipeline.amrgi_pass._first_frame is True
            assert pipeline._graph_context.resources["amrgi_texture"] is pipeline.amrgi_pass.black_fallback
        finally:
            pipeline.destroy()

    def test_ssr_only_does_not_run_diffuse_trace(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        pipeline = _pipeline(render_ctx, ssr=True)
        try:
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            self._render(pipeline, ecs)
            # SSR-only: the diffuse trace is never dispatched.
            assert pipeline._active_ssrt_plan.diffuse_active is False
            assert "amrgi_texture" not in pipeline._graph_context.resources
            assert pipeline.ssr_pass.active_backend == "LEGACY"
        finally:
            pipeline.destroy()

    def test_gi_and_ao_share_one_trace(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.gi_mode = "AMRGI"
            pipeline.config.ao_mode = "SSRT"
            pipeline.config.ssr_enabled = False
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            self._render(pipeline, ecs)
            assert pipeline._active_ssrt_plan.shares_diffuse
            assert pipeline.ao_pass.active_backend == "SSRT"
            assert pipeline.amrgi_pass.active_backend == "ADAPTIVE"
        finally:
            pipeline.destroy()


# ---------------------------------------------------------------------------
# Introspection
# ---------------------------------------------------------------------------


class TestIntrospection:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx

    def test_feature_state_exposes_ssrt_section(self, render_ctx: RenderContext):
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.gi_mode = "AMRGI"
            pipeline.config.ao_mode = "SSRT"
            pipeline.config.ssr_enabled = True
            pipeline.apply_config(pipeline.config)
            state = pipeline.feature_state()["ssrt"]
            assert state["requested_consumers"] == ["AO", "GI", "SSR"]
            assert state["active_consumers"] == ["AO", "GI", "SSR"]
            assert state["diffuse_active"] is True
            assert state["specular_active"] is True
            assert state["directed_active"] is False
            assert state["shares_diffuse"] is True
            assert state["diffuse_bundle"] == "ACTIVE"
            assert state["gi_bundle"] == "ACTIVE"
            assert state["specular_bundle"] == "ACTIVE"
            assert state["plan_error"] is None
        finally:
            pipeline.destroy()

    def test_feature_state_reports_absent_bundles(self, render_ctx: RenderContext):
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            state = pipeline.feature_state()["ssrt"]
            assert state["active_consumers"] == []
            assert state["diffuse_bundle"] == "ABSENT"
            assert state["gi_bundle"] == "ABSENT"
            assert state["specular_bundle"] == "ABSENT"
        finally:
            pipeline.destroy()


# ---------------------------------------------------------------------------
# Preservation of the validated GI pipeline
# ---------------------------------------------------------------------------


class TestValidatedPipelinePreserved:
    def test_lone_reject_still_precedes_denoise(self):
        from engine.gfx.passes.amrgi_pass import AMRGIPass
        src = inspect.getsource(AMRGIPass.execute)
        assert src.index("_lone_reject(") < src.index("_denoise(")

    def test_denoise_iterations_still_clamped_0_to_5(self):
        from engine.gfx.passes.amrgi_pass import AMRGIPass
        src = inspect.getsource(AMRGIPass.execute)
        assert "min(5, int(getattr(context.config, \"amrgi_denoise_iterations\"" in src

    def test_apply_config_still_clamps_iterations(self):
        from engine.gfx.pipeline import RenderPipeline
        src = inspect.getsource(RenderPipeline.apply_config)
        assert "min(5, int(getattr(new_config, \"amrgi_denoise_iterations\"" in src

    def test_ao_does_not_use_gi_denoiser(self):
        from engine.gfx.passes.ao_pass import AmbientOcclusionPass
        src = inspect.getsource(AmbientOcclusionPass)
        assert "denoise" not in src.lower()


# ---------------------------------------------------------------------------
# Atomic activation failure handling
# ---------------------------------------------------------------------------


class TestAtomicActivation:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx

    def test_failed_preparation_preserves_previous_plan(self, render_ctx: RenderContext):
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.gi_mode = "AMRGI"
            pipeline.apply_config(pipeline.config)
            previous = pipeline._active_ssrt_plan

            def boom(_plan):
                raise RuntimeError("simulated allocation failure")

            pipeline.ssr_pass.apply_plan = boom  # type: ignore[method-assign]
            pipeline.config.ssr_enabled = True
            pipeline.apply_config(pipeline.config)

            # Previous plan preserved, failure reported, no half-transition.
            assert pipeline._active_ssrt_plan is previous
            assert pipeline._ssrt_plan_error is not None
            assert "simulated allocation failure" in pipeline._ssrt_plan_error
        finally:
            pipeline.destroy()
