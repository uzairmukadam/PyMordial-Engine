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
    CONSUMER_REFLECTIONS,
    SSRTCapability,
    SSRTPlan,
    SSRTResourceState,
    resolve_ssrt_plan,
)


def _cfg(gi="OFF", ao="OFF", ssr=False) -> RenderConfig:
    cfg = RenderConfig()
    cfg.ssrt_gi_enabled = (gi == "SSRT-GI")
    cfg.ssrt_ao_enabled = (ao == "SSRT-AO")
    cfg.ssrt_reflections_enabled = ssr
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

    def test_gi_only(self):
        plan = resolve_ssrt_plan(_cfg(gi="SSRT-GI"))
        assert plan.consumers == frozenset({CONSUMER_GI})
        assert plan.has(SSRTCapability.DIFFUSE_TRACE)
        assert plan.has(SSRTCapability.DIFFUSE_RADIANCE)
        assert plan.has(SSRTCapability.DIFFUSE_SUPPORT)
        assert not plan.has(SSRTCapability.DIFFUSE_VISIBILITY)
        assert not plan.specular_active
        assert plan.needs_gi_bundle
        assert not plan.shares_diffuse

    def test_ao_only(self):
        plan = resolve_ssrt_plan(_cfg(ao="SSRT-AO"))
        assert plan.consumers == frozenset({CONSUMER_AO})
        assert plan.has(SSRTCapability.DIFFUSE_TRACE)
        assert plan.has(SSRTCapability.DIFFUSE_VISIBILITY)
        # AO must not pay for GI radiance or the GI bundle.
        assert not plan.has(SSRTCapability.DIFFUSE_RADIANCE)
        assert not plan.needs_gi_bundle
        assert not plan.specular_active

    def test_ssr_only(self):
        plan = resolve_ssrt_plan(_cfg(ssr=True))
        assert plan.consumers == frozenset({CONSUMER_REFLECTIONS})
        assert plan.has(SSRTCapability.SPECULAR_TRACE)
        assert plan.has(SSRTCapability.SPECULAR_RADIANCE)
        assert not plan.diffuse_active
        assert not plan.needs_diffuse_trace
        assert plan.needs_specular_bundle

    def test_gi_and_ao_share_diffuse(self):
        plan = resolve_ssrt_plan(_cfg(gi="SSRT-GI", ao="SSRT-AO"))
        assert plan.consumers == frozenset({CONSUMER_GI, CONSUMER_AO})
        assert plan.shares_diffuse
        assert plan.has(SSRTCapability.DIFFUSE_RADIANCE)
        assert plan.has(SSRTCapability.DIFFUSE_VISIBILITY)

    def test_full_combination(self):
        plan = resolve_ssrt_plan(_cfg(gi="SSRT-GI", ao="SSRT-AO", ssr=True))
        assert plan.consumers == frozenset({CONSUMER_GI, CONSUMER_AO, CONSUMER_REFLECTIONS})
        assert plan.diffuse_active and plan.specular_active
        assert plan.shares_diffuse

    def test_non_ssrt_gi_and_ao_modes_require_nothing(self):
        # Legacy GI/AO backends no longer exist; only SSRT toggles are consumers.
        plan = resolve_ssrt_plan(_cfg(gi="OFF", ao="OFF"))
        assert plan.is_empty

    def test_plan_is_immutable(self):
        plan = resolve_ssrt_plan(_cfg(gi="SSRT-GI"))
        with pytest.raises(Exception):
            plan.capabilities = SSRTCapability.NONE  # type: ignore[misc]

    def test_describe_is_serialisable(self):
        plan = resolve_ssrt_plan(_cfg(gi="SSRT-GI", ssr=True))
        described = plan.describe()
        assert described["consumers"] == ["GI", "REFLECTIONS"]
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
            assert pipeline.ssrt_gi_pass.trace_state is SSRTResourceState.ABSENT
            assert pipeline.ssrt_gi_pass.gi_state is SSRTResourceState.ABSENT
            assert pipeline.ssrt_reflections_pass.resource_state is SSRTResourceState.ABSENT
            assert pipeline.ssrt_gi_pass.raw_radiance_tex is None
            assert pipeline.ssrt_reflections_pass.raw_reflections_tex is None
        finally:
            pipeline.destroy()

    def test_gi_only_allocates_trace_and_gi_bundles(self, render_ctx: RenderContext):
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.ssrt_gi_enabled = True
            pipeline.config.ssrt_ao_enabled = False
            pipeline.config.ssrt_reflections_enabled = False
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_gi_pass.trace_state is SSRTResourceState.ACTIVE
            assert pipeline.ssrt_gi_pass.gi_state is SSRTResourceState.ACTIVE
            assert pipeline.ssrt_reflections_pass.resource_state is SSRTResourceState.ABSENT
        finally:
            pipeline.destroy()

    def test_ao_only_allocates_trace_but_not_gi_bundle(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, ao="SSRT-AO")
        try:
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_gi_pass.trace_state is SSRTResourceState.ACTIVE
            # AO does not need GI reconstruction/denoise targets.
            assert pipeline.ssrt_gi_pass.gi_state is SSRTResourceState.ABSENT
            assert pipeline.ssrt_gi_pass.resolved_tex is None
            assert pipeline.ssrt_reflections_pass.resource_state is SSRTResourceState.ABSENT
        finally:
            pipeline.destroy()

    def test_ssr_only_allocates_specular_bundle(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, ssr=True)
        try:
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_reflections_pass.resource_state is SSRTResourceState.ACTIVE
            assert pipeline.ssrt_gi_pass.trace_state is SSRTResourceState.ABSENT
            assert pipeline.ssrt_gi_pass.gi_state is SSRTResourceState.ABSENT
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
            pipeline.config.ssrt_gi_enabled = True
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_gi_pass.gi_state is SSRTResourceState.ACTIVE

            pipeline.config.ssrt_gi_enabled = False
            pipeline.apply_config(pipeline.config)
            # Retained, not destroyed.
            assert pipeline.ssrt_gi_pass.gi_state is SSRTResourceState.READY
            assert pipeline.ssrt_gi_pass.resolved_tex is not None
        finally:
            pipeline.destroy()

    def test_reenable_reuses_same_textures(self, render_ctx: RenderContext):
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.ssrt_gi_enabled = True
            pipeline.apply_config(pipeline.config)
            first = pipeline.ssrt_gi_pass.resolved_tex

            pipeline.config.ssrt_gi_enabled = False
            pipeline.apply_config(pipeline.config)
            pipeline.config.ssrt_gi_enabled = True
            pipeline.apply_config(pipeline.config)

            # No reallocation churn across a toggle cycle.
            assert pipeline.ssrt_gi_pass.resolved_tex is first
            assert pipeline.ssrt_gi_pass.gi_state is SSRTResourceState.ACTIVE
        finally:
            pipeline.destroy()

    def test_ssr_toggle_reuses_bundle(self, render_ctx: RenderContext):
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.ssrt_reflections_enabled = True
            pipeline.apply_config(pipeline.config)
            first = pipeline.ssrt_reflections_pass.raw_reflections_tex

            pipeline.config.ssrt_reflections_enabled = False
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_reflections_pass.resource_state is SSRTResourceState.READY

            pipeline.config.ssrt_reflections_enabled = True
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_reflections_pass.raw_reflections_tex is first
        finally:
            pipeline.destroy()

    def test_shared_diffuse_survives_gi_disable(self, render_ctx: RenderContext):
        """Disabling GI must not deactivate the diffuse trace AO still needs."""
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.ssrt_gi_enabled = True
            pipeline.config.ssrt_ao_enabled = True
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_gi_pass.trace_state is SSRTResourceState.ACTIVE

            pipeline.config.ssrt_gi_enabled = False
            pipeline.apply_config(pipeline.config)
            # AO still requires the shared diffuse trace.
            assert pipeline.ssrt_gi_pass.trace_state is SSRTResourceState.ACTIVE
            assert pipeline.ssrt_gi_pass.gi_state is SSRTResourceState.READY
        finally:
            pipeline.destroy()

    def test_gi_disable_invalidates_gi_history(self, render_ctx: RenderContext):
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.ssrt_gi_enabled = True
            pipeline.apply_config(pipeline.config)
            pipeline.ssrt_gi_pass._first_frame = False
            pipeline.config.ssrt_gi_enabled = False
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_gi_pass._first_frame is True
        finally:
            pipeline.destroy()

    def test_ssr_disable_invalidates_history(self, render_ctx: RenderContext):
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.ssrt_reflections_enabled = True
            pipeline.apply_config(pipeline.config)
            pipeline.ssrt_reflections_pass._history_valid = True
            pipeline.config.ssrt_reflections_enabled = False
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_reflections_pass._history_valid is False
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
            assert pipeline.ssrt_gi_pass.trace_state is SSRTResourceState.ABSENT
            assert pipeline.ssrt_reflections_pass.resource_state is SSRTResourceState.ABSENT
            assert pipeline.ssrt_gi_pass.raw_radiance_tex is None
            assert pipeline.ssrt_reflections_pass.raw_reflections_tex is None
        finally:
            pipeline.destroy()

    def test_resize_reallocates_active_bundles(self, render_ctx: RenderContext):
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.ssrt_gi_enabled = True
            pipeline.config.ssrt_reflections_enabled = True
            pipeline.apply_config(pipeline.config)
            pipeline.resize(640, 480)
            assert pipeline.ssrt_gi_pass.raw_radiance_tex.size == (320, 240)
            assert pipeline.ssrt_gi_pass.resolved_tex.size == (640, 480)
            assert pipeline.ssrt_reflections_pass.raw_reflections_tex.size == (640, 480)
        finally:
            pipeline.destroy()

    def test_resize_reallocates_dormant_bundles(self, render_ctx: RenderContext):
        """A READY bundle must still track the new resolution for fast reuse."""
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.ssrt_gi_enabled = True
            pipeline.apply_config(pipeline.config)
            pipeline.config.ssrt_gi_enabled = False
            pipeline.apply_config(pipeline.config)
            assert pipeline.ssrt_gi_pass.gi_state is SSRTResourceState.READY

            pipeline.resize(640, 480)
            assert pipeline.ssrt_gi_pass.resolved_tex.size == (640, 480)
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
            assert pipeline.ssrt_reflections_pass.active_backend == "OFF"
            assert pipeline._graph_context.resources["ssrt_reflections_texture"] is pipeline.ssrt_reflections_pass.black_fallback
            # The diffuse pass is never dispatched, so it publishes nothing.
            assert "ssrt_gi_texture" not in pipeline._graph_context.resources
        finally:
            pipeline.destroy()

    def test_ao_only_runs_visibility_trace_without_gi(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.ssrt_gi_enabled = False
            pipeline.config.ssrt_ao_enabled = True
            pipeline.config.ssrt_reflections_enabled = False
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            self._render(pipeline, ecs)
            assert pipeline.ao_pass.active_backend == "SSRT-AO"
            # Visibility-only: no GI reconstruction, history stays invalid.
            assert pipeline.ssrt_gi_pass._first_frame is True
            assert pipeline._graph_context.resources["ssrt_gi_texture"] is pipeline.ssrt_gi_pass.black_fallback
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
            assert "ssrt_gi_texture" not in pipeline._graph_context.resources
            assert pipeline.ssrt_reflections_pass.active_backend == "SSRT-Reflections"
        finally:
            pipeline.destroy()

    def test_gi_and_ao_share_one_trace(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.config.ssrt_gi_enabled = True
            pipeline.config.ssrt_ao_enabled = True
            pipeline.config.ssrt_reflections_enabled = False
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            self._render(pipeline, ecs)
            assert pipeline._active_ssrt_plan.shares_diffuse
            assert pipeline.ao_pass.active_backend == "SSRT-AO"
            assert pipeline.ssrt_gi_pass.active_backend == "SSRT-GI"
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
            pipeline.config.ssrt_gi_enabled = True
            pipeline.config.ssrt_ao_enabled = True
            pipeline.config.ssrt_reflections_enabled = True
            pipeline.apply_config(pipeline.config)
            state = pipeline.feature_state()["ssrt"]
            assert state["requested_consumers"] == ["AO", "GI", "REFLECTIONS"]
            assert state["active_consumers"] == ["AO", "GI", "REFLECTIONS"]
            assert state["diffuse_active"] is True
            assert state["specular_active"] is True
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
        from engine.gfx.passes.ssrt_gi_pass import SSRTGIPass
        src = inspect.getsource(SSRTGIPass.execute)
        assert src.index("_lone_reject(") < src.index("_denoise(")

    def test_denoise_iterations_still_clamped_0_to_5(self):
        from engine.gfx.passes.ssrt_gi_pass import SSRTGIPass
        src = inspect.getsource(SSRTGIPass.execute)
        assert "min(5, int(getattr(context.config, \"ssrt_gi_denoise_iterations\"" in src

    def test_apply_config_still_clamps_iterations(self):
        from engine.gfx.pipeline import RenderPipeline
        src = inspect.getsource(RenderPipeline.apply_config)
        assert "min(5, int(getattr(new_config, \"ssrt_gi_denoise_iterations\"" in src

    def test_ao_uses_shared_diffuse_temporal_not_gi_denoiser(self):
        from engine.gfx.passes.ssrt_ao_pass import SSRTAOPass
        src = inspect.getsource(SSRTAOPass)
        # SSRT-AO has no spatial denoiser; it consumes shared diffuse temporal.
        assert "ssrt_ao_denoise" not in src
        assert "ssrt_diffuse_temporal.frag" in src
        # It must never consume the SSRT-GI denoiser or its radiance output.
        assert "ssrt_gi_denoise" not in src
        assert "ssrt_gi_reconstruct" not in src
        assert "ssrt_gi_texture" not in src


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
            pipeline.config.ssrt_gi_enabled = True
            pipeline.apply_config(pipeline.config)
            previous = pipeline._active_ssrt_plan

            def boom(_plan):
                raise RuntimeError("simulated allocation failure")

            pipeline.ssrt_reflections_pass.apply_plan = boom  # type: ignore[method-assign]
            pipeline.config.ssrt_reflections_enabled = True
            pipeline.apply_config(pipeline.config)

            # Previous plan preserved, failure reported, no half-transition.
            assert pipeline._active_ssrt_plan is previous
            assert pipeline._ssrt_plan_error is not None
            assert "simulated allocation failure" in pipeline._ssrt_plan_error
        finally:
            pipeline.destroy()
