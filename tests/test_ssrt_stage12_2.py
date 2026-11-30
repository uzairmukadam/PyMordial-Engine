"""Stage 12.2: directional SSRT AO.

Directional AO consumes the bent/open direction in addition to visibility. It
must be independently toggleable, must not replace ordinary SSRT AO, and must
not route AO through the GI denoiser.
"""

from __future__ import annotations

import inspect

import pytest

from engine.gfx.context import RenderContext
from engine.gfx.quality_presets import RenderConfig
from engine.gfx.ssrt_plan import SSRTCapability, SSRTResourceState, resolve_ssrt_plan


def _cfg(gi="OFF", ao="OFF", ssr=False, directional=False, strength=0.5) -> RenderConfig:
    cfg = RenderConfig()
    cfg.ssrt_gi_enabled = (gi == "SSRT-GI")
    cfg.ssrt_ao_enabled = (ao == "SSRT-AO")
    cfg.ssrt_reflections_enabled = ssr
    cfg.ssrt_ao_directional = directional
    cfg.ssrt_ao_directional_strength = strength
    return cfg


def _pipeline(render_ctx, **kwargs):
    from engine.gfx.pipeline import RenderPipeline
    return RenderPipeline(render_ctx, config=_cfg(**kwargs))


class TestDirectionalAORequirement:
    def test_ordinary_ao_has_no_direction(self):
        plan = resolve_ssrt_plan(_cfg(ao="SSRT-AO"))
        assert plan.has(SSRTCapability.DIFFUSE_VISIBILITY)
        assert not plan.needs_direction

    def test_directional_ao_adds_direction_only(self):
        plain = resolve_ssrt_plan(_cfg(ao="SSRT-AO"))
        directional = resolve_ssrt_plan(_cfg(ao="SSRT-AO", directional=True))
        added = directional.capabilities & ~plain.capabilities
        assert added == SSRTCapability.DIFFUSE_DIRECTION

    def test_gi_plus_directional_ao_shares_one_trace(self):
        plan = resolve_ssrt_plan(_cfg(gi="SSRT-GI", ao="SSRT-AO", directional=True))
        assert plan.shares_diffuse
        assert plan.needs_direction
        # Still exactly one diffuse trace capability.
        assert plan.has(SSRTCapability.DIFFUSE_TRACE)


class TestDirectionalAOBehaviour:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx

    def test_ordinary_ssrt_ao_still_works(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        pipeline = _pipeline(render_ctx, ao="SSRT-AO")
        try:
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            assert pipeline.ao_pass.active_backend == "SSRT-AO"
            assert pipeline.ao_pass.fallback_reason is None
        finally:
            pipeline.destroy()

    def test_directional_ao_renders(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        pipeline = _pipeline(render_ctx, ao="SSRT-AO", directional=True)
        try:
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            assert pipeline.ao_pass.active_backend == "SSRT-AO"
            assert pipeline.ssrt_gi_pass.direction_state is SSRTResourceState.ACTIVE
        finally:
            pipeline.destroy()

    def test_ao_off_directional_still_produces_direction(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        pipeline = _pipeline(render_ctx, ao="OFF", directional=True)
        try:
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            # The AO backend itself is untouched by the directional flag.
            assert pipeline.ao_pass.active_backend == "OFF"
            # Stage 12 repair: directional AO is an independent consumer, so the
            # bent-direction resource is produced even with AO disabled.
            assert pipeline.ssrt_gi_pass.direction_state is SSRTResourceState.ACTIVE
        finally:
            pipeline.destroy()

    def test_toggle_off_on_off(self, render_ctx: RenderContext):
        from engine.core.ecs import EntityManager
        pipeline = _pipeline(render_ctx, ao="SSRT-AO", directional=True)
        try:
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=5)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            first = pipeline.ssrt_gi_pass.direction_tex
            for enabled in (False, True, False, True):
                pipeline.config.ssrt_ao_directional = enabled
                pipeline.apply_config(pipeline.config)
                pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.2)
                expected = (
                    SSRTResourceState.ACTIVE if enabled else SSRTResourceState.READY
                )
                assert pipeline.ssrt_gi_pass.direction_state is expected
            assert pipeline.ssrt_gi_pass.direction_tex is first
        finally:
            pipeline.destroy()


class TestDirectionalAOFiltering:
    def test_ao_uses_shared_diffuse_temporal_not_gi_denoiser(self):
        from engine.gfx.passes.ssrt_ao_pass import SSRTAOPass
        src = inspect.getsource(SSRTAOPass)
        # SSRT-AO has no spatial denoiser; it consumes shared diffuse temporal.
        assert "ssrt_ao_denoise" not in src
        assert "ssrt_diffuse_temporal.frag" in src
        # It must never borrow SSRT-GI's radiance denoiser or lone rejection.
        assert "ssrt_gi_denoise" not in src
        assert "lone_reject" not in src.lower()

    def test_directional_ao_has_no_temporal_dependence(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("deferred_resolve.frag")
        # The directional block reads only the current-frame direction texture.
        block_start = src.index("if (u_SSRTDirectionalAO == 1)")
        block_end = src.index("vec2 irradiance_uv")
        block = src[block_start:block_end]
        assert "u_History" not in block
        assert "u_PrevView" not in block

    def test_strength_is_clamped(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        pipeline = _pipeline(ctx, ao="SSRT-AO", directional=True, strength=5.0)
        try:
            pipeline.apply_config(pipeline.config)
            pipeline.render_frame(
                ecs=__import__("engine.core.ecs", fromlist=["EntityManager"]).EntityManager(max_entities=2),
                camera_pos=(0.0, 3.0, 6.0),
                time_elapsed=0.1,
            )
            assert pipeline._u_ssrt_directional_strength.value <= 1.0
        finally:
            pipeline.destroy()


class TestDirectionalAOIntrospection:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx

    def test_feature_state_reports_direction_bundle(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, ao="SSRT-AO", directional=True)
        try:
            pipeline.apply_config(pipeline.config)
            state = pipeline.feature_state()["ssrt"]
            assert "DIFFUSE_DIRECTION" in state["active_capabilities"]
            assert state["direction_bundle"] == "ACTIVE"
        finally:
            pipeline.destroy()

    def test_feature_state_reports_absent_direction(self, render_ctx: RenderContext):
        pipeline = _pipeline(render_ctx, ao="SSRT-AO")
        try:
            pipeline.apply_config(pipeline.config)
            state = pipeline.feature_state()["ssrt"]
            assert "DIFFUSE_DIRECTION" not in state["active_capabilities"]
            assert state["direction_bundle"] == "ABSENT"
        finally:
            pipeline.destroy()
