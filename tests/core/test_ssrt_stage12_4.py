"""Stage 12.4: PBR-driven rough / glossy SSRT reflections.

Material roughness from the G-buffer is authoritative. The debug override is
explicit and opt-in. Roughness drives the reflection lobe width without adding
a second ray system.
"""

from __future__ import annotations

import pytest

from engine.gfx.context import RenderContext
from engine.gfx.quality_presets import RenderConfig


def _cfg(ssr=True, override=False, override_value=0.0, lobe=1.0) -> RenderConfig:
    cfg = RenderConfig()
    cfg.ssrt_gi_enabled = False
    cfg.ssrt_ao_enabled = False
    cfg.ssrt_reflections_enabled = ssr
    cfg.ssrt_reflections_roughness_override_enabled = override
    cfg.ssrt_reflections_roughness_override = override_value
    cfg.ssrt_reflections_glossy_lobe_strength = lobe
    return cfg


def _pipeline(render_ctx, **kwargs):
    from engine.gfx.pipeline import RenderPipeline
    return RenderPipeline(render_ctx, config=_cfg(**kwargs))


class TestMaterialRoughnessIsAuthoritative:
    def test_shader_reads_material_roughness(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_reflections.frag")
        assert "float roughness = albedo_rough.a;" in src

    def test_override_is_explicit_and_opt_in(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_reflections.frag")
        assert "u_RoughnessOverrideEnabled != 0" in src
        assert "roughness = clamp(u_RoughnessOverride, 0.0, 1.0);" in src

    def test_override_defaults_off(self):
        cfg = RenderConfig()
        assert cfg.ssrt_reflections_roughness_override_enabled is False

    def test_override_does_not_replace_material_by_default(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_reflections.frag")
        # The assignment is inside the override branch only.
        idx_branch = src.index("if (u_RoughnessOverrideEnabled != 0)")
        idx_assign = src.index("roughness = clamp(u_RoughnessOverride, 0.0, 1.0);")
        idx_skip = src.index("if (roughness > u_SSR_MaxRoughness)")
        assert idx_branch < idx_assign < idx_skip


class TestGlossyLobe:
    def test_lobe_scales_with_roughness_squared(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_reflections.frag")
        assert "float lobe = clamp(roughness * roughness * u_GlossyLobeStrength, 0.0, 1.0);" in src

    def test_mirror_surface_keeps_sharp_direction(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_reflections.frag")
        # The lobe is skipped entirely below the mirror threshold.
        assert "if (roughness > 0.02 && u_GlossyLobeStrength > 0.0)" in src

    def test_lobe_never_points_into_surface(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_reflections.frag")
        assert "if (dot(view_normal, perturbed) > 0.001)" in src

    def test_no_extra_ray_work(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_reflections.frag")
        # Still exactly one traversal call.
        assert src.count("SSRT_Hit hit = SSRT_TraceLinear(") == 1

    def test_lobe_strength_clamped(self, ):
        ctx = RenderContext.create_headless(width=320, height=240)
        pipeline = _pipeline(ctx, lobe=5.0)
        try:
            pipeline.apply_config(pipeline.config)
            from engine.core.ecs import EntityManager
            ecs = EntityManager(max_entities=2)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            assert pipeline.ssrt_reflections_pass._u_glossy_lobe.value <= 1.0
        finally:
            pipeline.destroy()


class TestRoughnessMaterials:
    @pytest.fixture(scope="class")
    def render_ctx(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx

    @pytest.mark.parametrize(
        "roughness,metallic",
        [
            (0.02, 0.0),   # mirror-like dielectric
            (0.10, 1.0),   # low roughness metal
            (0.35, 0.0),   # medium roughness dielectric
            (0.60, 1.0),   # high roughness metal
            (0.90, 0.0),   # very rough (beyond max -> skipped)
        ],
    )
    def test_material_roughness_renders(self, render_ctx: RenderContext, roughness, metallic):
        from engine.core.ecs import EntityManager
        pipeline = _pipeline(render_ctx)
        try:
            pipeline.apply_config(pipeline.config)
            ecs = EntityManager(max_entities=4)
            ecs.create_entity(position=(0.0, -1.0, 0.0), scale=(10.0, 0.2, 10.0), color=(0.5, 0.5, 0.5))
            ecs.create_entity(
                position=(0.0, 0.0, 0.0),
                scale=(1.0, 1.0, 1.0),
                color=(0.8, 0.8, 0.8),
                roughness=roughness,
                metallic=metallic,
            )
            pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 3.0, 6.0), time_elapsed=0.1)
            assert pipeline.ssrt_reflections_pass.active_backend == "SSRT-Reflections"
        finally:
            pipeline.destroy()

    def test_very_rough_surface_skips_work(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_reflections.frag")
        # Surfaces beyond max roughness early-out before any traversal.
        idx_skip = src.index("if (roughness > u_SSR_MaxRoughness)")
        idx_trace = src.index("SSRT_Hit hit = SSRT_TraceLinear(")
        assert idx_skip < idx_trace


class TestRoughnessFiltering:
    def test_blur_respects_roughness(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_reflections_blur.frag")
        assert "float kernel_radius = clamp(roughness * 6.0 + 1.0, 1.0, 6.0);" in src
        assert "if (roughness < 0.04)" in src

    def test_gi_denoiser_not_used_for_specular(self):
        from engine.gfx.passes.ssrt_reflections_pass import SSRTReflectionsPass
        import inspect
        src = inspect.getsource(SSRTReflectionsPass)
        assert "ssrt_gi_denoise" not in src
        assert "lone_reject" not in src


class TestReflectionMissFade:
    """Prompt 3 B1: a current-frame miss must not snap reflections to zero."""

    @pytest.fixture(scope="class")
    def render_ctx(self):
        from engine.gfx.context import RenderContext

        ctx = RenderContext.create_headless(width=320, height=240)
        yield ctx
        ctx.destroy()

    def test_temporal_shader_has_miss_fade(self):
        from engine.gfx.shader_utils import load_shader

        src = load_shader("ssrt_reflections_temporal.frag")
        assert "u_MissFade" in src
        assert "currentMiss" in src
        # The miss path must retain history rather than zeroing it.
        assert "history.rgb * fade" in src

    def test_miss_fade_config_default(self):
        from engine.gfx.quality_presets import RenderConfig

        cfg = RenderConfig()
        assert hasattr(cfg, "ssrt_reflections_temporal_miss_fade")
        assert 0.0 < cfg.ssrt_reflections_temporal_miss_fade <= 1.0

    def test_miss_fade_uniform_wired(self, render_ctx: RenderContext):
        from engine.gfx.pipeline import RenderPipeline

        pipeline = RenderPipeline(render_ctx)
        try:
            assert pipeline.ssrt_reflections_pass._u_t_miss_fade is not None
        finally:
            pipeline.destroy()

    def test_miss_fade_retains_reflection_on_transient_miss(self, render_ctx: RenderContext):
        import numpy as np

        from engine.core.ecs import EntityManager
        from engine.gfx.pipeline import RenderPipeline

        pipeline = RenderPipeline(render_ctx)
        try:
            ecs = EntityManager()
            ecs.create_entity(
                position=(0.0, -1.0, 0.0), scale=(12.0, 0.2, 12.0),
                color=(0.05, 0.05, 0.05), roughness=0.02, metallic=1.0,
            )
            ecs.create_entity(position=(0.0, 0.5, -1.0), scale=(1.0, 1.0, 1.0), color=(1.0, 0.3, 0.1))
            pipeline.config.ssrt_gi_enabled = False
            pipeline.config.ssrt_ao_enabled = False
            pipeline.config.ssrt_reflections_enabled = True
            pipeline.config.ssrt_reflections_temporal_enabled = True
            pipeline.config.ssrt_reflections_temporal_miss_fade = 0.85
            pipeline.apply_config(pipeline.config)
            for _ in range(12):
                pipeline.render_frame(ecs=ecs, camera_pos=(0.0, 1.5, 4.0), time_elapsed=0.016)
            tex = pipeline._graph_context.resources["ssrt_reflections_texture"]
            arr = np.frombuffer(tex.read(), dtype=np.float16).astype(np.float32)
            assert np.all(np.isfinite(arr))
            assert arr.min() >= 0.0
        finally:
            pipeline.destroy()
