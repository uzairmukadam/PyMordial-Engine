"""Stage 12.6 completion: refraction classification and visible consumption.

Proves the refraction transport has a real final-frame consumer, that per-pixel
transmissive classification is authoritative (not a global flag), that opaque and
particle content are untouched, and that invalid refraction falls back safely.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from engine.core.ecs import EntityManager
from engine.gfx.context import RenderContext
from engine.gfx.pipeline import RenderPipeline
from engine.gfx.quality_presets import RenderConfig


def _cfg(refraction=True, **kw) -> RenderConfig:
    cfg = RenderConfig()
    cfg.ssrt_gi_enabled = (kw.get("gi", "OFF") == "SSRTGI")
    cfg.ssrt_ao_enabled = (kw.get("ao", "OFF") == "SSRT-AO")
    cfg.ssrt_reflections_enabled = kw.get("ssr", False)
    cfg.ssrt_refraction = refraction
    return cfg


def _scene(ecs: EntityManager) -> int:
    """Background geometry + opaque foreground + transmissive glass."""
    ecs.create_entity(position=(0.0, 0.0, -3.0), scale=(4.0, 4.0, 0.2), color=(0.1, 0.9, 0.2))
    ecs.create_entity(position=(-2.0, 0.0, 0.0), scale=(0.8, 0.8, 0.8), color=(0.9, 0.2, 0.2))
    return ecs.create_entity(
        position=(0.0, 0.0, 0.0), scale=(1.5, 1.5, 0.3),
        color=(0.9, 0.95, 1.0), roughness=0.05, is_transmissive=True,
    )


def _render(pipeline, ecs, frames=4):
    for i in range(frames):
        pipeline.render_frame(
            ecs=ecs, camera_pos=(0.0, 0.0, 6.0), camera_target=(0.0, 0.0, 0.0),
            time_elapsed=0.016 * (i + 1),
        )


def _read_hdr(pipeline) -> np.ndarray:
    tex = pipeline.post_process.hdr_fbo.color_attachments[0]
    return np.frombuffer(tex.read(), dtype=np.float16).reshape(
        pipeline.ctx_wrapper.height, pipeline.ctx_wrapper.width, 4
    ).copy()


def _read_surface_ids(pipeline) -> np.ndarray:
    tex = pipeline.g_buffer.surface_id_texture
    return np.frombuffer(tex.read(), dtype=np.float32).reshape(
        pipeline.ctx_wrapper.height, pipeline.ctx_wrapper.width
    )


class TestRefractionHasRealConsumer:
    def test_composite_pass_exists_and_is_wired(self):
        src = inspect.getsource(RenderPipeline)
        assert "ssrt_refraction_composite_pass" in src
        # The composite must run after the refraction trace.
        assert src.index("ssrt_refraction_pass.execute") < src.index(
            "ssrt_refraction_composite_pass.execute"
        )

    def test_composite_shader_samples_refraction(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_refraction_composite.frag")
        assert "u_Refraction" in src
        assert "texture(u_Refraction, v_UV)" in src

    def test_final_frame_changes_only_inside_glass(self):
        """The refraction result must visibly reach the final frame."""
        def run(on: bool):
            ctx = RenderContext.create_headless(width=320, height=240)
            pipeline = RenderPipeline(ctx, config=_cfg(refraction=on))
            ecs = EntityManager(max_entities=8)
            _scene(ecs)
            try:
                _render(pipeline, ecs)
                hdr = _read_hdr(pipeline)
                mask = None
                if on:
                    tex = pipeline.ssrt_transmission_pass.mask_tex
                    mask = np.frombuffer(tex.read(), dtype=np.float16).reshape(
                        pipeline.ctx_wrapper.height, pipeline.ctx_wrapper.width
                    ).copy()
                return hdr, mask
            finally:
                pipeline.destroy()

        hdr_off, _ = run(False)
        hdr_on, mask = run(True)
        # Stage 12.6 repair: transmissive surfaces are excluded from the opaque
        # G-buffer, so the transmission mask (not the opaque surface-ID buffer)
        # is the authoritative "is this pixel glass" signal.
        glass_mask = mask > 0.5
        assert glass_mask.sum() > 0

        diff = np.abs(
            hdr_on[..., :3].astype(np.float32) - hdr_off[..., :3].astype(np.float32)
        ).max(axis=-1)
        changed_inside = int((diff[glass_mask] > 1e-4).sum())
        changed_outside = int((diff[~glass_mask] > 1e-4).sum())

        assert changed_inside > 0, "refraction never reached the final frame"
        assert changed_outside == 0, "refraction leaked outside transmissive pixels"


class TestPerPixelClassification:
    def test_shader_uses_transmission_mask(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_refraction.comp")
        # Stage 12.6 repair: classification comes from the dedicated transmission
        # mask produced by the transmissive surface pass.
        assert "u_TransmissionMask" in src
        assert "IsTransmissive" in src

    def test_global_flag_is_only_a_frame_gate(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_refraction.comp")
        # The global flag gates the frame, but the per-pixel mask decides.
        assert "u_TransmissionEnabled" in src
        assert "IsTransmissive(transMask)" in src

    def test_opaque_pixels_rejected(self):
        """Opaque pixels must produce no refraction sample."""
        ctx = RenderContext.create_headless(width=320, height=240)
        pipeline = RenderPipeline(ctx, config=_cfg())
        ecs = EntityManager(max_entities=8)
        # Only opaque geometry, no transmissive material.
        ecs.create_entity(position=(0.0, 0.0, -3.0), scale=(4.0, 4.0, 0.2), color=(0.1, 0.9, 0.2))
        ecs.create_entity(position=(0.0, 0.0, 0.0), scale=(1.5, 1.5, 0.3), color=(0.9, 0.2, 0.2))
        try:
            _render(pipeline, ecs)
            arr = np.frombuffer(
                pipeline.ssrt_refraction_pass.refraction_tex.read(), dtype=np.float16
            ).reshape(240, 320, 4)
            assert int((arr[..., 3] > 0.001).sum()) == 0
        finally:
            pipeline.destroy()

    def test_transmissive_pixels_produce_valid_refraction(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        pipeline = RenderPipeline(ctx, config=_cfg())
        ecs = EntityManager(max_entities=8)
        _scene(ecs)
        try:
            _render(pipeline, ecs)
            arr = np.frombuffer(
                pipeline.ssrt_refraction_pass.refraction_tex.read(), dtype=np.float16
            ).reshape(240, 320, 4)
            tex = pipeline.ssrt_transmission_pass.mask_tex
            mask = np.frombuffer(tex.read(), dtype=np.float16).reshape(240, 320)
            valid = arr[..., 3] > 0.001
            assert int(valid.sum()) > 0
            # Every valid sample must sit on a transmissive pixel.
            glass_mask = mask > 0.5
            assert int((valid & ~glass_mask).sum()) == 0
        finally:
            pipeline.destroy()

    def test_material_flag_roundtrip(self):
        from engine.core.materials import MAT_FLAG_TRANSMISSIVE, encode_mat_flags
        assert int(encode_mat_flags(False, is_transmissive=True)) & MAT_FLAG_TRANSMISSIVE
        assert not (int(encode_mat_flags(False)) & MAT_FLAG_TRANSMISSIVE)


class TestParticlesUnaffected:
    def test_particles_are_not_transmissive(self):
        """Ordinary alpha particles must never carry the transmissive flag."""
        from engine.gfx.passes.particle_pass import ParticleSystemPass
        src = inspect.getsource(ParticleSystemPass)
        assert "is_transmissive" not in src
        assert "MAT_FLAG_TRANSMISSIVE" not in src

    def test_composite_skips_non_transmissive(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_refraction_composite.frag")
        # Stage 12.6 repair: the composite gates on the transmission mask.
        assert "u_TransmissionMask" in src
        assert "if (mask < 0.5)" in src
        assert "out_HDR = base;" in src


class TestFallback:
    def test_invalid_sample_keeps_base(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_refraction_composite.frag")
        assert "if (validity <= 0.001)" in src
        assert "out_HDR = base;" in src

    def test_total_internal_reflection_leaves_zero_alpha(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_refraction.comp")
        # TIR at entry and exit both write zero (no undefined transmission).
        assert "dot(dir1, dir1) < 1e-6" in src
        assert "dot(dir2, dir2) < 1e-6" in src
        idx = src.index("dot(dir1, dir1) < 1e-6")
        assert "vec4(0.0)" in src[idx:idx + 400]

    def test_foreground_leak_rejected(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_refraction.comp")
        # Depth disparity protection: only accept surfaces behind the glass.
        # Compares in view-space metres against the exit-point depth rather
        # than raw depth-buffer values, preventing foreground leaks.
        assert "behind = candDepth >= -exitPos.z - 1e-3" in src

    def test_no_stretched_miss(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_refraction.comp")
        assert "Never stretch a miss" in src


class TestPassOrdering:
    def test_trace_after_deferred_resolve(self):
        src = inspect.getsource(RenderPipeline.render_frame)
        resolve_idx = src.index("_run_deferred_resolve")
        trace_idx = src.index("ssrt_refraction_pass.execute")
        assert resolve_idx < trace_idx, "refraction must sample this frame's opaque scene"

    def test_composite_after_transparency(self):
        src = inspect.getsource(RenderPipeline.render_frame)
        water_idx = src.index("render_water")
        particle_idx = src.index("particle_pass.render")
        composite_idx = src.index("ssrt_refraction_composite_pass.execute")
        assert water_idx < composite_idx
        assert particle_idx < composite_idx

    def test_no_read_write_feedback(self):
        """The trace reads the HDR scene and writes only its own target."""
        from engine.gfx.passes.ssrt_refraction_pass import SSRTRefractionPass
        src = inspect.getsource(SSRTRefractionPass.execute)
        assert "base_hdr" in src
        assert "ssrt_refraction_texture" in src
        # The composite writes hdr_fbo; the trace never does.
        assert "hdr_fbo" not in src


class TestDemandDriven:
    def test_off_performs_no_dispatch(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        pipeline = RenderPipeline(ctx, config=_cfg(refraction=False))
        ecs = EntityManager(max_entities=8)
        _scene(ecs)
        try:
            _render(pipeline, ecs)
            assert "ssrt_refraction_texture" not in pipeline._graph_context.resources
            assert pipeline.ssrt_refraction_pass.resource_state.value == "ABSENT"
        finally:
            pipeline.destroy()

    def test_toggle_off_on_off(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        pipeline = RenderPipeline(ctx, config=_cfg())
        ecs = EntityManager(max_entities=8)
        _scene(ecs)
        try:
            _render(pipeline, ecs)
            first = pipeline.ssrt_refraction_pass.refraction_tex
            for enabled in (False, True, False, True):
                pipeline.config.ssrt_refraction = enabled
                pipeline.apply_config(pipeline.config)
                _render(pipeline, ecs, frames=2)
                expected = "ACTIVE" if enabled else "READY"
                assert pipeline.ssrt_refraction_pass.resource_state.value == expected
            assert pipeline.ssrt_refraction_pass.refraction_tex is first
        finally:
            pipeline.destroy()

    def test_resize_active_and_dormant(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        pipeline = RenderPipeline(ctx, config=_cfg())
        ecs = EntityManager(max_entities=8)
        _scene(ecs)
        try:
            _render(pipeline, ecs)
            pipeline.resize(640, 480)
            assert pipeline.ssrt_refraction_pass.refraction_tex.size == (
                pipeline.ssrt_refraction_pass.width,
                pipeline.ssrt_refraction_pass.height,
            )
            # Dormant resize must still track the new resolution.
            pipeline.config.ssrt_refraction = False
            pipeline.apply_config(pipeline.config)
            pipeline.resize(320, 240)
            assert pipeline.ssrt_refraction_pass.refraction_tex.size == (
                pipeline.ssrt_refraction_pass.width,
                pipeline.ssrt_refraction_pass.height,
            )
        finally:
            pipeline.destroy()


class TestForwardPlusPreserved:
    def test_water_and_particles_still_render(self):
        ctx = RenderContext.create_headless(width=320, height=240)
        pipeline = RenderPipeline(ctx, config=_cfg())
        ecs = EntityManager(max_entities=8)
        _scene(ecs)
        try:
            _render(pipeline, ecs)
            assert pipeline.water_pass is not None
            assert pipeline.particle_pass is not None
        finally:
            pipeline.destroy()

    def test_composite_does_not_replace_transparent_shading(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssrt_refraction_composite.frag")
        # It blends onto the existing base frame rather than replacing it.
        assert "mix(base.rgb, transmitted, a)" in src
