"""Stage 12 manual-validation blocker fixes.

Part A: every Stage 12 feature is discoverable and controllable from the F2
debug menu, and changes route through the runtime configuration path.

Part B: SSR reflections are temporally stable on a static scene (no waviness).
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from engine.core.ecs import EntityManager
from engine.debug.engine_tweaks import EngineTweaks, GBufferDebugMode
from engine.gfx.context import RenderContext
from engine.gfx.pipeline import RenderPipeline
from engine.gfx.quality_presets import RenderConfig


# ---------------------------------------------------------------------------
# Part A: F2 discoverability and routing
# ---------------------------------------------------------------------------

STAGE12_FIELDS = (
    "ssrt_ao_directional",
    "ssrt_ao_directional_strength",
    "ssrt_specular_occlusion",
    "ssrt_specular_occlusion_range",
    "ssrt_specular_occlusion_strength",
    "ssr_roughness_override_enabled",
    "ssr_roughness_override",
    "ssr_glossy_lobe_strength",
    "ssrt_contact_shadows",
    "ssrt_contact_shadow_distance",
    "ssrt_contact_shadow_steps",
    "ssrt_contact_shadow_thickness",
    "ssrt_contact_shadow_strength",
    "ssrt_contact_shadow_resolution_scale",
    "ssrt_refraction",
    "ssrt_refraction_ior",
    "ssrt_refraction_max_distance",
    "ssrt_refraction_steps",
    "ssrt_refraction_thickness",
    "ssrt_refraction_resolution_scale",
    "ssrt_refraction_transmission",
)


class TestF2ExposesStage12Controls:
    def test_every_field_exists_on_engine_tweaks(self):
        et = EngineTweaks()
        missing = [f for f in STAGE12_FIELDS if not hasattr(et, f)]
        assert not missing, f"EngineTweaks missing: {missing}"

    def test_every_field_is_in_slots(self):
        slots = EngineTweaks.__slots__
        missing = [f for f in STAGE12_FIELDS if f not in slots]
        assert not missing, f"__slots__ missing: {missing}"

    def test_f2_panel_renders_each_control(self):
        """The rendered F2 UI source must contain a widget for each feature."""
        src = inspect.getsource(
            __import__(
                "engine.debug.debug_menu", fromlist=["DebugMenu"]
            ).DebugMenu._render_f2_graphics
        )
        required_labels = (
            "Directional AO (bent normal)",
            "Specular Occlusion",
            "Roughness Debug Override",
            "Glossy Lobe Strength",
            "Contact Shadows",
            "Refraction",
        )
        missing = [lbl for lbl in required_labels if lbl not in src]
        assert not missing, f"F2 panel missing controls: {missing}"

    def test_f2_controls_are_grouped_under_ssrt(self):
        src = inspect.getsource(
            __import__(
                "engine.debug.debug_menu", fromlist=["DebugMenu"]
            ).DebugMenu._render_f2_graphics
        )
        for header in (
            "SSRT Directional AO (Stage 12.2)",
            "SSRT Specular Occlusion (Stage 12.3)",
            "SSRT Reflections (Stage 12.4)",
            "SSRT Contact Shadows (Stage 12.5)",
            "SSRT Refraction (Stage 12.6)",
        ):
            assert header in src, f"missing group header: {header}"

    def test_debug_views_registered(self):
        assert GBufferDebugMode.SSRT_DIRECTION == 33
        assert GBufferDebugMode.SSRT_SPECULAR_VISIBILITY == 34
        assert GBufferDebugMode.SSRT_CONTACT_SHADOW == 35


class TestF2RoutesThroughRuntimeConfig:
    def test_apply_to_pipeline_writes_every_field(self):
        et = EngineTweaks()
        et.ssrt_ao_directional = True
        et.ssrt_ao_directional_strength = 0.75
        et.ssrt_specular_occlusion = True
        et.ssrt_specular_occlusion_range = 2.0
        et.ssrt_specular_occlusion_strength = 0.6
        et.ssr_roughness_override_enabled = True
        et.ssr_roughness_override = 0.3
        et.ssr_glossy_lobe_strength = 0.8
        et.ssrt_contact_shadows = True
        et.ssrt_contact_shadow_distance = 1.2
        et.ssrt_contact_shadow_steps = 24
        et.ssrt_contact_shadow_thickness = 0.08
        et.ssrt_contact_shadow_strength = 0.7
        et.ssrt_refraction = True
        et.ssrt_refraction_ior = 1.6
        et.ssrt_refraction_transmission = 0.9
        et.ssrt_refraction_max_distance = 12.0
        et.ssrt_refraction_thickness = 0.35

        cfg = RenderConfig()
        et.csm_cascade_distances = (10.0, 25.0, 50.0, 100.0)

        class _Stub:
            def __init__(self, c):
                self.config = c

            def apply_config(self, c):
                self.config = c

        stub = _Stub(cfg)
        et.apply_to_pipeline(stub, force=True)
        c = stub.config

        assert c.ssrt_ao_directional is True
        assert abs(c.ssrt_ao_directional_strength - 0.75) < 1e-6
        assert c.ssrt_specular_occlusion is True
        assert abs(c.ssrt_specular_occlusion_range - 2.0) < 1e-6
        assert abs(c.ssrt_specular_occlusion_strength - 0.6) < 1e-6
        assert c.ssr_roughness_override_enabled is True
        assert abs(c.ssr_roughness_override - 0.3) < 1e-6
        assert abs(c.ssr_glossy_lobe_strength - 0.8) < 1e-6
        assert c.ssrt_contact_shadows is True
        assert abs(c.ssrt_contact_shadow_distance - 1.2) < 1e-6
        assert c.ssrt_contact_shadow_steps == 24
        assert abs(c.ssrt_contact_shadow_thickness - 0.08) < 1e-6
        assert abs(c.ssrt_contact_shadow_strength - 0.7) < 1e-6
        assert c.ssrt_refraction is True
        assert abs(c.ssrt_refraction_ior - 1.6) < 1e-6
        assert abs(c.ssrt_refraction_transmission - 0.9) < 1e-6
        assert abs(c.ssrt_refraction_max_distance - 12.0) < 1e-6
        assert abs(c.ssrt_refraction_thickness - 0.35) < 1e-6

    def test_sync_from_config_roundtrip(self):
        cfg = RenderConfig()
        cfg.ssrt_contact_shadows = True
        cfg.ssrt_contact_shadow_steps = 40
        cfg.ssrt_refraction = True
        cfg.ssrt_refraction_ior = 1.7
        et = EngineTweaks()
        et.sync_from_config(cfg)
        assert et.ssrt_contact_shadows is True
        assert et.ssrt_contact_shadow_steps == 40
        assert et.ssrt_refraction is True
        assert abs(et.ssrt_refraction_ior - 1.7) < 1e-6

    def test_to_dict_from_dict_roundtrip(self):
        et = EngineTweaks()
        et.ssrt_contact_shadows = True
        et.ssrt_contact_shadow_steps = 33
        et.ssrt_refraction_ior = 1.42
        data = et.to_dict()
        assert "ssrt_contact_shadows" in data
        et2 = EngineTweaks()
        et2.from_dict(data)
        assert et2.ssrt_contact_shadows is True
        assert et2.ssrt_contact_shadow_steps == 33
        assert abs(et2.ssrt_refraction_ior - 1.42) < 1e-6

    def test_f2_toggles_activate_all_families(self):
        """End-to-end: F2 tweaks -> pipeline -> active SSRT plan."""
        cfg = RenderConfig()
        cfg.gi_mode = "OFF"
        cfg.ao_mode = "SSRT"
        cfg.ssr_enabled = True
        ctx = RenderContext.create_headless(width=320, height=240)
        pipeline = RenderPipeline(ctx, config=cfg)
        et = EngineTweaks()
        et.sync_from_config(pipeline.config)
        et.csm_cascade_distances = (10.0, 25.0, 50.0, 100.0)
        et.ssrt_ao_directional = True
        et.ssrt_specular_occlusion = True
        et.ssrt_contact_shadows = True
        et.ssrt_refraction = True
        try:
            et.apply_to_pipeline(pipeline, force=True)
            ecs = EntityManager(max_entities=8)
            ecs.create_entity(position=(0.0, 0.0, -4.0), scale=(6.0, 6.0, 0.2), color=(0.1, 0.85, 0.25))
            ecs.create_entity(
                position=(0.0, 0.0, 0.0), scale=(1.6, 1.6, 0.3),
                color=(0.92, 0.96, 1.0), roughness=0.05, is_transmissive=True,
            )
            for i in range(3):
                pipeline.render_frame(
                    ecs=ecs, camera_pos=(0.0, 0.0, 7.0),
                    camera_target=(0.0, 0.0, 0.0), time_elapsed=0.016 * (i + 1),
                )
            families = pipeline._active_ssrt_plan.family_states()
            assert families["diffuse"] is True
            assert families["specular"] is True
            assert families["directed"] is True
            assert families["refraction"] is True
            assert pipeline.amrgi_pass.direction_state.value == "ACTIVE"
            assert pipeline.ssr_pass.spec_vis_state.value == "ACTIVE"
            assert pipeline.ssrt_contact_shadow_pass.resource_state.value == "ACTIVE"
            assert pipeline.ssrt_refraction_pass.resource_state.value == "ACTIVE"
        finally:
            pipeline.destroy()


# ---------------------------------------------------------------------------
# Part B: SSR temporal stability (no waviness)
# ---------------------------------------------------------------------------


def _static_scene(ecs: EntityManager) -> None:
    ecs.create_entity(
        position=(0.0, -1.0, 0.0), scale=(12.0, 0.2, 12.0),
        color=(0.5, 0.5, 0.5), roughness=0.9,
    )
    ecs.create_entity(
        position=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0),
        color=(0.9, 0.9, 0.9), roughness=0.35, metallic=1.0,
    )
    ecs.create_entity(position=(2.0, 0.5, -1.0), scale=(0.8, 0.8, 0.8), color=(0.2, 0.8, 0.3))


def _ssr_frame_delta(temporal: bool, filter_mode: int, glossy: float) -> float:
    cfg = RenderConfig()
    cfg.gi_mode = "OFF"
    cfg.ao_mode = "OFF"
    cfg.ssr_enabled = True
    cfg.ssr_temporal_enabled = temporal
    cfg.ssr_filter_mode = filter_mode
    cfg.ssr_glossy_lobe_strength = glossy
    ctx = RenderContext.create_headless(width=320, height=240)
    pipeline = RenderPipeline(ctx, config=cfg)
    ecs = EntityManager(max_entities=8)
    _static_scene(ecs)
    try:
        for i in range(20):
            pipeline.render_frame(
                ecs=ecs, camera_pos=(0.0, 2.0, 5.0),
                camera_target=(0.0, 0.0, 0.0), time_elapsed=0.016 * i,
            )
        frames = []
        for i in range(6):
            pipeline.render_frame(
                ecs=ecs, camera_pos=(0.0, 2.0, 5.0),
                camera_target=(0.0, 0.0, 0.0), time_elapsed=0.016 * (20 + i),
            )
            frames.append(
                np.frombuffer(
                    pipeline.ssr_pass.raw_ssr_tex.read(), dtype=np.float16
                ).reshape(240, 320, 4).astype(np.float32)
            )
        deltas = [np.abs(frames[i + 1] - frames[i]).mean() for i in range(len(frames) - 1)]
        return float(np.mean(deltas))
    finally:
        pipeline.destroy()


class TestSSRIsTemporallyStable:
    def test_glossy_lobe_has_no_time_term(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssr.frag")
        # The glossy lobe block must not reference the frame time.
        start = src.index("if (roughness > 0.02 && u_GlossyLobeStrength > 0.0)")
        end = src.index("// If reflection ray points towards the surface", start)
        block = src[start:end]
        assert "u_CameraPos_Time" not in block, "glossy lobe still varies with time"

    def test_jitter_is_gated_by_temporal(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssr.frag")
        assert "u_TemporalJitterEnabled" in src
        # The jitter offset is inside the temporal-enabled branch only.
        idx_gate = src.index("if (u_TemporalJitterEnabled != 0)")
        idx_seq = src.index("u_JitterFrame", idx_gate)
        assert idx_gate < idx_seq

    def test_jitter_uses_bounded_sequence_not_wall_clock(self):
        """The sub-texel jitter must advance through a bounded sequence and lock.

        A continuously advancing (time-based) offset never converges, so a
        static reflection flows forever. The offset must be driven by a frame
        counter that saturates, never by the wall clock.
        """
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssr.frag")
        start = src.index("if (u_TemporalJitterEnabled != 0)")
        end = src.index("}", src.index("jitter = fract", start))
        block = src[start:end]
        assert "u_CameraPos_Time" not in block, "jitter still driven by wall clock"
        assert "u_JitterFrame" in block
        assert "u_JitterSequenceLength" in block

    def test_static_scene_is_pixel_identical_without_temporal(self):
        """A static scene must produce byte-identical SSR frames."""
        delta = _ssr_frame_delta(temporal=False, filter_mode=0, glossy=1.0)
        assert delta == 0.0, f"static SSR still changes frame-to-frame: {delta}"

    def test_glossy_lobe_no_longer_causes_waviness(self):
        """Glossy reflections must not flow on a static scene."""
        delta = _ssr_frame_delta(temporal=False, filter_mode=0, glossy=1.0)
        assert delta < 1e-6

    def test_temporal_mode_converges_not_oscillates(self):
        """With temporal on, the final frame must be stable (converged)."""
        cfg = RenderConfig()
        cfg.gi_mode = "OFF"
        cfg.ao_mode = "OFF"
        cfg.ssr_enabled = True
        cfg.ssr_temporal_enabled = True
        cfg.ssr_filter_mode = 1
        cfg.ssr_glossy_lobe_strength = 1.0
        ctx = RenderContext.create_headless(width=320, height=240)
        pipeline = RenderPipeline(ctx, config=cfg)
        ecs = EntityManager(max_entities=8)
        _static_scene(ecs)
        try:
            for i in range(30):
                pipeline.render_frame(
                    ecs=ecs, camera_pos=(0.0, 2.0, 5.0),
                    camera_target=(0.0, 0.0, 0.0), time_elapsed=0.016 * i,
                )
            frames = []
            for i in range(6):
                pipeline.render_frame(
                    ecs=ecs, camera_pos=(0.0, 2.0, 5.0),
                    camera_target=(0.0, 0.0, 0.0), time_elapsed=0.016 * (30 + i),
                )
                hdr = pipeline.post_process.hdr_fbo.color_attachments[0]
                frames.append(
                    np.frombuffer(hdr.read(), dtype=np.float16).reshape(240, 320, 4).astype(np.float32)
                )
            deltas = [np.abs(frames[i + 1] - frames[i]).mean() for i in range(len(frames) - 1)]
            # The final composited frame must be visually stable.
            assert float(np.mean(deltas)) < 1e-3
        finally:
            pipeline.destroy()

    def test_mirror_surface_unaffected_by_lobe(self):
        """A mirror (roughness < 0.02) must skip the lobe entirely."""
        from engine.gfx.shader_utils import load_shader
        src = load_shader("ssr.frag")
        assert "if (roughness > 0.02 && u_GlossyLobeStrength > 0.0)" in src


# ---------------------------------------------------------------------------
# Part 3/4: debug view semantics and effect integration
# ---------------------------------------------------------------------------


def _render_debug_view(debug_id: int, *, ssr: bool, spec_occ: bool, contact: bool,
                       frames: int = 8) -> np.ndarray:
    cfg = RenderConfig()
    cfg.gi_mode = "OFF"
    cfg.ao_mode = "OFF"
    cfg.ssr_enabled = ssr
    cfg.ssrt_specular_occlusion = spec_occ
    cfg.ssrt_contact_shadows = contact
    cfg.aa_mode = "OFF"
    cfg.bloom_enabled = False
    cfg.particles_enabled = False
    cfg.debug_gbuffer = debug_id
    ctx = RenderContext.create_headless(width=320, height=240)
    pipeline = RenderPipeline(ctx, config=cfg)
    ecs = EntityManager(max_entities=16)
    _static_scene(ecs)
    try:
        for i in range(frames):
            pipeline.render_frame(
                ecs=ecs, camera_pos=(0.0, 2.0, 5.0),
                camera_target=(0.0, 0.0, 0.0), time_elapsed=0.016 * (i + 1),
            )
        return np.frombuffer(
            pipeline.post_process.final_fbo.color_attachments[0].read(), dtype=np.uint8
        ).reshape(240, 320, 4).copy()
    finally:
        pipeline.destroy()


class TestDebugViewSemantics:
    def test_visibility_views_have_distinct_ids(self):
        assert GBufferDebugMode.SSRT_SPECULAR_VISIBILITY == 34
        assert GBufferDebugMode.SSRT_CONTACT_SHADOW == 35
        assert GBufferDebugMode.SSRT_SPECULAR_VISIBILITY != GBufferDebugMode.SSRT_CONTACT_SHADOW

    def test_visibility_views_use_distinct_samplers_and_units(self):
        from engine.gfx.shader_utils import load_shader
        src = load_shader("deferred_resolve.frag")
        assert "layout (binding = 25) uniform sampler2D u_SSRTSpecularVisibility;" in src
        assert "layout (binding = 26) uniform sampler2D u_SSRTContactShadowVisibility;" in src

    def test_visibility_views_bind_distinct_texture_objects(self):
        cfg = RenderConfig()
        cfg.gi_mode = "OFF"
        cfg.ao_mode = "OFF"
        cfg.ssr_enabled = True
        cfg.ssrt_specular_occlusion = True
        cfg.ssrt_contact_shadows = True
        cfg.aa_mode = "OFF"
        cfg.bloom_enabled = False
        cfg.particles_enabled = False
        ctx = RenderContext.create_headless(width=320, height=240)
        pipeline = RenderPipeline(ctx, config=cfg)
        ecs = EntityManager(max_entities=16)
        _static_scene(ecs)
        try:
            for i in range(6):
                pipeline.render_frame(
                    ecs=ecs, camera_pos=(0.0, 2.0, 5.0),
                    camera_target=(0.0, 0.0, 0.0), time_elapsed=0.016 * (i + 1),
                )
            res = pipeline._graph_context.resources
            spec = res.get("ssrt_specular_visibility_raw")
            contact = res.get("ssrt_contact_shadow_visibility")
            assert spec is not None and contact is not None
            assert spec.glo != contact.glo
        finally:
            pipeline.destroy()

    def test_visibility_views_are_not_depth(self):
        """Visibility views must not be a copy of the depth buffer."""
        from engine.gfx.shader_utils import load_shader
        src = load_shader("deferred_resolve.frag")
        start = src.index("} else if (u_GBufferDebug == 34) {")
        end = src.index("} else if (u_GBufferDebug == 35) {", start)
        block = src[start:end]
        assert "u_GBufferDepth" not in block
        assert "u_SSRTSpecularVisibility" in block

    def test_inactive_visibility_views_are_neutral_white(self):
        """With no visibility resource the view must read white (open), not black."""
        img = _render_debug_view(34, ssr=False, spec_occ=False, contact=False)
        assert float(img[..., :3].mean()) > 250.0
        img = _render_debug_view(35, ssr=False, spec_occ=False, contact=False)
        assert float(img[..., :3].mean()) > 250.0

    def test_debug_views_bypass_post_resolve_compositing(self):
        """A debug view must be identical whether SSR is on or off."""
        off = _render_debug_view(34, ssr=False, spec_occ=True, contact=True)
        on = _render_debug_view(34, ssr=True, spec_occ=True, contact=True)
        assert np.array_equal(off, on), "post-resolve passes overwrote the debug view"

    def test_visibility_views_differ_in_controlled_scene(self):
        v34 = _render_debug_view(34, ssr=True, spec_occ=True, contact=True)
        v35 = _render_debug_view(35, ssr=True, spec_occ=True, contact=True)
        diff = np.abs(v34[..., :3].astype(np.float32) - v35[..., :3].astype(np.float32))
        assert float(diff.max()) > 10.0, "specular visibility and contact shadow look identical"


class TestEffectIntegration:
    def _render_lit(self, *, spec_occ: bool, contact: bool) -> np.ndarray:
        cfg = RenderConfig()
        cfg.gi_mode = "OFF"
        cfg.ao_mode = "OFF"
        cfg.ssr_enabled = True
        cfg.ssrt_specular_occlusion = spec_occ
        cfg.ssrt_contact_shadows = contact
        cfg.ssrt_specular_occlusion_range = 2.0
        cfg.aa_mode = "OFF"
        cfg.bloom_enabled = False
        cfg.particles_enabled = False
        cfg.debug_gbuffer = 0
        ctx = RenderContext.create_headless(width=320, height=240)
        pipeline = RenderPipeline(ctx, config=cfg)
        ecs = EntityManager(max_entities=16)
        _static_scene(ecs)
        try:
            for i in range(10):
                pipeline.render_frame(
                    ecs=ecs, camera_pos=(0.0, 2.0, 5.0),
                    camera_target=(0.0, 0.0, 0.0), time_elapsed=0.016 * (i + 1),
                )
            return np.frombuffer(
                pipeline.post_process.hdr_fbo.color_attachments[0].read(), dtype=np.float16
            ).reshape(240, 320, 4).astype(np.float32).copy()
        finally:
            pipeline.destroy()

    def test_specular_occlusion_changes_only_localized_region(self):
        base = self._render_lit(spec_occ=False, contact=False)
        on = self._render_lit(spec_occ=True, contact=False)
        diff = np.abs(base[..., :3] - on[..., :3]).max(axis=2)
        changed = float((diff > 0.002).mean() * 100.0)
        # Localized: a small fraction of the frame, never a global darkening.
        assert changed < 25.0

    def test_contact_shadows_do_not_globally_darken(self):
        base = self._render_lit(spec_occ=False, contact=False)
        on = self._render_lit(spec_occ=False, contact=True)
        # Mean luminance must not drop globally.
        assert float(on[..., :3].mean()) >= float(base[..., :3].mean()) - 1e-4


# ---------------------------------------------------------------------------
# Part 5-9: SSR stability with temporal accumulation
# ---------------------------------------------------------------------------


class TestSSRTemporalConvergence:
    def test_temporal_converges_to_stable_frames(self):
        """With temporal on, a static scene must converge, not oscillate."""
        cfg = RenderConfig()
        cfg.gi_mode = "OFF"
        cfg.ao_mode = "OFF"
        cfg.ssr_enabled = True
        cfg.ssr_temporal_enabled = True
        cfg.ssr_filter_mode = 1
        cfg.aa_mode = "OFF"
        cfg.bloom_enabled = False
        cfg.particles_enabled = False
        ctx = RenderContext.create_headless(width=320, height=240)
        pipeline = RenderPipeline(ctx, config=cfg)
        ecs = EntityManager(max_entities=8)
        _static_scene(ecs)
        try:
            for i in range(40):
                pipeline.render_frame(
                    ecs=ecs, camera_pos=(0.0, 2.0, 5.0),
                    camera_target=(0.0, 0.0, 0.0), time_elapsed=0.016 * (i + 1),
                )
            frames = []
            for i in range(6):
                pipeline.render_frame(
                    ecs=ecs, camera_pos=(0.0, 2.0, 5.0),
                    camera_target=(0.0, 0.0, 0.0), time_elapsed=0.016 * (40 + i),
                )
                frames.append(
                    np.frombuffer(
                        pipeline.ssr_pass.raw_ssr_tex.read(), dtype=np.float16
                    ).reshape(240, 320, 4).astype(np.float32)
                )
            deltas = [np.abs(frames[i + 1] - frames[i]).mean() for i in range(len(frames) - 1)]
            assert float(np.mean(deltas)) < 1e-4, "temporal SSR still drifts on a static scene"
        finally:
            pipeline.destroy()

    def test_jitter_sequence_resets_on_history_invalidation(self):
        cfg = RenderConfig()
        cfg.gi_mode = "OFF"
        cfg.ao_mode = "OFF"
        cfg.ssr_enabled = True
        cfg.ssr_temporal_enabled = True
        ctx = RenderContext.create_headless(width=320, height=240)
        pipeline = RenderPipeline(ctx, config=cfg)
        ecs = EntityManager(max_entities=8)
        _static_scene(ecs)
        try:
            for i in range(20):
                pipeline.render_frame(
                    ecs=ecs, camera_pos=(0.0, 2.0, 5.0),
                    camera_target=(0.0, 0.0, 0.0), time_elapsed=0.016 * (i + 1),
                )
            assert pipeline.ssr_pass._jitter_frame > 0
            pipeline.ssr_pass.invalidate_history()
            assert pipeline.ssr_pass._jitter_frame == 0
        finally:
            pipeline.destroy()

    def test_jitter_sequence_saturates(self):
        cfg = RenderConfig()
        cfg.gi_mode = "OFF"
        cfg.ao_mode = "OFF"
        cfg.ssr_enabled = True
        cfg.ssr_temporal_enabled = True
        ctx = RenderContext.create_headless(width=320, height=240)
        pipeline = RenderPipeline(ctx, config=cfg)
        ecs = EntityManager(max_entities=8)
        _static_scene(ecs)
        try:
            for i in range(40):
                pipeline.render_frame(
                    ecs=ecs, camera_pos=(0.0, 2.0, 5.0),
                    camera_target=(0.0, 0.0, 0.0), time_elapsed=0.016 * (i + 1),
                )
            assert pipeline.ssr_pass._jitter_frame == pipeline.ssr_pass._jitter_sequence_length
        finally:
            pipeline.destroy()
