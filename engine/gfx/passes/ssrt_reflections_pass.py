"""SSRT-Reflections Pass for PyMordial Engine.

Ray-marches reflected view vectors against the G-Buffer depth buffer in view space
with sub-texel IGN jitter, adaptive thickness, binary search refinement, and
roughness-guided edge-preserving bilateral blur. This is the active SSRT
specular reflection effect (formerly "SSR").
"""

from __future__ import annotations

import moderngl
import numpy as np

from engine.gfx.render_graph import RenderGraphContext, RenderPass
from engine.gfx.shader_utils import get_shader_dir, load_shader
from engine.gfx.ssrt_plan import SSRTPlan, SSRTResourceState, resolve_ssrt_plan

SHADER_DIR = get_shader_dir()


class SSRTReflectionsPass(RenderPass):
    """Computes screen-space specular reflections with edge-preserving bilateral blur.

    Stage 11: the specular resource bundle (raw/blur targets, their framebuffers
    and the temporal history ping-pong) is demand-driven. It is ``ABSENT`` until
    SSRT-Reflections is first enabled, ``ACTIVE`` while the active SSRT plan
    requires specular transport, and ``READY`` (retained, never written) after
    reflections are disabled.
    """

    def __init__(
        self,
        ctx: moderngl.Context,
        width: int,
        height: int,
        resolution_scale: float = 0.5,
        plan: SSRTPlan | None = None,
    ) -> None:
        super().__init__(name="SSRTReflectionsPass", enabled=True)
        self.ctx = ctx
        # Observable backend state: what was requested vs what actually ran.
        self.requested_backend = "SSRT-Reflections"
        self.active_backend = "SSRT-Reflections"
        self.fallback_reason: str | None = None
        self.resolution_scale = min(max(resolution_scale, 0.25), 1.0)
        self.width = max(int(round(width * self.resolution_scale)), 1)
        self.height = max(int(round(height * self.resolution_scale)), 1)

        self.black_fallback = self.ctx.texture((1, 1), 4, data=b"\x00" * 8, dtype="f2")
        # Neutral "fully visible" fallback for visibility debug views. A missing
        # visibility resource means "no occlusion evidence", which must read as
        # white (open), never black (occluded).
        self.white_fallback = self.ctx.texture(
            (1, 1), 4, data=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float16).tobytes(), dtype="f2"
        )

        # Stage 11: demand-driven specular bundle. ``plan=None`` preserves the
        # historical eager allocation for direct construction in tests/tooling.
        self.raw_reflections_tex = None
        self.blur_reflections_tex = None
        self.hist_a = None
        self.hist_b = None
        self.spec_vis_tex = None
        self.spec_vis_state = SSRTResourceState.ABSENT
        self.spec_vis_filtered_tex = None
        self.spec_vis_filtered_fbo = None
        self.spec_vis_fbo = None
        self.spec_dir_tex = None
        self.raw_mrt_fbo = None
        self.resource_state = SSRTResourceState.ABSENT
        if plan is None:
            self._allocate_bundle()
            self.resource_state = SSRTResourceState.ACTIVE
        else:
            self._apply_plan(plan)

        # 2. Compile Shaders
        quad_vert = load_shader("fullscreen_quad.vert")
        ssr_frag = load_shader("ssrt_reflections.frag")
        blur_frag = load_shader("ssrt_reflections_blur.frag")
        temporal_frag = load_shader("ssrt_reflections_temporal.frag")

        self.prog = self.ctx.program(vertex_shader=quad_vert, fragment_shader=ssr_frag)
        self.vao = self.ctx.vertex_array(self.prog, [])

        self.blur_prog = self.ctx.program(vertex_shader=quad_vert, fragment_shader=blur_frag)
        self.blur_vao = self.ctx.vertex_array(self.blur_prog, [])

        self.temporal_prog = self.ctx.program(vertex_shader=quad_vert, fragment_shader=temporal_frag)
        self.temporal_vao = self.ctx.vertex_array(self.temporal_prog, [])

        # Stage 12.3 repair: geometry-aware filter for the raw specular visibility.
        vis_filter_frag = load_shader("ssrt_specular_visibility_filter.frag")
        self.vis_filter_prog = self.ctx.program(vertex_shader=quad_vert, fragment_shader=vis_filter_frag)
        self.vis_filter_vao = self.ctx.vertex_array(self.vis_filter_prog, [])
        self._u_vf_texel = self.vis_filter_prog.get("u_TexelSize", None)
        self._u_vf_depth_sigma = self.vis_filter_prog.get("u_DepthSigma", None)
        self._u_vf_normal_power = self.vis_filter_prog.get("u_NormalPower", None)

        self._u_steps = self.prog.get("u_SSR_Steps", None)
        self._u_max_dist = self.prog.get("u_SSR_MaxDistance", None)
        self._u_thickness = self.prog.get("u_SSR_Thickness", None)
        self._u_max_rough = self.prog.get("u_SSR_MaxRoughness", None)
        self._u_target_res = self.prog.get("u_TargetResolution", None)
        self._u_spec_vis_requested = self.prog.get("u_SpecularVisibilityRequested", None)
        self._u_spec_occ_range = self.prog.get("u_SpecularOcclusionRange", None)
        self._u_rough_override_enabled = self.prog.get("u_RoughnessOverrideEnabled", None)
        self._u_rough_override = self.prog.get("u_RoughnessOverride", None)
        self._u_glossy_lobe = self.prog.get("u_GlossyLobeStrength", None)
        self._u_temporal_jitter = self.prog.get("u_TemporalJitterEnabled", None)
        self._u_jitter_frame = self.prog.get("u_JitterFrame", None)
        self._u_jitter_seq_len = self.prog.get("u_JitterSequenceLength", None)
        self._target_res_tuple = (float(self.width), float(self.height))

        self._u_blur_dir = self.blur_prog.get("u_BlurDirection", None)
        self._blur_dir_h = (1.0 / self.width, 0.0)
        self._blur_dir_v = (0.0, 1.0 / self.height)

        self._u_t_hist_valid = self.temporal_prog.get("u_HistoryValid", None)
        self._u_t_hist_weight = self.temporal_prog.get("u_HistoryWeight", None)
        self._u_t_hist_weight_rough = self.temporal_prog.get("u_HistoryWeightRough", None)
        self._u_t_depth_thresh = self.temporal_prog.get("u_DepthThreshold", None)
        self._u_t_normal_thresh = self.temporal_prog.get("u_NormalThreshold", None)
        self._u_t_miss_fade = self.temporal_prog.get("u_MissFade", None)
        self._u_t_ssr_res = self.temporal_prog.get("u_SSRResolution", None)

    @property
    def reflections_tex(self) -> moderngl.Texture:
        """Exposes the primary SSRT-Reflections texture for tests/tooling."""
        return self.raw_reflections_tex

    # ------------------------------------------------------------------
    # Stage 11: demand-driven specular bundle
    # ------------------------------------------------------------------

    def _clear_tex(self, tex: moderngl.Texture, r: float, g: float, b: float, a: float) -> None:
        """Clears a texture to a neutral value via a throwaway framebuffer."""
        fbo = self.ctx.framebuffer(color_attachments=[tex])
        try:
            fbo.clear(r, g, b, a)
        finally:
            fbo.release()

    def _allocate_bundle(self) -> None:
        """Allocates the specular trace/blur/history bundle and clears it."""
        self.raw_reflections_tex = self.ctx.texture((self.width, self.height), 4, dtype="f2")
        self.raw_reflections_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.raw_reflections_tex.repeat_x = False
        self.raw_reflections_tex.repeat_y = False

        self.blur_reflections_tex = self.ctx.texture((self.width, self.height), 4, dtype="f2")
        self.blur_reflections_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.blur_reflections_tex.repeat_x = False
        self.blur_reflections_tex.repeat_y = False

        self.raw_fbo = self.ctx.framebuffer(color_attachments=[self.raw_reflections_tex])
        self.blur_fbo = self.ctx.framebuffer(color_attachments=[self.blur_reflections_tex])

        # Stage 12.3: specular visibility target (RG16F) and the MRT framebuffer
        # used when specular occlusion is active. Allocated only on demand.
        self.spec_vis_tex = None
        self.spec_vis_fbo = None
        self.spec_vis_filtered_tex = None
        self.spec_vis_filtered_fbo = None
        self.spec_dir_tex = None
        self.raw_mrt_fbo = None

        self.hist_a = self.ctx.texture((self.width, self.height), 4, dtype="f2")
        self.hist_b = self.ctx.texture((self.width, self.height), 4, dtype="f2")
        for t in (self.hist_a, self.hist_b):
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = False
            t.repeat_y = False
        self.hist_fbo_a = self.ctx.framebuffer(color_attachments=[self.hist_a])
        self.hist_fbo_b = self.ctx.framebuffer(color_attachments=[self.hist_b])
        self._read_hist = self.hist_a
        self._write_hist = self.hist_b
        self._write_hist_fbo = self.hist_fbo_b
        self._history_valid = False
        # Bounded jitter sequence: advances while history is still converging,
        # then locks so a static reflection stops drifting.
        self._jitter_frame = 0
        self._jitter_sequence_length = 16

        # Neutral value: zero reflected radiance, zero confidence.
        for t in (self.raw_reflections_tex, self.blur_reflections_tex, self.hist_a, self.hist_b):
            self._clear_tex(t, 0.0, 0.0, 0.0, 0.0)

        self._blur_dir_h = (1.0 / self.width, 0.0)
        self._blur_dir_v = (0.0, 1.0 / self.height)

    def _release_bundle(self) -> None:
        self.raw_fbo.release()
        self.blur_fbo.release()
        self.raw_reflections_tex.release()
        self.blur_reflections_tex.release()
        self.hist_fbo_a.release()
        self.hist_fbo_b.release()
        self.hist_a.release()
        self.hist_b.release()
        self.raw_reflections_tex = None
        self.blur_reflections_tex = None
        self.hist_a = None
        self.hist_b = None

    # ------------------------------------------------------------------
    # Stage 12.3: specular visibility (specular occlusion)
    # ------------------------------------------------------------------

    def _create_spec_vis_target(self) -> None:
        """Allocates the RGBA16F specular visibility target and its MRT framebuffer.

        Channel layout (see ssrt_reflections.frag): R=visibility, G=distance, B=validity,
        A=roughness. A second RGBA16F target holds the spatially filtered
        visibility that the deferred resolve actually consumes, so raw sparse
        per-pixel trace results never multiply directly into the final specular.
        """
        self.spec_vis_tex = self.ctx.texture((self.width, self.height), 4, dtype="f2")
        self.spec_vis_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.spec_vis_tex.repeat_x = False
        self.spec_vis_tex.repeat_y = False
        self._clear_tex(self.spec_vis_tex, 1.0, 0.0, 0.0, 0.0)
        self.spec_vis_fbo = self.ctx.framebuffer(color_attachments=[self.spec_vis_tex])

        # Specular reflection direction (RGBA16F): RG = octahedral view dir, B = validity.
        self.spec_dir_tex = self.ctx.texture((self.width, self.height), 4, dtype="f2")
        self.spec_dir_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.spec_dir_tex.repeat_x = False
        self.spec_dir_tex.repeat_y = False
        self._clear_tex(self.spec_dir_tex, 0.5, 0.5, 0.0, 0.0)

        self.raw_mrt_fbo = self.ctx.framebuffer(
            color_attachments=[self.raw_reflections_tex, self.spec_vis_tex, self.spec_dir_tex]
        )

        # Filtered visibility (consumed by the deferred resolve).
        self.spec_vis_filtered_tex = self.ctx.texture((self.width, self.height), 4, dtype="f2")
        self.spec_vis_filtered_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.spec_vis_filtered_tex.repeat_x = False
        self.spec_vis_filtered_tex.repeat_y = False
        self._clear_tex(self.spec_vis_filtered_tex, 1.0, 0.0, 0.0, 0.0)
        self.spec_vis_filtered_fbo = self.ctx.framebuffer(
            color_attachments=[self.spec_vis_filtered_tex]
        )

    def _release_spec_vis_target(self) -> None:
        if self.raw_mrt_fbo is not None:
            self.raw_mrt_fbo.release()
        if self.spec_vis_fbo is not None:
            self.spec_vis_fbo.release()
        if self.spec_vis_tex is not None:
            self.spec_vis_tex.release()
        if self.spec_vis_filtered_fbo is not None:
            self.spec_vis_filtered_fbo.release()
        if self.spec_vis_filtered_tex is not None:
            self.spec_vis_filtered_tex.release()
        if self.spec_dir_tex is not None:
            self.spec_dir_tex.release()
        self.raw_mrt_fbo = None
        self.spec_vis_fbo = None
        self.spec_vis_tex = None
        self.spec_vis_filtered_fbo = None
        self.spec_vis_filtered_tex = None
        self.spec_dir_tex = None

    def _apply_spec_vis_plan(self, plan: SSRTPlan) -> None:
        if plan.needs_specular_visibility:
            if self.spec_vis_state is SSRTResourceState.ABSENT:
                self._create_spec_vis_target()
            self.spec_vis_state = SSRTResourceState.ACTIVE
        elif self.spec_vis_state is SSRTResourceState.ACTIVE:
            self.spec_vis_state = SSRTResourceState.READY

    def _apply_plan(self, plan: SSRTPlan) -> None:
        """Reconciles the specular bundle with the plan's requirements."""
        if plan.needs_specular_bundle:
            if self.resource_state is SSRTResourceState.ABSENT:
                self._allocate_bundle()
            self.resource_state = SSRTResourceState.ACTIVE
        elif self.resource_state is SSRTResourceState.ACTIVE:
            self.resource_state = SSRTResourceState.READY
            # Dormant history must not be reprojected on reactivation.
            self._history_valid = False
        self._apply_spec_vis_plan(plan)

    def apply_plan(self, plan: SSRTPlan) -> None:
        """Public entry point for the pipeline's atomic plan activation."""
        self._apply_plan(plan)

    def resize(self, width: int, height: int, resolution_scale: float | None = None) -> None:
        new_scale = self.resolution_scale if resolution_scale is None else min(max(float(resolution_scale), 0.25), 1.0)
        new_w = max(int(round(width * new_scale)), 1)
        new_h = max(int(round(height * new_scale)), 1)
        if new_w == self.width and new_h == self.height and new_scale == self.resolution_scale:
            return

        self.resolution_scale = new_scale
        self.width = new_w
        self.height = new_h
        self._target_res_tuple = (float(self.width), float(self.height))

        # An ABSENT bundle stays ABSENT: a resize must not allocate a family
        # that was never enabled.
        if self.resource_state is SSRTResourceState.ABSENT:
            self._blur_dir_h = (1.0 / self.width, 0.0)
            self._blur_dir_v = (0.0, 1.0 / self.height)
            return

        self._release_bundle()
        self._allocate_bundle()
        if self.spec_vis_state is not SSRTResourceState.ABSENT:
            self._release_spec_vis_target()
            self._create_spec_vis_target()

    def execute(self, context: RenderGraphContext) -> None:
        self.requested_backend = "SSRT-Reflections"
        self.fallback_reason = None
        # Stage 11: the active SSRT plan is authoritative for specular work.
        plan = getattr(context, "ssrt_plan", None)
        if plan is None:
            plan = resolve_ssrt_plan(context.config)
        if not plan.needs_specular_bundle:
            self.active_backend = "OFF"
            context.resources["ssrt_reflections_texture"] = self.black_fallback
            return

        if self.resource_state is SSRTResourceState.ABSENT:
            self.active_backend = "OFF"
            self.fallback_reason = "specular bundle unavailable"
            context.resources["ssrt_reflections_texture"] = self.black_fallback
            return

        g_buffer = context.resources.get("g_buffer")
        if g_buffer is None:
            self.active_backend = "OFF"
            self.fallback_reason = "no G-buffer"
            context.resources["ssrt_reflections_texture"] = self.black_fallback
            return

        # Scene colour source: the composed HDR before reflections (base_hdr), or
        # the albedo fallback when no resolved frame is available.
        scene_tex = context.resources.get("base_hdr", g_buffer.albedo_roughness_texture)

        # 1. Render Raw Ray-marched SSRT-Reflections
        spec_vis_active = (
            plan.needs_specular_visibility
            and self.spec_vis_state is SSRTResourceState.ACTIVE
            and self.raw_mrt_fbo is not None
        )
        if spec_vis_active:
            self.raw_mrt_fbo.use()
        else:
            self.raw_fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.disable(moderngl.BLEND)

        g_buffer.albedo_roughness_texture.use(location=0)
        g_buffer.normal_metallic_texture.use(location=1)
        g_buffer.depth_texture.use(location=2)
        scene_tex.use(location=3)
        # Shared SSRT tracer binding contract (surface-ID G-buffer).
        g_buffer.surface_id_texture.use(location=4)

        self.active_backend = "SSRT-Reflections"
        profiler = getattr(context, "profiler", None)
        if profiler is not None:
            with profiler.region("SSRT reflections trace"):
                self._render_trace(context, g_buffer, spec_vis_active)
        else:
            self._render_trace(context, g_buffer, spec_vis_active)

        # Stage 12.3: publish the specular visibility for specular occlusion.
        if spec_vis_active:
            self._run_spec_vis_filter(g_buffer)
            context.resources["ssrt_specular_visibility_raw"] = self.spec_vis_tex
            context.resources["ssrt_specular_visibility"] = self.spec_vis_filtered_tex
            context.resources["ssrt_specular_direction"] = self.spec_dir_tex

        # Temporal stabilization (Stage 6). Modes:
        #   0 = spatial only (legacy baseline)
        #   1 = temporal + blur H + blur V
        #   2 = temporal + one bilateral cleanup pass
        #   3 = temporal only
        temporal_enabled = bool(getattr(context.config, "ssrt_reflections_temporal_enabled", True))
        mode = int(getattr(context.config, "ssrt_reflections_filter_mode", 1)) if temporal_enabled else 0
        if mode not in (0, 1, 2, 3):
            mode = 1

        # Source texture that the spatial stage (if any) reads from.
        source_tex = self.raw_reflections_tex

        if mode != 0:
            # Temporal reprojection: raw trace -> history ping-pong.
            self._run_temporal(context, g_buffer, profiler)
            source_tex = self._write_hist

        if mode == 1 or mode == 0:
            # Two-pass bilateral blur: source -> blur -> raw.
            self.blur_fbo.use()
            source_tex.use(location=0)
            g_buffer.depth_texture.use(location=1)
            g_buffer.albedo_roughness_texture.use(location=2)
            g_buffer.normal_metallic_texture.use(location=3)
            if self._u_blur_dir is not None:
                self._u_blur_dir.value = self._blur_dir_h
            if profiler is not None:
                with profiler.region("SSRT reflections blur H"):
                    self.blur_vao.render(moderngl.TRIANGLES, vertices=3)
            else:
                self.blur_vao.render(moderngl.TRIANGLES, vertices=3)

            self.raw_fbo.use()
            self.blur_reflections_tex.use(location=0)
            g_buffer.depth_texture.use(location=1)
            g_buffer.albedo_roughness_texture.use(location=2)
            g_buffer.normal_metallic_texture.use(location=3)
            if self._u_blur_dir is not None:
                self._u_blur_dir.value = self._blur_dir_v
            if profiler is not None:
                with profiler.region("SSRT reflections blur V"):
                    self.blur_vao.render(moderngl.TRIANGLES, vertices=3)
            else:
                self.blur_vao.render(moderngl.TRIANGLES, vertices=3)
            context.resources["ssrt_reflections_texture"] = self.raw_reflections_tex
        elif mode == 2:
            # Single bilateral cleanup pass: source -> raw.
            self.raw_fbo.use()
            source_tex.use(location=0)
            g_buffer.depth_texture.use(location=1)
            g_buffer.albedo_roughness_texture.use(location=2)
            g_buffer.normal_metallic_texture.use(location=3)
            if self._u_blur_dir is not None:
                self._u_blur_dir.value = self._blur_dir_h
            if profiler is not None:
                with profiler.region("SSRT reflections spatial cleanup"):
                    self.blur_vao.render(moderngl.TRIANGLES, vertices=3)
            else:
                self.blur_vao.render(moderngl.TRIANGLES, vertices=3)
            context.resources["ssrt_reflections_texture"] = self.raw_reflections_tex
        else:
            # mode 0 (spatial only) or mode 3 (temporal only): publish source.
            context.resources["ssrt_reflections_texture"] = source_tex

    def _run_spec_vis_filter(self, g_buffer) -> None:
        """Filters the raw specular visibility into a stable, roughness-aware estimate."""
        if self.spec_vis_filtered_fbo is None or self.spec_vis_tex is None:
            return
        self.spec_vis_filtered_fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.disable(moderngl.BLEND)

        self.spec_vis_tex.use(location=0)
        g_buffer.depth_texture.use(location=1)
        g_buffer.normal_metallic_texture.use(location=2)

        if self._u_vf_texel is not None:
            self._u_vf_texel.value = (1.0 / self.width, 1.0 / self.height)
        if self._u_vf_depth_sigma is not None:
            self._u_vf_depth_sigma.value = 0.10
        if self._u_vf_normal_power is not None:
            self._u_vf_normal_power.value = 16.0

        self.vis_filter_vao.render(moderngl.TRIANGLES, vertices=3)

    def _run_temporal(self, context: RenderGraphContext, g_buffer, profiler) -> None:
        """Reprojects and accumulates SSRT-Reflections history into the write-history target."""
        cfg = context.config
        if self._u_t_hist_valid is not None:
            self._u_t_hist_valid.value = 1 if self._history_valid else 0
        if self._u_t_hist_weight is not None:
            self._u_t_hist_weight.value = float(getattr(cfg, "ssrt_reflections_temporal_history_weight", 0.90))
        if self._u_t_hist_weight_rough is not None:
            self._u_t_hist_weight_rough.value = float(
                getattr(cfg, "ssrt_reflections_temporal_history_weight_rough", 0.96)
            )
        if self._u_t_depth_thresh is not None:
            self._u_t_depth_thresh.value = float(getattr(cfg, "ssrt_reflections_temporal_depth_threshold", 0.05))
        if self._u_t_normal_thresh is not None:
            self._u_t_normal_thresh.value = float(getattr(cfg, "ssrt_reflections_temporal_normal_threshold", 0.90))
        if self._u_t_miss_fade is not None:
            self._u_t_miss_fade.value = min(
                max(float(getattr(cfg, "ssrt_reflections_temporal_miss_fade", 0.70)), 0.0), 1.0
            )
        if self._u_t_ssr_res is not None:
            self._u_t_ssr_res.value = self._target_res_tuple

        self._write_hist_fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.disable(moderngl.BLEND)

        self.raw_reflections_tex.use(location=0)
        self._read_hist.use(location=1)
        g_buffer.depth_texture.use(location=2)
        g_buffer.normal_metallic_texture.use(location=3)
        g_buffer.surface_id_texture.use(location=4)
        g_buffer.velocity_texture.use(location=5)
        g_buffer.albedo_roughness_texture.use(location=6)

        if profiler is not None:
            with profiler.region("SSRT reflections temporal"):
                self.temporal_vao.render(moderngl.TRIANGLES, vertices=3)
        else:
            self.temporal_vao.render(moderngl.TRIANGLES, vertices=3)

        # Ping-pong: the just-written target becomes next frame's history.
        self._read_hist, self._write_hist = self._write_hist, self._read_hist
        if self._write_hist_fbo is self.hist_fbo_b:
            self._write_hist_fbo = self.hist_fbo_a
        else:
            self._write_hist_fbo = self.hist_fbo_b
        self._history_valid = True
        # Advance the bounded jitter sequence; it saturates so the trace locks
        # onto a fixed sub-texel offset once the history has converged.
        if self._jitter_frame < self._jitter_sequence_length:
            self._jitter_frame += 1

    def invalidate_history(self) -> None:
        """Forces the next frame to discard temporal history."""
        self._history_valid = False
        # Restart the jitter sequence so the fresh history re-converges.
        self._jitter_frame = 0

    def _render_trace(self, context: RenderGraphContext, g_buffer,
                       spec_vis_active: bool = False) -> None:
        """In-shader linear screen-space march."""
        if self._u_steps is not None:
            self._u_steps.value = int(getattr(context.config, "ssrt_reflections_steps", 48))
        if self._u_max_dist is not None:
            self._u_max_dist.value = float(getattr(context.config, "ssrt_reflections_max_distance", 20.0))
        if self._u_thickness is not None:
            self._u_thickness.value = float(getattr(context.config, "ssrt_reflections_thickness", 0.12))
        if self._u_max_rough is not None:
            self._u_max_rough.value = float(getattr(context.config, "ssrt_reflections_max_roughness", 0.65))
        if self._u_target_res is not None:
            self._u_target_res.value = self._target_res_tuple
        if self._u_spec_vis_requested is not None:
            self._u_spec_vis_requested.value = 1 if spec_vis_active else 0
        if self._u_spec_occ_range is not None:
            self._u_spec_occ_range.value = max(
                0.05, float(getattr(context.config, "ssrt_specular_occlusion_range", 1.0))
            )
        # Stage 12.4: material roughness is authoritative; the debug override is
        # explicit and opt-in.
        if self._u_rough_override_enabled is not None:
            self._u_rough_override_enabled.value = (
                1 if bool(getattr(context.config, "ssrt_reflections_roughness_override_enabled", False)) else 0
            )
        if self._u_rough_override is not None:
            self._u_rough_override.value = min(
                max(float(getattr(context.config, "ssrt_reflections_roughness_override", 0.0)), 0.0), 1.0
            )
        if self._u_glossy_lobe is not None:
            self._u_glossy_lobe.value = min(
                max(float(getattr(context.config, "ssrt_reflections_glossy_lobe_strength", 1.0)), 0.0), 1.0
            )
        # Time-varying sub-texel jitter only helps when temporal accumulation can
        # average it; otherwise it makes static reflections shimmer. The offset
        # advances through a bounded sequence and then locks, so the history
        # converges instead of drifting forever.
        if self._u_temporal_jitter is not None:
            temporal_on = bool(getattr(context.config, "ssrt_reflections_temporal_enabled", True))
            self._u_temporal_jitter.value = 1 if temporal_on else 0
        if self._u_jitter_frame is not None:
            self._u_jitter_frame.value = int(self._jitter_frame)
        if self._u_jitter_seq_len is not None:
            self._u_jitter_seq_len.value = int(self._jitter_sequence_length)
        self.vao.render(moderngl.TRIANGLES, vertices=3)

    def destroy(self) -> None:
        if self.resource_state is not SSRTResourceState.ABSENT:
            self._release_bundle()
        if self.spec_vis_state is not SSRTResourceState.ABSENT:
            self._release_spec_vis_target()
        self.black_fallback.release()
        self.white_fallback.release()
        self.vao.release()
        self.blur_vao.release()
        self.temporal_vao.release()
        self.vis_filter_vao.release()
        self.prog.release()
        self.blur_prog.release()
        self.temporal_prog.release()
        self.vis_filter_prog.release()
