"""Screen-Space Reflections (SSR) Pass for PyMordial Engine.

Ray-marches reflected view vectors against the G-Buffer depth buffer in view space
with sub-texel IGN jitter, adaptive thickness, binary search refinement, and
roughness-guided edge-preserving bilateral blur.
"""

from __future__ import annotations

import moderngl

from engine.gfx.render_graph import RenderGraphContext, RenderPass
from engine.gfx.shader_utils import get_shader_dir, load_shader
from engine.gfx.ssrt_plan import SSRTPlan, SSRTResourceState, resolve_ssrt_plan

SHADER_DIR = get_shader_dir()


class SSRPass(RenderPass):
    """Computes screen-space specular reflections with edge-preserving bilateral blur.

    Stage 11: the specular resource bundle (raw/blur targets, their framebuffers
    and the temporal history ping-pong) is demand-driven. It is ``ABSENT`` until
    SSR is first enabled, ``ACTIVE`` while the active SSRT plan requires specular
    transport, and ``READY`` (retained, never written) after SSR is disabled.
    """

    def __init__(
        self,
        ctx: moderngl.Context,
        width: int,
        height: int,
        resolution_scale: float = 0.5,
        plan: SSRTPlan | None = None,
    ) -> None:
        super().__init__(name="SSRPass", enabled=True)
        self.ctx = ctx
        # Observable backend state: what was requested vs what actually ran.
        self.requested_backend = "LEGACY"
        self.active_backend = "LEGACY"
        self.fallback_reason: str | None = None
        self.resolution_scale = min(max(resolution_scale, 0.25), 1.0)
        self.width = max(int(round(width * self.resolution_scale)), 1)
        self.height = max(int(round(height * self.resolution_scale)), 1)

        self.black_fallback = self.ctx.texture((1, 1), 4, data=b"\x00" * 8, dtype="f2")

        # Stage 11: demand-driven specular bundle. ``plan=None`` preserves the
        # historical eager allocation for direct construction in tests/tooling.
        self.raw_ssr_tex = None
        self.blur_ssr_tex = None
        self.hist_a = None
        self.hist_b = None
        self.resource_state = SSRTResourceState.ABSENT
        if plan is None:
            self._allocate_bundle()
            self.resource_state = SSRTResourceState.ACTIVE
        else:
            self._apply_plan(plan)

        # 2. Compile Shaders
        quad_vert = load_shader("fullscreen_quad.vert")
        ssr_frag = load_shader("ssr.frag")
        blur_frag = load_shader("ssr_blur.frag")
        temporal_frag = load_shader("ssr_temporal.frag")

        self.prog = self.ctx.program(vertex_shader=quad_vert, fragment_shader=ssr_frag)
        self.vao = self.ctx.vertex_array(self.prog, [])

        self.blur_prog = self.ctx.program(vertex_shader=quad_vert, fragment_shader=blur_frag)
        self.blur_vao = self.ctx.vertex_array(self.blur_prog, [])

        self.temporal_prog = self.ctx.program(vertex_shader=quad_vert, fragment_shader=temporal_frag)
        self.temporal_vao = self.ctx.vertex_array(self.temporal_prog, [])

        self._u_steps = self.prog.get("u_SSR_Steps", None)
        self._u_max_dist = self.prog.get("u_SSR_MaxDistance", None)
        self._u_thickness = self.prog.get("u_SSR_Thickness", None)
        self._u_max_rough = self.prog.get("u_SSR_MaxRoughness", None)
        self._u_target_res = self.prog.get("u_TargetResolution", None)
        self._target_res_tuple = (float(self.width), float(self.height))

        self._u_blur_dir = self.blur_prog.get("u_BlurDirection", None)
        self._blur_dir_h = (1.0 / self.width, 0.0)
        self._blur_dir_v = (0.0, 1.0 / self.height)

        self._u_t_hist_valid = self.temporal_prog.get("u_HistoryValid", None)
        self._u_t_hist_weight = self.temporal_prog.get("u_HistoryWeight", None)
        self._u_t_hist_weight_rough = self.temporal_prog.get("u_HistoryWeightRough", None)
        self._u_t_depth_thresh = self.temporal_prog.get("u_DepthThreshold", None)
        self._u_t_normal_thresh = self.temporal_prog.get("u_NormalThreshold", None)
        self._u_t_ssr_res = self.temporal_prog.get("u_SSRResolution", None)

    @property
    def ssr_tex(self) -> moderngl.Texture:
        """Exposes primary SSR texture for backward-compatibility with tests."""
        return self.raw_ssr_tex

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
        self.raw_ssr_tex = self.ctx.texture((self.width, self.height), 4, dtype="f2")
        self.raw_ssr_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.raw_ssr_tex.repeat_x = False
        self.raw_ssr_tex.repeat_y = False

        self.blur_ssr_tex = self.ctx.texture((self.width, self.height), 4, dtype="f2")
        self.blur_ssr_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.blur_ssr_tex.repeat_x = False
        self.blur_ssr_tex.repeat_y = False

        self.raw_fbo = self.ctx.framebuffer(color_attachments=[self.raw_ssr_tex])
        self.blur_fbo = self.ctx.framebuffer(color_attachments=[self.blur_ssr_tex])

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

        # Neutral value: zero reflected radiance, zero confidence.
        for t in (self.raw_ssr_tex, self.blur_ssr_tex, self.hist_a, self.hist_b):
            self._clear_tex(t, 0.0, 0.0, 0.0, 0.0)

        self._blur_dir_h = (1.0 / self.width, 0.0)
        self._blur_dir_v = (0.0, 1.0 / self.height)

    def _release_bundle(self) -> None:
        self.raw_fbo.release()
        self.blur_fbo.release()
        self.raw_ssr_tex.release()
        self.blur_ssr_tex.release()
        self.hist_fbo_a.release()
        self.hist_fbo_b.release()
        self.hist_a.release()
        self.hist_b.release()
        self.raw_ssr_tex = None
        self.blur_ssr_tex = None
        self.hist_a = None
        self.hist_b = None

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

    def execute(self, context: RenderGraphContext) -> None:
        self.requested_backend = "LEGACY"
        self.fallback_reason = None
        # Stage 11: the active SSRT plan is authoritative for specular work.
        plan = getattr(context, "ssrt_plan", None)
        if plan is None:
            plan = resolve_ssrt_plan(context.config)
        if not plan.needs_specular_bundle:
            self.active_backend = "OFF"
            context.resources["ssr_texture"] = self.black_fallback
            return

        if self.resource_state is SSRTResourceState.ABSENT:
            self.active_backend = "OFF"
            self.fallback_reason = "specular bundle unavailable"
            context.resources["ssr_texture"] = self.black_fallback
            return

        g_buffer = context.resources.get("g_buffer")
        if g_buffer is None:
            self.active_backend = "OFF"
            self.fallback_reason = "no G-buffer"
            context.resources["ssr_texture"] = self.black_fallback
            return

        # Scene colour source: the composed HDR before SSR (base_hdr), or the
        # albedo fallback when no resolved frame is available.
        scene_tex = context.resources.get("base_hdr", g_buffer.albedo_roughness_texture)

        # 1. Render Raw Ray-marched SSR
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

        self.active_backend = "LEGACY"
        profiler = getattr(context, "profiler", None)
        if profiler is not None:
            with profiler.region("SSR trace"):
                self._render_legacy(context, g_buffer)
        else:
            self._render_legacy(context, g_buffer)

        # Temporal stabilization (Stage 6). Modes:
        #   0 = spatial only (legacy baseline)
        #   1 = temporal + blur H + blur V
        #   2 = temporal + one bilateral cleanup pass
        #   3 = temporal only
        temporal_enabled = bool(getattr(context.config, "ssr_temporal_enabled", True))
        mode = int(getattr(context.config, "ssr_filter_mode", 1)) if temporal_enabled else 0
        if mode not in (0, 1, 2, 3):
            mode = 1

        # Source texture that the spatial stage (if any) reads from.
        source_tex = self.raw_ssr_tex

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
                with profiler.region("SSR blur H"):
                    self.blur_vao.render(moderngl.TRIANGLES, vertices=3)
            else:
                self.blur_vao.render(moderngl.TRIANGLES, vertices=3)

            self.raw_fbo.use()
            self.blur_ssr_tex.use(location=0)
            g_buffer.depth_texture.use(location=1)
            g_buffer.albedo_roughness_texture.use(location=2)
            g_buffer.normal_metallic_texture.use(location=3)
            if self._u_blur_dir is not None:
                self._u_blur_dir.value = self._blur_dir_v
            if profiler is not None:
                with profiler.region("SSR blur V"):
                    self.blur_vao.render(moderngl.TRIANGLES, vertices=3)
            else:
                self.blur_vao.render(moderngl.TRIANGLES, vertices=3)
            context.resources["ssr_texture"] = self.raw_ssr_tex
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
                with profiler.region("SSR spatial cleanup"):
                    self.blur_vao.render(moderngl.TRIANGLES, vertices=3)
            else:
                self.blur_vao.render(moderngl.TRIANGLES, vertices=3)
            context.resources["ssr_texture"] = self.raw_ssr_tex
        else:
            # mode 0 (spatial only) or mode 3 (temporal only): publish source.
            context.resources["ssr_texture"] = source_tex

    def _run_temporal(self, context: RenderGraphContext, g_buffer, profiler) -> None:
        """Reprojects and accumulates SSR history into the write-history target."""
        cfg = context.config
        if self._u_t_hist_valid is not None:
            self._u_t_hist_valid.value = 1 if self._history_valid else 0
        if self._u_t_hist_weight is not None:
            self._u_t_hist_weight.value = float(getattr(cfg, "ssr_temporal_history_weight", 0.90))
        if self._u_t_hist_weight_rough is not None:
            self._u_t_hist_weight_rough.value = float(
                getattr(cfg, "ssr_temporal_history_weight_rough", 0.96)
            )
        if self._u_t_depth_thresh is not None:
            self._u_t_depth_thresh.value = float(getattr(cfg, "ssr_temporal_depth_threshold", 0.05))
        if self._u_t_normal_thresh is not None:
            self._u_t_normal_thresh.value = float(getattr(cfg, "ssr_temporal_normal_threshold", 0.90))
        if self._u_t_ssr_res is not None:
            self._u_t_ssr_res.value = self._target_res_tuple

        self._write_hist_fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.disable(moderngl.BLEND)

        self.raw_ssr_tex.use(location=0)
        self._read_hist.use(location=1)
        g_buffer.depth_texture.use(location=2)
        g_buffer.normal_metallic_texture.use(location=3)
        g_buffer.surface_id_texture.use(location=4)
        g_buffer.velocity_texture.use(location=5)
        g_buffer.albedo_roughness_texture.use(location=6)

        if profiler is not None:
            with profiler.region("SSR temporal"):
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

    def invalidate_history(self) -> None:
        """Forces the next frame to discard temporal history."""
        self._history_valid = False

    def _render_legacy(self, context: RenderGraphContext, g_buffer) -> None:
        """In-shader linear screen-space march."""
        if self._u_steps is not None:
            self._u_steps.value = int(getattr(context.config, "ssr_steps", 48))
        if self._u_max_dist is not None:
            self._u_max_dist.value = float(getattr(context.config, "ssr_max_distance", 20.0))
        if self._u_thickness is not None:
            self._u_thickness.value = float(getattr(context.config, "ssr_thickness", 0.12))
        if self._u_max_rough is not None:
            self._u_max_rough.value = float(getattr(context.config, "ssr_max_roughness", 0.65))
        if self._u_target_res is not None:
            self._u_target_res.value = self._target_res_tuple
        self.vao.render(moderngl.TRIANGLES, vertices=3)

    def destroy(self) -> None:
        if self.resource_state is not SSRTResourceState.ABSENT:
            self._release_bundle()
        self.black_fallback.release()
        self.vao.release()
        self.blur_vao.release()
        self.temporal_vao.release()
        self.prog.release()
        self.blur_prog.release()
        self.temporal_prog.release()
