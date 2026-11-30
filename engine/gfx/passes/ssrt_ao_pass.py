"""SSRT-AO Pass for PyMordial Engine.

Ambient occlusion driven entirely by the shared SSRT diffuse visibility. The
pass performs no ray traversal of its own. Its pipeline is:

    shared SSRT diffuse trace
            |
    ssrt_diffuse_visibility_raw   (shared transport, trace resolution)
            |
    SSRT diffuse temporal         (ssrt_diffuse_temporal.frag, optional)
            |
    ssrt_diffuse_visibility       (temporally stabilized, shared diffuse)
            |
    SSRT-AO resolve               (ssrt_ao_reconstruct.frag, intensity only)
            |
    ao_texture

SSRT-AO has no dedicated spatial denoiser: the scalar visibility signal is
stabilized temporally by the shared diffuse transport, not by an AO post-process.
When temporal stabilization is disabled, AO resolves the raw visibility directly.

The temporal stage is physically executed here (it is the only consumer of
diffuse visibility today) but its resources and contract are explicitly shared
diffuse SSRT: it publishes ``ssrt_diffuse_visibility`` and never touches SSRT-GI
radiance or SSRT-GI temporal state.

The legacy SSAO and GTAO estimators were removed in the SSRT-first cleanup;
SSRT-AO is the only ambient-occlusion backend.
"""

from __future__ import annotations

import moderngl

from engine.gfx.render_graph import RenderGraphContext, RenderPass
from engine.gfx.shader_utils import get_shader_dir, load_shader

SHADER_DIR = get_shader_dir()


class SSRTAOPass(RenderPass):
    """Temporally stabilizes shared diffuse visibility and resolves it into AO."""

    def __init__(
        self,
        ctx: moderngl.Context,
        width: int,
        height: int,
        resolution_scale: float = 1.0,
    ) -> None:
        super().__init__(name="SSRTAOPass", enabled=True)
        self.ctx = ctx
        # Observable backend state: what was requested vs what actually ran.
        self.requested_backend = "SSRT"
        self.active_backend = "SSRT-AO"
        self.fallback_reason: str | None = None
        self.resolution_scale = min(max(float(resolution_scale), 0.25), 1.0)
        self.width = max(int(round(width * self.resolution_scale)), 1)
        self.height = max(int(round(height * self.resolution_scale)), 1)

        # 1. Shared diffuse temporal history (RG16F): r = accumulated visibility,
        #    g = centre view depth. Ping-pong so the accumulation never reads and
        #    writes the same texture in one pass.
        self.history_tex = self.ctx.texture((self.width, self.height), 2, dtype="f2")
        self.history_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.history_tex.repeat_x = False
        self.history_tex.repeat_y = False
        self.history_fbo = self.ctx.framebuffer(color_attachments=[self.history_tex])

        self.history_tex2 = self.ctx.texture((self.width, self.height), 2, dtype="f2")
        self.history_tex2.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.history_tex2.repeat_x = False
        self.history_tex2.repeat_y = False
        self.history_fbo2 = self.ctx.framebuffer(color_attachments=[self.history_tex2])

        self._history_valid = False

        # 2. Final AO mask (R8) after intensity resolve.
        self.raw_ao_tex = self.ctx.texture((self.width, self.height), 1, dtype="f1")
        self.raw_ao_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.raw_ao_tex.repeat_x = False
        self.raw_ao_tex.repeat_y = False
        self.raw_fbo = self.ctx.framebuffer(color_attachments=[self.raw_ao_tex])

        # 1x1 fallback white texture when AO is disabled
        self.white_fallback = self.ctx.texture((1, 1), 1, data=b"\xff", dtype="f1")

        quad_vert = load_shader("fullscreen_quad.vert")

        # 3. Shared diffuse temporal stabilization (scalar visibility).
        self.temporal_prog = self.ctx.program(
            vertex_shader=quad_vert, fragment_shader=load_shader("ssrt_diffuse_temporal.frag")
        )
        self.temporal_vao = self.ctx.vertex_array(self.temporal_prog, [])
        self._u_tp_history_valid = self.temporal_prog.get("u_HistoryValid", None)
        self._u_tp_blend = self.temporal_prog.get("u_Blend", None)
        self._u_tp_depth_tol = self.temporal_prog.get("u_DepthTolerance", None)
        self._u_tp_motion_start = self.temporal_prog.get("u_MotionRejectStart", None)
        self._u_tp_motion_end = self.temporal_prog.get("u_MotionRejectEnd", None)
        self._u_tp_full_res = self.temporal_prog.get("u_FullResolution", None)

        # 4. Intensity resolve.
        self.resolve_prog = self.ctx.program(
            vertex_shader=quad_vert, fragment_shader=load_shader("ssrt_ao_reconstruct.frag")
        )
        self.resolve_vao = self.ctx.vertex_array(self.resolve_prog, [])
        self._u_rs_intensity = self.resolve_prog.get("u_Intensity", None)

    @property
    def blur_ao_tex(self) -> moderngl.Texture:
        """Backwards-compatible alias for the final AO mask."""
        return self.raw_ao_tex

    def resize(self, width: int, height: int) -> None:
        new_w = max(int(round(width * self.resolution_scale)), 1)
        new_h = max(int(round(height * self.resolution_scale)), 1)
        if new_w == self.width and new_h == self.height:
            return

        self.width = new_w
        self.height = new_h

        self.history_fbo.release()
        self.history_tex.release()
        self.history_fbo2.release()
        self.history_tex2.release()
        self.raw_fbo.release()
        self.raw_ao_tex.release()

        self.history_tex = self.ctx.texture((self.width, self.height), 2, dtype="f2")
        self.history_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.history_tex.repeat_x = False
        self.history_tex.repeat_y = False
        self.history_fbo = self.ctx.framebuffer(color_attachments=[self.history_tex])

        self.history_tex2 = self.ctx.texture((self.width, self.height), 2, dtype="f2")
        self.history_tex2.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.history_tex2.repeat_x = False
        self.history_tex2.repeat_y = False
        self.history_fbo2 = self.ctx.framebuffer(color_attachments=[self.history_tex2])

        self._history_valid = False

        self.raw_ao_tex = self.ctx.texture((self.width, self.height), 1, dtype="f1")
        self.raw_ao_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.raw_ao_tex.repeat_x = False
        self.raw_ao_tex.repeat_y = False
        self.raw_fbo = self.ctx.framebuffer(color_attachments=[self.raw_ao_tex])

    def set_resolution_scale(self, scale: float, full_width: int, full_height: int) -> None:
        """Changes the AO render scale and reallocates the targets."""
        new_scale = min(max(float(scale), 0.25), 1.0)
        if new_scale == self.resolution_scale:
            return
        self.resolution_scale = new_scale
        self.resize(full_width, full_height)

    def execute(self, context: RenderGraphContext) -> None:
        self.requested_backend = "SSRT"
        self.fallback_reason = None
        if not bool(getattr(context.config, "ssrt_ao_enabled", True)):
            self.active_backend = "OFF"
            context.resources.pop("ssrt_diffuse_visibility", None)
            context.resources["ao_texture"] = self.white_fallback
            return

        g_buffer = context.resources.get("g_buffer")
        if g_buffer is None:
            self.active_backend = "OFF"
            self.fallback_reason = "no G-buffer"
            context.resources.pop("ssrt_diffuse_visibility", None)
            context.resources["ao_texture"] = self.white_fallback
            return

        intensity = float(getattr(context.config, "ao_intensity", 1.0))

        # SSRT-AO consumes the shared local-diffuse visibility produced by the
        # shared diffuse trace. When the resource is genuinely missing (e.g. no
        # G-Buffer / trace failure) AO falls back to fully open (white).
        ssrt_visibility = context.resources.get("ssrt_diffuse_visibility_raw", None)
        if ssrt_visibility is None:
            self.active_backend = "OFF"
            self.fallback_reason = "SSRT diffuse visibility unavailable"
            context.resources.pop("ssrt_diffuse_visibility", None)
            context.resources["ao_texture"] = self.white_fallback
            return

        self.active_backend = "SSRT-AO"

        prev_viewport = self.ctx.viewport
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.disable(moderngl.BLEND)

        # Optional temporal stabilization of the shared diffuse visibility.
        temporal_enabled = bool(getattr(context.config, "ssrt_diffuse_temporal_enabled", False))
        if temporal_enabled:
            if self._u_tp_history_valid is not None:
                self._u_tp_history_valid.value = 1 if self._history_valid else 0
            if self._u_tp_blend is not None:
                self._u_tp_blend.value = min(
                    max(float(getattr(context.config, "ssrt_diffuse_temporal_blend", 0.90)), 0.0), 0.98
                )
            if self._u_tp_depth_tol is not None:
                self._u_tp_depth_tol.value = float(
                    getattr(context.config, "ssrt_diffuse_temporal_depth_tolerance", 0.05)
                )
            if self._u_tp_motion_start is not None:
                self._u_tp_motion_start.value = float(
                    getattr(context.config, "ssrt_diffuse_temporal_motion_start", 2.0)
                )
            if self._u_tp_motion_end is not None:
                start = float(getattr(context.config, "ssrt_diffuse_temporal_motion_start", 2.0))
                self._u_tp_motion_end.value = max(
                    start + 1e-3,
                    float(getattr(context.config, "ssrt_diffuse_temporal_motion_end", 24.0)),
                )
            if self._u_tp_full_res is not None:
                self._u_tp_full_res.value = (float(self.width), float(self.height))

            self.history_fbo2.use()
            ssrt_visibility.use(location=0)
            self.history_tex.use(location=1)
            g_buffer.depth_texture.use(location=2)
            g_buffer.velocity_texture.use(location=3)
            self.temporal_vao.render(moderngl.TRIANGLES, vertices=3)

            # Ping-pong: the new accumulation becomes next frame's history.
            self.history_tex, self.history_tex2 = self.history_tex2, self.history_tex
            self.history_fbo, self.history_fbo2 = self.history_fbo2, self.history_fbo
            self._history_valid = True

            # Publish the stabilized signal as shared diffuse visibility.
            context.resources["ssrt_diffuse_visibility"] = self.history_tex
            resolve_source = self.history_tex
        else:
            self._history_valid = False
            context.resources.pop("ssrt_diffuse_visibility", None)
            resolve_source = ssrt_visibility

        # Intensity resolve -> final AO mask.
        self.raw_fbo.use()
        resolve_source.use(location=0)
        if self._u_rs_intensity is not None:
            self._u_rs_intensity.value = intensity
        self.resolve_vao.render(moderngl.TRIANGLES, vertices=3)

        context.resources["ao_texture"] = self.raw_ao_tex

        self.ctx.viewport = prev_viewport

    def destroy(self) -> None:
        self.history_fbo.release()
        self.history_tex.release()
        self.history_fbo2.release()
        self.history_tex2.release()
        self.raw_fbo.release()
        self.raw_ao_tex.release()
        self.white_fallback.release()
        self.temporal_vao.release()
        self.temporal_prog.release()
        self.resolve_vao.release()
        self.resolve_prog.release()
