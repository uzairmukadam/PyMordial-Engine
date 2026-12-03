"""Core Temporal Upscaling Pass for PyMordial Engine.

Reconstructs lower internal render resolution to output resolution using the
verified Core contracts:

- motion vectors (G-buffer velocity texture + previous view-projection)
- depth (G-buffer depth texture)
- history (ping-pong history textures)
- jitter (subpixel projection offset)
- disocclusion information (depth validation + normal rejection)

This is PyMordial Core temporal reconstruction. It is NOT DLSS/FSR/XeSS and
makes no equivalence claim.

The pass supports:

- fixed lower internal resolution (render_scale < 1.0)
- reconstruction to output resolution
- static detail
- camera motion
- per-object motion
- disocclusion
- resize
- camera cuts
- invalid history
- NaN/Inf safety

Python performs coarse registration/submission only. Heavy reconstruction work
remains GPU-side. No per-pixel Python callbacks.
"""

from __future__ import annotations

import moderngl
import numpy as np

from engine.gfx.render_graph import RenderGraphContext, RenderPass
from engine.gfx.shader_utils import get_shader_dir, load_shader

SHADER_DIR = get_shader_dir()


class TemporalUpscalePass(RenderPass):
    """Temporal reconstruction from internal to output resolution."""

    def __init__(
        self,
        ctx: moderngl.Context,
        internal_width: int,
        internal_height: int,
        output_width: int,
        output_height: int,
    ) -> None:
        super().__init__(name="TemporalUpscalePass", enabled=True)
        self.ctx = ctx
        self.internal_width = internal_width
        self.internal_height = internal_height
        self.output_width = output_width
        self.output_height = output_height

        # Ping-pong history textures at OUTPUT resolution (RGBA16F)
        self.hist_a = self.ctx.texture((output_width, output_height), 4, dtype="f2")
        self.hist_a.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.hist_a.repeat_x = False
        self.hist_a.repeat_y = False

        self.hist_b = self.ctx.texture((output_width, output_height), 4, dtype="f2")
        self.hist_b.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.hist_b.repeat_x = False
        self.hist_b.repeat_y = False

        self.fbo_a = self.ctx.framebuffer(color_attachments=[self.hist_a])
        self.fbo_b = self.ctx.framebuffer(color_attachments=[self.hist_b])

        self._read_hist = self.hist_a
        self._write_fbo = self.fbo_b
        self._write_hist = self.hist_b
        self._last_written_fbo = self.fbo_b
        self._last_written_tex = self.hist_b

        self._prev_vp = np.identity(4, dtype=np.float32).flatten()
        self._frame_idx = 0
        self._history_valid = False

        quad_vert = load_shader("fullscreen_quad.vert")
        tu_frag = load_shader("temporal_upscale.frag")

        self.prog = self.ctx.program(vertex_shader=quad_vert, fragment_shader=tu_frag)
        self.vao = self.ctx.vertex_array(self.prog, [])

        self._u_current = self.prog.get("u_CurrentFrame", None)
        self._u_history = self.prog.get("u_HistoryFrame", None)
        self._u_depth = self.prog.get("u_DepthTexture", None)
        self._u_velocity = self.prog.get("u_VelocityTexture", None)
        self._u_prev_vp = self.prog.get("u_PrevViewProjection", None)
        self._u_curr_vp = self.prog.get("u_CurrViewProjection", None)
        self._u_internal_size = self.prog.get("u_InternalSize", None)
        self._u_output_size = self.prog.get("u_OutputSize", None)
        self._u_feedback = self.prog.get("u_Feedback", None)
        self._u_sharpness = self.prog.get("u_Sharpness", None)
        self._u_min_feedback = self.prog.get("u_MinFeedback", None)
        self._u_history_valid = self.prog.get("u_HistoryValid", None)

    @property
    def output_texture(self) -> moderngl.Texture:
        """Color attachment of the most recent output frame."""
        return self._last_written_tex

    @property
    def output_fbo(self) -> moderngl.Framebuffer:
        """Framebuffer written by the most recent execute() call."""
        return self._last_written_fbo

    @property
    def history_valid(self) -> bool:
        """Whether temporal history is currently valid."""
        return self._history_valid

    def invalidate_history(self) -> None:
        """Invalidates temporal history (camera cut, resize, toggle)."""
        self._history_valid = False

    def resize(self, internal_width: int, internal_height: int, output_width: int, output_height: int) -> None:
        """Handles internal/output resolution changes. Invalidates history."""
        changed = (
            self.internal_width != internal_width
            or self.internal_height != internal_height
            or self.output_width != output_width
            or self.output_height != output_height
        )
        if not changed:
            return

        self.internal_width = internal_width
        self.internal_height = internal_height
        self.output_width = output_width
        self.output_height = output_height

        self.fbo_a.release()
        self.fbo_b.release()
        self.hist_a.release()
        self.hist_b.release()

        self.hist_a = self.ctx.texture((output_width, output_height), 4, dtype="f2")
        self.hist_a.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.hist_a.repeat_x = False
        self.hist_a.repeat_y = False

        self.hist_b = self.ctx.texture((output_width, output_height), 4, dtype="f2")
        self.hist_b.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.hist_b.repeat_x = False
        self.hist_b.repeat_y = False

        self.fbo_a = self.ctx.framebuffer(color_attachments=[self.hist_a])
        self.fbo_b = self.ctx.framebuffer(color_attachments=[self.hist_b])

        self._read_hist = self.hist_a
        self._write_fbo = self.fbo_b
        self._write_hist = self.hist_b
        self._last_written_fbo = self.fbo_b
        self._last_written_tex = self.hist_b
        self._frame_idx = 0
        self._history_valid = False

    def execute(self, context: RenderGraphContext) -> None:
        self._frame_idx += 1

        current_tex = context.resources.get("hdr_color")
        g_buffer = context.resources.get("g_buffer")

        upscale_enabled = bool(getattr(context.config, "temporal_upscale_enabled", False))
        render_scale = float(getattr(context.config, "render_scale", 1.0))

        if not upscale_enabled or current_tex is None or g_buffer is None or render_scale >= 1.0:
            # Passthrough: no upscaling. Publish current frame as output.
            context.resources["temporal_upscale_output"] = current_tex
            context.resources["temporal_upscale_history_valid"] = False
            self._history_valid = False
            return

        # Publish the write target before any swap so callers see this frame's buffer
        self._last_written_fbo = self._write_fbo
        self._last_written_tex = self._write_hist

        self._write_fbo.use()
        self.ctx.viewport = (0, 0, self.output_width, self.output_height)
        self.ctx.disable(moderngl.DEPTH_TEST)

        current_tex.use(location=0)
        self._read_hist.use(location=1)
        g_buffer.depth_texture.use(location=2)
        g_buffer.velocity_texture.use(location=3)

        # Normal-based history rejection (octahedral world normals from G-buffer)
        normal_tex = getattr(g_buffer, "normal_metallic_texture", None)
        if normal_tex is not None:
            normal_tex.use(location=4)
        else:
            g_buffer.depth_texture.use(location=4)

        # Previous / current view-projection for reprojection
        prev_vp_candidate = context.resources.get("prev_unjittered_vp")
        if prev_vp_candidate is not None:
            self._prev_vp = prev_vp_candidate
        elif hasattr(context.frame_context, "view_proj_mat") and self._frame_idx <= 1:
            self._prev_vp = np.copy(context.frame_context.view_proj_mat)

        curr_vp = context.frame_context.view_proj_mat if hasattr(context.frame_context, "view_proj_mat") else self._prev_vp

        if self._u_prev_vp is not None:
            self._u_prev_vp.write(self._prev_vp.tobytes())
        if self._u_curr_vp is not None and curr_vp is not None:
            curr_vp_arr = np.asarray(curr_vp, dtype=np.float32).flatten()
            self._u_curr_vp.write(curr_vp_arr.tobytes())
        if self._u_internal_size is not None:
            self._u_internal_size.value = (float(self.internal_width), float(self.internal_height))
        if self._u_output_size is not None:
            self._u_output_size.value = (float(self.output_width), float(self.output_height))
        if self._u_feedback is not None:
            self._u_feedback.value = float(getattr(context.config, "temporal_upscale_feedback", 0.90))
        if self._u_sharpness is not None:
            self._u_sharpness.value = float(getattr(context.config, "temporal_upscale_sharpness", 0.5))
        if self._u_min_feedback is not None:
            self._u_min_feedback.value = float(getattr(context.config, "temporal_upscale_min_feedback", 0.70))
        if self._u_history_valid is not None:
            self._u_history_valid.value = 1 if self._history_valid else 0

        profiler = getattr(context, "profiler", None)
        if profiler is not None:
            with profiler.region("Temporal upscale"):
                self.vao.render(moderngl.TRIANGLES, vertices=3)
        else:
            self.vao.render(moderngl.TRIANGLES, vertices=3)

        # Ping-pong swap
        context.resources["temporal_upscale_output"] = self._last_written_tex
        context.resources["temporal_upscale_history_valid"] = self._history_valid
        if self._read_hist is self.hist_a:
            self._read_hist = self.hist_b
            self._write_fbo = self.fbo_a
            self._write_hist = self.hist_a
        else:
            self._read_hist = self.hist_a
            self._write_fbo = self.fbo_b
            self._write_hist = self.hist_b

        self._history_valid = True

        # Seed previous VP for next frame
        if curr_vp is not None:
            self._prev_vp = np.asarray(curr_vp, dtype=np.float32).flatten()

    def destroy(self) -> None:
        self.fbo_a.release()
        self.fbo_b.release()
        self.hist_a.release()
        self.hist_b.release()
        self.vao.release()
        self.prog.release()
