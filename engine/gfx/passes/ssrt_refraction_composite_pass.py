"""SSRT Refraction Composite pass (Stage 12.6).

The real consumer of the SSRT refraction transport. Blends the transmitted scene
contribution into the already-composited HDR frame for transmissive pixels only.

Forward+ remains responsible for transparent-material shading; this pass adds
the transmitted contribution on top of it and never replaces it.

Resource flow (no read/write feedback):

    base_hdr_texture (read) ─┐
    refraction_texture (read)┼─> ssrt_refraction_composite.frag ─> hdr_texture (write)
    G-buffer / material SSBO ┘
"""

from __future__ import annotations

import moderngl

from engine.gfx.render_graph import RenderGraphContext, RenderPass
from engine.gfx.shader_utils import load_shader


class SSRTRefractionCompositePass(RenderPass):
    """Composites SSRT refraction into the HDR frame for transmissive pixels."""

    name = "SSRTRefractionComposite"

    def __init__(self, ctx: moderngl.Context, width: int, height: int) -> None:
        self.ctx = ctx
        self.width = max(int(width), 1)
        self.height = max(int(height), 1)

        quad_vert = load_shader("fullscreen_quad.vert")
        frag = load_shader("ssrt_refraction_composite.frag")
        self.prog = self.ctx.program(vertex_shader=quad_vert, fragment_shader=frag)
        self.vao = self.ctx.vertex_array(self.prog, [])

        # Fixed texture-unit contract.
        tex_uniforms = {
            "u_BaseHDR": 0,
            "u_Refraction": 1,
            "u_TransmissionMask": 2,
            "u_TransmissionTint": 3,
        }
        for name, unit in tex_uniforms.items():
            if name in self.prog:
                self.prog[name].value = unit

        self._u_enabled = self.prog.get("u_RefractionEnabled", None)
        self._u_strength = self.prog.get("u_TransmissionStrength", None)

    def resize(self, width: int, height: int) -> None:
        self.width = max(int(width), 1)
        self.height = max(int(height), 1)

    def execute(self, context: RenderGraphContext) -> None:
        g_buffer = context.resources.get("g_buffer")
        base_hdr = context.resources.get("base_hdr_texture")
        refraction = context.resources.get("ssrt_refraction_texture")
        trans_mask = context.resources.get("ssrt_transmission_mask")
        trans_tint = context.resources.get("ssrt_transmission_tint")
        target_fbo = context.resources.get("compose_target_fbo")
        if (
            g_buffer is None or base_hdr is None or refraction is None
            or trans_mask is None or trans_tint is None or target_fbo is None
        ):
            return

        cfg = context.config
        if self._u_enabled is not None:
            self._u_enabled.value = 1
        if self._u_strength is not None:
            self._u_strength.value = min(
                max(float(getattr(cfg, "ssrt_refraction_transmission", 1.0)), 0.0), 1.0
            )

        target_fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.disable(moderngl.BLEND)

        base_hdr.use(location=0)
        refraction.use(location=1)
        trans_mask.use(location=2)
        trans_tint.use(location=3)

        profiler = getattr(context, "profiler", None)
        if profiler is not None:
            with profiler.region("SSRT refraction composite"):
                self.vao.render(moderngl.TRIANGLES, vertices=3)
        else:
            self.vao.render(moderngl.TRIANGLES, vertices=3)

    def destroy(self) -> None:
        self.vao.release()
        self.prog.release()


__all__ = ["SSRTRefractionCompositePass"]
