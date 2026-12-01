"""SSRT Transmission Surface pass (Stage 12.6 repair).

Renders transmissive materials into dedicated transmission attributes, separate
from the opaque G-buffer. This is the architectural prerequisite that lets the
refraction tracer read the opaque scene behind the glass instead of the glass
itself.

The pass owns four full-resolution targets:

    mask_tex   (R16F)   : 1 = transmissive surface present
    normal_tex (RGBA16F): RG = octahedral view normal (B unused, A = 1)
    tint_tex   (RGBA16F): RGB = material tint, A = IOR
    depth_tex  (R32F)   : front-surface view depth (metres)

It is demand-driven: ABSENT until refraction is enabled, ACTIVE while required,
READY (retained) afterwards. Nearest transmissive layer only (documented
limitation).
"""

from __future__ import annotations

import moderngl

from engine.gfx.render_graph import RenderGraphContext, RenderPass
from engine.gfx.shader_utils import load_shader
from engine.gfx.ssrt_plan import SSRTPlan, SSRTResourceState, resolve_ssrt_plan


class SSRTTransmissionPass(RenderPass):
    """Renders transmissive surfaces into dedicated transmission attributes."""

    __slots__ = (
        "ctx",
        "width",
        "height",
        "mask_tex",
        "normal_tex",
        "tint_tex",
        "depth_tex",
        "fbo",
        "resource_state",
        "prog",
        "vao",
        "_u_ior",
        "_u_screen_size",
        "_g_buffer",
        "_depth_rb",
        "requested_backend",
        "active_backend",
        "fallback_reason",
    )

    def __init__(
        self,
        ctx: moderngl.Context,
        width: int,
        height: int,
        mega_buffer,
        g_buffer,
        plan: SSRTPlan | None = None,
    ) -> None:
        super().__init__(name="SSRTTransmissionPass", enabled=True)
        self.ctx = ctx
        self.requested_backend = "TRANSMISSION"
        self.active_backend = "TRANSMISSION"
        self.fallback_reason: str | None = None
        self.width = max(int(width), 1)
        self.height = max(int(height), 1)
        self._g_buffer = g_buffer

        self.mask_tex = None
        self.normal_tex = None
        self.tint_tex = None
        self.depth_tex = None
        self.fbo = None
        self._depth_rb = None
        self.resource_state = SSRTResourceState.ABSENT

        self.prog = self.ctx.program(
            vertex_shader=load_shader("gbuffer.vert"),
            fragment_shader=load_shader("ssrt_transmission.frag"),
        )
        self.vao = mega_buffer.get_vao(self.prog)
        self._u_ior = self.prog.get("u_IOR", None)
        self._u_screen_size = self.prog.get("u_ScreenSize", None)

        if plan is None:
            self._create_targets()
            self.resource_state = SSRTResourceState.ACTIVE
        else:
            self._apply_plan(plan)

    # ------------------------------------------------------------------
    # Targets
    # ------------------------------------------------------------------

    def _create_targets(self) -> None:
        self.mask_tex = self.ctx.texture((self.width, self.height), 1, dtype="f2")
        self.normal_tex = self.ctx.texture((self.width, self.height), 4, dtype="f2")
        self.tint_tex = self.ctx.texture((self.width, self.height), 4, dtype="f2")
        self.depth_tex = self.ctx.texture((self.width, self.height), 1, dtype="f4")
        for t in (self.mask_tex, self.normal_tex, self.tint_tex, self.depth_tex):
            t.filter = (moderngl.NEAREST, moderngl.NEAREST)
            t.repeat_x = False
            t.repeat_y = False
        # Own depth renderbuffer: the transmission pass must NOT clear or write
        # the shared opaque depth. Opaque occlusion is handled in the shader by
        # sampling the opaque depth texture.
        self._depth_rb = self.ctx.depth_renderbuffer((self.width, self.height))
        self.fbo = self.ctx.framebuffer(
            color_attachments=[self.mask_tex, self.normal_tex, self.tint_tex, self.depth_tex],
            depth_attachment=self._depth_rb,
        )
        self._clear()

    def _clear(self) -> None:
        if self.fbo is None:
            return
        self.fbo.use()
        self.fbo.clear(0.0, 0.0, 0.0, 0.0)

    def _release_targets(self) -> None:
        if self.fbo is not None:
            self.fbo.release()
        for t in (self.mask_tex, self.normal_tex, self.tint_tex, self.depth_tex):
            if t is not None:
                t.release()
        if getattr(self, "_depth_rb", None) is not None:
            self._depth_rb.release()
            self._depth_rb = None
        self.fbo = None
        self.mask_tex = None
        self.normal_tex = None
        self.tint_tex = None
        self.depth_tex = None

    def _apply_plan(self, plan: SSRTPlan) -> None:
        if plan.needs_refraction:
            if self.resource_state is SSRTResourceState.ABSENT:
                self._create_targets()
            self.resource_state = SSRTResourceState.ACTIVE
        elif self.resource_state is SSRTResourceState.ACTIVE:
            self.resource_state = SSRTResourceState.READY

    def apply_plan(self, plan: SSRTPlan) -> None:
        self._apply_plan(plan)

    def resize(self, width: int, height: int) -> None:
        new_w = max(int(width), 1)
        new_h = max(int(height), 1)
        if new_w == self.width and new_h == self.height:
            return
        self.width = new_w
        self.height = new_h
        if self.resource_state is SSRTResourceState.ABSENT:
            return
        self._release_targets()
        self._create_targets()
    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute(self, context: RenderGraphContext, mdi, g_buffer) -> None:
        plan = getattr(context, "ssrt_plan", None)
        if plan is None:
            plan = resolve_ssrt_plan(context.config)
        if not plan.needs_refraction:
            self.active_backend = "OFF"
            return
        if self.resource_state is SSRTResourceState.ABSENT or self.fbo is None:
            self.active_backend = "OFF"
            self.fallback_reason = "transmission bundle unavailable"
            return

        self.active_backend = "TRANSMISSION"
        self.fallback_reason = None

        self.fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self._clear()

        # Depth-test against the opaque depth so opaque foreground hides glass.
        # We do NOT write opaque depth; the transmission depth is its own target.
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.disable(moderngl.BLEND)

        if self._u_ior is not None:
            self._u_ior.value = min(max(float(getattr(context.config, "ssrt_refraction_ior", 1.5)), 1.0), 2.5)
        if self._u_screen_size is not None:
            self._u_screen_size.value = (float(self.width), float(self.height))

        # Bind the opaque depth for shader-side occlusion.
        self._g_buffer.depth_texture.use(location=1)

        mdi.submit(self.vao, self.prog)

        context.resources["ssrt_transmission_mask"] = self.mask_tex
        context.resources["ssrt_transmission_normal"] = self.normal_tex
        context.resources["ssrt_transmission_tint"] = self.tint_tex
        context.resources["ssrt_transmission_depth"] = self.depth_tex

    def destroy(self) -> None:
        if self.resource_state is not SSRTResourceState.ABSENT:
            self._release_targets()
        self.vao.release()
        self.prog.release()


__all__ = ["SSRTTransmissionPass"]
