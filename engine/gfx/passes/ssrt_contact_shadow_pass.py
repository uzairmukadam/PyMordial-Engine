"""SSRT Contact Shadows pass (Stage 12.5).

The first real consumer of the directed SSRT transport family. Rays are directed
toward the sun rather than sampled from a hemisphere, so this is a distinct
transport family from diffuse and specular.

The pass owns a single R16F visibility target. It is demand-driven: ABSENT until
contact shadows are enabled, ACTIVE while required, READY (retained) afterwards.
"""

from __future__ import annotations

import moderngl

from engine.gfx.render_graph import RenderGraphContext, RenderPass
from engine.gfx.shader_utils import load_shader
from engine.gfx.ssrt_plan import SSRTPlan, SSRTResourceState, resolve_ssrt_plan


class SSRTContactShadowPass(RenderPass):
    """Screen-space contact shadows via directed SSRT transport."""

    __slots__ = (
        "ctx",
        "width",
        "height",
        "resolution_scale",
        "visibility_tex",
        "resource_state",
        "prog",
        "_u",
        "_target_res_tuple",
        "requested_backend",
        "active_backend",
        "fallback_reason",
    )

    def __init__(
        self,
        ctx: moderngl.Context,
        width: int,
        height: int,
        resolution_scale: float = 1.0,
        plan: SSRTPlan | None = None,
    ) -> None:
        super().__init__(name="SSRTContactShadowPass", enabled=True)
        self.ctx = ctx
        self.requested_backend = "DIRECTED"
        self.active_backend = "DIRECTED"
        self.fallback_reason: str | None = None
        self.resolution_scale = min(max(float(resolution_scale), 0.25), 1.0)
        self.width = max(int(round(width * self.resolution_scale)), 1)
        self.height = max(int(round(height * self.resolution_scale)), 1)
        self._target_res_tuple = (float(self.width), float(self.height))

        self.visibility_tex = None
        self.resource_state = SSRTResourceState.ABSENT

        self.prog = self.ctx.compute_shader(load_shader("ssrt_contact_shadow.comp"))
        self._u = {
            name: self.prog.get(name, None)
            for name in (
                "u_TargetResolution", "u_MaxDistance", "u_Steps",
                "u_Thickness", "u_Strength",
            )
        }

        if plan is None:
            self._create_target()
            self.resource_state = SSRTResourceState.ACTIVE
        else:
            self._apply_plan(plan)

    # ------------------------------------------------------------------
    # Targets
    # ------------------------------------------------------------------

    def _create_target(self) -> None:
        self.visibility_tex = self.ctx.texture((self.width, self.height), 1, dtype="f2")
        self.visibility_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.visibility_tex.repeat_x = False
        self.visibility_tex.repeat_y = False
        # Neutral: fully visible (no additional contact shadow).
        fbo = self.ctx.framebuffer(color_attachments=[self.visibility_tex])
        try:
            fbo.clear(1.0, 0.0, 0.0, 0.0)
        finally:
            fbo.release()

    def _release_target(self) -> None:
        if self.visibility_tex is not None:
            self.visibility_tex.release()
        self.visibility_tex = None

    def _apply_plan(self, plan: SSRTPlan) -> None:
        if plan.needs_directed:
            if self.resource_state is SSRTResourceState.ABSENT:
                self._create_target()
            self.resource_state = SSRTResourceState.ACTIVE
        elif self.resource_state is SSRTResourceState.ACTIVE:
            self.resource_state = SSRTResourceState.READY

    def apply_plan(self, plan: SSRTPlan) -> None:
        self._apply_plan(plan)

    def resize(self, width: int, height: int, resolution_scale: float | None = None) -> None:
        new_scale = (
            self.resolution_scale
            if resolution_scale is None
            else min(max(float(resolution_scale), 0.25), 1.0)
        )
        new_w = max(int(round(width * new_scale)), 1)
        new_h = max(int(round(height * new_scale)), 1)
        if new_w == self.width and new_h == self.height and new_scale == self.resolution_scale:
            return
        self.resolution_scale = new_scale
        self.width = new_w
        self.height = new_h
        self._target_res_tuple = (float(self.width), float(self.height))
        if self.resource_state is SSRTResourceState.ABSENT:
            return
        self._release_target()
        self._create_target()

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute(self, context: RenderGraphContext) -> None:
        plan = getattr(context, "ssrt_plan", None)
        if plan is None:
            plan = resolve_ssrt_plan(context.config)
        if not plan.needs_directed:
            self.active_backend = "OFF"
            return
        if self.resource_state is SSRTResourceState.ABSENT:
            self.active_backend = "OFF"
            self.fallback_reason = "directed bundle unavailable"
            return

        g_buffer = context.resources.get("g_buffer")
        if g_buffer is None:
            self.active_backend = "OFF"
            self.fallback_reason = "no G-buffer"
            return

        self.active_backend = "DIRECTED"
        self.fallback_reason = None

        self.visibility_tex.bind_to_image(0, read=False, write=True)
        g_buffer.depth_texture.use(location=1)
        g_buffer.normal_metallic_texture.use(location=2)
        g_buffer.surface_id_texture.use(location=3)

        cfg = context.config
        u = self._u
        if u["u_TargetResolution"] is not None:
            u["u_TargetResolution"].value = self._target_res_tuple
        if u["u_MaxDistance"] is not None:
            u["u_MaxDistance"].value = max(
                0.01, float(getattr(cfg, "ssrt_contact_shadow_distance", 0.5))
            )
        if u["u_Steps"] is not None:
            u["u_Steps"].value = max(1, min(64, int(getattr(cfg, "ssrt_contact_shadow_steps", 16))))
        if u["u_Thickness"] is not None:
            u["u_Thickness"].value = max(
                0.001, float(getattr(cfg, "ssrt_contact_shadow_thickness", 0.05))
            )
        if u["u_Strength"] is not None:
            u["u_Strength"].value = min(
                max(float(getattr(cfg, "ssrt_contact_shadow_strength", 0.8)), 0.0), 1.0
            )

        profiler = getattr(context, "profiler", None)
        gx = (self.width + 7) // 8
        gy = (self.height + 7) // 8
        if profiler is not None:
            with profiler.region("SSRT contact shadows"):
                self.prog.run(group_x=gx, group_y=gy, group_z=1)
        else:
            self.prog.run(group_x=gx, group_y=gy, group_z=1)

        context.resources["ssrt_contact_shadow_visibility"] = self.visibility_tex

    def destroy(self) -> None:
        if self.resource_state is not SSRTResourceState.ABSENT:
            self._release_target()
        self.prog.release()
