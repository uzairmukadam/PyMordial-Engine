"""SSRT Screen-Space Refraction pass (Stage 12.6).

Supplementary transport for transmissive materials. Forward+ remains responsible
for transparent-material shading; this pass only produces the transmitted scene
contribution.

The pass owns a single RGBA16F target. It is demand-driven: ABSENT until
refraction is enabled, ACTIVE while required, READY (retained) afterwards.
"""

from __future__ import annotations

import moderngl

from engine.gfx.render_graph import RenderGraphContext, RenderPass
from engine.gfx.shader_utils import load_shader
from engine.gfx.ssrt_plan import SSRTPlan, SSRTResourceState, resolve_ssrt_plan


class SSRTRefractionPass(RenderPass):
    """Screen-space refraction for transmissive materials."""

    __slots__ = (
        "ctx",
        "width",
        "height",
        "resolution_scale",
        "refraction_tex",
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
        super().__init__(name="SSRTRefractionPass", enabled=True)
        self.ctx = ctx
        self.requested_backend = "REFRACTION"
        self.active_backend = "REFRACTION"
        self.fallback_reason: str | None = None
        self.resolution_scale = min(max(float(resolution_scale), 0.25), 1.0)
        self.width = max(int(round(width * self.resolution_scale)), 1)
        self.height = max(int(round(height * self.resolution_scale)), 1)
        self._target_res_tuple = (float(self.width), float(self.height))

        self.refraction_tex = None
        self.resource_state = SSRTResourceState.ABSENT

        self.prog = self.ctx.compute_shader(load_shader("ssrt_refraction.comp"))
        self._u = {
            name: self.prog.get(name, None)
            for name in (
                "u_TargetResolution", "u_MaxDistance", "u_Steps",
                "u_Thickness", "u_IOR", "u_TransmissionEnabled",
            )
        }

        if plan is None:
            self._create_target()
            self.resource_state = SSRTResourceState.ACTIVE
        else:
            self._apply_plan(plan)

    def _create_target(self) -> None:
        self.refraction_tex = self.ctx.texture((self.width, self.height), 4, dtype="f2")
        self.refraction_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.refraction_tex.repeat_x = False
        self.refraction_tex.repeat_y = False
        # Neutral: zero transmitted radiance, zero validity.
        fbo = self.ctx.framebuffer(color_attachments=[self.refraction_tex])
        try:
            fbo.clear(0.0, 0.0, 0.0, 0.0)
        finally:
            fbo.release()

    def _release_target(self) -> None:
        if self.refraction_tex is not None:
            self.refraction_tex.release()
        self.refraction_tex = None

    def _apply_plan(self, plan: SSRTPlan) -> None:
        if plan.needs_refraction:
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

    def execute(self, context: RenderGraphContext) -> None:
        plan = getattr(context, "ssrt_plan", None)
        if plan is None:
            plan = resolve_ssrt_plan(context.config)
        if not plan.needs_refraction:
            self.active_backend = "OFF"
            return
        if self.resource_state is SSRTResourceState.ABSENT:
            self.active_backend = "OFF"
            self.fallback_reason = "refraction bundle unavailable"
            return

        g_buffer = context.resources.get("g_buffer")
        if g_buffer is None:
            self.active_backend = "OFF"
            self.fallback_reason = "no G-buffer"
            return

        scene_tex = context.resources.get("base_hdr", g_buffer.albedo_roughness_texture)
        trans_mask = context.resources.get("ssrt_transmission_mask")
        trans_normal = context.resources.get("ssrt_transmission_normal")
        trans_tint = context.resources.get("ssrt_transmission_tint")
        trans_depth = context.resources.get("ssrt_transmission_depth")
        if trans_mask is None or trans_normal is None or trans_tint is None or trans_depth is None:
            self.active_backend = "OFF"
            self.fallback_reason = "no transmission attributes"
            return

        self.active_backend = "REFRACTION"
        self.fallback_reason = None

        self.refraction_tex.bind_to_image(0, read=False, write=True)
        g_buffer.depth_texture.use(location=1)
        g_buffer.normal_metallic_texture.use(location=2)
        g_buffer.surface_id_texture.use(location=3)
        scene_tex.use(location=4)
        trans_mask.use(location=5)
        trans_normal.use(location=6)
        trans_tint.use(location=7)
        trans_depth.use(location=8)

        cfg = context.config
        u = self._u
        if u["u_TargetResolution"] is not None:
            u["u_TargetResolution"].value = self._target_res_tuple
        if u["u_MaxDistance"] is not None:
            u["u_MaxDistance"].value = max(
                0.01, float(getattr(cfg, "ssrt_refraction_max_distance", 8.0))
            )
        if u["u_Steps"] is not None:
            u["u_Steps"].value = max(1, min(128, int(getattr(cfg, "ssrt_refraction_steps", 32))))
        if u["u_Thickness"] is not None:
            u["u_Thickness"].value = max(
                0.001, float(getattr(cfg, "ssrt_refraction_thickness", 0.2))
            )
        if u["u_IOR"] is not None:
            u["u_IOR"].value = min(max(float(getattr(cfg, "ssrt_refraction_ior", 1.5)), 1.0), 2.5)
        if u["u_TransmissionEnabled"] is not None:
            u["u_TransmissionEnabled"].value = 1.0

        profiler = getattr(context, "profiler", None)
        gx = (self.width + 7) // 8
        gy = (self.height + 7) // 8
        if profiler is not None:
            with profiler.region("SSRT refraction"):
                self.prog.run(group_x=gx, group_y=gy, group_z=1)
        else:
            self.prog.run(group_x=gx, group_y=gy, group_z=1)

        context.resources["ssrt_refraction_texture"] = self.refraction_tex

    def destroy(self) -> None:
        if self.resource_state is not SSRTResourceState.ABSENT:
            self._release_target()
        self.prog.release()
