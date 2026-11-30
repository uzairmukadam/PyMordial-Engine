"""Adaptive Multi-Range Global Illumination (SSRT-GI) Pass for PyMordial Engine.

A single screen-space diffuse GI pipeline that adapts per pixel between near,
mid and far ray ranges. It is an independent implementation: it does not call,
copy, or run any legacy GI backend.

Pipeline (two compute dispatches per frame):

1. ``ssrt_diffuse_trace.comp`` — half-resolution trace. One frame-rotated cosine ray
   per active sample, continued continuously through near -> mid -> far. Writes
   raw radiance + confidence and an auxiliary (hit distance, range class,
   confidence, miss streak) texture used for next-frame adaptation.
2. ``ssrt_gi_reconstruct.comp`` — full-resolution temporal reconstruction plus
   edge-aware spatial upscale.

Resource roles:

    raw_radiance_tex   half-res  rgb = incoming indirect radiance, a = confidence
    aux_tex            half-res  r = hit distance, g = range class, b = conf, a = miss streak
    resolved_tex       full-res  rgb = resolved radiance, a = linear view depth
    history_tex        full-res  previous resolved result (ping-pong)

Energy convention: the published texture is *incoming* indirect diffuse
radiance. The deferred resolve applies ``albedo * (1 - metallic)`` exactly
once (cosine-weighted sampling already cancels the cos/pdf term).
"""

from __future__ import annotations

import moderngl

from engine.gfx.render_graph import RenderGraphContext, RenderPass
from engine.gfx.shader_utils import load_shader
from engine.gfx.ssrt_plan import SSRTCapability, SSRTPlan, SSRTResourceState, resolve_ssrt_plan


class SSRTGIPass(RenderPass):
    """Adaptive Multi-Range Global Illumination (experimental).

    Stage 11: the pass owns two independently allocatable resource bundles.

    ``trace bundle``  half-resolution diffuse trace outputs (raw radiance, aux,
                      previous aux, shared visibility, support). One atomic
                      producer, so it is allocated and released as a unit.
    ``GI bundle``     full-resolution reconstruction/denoise outputs (resolved,
                      history, length, previous length, denoise ping-pong, lone
                      reject). Only required when GI radiance is consumed.

    A bundle is ``ABSENT`` until first required, ``ACTIVE`` while the active
    SSRT plan needs it, and ``READY`` (dormant, retained, never written) after
    the consumer is disabled so runtime toggles do not churn allocations.
    """

    __slots__ = (
        "ctx",
        "width",
        "height",
        "full_width",
        "full_height",
        "resolution_scale",
        "raw_radiance_tex",
        "aux_tex",
        "prev_aux_tex",
        "visibility_tex",
        "support_tex",
        "direction_tex",
        "resolved_tex",
        "history_tex",
        "length_tex",
        "prev_length_tex",
        "denoise_tex",
        "denoise_ping_tex",
        "black_fallback",
        "trace_prog",
        "reconstruct_prog",
        "denoise_prog",
        "lone_reject_prog",
        "lone_reject_tex",
        "_u_trace",
        "_u_recon",
        "_u_denoise",
        "_u_lone",
        "_first_frame",
        "_target_res_tuple",
        "_half_res_tuple",
        "_full_res_tuple",
        "requested_backend",
        "active_backend",
        "fallback_reason",
        "trace_state",
        "gi_state",
        "direction_state",
    )

    def __init__(
        self,
        ctx: moderngl.Context,
        width: int,
        height: int,
        resolution_scale: float = 0.5,
        plan: SSRTPlan | None = None,
    ) -> None:
        super().__init__(name="SSRTGIPass", enabled=True)
        self.ctx = ctx
        self.requested_backend = "ADAPTIVE"
        self.active_backend = "ADAPTIVE"
        self.fallback_reason: str | None = None

        self.full_width = max(int(width), 1)
        self.full_height = max(int(height), 1)
        self.resolution_scale = min(max(float(resolution_scale), 0.25), 1.0)
        self.width = max(int(round(self.full_width * self.resolution_scale)), 1)
        self.height = max(int(round(self.full_height * self.resolution_scale)), 1)
        self._target_res_tuple = (float(self.width), float(self.height))
        self._half_res_tuple = (float(self.width), float(self.height))
        self._full_res_tuple = (float(self.full_width), float(self.full_height))

        # ``plan=None`` keeps the historical behaviour (allocate everything) so
        # direct construction in tests and tooling is unchanged. The pipeline
        # always passes the resolved plan, which makes allocation demand-driven.
        self.raw_radiance_tex = None
        self.aux_tex = None
        self.prev_aux_tex = None
        self.visibility_tex = None
        self.support_tex = None
        self.direction_tex = None
        self.resolved_tex = None
        self.history_tex = None
        self.length_tex = None
        self.prev_length_tex = None
        self.denoise_tex = None
        self.denoise_ping_tex = None
        self.lone_reject_tex = None
        self.trace_state = SSRTResourceState.ABSENT
        self.gi_state = SSRTResourceState.ABSENT
        self.direction_state = SSRTResourceState.ABSENT
        if plan is None:
            self._create_trace_targets()
            self._create_gi_targets()
            self._create_direction_target()
            self.trace_state = SSRTResourceState.ACTIVE
            self.gi_state = SSRTResourceState.ACTIVE
            self.direction_state = SSRTResourceState.ACTIVE
        else:
            self._apply_plan(plan)

        self.black_fallback = self.ctx.texture((1, 1), 4, data=b"\x00" * 8, dtype="f2")

        self.trace_prog = self.ctx.compute_shader(load_shader("ssrt_diffuse_trace.comp"))
        self.reconstruct_prog = self.ctx.compute_shader(load_shader("ssrt_gi_reconstruct.comp"))
        self.denoise_prog = self.ctx.compute_shader(load_shader("ssrt_gi_denoise.comp"))
        self.lone_reject_prog = self.ctx.compute_shader(load_shader("ssrt_gi_lone_reject.comp"))

        self._u_trace = {
            name: self.trace_prog.get(name, None)
            for name in (
                "u_TargetResolution", "u_NearEnd", "u_MidEnd", "u_FarEnd",
                "u_NearSteps", "u_MidSteps", "u_FarSteps", "u_RefineIters",
                "u_Thickness", "u_Intensity", "u_RayCount", "u_RadianceClamp",
                "u_HistoryValid", "u_MidRate", "u_FarRate", "u_AORadius",
                "u_RadianceRequested", "u_VisibilityRequested",
                "u_DirectionRequested",
            )
        }
        self._u_recon = {
            name: self.reconstruct_prog.get(name, None)
            for name in (
                "u_FullResolution", "u_HalfResolution", "u_TemporalBlend",
                "u_HistoryValid", "u_PrevView", "u_PrevJitter",
                "u_SpatialStrength", "u_DepthEdge", "u_NormalEdge",
                "u_MaxHistory", "u_MissDecay",
                "u_MotionRejectStart", "u_MotionRejectEnd",
                "u_TemporalEnabled",
            )
        }
        self._u_denoise = {
            name: self.denoise_prog.get(name, None)
            for name in (
                "u_OutputGI", "u_InputGI", "u_OriginalGI",
                "u_FullResolution", "u_Step",
                "u_DenoiseStrength", "u_ApplyStrength",
                "u_DepthStrength", "u_NormalStrength",
            )
        }
        self._u_lone = {
            name: self.lone_reject_prog.get(name, None)
            for name in (
                "u_OutputGI", "u_InputGI", "u_FullResolution",
                "u_DepthStrength", "u_NormalStrength",
                "u_MinSupport", "u_DebugView",
            )
        }
        self._first_frame = True

    # ------------------------------------------------------------------
    # Targets
    # ------------------------------------------------------------------

    def _make_tex(self, w: int, h: int) -> moderngl.Texture:
        tex = self.ctx.texture((w, h), 4, dtype="f2")
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        tex.repeat_x = False
        tex.repeat_y = False
        return tex

    def _create_trace_targets(self) -> None:
        """Allocates the half-resolution diffuse trace bundle (atomic unit)."""
        self.raw_radiance_tex = self._make_tex(self.width, self.height)
        self.aux_tex = self._make_tex(self.width, self.height)
        self.prev_aux_tex = self._make_tex(self.width, self.height)
        # Shared local-diffuse visibility (Stage 3). Single-channel R16F at trace
        # resolution; consumed by SSRT AO. Owned here because Stage 3 evolves the
        # SSRT-GI diffuse workload (no separate shared-resource owner yet).
        self.visibility_tex = self.ctx.texture((self.width, self.height), 1, dtype="f2")
        self.visibility_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.visibility_tex.repeat_x = False
        self.visibility_tex.repeat_y = False
        # Stage 8.3: current-frame sample support at trace resolution (R16F).
        self.support_tex = self.ctx.texture((self.width, self.height), 1, dtype="f2")
        self.support_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.support_tex.repeat_x = False
        self.support_tex.repeat_y = False

    def _create_direction_target(self) -> None:
        """Allocates the bent/open direction target (Stage 12.1).

        RGBA16F at trace resolution: RG = octahedral view-space direction,
        B = direction support, A = 1.0 validity marker. RGBA16F is used because
        the octahedral encoding needs signed values and the support channel must
        survive alongside it without a second texture.
        """
        self.direction_tex = self._make_tex(self.width, self.height)

    def _release_direction_target(self) -> None:
        if self.direction_tex is not None:
            self.direction_tex.release()
        self.direction_tex = None

    def _create_gi_targets(self) -> None:
        """Allocates the full-resolution GI reconstruction/denoise bundle."""
        self.resolved_tex = self._make_tex(self.full_width, self.full_height)
        self.history_tex = self._make_tex(self.full_width, self.full_height)
        self.length_tex = self._make_tex(self.full_width, self.full_height)
        self.prev_length_tex = self._make_tex(self.full_width, self.full_height)
        # Stage 8.1: experimental denoiser output (identity pass-through).
        self.denoise_tex = self._make_tex(self.full_width, self.full_height)
        # Stage 8.2: second full-res target for multi-iteration ping-pong.
        self.denoise_ping_tex = self._make_tex(self.full_width, self.full_height)
        # Stage 10: full-res target for lone-sample rejection (pre-denoise).
        self.lone_reject_tex = self._make_tex(self.full_width, self.full_height)

    def _release_trace_targets(self) -> None:
        for tex in (
            self.raw_radiance_tex, self.aux_tex, self.prev_aux_tex,
            self.visibility_tex, self.support_tex,
        ):
            if tex is not None:
                tex.release()
        self.raw_radiance_tex = None
        self.aux_tex = None
        self.prev_aux_tex = None
        self.visibility_tex = None
        self.support_tex = None

    def _release_gi_targets(self) -> None:
        for tex in (
            self.resolved_tex, self.history_tex,
            self.length_tex, self.prev_length_tex,
            self.denoise_tex, self.denoise_ping_tex,
            self.lone_reject_tex,
        ):
            if tex is not None:
                tex.release()
        self.resolved_tex = None
        self.history_tex = None
        self.length_tex = None
        self.prev_length_tex = None
        self.denoise_tex = None
        self.denoise_ping_tex = None
        self.lone_reject_tex = None

    def _create_targets(self) -> None:
        """Allocates both bundles (legacy entry point used by resize)."""
        self._create_trace_targets()
        self._create_gi_targets()
        self._create_direction_target()

    def _release_targets(self) -> None:
        """Releases both bundles (legacy entry point used by destroy)."""
        self._release_trace_targets()
        self._release_gi_targets()
        self._release_direction_target()

    def _apply_plan(self, plan: SSRTPlan) -> None:
        """Reconciles allocated bundles with the plan's requirements.

        Never-enabled bundles stay ``ABSENT``; disabled bundles are retained as
        ``READY`` so repeated runtime toggles do not reallocate. Newly allocated
        bundles are cleared to their neutral value and history is invalidated.
        """
        if plan.needs_diffuse_trace:
            if self.trace_state is SSRTResourceState.ABSENT:
                self._create_trace_targets()
                self._clear_trace_targets()
                self._first_frame = True
            self.trace_state = SSRTResourceState.ACTIVE
        elif self.trace_state is SSRTResourceState.ACTIVE:
            self.trace_state = SSRTResourceState.READY

        if plan.needs_gi_bundle:
            if self.gi_state is SSRTResourceState.ABSENT:
                self._create_gi_targets()
                self._clear_gi_targets()
                self._first_frame = True
            self.gi_state = SSRTResourceState.ACTIVE
        elif self.gi_state is SSRTResourceState.ACTIVE:
            self.gi_state = SSRTResourceState.READY
            # A dormant GI bundle must not resume from stale history.
            self._first_frame = True

        # Stage 12.1: the bent direction is its own optional bundle so ordinary
        # GI/AO never pay for it.
        if plan.needs_direction:
            if self.direction_state is SSRTResourceState.ABSENT:
                self._create_direction_target()
                self._clear_direction_target()
            self.direction_state = SSRTResourceState.ACTIVE
        elif self.direction_state is SSRTResourceState.ACTIVE:
            self.direction_state = SSRTResourceState.READY

    def _clear_tex(self, tex: moderngl.Texture, r: float, g: float, b: float, a: float) -> None:
        """Clears a texture to a neutral value via a throwaway framebuffer."""
        fbo = self.ctx.framebuffer(color_attachments=[tex])
        try:
            fbo.clear(r, g, b, a)
        finally:
            fbo.release()

    def _clear_trace_targets(self) -> None:
        """Initialises the trace bundle to neutral values (no undefined reads)."""
        for tex in (self.raw_radiance_tex, self.aux_tex, self.prev_aux_tex):
            self._clear_tex(tex, 0.0, 0.0, 0.0, 0.0)
        # Open sky / no occluder is fully visible.
        self._clear_tex(self.visibility_tex, 1.0, 0.0, 0.0, 0.0)
        self._clear_tex(self.support_tex, 0.0, 0.0, 0.0, 0.0)

    def _clear_gi_targets(self) -> None:
        """Initialises the GI bundle to zero radiance / zero depth."""
        for tex in (
            self.resolved_tex, self.history_tex,
            self.length_tex, self.prev_length_tex,
            self.denoise_tex, self.denoise_ping_tex,
            self.lone_reject_tex,
        ):
            self._clear_tex(tex, 0.0, 0.0, 0.0, 0.0)

    def _clear_direction_target(self) -> None:
        """Neutral direction: zero support, zero encoded direction."""
        self._clear_tex(self.direction_tex, 0.0, 0.0, 0.0, 0.0)

    def apply_plan(self, plan: SSRTPlan) -> None:
        """Public entry point for the pipeline's atomic plan activation."""
        self._apply_plan(plan)

    def invalidate_history(self) -> None:
        """Forces the next frame to discard temporal history."""
        self._first_frame = True

    def resize(self, width: int, height: int, resolution_scale: float | None = None) -> None:
        new_scale = self.resolution_scale if resolution_scale is None else min(max(float(resolution_scale), 0.25), 1.0)
        new_full_w = max(int(width), 1)
        new_full_h = max(int(height), 1)
        new_w = max(int(round(new_full_w * new_scale)), 1)
        new_h = max(int(round(new_full_h * new_scale)), 1)
        if (new_w == self.width and new_h == self.height
                and new_full_w == self.full_width and new_full_h == self.full_height
                and new_scale == self.resolution_scale):
            return

        self.resolution_scale = new_scale
        self.full_width, self.full_height = new_full_w, new_full_h
        self.width, self.height = new_w, new_h
        self._target_res_tuple = (float(self.width), float(self.height))
        self._half_res_tuple = (float(self.width), float(self.height))
        self._full_res_tuple = (float(self.full_width), float(self.full_height))

        # Only reallocate bundles that exist. ABSENT bundles stay ABSENT so a
        # resize never pays for a family that was never enabled.
        if self.trace_state is not SSRTResourceState.ABSENT:
            self._release_trace_targets()
            self._create_trace_targets()
        if self.gi_state is not SSRTResourceState.ABSENT:
            self._release_gi_targets()
            self._create_gi_targets()
        if self.direction_state is not SSRTResourceState.ABSENT:
            self._release_direction_target()
            self._create_direction_target()
        self._first_frame = True

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute(self, context: RenderGraphContext) -> None:
        # Stage 11: the active SSRT plan is authoritative. The pass never
        # re-derives requirements from config strings, so a requested-but-not-
        # activated feature cannot dispatch work.
        plan = getattr(context, "ssrt_plan", None)
        if plan is None:
            plan = resolve_ssrt_plan(context.config)
        radiance_requested = plan.has(SSRTCapability.DIFFUSE_RADIANCE)
        visibility_requested = plan.has(SSRTCapability.DIFFUSE_VISIBILITY)
        direction_requested = plan.needs_direction
        self.requested_backend = "ADAPTIVE"
        self.fallback_reason = None
        if not radiance_requested and not visibility_requested and not direction_requested:
            self.active_backend = "OFF"
            context.resources["ssrt_gi_texture"] = self.black_fallback
            self.invalidate_history()
            return

        if self.trace_state is SSRTResourceState.ABSENT:
            # The plan requires the trace but the bundle was never prepared.
            self.active_backend = "OFF"
            self.fallback_reason = "diffuse trace bundle unavailable"
            context.resources["ssrt_gi_texture"] = self.black_fallback
            self.invalidate_history()
            return

        g_buffer = context.resources.get("g_buffer")
        if g_buffer is None:
            self.active_backend = "OFF"
            self.fallback_reason = "no G-buffer"
            context.resources["ssrt_gi_texture"] = self.black_fallback
            self.invalidate_history()
            return

        self.active_backend = "ADAPTIVE"
        profiler = getattr(context, "profiler", None)
        if profiler is not None:
            with profiler.region("SSRT-GI trace"):
                self._trace(context, g_buffer, radiance_requested, visibility_requested,
                            direction_requested)
        else:
            self._trace(context, g_buffer, radiance_requested, visibility_requested,
                        direction_requested)
        # Publish raw + aux diagnostics BEFORE the ping-pong swap so the
        # resources reference this frame's freshly written textures.
        context.resources["ssrt_gi_raw_texture"] = self.raw_radiance_tex
        context.resources["ssrt_gi_aux_texture"] = self.aux_tex
        # Shared local-diffuse visibility for SSRT AO (Stage 3).
        context.resources["ssrt_diffuse_visibility_raw"] = self.visibility_tex
        # Stage 8.3: current-frame sample support (trace resolution).
        context.resources["ssrt_gi_support_texture"] = self.support_tex
        # Stage 12.1: bent/open direction, published only when it is produced.
        if direction_requested and self.direction_tex is not None:
            context.resources["ssrt_diffuse_direction_raw"] = self.direction_tex

        if radiance_requested and self.gi_state is not SSRTResourceState.ABSENT:
            if profiler is not None:
                with profiler.region("SSRT-GI reconstruct"):
                    self._reconstruct(context, g_buffer)
            else:
                self._reconstruct(context, g_buffer)

            # Stage 9/10 production pipeline:
            #   reconstruct -> [lone-sample rejection] -> [weighted+geometry denoise]
            # Lone rejection runs BEFORE denoising so an isolated bad sample is
            # never spread into its neighbours by the spatial filter.
            published = self.resolved_tex
            denoise_src = self.resolved_tex

            if bool(getattr(context.config, "ssrt_gi_lone_reject_enabled", True)):
                if profiler is not None:
                    with profiler.region("SSRT-GI lone reject"):
                        self._lone_reject(context, g_buffer)
                else:
                    self._lone_reject(context, g_buffer)
                denoise_src = self.lone_reject_tex
                published = self.lone_reject_tex

            iterations = max(0, min(5, int(getattr(context.config, "ssrt_gi_denoise_iterations", 2))))
            if iterations > 0:
                if profiler is not None:
                    with profiler.region("SSRT-GI denoise"):
                        self._denoise(context, g_buffer, denoise_src, iterations)
                else:
                    self._denoise(context, g_buffer, denoise_src, iterations)
                published = self.denoise_tex

            context.resources["ssrt_gi_texture"] = published

            # Ping-pong: resolved becomes next frame's history; aux becomes prev-aux.
            self.resolved_tex, self.history_tex = self.history_tex, self.resolved_tex
            self.aux_tex, self.prev_aux_tex = self.prev_aux_tex, self.aux_tex
            self.length_tex, self.prev_length_tex = self.prev_length_tex, self.length_tex
            self._first_frame = False
        else:
            # Visibility-only: no GI reconstruction, no temporal history advance.
            # Keep SSRT-GI's history invalid so a later SSRT-GI enable starts clean.
            context.resources["ssrt_gi_texture"] = self.black_fallback
            self.invalidate_history()

    def _trace(self, context: RenderGraphContext, g_buffer,
               radiance_requested: bool = True, visibility_requested: bool = True,
               direction_requested: bool = False) -> None:
        cfg = context.config
        self.raw_radiance_tex.bind_to_image(0, read=False, write=True)
        self.aux_tex.bind_to_image(1, read=False, write=True)
        self.visibility_tex.bind_to_image(2, read=False, write=True)
        self.support_tex.bind_to_image(3, read=False, write=True)
        # Stage 12.1: the direction image must always be bound (the shader
        # declares it), but it is only written when requested.
        direction_tex = self.direction_tex if self.direction_tex is not None else self.support_tex
        direction_tex.bind_to_image(4, read=False, write=True)

        g_buffer.depth_texture.use(location=1)
        g_buffer.normal_metallic_texture.use(location=2)
        g_buffer.albedo_roughness_texture.use(location=3)
        g_buffer.surface_id_texture.use(location=4)

        direct_tex = context.resources.get("direct_radiance_texture", None)
        if direct_tex is None:
            direct_tex = g_buffer.albedo_roughness_texture
        direct_tex.use(location=5)
        self.prev_aux_tex.use(location=6)  # previous-frame aux (separate texture, no hazard)

        u = self._u_trace
        if u["u_TargetResolution"] is not None:
            u["u_TargetResolution"].value = self._target_res_tuple
        # Range boundaries: enforce 0 < near < mid < far with safe ordering.
        near_end = max(float(getattr(cfg, "ssrt_gi_near_end", 3.0)), 0.1)
        mid_end = max(float(getattr(cfg, "ssrt_gi_mid_end", 12.0)), near_end + 0.1)
        far_end = max(float(getattr(cfg, "ssrt_gi_far_end", 40.0)), mid_end + 0.1)
        if u["u_NearEnd"] is not None:
            u["u_NearEnd"].value = near_end
        if u["u_MidEnd"] is not None:
            u["u_MidEnd"].value = mid_end
        if u["u_FarEnd"] is not None:
            u["u_FarEnd"].value = far_end
        if u["u_NearSteps"] is not None:
            u["u_NearSteps"].value = max(1, min(32, int(getattr(cfg, "ssrt_gi_near_steps", 7))))
        if u["u_MidSteps"] is not None:
            u["u_MidSteps"].value = max(1, min(32, int(getattr(cfg, "ssrt_gi_mid_steps", 5))))
        if u["u_FarSteps"] is not None:
            u["u_FarSteps"].value = max(1, min(32, int(getattr(cfg, "ssrt_gi_far_steps", 4))))
        if u["u_RefineIters"] is not None:
            u["u_RefineIters"].value = max(0, min(8, int(getattr(cfg, "ssrt_gi_near_refine_steps", 3))))
        if u["u_Thickness"] is not None:
            u["u_Thickness"].value = float(getattr(cfg, "ssrt_gi_thickness", 0.30))
        if u["u_Intensity"] is not None:
            u["u_Intensity"].value = float(getattr(cfg, "ssrt_gi_intensity", 1.0))
        if u["u_RayCount"] is not None:
            ray_count = max(1, min(32, int(getattr(cfg, "ssrt_gi_ray_count", 1))))
            # Stage 12 repair: the bent direction is a *directional statistic*
            # (the openness-weighted mean of the sampled hemisphere). A single
            # ray cannot estimate a mean, so it produces pure per-pixel noise
            # that is useless to any consumer. When the direction is requested we
            # raise the ray count to a minimum that yields a stable estimate.
            if direction_requested:
                ray_count = max(ray_count, 8)
            u["u_RayCount"].value = ray_count
        if u["u_RadianceClamp"] is not None:
            u["u_RadianceClamp"].value = max(0.1, float(getattr(cfg, "ssrt_gi_radiance_clamp", 4.0)))
        if u["u_HistoryValid"] is not None:
            u["u_HistoryValid"].value = 0 if self._first_frame else 1
        if u["u_MidRate"] is not None:
            u["u_MidRate"].value = max(1, int(getattr(cfg, "ssrt_gi_mid_rate", 2)))
        if u["u_FarRate"] is not None:
            u["u_FarRate"].value = max(1, int(getattr(cfg, "ssrt_gi_far_rate", 4)))
        if u["u_AORadius"] is not None:
            u["u_AORadius"].value = max(0.05, float(getattr(cfg, "ssrt_ao_radius", 0.5)))
        if u["u_RadianceRequested"] is not None:
            u["u_RadianceRequested"].value = 1 if radiance_requested else 0
        if u["u_VisibilityRequested"] is not None:
            u["u_VisibilityRequested"].value = 1 if visibility_requested else 0
        if u["u_DirectionRequested"] is not None:
            u["u_DirectionRequested"].value = 1 if direction_requested else 0

        gx = (self.width + 7) // 8
        gy = (self.height + 7) // 8
        self.trace_prog.run(group_x=gx, group_y=gy, group_z=1)

    def _reconstruct(self, context: RenderGraphContext, g_buffer) -> None:
        cfg = context.config
        self.resolved_tex.bind_to_image(0, read=False, write=True)
        self.length_tex.bind_to_image(1, read=False, write=True)

        self.raw_radiance_tex.use(location=1)
        g_buffer.depth_texture.use(location=2)
        g_buffer.normal_metallic_texture.use(location=3)
        g_buffer.surface_id_texture.use(location=4)
        self.history_tex.use(location=5)
        g_buffer.velocity_texture.use(location=6)
        self.aux_tex.use(location=7)
        self.prev_length_tex.use(location=8)

        u = self._u_recon
        if u["u_FullResolution"] is not None:
            u["u_FullResolution"].value = self._full_res_tuple
        if u["u_HalfResolution"] is not None:
            u["u_HalfResolution"].value = self._half_res_tuple
        if u["u_TemporalBlend"] is not None:
            u["u_TemporalBlend"].value = float(getattr(cfg, "ssrt_gi_temporal_blend", 0.90))
        if u["u_HistoryValid"] is not None:
            u["u_HistoryValid"].value = 0 if self._first_frame else 1
        if u["u_PrevView"] is not None:
            prev_view = context.resources.get("prev_view")
            if prev_view is not None:
                u["u_PrevView"].write(prev_view.tobytes())
        if u["u_PrevJitter"] is not None:
            prev_jitter = context.resources.get("prev_jitter", (0.0, 0.0))
            u["u_PrevJitter"].value = (float(prev_jitter[0]), float(prev_jitter[1]))
        if u["u_SpatialStrength"] is not None:
            u["u_SpatialStrength"].value = max(0.0, min(1.0, float(getattr(cfg, "ssrt_gi_spatial_strength", 1.0))))
        if u["u_DepthEdge"] is not None:
            u["u_DepthEdge"].value = max(0.1, float(getattr(cfg, "ssrt_gi_depth_edge", 1.0)))
        if u["u_NormalEdge"] is not None:
            u["u_NormalEdge"].value = max(1.0, float(getattr(cfg, "ssrt_gi_normal_edge", 16.0)))
        if u["u_MaxHistory"] is not None:
            u["u_MaxHistory"].value = max(1.0, float(getattr(cfg, "ssrt_gi_max_history", 32.0)))
        if u["u_MissDecay"] is not None:
            u["u_MissDecay"].value = min(max(float(getattr(cfg, "ssrt_gi_miss_decay", 0.90)), 0.0), 1.0)
        if u["u_MotionRejectStart"] is not None:
            u["u_MotionRejectStart"].value = max(0.0, float(getattr(cfg, "ssrt_gi_motion_reject_start", 2.0)))
        if u["u_MotionRejectEnd"] is not None:
            start = max(0.0, float(getattr(cfg, "ssrt_gi_motion_reject_start", 2.0)))
            u["u_MotionRejectEnd"].value = max(start + 1e-3, float(getattr(cfg, "ssrt_gi_motion_reject_end", 24.0)))
        if u["u_TemporalEnabled"] is not None:
            u["u_TemporalEnabled"].value = 1 if bool(getattr(cfg, "ssrt_gi_temporal_enabled", True)) else 0

        gx = (self.full_width + 7) // 8
        gy = (self.full_height + 7) // 8
        self.reconstruct_prog.run(group_x=gx, group_y=gy, group_z=1)

    def _lone_reject(self, context: RenderGraphContext, g_buffer) -> None:
        """Stage 10: reject isolated samples with no compatible local support.

        Runs at full resolution on the reconstructed GI, before denoising.
        Never brightens, never inspects radiance magnitude.
        """
        cfg = context.config
        self.lone_reject_tex.bind_to_image(0, read=False, write=True)
        self.resolved_tex.bind_to_image(1, read=True, write=False)

        g_buffer.depth_texture.use(location=2)
        g_buffer.normal_metallic_texture.use(location=3)
        g_buffer.surface_id_texture.use(location=4)
        # Authoritative SSRT sample validity (trace-res hits/rayCount).
        self.support_tex.use(location=5)

        u = self._u_lone
        if u["u_FullResolution"] is not None:
            u["u_FullResolution"].value = self._full_res_tuple
        if u["u_DepthStrength"] is not None:
            u["u_DepthStrength"].value = max(0.1, float(getattr(cfg, "ssrt_gi_denoise_depth_strength", 1.0)))
        if u["u_NormalStrength"] is not None:
            u["u_NormalStrength"].value = max(1.0, float(getattr(cfg, "ssrt_gi_denoise_normal_strength", 16.0)))
        if u["u_MinSupport"] is not None:
            u["u_MinSupport"].value = max(1, min(8, int(getattr(cfg, "ssrt_gi_lone_reject_min_support", 2))))
        if u["u_DebugView"] is not None:
            u["u_DebugView"].value = int(getattr(cfg, "ssrt_gi_lone_reject_debug", 0))

        gx = (self.full_width + 7) // 8
        gy = (self.full_height + 7) // 8
        self.lone_reject_prog.run(group_x=gx, group_y=gy, group_z=1)

    def _denoise(self, context: RenderGraphContext, g_buffer, src_tex, iterations: int) -> None:
        """Stage 9 production denoiser: Weighted + Geometry-Guided, N iterations.

        Every iteration applies the same filter; only the sample step changes
        (1, 2, 4, 8, ...). Strength is applied once, at the final iteration,
        against the original pre-denoise input.
        """
        cfg = context.config

        u = self._u_denoise
        if u["u_FullResolution"] is not None:
            u["u_FullResolution"].value = self._full_res_tuple
        if u["u_DenoiseStrength"] is not None:
            u["u_DenoiseStrength"].value = min(max(float(getattr(cfg, "ssrt_gi_denoise_strength", 1.0)), 0.0), 1.0)
        if u["u_DepthStrength"] is not None:
            u["u_DepthStrength"].value = max(0.1, float(getattr(cfg, "ssrt_gi_denoise_depth_strength", 1.0)))
        if u["u_NormalStrength"] is not None:
            u["u_NormalStrength"].value = max(1.0, float(getattr(cfg, "ssrt_gi_denoise_normal_strength", 16.0)))

        gx = (self.full_width + 7) // 8
        gy = (self.full_height + 7) // 8

        # Bind the static guidance inputs once; they are re-sampled per pixel.
        g_buffer.depth_texture.use(location=3)
        g_buffer.normal_metallic_texture.use(location=4)
        g_buffer.surface_id_texture.use(location=5)

        src = src_tex
        for it in range(iterations):
            step = float(1 << it)  # 1, 2, 4, 8, ...
            last = it == iterations - 1
            dst = self.denoise_tex if last else self.denoise_ping_tex

            dst.bind_to_image(0, read=False, write=True)
            src.bind_to_image(1, read=True, write=False)
            src_tex.bind_to_image(2, read=True, write=False)

            if u["u_Step"] is not None:
                u["u_Step"].value = step
            if u["u_ApplyStrength"] is not None:
                u["u_ApplyStrength"].value = 1 if last else 0

            self.denoise_prog.run(group_x=gx, group_y=gy, group_z=1)
            src = dst

    def destroy(self) -> None:
        self._release_targets()
        self.black_fallback.release()
        self.trace_prog.release()
        self.reconstruct_prog.release()
        self.denoise_prog.release()
        self.lone_reject_prog.release()
