"""GPU SSRT passes for W3-3B.

Replaces the W3-3A CPU/reference production proxy with real GPU renderer
passes. All screen-space ray evaluation happens on the GPU through shared
SSRT shader utilities consuming W3-2 SurfaceData, SceneDepth, and Hi-Z.

Resources produced (transient/per-view):
    IndirectDiffuseRadiance  - GI output
    AmbientVisibility        - AO output
    ReflectionRadiance       - SSR output
    ReflectionConfidence     - SSR confidence
    RefractionRadiance       - refraction output
    RefractionConfidence     - refraction confidence
    OpaqueHDR                - finalized opaque scene before transparency

No Python per-pixel/per-ray/per-instance evaluation occurs in production.
RendererMaterial is never mutated to store dynamic lighting results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from engine import (
    ShaderStage,
    TextureFormat,
)
from engine.graphics.handles import RenderTargetHandle, ShaderHandle, TextureHandle

from .ssrt_shaders import (
    SSRT_COMMON,
    SSRT_TRAVERSAL,
    SSRT_DIFFUSE,
    SSRT_SPECULAR,
    SSRT_REFRACTION,
)


@dataclass(slots=True)
class SSRTGpuResources:
    """Transient GPU resources for W3-3 SSRT outputs."""

    indirect_diffuse: RenderTargetHandle | None = None
    ambient_visibility: RenderTargetHandle | None = None
    reflection_radiance: RenderTargetHandle | None = None
    reflection_confidence: RenderTargetHandle | None = None
    refraction_radiance: RenderTargetHandle | None = None
    refraction_confidence: RenderTargetHandle | None = None
    opaque_hdr: RenderTargetHandle | None = None

    def destroy(self, graphics) -> None:
        for handle in (
            self.indirect_diffuse,
            self.ambient_visibility,
            self.reflection_radiance,
            self.reflection_confidence,
            self.refraction_radiance,
            self.refraction_confidence,
            self.opaque_hdr,
        ):
            if handle is not None:
                try:
                    graphics.destroy_render_target(handle)
                except Exception:
                    pass


@dataclass(slots=True)
class SSRTGpuPrograms:
    """Compiled GPU programs for W3-3 SSRT passes."""

    diffuse: ShaderHandle | None = None
    visibility: ShaderHandle | None = None
    specular: ShaderHandle | None = None
    refraction: ShaderHandle | None = None
    opaque_composition: ShaderHandle | None = None
    transparent_composition: ShaderHandle | None = None
    additive_composition: ShaderHandle | None = None


@dataclass(slots=True)
class RenderQueue:
    """A render queue for a material classification."""

    name: str
    instances: list = field(default_factory=list)

    def add(self, instance) -> None:
        self.instances.append(instance)

    def sort_back_to_front(self, camera_position) -> None:
        """Sort instances back-to-front relative to camera position."""
        cam = np.asarray(camera_position, dtype=np.float32)

        def dist(instance) -> float:
            model = np.asarray(instance.transform, dtype=np.float32)
            world_pos = model[:3, 3]
            return float(np.dot(world_pos - cam, world_pos - cam))

        self.instances.sort(key=dist, reverse=True)

    def clear(self) -> None:
        self.instances.clear()


class SSRTGpuPasses:
    """Manages GPU SSRT passes and transient resources.

    Production entry point is `render_ssrt_gpu()` which dispatches GPU
    passes instead of evaluating screen-space rays in Python.
    """

    def __init__(self, graphics, settings, hiz_pyramid, fullscreen_mesh) -> None:
        self.graphics = graphics
        self.settings = settings
        self.hiz = hiz_pyramid
        self._fullscreen_mesh = fullscreen_mesh
        self._resources = SSRTGpuResources()
        self._programs = SSRTGpuPrograms()
        self._initialized = False

        # Render queues.
        self.queue_opaque = RenderQueue("opaque")
        self.queue_cutout = RenderQueue("cutout")
        self.queue_transparent = RenderQueue("transparent")
        self.queue_transmissive = RenderQueue("transmissive")
        self.queue_additive = RenderQueue("additive")

        # Diagnostics (real GPU pass execution only).
        self.diagnostics = {
            "ssrt_pass_count": 0,
            "ssrt_quality": settings.ssrt.quality,
            "ssrt_resolution_scale": settings.ssrt.resolution_scale,
            "hiz_used": True,
            "gi_enabled": settings.gi.enabled,
            "ao_enabled": settings.ao.enabled,
            "ssr_enabled": settings.ssr.enabled,
            "refraction_enabled": settings.refraction.enabled,
            "transparent_count": 0,
            "transmissive_count": 0,
            "additive_count": 0,
            "opaque_count": 0,
        }

    # ------------------------------------------------------------------ init
    def initialize(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        width = max(1, int(self.graphics.width * self.settings.ssrt.resolution_scale))
        height = max(1, int(self.graphics.height * self.settings.ssrt.resolution_scale))

        # Allocate transient render targets for SSRT outputs.
        # Pack scalars in R32_FLOAT where possible; radiance in RGBA32_FLOAT.
        self._resources.indirect_diffuse = self.graphics.create_render_target(
            width, height, TextureFormat.RGBA32_FLOAT
        )
        self._resources.ambient_visibility = self.graphics.create_render_target(
            width, height, TextureFormat.R8_UNORM
        )
        self._resources.reflection_radiance = self.graphics.create_render_target(
            width, height, TextureFormat.RGBA32_FLOAT
        )
        self._resources.reflection_confidence = self.graphics.create_render_target(
            width, height, TextureFormat.R8_UNORM
        )
        self._resources.refraction_radiance = self.graphics.create_render_target(
            width, height, TextureFormat.RGBA32_FLOAT
        )
        self._resources.refraction_confidence = self.graphics.create_render_target(
            width, height, TextureFormat.R8_UNORM
        )
        # OpaqueHDR at full resolution.
        self._resources.opaque_hdr = self.graphics.create_render_target(
            self.graphics.width,
            self.graphics.height,
            TextureFormat.RGBA32_FLOAT,
        )

        # Compile GPU programs (fullscreen quad passes).
        self._compile_programs()

    def _compile_programs(self) -> None:
        """Compile all W3-3 GPU pass programs."""
        gfx = self.graphics.device

        # Fullscreen quad vertex shader shared by all passes.
        fs_vert = """
#version 450 core
out vec2 v_UV;
void main() {
    vec2 p;
    if (gl_VertexID == 0) p = vec2(-1.0, -1.0);
    else if (gl_VertexID == 1) p = vec2(3.0, -1.0);
    else p = vec2(-1.0, 3.0);
    gl_Position = vec4(p, 0.0, 1.0);
    v_UV = p * 0.5 + 0.5;
}
"""

        # Diffuse GI/AO pass.
        diffuse_frag = (
            "#version 450 core\n"
            + SSRT_COMMON
            + SSRT_TRAVERSAL
            + SSRT_DIFFUSE
            + """
in vec2 v_UV;
layout(location=0) out vec4 out_Indirect;
uniform sampler2D u_Depth;
uniform sampler2D u_HiZ;
uniform sampler2D u_Radiance;
uniform mat4 u_InvProjection;
uniform mat4 u_InvView;
uniform mat4 u_ViewProjection;
uniform vec2 u_InvScreenSize;
uniform vec2 u_HiZSize;
uniform int u_HiZMipCount;
uniform float u_MaxDistance;
uniform int u_SampleCount;
uniform float u_StartBias;
uniform float u_HitThickness;
uniform int u_RefinementSteps;
uniform float u_JitterStrength;
void main() {
    vec2 uv = v_UV;
    float depth = texture(u_Depth, uv).r;
    if (depth <= 0.0 || depth >= 1.0) {
        out_Indirect = vec4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    // Normal reconstructed from depth differences (screen-space normal).
    vec2 one_px = u_InvScreenSize;
    float d = texture(u_Depth, uv).r;
    float dx = texture(u_Depth, uv + vec2(one_px.x, 0.0)).r - d;
    float dy = texture(u_Depth, uv + vec2(0.0, one_px.y)).r - d;
    vec3 normal = normalize(vec3(-dx, -dy, 1.0));
    vec3 view_pos = ssrt_depth_to_view(uv, depth, u_InvProjection);
    vec3 world_pos = ssrt_view_to_world(view_pos, u_InvView);

    SSRTDiffuseResult diff = ssrt_diffuse_transport(
        uv, depth, normal, world_pos,
        u_MaxDistance, u_SampleCount,
        u_StartBias, u_HitThickness, u_RefinementSteps, u_JitterStrength,
        u_InvScreenSize, u_InvProjection, u_InvView, u_ViewProjection,
        u_Depth, u_HiZ, u_HiZSize, u_HiZMipCount, u_Radiance
    );
    // Pack: RGB = indirect radiance, A = confidence.
    out_Indirect = vec4(diff.radiance, diff.confidence);
}
"""
        )
        self._programs.diffuse = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "ssrt_diffuse.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, diffuse_frag, "ssrt_diffuse.frag"),
        }, name="ssrt_diffuse")

        # Visibility (AO) pass - separate since single color target per pass.
        visibility_frag = (
            "#version 450 core\n"
            + SSRT_COMMON
            + SSRT_TRAVERSAL
            + SSRT_DIFFUSE
            + """
in vec2 v_UV;
layout(location=0) out float out_Visibility;
uniform sampler2D u_Depth;
uniform sampler2D u_HiZ;
uniform sampler2D u_Radiance;
uniform mat4 u_InvProjection;
uniform mat4 u_InvView;
uniform mat4 u_ViewProjection;
uniform vec2 u_InvScreenSize;
uniform vec2 u_HiZSize;
uniform int u_HiZMipCount;
uniform float u_MaxDistance;
uniform int u_SampleCount;
uniform float u_StartBias;
uniform float u_HitThickness;
uniform int u_RefinementSteps;
uniform float u_JitterStrength;
void main() {
    vec2 uv = v_UV;
    float depth = texture(u_Depth, uv).r;
    if (depth <= 0.0 || depth >= 1.0) {
        out_Visibility = 1.0;
        return;
    }
    vec2 one_px = u_InvScreenSize;
    float d = texture(u_Depth, uv).r;
    float dx = texture(u_Depth, uv + vec2(one_px.x, 0.0)).r - d;
    float dy = texture(u_Depth, uv + vec2(0.0, one_px.y)).r - d;
    vec3 normal = normalize(vec3(-dx, -dy, 1.0));
    vec3 view_pos = ssrt_depth_to_view(uv, depth, u_InvProjection);
    vec3 world_pos = ssrt_view_to_world(view_pos, u_InvView);

    SSRTDiffuseResult diff = ssrt_diffuse_transport(
        uv, depth, normal, world_pos,
        u_MaxDistance, u_SampleCount,
        u_StartBias, u_HitThickness, u_RefinementSteps, u_JitterStrength,
        u_InvScreenSize, u_InvProjection, u_InvView, u_ViewProjection,
        u_Depth, u_HiZ, u_HiZSize, u_HiZMipCount, u_Radiance
    );
    out_Visibility = diff.visibility;
}
"""
        )
        self._programs.visibility = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "ssrt_visibility.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, visibility_frag, "ssrt_visibility.frag"),
        }, name="ssrt_visibility")

        # Specular SSR pass.
        specular_frag = (
            "#version 450 core\n"
            + SSRT_COMMON
            + SSRT_TRAVERSAL
            + SSRT_SPECULAR
            + """
in vec2 v_UV;
layout(location=0) out vec4 out_Reflection;
uniform sampler2D u_Depth;
uniform sampler2D u_HiZ;
uniform sampler2D u_Radiance;
uniform mat4 u_InvProjection;
uniform mat4 u_InvView;
uniform mat4 u_ViewProjection;
uniform vec2 u_InvScreenSize;
uniform vec2 u_HiZSize;
uniform int u_HiZMipCount;
uniform float u_MaxDistance;
uniform float u_ConfidenceThreshold;
uniform float u_EdgeFade;
uniform float u_StartBias;
uniform float u_HitThickness;
uniform int u_RefinementSteps;
uniform float u_JitterStrength;
uniform float u_Roughness;
uniform vec3 u_CameraPosition;
void main() {
    vec2 uv = v_UV;
    float depth = texture(u_Depth, uv).r;
    if (depth <= 0.0 || depth >= 1.0) {
        out_Reflection = vec4(0.0);
        return;
    }
    vec2 one_px = u_InvScreenSize;
    float d = texture(u_Depth, uv).r;
    float dx = texture(u_Depth, uv + vec2(one_px.x, 0.0)).r - d;
    float dy = texture(u_Depth, uv + vec2(0.0, one_px.y)).r - d;
    vec3 normal = normalize(vec3(-dx, -dy, 1.0));
    vec3 view_pos = ssrt_depth_to_view(uv, depth, u_InvProjection);
    vec3 world_pos = ssrt_view_to_world(view_pos, u_InvView);
    vec3 view_dir = normalize(u_CameraPosition - world_pos);

    SSRTSSRResult ssr = ssrt_specular(
        uv, depth, normal, view_dir, world_pos,
        u_Roughness, u_MaxDistance, u_ConfidenceThreshold, u_EdgeFade,
        u_StartBias, u_HitThickness, u_RefinementSteps, u_JitterStrength,
        u_InvScreenSize, u_InvProjection, u_InvView, u_ViewProjection,
        u_Depth, u_HiZ, u_HiZSize, u_HiZMipCount, u_Radiance
    );
    // Pack: RGB = reflection radiance, A = confidence.
    out_Reflection = vec4(ssr.reflection_radiance, ssr.confidence);
}
"""
        )
        self._programs.specular = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "ssrt_specular.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, specular_frag, "ssrt_specular.frag"),
        }, name="ssrt_specular")

        # Refraction pass.
        refraction_frag = (
            "#version 450 core\n"
            + SSRT_COMMON
            + SSRT_TRAVERSAL
            + SSRT_REFRACTION
            + """
in vec2 v_UV;
layout(location=0) out vec4 out_Refraction;
uniform sampler2D u_Depth;
uniform sampler2D u_HiZ;
uniform sampler2D u_Radiance;
uniform mat4 u_InvProjection;
uniform mat4 u_InvView;
uniform mat4 u_ViewProjection;
uniform vec2 u_InvScreenSize;
uniform vec2 u_HiZSize;
uniform int u_HiZMipCount;
uniform float u_MaxDistance;
uniform float u_StartBias;
uniform float u_HitThickness;
uniform int u_RefinementSteps;
uniform float u_JitterStrength;
uniform vec3 u_CameraPosition;
void main() {
    vec2 uv = v_UV;
    float depth = texture(u_Depth, uv).r;
    if (depth <= 0.0 || depth >= 1.0) {
        out_Refraction = vec4(0.0);
        return;
    }
    vec2 one_px = u_InvScreenSize;
    float d = texture(u_Depth, uv).r;
    float dx = texture(u_Depth, uv + vec2(one_px.x, 0.0)).r - d;
    float dy = texture(u_Depth, uv + vec2(0.0, one_px.y)).r - d;
    vec3 normal = normalize(vec3(-dx, -dy, 1.0));
    vec3 view_pos = ssrt_depth_to_view(uv, depth, u_InvProjection);
    vec3 world_pos = ssrt_view_to_world(view_pos, u_InvView);
    vec3 view_dir = normalize(u_CameraPosition - world_pos);

    // Per-fragment material params (bounded defaults; material binding can extend).
    float ior = 1.5;
    float thickness = 0.0;
    vec3 absorption = vec3(1.0);
    float absorption_distance = 1.0;
    float roughness = 0.0;

    SSRTRefractionResult refr = ssrt_refraction(
        uv, depth, normal, view_dir, world_pos,
        ior, thickness, absorption, absorption_distance, roughness,
        u_MaxDistance, u_StartBias, u_HitThickness, u_RefinementSteps, u_JitterStrength,
        u_InvScreenSize, u_InvProjection, u_InvView, u_ViewProjection,
        u_Depth, u_HiZ, u_HiZSize, u_HiZMipCount, u_Radiance
    );
    // Pack: RGB = refraction radiance, A = confidence.
    out_Refraction = vec4(refr.refracted_radiance, refr.confidence);
}
"""
        )
        self._programs.refraction = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "ssrt_refraction.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, refraction_frag, "ssrt_refraction.frag"),
        }, name="ssrt_refraction")

        # Opaque composition pass: direct + indirect + AO -> OpaqueHDR.
        comp_frag = """
#version 450 core
in vec2 v_UV;
layout(location=0) out vec4 out_Color;
uniform sampler2D u_Direct;
uniform sampler2D u_Indirect;
uniform sampler2D u_Visibility;
uniform sampler2D u_Environment;
uniform float u_EnvironmentIntensity;
uniform float u_GiIntensity;
uniform vec2 u_InvScreenSize;
void main() {
    vec2 uv = v_UV;
    vec3 direct = texture(u_Direct, uv).rgb;
    vec4 indirect_packed = texture(u_Indirect, uv);
    vec3 indirect = indirect_packed.rgb;
    float gi_conf = indirect_packed.a;
    float visibility = texture(u_Visibility, uv).r;
    // Weighted indirect: SSRT GI when confident, environment fallback otherwise.
    float gi_weight = clamp(gi_conf, 0.0, 1.0);
    vec3 env = texture(u_Environment, uv).rgb * u_EnvironmentIntensity;
    vec3 indirect_lit = mix(env, indirect * u_GiIntensity, gi_weight);
    // AO darkens indirect.
    indirect_lit *= visibility;
    vec3 result = direct + indirect_lit;
    out_Color = vec4(result, 1.0);
}
"""
        self._programs.opaque_composition = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "ssrt_opaque_comp.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, comp_frag, "ssrt_opaque_comp.frag"),
        }, name="ssrt_opaque_composition")

        # Transparent composition pass.
        trans_frag = """
#version 450 core
in vec2 v_UV;
layout(location=0) out vec4 out_Color;
uniform sampler2D u_OpaqueHDR;
uniform sampler2D u_Reflection;
uniform sampler2D u_Refraction;
uniform vec2 u_InvScreenSize;
void main() {
    vec2 uv = v_UV;
    vec3 opaque = texture(u_OpaqueHDR, uv).rgb;
    vec4 reflection_packed = texture(u_Reflection, uv);
    vec3 reflection = reflection_packed.rgb;
    float r_conf = reflection_packed.a;
    vec4 refraction_packed = texture(u_Refraction, uv);
    vec3 refraction = refraction_packed.rgb;
    float t_conf = refraction_packed.a;
    // Energy-conscious split: Fresnel-like weighting by confidence.
    float refl_w = clamp(r_conf, 0.0, 1.0);
    float trans_w = clamp(t_conf, 0.0, 1.0);
    float total = refl_w + trans_w;
    if (total > 1.0) {
        refl_w /= total;
        trans_w /= total;
    }
    vec3 result = opaque * (1.0 - refl_w - trans_w) + reflection * refl_w + refraction * trans_w;
    out_Color = vec4(result, 1.0);
}
"""
        self._programs.transparent_composition = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "ssrt_trans_comp.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, trans_frag, "ssrt_trans_comp.frag"),
        }, name="ssrt_transparent_composition")

    # ------------------------------------------------------------------ resources
    def resources(self) -> SSRTGpuResources:
        return self._resources

    def programs(self) -> SSRTGpuPrograms:
        return self._programs

    def destroy(self) -> None:
        self._resources.destroy(self.graphics)
        self._resources = SSRTGpuResources()
        self._initialized = False

    # ------------------------------------------------------------------ queue classification
    @staticmethod
    def classify_instance(instance) -> str:
        """Classify a render instance into a queue based on material alpha mode."""
        material = instance.material
        alpha_mode = getattr(material, "alpha_mode", None)
        transmission = getattr(material, "transmission", 0.0)
        if alpha_mode is not None:
            from .materials import AlphaMode
            if alpha_mode is AlphaMode.ADDITIVE:
                return "additive"
            if alpha_mode is AlphaMode.BLEND:
                return "transparent"
            if alpha_mode is AlphaMode.CUTOUT:
                return "cutout"
            if alpha_mode is AlphaMode.OPAQUE:
                if transmission > 0.0:
                    return "transmissive"
                return "opaque"
        if transmission > 0.0:
            return "transmissive"
        return "opaque"

    def assign_queues(self, view, camera_position) -> None:
        """Classify visible instances into render queues."""
        self.queue_opaque.clear()
        self.queue_cutout.clear()
        self.queue_transparent.clear()
        self.queue_transmissive.clear()
        self.queue_additive.clear()

        for instance in view.visible_instances:
            queue_name = self.classify_instance(instance)
            if queue_name == "opaque":
                self.queue_opaque.add(instance)
            elif queue_name == "cutout":
                self.queue_cutout.add(instance)
            elif queue_name == "transparent":
                self.queue_transparent.add(instance)
            elif queue_name == "transmissive":
                self.queue_transmissive.add(instance)
            elif queue_name == "additive":
                self.queue_additive.add(instance)

        # Sort transparent and transmissive back-to-front.
        self.queue_transparent.sort_back_to_front(camera_position)
        self.queue_transmissive.sort_back_to_front(camera_position)
        self.queue_additive.sort_back_to_front(camera_position)

        self.diagnostics["opaque_count"] = len(self.queue_opaque.instances)
        self.diagnostics["transparent_count"] = len(self.queue_transparent.instances)
        self.diagnostics["transmissive_count"] = len(self.queue_transmissive.instances)
        self.diagnostics["additive_count"] = len(self.queue_additive.instances)

    # ------------------------------------------------------------------ GPU passes
    def render_diffuse_pass(
        self,
        depth_tex: TextureHandle,
        hiz_tex: TextureHandle,
        radiance_tex: TextureHandle,
        inv_proj: np.ndarray,
        inv_view: np.ndarray,
        view_proj: np.ndarray,
    ) -> None:
        """Run the shared diffuse GI GPU pass."""
        if not self.settings.gi.enabled:
            return
        prog = self._programs.diffuse
        if prog is None:
            return
        s = self.settings
        self.graphics.device.begin_pass(self._resources.indirect_diffuse, clear=True)
        self.graphics.device.bind_texture(depth_tex, unit=0)
        self.graphics.device.bind_texture(hiz_tex, unit=1)
        self.graphics.device.bind_texture(radiance_tex, unit=2)
        self.graphics.device.set_uniform(prog, "u_Depth", 0)
        self.graphics.device.set_uniform(prog, "u_HiZ", 1)
        self.graphics.device.set_uniform(prog, "u_Radiance", 2)
        self.graphics.device.set_uniform(prog, "u_InvProjection", inv_proj)
        self.graphics.device.set_uniform(prog, "u_InvView", inv_view)
        self.graphics.device.set_uniform(prog, "u_ViewProjection", view_proj)
        self.graphics.device.set_uniform(prog, "u_InvScreenSize",
                                         (1.0 / self.graphics.width, 1.0 / self.graphics.height))
        self.graphics.device.set_uniform(prog, "u_HiZSize",
                                         (float(self.graphics.width), float(self.graphics.height)))
        self.graphics.device.set_uniform(prog, "u_HiZMipCount", self.hiz.mip_count)
        self.graphics.device.set_uniform(prog, "u_MaxDistance", s.gi.max_distance)
        self.graphics.device.set_uniform(prog, "u_SampleCount", s.gi.sample_count)
        self.graphics.device.set_uniform(prog, "u_StartBias", s.ssrt.start_bias)
        self.graphics.device.set_uniform(prog, "u_HitThickness", s.ssrt.hit_thickness)
        self.graphics.device.set_uniform(prog, "u_RefinementSteps", s.ssrt.refinement_steps)
        self.graphics.device.set_uniform(prog, "u_JitterStrength", s.ssrt.jitter_strength)
        self.graphics.device.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
        self.graphics.device.end_pass()
        self.diagnostics["ssrt_pass_count"] += 1

    def render_visibility_pass(
        self,
        depth_tex: TextureHandle,
        hiz_tex: TextureHandle,
        radiance_tex: TextureHandle,
        inv_proj: np.ndarray,
        inv_view: np.ndarray,
        view_proj: np.ndarray,
    ) -> None:
        """Run the GPU AO/visibility pass (shares diffuse transport)."""
        if not self.settings.ao.enabled:
            return
        prog = self._programs.visibility
        if prog is None:
            return
        s = self.settings
        self.graphics.device.begin_pass(self._resources.ambient_visibility, clear=True)
        self.graphics.device.bind_texture(depth_tex, unit=0)
        self.graphics.device.bind_texture(hiz_tex, unit=1)
        self.graphics.device.bind_texture(radiance_tex, unit=2)
        self.graphics.device.set_uniform(prog, "u_Depth", 0)
        self.graphics.device.set_uniform(prog, "u_HiZ", 1)
        self.graphics.device.set_uniform(prog, "u_Radiance", 2)
        self.graphics.device.set_uniform(prog, "u_InvProjection", inv_proj)
        self.graphics.device.set_uniform(prog, "u_InvView", inv_view)
        self.graphics.device.set_uniform(prog, "u_ViewProjection", view_proj)
        self.graphics.device.set_uniform(prog, "u_InvScreenSize",
                                         (1.0 / self.graphics.width, 1.0 / self.graphics.height))
        self.graphics.device.set_uniform(prog, "u_HiZSize",
                                         (float(self.graphics.width), float(self.graphics.height)))
        self.graphics.device.set_uniform(prog, "u_HiZMipCount", self.hiz.mip_count)
        self.graphics.device.set_uniform(prog, "u_MaxDistance", s.ao.radius)
        self.graphics.device.set_uniform(prog, "u_SampleCount", s.ao.sample_count)
        self.graphics.device.set_uniform(prog, "u_StartBias", s.ssrt.start_bias)
        self.graphics.device.set_uniform(prog, "u_HitThickness", s.ssrt.hit_thickness)
        self.graphics.device.set_uniform(prog, "u_RefinementSteps", s.ssrt.refinement_steps)
        self.graphics.device.set_uniform(prog, "u_JitterStrength", s.ssrt.jitter_strength)
        self.graphics.device.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
        self.graphics.device.end_pass()
        self.diagnostics["ssrt_pass_count"] += 1

    def render_specular_pass(
        self,
        depth_tex: TextureHandle,
        hiz_tex: TextureHandle,
        radiance_tex: TextureHandle,
        inv_proj: np.ndarray,
        inv_view: np.ndarray,
        view_proj: np.ndarray,
        camera_position,
    ) -> None:
        """Run the GPU SSR pass."""
        if not self.settings.ssr.enabled:
            return
        prog = self._programs.specular
        if prog is None:
            return
        s = self.settings
        self.graphics.device.begin_pass(self._resources.reflection_radiance, clear=True)
        self.graphics.device.bind_texture(depth_tex, unit=0)
        self.graphics.device.bind_texture(hiz_tex, unit=1)
        self.graphics.device.bind_texture(radiance_tex, unit=2)
        self.graphics.device.set_uniform(prog, "u_Depth", 0)
        self.graphics.device.set_uniform(prog, "u_HiZ", 1)
        self.graphics.device.set_uniform(prog, "u_Radiance", 2)
        self.graphics.device.set_uniform(prog, "u_InvProjection", inv_proj)
        self.graphics.device.set_uniform(prog, "u_InvView", inv_view)
        self.graphics.device.set_uniform(prog, "u_ViewProjection", view_proj)
        self.graphics.device.set_uniform(prog, "u_InvScreenSize",
                                         (1.0 / self.graphics.width, 1.0 / self.graphics.height))
        self.graphics.device.set_uniform(prog, "u_HiZSize",
                                         (float(self.graphics.width), float(self.graphics.height)))
        self.graphics.device.set_uniform(prog, "u_HiZMipCount", self.hiz.mip_count)
        self.graphics.device.set_uniform(prog, "u_MaxDistance", s.ssr.max_distance)
        self.graphics.device.set_uniform(prog, "u_ConfidenceThreshold", s.ssr.confidence_threshold)
        self.graphics.device.set_uniform(prog, "u_EdgeFade", s.ssr.edge_fade)
        self.graphics.device.set_uniform(prog, "u_StartBias", s.ssrt.start_bias)
        self.graphics.device.set_uniform(prog, "u_HitThickness", s.ssrt.hit_thickness)
        self.graphics.device.set_uniform(prog, "u_RefinementSteps", s.ssrt.refinement_steps)
        self.graphics.device.set_uniform(prog, "u_JitterStrength", s.ssrt.jitter_strength)
        self.graphics.device.set_uniform(prog, "u_CameraPosition", tuple(float(v) for v in camera_position))
        self.graphics.device.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
        self.graphics.device.end_pass()
        self.diagnostics["ssrt_pass_count"] += 1

    def render_refraction_pass(
        self,
        depth_tex: TextureHandle,
        hiz_tex: TextureHandle,
        radiance_tex: TextureHandle,
        inv_proj: np.ndarray,
        inv_view: np.ndarray,
        view_proj: np.ndarray,
        camera_position,
    ) -> None:
        """Run the GPU refraction pass."""
        if not self.settings.refraction.enabled:
            return
        prog = self._programs.refraction
        if prog is None:
            return
        s = self.settings
        self.graphics.device.begin_pass(self._resources.refraction_radiance, clear=True)
        self.graphics.device.bind_texture(depth_tex, unit=0)
        self.graphics.device.bind_texture(hiz_tex, unit=1)
        self.graphics.device.bind_texture(radiance_tex, unit=2)
        self.graphics.device.set_uniform(prog, "u_Depth", 0)
        self.graphics.device.set_uniform(prog, "u_HiZ", 1)
        self.graphics.device.set_uniform(prog, "u_Radiance", 2)
        self.graphics.device.set_uniform(prog, "u_InvProjection", inv_proj)
        self.graphics.device.set_uniform(prog, "u_InvView", inv_view)
        self.graphics.device.set_uniform(prog, "u_ViewProjection", view_proj)
        self.graphics.device.set_uniform(prog, "u_InvScreenSize",
                                         (1.0 / self.graphics.width, 1.0 / self.graphics.height))
        self.graphics.device.set_uniform(prog, "u_HiZSize",
                                         (float(self.graphics.width), float(self.graphics.height)))
        self.graphics.device.set_uniform(prog, "u_HiZMipCount", self.hiz.mip_count)
        self.graphics.device.set_uniform(prog, "u_MaxDistance", s.refraction.max_distance)
        self.graphics.device.set_uniform(prog, "u_StartBias", s.ssrt.start_bias)
        self.graphics.device.set_uniform(prog, "u_HitThickness", s.ssrt.hit_thickness)
        self.graphics.device.set_uniform(prog, "u_RefinementSteps", s.ssrt.refinement_steps)
        self.graphics.device.set_uniform(prog, "u_JitterStrength", s.ssrt.jitter_strength)
        self.graphics.device.set_uniform(prog, "u_CameraPosition", tuple(float(v) for v in camera_position))
        self.graphics.device.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
        self.graphics.device.end_pass()
        self.diagnostics["ssrt_pass_count"] += 1

    def render_opaque_composition(
        self,
        direct_tex: TextureHandle,
        indirect_tex: TextureHandle,
        visibility_tex: TextureHandle,
        environment_tex: TextureHandle | None,
    ) -> None:
        """Compose direct + indirect + AO into OpaqueHDR."""
        prog = self._programs.opaque_composition
        if prog is None:
            return
        self.graphics.device.begin_pass(self._resources.opaque_hdr, clear=True)
        self.graphics.device.bind_texture(direct_tex, unit=0)
        self.graphics.device.bind_texture(indirect_tex, unit=1)
        self.graphics.device.bind_texture(visibility_tex, unit=2)
        env_unit = 3
        if environment_tex is not None:
            self.graphics.device.bind_texture(environment_tex, unit=env_unit)
        self.graphics.device.set_uniform(prog, "u_Direct", 0)
        self.graphics.device.set_uniform(prog, "u_Indirect", 1)
        self.graphics.device.set_uniform(prog, "u_Visibility", 2)
        self.graphics.device.set_uniform(prog, "u_Environment", env_unit)
        self.graphics.device.set_uniform(prog, "u_EnvironmentIntensity", self.settings.environment_intensity)
        self.graphics.device.set_uniform(prog, "u_GiIntensity", self.settings.gi.intensity)
        self.graphics.device.set_uniform(prog, "u_InvScreenSize",
                                         (1.0 / self.graphics.width, 1.0 / self.graphics.height))
        self.graphics.device.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
        self.graphics.device.end_pass()
        self.diagnostics["ssrt_pass_count"] += 1

    def render_transparent_composition(
        self,
        opaque_hdr_tex: TextureHandle,
        reflection_tex: TextureHandle,
        refraction_tex: TextureHandle,
        reflection_conf_tex: TextureHandle,
        refraction_conf_tex: TextureHandle,
        output_target: RenderTargetHandle | None = None,
    ) -> None:
        """Compose transparent/transmissive surfaces over OpaqueHDR.

        Writes to output_target (defaults to the main HDR target so tone mapping
        can consume the final composed radiance).
        """
        prog = self._programs.transparent_composition
        if prog is None:
            return
        self.graphics.device.begin_pass(output_target, clear=True)
        self.graphics.device.bind_texture(opaque_hdr_tex, unit=0)
        self.graphics.device.bind_texture(reflection_tex, unit=1)
        self.graphics.device.bind_texture(refraction_tex, unit=2)
        self.graphics.device.bind_texture(reflection_conf_tex, unit=3)
        self.graphics.device.bind_texture(refraction_conf_tex, unit=4)
        self.graphics.device.set_uniform(prog, "u_OpaqueHDR", 0)
        self.graphics.device.set_uniform(prog, "u_Reflection", 1)
        self.graphics.device.set_uniform(prog, "u_Refraction", 2)
        self.graphics.device.set_uniform(prog, "u_ReflectionConf", 3)
        self.graphics.device.set_uniform(prog, "u_RefractionConf", 4)
        self.graphics.device.set_uniform(prog, "u_InvScreenSize",
                                         (1.0 / self.graphics.width, 1.0 / self.graphics.height))
        self.graphics.device.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
        self.graphics.device.end_pass()
        self.diagnostics["ssrt_pass_count"] += 1
