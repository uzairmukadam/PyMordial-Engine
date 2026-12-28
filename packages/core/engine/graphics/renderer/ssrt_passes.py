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
    SSRT_HIZ_MAX_MIPS,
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
    diffuse_combined: ShaderHandle | None = None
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
        self._environment_fallback = None
        # Per-frame sampling noise seed bound as u_FrameOffset. 0.0 = static
        # per-pixel pattern; non-zero = per-frame randomized noise.
        self.frame_offset = 0.0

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
        full_w = max(1, int(getattr(self.graphics, "render_width", self.graphics.width)))
        full_h = max(1, int(getattr(self.graphics, "render_height", self.graphics.height)))
        width = max(1, int(full_w * self.settings.ssrt.resolution_scale))
        height = max(1, int(full_h * self.settings.ssrt.resolution_scale))
        self._allocate_resources(width, height, full_w, full_h)
        # Compile GPU programs (fullscreen quad passes).
        self._compile_programs()
        self._environment_fallback = self._create_environment_fallback()
        self._initialized = True

    def resize(self, width: int, height: int) -> None:
        """Recreate SSRT transient targets at ``(width, height)``.

        SSRT effect targets are rendered at ``resolution_scale`` of the active
        render dimensions while ``opaque_hdr`` stays at full active resolution.
        Safe to call before or after ``initialize()``.
        """
        scale = float(self.settings.ssrt.resolution_scale)
        sw = max(1, int(width * scale))
        sh = max(1, int(height * scale))
        # Release old targets (destroy() also resets _resources, so call it
        # first to free any previously allocated render targets).
        self.destroy()
        self._allocate_resources(sw, sh, width, height)
        if self._environment_fallback is not None:
            self.graphics.device.destroy_texture(self._environment_fallback)
            self._environment_fallback = None
        self._environment_fallback = self._create_environment_fallback()
        # Programs do not depend on target size; recompile only if we were
        # never initialized.
        if not self._initialized:
            self._compile_programs()
        self._initialized = True

    def _allocate_resources(
        self,
        ssrt_width: int,
        ssrt_height: int,
        full_width: int,
        full_height: int,
    ) -> None:
        """Allocate transient render targets for SSRT outputs.

        Pack scalars in R32_FLOAT where possible; radiance in RGBA32_FLOAT.
        Effect targets live at the SSRT resolution scale
        ``(ssrt_width, ssrt_height)`` while ``opaque_hdr`` stays at full active
        resolution ``(full_width, full_height)``.
        """
        self._resources.indirect_diffuse = self.graphics.create_render_target(
            ssrt_width, ssrt_height, TextureFormat.RGBA32_FLOAT
        )
        self._resources.ambient_visibility = self.graphics.create_render_target(
            ssrt_width, ssrt_height, TextureFormat.R8_UNORM
        )
        self._resources.reflection_radiance = self.graphics.create_render_target(
            ssrt_width, ssrt_height, TextureFormat.RGBA32_FLOAT
        )
        self._resources.reflection_confidence = self.graphics.create_render_target(
            ssrt_width, ssrt_height, TextureFormat.R8_UNORM
        )
        self._resources.refraction_radiance = self.graphics.create_render_target(
            ssrt_width, ssrt_height, TextureFormat.RGBA32_FLOAT
        )
        self._resources.refraction_confidence = self.graphics.create_render_target(
            ssrt_width, ssrt_height, TextureFormat.R8_UNORM
        )
        # OpaqueHDR at full active resolution.
        self._resources.opaque_hdr = self.graphics.create_render_target(
            full_width,
            full_height,
            TextureFormat.RGBA32_FLOAT,
        )
        # Track target sizes so uniforms (u_InvScreenSize, u_EffectUVScale) are
        # always derived from the active target dimensions, never stale
        # drawable dimensions.
        self._ssrt_size = (ssrt_width, ssrt_height)
        self._full_size = (full_width, full_height)
        self._inv_ssrt_size = (1.0 / max(ssrt_width, 1), 1.0 / max(ssrt_height, 1))
        self._inv_full_size = (1.0 / max(full_width, 1), 1.0 / max(full_height, 1))

    def _create_environment_fallback(self) -> TextureHandle | None:
        """Create a 1x1 neutral (white) fallback texture for ``u_Environment``.

        Guarantees the environment sampler always has a valid bound texture so
        disabled/IBL-less composition never samples an unbound sampler.
        """
        try:
            return self.graphics.device.create_texture(
                TextureFormat.RGBA8_UNORM, 1, 1, data=b"\xff\xff\xff\xff"
            )
        except Exception:
            return None

    def _clear_target(
        self, target: RenderTargetHandle, color: tuple[float, float, float, float]
    ) -> None:
        """Clear a render target to a safe default color.

        Used to reset disabled sub-effect outputs so stale frames or
        zero-initialized AO visibility cannot corrupt composition.
        """
        self.graphics.device.begin_pass(target, clear=False)
        self.graphics.clear(color)
        self.graphics.device.end_pass()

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
uniform sampler2D u_Normal;
uniform sampler2D u_Radiance;
uniform sampler2D u_SurfaceID;
uniform mat4 u_InvProjection;
uniform mat4 u_InvView;
uniform mat4 u_ViewProjection;
uniform vec2 u_InvScreenSize;
uniform int u_HiZMipCount;
uniform int u_MaxSteps;
uniform float u_MaxDistance;
uniform int u_SampleCount;
uniform float u_HierarchyMipBias;
uniform float u_StartBias;
uniform float u_HitThickness;
uniform int u_RefinementSteps;
uniform float u_JitterStrength;
uniform float u_IndirectMultiplier;
void main() {
    vec2 uv = v_UV;
    float depth = texture(u_Depth, uv).r;
    if (depth <= 0.0 || depth >= 1.0) {
        out_Indirect = vec4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    // World-space normal from the G-buffer normal target (inverse-transpose
    // transformed in the surface-normal vertex shader).
    vec3 raw_n = texture(u_Normal, uv).rgb * 2.0 - 1.0;
    if (dot(raw_n, raw_n) < 1e-6) {
        out_Indirect = vec4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    vec3 normal = normalize(raw_n);
    vec3 view_pos = ssrt_depth_to_view(uv, depth, u_InvProjection);
    vec3 world_pos = ssrt_view_to_world(view_pos, u_InvView);

    SSRTDiffuseResult diff = ssrt_diffuse_transport(
        uv, depth, normal, world_pos,
        u_MaxDistance, u_SampleCount, u_MaxSteps,
        u_StartBias, u_HitThickness, u_RefinementSteps, u_HierarchyMipBias,
        u_JitterStrength, u_InvScreenSize, u_InvProjection, u_InvView,
        u_ViewProjection, u_Depth, u_Normal, u_HiZMipCount, u_Radiance,
        u_IndirectMultiplier, u_MaxDistance, u_SurfaceID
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
uniform sampler2D u_Normal;
uniform sampler2D u_Radiance;
uniform sampler2D u_SurfaceID;
uniform mat4 u_InvProjection;
uniform mat4 u_InvView;
uniform mat4 u_ViewProjection;
uniform vec2 u_InvScreenSize;
uniform int u_HiZMipCount;
uniform int u_MaxSteps;
uniform float u_MaxDistance;
uniform int u_SampleCount;
uniform float u_HierarchyMipBias;
uniform float u_StartBias;
uniform float u_HitThickness;
uniform int u_RefinementSteps;
uniform float u_JitterStrength;
uniform float u_IndirectMultiplier;
void main() {
    vec2 uv = v_UV;
    float depth = texture(u_Depth, uv).r;
    if (depth <= 0.0 || depth >= 1.0) {
        out_Visibility = 1.0;
        return;
    }
    vec3 raw_n = texture(u_Normal, uv).rgb * 2.0 - 1.0;
    if (dot(raw_n, raw_n) < 1e-6) {
        out_Visibility = 1.0;
        return;
    }
    vec3 normal = normalize(raw_n);
    vec3 view_pos = ssrt_depth_to_view(uv, depth, u_InvProjection);
    vec3 world_pos = ssrt_view_to_world(view_pos, u_InvView);

    SSRTDiffuseResult diff = ssrt_diffuse_transport(
        uv, depth, normal, world_pos,
        u_MaxDistance, u_SampleCount, u_MaxSteps,
        u_StartBias, u_HitThickness, u_RefinementSteps, u_HierarchyMipBias,
        u_JitterStrength, u_InvScreenSize, u_InvProjection, u_InvView,
        u_ViewProjection, u_Depth, u_Normal, u_HiZMipCount, u_Radiance,
        u_IndirectMultiplier, u_MaxDistance, u_SurfaceID
    );
    out_Visibility = diff.visibility;
}
"""
        )
        self._programs.visibility = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "ssrt_visibility.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, visibility_frag, "ssrt_visibility.frag"),
        }, name="ssrt_visibility")

        # Combined diffuse pass (MRT): one ray set produces both GI and AO.
        # Writes GI to location 0 (indirect_diffuse) and AO visibility to
        # location 1 (ambient_visibility) in a single traversal of the shared
        # diffuse transport, avoiding tracing the same hemisphere rays twice.
        combined_frag = (
            "#version 450 core\n"
            + SSRT_COMMON
            + SSRT_TRAVERSAL
            + SSRT_DIFFUSE
            + """
in vec2 v_UV;
layout(location=0) out vec4 out_Indirect;
layout(location=1) out float out_Visibility;
uniform sampler2D u_Depth;
uniform sampler2D u_Normal;
uniform sampler2D u_Radiance;
uniform sampler2D u_SurfaceID;
uniform mat4 u_InvProjection;
uniform mat4 u_InvView;
uniform mat4 u_ViewProjection;
uniform vec2 u_InvScreenSize;
uniform int u_HiZMipCount;
uniform int u_MaxSteps;
uniform float u_MaxDistance;
uniform float u_VisibilityDistance;
uniform int u_SampleCount;
uniform float u_HierarchyMipBias;
uniform float u_StartBias;
uniform float u_HitThickness;
uniform int u_RefinementSteps;
uniform float u_JitterStrength;
uniform float u_IndirectMultiplier;
uniform int u_GIEnabled;
uniform int u_AOEnabled;
void main() {
    vec2 uv = v_UV;
    float depth = texture(u_Depth, uv).r;
    if (depth <= 0.0 || depth >= 1.0) {
        out_Indirect = vec4(0.0, 0.0, 0.0, 0.0);
        out_Visibility = 1.0;
        return;
    }
    vec3 raw_n = texture(u_Normal, uv).rgb * 2.0 - 1.0;
    if (dot(raw_n, raw_n) < 1e-6) {
        out_Indirect = vec4(0.0, 0.0, 0.0, 0.0);
        out_Visibility = 1.0;
        return;
    }
    vec3 normal = normalize(raw_n);
    vec3 view_pos = ssrt_depth_to_view(uv, depth, u_InvProjection);
    vec3 world_pos = ssrt_view_to_world(view_pos, u_InvView);

    SSRTDiffuseResult diff = ssrt_diffuse_transport(
        uv, depth, normal, world_pos,
        u_MaxDistance, u_SampleCount, u_MaxSteps,
        u_StartBias, u_HitThickness, u_RefinementSteps, u_HierarchyMipBias,
        u_JitterStrength, u_InvScreenSize, u_InvProjection, u_InvView,
        u_ViewProjection, u_Depth, u_Normal, u_HiZMipCount, u_Radiance,
        u_IndirectMultiplier, u_VisibilityDistance, u_SurfaceID
    );
    out_Indirect = u_GIEnabled == 1
        ? vec4(diff.radiance, diff.confidence)
        : vec4(0.0, 0.0, 0.0, 0.0);
    out_Visibility = u_AOEnabled == 1 ? diff.visibility : 1.0;
}
"""
        )
        self._programs.diffuse_combined = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "ssrt_diffuse_combined.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, combined_frag, "ssrt_diffuse_combined.frag"),
        }, name="ssrt_diffuse_combined")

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
uniform sampler2D u_Normal;
uniform sampler2D u_Radiance;
uniform sampler2D u_SurfaceID;
uniform mat4 u_InvProjection;
uniform mat4 u_InvView;
uniform mat4 u_ViewProjection;
uniform vec2 u_InvScreenSize;
uniform int u_HiZMipCount;
uniform int u_MaxSteps;
uniform float u_MaxDistance;
uniform float u_HierarchyMipBias;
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
    vec3 raw_n = texture(u_Normal, uv).rgb * 2.0 - 1.0;
    if (dot(raw_n, raw_n) < 1e-6) {
        out_Reflection = vec4(0.0);
        return;
    }
    vec3 normal = normalize(raw_n);
    vec3 view_pos = ssrt_depth_to_view(uv, depth, u_InvProjection);
    vec3 world_pos = ssrt_view_to_world(view_pos, u_InvView);
    vec3 view_dir = normalize(u_CameraPosition - world_pos);

    SSRTSSRResult ssr = ssrt_specular(
        uv, depth, normal, view_dir, world_pos,
        u_Roughness, u_MaxDistance, u_MaxSteps, u_ConfidenceThreshold, u_EdgeFade,
        u_StartBias, u_HitThickness, u_RefinementSteps, u_HierarchyMipBias, u_JitterStrength,
        u_InvScreenSize, u_InvProjection, u_InvView, u_ViewProjection,
        u_Depth, u_Normal, u_HiZMipCount, u_Radiance, u_SurfaceID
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
uniform sampler2D u_Normal;
uniform sampler2D u_Radiance;
uniform sampler2D u_SurfaceID;
uniform sampler2D u_TransDepth;
uniform sampler2D u_TransNormal;
uniform sampler2D u_TransMaterial;
uniform int u_HasTransMaterial;
uniform sampler2D u_TransTint;
uniform int u_HasTransTint;
uniform mat4 u_InvProjection;
uniform mat4 u_InvView;
uniform mat4 u_ViewProjection;
uniform vec2 u_InvScreenSize;
uniform int u_HiZMipCount;
uniform int u_MaxSteps;
uniform float u_MaxDistance;
uniform float u_HierarchyMipBias;
uniform float u_StartBias;
uniform float u_HitThickness;
uniform int u_RefinementSteps;
uniform float u_JitterStrength;
uniform float u_Ior;
uniform float u_Thickness;
uniform vec3 u_AbsorptionColor;
uniform float u_AbsorptionDistance;
uniform float u_Roughness;
uniform vec3 u_CameraPosition;
void main() {
    vec2 uv = v_UV;
    // Refraction only runs on transmissive surfaces, whose depth/normal live
    // in the dedicated transmission G-buffer (the opaque G-buffer excludes
    // them so glass never pollutes GI/AO/SSR tracing).
    float depth = texture(u_TransDepth, uv).r;
    if (depth <= 0.0 || depth >= 1.0) {
        out_Refraction = vec4(0.0);
        return;
    }
    // Depth occlusion: the transmission G-buffer does not use the opaque depth
    // buffer for depth testing, so a transmissive surface hidden behind an
    // opaque surface must be rejected here. The opaque depth buffer stores
    // 0=near .. 1=far; a larger transmissive depth means it is behind.
    float opaque_depth = texture(u_Depth, uv).r;
    if (depth > opaque_depth) {
        out_Refraction = vec4(0.0);
        return;
    }
    vec3 raw_n = texture(u_TransNormal, uv).rgb * 2.0 - 1.0;
    if (dot(raw_n, raw_n) < 1e-6) {
        out_Refraction = vec4(0.0);
        return;
    }
    vec3 normal = normalize(raw_n);
    vec3 view_pos = ssrt_depth_to_view(uv, depth, u_InvProjection);
    vec3 world_pos = ssrt_view_to_world(view_pos, u_InvView);
    vec3 view_dir = normalize(u_CameraPosition - world_pos);

    // Read-only material/snapshot parameters bound as uniforms (never mutate
    // a RendererMaterial and never read as material.* inside render_ssrt).
    // Per-material transmission attributes (ior/thickness/roughness) come from
    // the transmission G-buffer; the uniforms remain the fallback.
    float ior = u_Ior;
    float thickness = u_Thickness;
    vec3 absorption = u_AbsorptionColor;
    float absorption_distance = u_AbsorptionDistance;
    float roughness = u_Roughness;
    if (u_HasTransMaterial == 1) {
        vec4 tm = texture(u_TransMaterial, uv);
        if (tm.r > 0.0) ior = tm.r;
        thickness = tm.g;
        roughness = tm.b;
    }
    if (u_HasTransTint == 1) {
        vec4 tint = texture(u_TransTint, uv);
        if (tint.a > 0.0) {
            absorption = tint.rgb;
            absorption_distance = tint.a;
        }
    }
    float safe_absorption_distance = max(absorption_distance, 0.001);
    float effective_thickness = thickness > 0.0 ? thickness : 0.4;
    vec3 glass_attenuation = exp(-absorption * (effective_thickness / safe_absorption_distance));
    vec3 background_radiance = texture(u_Radiance, uv).rgb;

    SSRTRefractionResult refr = ssrt_refraction(
        uv, depth, normal, view_dir, world_pos,
        ior, thickness, absorption, absorption_distance, roughness,
        u_MaxDistance, u_MaxSteps, u_StartBias, u_HitThickness, u_RefinementSteps, u_HierarchyMipBias, u_JitterStrength,
        u_InvScreenSize, u_InvProjection, u_InvView, u_ViewProjection,
        u_Depth, u_Normal, u_HiZMipCount, u_Radiance, u_SurfaceID
    );

    vec3 glass_radiance;
    float confidence;
    if (refr.valid) {
        glass_radiance = refr.refracted_radiance;
        confidence = refr.confidence;
    } else {
        // Fallback when the screen-space refraction ray misses: still show the
        // tinted medium against what is behind the surface so glass never
        // becomes completely invisible.
        glass_radiance = background_radiance * glass_attenuation;
        confidence = 0.85;
    }

    // Schlick Fresnel term for the glass/air interface at the entry face.
    float cos_theta = clamp(dot(view_dir, normal), 0.0, 1.0);
    float f0 = pow((ior - 1.0) / (ior + 1.0), 2.0);
    float fresnel = clamp(f0 + (1.0 - f0) * pow(1.0 - cos_theta, 5.0), 0.0, 1.0);

    // Screen-space reflection trace for the Fresnel component.
    vec3 reflect_radiance = background_radiance * 0.65;
    vec3 refl_dir = reflect(-view_dir, normal);
    vec2 refl_uv = ssrt_world_to_uv(world_pos, u_ViewProjection);
    if (refl_uv.x >= 0.0 && refl_uv.x <= 1.0 && refl_uv.y >= 0.0 && refl_uv.y <= 1.0) {
        float refl_depth = ssrt_world_depth(world_pos, u_ViewProjection);
        SSRTHit refl_hit = ssrt_trace(
            refl_uv, refl_depth, world_pos, refl_dir,
            u_MaxSteps, u_MaxDistance,
            u_StartBias, u_HitThickness,
            u_RefinementSteps, u_HierarchyMipBias, u_JitterStrength,
            u_InvScreenSize, u_InvProjection, u_InvView, u_ViewProjection,
            u_Depth, u_Normal, u_HiZMipCount,
            normal, 0.0, u_SurfaceID
        );
        if (refl_hit.valid) {
            reflect_radiance = texture(u_Radiance, refl_hit.hit_uv).rgb;
        }
    }
    vec3 final_radiance = mix(glass_radiance, reflect_radiance, fresnel);
    // Subtle grazing-angle rim keeps the glass silhouette readable when no
    // environment map is available.
    final_radiance += vec3(0.06, 0.07, 0.08) * fresnel;
    // RGB = composed transmitted/reflected radiance, A = glass coverage mask.
    // Occluded transmissive surfaces returned early above with alpha 0 so
    // composition never draws them in front of geometry that hides them.
    out_Refraction = vec4(final_radiance, 1.0);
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
uniform sampler2D u_Depth;
uniform sampler2D u_Albedo;
uniform sampler2D u_Material;
uniform int u_HasDepth;
uniform int u_HasAlbedo;
uniform int u_HasMaterial;
uniform float u_EnvironmentIntensity;
uniform float u_GiIntensity;
uniform float u_AoIntensity;
uniform vec2 u_InvScreenSize;
uniform vec2 u_EffectUVScale;
// Jimenez multi-bounce AO approximation (color-preserving vs plain multiply).
vec3 multibounce_ao(float visibility, vec3 albedo) {
    vec3 a = 2.0404 * albedo - 0.3324;
    vec3 b = -4.7951 * albedo + 0.6417;
    vec3 c = 2.7552 * albedo + 0.6903;
    vec3 x = vec3(visibility);
    return clamp(max(x, ((x * a + b) * x + c) * x), 0.0, 1.0);
}
void main() {
    vec2 uv = v_UV;
    vec3 direct = texture(u_Direct, uv).rgb;
    if (u_HasDepth == 1) {
        float depth = texture(u_Depth, uv).r;
        if (depth <= 0.0 || depth >= 1.0) {
            out_Color = vec4(direct, 1.0);
            return;
        }
    }
    vec4 indirect_packed = texture(u_Indirect, uv * u_EffectUVScale);
    vec3 indirect = indirect_packed.rgb;
    float visibility = texture(u_Visibility, uv * u_EffectUVScale).r;

    vec3 albedo = vec3(1.0);
    if (u_HasAlbedo == 1) albedo = texture(u_Albedo, uv).rgb;
    float metallic = 0.0;
    if (u_HasMaterial == 1) metallic = clamp(texture(u_Material, uv).r, 0.0, 1.0);

    // SSRT GI is a cosine-weighted mean of incoming radiance (irradiance/PI).
    // Cosine-weighted sampling already cancels cos/pdf, so the receiver's
    // Lambertian response is just albedo (times (1 - metallic)) applied once.
    vec3 gi = indirect * u_GiIntensity * albedo * (1.0 - metallic);

    // SSRT AO: visibility scaled by the AO intensity knob, then multi-bounce
    // color-preserving AO applied to GI + environment.
    float ao = clamp(1.0 - u_AoIntensity * (1.0 - visibility), 0.0, 1.0);
    vec3 bounce_ao = multibounce_ao(ao, albedo);
    gi *= bounce_ao;

    // Environment ambient (separate from GI, occluded by AO as well).
    vec3 env = texture(u_Environment, uv).rgb * u_EnvironmentIntensity * albedo * bounce_ao;
    vec3 result = direct + gi + env;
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
uniform sampler2D u_Material;
uniform sampler2D u_TransMaterial;
uniform int u_HasMaterial;
uniform int u_HasTransMaterial;
uniform float u_ApplyRefraction;
uniform vec2 u_InvScreenSize;
uniform vec2 u_EffectUVScale;
void main() {
    vec2 uv = v_UV;
    vec3 opaque = texture(u_OpaqueHDR, uv).rgb;
    vec4 reflection_packed = texture(u_Reflection, uv * u_EffectUVScale);
    vec3 reflection = reflection_packed.rgb;
    float r_conf = reflection_packed.a;
    vec4 refraction_packed = texture(u_Refraction, uv * u_EffectUVScale);
    vec3 refraction = refraction_packed.rgb;
    float t_conf = refraction_packed.a;
    // Modulate reflection weight by surface smoothness & metallic so matte
    // diffuse surfaces are not overwritten like mirrors. Missing opaque
    // material (background / clear target) keeps the neutral weight instead
    // of discarding the pixel (refraction over sky must still apply).
    float refl_scale = 1.0;
    if (u_HasMaterial == 1) {
        vec4 mat_data = texture(u_Material, uv);
        if (mat_data.b > 0.0) {
            float metallic = clamp(mat_data.r, 0.0, 1.0);
            float roughness = clamp(mat_data.g, 0.0, 1.0);
            float smoothness = 1.0 - roughness;
            refl_scale = smoothness * mix(0.08, 1.0, metallic);
        }
    }
    // Per-material transmission amount gates how much transmitted radiance is
    // visible through the glass. The transmission G-buffer is cleared to 0
    // where no glass exists, so its alpha is the exact glass coverage mask.
    float trans_scale = 0.0;
    if (u_HasTransMaterial == 1) {
        trans_scale = clamp(texture(u_TransMaterial, uv).a, 0.0, 1.0);
    }
    // Energy-conscious split: Fresnel-like weighting by confidence. The
    // refraction alpha is a visibility mask (0 when the glass is occluded by
    // opaque geometry or no refraction is valid).
    float refl_w = clamp(r_conf * refl_scale, 0.0, 1.0);
    float trans_w = clamp(
        u_ApplyRefraction * trans_scale * clamp(t_conf, 0.0, 1.0), 0.0, 1.0
    );
    // On glass pixels the refraction pass already includes the glass's own
    // Fresnel reflection; do not also blend the background's SSR reflection.
    if (trans_w > 0.0) {
        refl_w = 0.0;
    }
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
        if self._environment_fallback is not None:
            try:
                self.graphics.device.destroy_texture(self._environment_fallback)
            except Exception:
                pass
            self._environment_fallback = None
        self._initialized = False

    # ------------------------------------------------------------------ queue classification
    _classify_cache: dict[tuple, str] = {}

    @staticmethod
    def classify_instance(instance) -> str:
        """Classify a render instance into a queue based on material alpha mode."""
        material = instance.material
        alpha_mode = getattr(material, "alpha_mode", None)
        transmission = float(getattr(material, "transmission", 0.0) or 0.0)
        key = (alpha_mode, transmission)
        cached = SSRTGpuPasses._classify_cache.get(key)
        if cached is not None:
            return cached
        queue = SSRTGpuPasses._classify_material(alpha_mode, transmission)
        SSRTGpuPasses._classify_cache[key] = queue
        return queue

    @staticmethod
    def _classify_material(alpha_mode, transmission: float) -> str:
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

    @staticmethod
    def _hiz_units(hiz_mips: list[TextureHandle], base_unit: int = 3) -> tuple[int, ...]:
        """Texture-unit indices for the `u_HiZ[16]` sampler array.

        Mip `l` is bound to unit `base_unit + l`; unused array slots beyond the
        allocated mip count clamp to `base_unit` (mip 0), a valid fallback so
        the sampler array never references an unbound texture unit.
        """
        units = [base_unit + l for l in range(len(hiz_mips))]
        units += [base_unit] * (SSRT_HIZ_MAX_MIPS - len(units))
        return tuple(units)

    def _bind_hiz_mips(self, hiz_mips: list[TextureHandle], base_unit: int = 3) -> None:
        """Bind each Hi-Z mip texture to its own consecutive texture unit."""
        for l, tex in enumerate(hiz_mips):
            if tex is not None:
                self.graphics.device.bind_texture(tex, unit=base_unit + l)

    def _draw_fullscreen(self, prog: ShaderHandle) -> None:
        """Draw the fullscreen quad with depth writes disabled.

        Depth writes are disabled so a pass cannot punch holes into its
        target's depth buffer or leak occluded geometry through cleared
        regions. The device restores the prior depth state at end_pass().
        """
        self.graphics.device.set_depth_state(False, False)
        self.graphics.device.draw_indexed(
            self._fullscreen_mesh, prog, index_count=3, instance_count=1
        )
        self.graphics.device.set_depth_state(True, True)

    # ------------------------------------------------------------------ GPU passes
    def render_diffuse_pass(
        self,
        depth_tex: TextureHandle,
        normal_tex: TextureHandle,
        hiz_mips: list[TextureHandle],
        radiance_tex: TextureHandle,
        inv_proj: np.ndarray,
        inv_view: np.ndarray,
        view_proj: np.ndarray,
        surface_id_tex: TextureHandle,
    ) -> None:
        """Run the shared diffuse GI GPU pass."""
        if not self.settings.gi.enabled:
            # GI disabled: clear output to zero so composition falls back to
            # the environment instead of reading stale radiance.
            if self._resources.indirect_diffuse is not None:
                self._clear_target(self._resources.indirect_diffuse, (0.0, 0.0, 0.0, 0.0))
            return
        prog = self._programs.diffuse
        if prog is None:
            return
        s = self.settings
        self.graphics.device.begin_pass(self._resources.indirect_diffuse, clear=True)
        self.graphics.device.bind_texture(depth_tex, unit=0)
        self.graphics.device.bind_texture(normal_tex, unit=1)
        self.graphics.device.bind_texture(radiance_tex, unit=2)
        self._bind_hiz_mips(hiz_mips, base_unit=3)
        self.graphics.device.bind_texture(surface_id_tex, unit=19)
        self.graphics.device.set_uniform(prog, "u_SurfaceID", 19)
        self.graphics.device.set_uniform(prog, "u_Depth", 0)
        self.graphics.device.set_uniform(prog, "u_Normal", 1)
        self.graphics.device.set_uniform(prog, "u_Radiance", 2)
        self.graphics.device.set_uniform(prog, "u_HiZ", self._hiz_units(hiz_mips, base_unit=3))
        self.graphics.device.set_uniform(prog, "u_InvProjection", inv_proj)
        self.graphics.device.set_uniform(prog, "u_InvView", inv_view)
        self.graphics.device.set_uniform(prog, "u_ViewProjection", view_proj)
        self.graphics.device.set_uniform(prog, "u_InvScreenSize",
                                         self._inv_ssrt_size)
        self.graphics.device.set_uniform(prog, "u_HiZMipCount", self.hiz.mip_count)
        self.graphics.device.set_uniform(prog, "u_MaxSteps", s.ssrt.max_steps)
        self.graphics.device.set_uniform(prog, "u_MaxDistance", s.gi.max_distance)
        self.graphics.device.set_uniform(prog, "u_SampleCount", s.gi.sample_count)
        self.graphics.device.set_uniform(prog, "u_HierarchyMipBias", s.ssrt.hierarchy_mip_bias)
        self.graphics.device.set_uniform(prog, "u_StartBias", s.ssrt.start_bias)
        self.graphics.device.set_uniform(prog, "u_HitThickness", s.ssrt.hit_thickness)
        self.graphics.device.set_uniform(prog, "u_RefinementSteps", s.ssrt.refinement_steps)
        self.graphics.device.set_uniform(prog, "u_JitterStrength", s.ssrt.jitter_strength)
        self.graphics.device.set_uniform(prog, "u_IndirectMultiplier", s.gi.indirect_multiplier)
        self.graphics.device.set_uniform(prog, "u_FrameOffset", self.frame_offset)
        self._draw_fullscreen(prog)
        self.graphics.device.end_pass()
        self.diagnostics["ssrt_pass_count"] += 1

    def render_visibility_pass(
        self,
        depth_tex: TextureHandle,
        normal_tex: TextureHandle,
        hiz_mips: list[TextureHandle],
        radiance_tex: TextureHandle,
        inv_proj: np.ndarray,
        inv_view: np.ndarray,
        view_proj: np.ndarray,
        surface_id_tex: TextureHandle,
    ) -> None:
        """Run the GPU AO/visibility pass (shares diffuse transport)."""
        if not self.settings.ao.enabled:
            # AO disabled: clear visibility to one (unoccluded) so composition
            # does not darken indirect lighting from a stale/zero target.
            if self._resources.ambient_visibility is not None:
                self._clear_target(self._resources.ambient_visibility, (1.0, 1.0, 1.0, 1.0))
            return
        prog = self._programs.visibility
        if prog is None:
            return
        s = self.settings
        self.graphics.device.begin_pass(self._resources.ambient_visibility, clear=True)
        self.graphics.device.bind_texture(depth_tex, unit=0)
        self.graphics.device.bind_texture(normal_tex, unit=1)
        self.graphics.device.bind_texture(radiance_tex, unit=2)
        self._bind_hiz_mips(hiz_mips, base_unit=3)
        self.graphics.device.bind_texture(surface_id_tex, unit=19)
        self.graphics.device.set_uniform(prog, "u_SurfaceID", 19)
        self.graphics.device.set_uniform(prog, "u_Depth", 0)
        self.graphics.device.set_uniform(prog, "u_Normal", 1)
        self.graphics.device.set_uniform(prog, "u_Radiance", 2)
        self.graphics.device.set_uniform(prog, "u_HiZ", self._hiz_units(hiz_mips, base_unit=3))
        self.graphics.device.set_uniform(prog, "u_InvProjection", inv_proj)
        self.graphics.device.set_uniform(prog, "u_InvView", inv_view)
        self.graphics.device.set_uniform(prog, "u_ViewProjection", view_proj)
        self.graphics.device.set_uniform(prog, "u_InvScreenSize",
                                         self._inv_ssrt_size)
        self.graphics.device.set_uniform(prog, "u_HiZMipCount", self.hiz.mip_count)
        self.graphics.device.set_uniform(prog, "u_MaxSteps", s.ssrt.max_steps)
        self.graphics.device.set_uniform(prog, "u_MaxDistance", s.ao.radius)
        self.graphics.device.set_uniform(prog, "u_SampleCount", s.ao.sample_count)
        self.graphics.device.set_uniform(prog, "u_HierarchyMipBias", s.ssrt.hierarchy_mip_bias)
        self.graphics.device.set_uniform(prog, "u_StartBias", s.ssrt.start_bias)
        self.graphics.device.set_uniform(prog, "u_HitThickness", s.ssrt.hit_thickness)
        self.graphics.device.set_uniform(prog, "u_RefinementSteps", s.ssrt.refinement_steps)
        self.graphics.device.set_uniform(prog, "u_JitterStrength", s.ssrt.jitter_strength)
        self.graphics.device.set_uniform(prog, "u_IndirectMultiplier", s.ao.strength)
        self.graphics.device.set_uniform(prog, "u_FrameOffset", self.frame_offset)
        self._draw_fullscreen(prog)
        self.graphics.device.end_pass()
        self.diagnostics["ssrt_pass_count"] += 1

    def render_diffuse_combined_pass(
        self,
        depth_tex: TextureHandle,
        normal_tex: TextureHandle,
        hiz_mips: list[TextureHandle],
        radiance_tex: TextureHandle,
        inv_proj: np.ndarray,
        inv_view: np.ndarray,
        view_proj: np.ndarray,
        surface_id_tex: TextureHandle,
    ) -> None:
        """Run GI and AO from one shared set of diffuse rays (MRT).

        Writes ``indirect_diffuse`` (GI radiance + confidence) and
        ``ambient_visibility`` (AO) in a single pass so the same hemisphere
        rays are not traced twice. Falls back to the separate passes when the
        combined program or MRT targets are unavailable.
        """
        s = self.settings
        gi_on = bool(s.gi.enabled)
        ao_on = bool(s.ao.enabled)
        prod = self._programs.diffuse_combined
        if prod is None or self._resources.indirect_diffuse is None or self._resources.ambient_visibility is None:
            # Fallback: preserve previous behaviour with separate passes.
            self.render_diffuse_pass(
                depth_tex, normal_tex, hiz_mips, radiance_tex,
                inv_proj, inv_view, view_proj,
            )
            self.render_visibility_pass(
                depth_tex, normal_tex, hiz_mips, radiance_tex,
                inv_proj, inv_view, view_proj,
            )
            return

        if not gi_on and not ao_on:
            self._clear_target(self._resources.indirect_diffuse, (0.0, 0.0, 0.0, 0.0))
            self._clear_target(self._resources.ambient_visibility, (1.0, 1.0, 1.0, 1.0))
            return

        self.graphics.device.begin_pass(
            self._resources.indirect_diffuse,
            clear=False,
            extra_targets=[self._resources.ambient_visibility],
        )
        self.graphics.device.bind_texture(depth_tex, unit=0)
        self.graphics.device.bind_texture(normal_tex, unit=1)
        self.graphics.device.bind_texture(radiance_tex, unit=2)
        self._bind_hiz_mips(hiz_mips, base_unit=3)
        self.graphics.device.bind_texture(surface_id_tex, unit=19)
        self.graphics.device.set_uniform(prod, "u_SurfaceID", 19)
        self.graphics.device.set_uniform(prod, "u_Depth", 0)
        self.graphics.device.set_uniform(prod, "u_Normal", 1)
        self.graphics.device.set_uniform(prod, "u_Radiance", 2)
        self.graphics.device.set_uniform(prod, "u_HiZ", self._hiz_units(hiz_mips, base_unit=3))
        self.graphics.device.set_uniform(prod, "u_InvProjection", inv_proj)
        self.graphics.device.set_uniform(prod, "u_InvView", inv_view)
        self.graphics.device.set_uniform(prod, "u_ViewProjection", view_proj)
        self.graphics.device.set_uniform(prod, "u_InvScreenSize", self._inv_ssrt_size)
        self.graphics.device.set_uniform(prod, "u_HiZMipCount", self.hiz.mip_count)
        self.graphics.device.set_uniform(prod, "u_MaxSteps", s.ssrt.max_steps)
        self.graphics.device.set_uniform(prod, "u_MaxDistance", s.gi.max_distance)
        self.graphics.device.set_uniform(prod, "u_VisibilityDistance", s.ao.radius)
        self.graphics.device.set_uniform(
            prod, "u_SampleCount",
            s.gi.sample_count if gi_on else s.ao.sample_count,
        )
        self.graphics.device.set_uniform(prod, "u_HierarchyMipBias", s.ssrt.hierarchy_mip_bias)
        self.graphics.device.set_uniform(prod, "u_StartBias", s.ssrt.start_bias)
        self.graphics.device.set_uniform(prod, "u_HitThickness", s.ssrt.hit_thickness)
        self.graphics.device.set_uniform(prod, "u_RefinementSteps", s.ssrt.refinement_steps)
        self.graphics.device.set_uniform(prod, "u_JitterStrength", s.ssrt.jitter_strength)
        self.graphics.device.set_uniform(prod, "u_IndirectMultiplier", s.gi.indirect_multiplier)
        self.graphics.device.set_uniform(prod, "u_GIEnabled", 1 if gi_on else 0)
        self.graphics.device.set_uniform(prod, "u_AOEnabled", 1 if ao_on else 0)
        self.graphics.device.set_uniform(prod, "u_FrameOffset", self.frame_offset)
        self._draw_fullscreen(prod)
        self.graphics.device.end_pass()
        self.diagnostics["ssrt_pass_count"] += 1

    def render_specular_pass(
        self,
        depth_tex: TextureHandle,
        normal_tex: TextureHandle,
        hiz_mips: list[TextureHandle],
        radiance_tex: TextureHandle,
        inv_proj: np.ndarray,
        inv_view: np.ndarray,
        view_proj: np.ndarray,
        surface_id_tex: TextureHandle,
        camera_position,
    ) -> None:
        """Run the GPU SSR pass."""
        if not self.settings.ssr.enabled:
            # SSR disabled: clear reflection output to zero so transparent
            # composition adds no stale reflected radiance.
            if self._resources.reflection_radiance is not None:
                self._clear_target(self._resources.reflection_radiance, (0.0, 0.0, 0.0, 0.0))
            return
        prog = self._programs.specular
        if prog is None:
            return
        s = self.settings
        self.graphics.device.begin_pass(self._resources.reflection_radiance, clear=True)
        self.graphics.device.bind_texture(depth_tex, unit=0)
        self.graphics.device.bind_texture(normal_tex, unit=1)
        self.graphics.device.bind_texture(radiance_tex, unit=2)
        self._bind_hiz_mips(hiz_mips, base_unit=3)
        self.graphics.device.bind_texture(surface_id_tex, unit=19)
        self.graphics.device.set_uniform(prog, "u_SurfaceID", 19)
        self.graphics.device.set_uniform(prog, "u_Depth", 0)
        self.graphics.device.set_uniform(prog, "u_Normal", 1)
        self.graphics.device.set_uniform(prog, "u_Radiance", 2)
        self.graphics.device.set_uniform(prog, "u_HiZ", self._hiz_units(hiz_mips, base_unit=3))
        self.graphics.device.set_uniform(prog, "u_InvProjection", inv_proj)
        self.graphics.device.set_uniform(prog, "u_InvView", inv_view)
        self.graphics.device.set_uniform(prog, "u_ViewProjection", view_proj)
        self.graphics.device.set_uniform(prog, "u_InvScreenSize",
                                         self._inv_ssrt_size)
        self.graphics.device.set_uniform(prog, "u_HiZMipCount", self.hiz.mip_count)
        self.graphics.device.set_uniform(prog, "u_MaxSteps", s.ssrt.max_steps)
        self.graphics.device.set_uniform(prog, "u_MaxDistance", s.ssr.max_distance)
        self.graphics.device.set_uniform(prog, "u_HierarchyMipBias", s.ssrt.hierarchy_mip_bias)
        self.graphics.device.set_uniform(prog, "u_ConfidenceThreshold", s.ssr.confidence_threshold)
        self.graphics.device.set_uniform(prog, "u_EdgeFade", s.ssr.edge_fade)
        self.graphics.device.set_uniform(prog, "u_StartBias", s.ssrt.start_bias)
        self.graphics.device.set_uniform(prog, "u_HitThickness", s.ssrt.hit_thickness)
        self.graphics.device.set_uniform(prog, "u_RefinementSteps", s.ssrt.refinement_steps)
        self.graphics.device.set_uniform(prog, "u_JitterStrength", s.ssrt.jitter_strength)
        self.graphics.device.set_uniform(prog, "u_Roughness", s.ssr.roughness_threshold)
        self.graphics.device.set_uniform(prog, "u_CameraPosition", tuple(float(v) for v in camera_position))
        self.graphics.device.set_uniform(prog, "u_FrameOffset", self.frame_offset)
        self._draw_fullscreen(prog)
        self.graphics.device.end_pass()
        self.diagnostics["ssrt_pass_count"] += 1

    def render_refraction_pass(
        self,
        depth_tex: TextureHandle,
        normal_tex: TextureHandle,
        hiz_mips: list[TextureHandle],
        radiance_tex: TextureHandle,
        inv_proj: np.ndarray,
        inv_view: np.ndarray,
        view_proj: np.ndarray,
        surface_id_tex: TextureHandle,
        camera_position,
        trans_depth_tex: TextureHandle | None = None,
        trans_normal_tex: TextureHandle | None = None,
        trans_material_tex: TextureHandle | None = None,
        trans_tint_tex: TextureHandle | None = None,
    ) -> None:
        """Run the GPU refraction pass."""
        if not self.settings.refraction.enabled:
            # Refraction disabled: clear refraction output to zero so
            # transparent composition adds no stale transmitted radiance.
            if self._resources.refraction_radiance is not None:
                self._clear_target(self._resources.refraction_radiance, (0.0, 0.0, 0.0, 0.0))
            return
        prog = self._programs.refraction
        if prog is None:
            return
        s = self.settings
        self.graphics.device.begin_pass(self._resources.refraction_radiance, clear=True)
        self.graphics.device.bind_texture(depth_tex, unit=0)
        self.graphics.device.bind_texture(normal_tex, unit=1)
        self.graphics.device.bind_texture(radiance_tex, unit=2)
        self._bind_hiz_mips(hiz_mips, base_unit=3)
        self.graphics.device.bind_texture(surface_id_tex, unit=19)
        self.graphics.device.set_uniform(prog, "u_SurfaceID", 19)
        self.graphics.device.set_uniform(prog, "u_Depth", 0)
        self.graphics.device.set_uniform(prog, "u_Normal", 1)
        self.graphics.device.set_uniform(prog, "u_Radiance", 2)
        # Transmissive-surface G-buffer (depth/normal of the glass front face).
        has_trans = trans_depth_tex is not None and trans_normal_tex is not None
        if has_trans:
            self.graphics.device.bind_texture(trans_depth_tex, unit=20)
            self.graphics.device.bind_texture(trans_normal_tex, unit=21)
        self.graphics.device.set_uniform(prog, "u_TransDepth", 20 if has_trans else 0)
        self.graphics.device.set_uniform(prog, "u_TransNormal", 21 if has_trans else 1)
        has_trans_material = trans_material_tex is not None
        if has_trans_material:
            self.graphics.device.bind_texture(trans_material_tex, unit=22)
        self.graphics.device.set_uniform(prog, "u_TransMaterial", 22 if has_trans_material else 0)
        self.graphics.device.set_uniform(prog, "u_HasTransMaterial", 1 if has_trans_material else 0)
        has_trans_tint = trans_tint_tex is not None
        if has_trans_tint:
            self.graphics.device.bind_texture(trans_tint_tex, unit=23)
        self.graphics.device.set_uniform(prog, "u_TransTint", 23 if has_trans_tint else 0)
        self.graphics.device.set_uniform(prog, "u_HasTransTint", 1 if has_trans_tint else 0)
        self.graphics.device.set_uniform(prog, "u_HiZ", self._hiz_units(hiz_mips, base_unit=3))
        self.graphics.device.set_uniform(prog, "u_InvProjection", inv_proj)
        self.graphics.device.set_uniform(prog, "u_InvView", inv_view)
        self.graphics.device.set_uniform(prog, "u_ViewProjection", view_proj)
        self.graphics.device.set_uniform(prog, "u_InvScreenSize",
                                         self._inv_ssrt_size)
        self.graphics.device.set_uniform(prog, "u_HiZMipCount", self.hiz.mip_count)
        self.graphics.device.set_uniform(prog, "u_MaxSteps", s.ssrt.max_steps)
        self.graphics.device.set_uniform(prog, "u_MaxDistance", s.refraction.max_distance)
        self.graphics.device.set_uniform(prog, "u_HierarchyMipBias", s.ssrt.hierarchy_mip_bias)
        self.graphics.device.set_uniform(prog, "u_StartBias", s.ssrt.start_bias)
        self.graphics.device.set_uniform(prog, "u_HitThickness", s.ssrt.hit_thickness)
        self.graphics.device.set_uniform(prog, "u_RefinementSteps", s.ssrt.refinement_steps)
        self.graphics.device.set_uniform(prog, "u_JitterStrength", s.ssrt.jitter_strength)
        self.graphics.device.set_uniform(prog, "u_Ior", s.refraction.ior)
        self.graphics.device.set_uniform(prog, "u_Thickness", s.refraction.thickness)
        self.graphics.device.set_uniform(prog, "u_AbsorptionColor", tuple(float(v) for v in s.refraction.absorption_color))
        self.graphics.device.set_uniform(prog, "u_AbsorptionDistance", s.refraction.absorption_distance)
        self.graphics.device.set_uniform(prog, "u_Roughness", s.refraction.roughness)
        self.graphics.device.set_uniform(prog, "u_CameraPosition", tuple(float(v) for v in camera_position))
        self.graphics.device.set_uniform(prog, "u_FrameOffset", self.frame_offset)
        self._draw_fullscreen(prog)
        self.graphics.device.end_pass()
        self.diagnostics["ssrt_pass_count"] += 1

    def render_opaque_composition(
        self,
        direct_tex: TextureHandle,
        indirect_tex: TextureHandle,
        visibility_tex: TextureHandle,
        environment_tex: TextureHandle | None,
        depth_tex: TextureHandle | None = None,
        albedo_tex: TextureHandle | None = None,
        material_tex: TextureHandle | None = None,
    ) -> None:
        """Compose direct + indirect + AO into OpaqueHDR."""
        prog = self._programs.opaque_composition
        if prog is None:
            return
        self.graphics.device.begin_pass(self._resources.opaque_hdr, clear=True)
        self.graphics.device.bind_texture(direct_tex, unit=0)
        self.graphics.device.bind_texture(indirect_tex, unit=1)
        self.graphics.device.bind_texture(visibility_tex, unit=2)
        # Always bind a valid texture to the environment unit: unit 3 may still
        # hold a Hi-Z mip from the preceding SSRT pass, so never leave it
        # unbound. Fall back to a 1x1 neutral texture when no environment is
        # provided.
        env_unit = 3
        env_tex = environment_tex if environment_tex is not None else self._environment_fallback
        if env_tex is not None:
            self.graphics.device.bind_texture(env_tex, unit=env_unit)
        has_depth = 1 if depth_tex is not None else 0
        if depth_tex is not None:
            self.graphics.device.bind_texture(depth_tex, unit=4)
        has_albedo = 1 if albedo_tex is not None else 0
        if albedo_tex is not None:
            self.graphics.device.bind_texture(albedo_tex, unit=5)
        has_material = 1 if material_tex is not None else 0
        if material_tex is not None:
            self.graphics.device.bind_texture(material_tex, unit=6)
        self.graphics.device.set_uniform(prog, "u_Direct", 0)
        self.graphics.device.set_uniform(prog, "u_Indirect", 1)
        self.graphics.device.set_uniform(prog, "u_Visibility", 2)
        self.graphics.device.set_uniform(prog, "u_Environment", env_unit)
        self.graphics.device.set_uniform(prog, "u_Depth", 4 if has_depth else 0)
        self.graphics.device.set_uniform(prog, "u_HasDepth", has_depth)
        self.graphics.device.set_uniform(prog, "u_Albedo", 5 if has_albedo else 0)
        self.graphics.device.set_uniform(prog, "u_HasAlbedo", has_albedo)
        self.graphics.device.set_uniform(prog, "u_Material", 6 if has_material else 0)
        self.graphics.device.set_uniform(prog, "u_HasMaterial", has_material)
        self.graphics.device.set_uniform(prog, "u_EnvironmentIntensity", self.settings.environment_intensity)
        self.graphics.device.set_uniform(prog, "u_GiIntensity", self.settings.gi.intensity)
        self.graphics.device.set_uniform(prog, "u_AoIntensity", self.settings.ao.strength)
        self.graphics.device.set_uniform(prog, "u_InvScreenSize",
                                         self._inv_full_size)
        self.graphics.device.set_uniform(prog, "u_EffectUVScale", (1.0, 1.0))
        self._draw_fullscreen(prog)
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
        *,
        material_tex: TextureHandle | None = None,
        trans_material_tex: TextureHandle | None = None,
        apply_refraction: bool = True,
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
        has_material = 1 if material_tex is not None else 0
        if material_tex is not None:
            self.graphics.device.bind_texture(material_tex, unit=3)
        has_trans_material = 1 if trans_material_tex is not None else 0
        if trans_material_tex is not None:
            self.graphics.device.bind_texture(trans_material_tex, unit=4)
        self.graphics.device.set_uniform(prog, "u_OpaqueHDR", 0)
        self.graphics.device.set_uniform(prog, "u_Reflection", 1)
        self.graphics.device.set_uniform(prog, "u_Refraction", 2)
        self.graphics.device.set_uniform(prog, "u_Material", 3 if has_material else 0)
        self.graphics.device.set_uniform(prog, "u_HasMaterial", has_material)
        self.graphics.device.set_uniform(prog, "u_TransMaterial", 4 if has_trans_material else 0)
        self.graphics.device.set_uniform(prog, "u_HasTransMaterial", has_trans_material)
        self.graphics.device.set_uniform(prog, "u_ApplyRefraction", 1.0 if apply_refraction else 0.0)
        self.graphics.device.set_uniform(prog, "u_InvScreenSize",
                                         self._inv_full_size)
        self.graphics.device.set_uniform(prog, "u_EffectUVScale", (1.0, 1.0))
        self._draw_fullscreen(prog)
        self.graphics.device.end_pass()
        self.diagnostics["ssrt_pass_count"] += 1
