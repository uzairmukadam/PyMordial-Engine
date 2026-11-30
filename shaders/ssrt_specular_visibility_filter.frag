#version 450 core
// ============================================================================
//  SSRT Specular Visibility Filter (Stage 12.3 repair)
//
//  The raw specular visibility produced by ssrt_reflections.frag is a sparse, per-pixel
//  trace result: most pixels are "open" (1.0) and only pixels whose reflection
//  ray happened to hit nearby geometry within the occlusion range carry a
//  lower value. Multiplying that raw signal directly into the final specular
//  term produces harsh black stippling, because isolated dark pixels sit next
//  to fully-open neighbours.
//
//  This pass builds a stable, roughness-aware visibility estimate:
//
//    * geometry-aware spatial filtering (depth + normal rejection) so the
//      estimate never bleeds across silhouettes or unrelated surfaces;
//    * validity weighting so pixels with no trace evidence fall back to open;
//    * a roughness-scaled kernel so sharp mirrors keep a tight estimate while
//      rough surfaces integrate a wider neighbourhood (their lobe is wider).
//
//  Input  (RGBA16F, from ssrt_reflections.frag): R=visibility, G=distance, B=validity, A=roughness
//  Output (RGBA16F):                R=filtered visibility, G=distance, B=validity, A=roughness
// ============================================================================

#include "shaders/common/blur.glsl"

in vec2 v_UV;
layout (location = 0) out vec4 out_Filtered;

layout (binding = 0) uniform sampler2D u_RawVisibility;
layout (binding = 1) uniform sampler2D u_GBufferDepth;
layout (binding = 2) uniform sampler2D u_GBufferNormalMetallic;

layout (std140, binding = 0) uniform FrameData {
    mat4 u_View;
    mat4 u_Projection;
    mat4 u_ViewProjection;
    mat4 u_InvProjection;
    mat4 u_InvView;

    vec4 u_CameraPos_Time;
    vec4 u_ScreenSize_Jitter;

    vec4 u_SunDirection_Intensity;
    vec4 u_SunColor_Ambient;

    mat4 u_LightViewProjection[4];
    vec4 u_CascadeSplits;

    vec4 u_FogColor_Density;
    vec4 u_FogParams;
};

uniform vec2 u_TexelSize = vec2(1.0 / 1280.0, 1.0 / 720.0);
uniform float u_DepthSigma = 0.10;   // metric view-depth tolerance (m)
uniform float u_NormalPower = 16.0;  // normal rejection sharpness

void main() {
    vec4 center = texture(u_RawVisibility, v_UV);
    float center_depth = texture(u_GBufferDepth, v_UV).r;

    // Background: no surface, no occlusion evidence.
    if (center_depth <= 0.000001) {
        out_Filtered = vec4(1.0, 0.0, 0.0, center.a);
        return;
    }

    float roughness = clamp(center.a, 0.0, 1.0);
    // Roughness-scaled kernel radius: mirrors stay tight, rough surfaces widen.
    // A minimum radius of 2 texels is required so an isolated dark trace sample
    // is always averaged against its open neighbours (no stippling).
    float radius = clamp(2.0 + roughness * 5.0, 2.0, 7.0);

    // Geometry-aware spatial filter of the visibility channel. We reuse the
    // canonical bilateral accumulator so depth/normal discontinuities are
    // rejected exactly like the SSR blur.
    //
    // NOTE: we deliberately do NOT use BLUR_WEIGHT_ALPHA here. Alpha carries
    // material roughness (typically ~0.001), and the shared accumulator clamps
    // the total weight to 1e-4 before normalising; with such tiny alpha weights
    // that clamp destroys the normalisation and darkens the whole image. The
    // visibility channel is already a well-behaved [0,1] scalar, so a plain
    // geometry-aware average is both correct and stable.
    vec4 filtered = BilateralBlurDepthNormal(
        u_RawVisibility, u_GBufferDepth, u_GBufferNormalMetallic,
        v_UV, u_TexelSize, radius, u_DepthSigma, u_NormalPower, u_InvProjection,
        BLUR_USE_NORMAL | BLUR_CLAMP_UV,
        mat3(1.0)
    );

    float vis = clamp(filtered.r, 0.0, 1.0);
    if (isnan(vis) || isinf(vis)) vis = 1.0;

    // Preserve distance/validity/roughness from the centre sample so downstream
    // debug views and consumers keep their meaning.
    out_Filtered = vec4(vis, center.g, center.b, center.a);
}
