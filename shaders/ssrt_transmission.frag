#version 450 core
// ============================================================================
//  SSRT Transmission Surface Pass (Stage 12.6 repair)
//
//  Renders ONLY transmissive materials into dedicated transmission attributes,
//  separate from the opaque G-buffer. This is what lets the refraction tracer
//  access the opaque scene behind the glass without the glass occupying the
//  opaque depth/colour.
//
//  Outputs (all at full resolution):
//    out_Mask      (R16F)  : 1 = transmissive surface present, 0 = none
//    out_Normal    (RGBA16F): RG = octahedral view-space normal, B = roughness
//    out_Tint      (RGBA16F): RGB = material base colour (tint), A = IOR
//    out_Depth     (R32F)  : front-surface view depth (positive metres)
//
//  Depth-tests against the opaque depth so opaque foreground correctly hides
//  glass. Does NOT write opaque depth. Nearest transmissive layer only.
// ============================================================================

in vec3 v_WorldPos;
in vec3 v_Normal;
in vec2 v_UV;
flat in uint v_EntityID;

layout (location = 0) out float out_Mask;
layout (location = 1) out vec4 out_Normal;
layout (location = 2) out vec4 out_Tint;
layout (location = 3) out float out_Depth;

// SSBO 2: Material Data (two vec4 per entity), same layout as the G-buffer pass.
layout (std430, binding = 2) readonly buffer MaterialBuffer {
    vec4 u_MaterialData[];
};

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

uniform float u_IOR = 1.5;

// Opaque depth for occlusion: a transmissive fragment hidden behind opaque
// geometry must not be written. The transmission pass uses its own depth buffer
// (it must not clear the shared opaque depth), so occlusion is resolved here by
// comparing this fragment's view depth against the opaque depth at the same UV.
layout (binding = 1) uniform sampler2D u_OpaqueDepth;
uniform vec2 u_ScreenSize = vec2(1.0);

#include "shaders/common/pbr_brdf.glsl"
#include "shaders/common/depth.glsl"

const uint MAT_FLAG_TRANSMISSIVE = 32u;

void main() {
    vec4 mat0 = u_MaterialData[v_EntityID * 2];     // [R, G, B, Roughness]
    vec4 mat1 = u_MaterialData[v_EntityID * 2 + 1]; // [Metallic, AO, TexLayerIdx, MatFlags]
    uint mat_flags = uint(mat1.a);

    // Only genuinely transmissive materials are written here.
    if ((mat_flags & MAT_FLAG_TRANSMISSIVE) == 0u) {
        discard;
    }

    vec3 N = normalize(v_Normal);
    vec3 view_normal = normalize((u_View * vec4(N, 0.0)).xyz);
    float view_depth = -(u_View * vec4(v_WorldPos, 1.0)).z;

    // Opaque occlusion: if opaque geometry is closer than this glass fragment,
    // the glass is hidden and must not be written.
    vec2 uv = gl_FragCoord.xy / u_ScreenSize;
    float opaque_raw = texture(u_OpaqueDepth, uv).r;
    if (!IsBackgroundDepth(opaque_raw)) {
        vec3 opaque_pos = ReconstructViewPosition(uv, opaque_raw, u_InvProjection);
        float opaque_depth = -opaque_pos.z;
        if (opaque_depth < view_depth - 1e-3) {
            discard;
        }
    }

    out_Mask = 1.0;
    out_Normal = vec4(OctahedralEncode(view_normal), clamp(mat0.a, 0.0, 1.0), 1.0);
    out_Tint = vec4(clamp(mat0.rgb, 0.0, 1.0), u_IOR);
    out_Depth = max(view_depth, 0.0);
}
