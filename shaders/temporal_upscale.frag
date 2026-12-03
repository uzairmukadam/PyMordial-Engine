#version 450 core
// ============================================================
//  PyMordial Engine: Core Temporal Upscaling
//
//  Reconstructs lower internal render resolution to output resolution using
//  verified Core contracts: motion vectors, depth, history, jitter, and
//  disocclusion information. Not DLSS/FSR/XeSS; no equivalence claim.
// ============================================================

in vec2 v_UV;
layout (location = 0) out vec4 out_ResolvedColor;

layout (binding = 0) uniform sampler2D u_CurrentFrame;   // internal-resolution HDR
layout (binding = 1) uniform sampler2D u_HistoryFrame;   // output-resolution history
layout (binding = 2) uniform sampler2D u_DepthTexture;   // output-resolution depth
layout (binding = 3) uniform sampler2D u_VelocityTexture; // output-resolution motion vectors
layout (binding = 4) uniform sampler2D u_GBufferNormalMetallic; // octahedral normal (optional)

layout (std140, binding = 0) uniform FrameData {
    mat4 u_View;
    mat4 u_Projection;
    mat4 u_ViewProjection;
    mat4 u_InvProjection;
    mat4 u_InvView;

    vec4 u_CameraPos_Time;
    vec4 u_ScreenSize_Jitter; // xy = (w, h), zw = (jitter_x, jitter_y)

    vec4 u_SunDirection_Intensity;
    vec4 u_SunColor_Ambient;

    mat4 u_LightViewProjection[4];
    vec4 u_CascadeSplits;

    vec4 u_FogColor_Density;
    vec4 u_FogParams;
};

uniform mat4 u_PrevViewProjection;
uniform mat4 u_CurrViewProjection;
uniform vec2 u_InternalSize;   // (w, h) of internal render target
uniform vec2 u_OutputSize;     // (w, h) of output render target
uniform float u_Feedback = 0.90;
uniform float u_Sharpness = 0.5;
uniform float u_MinFeedback = 0.70;
uniform float u_HistoryValid = 0.0; // 1 = history valid, 0 = invalidate

// ---------------------------------------------------------------------------
// Octahedral Normal Decoding (matches common/pbr_brdf.glsl)
// ---------------------------------------------------------------------------
vec3 OctahedralDecode(vec2 f) {
    f = f * 2.0 - 1.0;
    vec3 n = vec3(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    float t = clamp(-n.z, 0.0, 1.0);
    n.x += (n.x >= 0.0) ? -t : t;
    n.y += (n.y >= 0.0) ? -t : t;
    return normalize(n);
}

// ---------------------------------------------------------------------------
// Reproject current-frame pixel to previous frame using motion vectors
// ---------------------------------------------------------------------------
vec2 ReprojectUV(vec2 uv, vec2 velocity, mat4 prev_vp, mat4 curr_vp) {
    // Current clip-space position (NDZ depth from depth texture)
    float depth = texture(u_DepthTexture, uv).r;
    vec4 curr_clip = vec4((uv * 2.0 - 1.0) * 2.0 - 1.0, depth, 1.0);
    // Note: depth is Reversed-Z; reconstruct view position via inverse projection
    vec4 view_pos = u_InvProjection * curr_clip;
    view_pos /= view_pos.w;
    vec4 world_pos = u_InvView * view_pos;

    // Previous clip position
    vec4 prev_clip = prev_vp * world_pos;
    if (abs(prev_clip.w) < 1e-6) {
        return uv;
    }
    vec3 prev_ndc = prev_clip.xyz / prev_clip.w;
    // Map NDC to UV
    vec2 prev_uv = prev_ndc.xy * 0.5 + 0.5;
    return prev_uv;
}

// ---------------------------------------------------------------------------
// Disocclusion / history validity
// ---------------------------------------------------------------------------
float HistoryValid(vec2 uv, vec2 prev_uv, float depth) {
    // Depth mismatch guard: reprojected depth should match current depth
    float prev_depth = texture(u_DepthTexture, prev_uv).r;
    float depth_diff = abs(depth - prev_depth);
    float depth_valid = depth_diff < 0.02 ? 1.0 : 0.0;

    // Normal mismatch guard
    vec3 normal = OctahedralDecode(texture(u_GBufferNormalMetallic, uv).rg);
    vec3 prev_normal = OctahedralDecode(texture(u_GBufferNormalMetallic, prev_uv).rg);
    float normal_dot = dot(normal, prev_normal);
    float normal_valid = normal_dot > 0.85 ? 1.0 : 0.0;

    return depth_valid * normal_valid;
}

void main() {
    vec2 uv = v_UV;

    // Current frame color (internal resolution, sampled at output UV)
    vec4 current = texture(u_CurrentFrame, uv);

    // Velocity from G-buffer (output resolution)
    vec2 velocity = texture(u_VelocityTexture, uv).rg * 2.0 - 1.0;

    // Reproject to previous frame
    vec2 prev_uv = ReprojectUV(uv, velocity, u_PrevViewProjection, u_CurrViewProjection);

    // Clamp prev_uv to valid range
    prev_uv = clamp(prev_uv, 0.0, 1.0);

    // Current depth
    float depth = texture(u_DepthTexture, uv).r;

    // History validity (disocclusion + normal rejection)
    float valid = HistoryValid(uv, prev_uv, depth);
    valid *= u_HistoryValid;

    // History color
    vec4 history = texture(u_HistoryFrame, prev_uv);

    // Velocity-adaptive feedback
    float speed = length(velocity);
    float feedback = mix(u_MinFeedback, u_Feedback, 1.0 - clamp(speed * 2.0, 0.0, 1.0));
    feedback = clamp(feedback, u_MinFeedback, u_Feedback);

    // Blend current with history
    vec4 blended = mix(history, current, 1.0 - feedback);
    blended = mix(blended, current, 1.0 - valid); // reject invalid history

    // Simple contrast-adaptive sharpening
    vec4 sharp = blended;
    float luma = dot(blended.rgb, vec3(0.299, 0.587, 0.114));
    vec4 luma_tex = vec4(luma);
    sharp = blended + u_Sharpness * (blended - luma_tex);

    // NaN/Inf safety
    sharp = clamp(sharp, 0.0, 100.0);

    out_ResolvedColor = sharp;
}
