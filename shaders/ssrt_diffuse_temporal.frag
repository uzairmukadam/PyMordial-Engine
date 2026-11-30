#version 450 core
// ============================================================================
//  SSRT Diffuse - Temporal Visibility Stabilization
//
//  Accumulates the shared SSRT diffuse visibility across frames using
//  motion-vector reprojection with depth validation and a neighbourhood clamp.
//  The signal is scalar visibility, so the guards are deliberately simple:
//
//    * reproject with the G-buffer velocity buffer (camera + object motion),
//    * reject history whose stored view depth disagrees with the current
//      reprojected depth (disocclusion / newly visible surfaces),
//    * clamp history to the local min/max of the current spatial result so a
//      stale sample can never drag visibility toward arbitrary occlusion,
//    * drop history weight under fast screen-space motion.
//
//  Output contract (RG16F): r = accumulated visibility, g = centre view depth
//  (the history depth contract, mirroring SSRT-GI).
//
//  This shader performs NO ray traversal and does not read SSRT-GI output.
//  It stabilizes the shared diffuse visibility signal; SSRT-AO consumes the
//  result. SSRT-GI's own temporal reconstruction is entirely separate.
// ============================================================================

#include "shaders/common/blur.glsl"

in vec2 v_UV;
layout (location = 0) out vec2 out_VisibilityDepth;  // r=visibility, g=depth

layout (binding = 0) uniform sampler2D u_CurrentVisibility;  // spatial result (R)
layout (binding = 1) uniform sampler2D u_HistoryVisibility;  // previous accumulated (R, A=depth)
layout (binding = 2) uniform sampler2D u_GBufferDepth;
layout (binding = 3) uniform sampler2D u_MotionVectors;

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

uniform int u_HistoryValid = 0;      // 0 on first frame / after reset
uniform float u_Blend = 0.90;        // history weight (0 = current only)
uniform float u_DepthTolerance = 0.05; // metric view-depth agreement (m)
uniform float u_MotionRejectStart = 2.0;  // px/frame below which history is trusted
uniform float u_MotionRejectEnd = 24.0;   // px/frame above which history is rejected
uniform vec2 u_FullResolution = vec2(1.0);

void main() {
    float center_raw = texture(u_GBufferDepth, v_UV).r;
    if (center_raw <= 0.000001) {
        out_VisibilityDepth = vec2(1.0, 0.0);   // background: open, no depth
        return;
    }

    float center_z = LinearizeViewDepth(center_raw, v_UV, u_InvProjection);
    float current = clamp(texture(u_CurrentVisibility, v_UV).r, 0.0, 1.0);

    if (u_HistoryValid == 0) {
        out_VisibilityDepth = vec2(current, center_z);
        return;
    }

    // Reproject into the previous frame.
    vec2 motion = texture(u_MotionVectors, v_UV).rg;
    vec2 prev_uv = v_UV - motion;
    if (prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0) {
        out_VisibilityDepth = vec2(current, center_z);
        return;
    }

    vec4 history = texture(u_HistoryVisibility, prev_uv);
    float history_z = history.g;   // RG16F: r = visibility, g = centre view depth

    // Depth validation: the reprojected sample must describe the same surface.
    float depth_tol = max(u_DepthTolerance, center_z * 0.02);
    float depth_conf = 1.0 - smoothstep(depth_tol, depth_tol * 2.0, abs(history_z - center_z));

    // Motion confidence: fast screen-space motion drops the history weight.
    float motion_px = length(motion * u_FullResolution);
    float motion_conf = 1.0 - smoothstep(u_MotionRejectStart, u_MotionRejectEnd, motion_px);

    // Neighbourhood clamp: bound history to the local range of the current
    // spatial result so a stale sample cannot invent occlusion.
    vec2 texel = 1.0 / max(u_FullResolution, vec2(1.0));
    float lo = current;
    float hi = current;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float s = clamp(texture(u_CurrentVisibility, v_UV + vec2(float(x), float(y)) * texel).r, 0.0, 1.0);
            lo = min(lo, s);
            hi = max(hi, s);
        }
    }
    float clamped_history = clamp(history.r, lo, hi);

    float conf = depth_conf * motion_conf;
    float blend = clamp(u_Blend * conf, 0.0, 0.98);
    float accumulated = mix(current, clamped_history, blend);

    out_VisibilityDepth = vec2(clamp(accumulated, 0.0, 1.0), center_z);
}
