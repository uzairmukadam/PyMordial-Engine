#version 450 core
// ============================================================================
//  SSRT-AO ? Visibility Resolve
//
//  Applies the shared AO intensity to the SSRT diffuse visibility field and
//  writes the final AO mask. The visibility may be raw or temporally stabilized
//  (``ssrt_diffuse_temporal.frag``); this shader is the cheap final step so
//  intensity stays a single, well-defined knob. SSRT-AO has no spatial denoiser.
//
//  This shader performs NO ray traversal and does not read SSRT-GI output.
// ============================================================================

in vec2 v_UV;
layout (location = 0) out float out_Visibility;

layout (binding = 0) uniform sampler2D u_Visibility;      // filtered visibility (R)

uniform float u_Intensity = 1.0;             // shared AO intensity (0 = off)

void main() {
    // V is visibility (1 = open). Intensity 0 disables AO, 1 is the estimator's
    // natural strength, >1 strengthens it (clamped).
    float visibility = clamp(texture(u_Visibility, v_UV).r, 0.0, 1.0);
    out_Visibility = clamp(1.0 - u_Intensity * (1.0 - visibility), 0.0, 1.0);
}
