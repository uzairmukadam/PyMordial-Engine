#version 450 core
// ============================================================================
//  SSRT Refraction Composite (Stage 12.6)
//
//  The real consumer of the SSRT refraction transport. Forward+ remains
//  responsible for transparent-material shading; this pass only blends the
//  transmitted scene contribution into the already-composited HDR frame.
//
//  Composition (per pixel):
//      final = base * (1 - a) + transmitted * a
//  where
//      a = refraction validity (alpha) * material transmission * tint
//
//  Only transmissive pixels are touched (per-pixel material flag lookup via the
//  surface-ID G-buffer). Opaque geometry, smoke, dust and ordinary alpha
//  particles are left byte-identical.
//
//  Invalid refraction (alpha 0, off-screen, total internal reflection) leaves
//  the base frame untouched, so the existing transparent/environment fallback
//  remains in effect.
// ============================================================================

in vec2 v_UV;
layout (location = 0) out vec4 out_HDR;

layout (binding = 0) uniform sampler2D u_BaseHDR;
layout (binding = 1) uniform sampler2D u_Refraction;
layout (binding = 2) uniform sampler2D u_TransmissionMask;
layout (binding = 3) uniform sampler2D u_TransmissionTint;

uniform int u_RefractionEnabled = 0;
uniform float u_TransmissionStrength = 1.0;

void main() {
    vec4 base = texture(u_BaseHDR, v_UV);

    if (u_RefractionEnabled == 0) {
        out_HDR = base;
        return;
    }

    // Only pixels covered by a transmissive surface are touched. The mask comes
    // from the dedicated transmission pass, so opaque geometry, particles and
    // unrelated content are left byte-identical.
    float mask = texture(u_TransmissionMask, v_UV).r;
    if (mask < 0.5) {
        out_HDR = base;
        return;
    }

    vec4 refr = texture(u_Refraction, v_UV);
    float validity = clamp(refr.a, 0.0, 1.0);
    if (validity <= 0.001) {
        // No valid screen-space sample: keep the existing fallback (the opaque
        // scene already shows through because the glass is excluded from the
        // opaque G-buffer). Never turn the glass black.
        out_HDR = base;
        return;
    }

    // Material tint modulates the transmitted contribution. A near-white tint
    // (clear glass) leaves the transmitted radiance essentially unchanged; a
    // coloured tint absorbs. We bias the tint toward white so clear glass is not
    // unintentionally darkened by a slightly-below-white base colour.
    vec3 tint = clamp(texture(u_TransmissionTint, v_UV).rgb, vec3(0.0), vec3(1.0));
    tint = mix(vec3(1.0), tint, 0.5);
    vec3 transmitted = clamp(refr.rgb, vec3(0.0), vec3(40.0)) * tint;

    float a = clamp(validity * u_TransmissionStrength, 0.0, 1.0);
    vec3 result = mix(base.rgb, transmitted, a);

    if (any(isnan(result)) || any(isinf(result))) {
        result = base.rgb;
    }
    out_HDR = vec4(result, base.a);
}
