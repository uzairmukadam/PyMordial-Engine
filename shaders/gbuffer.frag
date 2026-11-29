#version 450 core

// Multiple Render Targets (MRT)
layout (location = 0) out vec4 out_AlbedoRoughness; // RT0: Albedo (RGB) + Roughness (A)
layout (location = 1) out vec4 out_NormalMetallic;   // RT1: Octahedral Normal (RG) + Metallic (B) + AO (A)
layout (location = 2) out vec4 out_Velocity;         // RT2: Velocity (RG) + Reactive Mask (B)
layout (location = 3) out vec4 out_DispInfo;         // RT3: Displacement Info (RG=Mesh UV, B=TexLayer, A=DispMode)
layout (location = 4) out float out_SurfaceID;       // RT4: Entity ID (+1; zero is background)

in vec3 v_WorldPos;
in vec3 v_Normal;
in vec2 v_UV;
in vec2 v_UVScale;
in vec3 v_ModelPos;
in vec3 v_ModelNormal;
in vec4 v_CurrClip;
in vec4 v_PrevClip;
in flat uint v_EntityID;

// Phase 6: TBN Matrix and Tangent-Space Directions
in mat3 v_TBN;
in vec3 v_TangentViewDir;
in vec3 v_TangentSunDir;

// Common Frame Data UBO (binding 0)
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

// SSBO 2: Material Data (two vec4 per entity)
layout (std430, binding = 2) readonly buffer MaterialBuffer {
    vec4 u_MaterialData[];
};

// Phase 6: PBR Texture Array Atlases (sampler2DArray)
layout (binding = 10) uniform sampler2DArray u_DiffuseArray;
layout (binding = 11) uniform sampler2DArray u_NormalArray;
layout (binding = 12) uniform sampler2DArray u_DisplacementArray;
layout (binding = 13) uniform sampler2DArray u_ARMArray;

// Phase 6: POM Uniforms & Radius Culling
uniform int u_POMEnabled = 1;
uniform int u_POMMinSamples = 8;
uniform int u_POMMaxSamples = 64;
uniform float u_POMHeightScale = 0.08;
uniform int u_POMSelfShadow = 1;
uniform float u_DispNearRadius = 120.0;
uniform float u_DispMidRadius = 300.0;
uniform float u_MaterialDispDepth[32];
uniform float u_POMScaleMultiplier = 1.0;
uniform float u_CarPaintLayer = 2.0;
uniform float u_CarGlassLayer = 8.0;
uniform float u_CarRimLayer = 1.0;
uniform float u_CarTireLayer = 7.0;
uniform float u_CarChromeLayer = 3.0;
uniform float u_CarTaillightLayer = 6.0;
uniform float u_CarIndicatorLayer = 4.0;
uniform float u_CarInteriorLayer = 5.0;
uniform float u_BrickWallLayer = 0.0;
uniform float u_ConcreteFloorLayer = 0.0;

// Specular anti-aliasing (see common/pbr_brdf.glsl)
uniform int u_SpecularAAEnabled = 1;
uniform float u_SpecularAAStrength = 1.0;

// Stage 12.6 (repaired): when 1, transmissive materials are excluded from the
// opaque G-buffer so the dedicated transmission path can access the opaque
// scene behind them without self-sampling.
uniform int u_TransmissiveExcluded = 0;

// Displacement modes (matches DisplacementMode enum in texture_atlas.py)
const uint DISP_MODE_NONE = 0u;
const uint DISP_MODE_POM = 1u;
const uint DISP_MODE_SSDM = 2u;
const uint DISP_MODE_TESSELLATION = 3u;

#include "shaders/common/pbr_brdf.glsl"

// Steep Parallax Occlusion Mapping with 6-iteration binary refinement
// Returns displaced UV and final height at the intersection (1.0 = peak, 0.0 = valley)
vec2 ParallaxOcclusionMap(vec2 uv, vec3 view_dir_ts, float layer_idx, float height_scale, int target_samples, out float out_height) {
    if (view_dir_ts.z <= 0.0) {
        out_height = 0.0;
        return uv;
    }

    float v_dot_n = clamp(normalize(view_dir_ts).z, 0.0, 1.0);
    int num_steps = int(mix(float(target_samples), float(u_POMMinSamples), v_dot_n));
    num_steps = clamp(num_steps, 16, 64);

    float step_h = 1.0 / float(num_steps);
    float ray_h = 1.0;

    // View vector projected onto surface in tangent space (clamped divisor prevents horizon divergence)
    vec2 view_dir_2d = view_dir_ts.xy / max(view_dir_ts.z, 0.10);
    vec2 delta_uv = view_dir_2d * height_scale * step_h;

    vec2 current_uv = uv;
    float current_height = textureLod(u_DisplacementArray, vec3(current_uv, layer_idx), 0.0).r;

    // Steep Parallax: step downward from 1.0 toward 0.0 until ray penetrates heightfield
    for (int i = 0; i < u_POMMaxSamples; ++i) {
        if (ray_h <= current_height || i >= num_steps) {
            break;
        }
        current_uv -= delta_uv;
        ray_h -= step_h;
        current_height = textureLod(u_DisplacementArray, vec3(current_uv, layer_idx), 0.0).r;
    }

    // Binary refinement (6 iterations for sub-texel depth stability)
    vec2 prev_uv = current_uv + delta_uv;
    float prev_ray_h = ray_h + step_h;

    for (int i = 0; i < 6; ++i) {
        vec2 mid_uv = (current_uv + prev_uv) * 0.5;
        float mid_ray_h = (ray_h + prev_ray_h) * 0.5;
        float mid_height = textureLod(u_DisplacementArray, vec3(mid_uv, layer_idx), 0.0).r;

        if (mid_ray_h > mid_height) {
            // Ray is still above the surface, search deeper half
            prev_uv = mid_uv;
            prev_ray_h = mid_ray_h;
        } else {
            // Ray is below or on surface, search upper half
            current_uv = mid_uv;
            ray_h = mid_ray_h;
        }
    }

    // Exact ground-truth surface height at the refined intersection UV
    out_height = textureLod(u_DisplacementArray, vec3(current_uv, layer_idx), 0.0).r;
    return current_uv;
}

// POM Self-Shadowing: secondary raymarch upward toward sun in tangent space
float POMSelfShadow(vec2 uv, float surface_height, vec3 sun_dir_ts, float layer_idx, float height_scale) {
    if (sun_dir_ts.z <= 0.0) return 1.0;

    // At top peak ceiling, no microgeometry can occlude the sun from above
    float total_h = 1.0 - surface_height;
    if (total_h <= 0.005) return 1.0;

    int num_steps = clamp(u_POMMinSamples * 3, 24, 48);
    float step_h = total_h / float(num_steps);

    // Tangent-space sun direction in UV space: fixed physical slope independent of starting height
    vec2 sun_dir_2d = sun_dir_ts.xy / max(sun_dir_ts.z, 0.05);
    vec2 delta_uv = sun_dir_2d * height_scale * step_h;

    vec2 current_uv = uv + delta_uv;
    float current_h = surface_height + step_h;
    float max_occlusion = 0.0;

    for (int i = 0; i < num_steps; ++i) {
        if (current_h >= 1.0) break;

        float h = textureLod(u_DisplacementArray, vec3(current_uv, layer_idx), 0.0).r;
        if (h > current_h) {
            float diff = h - current_h;
            float weight = 1.0 - (float(i) / float(num_steps));
            max_occlusion = max(max_occlusion, diff * weight);
        }

        current_uv += delta_uv;
        current_h += step_h;
    }

    return clamp(1.0 - max_occlusion * 2.5, 0.0, 1.0);
}

void main() {
    // Read entity material parameters from SSBO 2
    vec4 mat0 = u_MaterialData[v_EntityID * 2];     // [R, G, B, Roughness]
    vec4 mat1 = u_MaterialData[v_EntityID * 2 + 1]; // [Metallic, AO, TexLayerIdx, MatFlags]

    vec3 albedo = mat0.rgb;
    float roughness = clamp(mat0.a, 0.04, 1.0);
    float metallic = clamp(mat1.r, 0.0, 1.0);
    float ao = clamp(mat1.g, 0.0, 1.0);

    float tex_layer = mat1.b;  // Texture array layer index (0 = no texture)
    uint mat_flags = uint(mat1.a);

    bool has_texture = (mat_flags & 1u) != 0u;
    uint disp_mode = (mat_flags >> 1u) & 3u; // 0=None, 1=POM, 2=SSDM, 3=Tessellation

    vec3 N = normalize(v_Normal);
    bool world_scaled_material = tex_layer > 0.0 &&
        (abs(tex_layer - u_BrickWallLayer) < 0.25 || abs(tex_layer - u_ConcreteFloorLayer) < 0.25);
    vec2 geometric_uv = world_scaled_material ? v_UV * v_UVScale : v_UV;
    vec2 final_uv = geometric_uv;
    vec2 sample_uv = geometric_uv;
    float pom_shadow = 1.0;

    // Strict Mutual Exclusivity & Camera Radius Culling: POM runs ONLY when disp_mode == DISP_MODE_POM (1) and within u_DispMidRadius
    if (has_texture && tex_layer > 0.0) {
        float layer_idx = max(0.0, floor(tex_layer + 0.5));
        float cam_dist = length(u_CameraPos_Time.xyz - v_WorldPos);

        // Deactivated outside medium radius
        if (u_POMEnabled == 1 && disp_mode == DISP_MODE_POM && cam_dist <= u_DispMidRadius) {
            // Per-fragment orthonormal TBN matrix for pristine camera tracking on large ground quads
            vec3 T_frag = normalize(v_TBN[0]);
            vec3 B_frag = normalize(v_TBN[1]);
            vec3 N_frag = normalize(v_TBN[2]);
            mat3 TBN_inv = transpose(mat3(T_frag, B_frag, N_frag));

            vec3 view_world = u_CameraPos_Time.xyz - v_WorldPos;
            vec3 view_ts = normalize(TBN_inv * view_world);
            float pom_height;
            int mat_i = clamp(int(layer_idx), 0, 31);
            float mat_depth = u_MaterialDispDepth[mat_i];
            if (mat_depth <= 0.0) mat_depth = 0.035;
            float effective_scale = mat_depth * u_POMScaleMultiplier;

            // Taper sample count between Near and Mid radius
            float dist_factor = clamp((u_DispMidRadius - cam_dist) / max(u_DispMidRadius - u_DispNearRadius, 0.001), 0.0, 1.0);
            int target_samples = int(mix(float(u_POMMinSamples), float(u_POMMaxSamples), dist_factor));

            final_uv = ParallaxOcclusionMap(geometric_uv, view_ts, layer_idx, effective_scale, target_samples, pom_height);

            // Sun self-shadowing with smooth distance attenuation (eliminates boundary popping)
            if (u_POMSelfShadow == 1 && cam_dist <= u_DispNearRadius) {
                vec3 sun_ts = normalize(TBN_inv * (-u_SunDirection_Intensity.xyz));
                float raw_shadow = POMSelfShadow(final_uv, pom_height, sun_ts, layer_idx, effective_scale);
                float shadow_fade = 1.0 - smoothstep(u_DispNearRadius * 0.70, u_DispNearRadius, cam_dist);
                pom_shadow = mix(1.0, raw_shadow, shadow_fade);
            }
        }

        bool is_chassis_entity = (mat_flags & 8u) != 0u;
        bool is_wheel_entity = (mat_flags & 16u) != 0u;
        bool is_paintable = is_chassis_entity && (v_UV.x < 0.0);

        vec3 Nm = abs(normalize(v_ModelNormal));

        if (is_paintable && u_CarPaintLayer > 0.0) {
            layer_idx = u_CarPaintLayer;
            vec3 p = v_ModelPos;
            sample_uv = (Nm.y > 0.55) ? p.xz * 0.7 : ((Nm.x > 0.55) ? p.zy * 0.7 : p.xy * 0.7);
        } else if (is_wheel_entity) {
            vec3 p = v_ModelPos;
            if (v_UV.x < 0.70) {
                layer_idx = u_CarRimLayer;
            } else {
                layer_idx = u_CarTireLayer;
            }
            sample_uv = p.yz * 1.8 + 0.5;
        } else if (is_chassis_entity) {
            vec2 uv_r = v_UV;
            vec3 p = v_ModelPos;
            bool is_glass = (uv_r.x >= 0.70 && uv_r.x <= 0.74 && uv_r.y >= 0.13 && uv_r.y <= 0.17)
                         || (uv_r.x >= 0.44 && uv_r.x <= 0.48 && uv_r.y >= 0.47 && uv_r.y <= 0.51)
                         || (uv_r.x >= 0.61 && uv_r.x <= 0.64 && uv_r.y >= 0.09 && uv_r.y <= 0.12 && p.y > 0.35)
                         || (uv_r.x >= 0.08 && uv_r.x <= 0.11 && uv_r.y >= 0.88 && uv_r.y <= 0.92 && p.y > 0.35)
                         || (uv_r.x >= 0.23 && uv_r.x <= 0.26 && uv_r.y >= 0.95 && uv_r.y <= 0.99 && p.y > 0.18)
                         || (uv_r.x >= 0.30 && uv_r.x <= 0.34 && uv_r.y >= 0.08 && uv_r.y <= 0.12 && p.y > 0.30)
                         || (p.y > 0.38 && abs(p.z) < 1.4 && abs(p.x) < 0.85 && (Nm.z > 0.35 || Nm.x > 0.85));

            bool is_tail = (p.z > 1.8 && (uv_r.x <= 0.15 || uv_r.y >= 0.80));
            bool is_ind = (p.z < -1.8 && (uv_r.x <= 0.35 || uv_r.x >= 0.85));
            bool is_chrome = (uv_r.x >= 0.63 && uv_r.x <= 0.86 && uv_r.y <= 0.13);

            if (is_glass) {
                layer_idx = u_CarGlassLayer;
                sample_uv = (Nm.z > 0.55) ? p.xy * 1.0 : p.zy * 1.0;
            } else if (is_tail) {
                layer_idx = u_CarTaillightLayer;
                sample_uv = p.xy * 2.0 + 0.5;
            } else if (is_ind) {
                layer_idx = u_CarIndicatorLayer;
                sample_uv = p.xy * 2.0 + 0.5;
            } else if (is_chrome) {
                layer_idx = u_CarChromeLayer;
                sample_uv = (Nm.y > 0.55) ? p.xz * 1.2 : ((Nm.x > 0.55) ? p.zy * 1.2 : p.xy * 1.2);
            } else {
                layer_idx = u_CarInteriorLayer;
                sample_uv = (Nm.y > 0.55) ? p.xz * 1.0 : p.zy * 1.0;
            }
        } else {
            sample_uv = final_uv;
        }

        // Use geometric UV derivatives for mesh textures to prevent POM height-step derivative spikes,
        // while using model-space derivatives for procedural vehicle chassis/wheel triplanar projections.
        vec2 d_uv_dx = (is_chassis_entity || is_wheel_entity) ? dFdx(sample_uv) : dFdx(geometric_uv);
        vec2 d_uv_dy = (is_chassis_entity || is_wheel_entity) ? dFdy(sample_uv) : dFdy(geometric_uv);

        // Sample PBR texture arrays at sample_uv with smooth derivatives to prevent mipmap banding at grazing angles
        vec4 diffuse_sample = textureGrad(u_DiffuseArray, vec3(sample_uv, layer_idx), d_uv_dx, d_uv_dy);
        vec4 arm_sample = textureGrad(u_ARMArray, vec3(sample_uv, layer_idx), d_uv_dx, d_uv_dy);
        ao = arm_sample.r;

        // Use diffuse and ARM textures from the active texture layer
        if (is_paintable) {
            albedo = mat0.rgb;
            roughness = clamp(mat0.a, 0.04, 1.0);
            metallic = clamp(mat1.r, 0.0, 1.0);
        } else {
            albedo = diffuse_sample.rgb;
            roughness = clamp(arm_sample.g, 0.04, 1.0);
            metallic = clamp(arm_sample.b, 0.0, 1.0);
        }

        // Normal mapping via TBN
        vec3 normal_sample = textureGrad(u_NormalArray, vec3(sample_uv, layer_idx), d_uv_dx, d_uv_dy).rgb;
        vec3 tangent_normal = normalize(normal_sample * 2.0 - 1.0);
        N = normalize(v_TBN * tangent_normal);
    }

    // Apply POM self-shadow into AO channel
    ao *= pom_shadow;

    // Specular anti-aliasing: fold unresolved normal-map variance into
    // roughness so sub-pixel normal detail widens the specular lobe instead of
    // aliasing. The variance is the squared screen-space derivative of the
    // shading normal, which is exactly the detail the rasteriser cannot resolve.
    if (u_SpecularAAEnabled == 1) {
        vec3 dnx = dFdx(N);
        vec3 dny = dFdy(N);
        float variance = dot(dnx, dnx) + dot(dny, dny);
        roughness = SpecularAA(roughness, variance, u_SpecularAAStrength);
    }

    // Velocity vector (pure geometric motion in UV space: nominal_curr_uv - nominal_prev_uv)
    // The projection is jittered, so the rasterised UV is offset by -jitter from the
    // nominal position: nominal_uv = rendered_uv + jitter. v_PrevClip already uses the
    // unjittered previous VP, so prev_uv is nominal and needs no correction.
    float curr_inv_w = 1.0 / max(v_CurrClip.w, 1e-6);
    float prev_inv_w = 1.0 / max(v_PrevClip.w, 1e-6);
    vec2 curr_uv = (v_CurrClip.xy * curr_inv_w) * 0.5 + 0.5 + u_ScreenSize_Jitter.zw;
    vec2 prev_uv = (v_PrevClip.xy * prev_inv_w) * 0.5 + 0.5;
    vec2 velocity = curr_uv - prev_uv;

    // Pack into MRT outputs
    out_AlbedoRoughness = vec4(albedo, roughness);
    out_NormalMetallic = vec4(OctahedralEncode(N), metallic, ao);
    // Opaque geometry is fully reliable: reactive mask 0 means "accumulate
    // history normally". Transparent passes (particles, water, decals) write a
    // non-zero mask into this channel afterwards.
    out_Velocity = vec4(velocity, 0.0, 1.0);
    out_DispInfo = vec4(sample_uv, tex_layer, float(disp_mode));
    out_SurfaceID = float(v_EntityID + 1u);

    // Stage 12.6 (repaired): transmissive surfaces must NOT occupy the opaque
    // G-buffer when the dedicated transmission path is active. If they did, the
    // refraction tracer would read the glass's own depth and the composite would
    // sample scene colour that already contains the glass, producing obvious
    // self-refraction. Discarding here leaves the opaque background depth/colour
    // intact behind the glass. The transmissive surface is rendered separately
    // into the transmission attributes (see the transmission pass).
    if (u_TransmissiveExcluded == 1 && (mat_flags & 32u) != 0u) {
        discard;
    }
}
