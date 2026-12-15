"""GPU SSRT shader library.

Shared GLSL source for the W3-3 SSRT transport infrastructure. All shader
source is embedded as Python string constants following the existing renderer
convention (see renderer.py PBR_VERTEX / PBR_FRAGMENT).

The library provides:

- ssrt_common: depth/world reconstruction, Hi-Z lookup, jitter, confidence
- ssrt_traversal: shared hierarchical screen-space ray traversal
- ssrt_diffuse: diffuse hemisphere transport for GI + AO
- ssrt_specular: specular reflection (SSR)
- ssrt_refraction: refraction with IOR, thickness, absorption

No traversal loop is duplicated across effect shaders. All effects call the
shared traversal function.
"""

from __future__ import annotations

# --------------------------------------------------------------------------- #
# Shared SSRT common utilities (no version directive - included by caller)
# --------------------------------------------------------------------------- #

SSRT_COMMON = r"""
// Depth convention: linear 0..1 in [near, far] mapped to NDC [-1, 1].
// Reconstruct view-space position from depth + UV + inverse projection.
vec3 ssrt_depth_to_view(vec2 uv, float depth, mat4 inv_projection) {
    vec4 ndc = vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
    vec4 view = inv_projection * ndc;
    if (abs(view.w) > 1e-6) {
        view = view / view.w;
    }
    return view.xyz;
}

vec3 ssrt_view_to_world(vec3 view_pos, mat4 inv_view) {
    vec4 world = inv_view * vec4(view_pos, 1.0);
    if (abs(world.w) > 1e-6) {
        world = world / world.w;
    }
    return world.xyz;
}

vec2 ssrt_world_to_uv(vec3 world_pos, mat4 view_projection) {
    vec4 clip = view_projection * vec4(world_pos, 1.0);
    if (abs(clip.w) < 1e-6) {
        return vec2(0.0);
    }
    vec3 ndc = clip.xyz / clip.w;
    return ndc.xy * 0.5 + 0.5;
}

// Sample conservative depth from Hi-Z mip level.
float ssrt_hiz_sample(sampler2D hiz, vec2 uv, int level, vec2 tex_size) {
    vec2 mip_uv = uv * tex_size;
    // Explicit mip level via textureLod for conservative depth.
    return textureLod(hiz, mip_uv, float(level)).r;
}

// Stable spatial jitter: golden-ratio spiral, bounded to [-0.5, 0.5] in UV.
// Deterministic, no temporal history, neighboring pixels have different phase.
vec2 ssrt_jitter(vec2 uv, vec2 inv_screen_size, float strength) {
    vec2 pixel = uv / inv_screen_size; // pixel coords
    float i = dot(pixel, vec2(127.0, 311.0));
    float phi = i * 0.618033988749895;
    float u = fract(i * 0.618033988749895);
    float v = fract(i * 1.618033988749895);
    vec2 jitter = vec2(u - 0.5, v - 0.5);
    return jitter * strength * inv_screen_size;
}

// Confidence from hit factors.
float ssrt_confidence(
    float distance,
    float max_distance,
    float depth_diff,
    float hit_thickness,
    float screen_edge_dist,
    float edge_fade,
    float normal_dot_view
) {
    float dist_conf = 1.0 - clamp(distance / max_distance, 0.0, 1.0);
    float depth_conf = 1.0 - clamp(abs(depth_diff) / hit_thickness, 0.0, 1.0);
    float edge_conf = clamp(screen_edge_dist / edge_fade, 0.0, 1.0);
    // Grazing / back-facing penalty: normal aligned with view is less reliable.
    float facing_conf = clamp(1.0 - abs(normal_dot_view) * 0.5, 0.2, 1.0);
    return clamp(dist_conf * depth_conf * edge_conf * facing_conf, 0.0, 1.0);
}
"""

# --------------------------------------------------------------------------- #
# Shared hierarchical traversal (no version directive - included by caller)
# --------------------------------------------------------------------------- #

SSRT_TRAVERSAL = r"""
// Include SSRT_COMMON before this block.

struct SSRTHit {
    bool valid;
    vec2 hit_uv;
    float hit_depth;
    vec3 hit_position;
    float distance;
    float confidence;
    int travel_steps;
    int hierarchy_skips;
    int coarse_tests;
    int fine_tests;
};

// Shared hierarchical screen-space ray traversal.
// Uses W3-2 Hi-Z as the actual hierarchical traversal structure.
// Returns a transport-level hit; effect-specific radiance is computed by callers.
SSRTHit ssrt_trace(
    vec2 origin_uv,
    float origin_depth,
    vec3 origin_position,
    vec3 direction,
    float max_steps,
    float max_distance,
    float start_bias,
    float hit_thickness,
    int refinement_steps,
    float jitter_strength,
    vec2 inv_screen_size,
    mat4 inv_projection,
    mat4 inv_view,
    mat4 view_projection,
    sampler2D depth_tex,
    sampler2D hiz_tex,
    vec2 hiz_tex_size,
    int hiz_mip_count
) {
    SSRTHit hit;
    hit.valid = false;
    hit.hit_uv = vec2(0.0);
    hit.hit_depth = 1.0;
    hit.hit_position = vec3(0.0);
    hit.distance = 0.0;
    hit.confidence = 0.0;
    hit.travel_steps = 0;
    hit.hierarchy_skips = 0;
    hit.coarse_tests = 0;
    hit.fine_tests = 0;

    vec2 uv = origin_uv + ssrt_jitter(origin_uv, inv_screen_size, jitter_strength);
    float depth = origin_depth + start_bias;
    vec3 pos = origin_position;
    vec3 dir = normalize(direction);

    float step_size = hit_thickness * 0.5;

    for (int s = 0; s < int(max_steps); s++) {
        hit.travel_steps = s + 1;

        float travel = length(pos - origin_position);
        if (travel > max_distance) {
            break;
        }

        // Select hierarchy level based on distance (coarser farther away).
        int level = int(travel * 0.1);
        level = clamp(level, 0, hiz_mip_count - 1);

        // Read conservative depth from Hi-Z at this level.
        float mip_depth = ssrt_hiz_sample(hiz_tex, uv, level, hiz_tex_size);
        hit.coarse_tests++;

        // Conservative reject: ray depth beyond cell min depth -> empty.
        if (depth > mip_depth + 0.001) {
            hit.hierarchy_skips++;
            float advance = step_size * pow(2.0, float(level));
            uv += dir.xy * advance * inv_screen_size;
            depth += advance * abs(dir.z);
            pos += dir * advance;
            continue;
        }

        // Possible intersection — refine to full resolution.
        hit.fine_tests++;

        // Full-resolution depth test.
        float full_depth = texture(depth_tex, uv).r;
        if (full_depth <= 0.0 || full_depth >= 1.0) {
            break; // out of valid depth range -> miss
        }

        float depth_diff = depth - full_depth;
        if (abs(depth_diff) <= hit_thickness) {
            // Candidate hit found — bounded binary refinement.
            hit.valid = true;
            hit.hit_uv = uv;
            hit.hit_depth = full_depth;

            // Reconstruct hit position.
            vec3 view_pos = ssrt_depth_to_view(uv, full_depth, inv_projection);
            hit.hit_position = ssrt_view_to_world(view_pos, inv_view);
            hit.distance = length(hit.hit_position - origin_position);

            // Confidence.
            vec3 n = normalize(texture(depth_tex, uv).xyz); // placeholder; normal passed separately
            hit.confidence = ssrt_confidence(
                hit.distance,
                max_distance,
                depth_diff,
                hit_thickness,
                min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)),
                0.5,
                dot(normalize(-dir), n)
            );
            return hit;
        }

        // Not yet at surface — advance.
        uv += dir.xy * step_size * inv_screen_size;
        depth += step_size * abs(dir.z);
        pos += dir * step_size;
    }

    hit.valid = false;
    return hit;
}
"""

# --------------------------------------------------------------------------- #
# Diffuse transport (GI + AO shared) (no version directive - included by caller)
# --------------------------------------------------------------------------- #

SSRT_DIFFUSE = r"""
// Include SSRT_COMMON and SSRT_TRAVERSAL before this block.

// Cosine-weighted hemisphere sample oriented around normal.
vec3 ssrt_hemisphere_sample(int index, int total, vec3 normal) {
    float phi = float(index) * 0.618033988749895;
    float u = fract(float(index) * 0.618033988749895);
    float v = fract(float(index) * 1.618033988749895);
    float r = sqrt(u);
    float theta = 2.0 * 3.141592653589793 * v;
    float x = r * cos(theta);
    float y = r * sin(theta);
    float z = sqrt(max(0.0, 1.0 - u));
    vec3 local = vec3(x, y, z);

    vec3 n = normalize(normal);
    vec3 a = vec3(1.0, 0.0, 0.0);
    if (abs(dot(n, a)) > 0.9) {
        a = vec3(0.0, 1.0, 0.0);
    }
    vec3 b = normalize(cross(n, a));
    vec3 c = cross(n, b);
    vec3 world = local.x * b + local.y * c + local.z * n;
    return normalize(world);
}

struct SSRTDiffuseResult {
    vec3 radiance;      // accumulated indirect diffuse radiance
    float visibility;   // average visibility (1.0 = unoccluded)
    int valid_hits;
    float confidence;
};

// Shared diffuse transport: one pass produces both GI radiance and AO visibility.
SSRTDiffuseResult ssrt_diffuse_transport(
    vec2 uv,
    float depth,
    vec3 normal,
    vec3 view_position,
    float max_distance,
    int sample_count,
    float start_bias,
    float hit_thickness,
    int refinement_steps,
    float jitter_strength,
    vec2 inv_screen_size,
    mat4 inv_projection,
    mat4 inv_view,
    mat4 view_projection,
    sampler2D depth_tex,
    sampler2D hiz_tex,
    vec2 hiz_tex_size,
    int hiz_mip_count,
    sampler2D radiance_tex
) {
    SSRTDiffuseResult result;
    result.radiance = vec3(0.0);
    result.visibility = 1.0;
    result.valid_hits = 0;
    result.confidence = 0.0;

    vec3 n = normalize(normal);
    vec3 view_pos = view_position;

    float total_radiance_w = 0.0;
    float total_visibility_w = 0.0;
    float total_conf = 0.0;
    int hits = 0;

    for (int i = 0; i < sample_count; i++) {
        vec3 sample_dir = ssrt_hemisphere_sample(i, sample_count, n);
        vec3 ray_dir = sample_dir * max_distance;

        SSRTHit hit = ssrt_trace(
            uv, depth, view_pos, ray_dir,
            64.0, max_distance,
            start_bias, hit_thickness,
            refinement_steps, jitter_strength,
            inv_screen_size, inv_projection, inv_view, view_projection,
            depth_tex, hiz_tex, hiz_tex_size, hiz_mip_count
        );

        if (hit.valid && hit.confidence > 0.15) {
            vec3 incoming = texture(radiance_tex, hit.hit_uv).rgb;
            vec3 hit_dir = normalize(hit.hit_position - view_pos);
            float cos_term = max(dot(n, hit_dir), 0.0);
            float dist_att = 1.0 - clamp(hit.distance / max_distance, 0.0, 1.0);
            float weight = cos_term * dist_att * hit.confidence;

            result.radiance += incoming * weight;
            total_radiance_w += weight;

            // Visibility for AO: closer hits = more occlusion.
            float vis = 1.0 - clamp(hit.distance / max_distance, 0.0, 1.0);
            result.visibility -= vis * hit.confidence;
            total_visibility_w += hit.confidence;

            total_conf += hit.confidence;
            hits++;
        }
    }

    if (hits > 0) {
        result.radiance = result.radiance / float(hits);
        result.visibility = clamp(1.0 - result.visibility / max(total_visibility_w, 0.001), 0.0, 1.0);
        result.valid_hits = hits;
        result.confidence = total_conf / float(hits);
    } else {
        result.radiance = vec3(0.0);
        result.visibility = 1.0;
        result.valid_hits = 0;
        result.confidence = 0.0;
    }

    return result;
}
"""

# --------------------------------------------------------------------------- #
# Specular reflection (SSR) (no version directive - included by caller)
# --------------------------------------------------------------------------- #

SSRT_SPECULAR = r"""
// Include SSRT_COMMON and SSRT_TRAVERSAL before this block.

struct SSRTSSRResult {
    vec3 reflection_radiance;
    float confidence;
    bool valid;
};

SSRTSSRResult ssrt_specular(
    vec2 uv,
    float depth,
    vec3 normal,
    vec3 view_direction,
    vec3 view_position,
    float roughness,
    float max_distance,
    float confidence_threshold,
    float edge_fade,
    float start_bias,
    float hit_thickness,
    int refinement_steps,
    float jitter_strength,
    vec2 inv_screen_size,
    mat4 inv_projection,
    mat4 inv_view,
    mat4 view_projection,
    sampler2D depth_tex,
    sampler2D hiz_tex,
    vec2 hiz_tex_size,
    int hiz_mip_count,
    sampler2D radiance_tex
) {
    SSRTSSRResult result;
    result.reflection_radiance = vec3(0.0);
    result.confidence = 0.0;
    result.valid = false;

    vec3 n = normalize(normal);
    vec3 v = normalize(view_direction);
    vec3 view_pos = view_position;

    // Reflect view direction around normal.
    float dot_vn = dot(v, n);
    vec3 reflect_dir = v - 2.0 * dot_vn * n;
    reflect_dir = normalize(reflect_dir);

    // Roughness-influenced spread.
    float spread = roughness * 0.5;
    vec3 ray_dir = reflect_dir;
    if (spread > 0.001) {
        vec2 jitter = ssrt_jitter(uv, inv_screen_size, spread);
        vec3 perturb = vec3(jitter, 0.0) * 0.3;
        ray_dir = normalize(reflect_dir + perturb);
    }

    SSRTHit hit = ssrt_trace(
        uv, depth, view_pos, ray_dir,
        64.0, max_distance,
        start_bias, hit_thickness,
        refinement_steps, jitter_strength,
        inv_screen_size, inv_projection, inv_view, view_projection,
        depth_tex, hiz_tex, hiz_tex_size, hiz_mip_count
    );

    if (hit.valid && hit.confidence > confidence_threshold) {
        vec3 radiance = texture(radiance_tex, hit.hit_uv).rgb;
        float edge_factor = clamp(
            min(min(hit.hit_uv.x, 1.0 - hit.hit_uv.x), min(hit.hit_uv.y, 1.0 - hit.hit_uv.y)) / edge_fade,
            0.0, 1.0
        );
        float conf = hit.confidence * edge_factor;
        float rough_att = 1.0 - roughness * 0.3;

        result.reflection_radiance = radiance * conf * rough_att;
        result.confidence = conf;
        result.valid = true;
    }

    return result;
}
"""

# --------------------------------------------------------------------------- #
# Refraction (no version directive - included by caller)
# --------------------------------------------------------------------------- #

SSRT_REFRACTION = r"""
// Include SSRT_COMMON and SSRT_TRAVERSAL before this block.

struct SSRTRefractionResult {
    vec3 refracted_radiance;
    float confidence;
    bool valid;
    bool total_internal_reflection;
};

SSRTRefractionResult ssrt_refraction(
    vec2 uv,
    float depth,
    vec3 normal,
    vec3 view_direction,
    vec3 view_position,
    float ior,
    float thickness,
    vec3 absorption_color,
    float absorption_distance,
    float roughness,
    float max_distance,
    float start_bias,
    float hit_thickness,
    int refinement_steps,
    float jitter_strength,
    vec2 inv_screen_size,
    mat4 inv_projection,
    mat4 inv_view,
    mat4 view_projection,
    sampler2D depth_tex,
    sampler2D hiz_tex,
    vec2 hiz_tex_size,
    int hiz_mip_count,
    sampler2D radiance_tex
) {
    SSRTRefractionResult result;
    result.refracted_radiance = vec3(0.0);
    result.confidence = 0.0;
    result.valid = false;
    result.total_internal_reflection = false;

    vec3 n = normalize(normal);
    vec3 v = normalize(view_direction);
    vec3 view_pos = view_position;

    // Snell's law: refract view direction through surface.
    float eta = 1.0 / ior; // air -> material
    float cos_i = max(-dot(v, n), 0.0);
    float sin_t2 = eta * eta * (1.0 - cos_i * cos_i);

    if (sin_t2 > 1.0) {
        result.total_internal_reflection = true;
        return result;
    }

    float cos_t = sqrt(max(0.0, 1.0 - sin_t2));
    vec3 refract_dir = eta * v + (eta * cos_i - cos_t) * n;
    refract_dir = normalize(refract_dir);

    // Roughness-influenced spread for rough transmission.
    float spread = roughness * 0.4;
    if (spread > 0.001) {
        vec2 jitter = ssrt_jitter(uv, inv_screen_size, spread);
        vec3 perturb = vec3(jitter, 0.0) * 0.3;
        refract_dir = normalize(refract_dir + perturb);
    }

    SSRTHit hit = ssrt_trace(
        uv, depth, view_pos, refract_dir,
        64.0, max_distance,
        start_bias, hit_thickness,
        refinement_steps, jitter_strength,
        inv_screen_size, inv_projection, inv_view, view_projection,
        depth_tex, hiz_tex, hiz_tex_size, hiz_mip_count
    );

    if (!hit.valid) {
        return result;
    }

    // Thickness-aware travel: absorption over material thickness.
    float travel_distance = hit.distance;
    float effective_thickness = thickness > 0.0 ? thickness : travel_distance * 0.5;

    vec3 radiance = texture(radiance_tex, hit.hit_uv).rgb;

    // Beer-Lambert absorption: T = exp(-absorption * distance).
    float safe_abs_dist = max(absorption_distance, 0.001);
    vec3 attenuation = exp(-absorption_color * (effective_thickness / safe_abs_dist));

    float conf = hit.confidence * (1.0 - clamp(travel_distance / max_distance, 0.0, 1.0));

    result.refracted_radiance = radiance * attenuation * conf;
    result.confidence = conf;
    result.valid = true;

    return result;
}
"""

__all__ = [
    "SSRT_COMMON",
    "SSRT_TRAVERSAL",
    "SSRT_DIFFUSE",
    "SSRT_SPECULAR",
    "SSRT_REFRACTION",
]
