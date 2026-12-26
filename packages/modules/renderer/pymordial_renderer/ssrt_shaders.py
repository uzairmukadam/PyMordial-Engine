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

# Maximum number of Hi-Z mip textures exposed to the shader sampler array.
# The renderer binds one independent render-target texture per mip.
SSRT_HIZ_MAX_MIPS = 16

# --------------------------------------------------------------------------- #
# Shared SSRT common utilities (no version directive - included by caller)
# --------------------------------------------------------------------------- #

SSRT_COMMON = r"""
// One Hi-Z mip texture per array element (bound by the renderer). Mip 0 is
// full render resolution; each subsequent element is the conservative
// min-depth reduction at half resolution.
uniform sampler2D u_HiZ[16];

// Depth convention: window-space depth from the depth buffer (0..1). For a
// perspective projection it is non-linear, so reconstruct view-space position
// with the inverse projection and convert to linear view depth before applying
// world-space tolerances.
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

// Project a world position to window depth (0..1, matching the depth buffer).
float ssrt_world_depth(vec3 world_pos, mat4 view_projection) {
    vec4 clip = view_projection * vec4(world_pos, 1.0);
    if (abs(clip.w) < 1e-6) {
        return 1.0;
    }
    return clamp((clip.z / clip.w) * 0.5 + 0.5, 0.0, 1.0);
}

// Convert a window-space depth value (as stored in the depth buffer) to
// positive linear view-space distance from the camera. Projected depth is
// non-linear, so hit tolerances such as hit_thickness must be compared in
// linear space; otherwise near/far compression makes the tolerance span many
// world units and rays immediately self-intersect the surface they start on.
float ssrt_linear_depth(float depth, mat4 inv_projection) {
    vec4 view = inv_projection * vec4(0.0, 0.0, depth * 2.0 - 1.0, 1.0);
    if (abs(view.w) > 1e-6) {
        view = view / view.w;
    }
    return -view.z;
}

// Linear view-space depth (positive distance along the camera forward axis)
// of a world-space point.
float ssrt_world_linear_depth(vec3 world_pos, mat4 view_projection, mat4 inv_projection) {
    return ssrt_linear_depth(ssrt_world_depth(world_pos, view_projection), inv_projection);
}

// Sample conservative depth from the selected Hi-Z mip texture.
// Each mip is a separate base-level texture, so UV is already normalized to
// the mip and textureLod is used with level 0 on the selected array element.
float ssrt_hiz_sample(vec2 uv, int level, int mip_count) {
    int l = clamp(level, 0, max(mip_count - 1, 0));
    return textureLod(u_HiZ[l], clamp(uv, vec2(0.0), vec2(1.0)), 0.0).r;
}

// Stable spatial jitter: golden-ratio spiral, bounded to [-0.5, 0.5] in UV.
// Deterministic, no temporal history, neighboring pixels have different phase.
vec2 ssrt_jitter(vec2 uv, vec2 inv_screen_size, float strength) {
    vec2 pixel = uv / inv_screen_size; // pixel coords
    float i = dot(pixel, vec2(127.0, 311.0));
    float u = fract(i * 0.618033988749895);
    float v = fract(i * 1.618033988749895);
    vec2 jitter = vec2(u - 0.5, v - 0.5);
    return jitter * strength * inv_screen_size;
}

// Deterministic per-pixel hash in [0, 1) used to rotate the sampling pattern
// per pixel so neighboring pixels do not share identical ray directions.
float ssrt_hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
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
    int max_steps,
    float max_distance,
    float start_bias,
    float hit_thickness,
    int refinement_steps,
    float hierarchy_mip_bias,
    float jitter_strength,
    vec2 inv_screen_size,
    mat4 inv_projection,
    mat4 inv_view,
    mat4 view_projection,
    sampler2D depth_tex,
    sampler2D normal_tex,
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

    vec3 dir = normalize(direction);
    vec2 jitter = ssrt_jitter(origin_uv, inv_screen_size, jitter_strength);
    vec2 origin_uv_jittered = clamp(origin_uv + jitter, vec2(0.0), vec2(1.0));

    // Start slightly off the surface to avoid self-intersection. The ray is
    // marched coherently in world space and projected into screen space each
    // step so origin, direction and hit positions all share world space.
    float min_self_dist = max(start_bias * 2.0, 0.002);
    float base_step = max(max_distance / max(float(max_steps), 1.0), 0.0001);
    vec3 prev_pos = origin_position + dir * max(start_bias, 0.0001);
    vec3 pos = prev_pos + dir * base_step;

    for (int s = 0; s < max_steps; s++) {
        hit.travel_steps = s + 1;

        float travel = length(pos - origin_position);
        if (travel > max_distance) {
            break;
        }

        vec4 clip = view_projection * vec4(pos, 1.0);
        if (clip.w <= 1e-6) {
            break; // behind the camera -> exit/miss
        }
        vec2 uv = (clip.xy / clip.w) * 0.5 + 0.5;
        if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
            break; // left the screen -> exit/miss
        }

        float ray_depth = clamp((clip.z / clip.w) * 0.5 + 0.5, 0.0, 1.0);
        float ray_linear = ssrt_linear_depth(ray_depth, inv_projection);

        // Select hierarchy level based on distance (coarser farther away),
        // adjusted by the configured mip bias.
        float level_f = travel * 0.1 + hierarchy_mip_bias;
        int level = int(clamp(level_f, 0.0, float(max(hiz_mip_count - 1, 0))));

        // Read conservative minimum depth from Hi-Z at this level.
        float mip_depth = ssrt_hiz_sample(uv, level, hiz_mip_count);
        hit.coarse_tests++;

        // Conservative reject: ray depth in front of the cell's nearest
        // surface means the cell is empty and can be skipped.
        //
        // The comparison must be done in linear view-space depth, not window
        // depth. Window depth is non-linear: with a typical near/far range
        // (e.g. 0.1 / 1000) a fixed window-space epsilon (0.001) spans tens of
        // world units, so the hierarchy would almost never skip and the trace
        // would degrade into a naive max-step march. Convert the Hi-Z minimum
        // to linear space and use a small world-space epsilon instead.
        float mip_linear = ssrt_linear_depth(mip_depth, inv_projection);
        if (ray_linear < mip_linear - hit_thickness) {
            hit.hierarchy_skips++;
            float advance = base_step * pow(2.0, float(level));
            prev_pos = pos;
            pos += dir * advance;
            continue;
        }

        // Possible intersection — refine to full resolution.
        hit.fine_tests++;

        float full_depth = texture(depth_tex, uv).r;
        if (full_depth <= 0.0) {
            break; // invalid depth -> miss
        }
        if (full_depth >= 1.0) {
            prev_pos = pos;
            pos += dir * base_step;
            continue; // background cell -> keep marching
        }

        float scene_linear = ssrt_linear_depth(full_depth, inv_projection);
        float prev_ray_linear = ssrt_world_linear_depth(
            prev_pos, view_projection, inv_projection
        );
        if (travel > min_self_dist &&
            ray_linear >= scene_linear - hit_thickness &&
            prev_ray_linear <= scene_linear + hit_thickness) {
            // Candidate crossing — bounded binary refinement between the
            // previous and current ray positions.
            vec3 lo_pos = prev_pos;
            vec3 hi_pos = pos;
            vec2 best_uv = uv;
            float best_depth = full_depth;
            vec3 best_pos = pos;

            for (int r = 0; r < refinement_steps; r++) {
                vec3 mid_pos = 0.5 * (lo_pos + hi_pos);
                vec2 mid_uv = ssrt_world_to_uv(mid_pos, view_projection);
                if (mid_uv.x < 0.0 || mid_uv.x > 1.0 ||
                    mid_uv.y < 0.0 || mid_uv.y > 1.0) {
                    break;
                }
                float mid_scene_depth = texture(depth_tex, mid_uv).r;
                if (mid_scene_depth <= 0.0 || mid_scene_depth >= 1.0) {
                    break;
                }
                float mid_ray_linear = ssrt_world_linear_depth(
                    mid_pos, view_projection, inv_projection
                );
                float mid_scene_linear = ssrt_linear_depth(mid_scene_depth, inv_projection);
                if (mid_ray_linear >= mid_scene_linear) {
                    hi_pos = mid_pos;
                    best_uv = mid_uv;
                    best_depth = mid_scene_depth;
                    best_pos = mid_pos;
                } else {
                    lo_pos = mid_pos;
                }
            }

            vec3 hit_view = ssrt_depth_to_view(best_uv, best_depth, inv_projection);
            vec3 hit_world = ssrt_view_to_world(hit_view, inv_view);
            hit.valid = true;
            hit.hit_uv = best_uv;
            hit.hit_depth = best_depth;
            hit.hit_position = hit_world;
            hit.distance = length(hit_world - origin_position);

            vec3 raw_n = texture(normal_tex, best_uv).rgb * 2.0 - 1.0;
            vec3 n = dot(raw_n, raw_n) > 1e-6 ? normalize(raw_n) : -dir;
            float edge_dist = min(
                min(best_uv.x, 1.0 - best_uv.x),
                min(best_uv.y, 1.0 - best_uv.y)
            );
            // Depth tolerance reflects both the configured surface thickness
            // and the binary refinement resolution (in linear world units).
            float depth_tolerance = max(
                hit_thickness,
                base_step / max(pow(2.0, float(refinement_steps)), 1.0)
            );
            float hit_depth_diff = abs(
                ssrt_world_linear_depth(best_pos, view_projection, inv_projection) -
                ssrt_linear_depth(best_depth, inv_projection)
            );
            hit.confidence = ssrt_confidence(
                hit.distance,
                max_distance,
                hit_depth_diff,
                depth_tolerance,
                edge_dist,
                0.5,
                dot(-dir, n)
            );
            return hit;
        }

        // Not yet at surface — advance.
        prev_pos = pos;
        pos += dir * base_step;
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
// `phase` rotates the sample sequence per pixel so neighboring pixels do not
// share the same ray directions (reduces banding with a small ray budget).
//
// Uses the R2 low-discrepancy sequence (two independent irrational
// increments). Using 1.618 with 0.618 as the two coordinates would collapse
// the samples onto a 1-D spiral because fract(i * 1.618) == fract(i * 0.618),
// producing a visible fixed dotted/dashed pattern across the screen.
vec3 ssrt_hemisphere_sample(int index, int total, vec3 normal, float phase) {
    float u = fract(0.5 + float(index) * 0.7548776662466927 + phase);
    float v = fract(0.5 + float(index) * 0.5698402909980532 + phase * 0.7548776662466927);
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
    vec3 origin_position,
    float max_distance,
    int sample_count,
    int max_steps,
    float start_bias,
    float hit_thickness,
    int refinement_steps,
    float hierarchy_mip_bias,
    float jitter_strength,
    vec2 inv_screen_size,
    mat4 inv_projection,
    mat4 inv_view,
    mat4 view_projection,
    sampler2D depth_tex,
    sampler2D normal_tex,
    int hiz_mip_count,
    sampler2D radiance_tex,
    float indirect_multiplier,
    float visibility_distance
) {
    SSRTDiffuseResult result;
    result.radiance = vec3(0.0);
    result.visibility = 1.0;
    result.valid_hits = 0;
    result.confidence = 0.0;

    vec3 n = normalize(normal);

    float total_radiance_w = 0.0;
    float occlusion_num = 0.0;
    float total_conf = 0.0;
    int hits = 0;

    // Per-pixel rotation of the hemisphere sample pattern (hash of the pixel
    // coordinate) so adjacent pixels use different directions.
    vec2 pixel = uv / inv_screen_size;
    float phase = ssrt_hash12(pixel);

    for (int i = 0; i < sample_count; i++) {
        vec3 sample_dir = ssrt_hemisphere_sample(i, sample_count, n, phase);

        SSRTHit hit = ssrt_trace(
            uv, depth, origin_position, sample_dir,
            max_steps, max_distance,
            start_bias, hit_thickness,
            refinement_steps, hierarchy_mip_bias, jitter_strength,
            inv_screen_size, inv_projection, inv_view, view_projection,
            depth_tex, normal_tex, hiz_mip_count
        );

        if (hit.valid && hit.confidence > 0.15) {
            vec3 incoming = texture(radiance_tex, hit.hit_uv).rgb;
            vec3 hit_dir = normalize(hit.hit_position - origin_position);
            float cos_term = max(dot(n, hit_dir), 0.0);
            float dist_att = 1.0 - clamp(hit.distance / max_distance, 0.0, 1.0);
            float weight = cos_term * dist_att * hit.confidence;

            result.radiance += incoming * weight;
            total_radiance_w += weight;

            // Visibility for AO: closer hits = more occlusion. Uses the AO
            // radius so GI and AO can share the same traced rays.
            float vis = 1.0 - clamp(hit.distance / max(visibility_distance, 1e-4), 0.0, 1.0);
            occlusion_num += vis * hit.confidence;
            total_conf += hit.confidence;
            hits++;
        }
    }

    if (hits > 0) {
        result.radiance = total_radiance_w > 1e-4
            ? (result.radiance / total_radiance_w) * indirect_multiplier
            : vec3(0.0);
        result.visibility = clamp(1.0 - occlusion_num / max(total_conf, 0.001), 0.0, 1.0);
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
    vec3 origin_position,
    float roughness,
    float max_distance,
    int max_steps,
    float confidence_threshold,
    float edge_fade,
    float start_bias,
    float hit_thickness,
    int refinement_steps,
    float hierarchy_mip_bias,
    float jitter_strength,
    vec2 inv_screen_size,
    mat4 inv_projection,
    mat4 inv_view,
    mat4 view_projection,
    sampler2D depth_tex,
    sampler2D normal_tex,
    int hiz_mip_count,
    sampler2D radiance_tex
) {
    SSRTSSRResult result;
    result.reflection_radiance = vec3(0.0);
    result.confidence = 0.0;
    result.valid = false;

    vec3 n = normalize(normal);
    vec3 v = normalize(view_direction); // surface -> viewer

    // Reflect the incident view direction (-v) around the surface normal.
    vec3 reflect_dir = normalize(reflect(-v, n));

    // Roughness-influenced spread.
    float spread = roughness * 0.5;
    vec3 ray_dir = reflect_dir;
    if (spread > 0.001) {
        vec2 jitter = ssrt_jitter(uv, inv_screen_size, spread);
        vec3 perturb = vec3(jitter, 0.0) * 0.3;
        ray_dir = normalize(reflect_dir + perturb);
    }

    SSRTHit hit = ssrt_trace(
        uv, depth, origin_position, ray_dir,
        max_steps, max_distance,
        start_bias, hit_thickness,
        refinement_steps, hierarchy_mip_bias, jitter_strength,
        inv_screen_size, inv_projection, inv_view, view_projection,
        depth_tex, normal_tex, hiz_mip_count
    );

    if (hit.valid && hit.confidence > confidence_threshold) {
        vec3 radiance = texture(radiance_tex, hit.hit_uv).rgb;
        float edge_factor = clamp(
            min(min(hit.hit_uv.x, 1.0 - hit.hit_uv.x), min(hit.hit_uv.y, 1.0 - hit.hit_uv.y)) / edge_fade,
            0.0, 1.0
        );
        float conf = hit.confidence * edge_factor;
        float rough_att = 1.0 - roughness * 0.3;

        // Store un-premultiplied radiance; composition blends using confidence in .a.
        result.reflection_radiance = radiance * rough_att;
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
    vec3 origin_position,
    float ior,
    float thickness,
    vec3 absorption_color,
    float absorption_distance,
    float roughness,
    float max_distance,
    int max_steps,
    float start_bias,
    float hit_thickness,
    int refinement_steps,
    float hierarchy_mip_bias,
    float jitter_strength,
    vec2 inv_screen_size,
    mat4 inv_projection,
    mat4 inv_view,
    mat4 view_projection,
    sampler2D depth_tex,
    sampler2D normal_tex,
    int hiz_mip_count,
    sampler2D radiance_tex
) {
    SSRTRefractionResult result;
    result.refracted_radiance = vec3(0.0);
    result.confidence = 0.0;
    result.valid = false;
    result.total_internal_reflection = false;

    vec3 n_geom = normalize(normal);
    vec3 v = normalize(view_direction); // surface -> viewer

    // Determine entry vs exit interface from the surface normal orientation.
    // Front-facing (viewer on the positive normal side) enters the material;
    // back-facing exits from material to air.
    bool entering = dot(v, n_geom) >= 0.0;
    vec3 n = entering ? n_geom : -n_geom;
    float eta = entering ? (1.0 / max(ior, 0.0001)) : max(ior, 0.0001);
    float cos_i = clamp(dot(n, v), 0.0, 1.0);
    float sin_t2 = eta * eta * (1.0 - cos_i * cos_i);

    if (sin_t2 > 1.0) {
        result.total_internal_reflection = true;
        return result;
    }

    float cos_t = sqrt(max(0.0, 1.0 - sin_t2));
    // Incident direction is -v; refract it through the oriented normal.
    vec3 refract_dir = -eta * v + (eta * cos_i - cos_t) * n;
    refract_dir = normalize(refract_dir);

    // Roughness-influenced spread for rough transmission.
    float spread = roughness * 0.4;
    if (spread > 0.001) {
        vec2 jitter = ssrt_jitter(uv, inv_screen_size, spread);
        vec3 perturb = vec3(jitter, 0.0) * 0.3;
        refract_dir = normalize(refract_dir + perturb);
    }

    SSRTHit hit = ssrt_trace(
        uv, depth, origin_position, refract_dir,
        max_steps, max_distance,
        start_bias, hit_thickness,
        refinement_steps, hierarchy_mip_bias, jitter_strength,
        inv_screen_size, inv_projection, inv_view, view_projection,
        depth_tex, normal_tex, hiz_mip_count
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

    // Store un-premultiplied radiance; composition blends using confidence in .a.
    result.refracted_radiance = radiance * attenuation;
    result.confidence = conf;
    result.valid = true;

    return result;
}
"""

__all__ = [
    "SSRT_HIZ_MAX_MIPS",
    "SSRT_COMMON",
    "SSRT_TRAVERSAL",
    "SSRT_DIFFUSE",
    "SSRT_SPECULAR",
    "SSRT_REFRACTION",
]
