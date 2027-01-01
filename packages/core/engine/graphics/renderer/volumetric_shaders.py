"""W3-4 GPU shader library for volumetric media and particles.

Shared GLSL source (no #version directive — prepended by each pass).
Provides:

- vol_common: froxel coordinate/world reconstruction, optical model,
  Henyey-Greenstein phase function, extinction/transmittance
- vol_density: density source evaluation (global, height, local, procedural)
- vol_light: directional/point/spot light injection with shadow visibility
- vol_integration: front-to-back volumetric integration
- vol_composition: depth-aware composition with OpaqueHDR + SceneDepth
- particles_common: particle buffer layout, spawn/simulation utilities
- particles_simulate: GPU particle simulation
- particles_billboard: GPU billboard rendering
- particles_density_injection: particle-to-volume density injection
"""

# --------------------------------------------------------------------------- #
# Volumetric common utilities
# --------------------------------------------------------------------------- #

VOL_COMMON = r"""
// Froxel grid coordinate reconstruction.
// Given froxel UV (0..1) and slice index, reconstruct world-space position.
vec3 vol_froxel_world_position(vec3 froxel_uv, int slice, mat4 inv_view_projection,
                               float near_plane, float far_plane, int depth_slices) {
    // Map slice to positive view-space distance using logarithmic distribution.
    float t = float(slice) / float(max(depth_slices - 1, 1));
    float log_n = log2(max(far_plane / max(near_plane, 0.001), 1.001));
    float depth = near_plane * pow(2.0, t * log_n);
    // Convert view-space distance to NDC z for a standard perspective projection.
    float n = max(near_plane, 0.001);
    float f = max(far_plane, n + 0.001);
    float ndc_z = (f + n) / (f - n) - (2.0 * f * n) / ((f - n) * max(depth, 0.001));
    vec4 ndc = vec4(froxel_uv.xy * 2.0 - 1.0, ndc_z, 1.0);
    vec4 world = inv_view_projection * ndc;
    if (abs(world.w) > 1e-6) {
        world = world / world.w;
    }
    return world.xyz;
}

// Henyey-Greenstein phase function.
// g = anisotropy: -1 backscatter, 0 isotropic, 1 forward scatter.
float vol_henyey_greenstein(float g, float cos_theta) {
    float g2 = g * g;
    float denom = 1.0 + g2 - 2.0 * g * cos_theta;
    denom = max(denom, 0.0001);
    float numerator = 1.0 - g2;
    float denom_pow = pow(denom, 1.5);
    denom_pow = max(denom_pow, 0.0001);
    return numerator / (4.0 * 3.141592653589793 * denom_pow);
}

// Extinction and transmittance.
// T = exp(-extinction * distance), per channel.
vec3 vol_transmittance(vec3 extinction, float distance) {
    return exp(-extinction * distance);
}

// Optical safety: clamp coefficients to valid range.
vec3 vol_safe_coefficient(vec3 c) {
    return clamp(c, 0.0, 1000.0);
}
"""

# --------------------------------------------------------------------------- #
# Density source evaluation
# --------------------------------------------------------------------------- #

VOL_DENSITY = r"""
// Evaluate global atmosphere density at world position.
float vol_global_density(vec3 world_pos, float base_density, float height_falloff,
                         float max_distance, float density_multiplier) {
    float height = world_pos.y;
    float falloff = exp(-abs(height) * max(height_falloff, 0.0001));
    return base_density * falloff * density_multiplier;
}

// Evaluate height fog density at world position.
float vol_height_fog_density(vec3 world_pos, float reference_height, float falloff,
                             float base_density, float density_multiplier,
                             float noise_modulation, float time) {
    float height = world_pos.y;
    float rel = max(0.0, reference_height - height);
    float f = exp(-rel * max(falloff, 0.0001));
    float density = base_density * f * density_multiplier;
    if (noise_modulation > 0.0) {
        float n = (sin(world_pos.x * 0.5 + time * 0.5)
                 * cos(world_pos.z * 0.5 + time * 0.3) * 0.5 + 0.5);
        density *= 1.0 + noise_modulation * n;
    }
    return max(0.0, density);
}

// Evaluate local box density at world position.
float vol_local_box_density(vec3 world_pos, mat4 transform, vec3 size,
                            float density, float edge_falloff,
                            float density_multiplier) {
    mat4 inv = inverse(transform);
    vec4 local4 = inv * vec4(world_pos, 1.0);
    vec3 local = local4.xyz / max(local4.w, 1e-6);
    vec3 size_half = size * 0.5;
    vec3 outside = max(abs(local) - size_half, 0.0);
    float dist = length(outside);
    if (dist <= 0.0) {
        return density * density_multiplier;
    }
    float falloff = exp(-dist * max(edge_falloff, 0.0001));
    return density * falloff * density_multiplier;
}

// Evaluate local sphere density at world position.
float vol_local_sphere_density(vec3 world_pos, mat4 transform, float radius,
                               float density, float edge_falloff,
                               float density_multiplier) {
    mat4 inv = inverse(transform);
    vec4 local4 = inv * vec4(world_pos, 1.0);
    vec3 local = local4.xyz / max(local4.w, 1e-6);
    float dist = length(local);
    if (dist <= radius) {
        return density * density_multiplier;
    }
    float falloff = exp(-(dist - radius) * max(edge_falloff, 0.0001));
    return density * falloff * density_multiplier;
}

// Deterministic 3D noise via sine summation.
float vol_noise3d(vec3 p, int octaves) {
    float n = 0.0;
    float amplitude = 1.0;
    float frequency = 1.0;
    for (int i = 0; i < octaves; i++) {
        n += amplitude * sin(dot(p, vec3(frequency, frequency * 1.3, frequency * 1.7)));
        amplitude *= 0.5;
        frequency *= 2.0;
    }
    return n * 0.5 + 0.5;
}

// Evaluate procedural density at world position.
float vol_procedural_density(vec3 world_pos, float noise_scale, int octaves,
                             float threshold, float contrast, float density,
                             float density_multiplier, float animate,
                             float animation_speed, float time) {
    vec3 p = world_pos * noise_scale;
    if (animate > 0.5) {
        p += vec3(time * animation_speed, 0.0, 0.0);
    }
    float n = vol_noise3d(p, octaves);
    n = (n - threshold) * contrast;
    n = 1.0 / (1.0 + exp(-clamp(n, -10.0, 10.0)));
    return n * density * density_multiplier;
}

// Evaluate cloud density at world position.
float vol_cloud_density(vec3 world_pos, float altitude_min, float altitude_max,
                        float coverage, float threshold, int octaves,
                        vec3 wind_dir, float wind_speed, float time,
                        float density, float density_multiplier,
                        float noise_scale, float contrast) {
    float height = world_pos.y;
    if (height < altitude_min || height > altitude_max) {
        return 0.0;
    }
    float h_rel = (height - altitude_min) / max(altitude_max - altitude_min, 0.001);
    float h_falloff = 1.0 - abs(h_rel - 0.5) * 2.0;
    h_falloff = clamp(h_falloff, 0.0, 1.0);
    vec3 offset = wind_dir * wind_speed * time;
    vec3 p = world_pos * max(noise_scale, 0.0001) + offset;
    float n = vol_noise3d(p, octaves);
    n = (n - max(coverage, threshold)) * max(contrast, 0.001);
    n = 1.0 / (1.0 + exp(-clamp(n, -10.0, 10.0)));
    return n * h_falloff * density * density_multiplier;
}
"""

# --------------------------------------------------------------------------- #
# Light injection
# --------------------------------------------------------------------------- #

VOL_LIGHT = r"""
// Light contribution at a froxel position.
// Returns scattered radiance contribution (pre-attenuation).
vec3 vol_light_contribution(
    vec3 froxel_pos,
    vec3 light_position,
    vec3 light_direction,
    vec3 light_color,
    float light_intensity,
    float light_radius,
    float light_inner_cos,
    float light_outer_cos,
    int light_kind,  // 0=directional, 1=point, 2=spot
    float shadow_visibility,
    vec3 scattering_coeff,
    float anisotropy
) {
    vec3 light_vec;
    float distance;
    float attenuation = 1.0;
    float spot = 1.0;

    if (light_kind == 0) {
        // Directional light.
        light_vec = -normalize(light_direction);
        distance = 1000.0;
    } else if (light_kind == 1) {
        // Point light.
        light_vec = light_position - froxel_pos;
        distance = length(light_vec);
        if (distance > light_radius) {
            return vec3(0.0);
        }
        light_vec = light_vec / max(distance, 0.001);
        attenuation = pow(clamp(1.0 - distance / light_radius, 0.0, 1.0), 2.0);
    } else {
        // Spot light.
        light_vec = light_position - froxel_pos;
        distance = length(light_vec);
        if (distance > light_radius) {
            return vec3(0.0);
        }
        light_vec = light_vec / max(distance, 0.001);
        attenuation = pow(clamp(1.0 - distance / light_radius, 0.0, 1.0), 2.0);
        float cos_theta = dot(light_vec, normalize(-light_direction));
        spot = clamp((cos_theta - light_outer_cos) / max(light_inner_cos - light_outer_cos, 0.001), 0.0, 1.0);
    }

    // Apply shadow visibility.
    attenuation *= shadow_visibility;
    attenuation *= spot;

    // Phase function: Henyey-Greenstein.
    // For scattering toward camera, cos_theta = dot(light_dir, view_dir).
    // Approximate with light-to-froxel direction vs view direction.
    // View direction is (camera - froxel_pos); passed implicitly via light_vec sign.
    float cos_phase = dot(normalize(-light_vec), vec3(0.0, 0.0, -1.0)); // placeholder
    float phase = vol_henyey_greenstein(anisotropy, cos_phase);

    vec3 result = light_color * light_intensity * attenuation * phase;
    return result;
}
"""

# --------------------------------------------------------------------------- #
# Volumetric integration
# --------------------------------------------------------------------------- #

VOL_INTEGRATION = r"""
// Front-to-back volumetric integration through a froxel slice.
// Accumulates in-scattered radiance and transmittance.
// Returns vec4: RGB = integrated radiance, A = accumulated transmittance.
vec4 vol_integrate_slice(
    vec3 position,
    vec3 direction,
    float step_distance,
    vec3 density,
    vec3 scattering,
    vec3 absorption,
    vec3 emission,
    vec3 light_radiance,
    float shadow_visibility,
    float anisotropy,
    vec4 accumulated  // RGB = radiance, A = transmittance
) {
    vec3 extinction = vol_safe_coefficient(scattering + absorption);
    float density_factor = clamp(density.x, 0.0, 1.0);
    vec3 slice_extinction = extinction * density_factor;
    vec3 slice_scattering = scattering * density_factor;
    vec3 slice_emission = emission * density_factor;

    // Transmittance through this slice.
    vec3 T = vol_transmittance(slice_extinction, step_distance);
    float T_avg = (T.x + T.y + T.z) / 3.0;

    // In-scattered radiance (single scattering approximation).
    vec3 in_scatter = slice_scattering * light_radiance * (1.0 - T_avg);
    in_scatter += slice_emission * step_distance * 0.001;

    // Front-to-back accumulation.
    vec3 new_radiance = accumulated.xyz + accumulated.w * in_scatter;
    float new_transmittance = accumulated.w * T_avg;

    return vec4(new_radiance, new_transmittance);
}
"""

# --------------------------------------------------------------------------- #
# Depth-aware composition
# --------------------------------------------------------------------------- #

VOL_COMPOSITION = r"""
// Compose volumetric radiance with opaque HDR using depth-aware transmittance.
// Final = OpaqueHDR * Transmittance + IntegratedScattering
vec4 vol_compose(
    vec3 opaque_hdr,
    float opaque_depth,
    float froxel_depth,
    vec3 integrated_radiance,
    float transmittance,
    float density_factor
) {
    // Only apply volumetric contribution where froxel is in front of opaque geometry.
    float volume_visible = (froxel_depth < opaque_depth) ? 1.0 : 0.0;
    float raw_T = clamp(1.0 - density_factor * (1.0 - transmittance), 0.0, 1.0);
    float effective_T = mix(1.0, raw_T, volume_visible);

    vec3 result = opaque_hdr * effective_T + integrated_radiance * volume_visible;
    return vec4(result, 1.0);
}
"""

# --------------------------------------------------------------------------- #
# Particle common utilities
# --------------------------------------------------------------------------- #

PARTICLES_COMMON = r"""
// Particle buffer layout (std430 storage buffer):
//   vec4 position;   // xyz = position, w = size
//   vec4 velocity;   // xyz = velocity, w = drag
//   vec4 color;      // rgb = color, a = alpha
//   vec4 state;      // x = age, y = lifetime, z = emitter_id, w = alive (0/1)
//   vec4 rotation;   // xyz = axis, w = angle
// Stride = 6 * 16 = 96 bytes per particle.

struct Particle {
    vec4 position;
    vec4 velocity;
    vec4 color;
    vec4 state;
    vec4 rotation;
};

// Read particle from buffer.
particle_get_buffer() -> not applicable in GLSL; use buffer binding directly.
"""

# --------------------------------------------------------------------------- #
# Particle simulation
# --------------------------------------------------------------------------- #

PARTICLES_SIMULATE = r"""
// Simulate one particle for a single timestep.
// Reads/writes a particle record in a storage buffer.
void particles_simulate_one(
    inout Particle p,
    vec3 gravity,
    vec3 wind,
    float wind_strength,
    float turbulence,
    float buoyancy,
    float dt,
    float time
) {
    if (p.state.w <= 0.0) {
        return; // dead
    }

    // Age the particle.
    p.state.x += dt;
    if (p.state.x >= p.state.y) {
        p.state.w = 0.0; // expired
        return;
    }

    // Velocity integration.
    vec3 acc = gravity;
    acc += wind * wind_strength;
    acc += vec3(0.0, buoyancy, 0.0);
    // Simple turbulence.
    acc += vec3(
        sin(time * 2.0 + p.position.x) * turbulence,
        cos(time * 3.0 + p.position.z) * turbulence,
        sin(time * 2.5 + p.position.y) * turbulence
    );
    p.velocity.xyz += acc * dt;
    p.velocity.xyz *= (1.0 - p.velocity.w * dt); // drag

    // Position integration.
    p.position.xyz += p.velocity.xyz * dt;

    // Lifetime fade (alpha).
    float life_ratio = p.state.x / max(p.state.y, 0.001);
    p.color.a = 1.0 - life_ratio;
    p.color.a = clamp(p.color.a, 0.0, 1.0);
}
"""

# --------------------------------------------------------------------------- #
# Particle billboard rendering
# --------------------------------------------------------------------------- #

PARTICLES_BILLBOARD = r"""
// Compute billboard vertex position (camera-facing quad).
// Called in vertex shader per particle instance.
vec4 particles_billboard_position(
    vec3 particle_position,
    float particle_size,
    mat4 view_projection,
    vec3 camera_right,
    vec3 camera_up,
    vec2 quad_uv  // (-1,-1)..(1,1) quad corner
) {
    vec3 right = camera_right * (quad_uv.x * particle_size * 0.5);
    vec3 up = camera_up * (quad_uv.y * particle_size * 0.5);
    vec3 world_pos = particle_position + right + up;
    vec4 clip = view_projection * vec4(world_pos, 1.0);
    return clip;
}
"""

# --------------------------------------------------------------------------- #
# Particle density injection
# --------------------------------------------------------------------------- #

PARTICLES_DENSITY_INJECTION = r"""
// Inject particle density into a froxel cell.
// Splats particle density into the 3D density texture using nearest froxel.
void particles_inject_density(
    vec3 particle_position,
    float particle_density,
    vec3 froxel_origin,
    vec3 froxel_size,
    int grid_width,
    int grid_height,
    int grid_depth,
    out float density_contribution
) {
    // Compute froxel index.
    vec3 local = (particle_position - froxel_origin) / froxel_size;
    int ix = int(floor(local.x));
    int iy = int(floor(local.y));
    int iz = int(floor(local.z));
    if (ix < 0 || ix >= grid_width || iy < 0 || iy >= grid_height || iz < 0 || iz >= grid_depth) {
        density_contribution = 0.0;
        return;
    }
    // Simple nearest-cell contribution (atomic add would be used in production).
    density_contribution = particle_density;
}
"""

__all__ = [
    "VOL_COMMON",
    "VOL_DENSITY",
    "VOL_LIGHT",
    "VOL_INTEGRATION",
    "VOL_COMPOSITION",
    "PARTICLES_COMMON",
    "PARTICLES_SIMULATE",
    "PARTICLES_BILLBOARD",
    "PARTICLES_DENSITY_INJECTION",
]
