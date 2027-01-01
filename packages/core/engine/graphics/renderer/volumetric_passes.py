"""W3-4 Volumetric passes: GPU density injection, light injection, integration,
composition, and particle simulation/billboard/density injection.

These passes execute on the GPU and are invoked by Renderer during
render_frame. They consume W3-2 SceneDepth/Hi-Z, W3-3 OpaqueHDR, and produce
volumetric-composed radiance before late transparency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from engine import (
    ShaderStage,
    TextureFormat,
)
from engine.graphics.handles import BufferHandle, ShaderHandle, TextureHandle

from .froxel import FroxelGrid
from .particle_system import GPUParticleSystem, ParticleEmitter, PARTICLE_STRIDE
from .volumetric_shaders import (
    VOL_COMMON,
    VOL_DENSITY,
    VOL_LIGHT,
    VOL_INTEGRATION,
    VOL_COMPOSITION,
    PARTICLES_COMMON,
    PARTICLES_SIMULATE,
    PARTICLES_BILLBOARD,
    PARTICLES_DENSITY_INJECTION,
)
from .volumetric_system import VolumetricSettings, VolumetricSystem
from .volumetrics import VolumeSourceType


@dataclass(slots=True)
class VolumetricPassResources:
    """GPU resources produced/consumed by volumetric passes."""

    fullscreen_mesh: object | None = None
    billboard_mesh: object | None = None


@dataclass(slots=True)
class VolumetricPasses:
    """Manages GPU volumetric and particle passes."""

    graphics: object
    volumetric_system: VolumetricSystem
    particle_system: GPUParticleSystem | None = None
    settings: VolumetricSettings | None = None
    _resources: VolumetricPassResources = field(default_factory=VolumetricPassResources)
    _programs: dict[str, ShaderHandle] = field(default_factory=dict)
    _initialized: bool = False
    diagnostics: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.settings is None:
            self.settings = self.volumetric_system.settings
        self._programs = {}
        self._initialized = False
        self.diagnostics = {
            "density_injection_passes": 0,
            "light_injection_passes": 0,
            "integration_passes": 0,
            "composition_passes": 0,
            "particle_simulation_dispatches": 0,
            "particle_billboard_draws": 0,
            "particle_density_injection_dispatches": 0,
        }

    # ------------------------------------------------------------------ init
    def initialize(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        self.volumetric_system.initialize()
        if self.particle_system is not None:
            self.particle_system.initialize()
        self._compile_programs()
        self._create_meshes()

    def _create_meshes(self) -> None:
        """Create fullscreen quad and particle billboard meshes."""
        gfx = self.graphics
        from engine.resources.mesh_format import build_cpu_mesh

        # Fullscreen quad.
        fs_positions = np.array([
            (-1.0, -1.0, 0.0), (3.0, -1.0, 0.0), (-1.0, 3.0, 0.0)
        ], dtype=np.float32)
        fs_normals = np.zeros((3, 3), dtype=np.float32)
        fs_uvs = np.array([(0.0, 0.0), (2.0, 0.0), (0.0, 2.0)], dtype=np.float32)
        cpu = build_cpu_mesh(
            positions=fs_positions,
            normals=fs_normals,
            uvs=fs_uvs,
            indices=np.asarray([0, 1, 2], dtype=np.uint32),
        )
        self._resources.fullscreen_mesh = gfx.create_mesh_from_cpu(cpu)

        # Particle billboard quad (4 vertices, indices for 2 triangles).
        bb_positions = np.array([
            (-0.5, -0.5, 0.0), (0.5, -0.5, 0.0),
            (-0.5, 0.5, 0.0), (0.5, 0.5, 0.0),
        ], dtype=np.float32)
        bb_normals = np.zeros((4, 3), dtype=np.float32)
        bb_uvs = np.array([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)], dtype=np.float32)
        bb_indices = np.asarray([0, 1, 2, 2, 1, 3], dtype=np.uint32)
        cpu = build_cpu_mesh(
            positions=bb_positions,
            normals=bb_normals,
            uvs=bb_uvs,
            indices=bb_indices,
        )
        self._resources.billboard_mesh = gfx.create_mesh_from_cpu(cpu)

    def _compile_programs(self) -> None:
        """Compile all volumetric and particle GPU programs."""
        gfx = self.graphics.device
        fs_vert = (
            "#version 450 core\n"
            "out vec2 v_UV;\n"
            "void main() {\n"
            "    vec2 p;\n"
            "    if (gl_VertexID == 0) p = vec2(-1.0, -1.0);\n"
            "    else if (gl_VertexID == 1) p = vec2(3.0, -1.0);\n"
            "    else p = vec2(-1.0, 3.0);\n"
            "    gl_Position = vec4(p, 0.0, 1.0);\n"
            "    v_UV = p * 0.5 + 0.5;\n"
            "}\n"
        )

        # Density injection pass fragment shader.
        density_frag = (
            "#version 450 core\n"
            + VOL_COMMON
            + VOL_DENSITY
            + "in vec2 v_UV;\n"
            + "layout(location=0) out float out_Density;\n"
            + "uniform sampler2D u_Depth;\n"
            + "uniform mat4 u_InvViewProjection;\n"
            + "uniform vec2 u_InvScreenSize;\n"
            + "uniform float u_NearPlane;\n"
            + "uniform float u_FarPlane;\n"
            + "uniform int u_DepthSlices;\n"
            + "uniform int u_Slice;\n"
            + "uniform float u_Time;\n"
            + "uniform int u_SourceCount;\n"
            + "uniform vec4 u_SourceBounds[8];\n"
            + "uniform vec4 u_SourceParams[8];\n"
            + "uniform int u_SourceTypes[8];\n"
            + "uniform vec4 u_SourceCloud[8];\n"
            + "uniform vec4 u_SourceWind[8];\n"
            + "uniform int u_SourceOctaves[8];\n"
            + "void main() {\n"
            + "    vec2 uv = v_UV;\n"
            + "    float depth = texture(u_Depth, uv).r;\n"
            + "    if (depth <= 0.0) {\n"
            + "        out_Density = 0.0;\n"
            + "        return;\n"
            + "    }\n"
            + "    vec3 froxel_uv = vec3(uv, 0.0);\n"
            + "    vec3 world_pos = vol_froxel_world_position(\n"
            + "        froxel_uv, u_Slice, u_InvViewProjection,\n"
            + "        u_NearPlane, u_FarPlane, u_DepthSlices\n"
            + "    );\n"
            + "    float total_density = 0.0;\n"
            + "    for (int s = 0; s < u_SourceCount; s++) {\n"
            + "        if (s >= 8) break;\n"
            + "        int type = u_SourceTypes[s];\n"
            + "        vec4 bounds = u_SourceBounds[s];\n"
            + "        vec4 params = u_SourceParams[s];\n"
            + "        vec4 cloud_params = u_SourceCloud[s];\n"
            + "        vec4 wind_params = u_SourceWind[s];\n"
            + "        vec3 bmin = bounds.xyz;\n"
            + "        vec3 bmax = vec3(bounds.w, params.x, params.y);\n"
            + "        if (world_pos.x < bmin.x || world_pos.x > bmax.x ||\n"
            + "            world_pos.y < bmin.y || world_pos.y > bmax.y ||\n"
            + "            world_pos.z < bmin.z || world_pos.z > bmax.z) {\n"
            + "            continue;\n"
            + "        }\n"
            + "        float d = 0.0;\n"
            + "        if (type == 0) {\n"
            + "            d = vol_global_density(world_pos, params.x, params.y, params.z, params.w);\n"
            + "        } else if (type == 1) {\n"
            + "            d = vol_height_fog_density(world_pos, params.x, params.y, params.z, params.w, 0.0, u_Time);\n"
            + "        } else if (type == 2 || type == 3) {\n"
            + "            mat4 transform = mat4(1.0);\n"
            + "            d = vol_local_box_density(world_pos, transform, params.xyz, params.w, 1.0, 1.0);\n"
            + "        } else if (type == 4) {\n"
            + "            d = vol_procedural_density(world_pos, params.x, int(params.y), params.z, params.w, 0.1, 1.0, 0.0, 0.0, u_Time);\n"
            + "        } else if (type == 5) {\n"
            + "            d = vol_cloud_density(\n"
            + "                world_pos, bmin.y, bmax.y,\n"
            + "                cloud_params.x, cloud_params.y, u_SourceOctaves[s],\n"
            + "                wind_params.xyz, wind_params.w, u_Time,\n"
            + "                params.z, params.w, cloud_params.z, cloud_params.w\n"
            + "            );\n"
            + "        }\n"
            + "        total_density += d;\n"
            + "    }\n"
            + "    out_Density = clamp(total_density, 0.0, 10.0);\n"
            + "}\n"
        )
        self._programs["density_injection"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "vol_density.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, density_frag, "vol_density.frag"),
        }, name="vol_density_injection")

        # Volumetric composition pass fragment shader.
        comp_frag = (
            "#version 450 core\n"
            + VOL_COMMON
            + VOL_COMPOSITION
            + "in vec2 v_UV;\n"
            + "layout(location=0) out vec4 out_Color;\n"
            + "uniform sampler2D u_OpaqueHDR;\n"
            + "uniform sampler2D u_SceneDepth;\n"
            + "uniform sampler2D u_VolumeRadiance;\n"
            + "uniform sampler2D u_VolumeTransmittance;\n"
            + "uniform mat4 u_InvViewProjection;\n"
            + "uniform vec2 u_InvScreenSize;\n"
            + "uniform float u_NearPlane;\n"
            + "uniform float u_FarPlane;\n"
            + "uniform int u_DepthSlices;\n"
            + "uniform int u_Slice;\n"
            + "void main() {\n"
            + "    vec2 uv = v_UV;\n"
            + "    float opaque_depth = texture(u_SceneDepth, uv).r;\n"
            + "    if (opaque_depth <= 0.0 || opaque_depth >= 1.0) {\n"
            + "        out_Color = vec4(texture(u_OpaqueHDR, uv).rgb, 1.0);\n"
            + "        return;\n"
            + "    }\n"
            + "    vec3 froxel_uv = vec3(uv, 0.0);\n"
            + "    vec3 world_pos = vol_froxel_world_position(\n"
            + "        froxel_uv, u_Slice, u_InvViewProjection,\n"
            + "        u_NearPlane, u_FarPlane, u_DepthSlices\n"
            + "    );\n"
            + "    float froxel_depth = length(world_pos);\n"
            + "    vec3 integrated = texture(u_VolumeRadiance, uv).rgb;\n"
            + "    float transmittance = texture(u_VolumeTransmittance, uv).r;\n"
            + "    float density_factor = texture(u_VolumeRadiance, uv).a;\n"
            + "    vec4 result = vol_compose(\n"
            + "        texture(u_OpaqueHDR, uv).rgb,\n"
            + "        opaque_depth,\n"
            + "        froxel_depth,\n"
            + "        integrated,\n"
            + "        transmittance,\n"
            + "        density_factor\n"
            + "    );\n"
            + "    out_Color = result;\n"
            + "}\n"
        )
        self._programs["composition"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "vol_comp.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, comp_frag, "vol_comp.frag"),
        }, name="vol_composition")

        # Direct raymarched volumetric clouds over the opaque HDR frame.
        cloud_frag = """#version 450 core
in vec2 v_UV;
layout(location=0) out vec4 out_Color;
uniform sampler2D u_OpaqueHDR;
uniform sampler2D u_SceneDepth;
uniform mat4 u_InvProjection;
uniform mat4 u_InvView;
uniform vec3 u_CameraPosition;
uniform vec3 u_SunDirection;
uniform vec3 u_SunColor;
uniform float u_SunIntensity;
uniform vec3 u_ScatteringColor;
uniform vec3 u_AmbientColor;
uniform float u_FarPlane;
uniform float u_CloudAltitudeMin;
uniform float u_CloudAltitudeMax;
uniform float u_CloudCoverage;
uniform float u_CloudThreshold;
uniform float u_CloudCoveragePercent;
uniform float u_CloudThickness;
uniform float u_CloudDensity;
uniform float u_CloudViewDistance;
uniform float u_CloudNoiseScale;
uniform float u_CloudContrast;
uniform int u_CloudOctaves;
uniform vec3 u_CloudWindDirection;
uniform float u_CloudWindSpeed;
uniform float u_CloudTime;
uniform float u_CloudAnisotropy;
uniform float u_CloudWarpStrength;
uniform float u_CloudDetailStrength;
uniform float u_CloudErosionStrength;
uniform float u_CloudVerticalBias;
uniform float u_CloudVerticalSoftness;
uniform float u_CloudAmbientMultiplier;
uniform float u_CloudLightingScale;
uniform float u_CloudShadowStrength;
uniform int u_CloudNoiseStyle;
uniform int u_CloudSteps;

float cloud_hash(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.x + p.y) * p.z);
}
float cloud_noise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);
    float n000 = cloud_hash(i);
    float n100 = cloud_hash(i + vec3(1.0, 0.0, 0.0));
    float n010 = cloud_hash(i + vec3(0.0, 1.0, 0.0));
    float n110 = cloud_hash(i + vec3(1.0, 1.0, 0.0));
    float n001 = cloud_hash(i + vec3(0.0, 0.0, 1.0));
    float n101 = cloud_hash(i + vec3(1.0, 0.0, 1.0));
    float n011 = cloud_hash(i + vec3(0.0, 1.0, 1.0));
    float n111 = cloud_hash(i + vec3(1.0, 1.0, 1.0));
    float x00 = mix(n000, n100, u.x);
    float x10 = mix(n010, n110, u.x);
    float x01 = mix(n001, n101, u.x);
    float x11 = mix(n011, n111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}
float cloud_fbm(vec3 p, int octaves) {
    float total = 0.0;
    float amplitude = 0.5;
    float norm = 0.0;
    for (int i = 0; i < octaves; ++i) {
        total += amplitude * cloud_noise(p);
        norm += amplitude;
        p = p * 2.03 + vec3(11.7, 5.3, 8.1);
        amplitude *= 0.5;
    }
    return total / max(norm, 0.001);
}
float cloud_density_at(vec3 p, vec3 wind, float detail_fade) {
    float height_span = max(u_CloudAltitudeMax - u_CloudAltitudeMin, 0.001);
    if (p.y < u_CloudAltitudeMin || p.y > u_CloudAltitudeMax) return 0.0;
    vec3 np = (p + wind) * u_CloudNoiseScale;
    if (u_CloudNoiseStyle == 1) {
        np.y *= 2.5;
        np.xz *= 0.45;
    } else if (u_CloudNoiseStyle == 2) {
        np.y *= 0.35;
        np.xz *= 2.0;
    } else if (u_CloudNoiseStyle == 3) {
        np.xz *= 1.4;
        np.y *= 0.85;
    }
    float warp = cloud_noise(np * 1.7 + vec3(3.1, 7.7, 1.3));
    vec3 warped = np + vec3(warp - 0.5) * u_CloudWarpStrength;
    float n = cloud_fbm(warped, u_CloudOctaves);
    float detail = cloud_noise(warped * 4.7);
    n += (detail - 0.5) * u_CloudDetailStrength * detail_fade;
    n -= (1.0 - detail) * u_CloudErosionStrength;
    float local_min = u_CloudAltitudeMin + (warp - 0.5) * height_span * 0.38;
    float local_max = u_CloudAltitudeMax + (detail - 0.5) * height_span * 0.38;
    float local_span = max(local_max - local_min, height_span * 0.25);
    float vh = (p.y - local_min) / local_span + u_CloudVerticalBias;
    float soft = clamp(u_CloudVerticalSoftness, 0.05, 0.5);
    float h_falloff = smoothstep(0.0, soft, vh) *
        (1.0 - smoothstep(1.0 - soft, 1.0, vh));
    float h_global = clamp((p.y - u_CloudAltitudeMin) / height_span, 0.0, 1.0);
    h_falloff *= smoothstep(0.0, 0.2, h_global) *
        (1.0 - smoothstep(0.8, 1.0, h_global));
    float coverage = clamp(u_CloudCoveragePercent / 100.0, 0.0, 0.97);
    float threshold = 1.0 - coverage;
    float softness = mix(0.34, 0.16, clamp(u_CloudContrast / 6.0, 0.0, 1.0));
    float cloud = smoothstep(threshold, threshold + softness, n);
    float thickness = mix(0.65, 1.5, clamp(u_CloudThickness / 100.0, 0.0, 1.0));
    return cloud * h_falloff * u_CloudDensity * thickness;
}
// Cheap cloud coverage approximation used for ground shadows. One low-octave
// noise sample at the slab midpoint keeps the per-pixel shadow cost small.
float cloud_shadow_density(vec3 p, vec3 wind) {
    if (p.y < u_CloudAltitudeMin || p.y > u_CloudAltitudeMax) return 0.0;
    vec3 np = (p + wind) * u_CloudNoiseScale;
    if (u_CloudNoiseStyle == 1) {
        np.y *= 2.5;
        np.xz *= 0.45;
    } else if (u_CloudNoiseStyle == 2) {
        np.y *= 0.35;
        np.xz *= 2.0;
    } else if (u_CloudNoiseStyle == 3) {
        np.xz *= 1.4;
        np.y *= 0.85;
    }
    float n = cloud_fbm(np, min(u_CloudOctaves, 2));
    float coverage = clamp(u_CloudCoveragePercent / 100.0, 0.0, 0.97);
    float threshold = 1.0 - coverage;
    float softness = mix(0.34, 0.16, clamp(u_CloudContrast / 6.0, 0.0, 1.0));
    float cloud = smoothstep(threshold, threshold + softness, n);
    float h = clamp(
        (p.y - u_CloudAltitudeMin) /
            max(u_CloudAltitudeMax - u_CloudAltitudeMin, 0.001),
        0.0,
        1.0
    );
    float h_falloff = smoothstep(0.0, 0.2, h) * (1.0 - smoothstep(0.8, 1.0, h));
    return cloud * h_falloff;
}
// Cloud shadow cast on scene geometry: sample the cloud slab along the ray
// from the surface toward the sun.
float cloud_sun_shadow(vec3 scene_pos, vec3 sun_dir, vec3 wind) {
    if (u_CloudShadowStrength <= 0.0 || sun_dir.y <= 0.01) return 1.0;
    if (scene_pos.y >= u_CloudAltitudeMax) return 1.0;
    float ta = (u_CloudAltitudeMin - scene_pos.y) / sun_dir.y;
    float tb = (u_CloudAltitudeMax - scene_pos.y) / sun_dir.y;
    float t_near = max(min(ta, tb), 0.0);
    float t_far = max(ta, tb);
    if (t_far <= t_near) return 1.0;
    vec3 p = scene_pos + sun_dir * mix(t_near, t_far, 0.5);
    float occ = clamp(cloud_shadow_density(p, wind), 0.0, 1.0);
    return 1.0 - occ * clamp(u_CloudShadowStrength, 0.0, 1.0);
}
void main() {
    vec2 uv = v_UV;
    vec3 opaque = texture(u_OpaqueHDR, uv).rgb;
    float depth = texture(u_SceneDepth, uv).r;
    vec4 view_h = u_InvProjection * vec4(uv * 2.0 - 1.0, 1.0, 1.0);
    vec3 view_dir = normalize(view_h.xyz / max(abs(view_h.w), 1e-6));
    vec3 dir = normalize((u_InvView * vec4(view_dir, 0.0)).xyz);
    float max_dist = u_FarPlane;
    if (depth > 0.0 && depth < 1.0) {
        vec4 vp = u_InvProjection * vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
        vec3 vpos = vp.xyz / max(abs(vp.w), 1e-6);
        max_dist = min(u_FarPlane, length(vpos));
    }
    vec3 origin = u_CameraPosition;
    vec3 wind = u_CloudWindDirection * u_CloudWindSpeed * u_CloudTime;
    vec3 sun_dir = normalize(u_SunDirection);
    if (depth > 0.0 && depth < 1.0 && u_CloudShadowStrength > 0.0) {
        vec3 scene_world = origin + dir * max_dist;
        opaque *= cloud_sun_shadow(scene_world, sun_dir, wind);
    }
    float height_span = max(u_CloudAltitudeMax - u_CloudAltitudeMin, 0.001);
    float t0 = 0.0;
    float t1 = max_dist;
    if (abs(dir.y) > 1e-5) {
        float ta = (u_CloudAltitudeMin - origin.y) / dir.y;
        float tb = (u_CloudAltitudeMax - origin.y) / dir.y;
        t0 = max(t0, min(ta, tb));
        t1 = min(t1, max(ta, tb));
    } else if (origin.y < u_CloudAltitudeMin || origin.y > u_CloudAltitudeMax) {
        out_Color = vec4(opaque, 1.0);
        return;
    }
    if (t1 <= t0) {
        out_Color = vec4(opaque, 1.0);
        return;
    }
    int steps = max(u_CloudSteps, 1);
    float dt = (t1 - t0) / float(steps);
    // Interleaved gradient noise: a low-discrepancy dither that hides
    // raymarch banding far better than white noise without looking grainy.
    float jitter_hash = fract(
        52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))
    );
    float cos_theta = dot(dir, sun_dir);
    // Broad soft lobe: bright cloud bodies with gentle sun-direction shaping.
    float phase = 0.55 + 0.45 * max(cos_theta, 0.0);
    vec3 sun_light = u_SunColor * u_SunIntensity * phase * 0.45 * u_CloudLightingScale;
    vec3 radiance = vec3(0.0);
    float transmittance = 1.0;
    for (int i = 0; i < steps; ++i) {
        if (transmittance < 0.01) break;
        // Use a spatial dither only in transparent cloud regions to hide
        // banding; deep inside dense clouds use the stable mid-step sample.
        float step_jitter = mix(0.5, jitter_hash, smoothstep(0.15, 0.7, transmittance));
        float t = t0 + dt * (float(i) + step_jitter);
        vec3 p = origin + dir * t;
        float h = clamp((p.y - u_CloudAltitudeMin) / height_span, 0.0, 1.0);
        float coverage = clamp(u_CloudCoveragePercent / 100.0, 0.0, 0.97);
        float threshold = 1.0 - coverage;
        float softness = mix(0.34, 0.16, clamp(u_CloudContrast / 6.0, 0.0, 1.0));
        float detail_fade = 1.0 - smoothstep(80.0, 300.0, t);
        float view_distance = max(u_CloudViewDistance, 1.0);
        float distance_fade = 1.0 - smoothstep(view_distance * 0.4, view_distance, t);
        float density = cloud_density_at(p, wind, detail_fade) * distance_fade;
        if (density <= 0.00001) continue;
        vec3 extinction = u_ScatteringColor * density;
        vec3 T = exp(-extinction * dt);
        float t_avg = (T.r + T.g + T.b) / 3.0;
        float height_light = mix(0.75, 1.0, smoothstep(0.05, 0.9, h));
        // Cheap soft self-shadowing: keep shadows lifted so clouds stay white.
        vec3 shadow_np = (p + sun_dir * height_span * 0.35 + wind) * u_CloudNoiseScale;
        float shadow_density = cloud_noise(shadow_np * 1.7 + vec3(3.1, 7.7, 1.3));
        float sun_occlusion = 1.0 -
            smoothstep(threshold, threshold + softness, shadow_density) * 0.15;
        vec3 light = sun_light * height_light * sun_occlusion
            + u_AmbientColor * u_CloudAmbientMultiplier;
        radiance += transmittance * u_ScatteringColor * light * (1.0 - t_avg);
        transmittance *= t_avg;
    }
    out_Color = vec4(opaque * transmittance + radiance, 1.0);
}
"""
        self._programs["cloud_composition"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "vol_cloud.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, cloud_frag, "vol_cloud.frag"),
        }, name="vol_cloud_composition")

        # Depth-aware raymarched volumetric height fog over the opaque HDR frame.
        fog_frag = """#version 450 core
in vec2 v_UV;
layout(location=0) out vec4 out_Color;
uniform sampler2D u_OpaqueHDR;
uniform sampler2D u_SceneDepth;
uniform mat4 u_InvProjection;
uniform mat4 u_InvView;
uniform vec3 u_CameraPosition;
uniform vec3 u_SunDirection;
uniform vec3 u_SunColor;
uniform float u_SunIntensity;
uniform vec3 u_AmbientColor;
uniform float u_FarPlane;
uniform float u_FogDensity;
uniform float u_FogHeight;
uniform float u_FogFalloff;
uniform float u_FogMaxDistance;
uniform vec3 u_FogScatteringColor;
uniform float u_FogAnisotropy;
uniform float u_FogSunIntensity;
uniform float u_FogAmbientMultiplier;
uniform float u_FogNoiseStrength;
uniform float u_FogNoiseScale;
uniform vec3 u_FogWindDirection;
uniform float u_FogWindSpeed;
uniform float u_FogTime;
uniform float u_FogStart;
uniform float u_FogShadowStrength;
uniform int u_FogSteps;
uniform int u_ShadowEnabled;
uniform sampler2D u_ShadowMap0;
uniform sampler2D u_ShadowMap1;
uniform sampler2D u_ShadowMap2;
uniform sampler2D u_ShadowMap3;
uniform mat4 u_ShadowMatrix0;
uniform mat4 u_ShadowMatrix1;
uniform mat4 u_ShadowMatrix2;
uniform mat4 u_ShadowMatrix3;
uniform vec4 u_CascadeSplits;
uniform int u_CascadeCount;
uniform vec3 u_CameraForward;

float fog_shadow_lookup(int index, vec2 uv) {
    if (index == 0) return texture(u_ShadowMap0, uv).r;
    if (index == 1) return texture(u_ShadowMap1, uv).r;
    if (index == 2) return texture(u_ShadowMap2, uv).r;
    return texture(u_ShadowMap3, uv).r;
}

// Light shaft visibility: geometry shadowing along the fog sample.
float fog_sun_visibility(vec3 world_pos) {
    if (u_ShadowEnabled == 0 || u_FogShadowStrength <= 0.0) return 1.0;
    vec3 forward = normalize(u_CameraForward);
    float depth = dot(world_pos - u_CameraPosition, forward);
    int count = max(u_CascadeCount, 1);
    int index = 0;
    if (count > 1 && depth > u_CascadeSplits.x) index = 1;
    if (count > 2 && depth > u_CascadeSplits.y) index = 2;
    if (count > 3 && depth > u_CascadeSplits.z) index = 3;
    if (index >= count) return 1.0;
    vec4 lp;
    if (index == 0) lp = u_ShadowMatrix0 * vec4(world_pos, 1.0);
    else if (index == 1) lp = u_ShadowMatrix1 * vec4(world_pos, 1.0);
    else if (index == 2) lp = u_ShadowMatrix2 * vec4(world_pos, 1.0);
    else lp = u_ShadowMatrix3 * vec4(world_pos, 1.0);
    if (abs(lp.w) < 1e-6) return 1.0;
    vec3 p = lp.xyz / lp.w;
    p = p * 0.5 + 0.5;
    if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 ||
        p.z < 0.0 || p.z > 1.0) return 1.0;
    float stored = fog_shadow_lookup(index, p.xy);
    if (stored < 0.0 || stored > 1.0) return 1.0;
    return (p.z - 0.0015 > stored) ? 0.0 : 1.0;
}

float fog_hash(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.x + p.y) * p.z);
}
float fog_noise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);
    float n000 = fog_hash(i);
    float n100 = fog_hash(i + vec3(1.0, 0.0, 0.0));
    float n010 = fog_hash(i + vec3(0.0, 1.0, 0.0));
    float n110 = fog_hash(i + vec3(1.0, 1.0, 0.0));
    float n001 = fog_hash(i + vec3(0.0, 0.0, 1.0));
    float n101 = fog_hash(i + vec3(1.0, 0.0, 1.0));
    float n011 = fog_hash(i + vec3(0.0, 1.0, 1.0));
    float n111 = fog_hash(i + vec3(1.0, 1.0, 1.0));
    float x00 = mix(n000, n100, u.x);
    float x10 = mix(n010, n110, u.x);
    float x01 = mix(n001, n101, u.x);
    float x11 = mix(n011, n111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}
void main() {
    vec2 uv = v_UV;
    vec3 opaque = texture(u_OpaqueHDR, uv).rgb;
    float depth = texture(u_SceneDepth, uv).r;
    vec4 view_h = u_InvProjection * vec4(uv * 2.0 - 1.0, 1.0, 1.0);
    vec3 view_dir = normalize(view_h.xyz / max(abs(view_h.w), 1e-6));
    vec3 dir = normalize((u_InvView * vec4(view_dir, 0.0)).xyz);
    float scene_dist = u_FarPlane;
    if (depth > 0.0 && depth < 1.0) {
        vec4 vp = u_InvProjection * vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
        vec3 vpos = vp.xyz / max(abs(vp.w), 1e-6);
        scene_dist = min(u_FarPlane, length(vpos));
    }
    float march_dist = min(scene_dist, u_FogMaxDistance);
    if (march_dist <= 0.0 || u_FogDensity <= 0.0) {
        out_Color = vec4(opaque, 1.0);
        return;
    }
    float t_start = clamp(u_FogStart, 0.0, march_dist);
    float march_span = march_dist - t_start;
    if (march_span <= 0.0) {
        out_Color = vec4(opaque, 1.0);
        return;
    }
    int steps = max(u_FogSteps, 1);
    float dt = march_span / float(steps);
    float jitter = fract(
        52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))
    );
    vec3 sun_dir = normalize(u_SunDirection);
    float g = clamp(u_FogAnisotropy, -0.9, 0.9);
    float denom = max(1.0 + g * g - 2.0 * g * dot(dir, sun_dir), 1e-4);
    float phase = (1.0 - g * g) / (12.56637 * pow(denom, 1.5));
    vec3 sun_light = u_SunColor * u_SunIntensity * phase * u_FogSunIntensity * 4.0;
    vec3 ambient = u_AmbientColor * u_FogAmbientMultiplier;
    vec3 wind = u_FogWindDirection * u_FogWindSpeed * u_FogTime;
    float falloff = max(u_FogFalloff, 1e-4);
    vec3 radiance = vec3(0.0);
    float transmittance = 1.0;
    float shaft_strength = clamp(u_FogShadowStrength, 0.0, 1.0);
    for (int i = 0; i < steps; ++i) {
        float t = t_start + (float(i) + mix(0.5, jitter, 0.8)) * dt;
        vec3 p = u_CameraPosition + dir * t;
        float height_density = exp(-max(p.y - u_FogHeight, 0.0) * falloff);
        float density = u_FogDensity * height_density;
        if (u_FogNoiseStrength > 0.0) {
            float n = fog_noise((p + wind) * max(u_FogNoiseScale, 1e-4));
            density *= mix(1.0, n * 2.0, clamp(u_FogNoiseStrength, 0.0, 1.0));
        }
        if (density <= 1e-6) continue;
        vec3 extinction = u_FogScatteringColor * density;
        vec3 T = exp(-extinction * dt);
        float t_avg = (T.r + T.g + T.b) / 3.0;
        float visibility = mix(
            1.0, fog_sun_visibility(p), shaft_strength
        );
        vec3 light = sun_light * visibility + ambient;
        radiance += transmittance * u_FogScatteringColor * light * (1.0 - t_avg);
        transmittance *= t_avg;
    }
    out_Color = vec4(opaque * transmittance + radiance, 1.0);
}
"""
        self._programs["fog_composition"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "vol_fog.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, fog_frag, "vol_fog.frag"),
        }, name="vol_fog_composition")

    # ------------------------------------------------------------------ passes
    def render_density_injection(
        self,
        depth_tex: TextureHandle,
        inv_view_projection: np.ndarray,
        near_plane: float,
        far_plane: float,
        time: float,
    ) -> None:
        """Inject all registered density sources into the froxel grid."""
        vsys = self.volumetric_system
        if not vsys.settings.density_injection_enabled:
            return
        if vsys.is_empty():
            return
        prog = self._programs.get("density_injection")
        if prog is None:
            return

        sources = vsys.active_sources()
        grid = vsys.grid
        gfx = self.graphics

        density_tex = grid.density_texture
        if density_tex is None:
            return

        for slice_index in range(grid.depth_slices):
            gfx.device.begin_pass(None, clear=True)
            gfx.device.bind_texture(depth_tex, unit=0)
            gfx.device.set_uniform(prog, "u_Depth", 0)
            gfx.device.set_uniform(prog, "u_InvViewProjection", inv_view_projection)
            gfx.device.set_uniform(prog, "u_InvScreenSize",
                                   (1.0 / gfx.width, 1.0 / gfx.height))
            gfx.device.set_uniform(prog, "u_NearPlane", near_plane)
            gfx.device.set_uniform(prog, "u_FarPlane", far_plane)
            gfx.device.set_uniform(prog, "u_DepthSlices", grid.depth_slices)
            gfx.device.set_uniform(prog, "u_Slice", slice_index)
            gfx.device.set_uniform(prog, "u_Time", time)
            gfx.device.set_uniform(prog, "u_SourceCount", min(len(sources), 8))
            for s_idx, source in enumerate(sources[:8]):
                bmin = source.bounds[:3]
                bmax = source.bounds[3:]
                gfx.device.set_uniform(prog, f"u_SourceBounds[{s_idx}]",
                                       (bmin[0], bmin[1], bmin[2], bmax[0]))
                gfx.device.set_uniform(prog, f"u_SourceParams[{s_idx}]",
                                       (bmax[1], bmax[2], source.density, source.material.density_multiplier))
                type_index = {
                    VolumeSourceType.LOCAL_BOX: 2,
                    VolumeSourceType.LOCAL_SPHERE: 3,
                    VolumeSourceType.PROCEDURAL: 4,
                    VolumeSourceType.CLOUD: 5,
                }.get(source.source_type, 7)
                gfx.device.set_uniform(prog, f"u_SourceTypes[{s_idx}]", type_index)
                cloud_params = (0.0, 0.0, 0.01, 3.0)
                wind_params = (0.0, 0.0, 0.0, 0.0)
                octaves = 4
                if source.source_type == VolumeSourceType.CLOUD:
                    cloud_params = (
                        float(getattr(source, "coverage", 0.4)),
                        float(getattr(source, "density_threshold", 0.5)),
                        float(getattr(source, "noise_scale", 0.01)),
                        float(getattr(source, "contrast", 3.0)),
                    )
                    wind = getattr(source, "wind_direction", (1.0, 0.0, 0.0))
                    wind_params = (
                        float(wind[0]), float(wind[1]), float(wind[2]),
                        float(getattr(source, "wind_speed", 1.0)),
                    )
                    octaves = int(getattr(source, "noise_octaves", 4))
                gfx.device.set_uniform(prog, f"u_SourceCloud[{s_idx}]", cloud_params)
                gfx.device.set_uniform(prog, f"u_SourceWind[{s_idx}]", wind_params)
                gfx.device.set_uniform(prog, f"u_SourceOctaves[{s_idx}]", octaves)
            gfx.device.draw_indexed(self._resources.fullscreen_mesh, prog, index_count=3, instance_count=1)
            gfx.device.end_pass()
            self.diagnostics["density_injection_passes"] += 1

    def render_composition(
        self,
        opaque_hdr_tex: TextureHandle,
        scene_depth_tex: TextureHandle,
        volume_radiance_tex: TextureHandle | None,
        volume_transmittance_tex: TextureHandle | None,
        inv_view_projection: np.ndarray,
        near_plane: float,
        far_plane: float,
        output_target: object | None = None,
    ) -> None:
        """Compose volumetric radiance with OpaqueHDR (depth-aware)."""
        vsys = self.volumetric_system
        if not vsys.settings.enabled:
            return
        prog = self._programs.get("composition")
        if prog is None:
            return
        grid = vsys.grid
        gfx = self.graphics

        gfx.device.begin_pass(output_target, clear=True)
        gfx.device.bind_texture(opaque_hdr_tex, unit=0)
        gfx.device.bind_texture(scene_depth_tex, unit=1)
        if volume_radiance_tex is not None:
            gfx.device.bind_texture(volume_radiance_tex, unit=2)
        if volume_transmittance_tex is not None:
            gfx.device.bind_texture(volume_transmittance_tex, unit=3)
        gfx.device.set_uniform(prog, "u_OpaqueHDR", 0)
        gfx.device.set_uniform(prog, "u_SceneDepth", 1)
        gfx.device.set_uniform(prog, "u_VolumeRadiance", 2)
        gfx.device.set_uniform(prog, "u_VolumeTransmittance", 3)
        gfx.device.set_uniform(prog, "u_InvViewProjection", inv_view_projection)
        gfx.device.set_uniform(prog, "u_InvScreenSize",
                               (1.0 / gfx.width, 1.0 / gfx.height))
        gfx.device.set_uniform(prog, "u_NearPlane", near_plane)
        gfx.device.set_uniform(prog, "u_FarPlane", far_plane)
        gfx.device.set_uniform(prog, "u_DepthSlices", grid.depth_slices)
        gfx.device.set_uniform(prog, "u_Slice", 0)
        gfx.device.draw_indexed(self._resources.fullscreen_mesh, prog, index_count=3, instance_count=1)
        gfx.device.end_pass()
        self.diagnostics["composition_passes"] += 1

    def render_cloud_composition(
        self,
        opaque_hdr_tex: TextureHandle,
        scene_depth_tex: TextureHandle,
        inv_projection: np.ndarray,
        inv_view: np.ndarray,
        camera_position: tuple[float, float, float],
        sun_direction: tuple[float, float, float],
        sun_color: tuple[float, float, float],
        sun_intensity: float,
        scattering_color: tuple[float, float, float],
        ambient_color: tuple[float, float, float],
        far_plane: float,
        cloud: dict,
        output_target: object | None = None,
    ) -> None:
        """Raymarch module-configured cloud density and composite over HDR."""
        prog = self._programs.get("cloud_composition")
        if prog is None:
            return
        gfx = self.graphics
        gfx.device.begin_pass(output_target, clear=True)
        gfx.device.bind_texture(opaque_hdr_tex, unit=0)
        gfx.device.bind_texture(scene_depth_tex, unit=1)
        gfx.device.set_uniform(prog, "u_OpaqueHDR", 0)
        gfx.device.set_uniform(prog, "u_SceneDepth", 1)
        gfx.device.set_uniform(prog, "u_InvProjection", inv_projection)
        gfx.device.set_uniform(prog, "u_InvView", inv_view)
        gfx.device.set_uniform(prog, "u_CameraPosition", tuple(float(v) for v in camera_position))
        gfx.device.set_uniform(prog, "u_SunDirection", tuple(float(v) for v in sun_direction))
        gfx.device.set_uniform(prog, "u_SunColor", tuple(float(v) for v in sun_color))
        gfx.device.set_uniform(prog, "u_SunIntensity", float(sun_intensity))
        gfx.device.set_uniform(prog, "u_ScatteringColor", tuple(float(v) for v in scattering_color))
        gfx.device.set_uniform(prog, "u_AmbientColor", tuple(float(v) for v in ambient_color))
        gfx.device.set_uniform(prog, "u_FarPlane", float(far_plane))
        gfx.device.set_uniform(prog, "u_CloudAltitudeMin", float(cloud.get("altitude_min", 60.0)))
        gfx.device.set_uniform(prog, "u_CloudAltitudeMax", float(cloud.get("altitude_max", 140.0)))
        gfx.device.set_uniform(prog, "u_CloudCoverage", float(cloud.get("coverage", 0.45)))
        gfx.device.set_uniform(prog, "u_CloudThreshold", float(cloud.get("threshold", 0.5)))
        gfx.device.set_uniform(prog, "u_CloudCoveragePercent", float(cloud.get("coverage_percent", 35.0)))
        gfx.device.set_uniform(prog, "u_CloudThickness", float(cloud.get("thickness_percent", 50.0)))
        gfx.device.set_uniform(prog, "u_CloudDensity", float(cloud.get("density", 0.12)))
        gfx.device.set_uniform(
            prog, "u_CloudViewDistance", float(cloud.get("view_distance", 420.0))
        )
        gfx.device.set_uniform(prog, "u_CloudNoiseScale", float(cloud.get("noise_scale", 0.01)))
        gfx.device.set_uniform(prog, "u_CloudContrast", float(cloud.get("contrast", 3.0)))
        gfx.device.set_uniform(prog, "u_CloudOctaves", int(cloud.get("octaves", 3)))
        gfx.device.set_uniform(
            prog, "u_CloudWindDirection", tuple(float(v) for v in cloud.get("wind_direction", (1.0, 0.0, 0.35)))
        )
        gfx.device.set_uniform(prog, "u_CloudWindSpeed", float(cloud.get("wind_speed", 2.0)))
        gfx.device.set_uniform(prog, "u_CloudTime", float(cloud.get("time", 0.0)))
        gfx.device.set_uniform(prog, "u_CloudAnisotropy", float(cloud.get("anisotropy", 0.35)))
        gfx.device.set_uniform(prog, "u_CloudWarpStrength", float(cloud.get("warp_strength", 0.55)))
        gfx.device.set_uniform(prog, "u_CloudDetailStrength", float(cloud.get("detail_strength", 0.1)))
        gfx.device.set_uniform(prog, "u_CloudErosionStrength", float(cloud.get("erosion_strength", 0.06)))
        gfx.device.set_uniform(prog, "u_CloudVerticalBias", float(cloud.get("vertical_bias", 0.0)))
        gfx.device.set_uniform(prog, "u_CloudVerticalSoftness", float(cloud.get("vertical_softness", 0.3)))
        gfx.device.set_uniform(prog, "u_CloudAmbientMultiplier", float(cloud.get("ambient_multiplier", 1.0)))
        gfx.device.set_uniform(prog, "u_CloudLightingScale", float(cloud.get("lighting_scale", 1.0)))
        gfx.device.set_uniform(
            prog, "u_CloudShadowStrength", float(cloud.get("shadow_strength", 0.0))
        )
        gfx.device.set_uniform(prog, "u_CloudNoiseStyle", int(cloud.get("noise_style", 0)))
        gfx.device.set_uniform(prog, "u_CloudSteps", int(cloud.get("steps", 32)))
        gfx.device.draw_indexed(self._resources.fullscreen_mesh, prog, index_count=3, instance_count=1)
        gfx.device.end_pass()
        self.diagnostics["composition_passes"] += 1

    def render_fog_composition(
        self,
        opaque_hdr_tex: TextureHandle,
        scene_depth_tex: TextureHandle,
        inv_projection: np.ndarray,
        inv_view: np.ndarray,
        camera_position: tuple[float, float, float],
        sun_direction: tuple[float, float, float],
        sun_color: tuple[float, float, float],
        sun_intensity: float,
        ambient_color: tuple[float, float, float],
        far_plane: float,
        fog: dict,
        shadow: dict | None = None,
        output_target: object | None = None,
    ) -> None:
        """Raymarch module-configured height fog and composite over HDR."""
        prog = self._programs.get("fog_composition")
        if prog is None:
            return
        gfx = self.graphics
        gfx.device.begin_pass(output_target, clear=True)
        gfx.device.bind_texture(opaque_hdr_tex, unit=0)
        gfx.device.bind_texture(scene_depth_tex, unit=1)
        gfx.device.set_uniform(prog, "u_OpaqueHDR", 0)
        gfx.device.set_uniform(prog, "u_SceneDepth", 1)
        gfx.device.set_uniform(prog, "u_InvProjection", inv_projection)
        gfx.device.set_uniform(prog, "u_InvView", inv_view)
        gfx.device.set_uniform(prog, "u_CameraPosition", tuple(float(v) for v in camera_position))
        gfx.device.set_uniform(prog, "u_SunDirection", tuple(float(v) for v in sun_direction))
        gfx.device.set_uniform(prog, "u_SunColor", tuple(float(v) for v in sun_color))
        gfx.device.set_uniform(prog, "u_SunIntensity", float(sun_intensity))
        gfx.device.set_uniform(prog, "u_AmbientColor", tuple(float(v) for v in ambient_color))
        gfx.device.set_uniform(prog, "u_FarPlane", float(far_plane))
        gfx.device.set_uniform(prog, "u_FogDensity", float(fog.get("density", 0.02)))
        gfx.device.set_uniform(prog, "u_FogHeight", float(fog.get("height", 0.0)))
        gfx.device.set_uniform(prog, "u_FogFalloff", float(fog.get("falloff", 0.15)))
        gfx.device.set_uniform(prog, "u_FogMaxDistance", float(fog.get("max_distance", 250.0)))
        gfx.device.set_uniform(
            prog,
            "u_FogScatteringColor",
            tuple(float(v) for v in fog.get("scattering_color", (0.78, 0.85, 0.95))),
        )
        gfx.device.set_uniform(prog, "u_FogAnisotropy", float(fog.get("anisotropy", 0.4)))
        gfx.device.set_uniform(prog, "u_FogSunIntensity", float(fog.get("sun_scatter", 1.0)))
        gfx.device.set_uniform(
            prog, "u_FogAmbientMultiplier", float(fog.get("ambient_multiplier", 1.0))
        )
        gfx.device.set_uniform(prog, "u_FogNoiseStrength", float(fog.get("noise_strength", 0.0)))
        gfx.device.set_uniform(prog, "u_FogNoiseScale", float(fog.get("noise_scale", 0.05)))
        gfx.device.set_uniform(
            prog,
            "u_FogWindDirection",
            tuple(float(v) for v in fog.get("wind_direction", (1.0, 0.0, 0.0))),
        )
        gfx.device.set_uniform(prog, "u_FogWindSpeed", float(fog.get("wind_speed", 0.5)))
        gfx.device.set_uniform(prog, "u_FogTime", float(fog.get("time", 0.0)))
        gfx.device.set_uniform(prog, "u_FogStart", float(fog.get("start_distance", 0.0)))
        gfx.device.set_uniform(
            prog, "u_FogShadowStrength", float(fog.get("shadow_strength", 1.0))
        )
        gfx.device.set_uniform(prog, "u_FogSteps", int(fog.get("steps", 32)))

        shadow_enabled = bool(shadow and shadow.get("enabled", False))
        gfx.device.set_uniform(prog, "u_ShadowEnabled", 1 if shadow_enabled else 0)
        matrices = list(shadow.get("matrices", ())) if shadow else []
        identity = np.eye(4, dtype=np.float32)
        for i in range(4):
            matrix = (
                matrices[i]
                if i < len(matrices)
                else (matrices[0] if matrices else identity)
            )
            gfx.device.set_uniform(prog, f"u_ShadowMatrix{i}", matrix)
            gfx.device.set_uniform(prog, f"u_ShadowMap{i}", 4 + i)
            targets = list(shadow.get("textures", ())) if shadow else []
            target = (
                targets[i]
                if i < len(targets)
                else (targets[0] if targets else None)
            )
            if target is not None:
                gfx.device.bind_texture(target, unit=4 + i)
        splits = list(shadow.get("splits", ())) if shadow else []
        while len(splits) < 4:
            splits.append(1e9)
        gfx.device.set_uniform(
            prog, "u_CascadeSplits", tuple(float(s) for s in splits[:4])
        )
        gfx.device.set_uniform(
            prog, "u_CascadeCount", int(shadow.get("count", 1) if shadow else 1)
        )
        forward = shadow.get("camera_forward", (0.0, 0.0, -1.0)) if shadow else (0.0, 0.0, -1.0)
        gfx.device.set_uniform(
            prog, "u_CameraForward", tuple(float(v) for v in forward)
        )
        gfx.device.draw_indexed(self._resources.fullscreen_mesh, prog, index_count=3, instance_count=1)
        gfx.device.end_pass()
        self.diagnostics["composition_passes"] += 1

    def render_particle_simulation(
        self,
        gravity: tuple[float, float, float],
        wind: tuple[float, float, float],
        wind_strength: float,
        turbulence: float,
        buoyancy: float,
        dt: float,
        time: float,
    ) -> None:
        """Run GPU particle simulation compute dispatch."""
        if self.particle_system is None or not self.particle_system.initialized():
            return
        prog = self.particle_system.simulate_program
        if prog is None:
            return
        gfx = self.graphics.device
        gfx.dispatch(
            prog,
            group_x=(self.particle_system.max_particles + 63) // 64,
        )
        self.diagnostics["particle_simulation_dispatches"] += 1

    def render_particle_density_injection(
        self,
        froxel_origin: tuple[float, float, float],
        froxel_size: tuple[float, float, float],
        grid_width: int,
        grid_height: int,
        grid_depth: int,
    ) -> None:
        """Inject GPU particle density into the shared froxel medium."""
        if self.particle_system is None or not self.particle_system.initialized():
            return
        prog = self.particle_system.density_injection_program
        if prog is None:
            return
        gfx = self.graphics.device
        gfx.dispatch(
            prog,
            group_x=(self.particle_system.max_particles + 63) // 64,
        )
        self.diagnostics["particle_density_injection_dispatches"] += 1

    def render_particle_billboards(
        self,
        view_projection: np.ndarray,
        camera_right: tuple[float, float, float],
        camera_up: tuple[float, float, float],
        output_target: object | None = None,
    ) -> None:
        """Render GPU billboard particles."""
        if self.particle_system is None or not self.particle_system.initialized():
            return
        prog = self.particle_system.billboard_program
        if prog is None:
            return
        gfx = self.graphics
        gfx.device.begin_pass(output_target, clear=False)
        gfx.device.set_uniform(prog, "u_ViewProjection", view_projection)
        gfx.device.set_uniform(prog, "u_CameraRight", camera_right)
        gfx.device.set_uniform(prog, "u_CameraUp", camera_up)
        gfx.device.set_uniform(prog, "u_MaxParticles", self.particle_system.max_particles)
        gfx.device.draw_indexed(
            self._resources.billboard_mesh, prog,
            index_count=6,
            instance_count=self.particle_system.max_particles,
        )
        gfx.device.end_pass()
        self.diagnostics["particle_billboard_draws"] += 1

    def shutdown(self) -> None:
        if self.volumetric_system is not None:
            self.volumetric_system.shutdown()
        if self.particle_system is not None:
            self.particle_system.shutdown()
        self._initialized = False


__all__ = [
    "VolumetricPassResources",
    "VolumetricPasses",
]
