"""Procedural sky and cloud settings for the built-in renderer.

The renderer owns the sky rasterization (a fullscreen background pass that
runs inside the deferred lighting shader for pixels without geometry). The
first-party Atmosphere module configures these settings and can drive a Core
directional light from the same sun parameters.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class SkySettings:
    """Renderer-side sky and cloud parameters (linear HDR colors)."""

    enabled: bool = False
    # Direction pointing from the scene toward the sun.
    sun_direction: tuple[float, float, float] = (0.35, 0.55, -0.55)
    sun_color: tuple[float, float, float] = (1.0, 0.93, 0.80)
    sun_disc_intensity: float = 4.0
    sun_disc_cos: float = 0.9995
    halo_intensity: float = 0.55
    halo_power: float = 24.0

    zenith_color: tuple[float, float, float] = (0.08, 0.20, 0.48)
    horizon_color: tuple[float, float, float] = (0.48, 0.64, 0.86)
    ground_color: tuple[float, float, float] = (0.04, 0.05, 0.07)

    cloud_coverage: float = 0.40
    cloud_color: tuple[float, float, float] = (0.92, 0.95, 1.0)
    cloud_shadow_color: tuple[float, float, float] = (0.45, 0.52, 0.62)
    cloud_scale: float = 1.7
    cloud_offset: tuple[float, float] = (0.0, 0.0)


SKY_SHADER = r"""
uniform int u_SkyEnabled;
uniform vec3 u_SkySunDirection;
uniform vec3 u_SkySunColor;
uniform vec3 u_SkyZenithColor;
uniform vec3 u_SkyHorizonColor;
uniform vec3 u_SkyGroundColor;
uniform float u_SkySunDiscIntensity;
uniform float u_SkySunDiscCos;
uniform float u_SkyHaloIntensity;
uniform float u_SkyHaloPower;
uniform vec3 u_SkyCloudColor;
uniform vec3 u_SkyCloudShadowColor;
uniform float u_SkyCloudCoverage;
uniform float u_SkyCloudScale;
uniform vec2 u_SkyCloudOffset;

float skyHash21(vec2 p) {
    p = fract(p * vec2(123.34, 345.45));
    p += dot(p, p + 34.345);
    return fract(p.x * p.y);
}

float skyNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = skyHash21(i);
    float b = skyHash21(i + vec2(1.0, 0.0));
    float c = skyHash21(i + vec2(0.0, 1.0));
    float d = skyHash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float skyFbm(vec2 p) {
    float total = 0.0;
    float amp = 0.55;
    mat2 rot = mat2(0.8, -0.6, 0.6, 0.8);
    for (int i = 0; i < 5; i++) {
        total += amp * skyNoise(p);
        p = rot * p * 2.03 + vec2(11.7, 5.3);
        amp *= 0.5;
    }
    return total;
}

vec3 skyEvaluate(vec3 dir) {
    float y = dir.y;
    vec3 sun_dir = normalize(u_SkySunDirection);
    float sun_dot = max(dot(dir, sun_dir), 0.0);
    float t = pow(clamp(y, 0.0, 1.0), 0.45);
    vec3 color = mix(u_SkyHorizonColor, u_SkyZenithColor, t);
    if (y < 0.0) {
        color = mix(u_SkyHorizonColor * 0.55, u_SkyGroundColor, clamp(-y * 3.0, 0.0, 1.0));
    }
    color += u_SkySunColor * pow(sun_dot, max(u_SkyHaloPower, 1.0)) * u_SkyHaloIntensity;
    float disc = smoothstep(u_SkySunDiscCos, u_SkySunDiscCos + 0.0006, sun_dot);
    color += u_SkySunColor * disc * u_SkySunDiscIntensity;
    if (u_SkyCloudCoverage > 0.001 && y > 0.005) {
        vec2 cloud_uv = (dir.xz / (y + 0.22)) * u_SkyCloudScale + u_SkyCloudOffset;
        float density = skyFbm(cloud_uv);
        float threshold = 1.0 - u_SkyCloudCoverage;
        float cloud = smoothstep(threshold, threshold + 0.22, density);
        cloud *= smoothstep(0.0, 0.08, y);
        vec3 cloud_lit = mix(u_SkyCloudShadowColor, u_SkyCloudColor, clamp(density * 1.2, 0.0, 1.0));
        cloud_lit *= 0.75 + 0.25 * sun_dot;
        color = mix(color, cloud_lit, clamp(cloud * 0.85, 0.0, 1.0));
    }
    return color;
}

vec3 skyBackground(vec2 uv, mat4 inv_projection, mat4 inv_view) {
    vec2 ndc = uv * 2.0 - 1.0;
    vec4 view_h = inv_projection * vec4(ndc, 1.0, 1.0);
    vec3 view_dir = normalize(view_h.xyz / max(abs(view_h.w), 1e-6));
    vec3 world_dir = normalize((inv_view * vec4(view_dir, 0.0)).xyz);
    return skyEvaluate(world_dir);
}
"""

__all__ = ["SkySettings", "SKY_SHADER"]
