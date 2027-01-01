"""Physical sky settings and shader owned by the Atmosphere module."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class SkySettings:
    """Module-owned physical sky parameters (linear HDR colors)."""

    enabled: bool = True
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
    night_color: tuple[float, float, float] = (0.004, 0.006, 0.016)

    # Physical scattering controls.
    turbidity: float = 2.0
    rayleigh_strength: float = 1.0
    mie_strength: float = 0.6
    mie_directional_g: float = 0.76
    atmosphere_distance: float = 1.0
    exposure: float = 1.25

    # Reserved for the future volumetric cloud/weather system.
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
uniform vec3 u_SkyNightColor;
uniform float u_SkySunDiscIntensity;
uniform float u_SkySunDiscCos;
uniform float u_SkyHaloIntensity;
uniform float u_SkyHaloPower;
uniform float u_SkyTurbidity;
uniform float u_SkyRayleigh;
uniform float u_SkyMie;
uniform float u_SkyMieG;
uniform float u_SkyAtmosphereDistance;
uniform float u_SkyExposure;

vec3 skyEvaluate(vec3 dir) {
    dir = normalize(dir);
    vec3 sun_dir = normalize(u_SkySunDirection);
    float sun_dot = max(dot(dir, sun_dir), 0.0);
    float up = max(dir.y, 0.0);
    float view_air = 1.0 / (up + 0.16);
    float sun_air = 1.0 / (max(sun_dir.y, 0.0) + 0.16);
    float turbidity = max(u_SkyTurbidity, 0.1);
    vec3 beta_r = vec3(5.8e-6, 13.5e-6, 33.1e-6) * 160.0 * max(u_SkyRayleigh, 0.0);
    vec3 beta_m = vec3(7.5e-6) * 160.0 * max(u_SkyMie, 0.0) * turbidity;
    vec3 tau_view = (beta_r + beta_m) * view_air * max(u_SkyAtmosphereDistance, 0.01);
    vec3 tau_sun = (beta_r + beta_m) * sun_air * max(u_SkyAtmosphereDistance, 0.01);
    vec3 trans_view = exp(-tau_view);
    vec3 trans_sun = exp(-tau_sun);
    float phase_r = 0.75 * (1.0 + sun_dot * sun_dot);
    float g = clamp(u_SkyMieG, -0.95, 0.95);
    float denom = max(1.0 + g * g - 2.0 * g * sun_dot, 1e-4);
    float phase_m = (1.0 - g * g) / (12.56637 * pow(denom, 1.5));
    vec3 scatter = u_SkySunColor * trans_sun
        * (beta_r * phase_r * 120.0 + beta_m * phase_m * 45.0)
        * (1.0 - trans_view)
        * max(u_SkyExposure, 0.0);
    float t = pow(clamp(dir.y, 0.0, 1.0), 0.45);
    vec3 art = mix(u_SkyHorizonColor, u_SkyZenithColor, t)
        * (0.45 + 0.65 * t) * max(u_SkyExposure, 0.0);
    vec3 color = scatter + art;
    color += u_SkySunColor * pow(sun_dot, max(u_SkyHaloPower, 1.0)) * u_SkyHaloIntensity;
    float disc = smoothstep(u_SkySunDiscCos, u_SkySunDiscCos + 0.0008, sun_dot);
    color += u_SkySunColor * disc * u_SkySunDiscIntensity;
    if (dir.y < 0.0) {
        float ground_t = clamp(-dir.y * 3.0, 0.0, 1.0);
        color = mix(color, u_SkyGroundColor, ground_t);
    }
    float night = smoothstep(0.08, -0.18, sun_dir.y);
    color = mix(color, u_SkyNightColor, night);
    return color;
}

vec3 backgroundEvaluate(vec2 uv, mat4 inv_projection, mat4 inv_view) {
    if (u_SkyEnabled == 0) {
        return vec3(0.04, 0.06, 0.10);
    }
    vec2 ndc = uv * 2.0 - 1.0;
    vec4 view_h = inv_projection * vec4(ndc, 1.0, 1.0);
    vec3 view_dir = normalize(view_h.xyz / max(abs(view_h.w), 1e-6));
    vec3 world_dir = normalize((inv_view * vec4(view_dir, 0.0)).xyz);
    return skyEvaluate(world_dir);
}
"""


__all__ = ["SkySettings", "SKY_SHADER"]
