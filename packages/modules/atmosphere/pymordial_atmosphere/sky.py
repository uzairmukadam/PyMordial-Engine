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
    night_zenith_color: tuple[float, float, float] = (0.020, 0.032, 0.070)
    night_horizon_color: tuple[float, float, float] = (0.055, 0.078, 0.150)
    star_intensity: float = 0.85
    # Fraction of sky cells that contain a star (0..1).
    star_density: float = 0.014

    # Moon: direction points from the scene toward the moon.
    moon_direction: tuple[float, float, float] = (-0.35, 0.42, 0.55)
    moon_color: tuple[float, float, float] = (0.82, 0.88, 1.0)
    moon_intensity: float = 1.0
    moon_disc_intensity: float = 1.4
    moon_disc_cos: float = 0.9992
    moon_halo_intensity: float = 0.25
    moon_halo_power: float = 120.0
    # Illuminated fraction: 0 = new moon, 0.5 = quarter, 1 = full moon.
    moon_phase: float = 0.65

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
uniform vec3 u_SkyNightZenithColor;
uniform vec3 u_SkyNightHorizonColor;
uniform float u_SkyStarIntensity;
uniform float u_SkyStarDensity;
uniform vec3 u_SkyMoonDirection;
uniform vec3 u_SkyMoonColor;
uniform float u_SkyMoonIntensity;
uniform float u_SkyMoonDiscIntensity;
uniform float u_SkyMoonDiscCos;
uniform float u_SkyMoonHaloIntensity;
uniform float u_SkyMoonHaloPower;
uniform float u_SkyMoonPhase;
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

    float night = smoothstep(0.08, -0.18, sun_dir.y);

    // Moon: phase-shaded disc plus soft halo, only visible at night.
    vec3 moon_dir = normalize(u_SkyMoonDirection);
    float moon_dot = max(dot(dir, moon_dir), 0.0);
    float moon_disc = smoothstep(u_SkyMoonDiscCos, u_SkyMoonDiscCos + 0.0006, moon_dot);
    vec3 moon = u_SkyMoonColor * pow(moon_dot, max(u_SkyMoonHaloPower, 1.0))
        * u_SkyMoonHaloIntensity;
    if (moon_disc > 0.0) {
        vec3 moon_right = normalize(cross(moon_dir, vec3(0.0, 1.0, 0.0)));
        vec3 moon_up = cross(moon_right, moon_dir);
        float sin_radius = sqrt(max(1.0 - u_SkyMoonDiscCos * u_SkyMoonDiscCos, 1e-6));
        vec2 mp = vec2(dot(dir, moon_right), dot(dir, moon_up)) / sin_radius;
        float lit = clamp(u_SkyMoonPhase, 0.0, 1.0);
        float terminator = (1.0 - 2.0 * lit) * sqrt(max(1.0 - mp.y * mp.y, 0.0));
        float shaded = smoothstep(terminator - 0.08, terminator + 0.08, mp.x);
        float surface = 0.05 + 0.95 * shaded;
        moon += u_SkyMoonColor * moon_disc * surface * u_SkyMoonDiscIntensity;
    }
    moon *= u_SkyMoonIntensity * night * smoothstep(0.0, 0.02, dir.y);

    if (dir.y < 0.0) {
        float ground_t = clamp(-dir.y * 3.0, 0.0, 1.0);
        color = mix(color, u_SkyGroundColor, ground_t);
    }
    vec3 night_sky = mix(u_SkyNightHorizonColor, u_SkyNightZenithColor, t);
    if (dir.y > 0.0) {
        vec3 star_p = dir * 220.0;
        vec3 star_cell = floor(star_p);
        vec3 star_local = fract(star_p) - 0.5;
        float star_rnd = fract(
            sin(dot(star_cell, vec3(12.9898, 78.233, 37.719))) * 43758.5453
        );
        float star_radius = mix(0.16, 0.32, star_rnd);
        float star = smoothstep(star_radius, 0.0, length(star_local))
            * step(1.0 - u_SkyStarDensity, star_rnd);
        night_sky += vec3(0.85, 0.9, 1.0) * star * u_SkyStarIntensity
            * smoothstep(0.0, 0.12, dir.y);
    }
    color = mix(color, night_sky, night);
    // Added after the night blend so the moon is not overwritten by it.
    color += moon;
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
