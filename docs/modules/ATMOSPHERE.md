# Atmosphere

Package: `pymordial-module-atmosphere` → import `pymordial_atmosphere`.

Module-owned physical sky, sun lighting and (future) volumetric clouds/weather.
Core provides only the background shader hook, `RenderLight`, and the
volumetric rendering system.

## Public API

- `AtmosphereSettings` — sun elevation/azimuth, sun light color/intensity,
  shadow toggle, optional custom `SkySettings`
- `AtmosphereModule` — `pymordial.atmosphere` module and background pass
- `SkySettings` — module-owned physical sky parameters

## Example

```python
from pymordial_atmosphere import AtmosphereModule, AtmosphereSettings

atmosphere = AtmosphereModule(AtmosphereSettings(
    sun_elevation=38.0,
    sun_azimuth=35.0,
    sun_light_intensity=3.0,
))
app.add_module_instance(atmosphere)

# After creating the built-in renderer:
atmosphere.sky.turbidity = 2.2
atmosphere.sky.rayleigh_strength = 1.0
atmosphere.bind_renderer(renderer)
```

## Responsibilities

- `AtmosphereModule.bind_renderer(renderer)` installs the module as the
  renderer's `BackgroundPass` and registers a Core directional `RenderLight`
  driven by the sun parameters.
- `set_sun(elevation=..., azimuth=...)` updates the sun and sun light live.
- `set_time_of_day(hours)` drives a simple sunrise/sunset sun arc; set
  `settings.day_cycle_speed` (hours per second) to advance it over time.
- `set_sky_enabled(...)` toggles the sky background.
- `set_cloud_settings(pattern=..., coverage_percent=..., thickness_percent=...,
  wind_speed=..., wind_direction=...)` edits volumetric cloud controls live.
  `wind_direction` is in degrees (0 = +Z, 90 = +X).
- In physical lighting mode, sun color/intensity are derived from sun elevation,
  turbidity and Mie strength, and a sky-derived ambient color is sent to the
  renderer (`Renderer.set_ambient_light`). At night the ambient fades to a dim
  blue fill controlled by `AtmosphereSettings.night_ambient_boost`.
- The night sky uses a `night_horizon_color` → `night_zenith_color` gradient
  with procedural stars and a phase-shaded moon, so it stays readable instead
  of going black. `set_night_settings(moon_phase=..., moon_intensity=...,
  star_density=...)` edits these live; `set_time_of_day(hours)` also arcs the
  moon so it rises where the sun sets.
- Sun and moon share Core's single shadow-casting directional `RenderLight`
  (`celestial_lighting()` blends them by intensity; `drive_sun_light`,
  `drive_moon_light`, `moon_light_intensity`, `moon_light_cast_shadow`), so
  the moon casts the same cascaded shadows as the sun at night. The moon also
  adds a phase- and elevation-scaled ambient contribution (`moon_lighting()`).
- The module supplies the `backgroundEvaluate(...)` shader and uploads its own
  uniforms into the Core deferred background pass.
- Rendering is performed inside the Core deferred pass for pixels without
  geometry; Core keeps only the hook and a flat fallback color.

## SkySettings fields (module-owned)

- Physical sky: `turbidity`, `rayleigh_strength`, `mie_strength`,
  `mie_directional_g`, `atmosphere_distance`, `exposure`
- Sun: `sun_direction`, `sun_color`, `sun_disc_intensity`, `sun_disc_cos`,
  `halo_intensity`, `halo_power`
- Palette: `zenith_color`, `horizon_color`, `ground_color`,
  `night_zenith_color`, `night_horizon_color`, `star_intensity`,
  `star_density`
- Moon: `moon_direction`, `moon_color`, `moon_intensity`,
  `moon_disc_intensity`, `moon_disc_cos`, `moon_halo_intensity`,
  `moon_halo_power`, `moon_phase` (illuminated fraction, 0 = new, 1 = full)
- Reserved for future volumetric clouds: `cloud_coverage`, `cloud_color`,
  `cloud_shadow_color`, `cloud_scale`, `cloud_offset`

## Volumetric fog

`AtmosphereSettings.fog` / `atmosphere.fog` holds `FogSettings`:

- `enabled`, `density`, `base_height`, `falloff`, `start_distance`,
  `max_distance`, `shadow_strength`
- `scattering_color`, `anisotropy`, `sun_scatter`, `ambient_multiplier`
- `noise_strength`, `noise_scale`, `wind_speed`, `wind_direction_degrees`
- `steps` (raymarch step count, default 40)

Cloud quality is fully numeric: `AtmosphereSettings.cloud_steps` (default 56)
and `cloud_view_distance` (raymarch draw distance, default 420), editable via
`set_cloud_settings(steps=..., view_distance=...)`.

Cloud shadows: `cloud_shadow_strength` (0..1) samples the cloud slab along the
ray from each surface point toward the sun, darkening sunlit geometry under
clouds (`set_cloud_settings(shadow_strength=...)`, F3 `CLOUD SHADOWS`).

The module registers a Core `FogSource` with the renderer. Core runs a
depth-aware raymarched height-fog pass over the opaque HDR frame before cloud
layers, lit by the active directional light and ambient color. The marcher
samples the directional shadow cascades, so geometry blocking the sun produces
volumetric light shafts; `shadow_strength` scales that shafting. Use
`atmosphere.set_fog(density=..., falloff=..., ...)` to edit it live. Fog is
disabled while the sky is hidden (menus).

## Applying biome payloads

`atmosphere.set_content_parameters({...})` applies content/look parameters
(for example from a map biome) to cloud, fog, night, sun and sky controls.
Keys include `cloud_pattern`, `cloud_coverage_percent`,
`cloud_thickness_percent`, `fog_enabled`, `fog_density`, `fog_falloff`,
`fog_noise_strength`, `sun_elevation`, `sun_azimuth`, `time_of_day`,
`moon_phase`, `star_density` and `sky_exposure`; unknown keys are ignored.
Quality keys are intentionally rejected here.

`atmosphere.set_quality_profile({...})` owns global performance quality and is
kept separate from biomes: `cloud_steps`, `cloud_view_distance`,
`cloud_shadows_enabled`, `fog_steps`, `fog_max_distance`. The profile is stored
and can be re-applied with `apply_quality_profile()` (the template re-applies
it after each biome change so low-end quality stays consistent everywhere).

```python
atmosphere.set_quality_profile({
    "cloud_steps": 40, "cloud_view_distance": 320,
    "cloud_shadows_enabled": False, "fog_steps": 28,
})
streamer.add_event_listener(
    "biome_changed",
    lambda event, trigger, s: (
        atmosphere.set_content_parameters(s.biome_parameters()),
        atmosphere.apply_quality_profile(),
    ),
)
```

## Debug options

`AtmosphereModule.register_debug_options(options)` exposes the module's
parameters to the Core F3 menu with ranges and formatters: cloud pattern,
coverage, thickness, speed and direction; time of day and day cycle; moon
phase, brightness, moonlight and star density; sun elevation/azimuth, ambient
intensity and sky exposure, plus sky/cloud toggles and a `VOLUMETRIC FOG`
section (toggle, density, base height, falloff, max distance, start distance,
light shafts, sun scatter, ambient, anisotropy, noise, wind, quality and
steps) plus cloud step count and view distance. Getters read live module
state, so the rows stay accurate when a game changes values elsewhere.

## Weather presets

The module intentionally ships no named weather presets. Games compose their
own weather from the cloud and sky parameters above (for example by keeping a
table of `(pattern, coverage_percent, thickness_percent, wind_speed,
wind_direction)` values and interpolating them in game code).

Nothing else is required: the module hook renders behind world geometry and is
available to the renderer's reflection/refraction paths.
