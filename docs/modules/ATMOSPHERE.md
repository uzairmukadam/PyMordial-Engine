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
- `set_sky_enabled(...)` toggles the sky background.
- In physical lighting mode, sun color/intensity are derived from sun elevation,
  turbidity and Mie strength, and a sky-derived ambient color is sent to the
  renderer (`Renderer.set_ambient_light`).
- The module supplies the `backgroundEvaluate(...)` shader and uploads its own
  uniforms into the Core deferred background pass.
- Rendering is performed inside the Core deferred pass for pixels without
  geometry; Core keeps only the hook and a flat fallback color.

## SkySettings fields (module-owned)

- Physical sky: `turbidity`, `rayleigh_strength`, `mie_strength`,
  `mie_directional_g`, `atmosphere_distance`, `exposure`
- Sun: `sun_direction`, `sun_color`, `sun_disc_intensity`, `sun_disc_cos`,
  `halo_intensity`, `halo_power`
- Palette: `zenith_color`, `horizon_color`, `ground_color`, `night_color`
- Reserved for future volumetric clouds: `cloud_coverage`, `cloud_color`,
  `cloud_shadow_color`, `cloud_scale`, `cloud_offset`

Nothing else is required: the module hook renders behind world geometry and is
available to the renderer's reflection/refraction paths.
