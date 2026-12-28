# Atmosphere

Package: `pymordial-module-atmosphere` → import `pymordial_atmosphere`.

Procedural sky, moving clouds and sun lighting. The Core renderer owns the
procedural sky/cloud background pass (`SkySettings`) and the lighting primitive
(`RenderLight`); this module owns the artistic/game policy and can optionally
drive a Core directional light from the same sun parameters.

## Public API

- `AtmosphereSettings` — sun elevation/azimuth, sun light color/intensity,
  `sun_light_cast_shadow` (default `True`), cloud animation, optional custom
  `SkySettings`
- `AtmosphereModule` — `pymordial.atmosphere` Core module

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
atmosphere.sky.zenith_color = (0.06, 0.16, 0.42)
atmosphere.sky.horizon_color = (0.55, 0.70, 0.92)
atmosphere.sky.cloud_coverage = 0.45
atmosphere.bind_renderer(renderer)
```

## Responsibilities

- `AtmosphereModule.bind_renderer(renderer)` installs the module's `SkySettings`
  on the renderer and, when `drive_sun_light=True`, registers a Core
  `RenderLight(kind="directional")` driven from `sun_elevation` /
  `sun_azimuth` / `sun_light_color` / `sun_light_intensity`.
- `on_update` drifts the cloud offset when `animate_clouds=True`.
- `set_sun(elevation=..., azimuth=...)` updates the sun and sun light live.
- Rendering (sky gradient, sun disc/halo, cloud fbm) is done by the renderer's
  built-in deferred background pass using the `SkySettings` fields.

## SkySettings fields (Core renderer)

- `enabled`, `sun_direction`, `sun_color`, `sun_disc_intensity`,
  `sun_disc_cos`, `halo_intensity`, `halo_power`
- `zenith_color`, `horizon_color`, `ground_color`
- `cloud_coverage`, `cloud_color`, `cloud_shadow_color`, `cloud_scale`,
  `cloud_offset`

Nothing else is required: the renderer uses these values for pixels with no
geometry, so the sky automatically appears behind world geometry, reflects in
SSR where the screen-space tracer can find it, and is sampled by the
transparent/refraction path.
