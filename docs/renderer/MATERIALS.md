# Materials and SurfaceData

W3-1 implements:

- `STANDARD_PBR`
- `UNLIT`

`RendererMaterial` owns shading model, alpha model, base color, metallic,
roughness, emissive and feature masks. Shader variants are key-cached by
shading model, geometry mode, skinning, alpha and pass type.

`SurfaceData` is semantic:

| Field | Physical storage |
|---|---|
| depth | Core depth attachment |
| normal | Surface pass normal output |
| base_color | RGBA surface/forward output |
| metallic/roughness | Surface pass/material constants |
| emissive | Surface pass/emissive output |
| object/material identity | reserved semantic identity |

Normal mapping and texture binding are extension points. W3-1 uses stable
material parameters and simple generated geometry.
