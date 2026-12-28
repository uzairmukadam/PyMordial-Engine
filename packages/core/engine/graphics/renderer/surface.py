from __future__ import annotations

from dataclasses import dataclass

from engine import TextureFormat


@dataclass(frozen=True, slots=True)
class SurfaceDataLayout:
    depth_format: TextureFormat = TextureFormat.DEPTH32_FLOAT
    normal_format: TextureFormat = TextureFormat.RGBA16_FLOAT if hasattr(TextureFormat, "RGBA16_FLOAT") else TextureFormat.RGBA32_FLOAT
    base_color_format: TextureFormat = TextureFormat.RGBA32_FLOAT
    material_format: TextureFormat = TextureFormat.RGBA32_FLOAT
    emission_format: TextureFormat = TextureFormat.RGBA32_FLOAT
    identity_format: TextureFormat = TextureFormat.R32_FLOAT


@dataclass(frozen=True, slots=True)
class SurfaceData:
    depth: object
    normal: object
    base_color: object
    material: object
    emission: object
    identity: object


class SurfaceDataTargets:
    """Allocates physical GPU-readable resources behind the semantic SurfaceData contract."""

    def __init__(self, graphics, width: int, height: int) -> None:
        self.graphics = graphics
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        self.layout = SurfaceDataLayout()
        self.depth = graphics.create_render_target(
            self.width,
            self.height,
            TextureFormat.RGBA32_FLOAT,
            TextureFormat.DEPTH32_FLOAT,
        )
        self.normal = graphics.create_render_target(
            self.width,
            self.height,
            self.layout.normal_format,
            self.layout.depth_format,
        )
        self.base_color = graphics.create_render_target(
            self.width,
            self.height,
            self.layout.base_color_format,
            self.layout.depth_format,
        )
        self.material = graphics.create_render_target(
            self.width,
            self.height,
            self.layout.material_format,
            self.layout.depth_format,
        )
        self.emission = graphics.create_render_target(
            self.width,
            self.height,
            self.layout.emission_format,
            self.layout.depth_format,
        )
        self.identity = graphics.create_render_target(
            self.width,
            self.height,
            self.layout.identity_format,
            self.layout.depth_format,
        )

    def destroy(self) -> None:
        for target in (
            self.depth,
            self.normal,
            self.base_color,
            self.material,
            self.emission,
            self.identity,
        ):
            self.graphics.destroy_render_target(target)


class TransmissionTargets:
    """Dedicated G-buffer for transmissive (glass) surfaces.

    Transmissive surfaces are excluded from the opaque SurfaceData targets so
    they never pollute the SSRT occluder depth/G-buffer. Refraction reads the
    transmissive front surface here instead: its depth encodes presence/position
    and the normal drives Snell refraction. Both targets are cleared to
    depth=1 / normal=0 where no transmissive surface is present.
    """

    def __init__(self, graphics, width: int, height: int) -> None:
        self.graphics = graphics
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        layout = SurfaceDataLayout()
        self.depth = graphics.create_render_target(
            self.width,
            self.height,
            TextureFormat.RGBA32_FLOAT,
            TextureFormat.DEPTH32_FLOAT,
        )
        self.normal = graphics.create_render_target(
            self.width,
            self.height,
            layout.normal_format,
            layout.depth_format,
        )
        # Per-material transmission attributes: r=ior, g=thickness,
        # b=roughness, a=transmission.
        self.material = graphics.create_render_target(
            self.width,
            self.height,
            layout.material_format,
            layout.depth_format,
        )
        # Per-material optical tint: rgb=absorption color, a=absorption distance.
        self.tint = graphics.create_render_target(
            self.width,
            self.height,
            layout.base_color_format,
            layout.depth_format,
        )

    def destroy(self) -> None:
        for target in (self.depth, self.normal, self.material, self.tint):
            self.graphics.destroy_render_target(target)
