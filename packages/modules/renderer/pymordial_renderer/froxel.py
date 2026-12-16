"""W3-4 FroxelGrid: camera-frustum-aligned 3D volumetric grid with GPU resources.

The froxel grid partitions the camera frustum into 3D cells for volumetric
density accumulation, lighting, and integration. Uses nonlinear/logarithmic
depth distribution for efficient resolution near the camera.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(slots=True)
class FroxelGrid:
    """Camera-frustum-aligned 3D volumetric grid.

    Owns GPU resource handles and metadata for the froxel medium. The actual
    GPU textures/buffers are allocated by VolumetricSystem through the
    GraphicsDevice contract.
    """

    width: int = 64
    height: int = 64
    depth_slices: int = 32
    near_distance: float = 0.1
    far_distance: float = 500.0
    depth_distribution: str = "logarithmic"  # "linear" or "logarithmic"
    quality: str = "medium"

    # GPU resource handles (allocated by VolumetricSystem).
    density_texture: object | None = None      # R32_FLOAT 3D texture
    scattering_texture: object | None = None   # RGB32_FLOAT 3D texture
    absorption_texture: object | None = None   # RGB32_FLOAT 3D texture
    emission_texture: object | None = None     # RGB32_FLOAT 3D texture
    transmittance_texture: object | None = None  # R32_FLOAT 3D texture
    radiance_texture: object | None = None     # RGB32_FLOAT 3D texture

    # Compute shader programs.
    density_injection_program: object | None = None
    light_injection_program: object | None = None
    integration_program: object | None = None

    def __post_init__(self) -> None:
        self.width = max(1, int(self.width))
        self.height = max(1, int(self.height))
        self.depth_slices = max(1, int(self.depth_slices))
        self.near_distance = max(0.001, float(self.near_distance))
        self.far_distance = max(self.near_distance * 2.0, float(self.far_distance))
        self.depth_distribution = str(self.depth_distribution)
        self.quality = str(self.quality)

    @property
    def froxel_count(self) -> int:
        return self.width * self.height * self.depth_slices

    @property
    def estimated_bytes_per_froxel(self) -> int:
        """Estimated bytes per froxel for all medium textures."""
        # density(R32=4) + scattering(RGB32=12) + absorption(RGB32=12) +
        # emission(RGB32=12) + transmittance(R32=4) + radiance(RGB32=12)
        return 4 + 12 + 12 + 12 + 4 + 12

    @property
    def estimated_memory_bytes(self) -> int:
        return self.froxel_count * self.estimated_bytes_per_froxel

    def depth_at_slice(self, slice_index: int) -> float:
        """Return the world-space depth at a given froxel slice index."""
        i = float(slice_index)
        n = float(self.depth_slices - 1)
        if n <= 0.0:
            return self.near_distance
        t = i / n
        if self.depth_distribution == "logarithmic":
            # Logarithmic depth: more resolution near camera.
            log_n = math.log2(self.far_distance / self.near_distance)
            depth = self.near_distance * math.pow(2.0, t * log_n)
        else:
            depth = self.near_distance + t * (self.far_distance - self.near_distance)
        return min(max(depth, self.near_distance), self.far_distance)

    def slice_at_depth(self, depth: float) -> int:
        """Return the froxel slice index for a given world-space depth."""
        d = max(self.near_distance, min(self.far_distance, float(depth)))
        n = float(self.depth_slices - 1)
        if n <= 0.0:
            return 0
        if self.depth_distribution == "logarithmic":
            log_n = math.log2(self.far_distance / self.near_distance)
            t = math.log2(d / self.near_distance) / log_n
        else:
            t = (d - self.near_distance) / (self.far_distance - self.near_distance)
        return int(clamp(t * n, 0.0, n))

    def resize(self, width: int, height: int, depth_slices: int) -> None:
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        self.depth_slices = max(1, int(depth_slices))

    def destroy(self, graphics) -> None:
        """Release GPU resources through the graphics device."""
        for handle in (
            self.density_texture,
            self.scattering_texture,
            self.absorption_texture,
            self.emission_texture,
            self.transmittance_texture,
            self.radiance_texture,
        ):
            if handle is not None:
                try:
                    graphics.destroy_texture(handle)
                except Exception:
                    pass
        self.density_texture = None
        self.scattering_texture = None
        self.absorption_texture = None
        self.emission_texture = None
        self.transmittance_texture = None
        self.radiance_texture = None


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


__all__ = [
    "FroxelGrid",
    "clamp",
]
