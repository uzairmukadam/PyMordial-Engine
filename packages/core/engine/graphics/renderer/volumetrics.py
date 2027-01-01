"""W3-4 Volumetric core: VolumeMaterial, VolumeDensitySource, source registry.

Defines the shared participating-medium contract consumed by the centralized
VolumetricSystem. All density sources (global fog, height fog, local volumes,
procedural clouds, particle injection) implement this contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math

import numpy as np


class VolumeSourceType(str, Enum):
    """Classification of density source."""

    GLOBAL_ATMOSPHERE = "global_atmosphere"
    HEIGHT_FOG = "height_fog"
    LOCAL_BOX = "local_box"
    LOCAL_SPHERE = "local_sphere"
    PROCEDURAL = "procedural"
    CLOUD = "cloud"
    FOG = "fog"
    PARTICLE_DENSITY = "particle_density"
    CUSTOM = "custom"


@dataclass(slots=True)
class VolumeMaterial:
    """Renderer-owned optical properties for participating media.

    extinction = scattering + absorption (where the representation requires it).
    All values validated for optical safety.
    """

    density_multiplier: float = 1.0
    scattering_color: tuple[float, float, float] = (0.8, 0.9, 1.0)
    absorption_color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    anisotropy: float = 0.0  # Henyey-Greenstein g, [-1, 1]
    emission: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        self.density_multiplier = max(0.0, float(self.density_multiplier))
        self.scattering_color = tuple(max(0.0, float(c)) for c in self.scattering_color)
        self.absorption_color = tuple(max(0.0, float(c)) for c in self.absorption_color)
        self.anisotropy = max(-1.0, min(1.0, float(self.anisotropy)))
        self.emission = tuple(max(0.0, float(c)) for c in self.emission)

    @property
    def scattering(self) -> tuple[float, float, float]:
        """Scattering coefficient = density * scattering_color."""
        m = self.density_multiplier
        return (
            self.scattering_color[0] * m,
            self.scattering_color[1] * m,
            self.scattering_color[2] * m,
        )

    @property
    def absorption(self) -> tuple[float, float, float]:
        """Absorption coefficient = density * absorption_color."""
        m = self.density_multiplier
        return (
            self.absorption_color[0] * m,
            self.absorption_color[1] * m,
            self.absorption_color[2] * m,
        )

    @property
    def extinction(self) -> tuple[float, float, float]:
        """Extinction coefficient = scattering + absorption."""
        s = self.scattering
        a = self.absorption
        return (s[0] + a[0], s[1] + a[1], s[2] + a[2])

    def is_empty(self) -> bool:
        """True when the medium contributes no scattering/absorption/emission."""
        return (
            self.density_multiplier <= 0.0
            and max(self.scattering_color) <= 0.0
            and max(self.absorption_color) <= 0.0
            and max(self.emission) <= 0.0
        )


@dataclass(slots=True)
class VolumeDensitySource:
    """Shared density-source contract.

    Sources register with VolumetricSystem and contribute density/optical
    properties to the shared froxel medium via GPU injection.
    """

    source_id: str
    source_type: VolumeSourceType = VolumeSourceType.CUSTOM
    enabled: bool = True
    bounds: tuple[float, float, float, float, float, float] = (
        -10.0, -10.0, -10.0, 10.0, 10.0, 10.0
    )  # minx, miny, minz, maxx, maxy, maxz
    transform: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float32))
    material: VolumeMaterial = field(default_factory=VolumeMaterial)
    density: float = 0.1
    quality: str = "medium"
    motion_enabled: bool = False
    wind_direction: tuple[float, float, float] = (1.0, 0.0, 0.0)
    wind_speed: float = 1.0
    turbulence: float = 0.1
    animated_offset: float = 0.0

    def __post_init__(self) -> None:
        self.transform = np.asarray(self.transform, dtype=np.float32)
        if self.transform.shape != (4, 4):
            self.transform = np.eye(4, dtype=np.float32)

    def density_at(self, world_position: np.ndarray, time: float = 0.0) -> float:
        """Evaluate density at a world position. Override in subclasses."""
        return float(self.density) * self.material.density_multiplier

    def optical_at(self, world_position: np.ndarray, time: float = 0.0) -> VolumeMaterial:
        """Evaluate optical material at a world position."""
        return self.material

    def update(self, time: float, dt: float) -> None:
        """Per-frame source update (coarse parameters only)."""
        if self.motion_enabled:
            self.animated_offset = (self.animated_offset + self.wind_speed * dt) % 1000.0


@dataclass(slots=True)
class GlobalAtmosphereSource(VolumeDensitySource):
    """Global atmospheric density with distance-dependent extinction."""

    base_density: float = 0.02
    height_falloff: float = 0.0
    max_distance: float = 500.0
    scattering_color: tuple[float, float, float] = (0.8, 0.9, 1.0)
    absorption_color: tuple[float, float, float] = (0.01, 0.01, 0.015)

    def __post_init__(self) -> None:
        VolumeDensitySource.__post_init__(self)
        self.source_type = VolumeSourceType.GLOBAL_ATMOSPHERE
        self.material = VolumeMaterial(
            density_multiplier=self.base_density,
            scattering_color=self.scattering_color,
            absorption_color=self.absorption_color,
        )
        self.bounds = (-1e6, -1e6, -1e6, 1e6, 1e6, 1e6)

    def density_at(self, world_position: np.ndarray, time: float = 0.0) -> float:
        height = float(world_position[1])
        falloff = math.exp(-abs(height) * max(self.height_falloff, 0.0001))
        return float(self.base_density) * falloff * self.material.density_multiplier


@dataclass(slots=True)
class HeightFogSource(VolumeDensitySource):
    """Height-dependent density for morning/distant fog."""

    reference_height: float = 0.0
    falloff: float = 1.0
    base_density: float = 0.1
    noise_modulation: float = 0.0

    def __post_init__(self) -> None:
        VolumeDensitySource.__post_init__(self)
        self.source_type = VolumeSourceType.HEIGHT_FOG
        self.material = VolumeMaterial(
            density_multiplier=self.base_density,
            scattering_color=(0.9, 0.95, 1.0),
            absorption_color=(0.0, 0.0, 0.0),
        )

    def density_at(self, world_position: np.ndarray, time: float = 0.0) -> float:
        height = float(world_position[1])
        rel = max(0.0, self.reference_height - height)
        falloff = math.exp(-rel * max(self.falloff, 0.0001))
        density = float(self.base_density) * falloff * self.material.density_multiplier
        if self.noise_modulation > 0.0:
            # Simple deterministic noise modulation.
            n = (
                math.sin(world_position[0] * 0.5 + time * 0.5)
                * math.cos(world_position[2] * 0.5 + time * 0.3)
                * 0.5
                + 0.5
            )
            density *= 1.0 + self.noise_modulation * n
        return max(0.0, density)


@dataclass(slots=True)
class LocalBoxSource(VolumeDensitySource):
    """Bounded box-shaped local volume."""

    size: tuple[float, float, float] = (4.0, 4.0, 4.0)
    edge_falloff: float = 1.0

    def __post_init__(self) -> None:
        VolumeDensitySource.__post_init__(self)
        self.source_type = VolumeSourceType.LOCAL_BOX
        half = np.asarray(self.size, dtype=np.float32) * 0.5
        self.bounds = tuple(
            float(v) for v in np.concatenate((-half, half))
        )

    def density_at(self, world_position: np.ndarray, time: float = 0.0) -> float:
        # Transform into local space.
        inv = np.linalg.inv(self.transform)
        local = inv @ np.append(world_position, 1.0)
        local = local[:3] / max(local[3], 1e-6)
        half = np.asarray(self.size, dtype=np.float32) * 0.5
        # Distance outside box in each axis.
        outside = np.maximum(np.abs(local) - half, 0.0)
        dist = float(np.linalg.norm(outside))
        if dist <= 0.0:
            return float(self.density) * self.material.density_multiplier
        # Soft edge falloff.
        falloff = math.exp(-dist * max(self.edge_falloff, 0.0001))
        return float(self.density) * falloff * self.material.density_multiplier


@dataclass(slots=True)
class LocalSphereSource(VolumeDensitySource):
    """Bounded sphere-shaped local volume."""

    radius: float = 4.0
    edge_falloff: float = 1.0

    def __post_init__(self) -> None:
        VolumeDensitySource.__post_init__(self)
        self.source_type = VolumeSourceType.LOCAL_SPHERE
        r = float(self.radius)
        self.bounds = (-r, -r, -r, r, r, r)

    def density_at(self, world_position: np.ndarray, time: float = 0.0) -> float:
        inv = np.linalg.inv(self.transform)
        local = inv @ np.append(world_position, 1.0)
        local = local[:3] / max(local[3], 1e-6)
        dist = float(np.linalg.norm(local))
        if dist <= float(self.radius):
            return float(self.density) * self.material.density_multiplier
        falloff = math.exp(-(dist - float(self.radius)) * max(self.edge_falloff, 0.0001))
        return float(self.density) * falloff * self.material.density_multiplier


@dataclass(slots=True)
class ProceduralSource(VolumeDensitySource):
    """Procedural 3D noise density source."""

    noise_scale: float = 0.5
    noise_octaves: int = 3
    density_threshold: float = 0.4
    density_contrast: float = 2.0
    animate: bool = False
    animation_speed: float = 0.5

    def __post_init__(self) -> None:
        VolumeDensitySource.__post_init__(self)
        self.source_type = VolumeSourceType.PROCEDURAL

    def density_at(self, world_position: np.ndarray, time: float = 0.0) -> float:
        p = np.asarray(world_position, dtype=np.float32) * float(self.noise_scale)
        if self.animate:
            p = p + np.array([time * self.animation_speed, 0.0, 0.0], dtype=np.float32)
        # Deterministic pseudo-noise via sine summation.
        n = 0.0
        amplitude = 1.0
        frequency = 1.0
        for _ in range(max(1, self.noise_octaves)):
            n += amplitude * math.sin(float(p[0]) * frequency + float(p[1]) * frequency)
            amplitude *= 0.5
            frequency *= 2.0
        n = n * 0.5 + 0.5  # [0, 1]
        # Threshold + contrast.
        n = (n - self.density_threshold) * self.density_contrast
        n = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, n))))  # sigmoid
        return float(n) * float(self.density) * self.material.density_multiplier


@dataclass(slots=True)
class CloudSource(VolumeDensitySource):
    """Procedural cloud-density source."""

    altitude_min: float = 100.0
    altitude_max: float = 2000.0
    coverage: float = 0.4
    density_threshold: float = 0.5
    coverage_percent: float = 35.0
    thickness_percent: float = 50.0
    noise_scale: float = 0.01
    contrast: float = 3.0
    noise_octaves: int = 4
    # Generic formation shaping controls (cumulus / stratus / cirrus / storm).
    warp_strength: float = 0.55
    detail_strength: float = 0.1
    erosion_strength: float = 0.06
    vertical_bias: float = 0.0
    vertical_softness: float = 0.3
    noise_style: int = 0
    ambient_multiplier: float = 1.0
    lighting_scale: float = 1.0
    wind_direction: tuple[float, float, float] = (1.0, 0.0, 0.0)
    wind_speed: float = 2.0
    # Quality controls: explicit raymarch steps (0 = derive from quality) and
    # the distance over which the cloud layer is rendered.
    steps: int = 0
    view_distance: float = 420.0

    def __post_init__(self) -> None:
        VolumeDensitySource.__post_init__(self)
        self.source_type = VolumeSourceType.CLOUD
        self.bounds = (-1e4, self.altitude_min, -1e4, 1e4, self.altitude_max, 1e4)

    def density_at(self, world_position: np.ndarray, time: float = 0.0) -> float:
        height = float(world_position[1])
        if height < self.altitude_min or height > self.altitude_max:
            return 0.0
        # Altitude falloff.
        h_rel = (height - self.altitude_min) / max(self.altitude_max - self.altitude_min, 0.001)
        h_falloff = 1.0 - abs(h_rel - 0.5) * 2.0
        h_falloff = max(0.0, min(1.0, h_falloff))
        # Wind-driven noise offset.
        offset = np.array(
            [
                self.wind_direction[0] * self.wind_speed * time,
                0.0,
                self.wind_direction[2] * self.wind_speed * time,
            ],
            dtype=np.float32,
        )
        p = np.asarray(world_position, dtype=np.float32) * 0.01 + offset
        n = 0.0
        amplitude = 1.0
        frequency = 1.0
        for _ in range(max(1, self.noise_octaves)):
            n += amplitude * math.sin(float(p[0]) * frequency + float(p[2]) * frequency)
            amplitude *= 0.5
            frequency *= 2.0
        n = n * 0.5 + 0.5
        n = (n - self.coverage) * 3.0
        n = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, n))))
        return float(n) * h_falloff * float(self.density) * self.material.density_multiplier


@dataclass(slots=True)
class FogSource(VolumeDensitySource):
    """Raymarched height-fog configuration consumed by the fog pass."""

    base_height: float = 0.0
    falloff: float = 0.15
    start_distance: float = 0.0
    max_distance: float = 250.0
    shadow_strength: float = 1.0
    scattering_color: tuple[float, float, float] = (0.78, 0.85, 0.95)
    anisotropy: float = 0.4
    sun_scatter: float = 1.0
    ambient_multiplier: float = 1.0
    noise_strength: float = 0.0
    noise_scale: float = 0.05
    wind_speed: float = 0.5
    wind_direction: tuple[float, float, float] = (1.0, 0.0, 0.0)
    # Explicit raymarch step override (0 = derive from quality).
    steps: int = 0

    def __post_init__(self) -> None:
        VolumeDensitySource.__post_init__(self)
        self.source_type = VolumeSourceType.FOG
        self.bounds = (-1e5, -1e4, -1e5, 1e5, 1e4, 1e5)
        self.material = VolumeMaterial(
            density_multiplier=1.0,
            scattering_color=self.scattering_color,
            absorption_color=(0.0, 0.0, 0.0),
            anisotropy=self.anisotropy,
        )


__all__ = [
    "VolumeSourceType",
    "VolumeMaterial",
    "VolumeDensitySource",
    "GlobalAtmosphereSource",
    "HeightFogSource",
    "LocalBoxSource",
    "LocalSphereSource",
    "ProceduralSource",
    "CloudSource",
    "FogSource",
]
