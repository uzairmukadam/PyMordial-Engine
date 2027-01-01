"""Volumetric height fog settings owned by the Atmosphere module."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class FogSettings:
    """Parameters for the module-owned volumetric fog pass."""

    enabled: bool = False
    density: float = 0.02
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
    wind_direction_degrees: float = 0.0
    quality: str = "medium"


__all__ = ["FogSettings"]
