"""Graphics light descriptions (NC-3).

Lights describe lighting intent, not renderer implementation. The public API
does not promise clustered/deferred/forward+; those are internal choices.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class DirectionalLight:
    """Directional light (e.g. sun)."""

    direction: np.ndarray = field(default_factory=lambda: np.array([0.0, -1.0, 0.0], dtype=np.float32))
    color: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0, 1.0], dtype=np.float32))
    intensity: float = 1.0


@dataclass(slots=True)
class PointLight:
    """Point light."""

    position: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0], dtype=np.float32))
    color: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0, 1.0], dtype=np.float32))
    intensity: float = 1.0
    radius: float = 10.0


@dataclass(slots=True)
class SpotLight:
    """Spot light."""

    position: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0], dtype=np.float32))
    direction: np.ndarray = field(default_factory=lambda: np.array([0.0, -1.0, 0.0], dtype=np.float32))
    color: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0, 1.0], dtype=np.float32))
    intensity: float = 1.0
    radius: float = 10.0
    inner_angle: float = 30.0
    outer_angle: float = 45.0


__all__ = ["DirectionalLight", "PointLight", "SpotLight"]
