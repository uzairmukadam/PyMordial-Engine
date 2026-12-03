"""Shared volumetric medium tuning and public participating-media API.

The GPU side of volumetric scattering lives in ``shaders/common/volumetrics.glsl``.
This module is the CPU-side counterpart: a settings surface plus a public
participating-media registry so future Weather/cloud/smoke/effects Modules can
contribute volumetric mediums without modifying ``VolumetricFogPass`` internals.

Core owns the GPU froxel injection/integration/composite pipeline; Modules own
the medium definitions they register through :class:`VolumetricMediumRegistry`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    "VolumetricSettings",
    "VolumetricMedium",
    "VolumetricMediumRegistry",
    "get_volumetric_medium_registry",
]

# Canonical defaults, mirrored by the ``RenderConfig`` fog fields.
_DEFAULT_DENSITY = 0.005
_DEFAULT_HEIGHT_FALLOFF = 0.10
_DEFAULT_ANISOTROPY = 0.65
_DEFAULT_AMBIENT = 0.35
_DEFAULT_DISTANCE = 400.0


@dataclass(slots=True)
class VolumetricSettings:
    """Tuning for a participating volumetric medium.

    Attributes:
        density: Extinction coefficient at the medium's base height (1/m).
        height_falloff: Exponential height falloff rate (1/m).
        anisotropy: Henyey-Greenstein ``g``; positive is forward scattering.
        ambient: Ambient hemisphere in-scattering multiplier.
        distance: Maximum integration distance in metres.
    """

    density: float = _DEFAULT_DENSITY
    height_falloff: float = _DEFAULT_HEIGHT_FALLOFF
    anisotropy: float = _DEFAULT_ANISOTROPY
    ambient: float = _DEFAULT_AMBIENT
    distance: float = _DEFAULT_DISTANCE

    @classmethod
    def from_render_config(cls, config: Any) -> "VolumetricSettings":
        """Builds settings from a ``RenderConfig``-like object.

        Missing attributes fall back to the canonical defaults, so partial
        configs (or plain objects) are accepted.
        """
        return cls(
            density=float(getattr(config, "fog_density", _DEFAULT_DENSITY)),
            height_falloff=float(getattr(config, "fog_height_falloff", _DEFAULT_HEIGHT_FALLOFF)),
            anisotropy=float(getattr(config, "fog_anisotropy", _DEFAULT_ANISOTROPY)),
            ambient=float(getattr(config, "fog_ambient", _DEFAULT_AMBIENT)),
            distance=float(getattr(config, "fog_distance", _DEFAULT_DISTANCE)),
        )


@dataclass(slots=True)
class VolumetricMedium:
    """A named participating volumetric medium contributed by Core or a Module.

    A Module (e.g. Weather, clouds, smoke) registers a :class:`VolumetricMedium`
    through :class:`VolumetricMediumRegistry`. Core's volumetric pass consumes
    registered mediums generically; it never imports a specific Module.

    Attributes:
        id: Unique lowercase dotted identifier (e.g. ``"pymordial.fog"``,
            ``"weather.overcast"``).
        density: Extinction coefficient at the medium's base height (1/m).
        height_falloff: Exponential height falloff rate (1/m).
        anisotropy: Henyey-Greenstein ``g``; positive is forward scattering.
        ambient: Ambient hemisphere in-scattering multiplier.
        distance: Maximum integration distance in metres.
        enabled: Whether this medium contributes this frame.
        weight: Blend weight when multiple mediums overlap (0..1).
    """

    id: str
    density: float = _DEFAULT_DENSITY
    height_falloff: float = _DEFAULT_HEIGHT_FALLOFF
    anisotropy: float = _DEFAULT_ANISOTROPY
    ambient: float = _DEFAULT_AMBIENT
    distance: float = _DEFAULT_DISTANCE
    enabled: bool = True
    weight: float = 1.0

    def to_settings(self) -> VolumetricSettings:
        """Converts this medium to a :class:`VolumetricSettings` for GPU upload."""
        return VolumetricSettings(
            density=self.density,
            height_falloff=self.height_falloff,
            anisotropy=self.anisotropy,
            ambient=self.ambient,
            distance=self.distance,
        )


class VolumetricMediumRegistry:
    """Registry of named participating volumetric media.

    Core registers the default fog medium. Modules register their own mediums
    (weather, clouds, smoke, effects) through ``register``. The registry is the
    single public boundary: Core never imports a Module, and a Module never
    reaches into ``VolumetricFogPass`` internals.
    """

    __slots__ = ("_mediums", "_default_id")

    def __init__(self) -> None:
        self._mediums: dict[str, VolumetricMedium] = {}
        self._default_id: str | None = None

    def register(self, medium: VolumetricMedium, default: bool = False) -> None:
        """Registers a participating medium.

        Args:
            medium: The medium to register.
            default: If True, this medium becomes the default consumed by Core
                when no other medium is selected.
        """
        self._mediums[medium.id] = medium
        if default or self._default_id is None:
            self._default_id = medium.id

    def get(self, medium_id: str) -> VolumetricMedium | None:
        """Returns a registered medium by id, or None."""
        return self._mediums.get(medium_id)

    def get_default(self) -> VolumetricMedium | None:
        """Returns the default medium, or None if none registered."""
        if self._default_id is None:
            return None
        return self._mediums.get(self._default_id)

    def ids(self) -> tuple[str, ...]:
        """Returns all registered medium ids."""
        return tuple(sorted(self._mediums))

    def unregister(self, medium_id: str) -> bool:
        """Removes a registered medium. Returns True if removed."""
        if medium_id not in self._mediums:
            return False
        del self._mediums[medium_id]
        if self._default_id == medium_id:
            self._default_id = next(iter(self._mediums), None)
        return True

    def clear(self) -> None:
        """Removes all registered mediums."""
        self._mediums.clear()
        self._default_id = None


_GLOBAL_VOLUMETRIC_MEDIUM_REGISTRY: VolumetricMediumRegistry = VolumetricMediumRegistry()


def get_volumetric_medium_registry() -> VolumetricMediumRegistry:
    """Retrieves the global default volumetric medium registry."""
    return _GLOBAL_VOLUMETRIC_MEDIUM_REGISTRY


# Register the default Core fog medium so Core is self-sufficient with zero
# Modules loaded.
_GLOBAL_VOLUMETRIC_MEDIUM_REGISTRY.register(
    VolumetricMedium(
        id="pymordial.fog",
        density=_DEFAULT_DENSITY,
        height_falloff=_DEFAULT_HEIGHT_FALLOFF,
        anisotropy=_DEFAULT_ANISOTROPY,
        ambient=_DEFAULT_AMBIENT,
        distance=_DEFAULT_DISTANCE,
        enabled=True,
        weight=1.0,
    ),
    default=True,
)
