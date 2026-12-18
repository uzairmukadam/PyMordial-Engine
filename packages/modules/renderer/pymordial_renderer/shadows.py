from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass(slots=True)
class ShadowDiagnostics:
    enabled: bool = True
    directional_allocations: int = 0
    spot_allocations: int = 0
    point_allocations: int = 0
    rendered: int = 0
    cached: int = 0
    invalidated: int = 0


@dataclass(slots=True)
class ShadowSettings:
    """Shadow configuration owned by the ShadowManager."""

    enabled: bool = True
    resolution: int = 1024
    bias: float = 0.0015
    normal_offset: float = 0.015
    pcf_enabled: bool = True
    max_distance: float = 100.0
    cascade_count: int = 1


@dataclass(slots=True)
class ShadowCaster:
    """A shadow-casting renderable with stable identity and bounds."""

    entity: object
    mesh: object
    material: object
    transform: np.ndarray
    bounds: tuple[float, float, float, float, float, float] | None
    cast_shadow: bool = True
    receive_shadow: bool = True
    skinned: bool = False
    skin_palette: np.ndarray | None = None
    shadow_id: int = 0


@dataclass(slots=True)
class ShadowLight:
    """A shadow-casting light tracked by the ShadowManager."""

    kind: str
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    direction: tuple[float, float, float] = (0.0, -1.0, 0.0)
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    intensity: float = 1.0
    radius: float = 10.0
    inner_angle: float = 30.0
    outer_angle: float = 45.0
    cast_shadow: bool = False
    light_id: int = 0


class ShadowSystem:
    """Bounded directional/spot/point shadow allocation and cache."""

    def __init__(self, resolution: int = 1024) -> None:
        self.resolution = max(128, int(resolution))
        self.diagnostics = ShadowDiagnostics()
        self._cache: dict[tuple[str, tuple], np.ndarray] = {}
        self.directional_matrix = np.eye(4, dtype=np.float32)

    def invalidate(self, reason: str = "transform") -> None:
        self.diagnostics.invalidated += 1
        self._cache.clear()

    def allocate_directional(self, key: tuple) -> bool:
        if not self.diagnostics.enabled:
            return False
        if key in self._cache:
            self.diagnostics.cached += 1
            return True
        self.diagnostics.directional_allocations += 1
        self._cache[key] = np.eye(4, dtype=np.float32)
        return True

    def allocate_spot(self, key: tuple) -> bool:
        if not self.diagnostics.enabled:
            return False
        if key in self._cache:
            self.diagnostics.cached += 1
            return True
        self.diagnostics.spot_allocations += 1
        self._cache[key] = np.eye(4, dtype=np.float32)
        return True

    def allocate_point(self, key: tuple) -> bool:
        if not self.diagnostics.enabled:
            return False
        if key in self._cache:
            self.diagnostics.cached += 1
            return True
        self.diagnostics.point_allocations += 1
        self._cache[key] = np.eye(4, dtype=np.float32)
        return True

    def mark_rendered(self, count: int = 1) -> None:
        self.diagnostics.rendered += count

    def snapshot(self) -> dict[str, object]:
        return {
            "enabled": self.diagnostics.enabled,
            "directional_allocations": self.diagnostics.directional_allocations,
            "spot_allocations": self.diagnostics.spot_allocations,
            "point_allocations": self.diagnostics.point_allocations,
            "rendered": self.diagnostics.rendered,
            "cached": self.diagnostics.cached,
            "invalidated": self.diagnostics.invalidated,
        }


class ShadowManager:
    """First-party shadow orchestration.

    Tracks shadow-casting lights and eligible casters, owns shadow
    configuration, and coordinates the shadow depth pass. Does not own
    lights or scene geometry — those remain with the renderer — but
    maintains shadow-relevant registration, bounds, and stable identifiers.
    """

    def __init__(self, settings: ShadowSettings | None = None) -> None:
        self.settings = settings if settings is not None else ShadowSettings()
        self.diagnostics = ShadowDiagnostics()
        self.diagnostics.enabled = self.settings.enabled
        self._casters: dict[object, ShadowCaster] = {}
        self._lights: dict[object, ShadowLight] = {}
        self._next_caster_id = 0
        self._next_light_id = 0
        self._directional_light: ShadowLight | None = None
        self._shadow_matrix = np.eye(4, dtype=np.float32)
        self._shadow_dirty = True

    # ------------------------------------------------------------------ lights
    def register_light(self, key: object, light: ShadowLight) -> None:
        """Register a shadow-casting light. Replaces any existing entry for key.

        Existing entries keep their stable light_id so repeated per-frame
        registration never leaks or renumbers identifiers.
        """
        existing = self._lights.get(key)
        if existing is not None:
            light.light_id = existing.light_id
            self._lights[key] = light
            if light.kind == "directional" and light.cast_shadow:
                self._directional_light = light
            self._shadow_dirty = True
            return
        light.light_id = self._next_light_id
        self._next_light_id += 1
        self._lights[key] = light
        if light.kind == "directional" and light.cast_shadow:
            self._directional_light = light
        self._shadow_dirty = True

    def unregister_light(self, key: object) -> bool:
        light = self._lights.pop(key, None)
        if light is None:
            return False
        if self._directional_light is light:
            self._directional_light = None
        self._shadow_dirty = True
        return True

    def clear_lights(self) -> None:
        self._lights.clear()
        self._directional_light = None
        self._shadow_dirty = True

    def directional_light(self) -> ShadowLight | None:
        return self._directional_light

    # ------------------------------------------------------------------ casters
    def register_caster(
        self,
        key: object,
        mesh: object,
        material: object,
        transform: np.ndarray,
        *,
        bounds: tuple[float, float, float, float, float, float] | None = None,
        cast_shadow: bool = True,
        receive_shadow: bool = True,
        skinned: bool = False,
        skin_palette: np.ndarray | None = None,
    ) -> int:
        """Register a shadow caster and return its stable shadow_id."""
        caster = ShadowCaster(
            entity=key,
            mesh=mesh,
            material=material,
            transform=np.asarray(transform, dtype=np.float32),
            bounds=bounds,
            cast_shadow=cast_shadow,
            receive_shadow=receive_shadow,
            skinned=skinned,
            skin_palette=skin_palette,
            shadow_id=self._next_caster_id,
        )
        self._casters[key] = caster
        self._next_caster_id += 1
        self._shadow_dirty = True
        return caster.shadow_id

    def register_caster_update(
        self,
        key: object,
        mesh: object,
        material: object,
        transform: np.ndarray,
        *,
        bounds: tuple[float, float, float, float, float, float] | None = None,
        cast_shadow: bool = True,
        receive_shadow: bool = True,
        skinned: bool = False,
        skin_palette: np.ndarray | None = None,
    ) -> int:
        """Register or refresh a shadow caster, keeping a stable shadow_id.

        If ``key`` is already registered its existing ``shadow_id`` is preserved
        and only the transform/bounds/flags are refreshed, so repeated per-frame
        registration never duplicates or leaks identifiers. Returns the caster's
        stable shadow_id.
        """
        existing = self._casters.get(key)
        if existing is not None:
            existing.mesh = mesh
            existing.material = material
            existing.transform = np.asarray(transform, dtype=np.float32)
            existing.bounds = bounds
            existing.cast_shadow = cast_shadow
            existing.receive_shadow = receive_shadow
            existing.skinned = skinned
            existing.skin_palette = skin_palette
            self._shadow_dirty = True
            return existing.shadow_id
        return self.register_caster(
            key,
            mesh,
            material,
            transform,
            bounds=bounds,
            cast_shadow=cast_shadow,
            receive_shadow=receive_shadow,
            skinned=skinned,
            skin_palette=skin_palette,
        )

    def clear_casters(self) -> None:
        """Remove all registered shadow casters."""
        self._casters.clear()
        self._shadow_dirty = True

    def unregister_caster(self, key: object) -> bool:
        return self._casters.pop(key, None) is not None

    def update_caster_transform(self, key: object, transform: np.ndarray) -> bool:
        caster = self._casters.get(key)
        if caster is None:
            return False
        caster.transform = np.asarray(transform, dtype=np.float32)
        self._shadow_dirty = True
        return True

    def set_cast_shadow(self, key: object, cast_shadow: bool) -> bool:
        caster = self._casters.get(key)
        if caster is None:
            return False
        caster.cast_shadow = cast_shadow
        self._shadow_dirty = True
        return True

    def set_receive_shadow(self, key: object, receive_shadow: bool) -> bool:
        caster = self._casters.get(key)
        if caster is None:
            return False
        caster.receive_shadow = receive_shadow
        return True

    def casters(self) -> dict[object, ShadowCaster]:
        return self._casters

    def shadow_casters(self) -> list[ShadowCaster]:
        """Eligible casters: cast_shadow=True, in registration order."""
        return [c for c in self._casters.values() if c.cast_shadow]

    def shadow_receivers(self) -> list[ShadowCaster]:
        """Eligible receivers: receive_shadow=True, in registration order."""
        return [c for c in self._casters.values() if c.receive_shadow]

    # ------------------------------------------------------------------ shadow matrix
    def shadow_matrix(self) -> np.ndarray:
        return self._shadow_matrix

    def set_shadow_matrix(self, matrix: np.ndarray) -> None:
        self._shadow_matrix = np.asarray(matrix, dtype=np.float32)
        self._shadow_dirty = False

    def is_dirty(self) -> bool:
        return self._shadow_dirty

    def mark_clean(self) -> None:
        self._shadow_dirty = False

    # ------------------------------------------------------------------ pass orchestration
    def shadow_pass_draw_count(self) -> int:
        """Number of casters that would be drawn in the shadow pass."""
        return len(self.shadow_casters())

    def snapshot(self) -> dict[str, object]:
        return {
            "enabled": self.diagnostics.enabled,
            "directional_allocations": self.diagnostics.directional_allocations,
            "spot_allocations": self.diagnostics.spot_allocations,
            "point_allocations": self.diagnostics.point_allocations,
            "rendered": self.diagnostics.rendered,
            "cached": self.diagnostics.cached,
            "invalidated": self.diagnostics.invalidated,
            "casters": len(self._casters),
            "shadow_casters": len(self.shadow_casters()),
            "lights": len(self._lights),
            "resolution": self.settings.resolution,
            "bias": self.settings.bias,
            "normal_offset": self.settings.normal_offset,
            "pcf_enabled": self.settings.pcf_enabled,
        }

    def reset_frame(self) -> None:
        """Per-frame reset of transient diagnostics."""
        self.diagnostics.rendered = 0
        self.diagnostics.cached = 0
