from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np


def _is_power_of_two(value: object) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 16
        and (value & (value - 1)) == 0
    )


@dataclass(slots=True)
class ShadowDiagnostics:
    enabled: bool = True
    directional_allocations: int = 0
    spot_allocations: int = 0
    point_allocations: int = 0
    rendered: int = 0
    cached: int = 0
    invalidated: int = 0


SHADOW_QUALITY_PRESETS: dict[str, dict[str, object]] = {
    "off": {
        "enabled": False,
        "cascade_count": 1,
        "cascade_splits": (),
        "cascade_resolutions": (1024,),
        "max_shadowed_spot_lights": 0,
        "max_shadowed_point_lights": 0,
    },
    "low": {
        "enabled": True,
        "cascade_count": 1,
        "cascade_splits": (),
        "cascade_resolutions": (1024,),
        "max_distance": 120.0,
        "filter_mode": "pcf",
        "pcf_kernel": 3,
        "max_shadowed_spot_lights": 0,
        "max_shadowed_point_lights": 0,
        "spot_shadow_resolution": 256,
        "point_shadow_resolution": 128,
    },
    "medium": {
        "enabled": True,
        "cascade_count": 2,
        "cascade_splits": (32.0,),
        "cascade_resolutions": (1024, 1024),
        "max_distance": 140.0,
        "filter_mode": "pcf",
        "pcf_kernel": 3,
        "max_shadowed_spot_lights": 2,
        "max_shadowed_point_lights": 0,
        "spot_shadow_resolution": 512,
        "point_shadow_resolution": 256,
    },
    "high": {
        "enabled": True,
        "cascade_count": 4,
        "cascade_splits": (16.0, 32.0, 64.0),
        "cascade_resolutions": (2048, 2048, 1024, 1024),
        "max_distance": 256.0,
        "filter_mode": "pcf",
        "pcf_kernel": 5,
        "max_shadowed_spot_lights": 4,
        "max_shadowed_point_lights": 1,
        "spot_shadow_resolution": 512,
        "point_shadow_resolution": 256,
    },
    "ultra": {
        "enabled": True,
        "cascade_count": 4,
        "cascade_splits": (16.0, 32.0, 64.0),
        "cascade_resolutions": (2048, 2048, 2048, 2048),
        "max_distance": 512.0,
        "filter_mode": "pcss",
        "pcf_kernel": 5,
        "pcss_samples": 16,
        "max_shadowed_spot_lights": 4,
        "max_shadowed_point_lights": 1,
        "spot_shadow_resolution": 1024,
        "point_shadow_resolution": 256,
    },
}


@dataclass(slots=True)
class ShadowSettings:
    """Typed shadow configuration owned by the ShadowManager.

    S2 defaults describe four cascaded directional shadow maps. A single
    cascade (``cascade_count=1``) is the preserved S1 fallback; use
    :meth:`single` to construct it without specifying split/resolution tuples.
    Distances are project world units.
    """

    enabled: bool = True
    resolution: int = 1024
    bias: float = 0.0015
    normal_offset: float = 0.015
    pcf_enabled: bool = True
    max_distance: float = 512.0
    cascade_count: int = 4
    cascade_splits: tuple[float, ...] = (16.0, 32.0, 64.0)
    cascade_resolutions: tuple[int, ...] = (2048, 2048, 1024, 2048)
    filter_mode: str = "pcf"
    pcf_kernel: int = 3
    pcss_samples: int = 16
    pcss_light_size: float = 1.5
    cascade_blend: float = 0.1
    # Configuration only for S3/S4 scheduling; S2 never defers updates.
    update_intervals: tuple[int, ...] = (1, 1, 2, 4)
    max_shadowed_spot_lights: int = 4
    max_shadowed_point_lights: int = 1
    spot_shadow_resolution: int = 512
    point_shadow_resolution: int = 256
    cascade_bias_scale: tuple[float, ...] = (1.0, 1.35, 1.7, 2.1)
    cascade_normal_offset_scale: tuple[float, ...] = (1.0, 1.25, 1.5, 1.75)

    @classmethod
    def from_preset(cls, name: str, **overrides) -> "ShadowSettings":
        """Build settings from a named scalability preset."""
        key = str(name).lower()
        preset = SHADOW_QUALITY_PRESETS.get(key)
        if preset is None:
            raise ValueError(
                f"unknown shadow quality preset '{name}'; "
                f"expected one of {tuple(SHADOW_QUALITY_PRESETS)}"
            )
        values = dict(preset)
        values.update(overrides)
        if "resolution" in values:
            values.setdefault("cascade_resolutions", (int(values["resolution"]),))
        return cls(**values)

    def bias_scales(self) -> tuple[float, float, float, float]:
        values = tuple(float(v) for v in self.cascade_bias_scale)
        if not values:
            values = (1.0,)
        return tuple(values[i] if i < len(values) else values[-1] for i in range(4))

    def normal_offset_scales(self) -> tuple[float, float, float, float]:
        values = tuple(float(v) for v in self.cascade_normal_offset_scale)
        if not values:
            values = (1.0,)
        return tuple(values[i] if i < len(values) else values[-1] for i in range(4))

    def __post_init__(self) -> None:
        self.validate()

    @classmethod
    def single(cls, resolution: int = 1024, **overrides) -> "ShadowSettings":
        """Build a validated single-cascade (S1 fallback) configuration."""
        overrides.setdefault("resolution", resolution)
        overrides.setdefault("cascade_count", 1)
        overrides.setdefault("cascade_splits", ())
        overrides.setdefault("cascade_resolutions", (resolution,))
        overrides.setdefault("update_intervals", (1,))
        return cls(**overrides)

    def validate(self) -> None:
        """Validate the complete configuration contract.

        Raises ``ValueError`` for an invalid cascade count, non-increasing or
        mismatched splits, mismatched/non-power-of-two resolutions, a finite
        maximum distance not greater than the final split, invalid filter
        choices, sample budgets, or transition widths.
        """
        if not _is_power_of_two(self.resolution):
            raise ValueError(
                "shadow resolution must be a positive power of two >= 16"
            )
        if not 1 <= int(self.cascade_count) <= 4:
            raise ValueError("cascade_count must be between 1 and 4")
        if not math.isfinite(float(self.max_distance)) or self.max_distance <= 0.0:
            raise ValueError("max_distance must be finite and positive")
        if self.filter_mode not in ("hard", "pcf", "pcss"):
            raise ValueError("filter_mode must be 'hard', 'pcf', or 'pcss'")
        if int(self.pcf_kernel) not in (1, 3, 5):
            raise ValueError("pcf_kernel must be 1, 3, or 5")
        if not 1 <= int(self.pcss_samples) <= 16:
            raise ValueError("pcss_samples must be between 1 and 16")
        if not math.isfinite(float(self.cascade_blend)) or not (
            0.0 <= self.cascade_blend < 1.0
        ):
            raise ValueError("cascade_blend must be in [0, 1)")
        if not math.isfinite(float(self.bias)) or self.bias <= 0.0:
            raise ValueError("shadow bias must be finite and positive")
        if not math.isfinite(float(self.normal_offset)) or self.normal_offset < 0.0:
            raise ValueError("normal_offset must be finite and non-negative")
        if not math.isfinite(float(self.pcss_light_size)) or self.pcss_light_size <= 0.0:
            raise ValueError("pcss_light_size must be finite and positive")
        if int(self.max_shadowed_spot_lights) < 0:
            raise ValueError("max_shadowed_spot_lights must be non-negative")
        if int(self.max_shadowed_point_lights) < 0:
            raise ValueError("max_shadowed_point_lights must be non-negative")
        if not _is_power_of_two(self.spot_shadow_resolution):
            raise ValueError(
                "spot_shadow_resolution must be a positive power of two >= 16"
            )
        if not _is_power_of_two(self.point_shadow_resolution):
            raise ValueError(
                "point_shadow_resolution must be a positive power of two >= 16"
            )
        for name in ("cascade_bias_scale", "cascade_normal_offset_scale"):
            scales = tuple(getattr(self, name))
            if not scales or any(
                not math.isfinite(float(s)) or float(s) <= 0.0 for s in scales
            ):
                raise ValueError(f"{name} must contain finite positive values")

        if self.cascade_count == 1:
            return

        splits = tuple(float(s) for s in self.cascade_splits)
        if len(splits) != self.cascade_count - 1:
            raise ValueError(
                "cascade_splits must contain cascade_count - 1 boundaries"
            )
        previous = 0.0
        for split in splits:
            if not math.isfinite(split) or split <= previous:
                raise ValueError("cascade_splits must be finite and strictly increasing")
            previous = split
        if float(self.max_distance) <= splits[-1]:
            raise ValueError("max_distance must be greater than the final split")

        resolutions = tuple(self.cascade_resolutions)
        if len(resolutions) != self.cascade_count:
            raise ValueError(
                "cascade_resolutions must contain one entry per cascade"
            )
        if not all(_is_power_of_two(r) for r in resolutions):
            raise ValueError(
                "cascade_resolutions must all be positive powers of two >= 16"
            )
        intervals = tuple(self.update_intervals)
        if len(intervals) != self.cascade_count or any(
            not isinstance(i, int) or isinstance(i, bool) or i < 1 for i in intervals
        ):
            raise ValueError(
                "update_intervals must contain one positive integer per cascade"
            )

    def effective_resolutions(self) -> tuple[int, ...]:
        if self.cascade_count == 1:
            return (int(self.resolution),)
        return tuple(int(r) for r in self.cascade_resolutions[: self.cascade_count])

    def effective_splits(self) -> tuple[float, ...]:
        """Far view-depth bound per cascade, including ``max_distance``."""
        if self.cascade_count == 1:
            return (float(self.max_distance),)
        return tuple(float(s) for s in self.cascade_splits) + (
            float(self.max_distance),
        )

    def effective_filter_mode(self) -> str:
        if not self.pcf_enabled:
            return "hard"
        return self.filter_mode

    def filter_mode_index(self) -> int:
        return {"hard": 0, "pcf": 1, "pcss": 2}[self.effective_filter_mode()]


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
        self._cascade_matrices: list[np.ndarray] = []
        self._cascade_splits: tuple[float, ...] = ()
        self._cascade_resolutions: tuple[int, ...] = ()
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

    # ------------------------------------------------------------ cascade matrices
    def set_cascade_matrices(
        self,
        matrices: list[np.ndarray] | tuple[np.ndarray, ...],
        *,
        splits: tuple[float, ...] | None = None,
        resolutions: tuple[int, ...] | None = None,
    ) -> None:
        """Store per-cascade light view-projection matrices.

        The first cascade remains the single-cascade ``shadow_matrix`` so the
        S1 API and consumers keep working unchanged.
        """
        self._cascade_matrices = [
            np.asarray(matrix, dtype=np.float32) for matrix in matrices
        ]
        if self._cascade_matrices:
            self._shadow_matrix = self._cascade_matrices[0]
        if splits is not None:
            self._cascade_splits = tuple(float(s) for s in splits)
        if resolutions is not None:
            self._cascade_resolutions = tuple(int(r) for r in resolutions)
        self._shadow_dirty = False

    def cascade_matrices(self) -> list[np.ndarray]:
        return list(self._cascade_matrices)

    def cascade_matrix(self, index: int) -> np.ndarray:
        return self._cascade_matrices[index]

    def cascade_splits(self) -> tuple[float, ...]:
        return self._cascade_splits

    def cascade_resolutions(self) -> tuple[int, ...]:
        return self._cascade_resolutions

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
            "cascade_count": self.settings.cascade_count,
            "cascade_splits": self.settings.effective_splits(),
            "cascade_resolutions": self.settings.effective_resolutions(),
            "filter_mode": self.settings.effective_filter_mode(),
            "pcf_kernel": self.settings.pcf_kernel,
            "pcss_samples": self.settings.pcss_samples,
            "cascade_blend": self.settings.cascade_blend,
            "update_intervals": tuple(self.settings.update_intervals),
        }

    def reset_frame(self) -> None:
        """Per-frame reset of transient diagnostics."""
        self.diagnostics.rendered = 0
        self.diagnostics.cached = 0
