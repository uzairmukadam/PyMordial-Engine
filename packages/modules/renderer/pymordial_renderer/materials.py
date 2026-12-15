from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ShadingModel(str, Enum):
    STANDARD_PBR = "standard_pbr"
    UNLIT = "unlit"
    CEL = "cel"
    CUSTOM = "custom"


class AlphaMode(str, Enum):
    OPAQUE = "opaque"
    CUTOUT = "cutout"
    BLEND = "blend"
    ADDITIVE = "additive"


@dataclass(slots=True)
class RendererMaterial:
    name: str
    shading_model: ShadingModel = ShadingModel.STANDARD_PBR
    alpha_mode: AlphaMode = AlphaMode.OPAQUE
    base_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    metallic: float = 0.0
    roughness: float = 0.5
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)
    texture_keys: dict[str, str] = None
    shadow_flags: int = 1
    feature_mask: int = 0
    displacement_mode: str = "none"
    height_texture: str | None = None
    height_texture_handle: object | None = None
    height_scale: float = 0.08
    # Transmission / refraction material policy (Renderer layer, not Core).
    transmission: float = 0.0
    ior: float = 1.5
    thickness: float = 0.0
    absorption_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    absorption_distance: float = 1.0
    ao: float = 1.0

    def __post_init__(self) -> None:
        if self.texture_keys is None:
            self.texture_keys = {}


@dataclass(frozen=True, slots=True)
class ShaderVariantKey:
    shading_model: ShadingModel
    geometry_mode: str = "static"
    skinning: bool = False
    alpha_mode: AlphaMode = AlphaMode.OPAQUE
    pass_type: str = "surface"
    displacement_mode: str = "none"
    geaa: bool = False


class ShaderVariantCache:
    def __init__(self) -> None:
        self._variants: dict[ShaderVariantKey, object] = {}

    def get_or_create(self, key: ShaderVariantKey, factory) -> object:
        existing = self._variants.get(key)
        if existing is not None:
            return existing
        existing = factory(key)
        self._variants[key] = existing
        return existing

    def clear(self) -> None:
        self._variants.clear()

    def __len__(self) -> int:
        return len(self._variants)
