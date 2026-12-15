"""PyMordial first-party renderer foundation."""

from .scene import RenderScene, RenderView, RenderInstance, RenderLight, SurfaceData
from .surface import SurfaceDataLayout, SurfaceDataTargets
from .hiz import HiZPyramid, HiZDiagnostics
from .visibility import Bounds, Visibility, VisibilityDiagnostics
from .displacement import DisplacementMode, DisplacementSettings, reference_pom_uv
from .geaa import GEAAConfig, GEAAQuality, internal_edge
from .materials import ShadingModel, AlphaMode, RendererMaterial, ShaderVariantKey, ShaderVariantCache
from .shadows import ShadowSystem, ShadowDiagnostics
from .renderer import FirstPartyRenderer, RendererSettings, RendererDiagnostics
from .animation import pose_to_skin_palette

__all__ = [
    "RenderScene", "RenderView", "RenderInstance", "RenderLight", "SurfaceData",
    "SurfaceDataLayout", "SurfaceDataTargets", "HiZPyramid", "HiZDiagnostics",
    "Bounds", "Visibility", "VisibilityDiagnostics",
    "DisplacementMode", "DisplacementSettings", "reference_pom_uv",
    "GEAAConfig", "GEAAQuality", "internal_edge",
    "ShadingModel", "AlphaMode", "RendererMaterial", "ShaderVariantKey", "ShaderVariantCache",
    "ShadowSystem", "ShadowDiagnostics",
    "FirstPartyRenderer", "RendererSettings", "RendererDiagnostics",
    "pose_to_skin_palette",
]
