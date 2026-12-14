"""PyMordial first-party renderer foundation."""

from .scene import RenderScene, RenderView, RenderInstance, RenderLight, SurfaceData
from .materials import ShadingModel, AlphaMode, RendererMaterial, ShaderVariantKey, ShaderVariantCache
from .shadows import ShadowSystem, ShadowDiagnostics
from .renderer import FirstPartyRenderer, RendererSettings, RendererDiagnostics
from .animation import pose_to_skin_palette

__all__ = [
    "RenderScene", "RenderView", "RenderInstance", "RenderLight", "SurfaceData",
    "ShadingModel", "AlphaMode", "RendererMaterial", "ShaderVariantKey", "ShaderVariantCache",
    "ShadowSystem", "ShadowDiagnostics",
    "FirstPartyRenderer", "RendererSettings", "RendererDiagnostics",
    "pose_to_skin_palette",
]
