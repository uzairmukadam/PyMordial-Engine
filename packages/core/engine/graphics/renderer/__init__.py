"""PyMordial first-party renderer foundation."""

from .scene import RenderScene, RenderView, RenderInstance, RenderLight, SurfaceData
from .surface import SurfaceDataLayout, SurfaceDataTargets
from .hiz import HiZPyramid, HiZDiagnostics
from .visibility import Bounds, Visibility, VisibilityDiagnostics
from .displacement import DisplacementMode, DisplacementSettings, reference_pom_uv
from .geaa import GEAAConfig, GEAAQuality, internal_edge
from .materials import ShadingModel, AlphaMode, RendererMaterial, ShaderVariantKey, ShaderVariantCache
from .shadows import (
    ShadowSystem,
    ShadowDiagnostics,
    ShadowSettings,
    ShadowCaster,
    ShadowLight,
    ShadowManager,
)
from .ssrt import SSRTHit, SSRTTraceParams, SSRTTransport, jitter_for_pixel
from .ssrt import depth_to_view_position, view_to_world_position, world_to_uv
from .ssrt_effects import (
    SSRTGI,
    SSRTAmbientOcclusion,
    SSRTReflections,
    SSRTRefraction,
    SSRTGIResult,
    SSRTAOResult,
    SSRTSSRResult,
    SSRTRefractionResult,
)
from .renderer import Renderer, RendererSettings, RendererDiagnostics
from .renderer import SSRTSettings, GISettings, AOSettings, SSRSettings, RefractionSettings
from .animation import pose_to_skin_palette
from .volumetric_system import VolumetricSettings, VolumetricSystem, VolumetricDiagnostics
from .volumetric_passes import VolumetricPasses
from .particle_system import GPUParticleSystem, ParticleEmitter, ParticleOutputMode
from .presentation import PresentationSettings, PresentationPipeline, PresentationMode
from .debug_views import DebugView, DebugViewSettings, DebugVisualization
from .sky import SkySettings
from .triangle_viz import TriangleDebugMode, TriangleDebugSettings, TriangleVisualization
from .debug_overlay import DebugOverlaySettings, DebugOverlay
from .ui import UISettings, UIRenderer, UIAnchor, UIRect, UIText
from .ui_font import UIFont, default_ui_font
from .overlay import (
    OverlayPanel,
    OverlaySubmission,
    OverlayRenderer,
    ortho_projection,
    build_bitmap_font_atlas,
    glyph_uv,
    white_uv,
    compute_panel_rects,
    text_pixel_width,
    font_line_height,
)
from .volumetrics import (
    VolumeSourceType,
    VolumeMaterial,
    VolumeDensitySource,
    GlobalAtmosphereSource,
    HeightFogSource,
    LocalBoxSource,
    LocalSphereSource,
    ProceduralSource,
    CloudSource,
)
from .froxel import FroxelGrid

__all__ = [
    "RenderScene", "RenderView", "RenderInstance", "RenderLight", "SurfaceData",
    "SurfaceDataLayout", "SurfaceDataTargets", "HiZPyramid", "HiZDiagnostics",
    "Bounds", "Visibility", "VisibilityDiagnostics",
    "DisplacementMode", "DisplacementSettings", "reference_pom_uv",
    "GEAAConfig", "GEAAQuality", "internal_edge",
    "ShadingModel", "AlphaMode", "RendererMaterial", "ShaderVariantKey", "ShaderVariantCache",
    "ShadowSystem", "ShadowDiagnostics",
    "SSRTHit", "SSRTTraceParams", "SSRTTransport", "jitter_for_pixel",
    "depth_to_view_position", "view_to_world_position", "world_to_uv",
    "SSRTGI", "SSRTAmbientOcclusion", "SSRTReflections", "SSRTRefraction",
    "SSRTGIResult", "SSRTAOResult", "SSRTSSRResult", "SSRTRefractionResult",
    "SSRTSettings", "GISettings", "AOSettings", "SSRSettings", "RefractionSettings",
    "Renderer", "RendererSettings", "RendererDiagnostics",
    "pose_to_skin_palette",
    "VolumetricSettings", "VolumetricSystem",
    "VolumetricPasses",
    "VolumetricDiagnostics",
    "GPUParticleSystem", "ParticleEmitter", "ParticleOutputMode",
    "VolumeSourceType", "VolumeMaterial", "VolumeDensitySource",
    "GlobalAtmosphereSource", "HeightFogSource", "LocalBoxSource",
    "LocalSphereSource", "ProceduralSource", "CloudSource",
    "FroxelGrid",
    "PresentationSettings", "PresentationPipeline", "PresentationMode",
    "DebugView", "DebugViewSettings", "DebugVisualization",
    "SkySettings",
    "TriangleDebugMode", "TriangleDebugSettings", "TriangleVisualization",
    "DebugOverlaySettings", "DebugOverlay",
    "UISettings", "UIRenderer", "UIAnchor", "UIRect", "UIText", "UIFont", "default_ui_font",
    "OverlayPanel", "OverlaySubmission", "OverlayRenderer",
    "ortho_projection", "build_bitmap_font_atlas", "glyph_uv", "white_uv",
    "compute_panel_rects", "text_pixel_width", "font_line_height",
]
