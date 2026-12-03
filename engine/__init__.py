"""PyMordial Game Engine (Alpha).

A high-performance, modular 3D game engine built in Python 3.11+, ModernGL,
Rapier3D physics, and PyGame-CE. Designed for zero-allocation runtime performance
and clean isolation between core engine infrastructure and project-specific gameplay logic.
"""

from engine.app.config import ProjectConfig
from engine.app.module import ProjectModule
from engine.app.project_app import ProjectApp
from engine.audio import AudioEngine, SoundCue, get_audio_engine
from engine.camera.camera import VirtualCamera
from engine.core.ecs import ENTITY_SHAPES, EntityManager
from engine.core.state import GameState, GameStateManager
from engine.gfx.context import RenderContext
from engine.gfx.pipeline import RenderPipeline
from engine.gfx.quality_presets import GraphicsQuality, RenderConfig, get_quality_preset
from engine.input import InputManager
from engine.physics.rapier_world import PhysicsManager
from engine.ui import (
    UIButton,
    UIImage,
    UILabel,
    UIManager,
    UIPanel,
    UIScreen,
    UISegmentGroup,
    UISlider,
    UIStyle,
    UITheme,
)
from engine.window.window import VSyncMode, WindowMode

__version__ = "0.1.0a1"

#: Public Core API compatibility identifier.
#:
#: Modules and Projects may declare the Core API version they were authored
#: against. ``CORE_API_VERSION`` is incremented only for breaking changes to
#: the public Core surface (see docs/reference/CORE_ARCHITECTURE.md). Additive,
#: backward-compatible changes do NOT increment it.
CORE_API_VERSION = 1

__all__ = [
    "__version__",
    "CORE_API_VERSION",
    "ProjectApp",
    "ProjectConfig",
    "ProjectModule",
    "WindowMode",
    "VSyncMode",
    "GraphicsQuality",
    "RenderConfig",
    "get_quality_preset",
    "RenderContext",
    "RenderPipeline",
    "EntityManager",
    "ENTITY_SHAPES",
    "VirtualCamera",
    "PhysicsManager",
    "AudioEngine",
    "get_audio_engine",
    "SoundCue",
    "InputManager",
    "GameState",
    "GameStateManager",
    "UIManager",
    "UIScreen",
    "UITheme",
    "UIStyle",
    "UIButton",
    "UIPanel",
    "UILabel",
    "UISlider",
    "UISegmentGroup",
    "UIImage",
]

