"""PyMordial Engine Core (NC-1 + NC-2).

Top-level public surface is intentionally small: only stable concepts actually
implemented. Internal executor/queue implementation classes are not exported.

Dependency direction: Project -> Modules -> Core. Core never imports Modules or
Projects.
"""

from engine.runtime.app import AppConfig, Application
from engine.runtime.loop import EngineLoop
from engine.runtime.manifest import MODULE_API_VERSION, ModuleManifest, build_manifest, validate_manifest
from engine.runtime.module import Module
from engine.runtime.modules import ModuleHost, ModuleRegistry
from engine.shared.config import CVar, ConfigRegistry
from engine.shared.diagnostics import Diagnostics
from engine.shared.events import Event, EventBus
from engine.shared.logging import Logger, LogLevel
from engine.shared.time import Stopwatch, Time
from engine.tasks.handles import CancelledError, TaskHandle, TaskState
from engine.tasks.system import CancellationToken, TaskSystem
from engine.resources.manager import ResourceManager
from engine.resources.identity import ResourceKey
from engine.resources.handles import ResourceHandle
from engine.resources.states import ResourceState
from engine.resources.vfs import VFS
from engine.resources.mesh import CpuMesh, MeshBounds
from engine.resources.texture import CpuTexture
from engine.ecs.world import World
from engine.ecs.entity import Entity
from engine.ecs.transforms import TransformStorage, TransformView

# Engine / Core API version for this reset. Not preserved from the legacy engine.
ENGINE_API_VERSION = "1.0.0-nc2"

__all__ = [
    # version
    "ENGINE_API_VERSION",
    # application
    "AppConfig",
    "Application",
    "EngineLoop",
    # module
    "Module",
    "ModuleHost",
    "ModuleRegistry",
    # manifest
    "MODULE_API_VERSION",
    "ModuleManifest",
    "build_manifest",
    "validate_manifest",
    # shared
    "CVar",
    "ConfigRegistry",
    "Diagnostics",
    "Event",
    "EventBus",
    "Logger",
    "LogLevel",
    "Stopwatch",
    "Time",
    # tasks
    "CancellationToken",
    "CancelledError",
    "TaskHandle",
    "TaskState",
    "TaskSystem",
    # resources
    "ResourceManager",
    "ResourceKey",
    "ResourceHandle",
    "ResourceState",
    "VFS",
    "CpuMesh",
    "MeshBounds",
    "CpuTexture",
    # ecs
    "World",
    "Entity",
    "TransformStorage",
    "TransformView",
]
