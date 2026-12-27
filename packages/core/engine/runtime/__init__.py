"""Engine runtime: application, loop, modules, manifest."""

from engine.runtime.app import AppConfig, Application
from engine.runtime.loop import EngineLoop
from engine.runtime.manifest import (
    MODULE_API_VERSION,
    ModuleDependency,
    ModuleManifest,
    build_manifest,
    validate_manifest,
)
from engine.runtime.module import Module
from engine.runtime.modules import (
    ModuleAttachError,
    ModuleHost,
    ModuleRecord,
    ModuleRegistry,
    ModuleResolutionError,
)

__all__ = [
    # app
    "AppConfig",
    "Application",
    # loop
    "EngineLoop",
    # module
    "Module",
    # manifest
    "MODULE_API_VERSION",
    "ModuleDependency",
    "ModuleManifest",
    "build_manifest",
    "validate_manifest",
    # modules
    "ModuleAttachError",
    "ModuleHost",
    "ModuleRecord",
    "ModuleRegistry",
    "ModuleResolutionError",
]
