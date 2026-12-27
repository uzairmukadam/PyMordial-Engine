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
from engine.runtime.loading import LoadingPhase, LoadingState
from engine.runtime.module import Module
from engine.runtime.native import (
    NATIVE_MODULE_ABI_VERSION,
    NativeModuleABI,
    NativeModuleBridge,
    load_module_entry,
)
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
    # loading
    "LoadingPhase",
    "LoadingState",
    # module
    "Module",
    # native basis
    "NATIVE_MODULE_ABI_VERSION",
    "NativeModuleABI",
    "NativeModuleBridge",
    "load_module_entry",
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
