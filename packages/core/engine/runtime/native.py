"""Native (non-Python) Module compatibility basis — contract only.

Native module execution is not implemented yet. This module defines the stable
seam: a versioned ABI placeholder, a dispatch bridge that adapts plain hook
callables to the Module lifecycle, and a manifest-entry loader that resolves
Python entries while reserving native library loading for a future runtime.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol

# Reserved for a future stable native ABI. No binary loader exists yet.
NATIVE_MODULE_ABI_VERSION = "0.1"


class NativeModuleABI(Protocol):
    """Stable-ABI surface a future native module would expose."""

    def abi_version(self) -> str:
        ...

    def on_attach(self, app: Any) -> None:
        ...

    def on_fixed_update(self, app: Any, dt: float) -> None:
        ...

    def on_update(self, app: Any, dt: float) -> None:
        ...

    def on_detach(self, app: Any) -> None:
        ...


@dataclass
class NativeModuleBridge:
    """Dispatch bridge adapting callables to the Module lifecycle contract.

    A future native loader would wrap the library's exported hooks in this
    bridge so the rest of Core can treat the module like any other Module.
    """

    module_id: str
    abi_version: str = NATIVE_MODULE_ABI_VERSION
    attach_fn: Optional[Callable[[Any], None]] = None
    fixed_update_fn: Optional[Callable[[Any, float], None]] = None
    update_fn: Optional[Callable[[Any, float], None]] = None
    detach_fn: Optional[Callable[[Any], None]] = None
    enabled: bool = True

    def on_attach(self, app: Any) -> None:
        if self.attach_fn is not None:
            self.attach_fn(app)

    def on_fixed_update(self, app: Any, dt: float) -> None:
        if self.fixed_update_fn is not None:
            self.fixed_update_fn(app, dt)

    def on_update(self, app: Any, dt: float) -> None:
        if self.update_fn is not None:
            self.update_fn(app, dt)

    def on_detach(self, app: Any) -> None:
        if self.detach_fn is not None:
            self.detach_fn(app)


def load_module_entry(entry: str) -> Any:
    """Resolve a manifest ``entry`` to a module class/attribute.

    Python entries use ``module.path:attribute``. Native library entries are
    reserved for a future runtime and currently raise ``NotImplementedError``.
    """
    if not entry or ":" not in entry:
        raise ValueError(
            "Module entry must be 'module.path:Attribute' (or a reserved native entry)"
        )
    module_path, _, attr = entry.partition(":")
    if (
        module_path.endswith((".pyd", ".so", ".dll", ".dylib"))
        or "/" in module_path
        or "\\" in module_path
    ):
        raise NotImplementedError(
            "Native module loading is not implemented yet; "
            "the manifest entry seam is reserved for future support."
        )
    module = importlib.import_module(module_path)
    return getattr(module, attr)


__all__ = [
    "NATIVE_MODULE_ABI_VERSION",
    "NativeModuleABI",
    "NativeModuleBridge",
    "load_module_entry",
]
