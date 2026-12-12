"""Generic resource loader contract.

A loader decodes raw bytes into CPU-side resource data. The ResourceManager owns
identity, state, caching, task submission, and finalization; loaders only
understand formats.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Protocol

from engine.resources.identity import ResourceKey
from engine.resources.states import ResourceState


class Loader(Protocol):
    """Protocol for decoding a resource from raw bytes.

    ``load_bytes`` receives the raw bytes read from the VFS and returns the
    CPU-side resource object. It may raise on invalid/corrupt data.

    Optional attributes:
        ``finalize`` -- callable(resource, key) run on the main thread after
            CPU decode, before the resource becomes READY.
        ``cleanup`` -- callable(resource) run when the resource is unloaded.
    """

    def load_bytes(self, data: bytes, key: ResourceKey) -> Any:
        """Decode raw bytes into a CPU resource object."""
        raise NotImplementedError


def loader(
    load_bytes: Callable[[bytes, ResourceKey], Any],
    *,
    finalize: Optional[Callable[[Any, ResourceKey], None]] = None,
    cleanup: Optional[Callable[[Any], None]] = None,
) -> Loader:
    """Build a simple callable-based loader from functions.

    Returns an object satisfying the Loader protocol.
    """

    class _FuncLoader:
        def load_bytes(self, data: bytes, key: ResourceKey) -> Any:
            return load_bytes(data, key)

    _FuncLoader._finalize = staticmethod(finalize) if finalize is not None else None
    _FuncLoader._cleanup = staticmethod(cleanup) if cleanup is not None else None

    return _FuncLoader()


def loader_finalize(loader: Loader, resource: Any, key: ResourceKey) -> None:
    """Run a loader's main-thread finalizer if it defines one."""
    finalize = getattr(loader, "_finalize", None)
    if callable(finalize):
        finalize(resource, key)


def loader_cleanup(loader: Loader, resource: Any) -> None:
    """Run a loader's cleanup if it defines one."""
    cleanup = getattr(loader, "_cleanup", None)
    if callable(cleanup):
        cleanup(resource)


__all__ = ["Loader", "loader", "loader_finalize", "loader_cleanup"]
