"""ResourceManager: the main CPU resource service.

Owns identity, request deduplication, state, cache, task submission, main-thread
finalization scheduling, failures, cancellation, and unload/release.

Resource identity is separate from residency: a ResourceKey names a resource
regardless of whether it is loaded.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Optional

from engine.resources.handles import ResourceHandle
from engine.resources.identity import ResourceKey
from engine.resources.loaders import Loader, loader_cleanup, loader_finalize
from engine.resources.states import ResourceState
from engine.resources.vfs import VFS
from engine.tasks.system import TaskSystem, TaskState


class _Entry:
    """Internal bookkeeping for one resource key."""

    __slots__ = ("key", "handle", "task_handle", "refcount", "loader")

    def __init__(self, key: ResourceKey, handle: ResourceHandle, loader: Loader) -> None:
        self.key = key
        self.handle = handle
        self.task_handle: Any = None
        self.refcount = 1
        self.loader = loader


class ResourceManager:
    """Manages CPU resource lifetime and asynchronous loading."""

    def __init__(self, vfs: Optional[VFS] = None, tasks: Optional[TaskSystem] = None) -> None:
        self.vfs = vfs if vfs is not None else VFS()
        self._tasks = tasks if tasks is not None else TaskSystem()
        self._owns_tasks = tasks is None

        self._loaders: dict[str, Loader] = {}
        self._entries: dict[ResourceKey, _Entry] = {}
        self._cache: dict[ResourceKey, Any] = {}
        self._generations: dict[ResourceKey, int] = {}
        self._lock = threading.Lock()

        self._started = False

    # ------------------------------------------------------------------ lifecycle
    @property
    def tasks(self) -> TaskSystem:
        return self._tasks

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._tasks.start()

    def shutdown(self) -> None:
        if not self._started:
            return
        # Stop accepting new work: cancel pending requests and unload residents.
        with self._lock:
            keys = list(self._entries.keys())
        for key in keys:
            self.release(key)
        self._tasks.shutdown(wait=True)
        self._started = False

    # ------------------------------------------------------------------ mounts/loaders
    def mount_directory(self, virtual_prefix: str, physical_path: str) -> None:
        self.vfs.mount_directory(virtual_prefix, physical_path)

    def unmount_directory(self, virtual_prefix: str) -> bool:
        return self.vfs.unmount_directory(virtual_prefix)

    def register_loader(self, type_name: str, loader: Loader) -> None:
        """Register a loader for a resource type. Re-registering replaces it."""
        self._loaders[type_name] = loader

    def register_value(self, key: ResourceKey, value: Any, generation: int = 0) -> ResourceHandle:
        """Register an already-available CPU resource as READY.

        Used for runtime-generated/in-memory resources. Duplicate policy: the
        last registration wins for the key.
        """
        key = ResourceKey(key.type, key.path)
        with self._lock:
            self._cache[key] = value
            if key in self._entries:
                entry = self._entries[key]
                entry.handle._set_ready(value)
                return entry.handle
            handle = ResourceHandle(key, generation=generation)
            handle._set_ready(value)
            entry = _Entry(key, handle, self._loaders.get(key.type))
            entry.refcount = 1
            self._entries[key] = entry
            return handle

    def has_loader(self, type_name: str) -> bool:
        return type_name in self._loaders

    def _ensure_started(self) -> None:
        if not self._started:
            self.start()

    def _next_generation(self, key: ResourceKey) -> int:
        self._generations[key] = self._generations.get(key, 0) + 1
        return self._generations[key]

    # ------------------------------------------------------------------ requests
    def request(self, key: ResourceKey) -> ResourceHandle:
        """Request a resource asynchronously.

        Returns a ResourceHandle. Repeated requests for the same key return the
        same handle and deduplicate the underlying load work.
        """
        self._ensure_started()
        key = ResourceKey(key.type, key.path)  # normalize/validate
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                entry.refcount += 1
                return entry.handle
            if key in self._cache:
                handle = ResourceHandle(key, generation=0)
                handle._set_ready(self._cache[key])
                entry = _Entry(key, handle, self._loaders.get(key.type))
                entry.refcount = 1
                self._entries[key] = entry
                return handle

            handle = ResourceHandle(key, generation=self._next_generation(key))
            entry = _Entry(key, handle, self._loaders.get(key.type))
            self._entries[key] = entry
        loader = self._loaders.get(key.type)
        if loader is None:
            handle._set_failed(ValueError(f"No loader registered for type '{key.type}'"))
            return handle

        def _work() -> Any:
            handle._set_requested()
            handle._set_loading()
            data = self.vfs.read_bytes(key.path)
            return loader.load_bytes(data, key)

        def _on_complete(value: Any) -> None:
            # Enqueued on the main thread after the worker finishes decoding.
            self._finalize_on_main(key, value, loader)

        task_handle = self._tasks.submit(_work)
        entry.task_handle = task_handle
        # When the background task completes, enqueue main-thread finalization.
        # We poll task state on the main thread because TaskSystem does not yet
        # expose completion callbacks; this is a lightweight per-request check.
        def _poll() -> None:
            if self._entries.get(key) is not entry:
                return  # stale check from a previous generation
            state = task_handle.state
            if state is TaskState.COMPLETED:
                try:
                    value = task_handle.result
                except BaseException as exc:  # noqa: BLE001
                    self._fail(key, entry, exc)
                    return
                self._tasks.finalize_on_main(lambda: self._finalize_on_main(key, value, loader))
            elif state is TaskState.FAILED:
                self._fail(key, entry, task_handle.exception or RuntimeError("task failed"))
            elif state is TaskState.CANCELLED:
                self._cancel(key, entry)
            else:
                # Still running; re-enqueue to poll next frame.
                self._tasks.finalize_on_main(_poll)

        self._tasks.finalize_on_main(_poll)
        return handle

    def _fail(self, key: ResourceKey, entry: _Entry, error: BaseException) -> None:
        with self._lock:
            self._entries.pop(key, None)
        entry.handle._set_failed(error)

    def _cancel(self, key: ResourceKey, entry: _Entry) -> None:
        with self._lock:
            self._entries.pop(key, None)
        entry.handle._set_cancelled()

    def _finalize_on_main(self, key: ResourceKey, value: Any, loader: Loader) -> None:
        def _finalize() -> None:
            entry = self._entries.get(key)
            if entry is None:
                return
            handle = entry.handle
            if handle.state is ResourceState.CANCELLED:
                return
            handle._set_finalizing()
            try:
                loader_finalize(loader, value, key)
            except BaseException as exc:  # noqa: BLE001
                self._fail(key, entry, exc)
                return
            with self._lock:
                self._cache[key] = value
            handle._set_ready(value)

        self._tasks.finalize_on_main(_finalize)

    # ------------------------------------------------------------------ queries
    def get(self, key: ResourceKey) -> Any:
        """Return the resident value for ``key``, or None if not ready."""
        key = ResourceKey(key.type, key.path)
        with self._lock:
            return self._cache.get(key)

    def is_ready(self, key: ResourceKey) -> bool:
        key = ResourceKey(key.type, key.path)
        with self._lock:
            return key in self._cache

    def handle_for(self, key: ResourceKey) -> Optional[ResourceHandle]:
        """Return the current handle for ``key`` if tracked, else None."""
        key = ResourceKey(key.type, key.path)
        with self._lock:
            entry = self._entries.get(key)
            return entry.handle if entry is not None else None

    # ------------------------------------------------------------------ sync load
    def load(self, key: ResourceKey) -> Any:
        """Synchronously load and return a resource.

        Reuses the same loader/validation logic as the async path. Blocks the
        calling thread until complete.
        """
        self._ensure_started()
        key = ResourceKey(key.type, key.path)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
            entry = self._entries.get(key)
            if entry is not None and entry.handle.is_ready:
                value = entry.handle.value
                self._cache[key] = value
                return value

        loader = self._loaders.get(key.type)
        if loader is None:
            raise ValueError(f"No loader registered for type '{key.type}'")

        data = self.vfs.read_bytes(key.path)
        value = loader.load_bytes(data, key)
        loader_finalize(loader, value, key)
        with self._lock:
            self._cache[key] = value
        return value

    # ------------------------------------------------------------------ release/unload
    def release(self, key: ResourceKey) -> None:
        """Release one reference to ``key``.

        When the last reference is released: pending work is cancelled, resident
        resources are cleaned up, and the key is removed from tracking.
        """
        key = ResourceKey(key.type, key.path)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return
            entry.refcount -= 1
            if entry.refcount > 0:
                return
            self._entries.pop(key, None)
            task_handle = entry.task_handle
            handle = entry.handle

        if task_handle is not None:
            self._tasks.cancel(task_handle)
        if handle.state is ResourceState.READY:
            self._unload_value(key, handle.value)
        handle._set_cancelled()

    def _unload_value(self, key: ResourceKey, value: Any) -> None:
        with self._lock:
            if self._cache.get(key) is not value:
                return
            self._cache.pop(key, None)
        loader = self._loaders.get(key.type)
        if loader is not None:
            loader_cleanup(loader, value)

    def unload(self, key: ResourceKey) -> None:
        """Unload a resident resource regardless of reference count."""
        key = ResourceKey(key.type, key.path)
        with self._lock:
            entry = self._entries.get(key)
            value = self._cache.pop(key, None)
            if entry is not None:
                self._entries.pop(key, None)
                task_handle = entry.task_handle
                handle = entry.handle
            else:
                task_handle = None
                handle = None

        if task_handle is not None:
            self._tasks.cancel(task_handle)
        if value is not None:
            loader = self._loaders.get(key.type)
            if loader is not None:
                loader_cleanup(loader, value)
        if handle is not None:
            handle._set_cancelled()


__all__ = ["ResourceManager"]
