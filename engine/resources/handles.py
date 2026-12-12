"""Safe resource handle.

A ResourceHandle represents a resource request/reference without exposing cache
internals or the raw TaskHandle. It provides stable identity, state access, safe
result/error access, and release/cancellation.
"""

from __future__ import annotations

import threading
from typing import Any, Optional

from engine.resources.states import ResourceState


class ResourceHandle:
    """Handle to a resource, safe to query from any thread.

    The handle holds a stable generation so that a stale handle cannot access a
    new unrelated resource that was loaded under the same key after unload.
    """

    __slots__ = (
        "_key",
        "_generation",
        "_state",
        "_value",
        "_error",
        "_lock",
        "_ready",
    )

    def __init__(self, key: "ResourceKey", generation: int = 0) -> None:
        self._key = key
        self._generation = generation
        self._state = ResourceState.UNLOADED
        self._value: Any = None
        self._error: Optional[BaseException] = None
        self._lock = threading.Lock()
        self._ready = threading.Event()

    # ------------------------------------------------------------------ identity
    @property
    def key(self) -> "ResourceKey":
        return self._key

    @property
    def generation(self) -> int:
        return self._generation

    # ------------------------------------------------------------------ state
    @property
    def state(self) -> ResourceState:
        with self._lock:
            return self._state

    @property
    def is_ready(self) -> bool:
        return self.state is ResourceState.READY

    @property
    def is_done(self) -> bool:
        return self.state.is_terminal

    # ------------------------------------------------------------------ value
    @property
    def value(self) -> Any:
        """Return the loaded resource value.

        Raises:
            RuntimeError: if the resource is not yet ready.
            The retained exception: if the resource failed.
        """
        with self._lock:
            if self._state is ResourceState.FAILED and self._error is not None:
                raise self._error
            if not self._state.is_ready:
                raise RuntimeError(f"Resource {self._key} is not ready (state={self._state.name})")
            return self._value

    @property
    def error(self) -> Optional[BaseException]:
        """Return the retained exception, or None if not failed/not yet done."""
        with self._lock:
            return self._error

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Wait until the resource reaches a terminal state.

        Returns True if the resource reached a terminal state, False on timeout.
        """
        return self._ready.wait(timeout)

    # ------------------------------------------------------------------ internal transitions
    def _set_state(self, state: ResourceState) -> None:
        with self._lock:
            self._state = state
            if state.is_terminal:
                self._ready.set()

    def _set_loading(self) -> None:
        with self._lock:
            self._state = ResourceState.LOADING

    def _set_cpu_ready(self) -> None:
        with self._lock:
            self._state = ResourceState.CPU_READY

    def _set_finalizing(self) -> None:
        with self._lock:
            self._state = ResourceState.FINALIZING

    def _set_ready(self, value: Any) -> None:
        with self._lock:
            self._state = ResourceState.READY
            self._value = value
        self._ready.set()

    def _set_failed(self, error: BaseException) -> None:
        with self._lock:
            self._state = ResourceState.FAILED
            self._error = error
        self._ready.set()

    def _set_cancelled(self) -> None:
        with self._lock:
            self._state = ResourceState.CANCELLED
        self._ready.set()

    def _set_requested(self) -> None:
        with self._lock:
            self._state = ResourceState.REQUESTED


__all__ = ["ResourceHandle"]
