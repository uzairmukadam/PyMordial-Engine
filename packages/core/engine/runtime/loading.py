"""Core loading-state / scene transition helper.

A loading transition runs ``deactivate -> prepare (async) -> activate`` while
the EngineLoop keeps stepping and rendering (e.g., a loading screen drawn from
the ``EngineLoop.on_render`` hook).
"""

from __future__ import annotations

from enum import Enum, auto
from typing import Any, Callable, Optional

from engine.tasks.handles import TaskState


class LoadingPhase(Enum):
    IDLE = auto()
    LOADING = auto()
    READY = auto()
    FAILED = auto()
    CANCELLED = auto()


class LoadingState:
    """Tracks an asynchronous prepare/activate scene transition.

    ``deactivate`` runs immediately on the main thread when ``begin()`` is
    called. ``prepare`` runs on the IO worker pool. ``activate`` runs on the
    main thread during task finalization once preparation succeeds.
    """

    def __init__(
        self,
        tasks,
        *,
        prepare: Optional[Callable[[], Any]] = None,
        activate: Optional[Callable[[Any], None]] = None,
        deactivate: Optional[Callable[[], None]] = None,
        name: str = "loading",
    ) -> None:
        self._tasks = tasks
        self._prepare = prepare
        self._activate = activate
        self._deactivate = deactivate
        self.name = name
        self.phase = LoadingPhase.IDLE
        self.progress = 0.0
        self.error: Optional[BaseException] = None
        self._handle = None
        self._result: Any = None

    @property
    def is_loading(self) -> bool:
        return self.phase is LoadingPhase.LOADING

    @property
    def is_ready(self) -> bool:
        return self.phase is LoadingPhase.READY

    def set_progress(self, value: float) -> None:
        try:
            v = float(value)
        except (TypeError, ValueError):
            return
        self.progress = 0.0 if v < 0.0 else 1.0 if v > 1.0 else v

    def begin(self) -> None:
        if self.phase is LoadingPhase.LOADING:
            raise RuntimeError(f"LoadingState '{self.name}' is already loading")
        self.phase = LoadingPhase.LOADING
        self.progress = 0.0
        self.error = None
        if self._deactivate is not None:
            self._deactivate()

        def _run_prepare() -> Any:
            return self._prepare() if self._prepare is not None else None

        self._handle = self._tasks.submit(
            _run_prepare, on_complete=self._on_complete, pool="io"
        )

    def _on_complete(self, handle) -> None:
        if self.phase is not LoadingPhase.LOADING:
            return
        if handle.state is TaskState.COMPLETED:
            try:
                self._result = handle.result
                if self._activate is not None:
                    self._activate(self._result)
            except BaseException as exc:  # noqa: BLE001
                self.error = exc
                self.phase = LoadingPhase.FAILED
                return
            self.progress = 1.0
            self.phase = LoadingPhase.READY
        elif handle.state is TaskState.CANCELLED:
            self.phase = LoadingPhase.CANCELLED
        else:
            self.error = handle.exception
            self.phase = LoadingPhase.FAILED

    def cancel(self) -> None:
        if self._handle is not None:
            self._tasks.cancel(self._handle)
        if self.phase is LoadingPhase.LOADING:
            self.phase = LoadingPhase.CANCELLED


__all__ = ["LoadingPhase", "LoadingState"]
