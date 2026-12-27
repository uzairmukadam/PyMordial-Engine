"""TaskHandle contract for the engine task system.

Provides safe access to task identity, state, result, exception, and
cancellation without exposing raw ``concurrent.futures.Future``.
"""

from __future__ import annotations

import threading
from enum import Enum, auto
from typing import Any, Optional


class TaskState(Enum):
    PENDING = auto()
    RUNNING = auto()
    COMPLETED = auto()
    FAILED = auto()
    CANCELLED = auto()


class TaskHandle:
    """A handle to a background task, safe to query from any thread."""

    __slots__ = (
        "_task_id",
        "_state",
        "_result",
        "_exception",
        "_cancelled",
        "_lock",
        "_completed",
        "_progress",
    )

    def __init__(self, task_id: str) -> None:
        self._task_id = task_id
        self._state = TaskState.PENDING
        self._result: Any = None
        self._exception: Optional[BaseException] = None
        self._cancelled = False
        self._lock = threading.Lock()
        self._completed = threading.Event()
        self._progress: float = 0.0

    @property
    def progress(self) -> float:
        """Optional cooperative progress in [0, 1] reported by the task body."""
        return self._progress

    def set_progress(self, value: float) -> None:
        """Report task progress in [0, 1] (thread-safe, last write wins)."""
        try:
            v = float(value)
        except (TypeError, ValueError):
            return
        self._progress = 0.0 if v < 0.0 else 1.0 if v > 1.0 else v

    @property
    def id(self) -> str:
        return self._task_id

    @property
    def state(self) -> TaskState:
        with self._lock:
            return self._state

    @property
    def status(self) -> str:
        return self.state.name

    @property
    def is_done(self) -> bool:
        return self._completed.is_set()

    @property
    def result(self) -> Any:
        """Return the task result.

        Raises:
            RuntimeError: if the task is not yet complete.
            The task's exception: if the task failed.
            CancelledError: if the task was cancelled.
        """
        if not self._completed.is_set():
            raise RuntimeError(f"Task '{self._task_id}' is not yet complete")
        with self._lock:
            if self._state is TaskState.FAILED and self._exception is not None:
                raise self._exception
            if self._state is TaskState.CANCELLED:
                raise CancelledError(f"Task '{self._task_id}' was cancelled")
            return self._result

    @property
    def exception(self) -> Optional[BaseException]:
        """Return the recorded exception, or None if not yet complete/successful."""
        if not self._completed.is_set():
            return None
        with self._lock:
            return self._exception

    def request_cancellation(self) -> bool:
        """Request cooperative cancellation. Returns True if the request was recorded."""
        with self._lock:
            if self._state in (TaskState.COMPLETED, TaskState.FAILED, TaskState.CANCELLED):
                return False
            if self._state is TaskState.PENDING:
                self._state = TaskState.CANCELLED
                self._cancelled = True
                self._completed.set()
                return True
            # RUNNING: mark cancellation requested; the task body must observe it.
            self._cancelled = True
            return True

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Wait for the task to complete. Returns True if completed, False on timeout."""
        return self._completed.wait(timeout)

    def is_cancellation_requested(self) -> bool:
        with self._lock:
            return self._cancelled

    # Internal transitions, called only by TaskSystem.
    def _set_running(self) -> None:
        with self._lock:
            if self._state is TaskState.PENDING and not self._cancelled:
                self._state = TaskState.RUNNING

    def _set_completed(self, result: Any) -> None:
        with self._lock:
            self._state = TaskState.COMPLETED
            self._result = result
        self._completed.set()

    def _set_failed(self, exception: BaseException) -> None:
        with self._lock:
            self._state = TaskState.FAILED
            self._exception = exception
        self._completed.set()

    def _set_cancelled(self) -> None:
        with self._lock:
            self._state = TaskState.CANCELLED
        self._completed.set()


class CancelledError(Exception):
    """Raised when retrieving the result of a cancelled task."""


__all__ = ["TaskHandle", "TaskState", "CancelledError"]
