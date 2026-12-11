"""Generic TaskSystem for background work with main-thread finalization.

Uses a ``concurrent.futures.ThreadPoolExecutor`` internally. Workers perform
background-safe work and may request callbacks that run on the main engine
thread via a bounded finalization queue drained at a deterministic frame point.

Thread model:

    MAIN THREAD:  submit, cancel, shutdown, finalize_main_thread, task callbacks
    WORKERS:      task bodies (background-safe only)

Thread-safe operations: submission, cancellation request, finalizer enqueue.
"""

from __future__ import annotations

import concurrent.futures
import threading
import uuid
from collections import deque
from typing import Any, Callable, Deque, Optional

from engine.tasks.handles import CancelledError, TaskHandle, TaskState

# Bounded capacity for the main-thread finalization queue.
MAX_FINALIZERS = 4096


class CancellationToken:
    """Cooperative cancellation token observable by a running task body."""

    __slots__ = ("_handle",)

    def __init__(self, handle: TaskHandle) -> None:
        self._handle = handle

    @property
    def is_cancellation_requested(self) -> bool:
        return self._handle.is_cancellation_requested()


class TaskSystem:
    """Manages background task execution and main-thread finalization."""

    def __init__(self, max_workers: Optional[int] = None) -> None:
        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._max_workers = max_workers
        self._handles: dict[str, TaskHandle] = {}
        self._handles_lock = threading.Lock()
        self._finalizers: Deque[Callable[[], None]] = deque()
        self._finalizers_lock = threading.Lock()
        self._main_thread_id: Optional[int] = None
        self._shutdown = False
        self._shutdown_lock = threading.Lock()

    @property
    def is_shutdown(self) -> bool:
        with self._shutdown_lock:
            return self._shutdown

    # ------------------------------------------------------------------ start
    def start(self) -> None:
        """Start the executor and record the main thread identity."""
        with self._shutdown_lock:
            if self._shutdown:
                return
        if self._executor is None:
            self._executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=self._max_workers,
                thread_name_prefix="PyMordialTask",
            )
        self._main_thread_id = threading.current_thread().ident

    # ----------------------------------------------------------------- submit
    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> TaskHandle:
        """Submit ``fn`` for background execution.

        Returns a :class:`TaskHandle`. Raises ``RuntimeError`` if the system is
        shut down. If ``fn`` declares a ``cancellation`` keyword argument, a
        :class:`CancellationToken` is passed so the body can observe cooperative
        cancellation.
        """
        with self._shutdown_lock:
            if self._shutdown or self._executor is None:
                raise RuntimeError("TaskSystem is shut down; no new submissions accepted")

        handle = TaskHandle(str(uuid.uuid4()))
        with self._handles_lock:
            self._handles[handle.id] = handle

        # Pass a cancellation token if the function accepts it.
        if "cancellation" in kwargs:
            raise TypeError("'cancellation' is a reserved keyword argument")
        accepts_token = _accepts_kwarg(fn, "cancellation")
        if accepts_token:
            kwargs = dict(kwargs)
            kwargs["cancellation"] = CancellationToken(handle)

        def _runner() -> Any:
            handle._set_running()
            try:
                result = fn(*args, **kwargs)
            except BaseException as exc:  # noqa: BLE001 - preserve all failures
                self._record_failure(handle, exc)
                raise
            if handle.is_cancellation_requested():
                handle._set_cancelled()
            else:
                handle._set_completed(result)
            return result

        future = self._executor.submit(_runner)  # type: ignore[union-attr]
        future.add_done_callback(self._on_future_done)
        return handle

    def cancel(self, handle: TaskHandle) -> bool:
        """Request cancellation of a task.

        PENDING tasks may be cancelled before execution. RUNNING tasks receive a
        cancellation request observable via the token. COMPLETED/FAILED/CANCELLED
        tasks cannot be cancelled.
        """
        with self._handles_lock:
            stored = self._handles.get(handle.id)
        if stored is not handle:
            return False
        return handle.request_cancellation()

    # --------------------------------------------------------------- finalize
    def finalize_on_main(self, callback: Callable[[], None]) -> None:
        """Enqueue ``callback`` to run on the main thread during finalization.

        Thread-safe: may be called from worker threads. Raises ``RuntimeError``
        if the finalization queue is full (bounded).
        """
        with self._finalizers_lock:
            if len(self._finalizers) >= MAX_FINALIZERS:
                raise RuntimeError("Main-thread finalization queue is full")
            self._finalizers.append(callback)

    def finalize_main_thread(self) -> int:
        """Drain and run all pending main-thread finalizers.

        Must be called on the main thread. Returns the number of finalizers run.
        """
        if threading.current_thread().ident != self._main_thread_id:
            raise RuntimeError("finalize_main_thread must be called on the main thread")
        with self._finalizers_lock:
            batch = list(self._finalizers)
            self._finalizers.clear()
        count = 0
        for callback in batch:
            try:
                callback()
            except Exception:
                # A finalizer exception must not abort remaining finalizers.
                pass
            count += 1
        return count

    # -------------------------------------------------------------- internals
    def _on_future_done(self, future: concurrent.futures.Future[Any]) -> None:
        # The task runner already recorded success/failure on the handle.
        # Exceptions are intentionally not re-raised here so the executor
        # remains operational after an individual task failure.
        return None

    def _record_failure(self, handle: TaskHandle, exception: BaseException) -> None:
        with self._handles_lock:
            handle._set_failed(exception)

    # ----------------------------------------------------------------- shutdown
    def shutdown(self, wait: bool = True) -> None:
        """Shut down the executor.

        No new submissions are accepted after shutdown begins. Pending tasks are
        cancelled according to policy; running tasks are allowed to finish when
        ``wait=True``.
        """
        with self._shutdown_lock:
            if self._shutdown:
                return
            self._shutdown = True
            executor = self._executor

        if executor is None:
            return

        # Cancel pending (not yet running) tasks.
        with self._handles_lock:
            for handle in self._handles.values():
                if handle.state is TaskState.PENDING:
                    handle.request_cancellation()

        executor.shutdown(wait=wait)
        self._executor = None

    def __enter__(self) -> "TaskSystem":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.shutdown(wait=True)


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    """Return True if ``fn`` accepts a keyword argument named ``name``."""
    try:
        import inspect

        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return False
    for param in sig.parameters.values():
        if param.name == name:
            return True
        if param.kind is param.VAR_KEYWORD:
            return True
    return False


__all__ = [
    "CancellationToken",
    "TaskSystem",
]
