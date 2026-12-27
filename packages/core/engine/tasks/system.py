"""Generic TaskSystem for background work with main-thread finalization.

Workers perform background-safe work and return results to the main thread via
main-thread completion callbacks/finalizers drained at a deterministic frame
point.

Features:
- Priority-ordered task scheduling (higher priority runs first among pending)
- Separate CPU and IO worker pools
- Completion callbacks delivered on the main thread
- Cooperative cancellation and progress reporting
- Bounded main-thread finalization queue with optional time/callback budgets

Thread model:

    MAIN THREAD:  submit, cancel, shutdown, finalize_main_thread, callbacks
    WORKERS:      task bodies (background-safe only)
"""

from __future__ import annotations

import concurrent.futures
import functools
import inspect
import itertools
import os
import queue as _queue
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Optional

from engine.tasks.handles import CancelledError, TaskHandle, TaskState

MAX_FINALIZERS = 4096
_DEFAULT_WORKERS = max(1, (os.cpu_count() or 4))


class CancellationToken:
    """Cooperative cancellation token observable by a running task body."""

    __slots__ = ("_handle",)

    def __init__(self, handle: TaskHandle) -> None:
        self._handle = handle

    @property
    def is_cancellation_requested(self) -> bool:
        return self._handle.is_cancellation_requested()


class _AsyncPool:
    """Worker pool backed by a ThreadPoolExecutor.

    Default (priority 0) submissions go directly to the executor (lowest
    latency). Prioritized submissions are drained in descending priority order
    by a dispatcher thread.
    """

    def __init__(self, name: str, max_workers: int) -> None:
        self._name = name
        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=max_workers,
                thread_name_prefix=name,
            )
        )
        self._pending: "_queue.PriorityQueue" = _queue.PriorityQueue()
        self._seq = itertools.count()
        self._lock = threading.Lock()
        self._stopped = False
        self._dispatcher: Optional[threading.Thread] = None

    def submit(self, priority: int, runner: Callable[[], Any]) -> None:
        if int(priority) == 0:
            if self._executor is not None:
                self._executor.submit(self._execute, runner)
            return
        with self._lock:
            self._pending.put((-int(priority), next(self._seq), runner))
            if self._dispatcher is None:
                self._dispatcher = threading.Thread(
                    target=self._dispatch, name=f"{self._name}-dispatch", daemon=True
                )
                self._dispatcher.start()

    def _dispatch(self) -> None:
        while True:
            item = self._pending.get()
            if item is None:
                break
            if self._stopped:
                continue
            _prio, _seq, runner = item
            executor = self._executor
            if executor is None:
                continue
            try:
                executor.submit(self._execute, runner)
            except RuntimeError:
                pass

    def _execute(self, runner: Callable[[], Any]) -> None:
        try:
            runner()
        except BaseException:
            pass

    def shutdown(self, wait: bool = True) -> None:
        self._stopped = True
        with self._lock:
            dispatcher = self._dispatcher
            if dispatcher is not None:
                self._pending.put(None)
        executor = self._executor
        self._executor = None
        if executor is not None:
            executor.shutdown(wait=wait)
        if dispatcher is not None:
            try:
                dispatcher.join(timeout=0.5 if not wait else 2.0)
            except Exception:
                pass


class TaskSystem:
    """Manages background task execution and main-thread finalization."""

    def __init__(
        self,
        max_workers: Optional[int] = None,
        io_workers: Optional[int] = None,
    ) -> None:
        self._max_workers = max_workers if max_workers is not None else _DEFAULT_WORKERS
        self._io_max_workers = (
            io_workers if io_workers is not None else max(1, min(4, self._max_workers))
        )
        self._pools: dict[str, _AsyncPool] = {}
        self._pools_lock = threading.Lock()
        self._handles: dict[str, TaskHandle] = {}
        self._handles_lock = threading.Lock()
        self._seq = itertools.count()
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
        """Start worker pools and record the main thread identity."""
        with self._shutdown_lock:
            if self._shutdown:
                return
        with self._pools_lock:
            if not self._pools:
                self._pools["cpu"] = _AsyncPool("PyMordialTask", self._max_workers)
                self._pools["io"] = _AsyncPool("PyMordialIO", self._io_max_workers)
        self._main_thread_id = threading.current_thread().ident

    def _get_pool(self, pool: str) -> _AsyncPool:
        with self._pools_lock:
            found = self._pools.get(pool)
        if found is None:
            raise RuntimeError(f"Unknown or unstarted task pool: {pool}")
        return found

    # ----------------------------------------------------------------- submit
    def submit(
        self,
        fn: Callable[..., Any],
        *args: Any,
        on_complete: Optional[Callable[[TaskHandle], None]] = None,
        priority: int = 0,
        pool: str = "cpu",
        **kwargs: Any,
    ) -> TaskHandle:
        """Submit ``fn`` for background execution.

        Returns a :class:`TaskHandle`. Raises ``RuntimeError`` if the system is
        shut down. If ``fn`` declares a ``cancellation`` keyword argument, a
        :class:`CancellationToken` is passed so the body can observe cooperative
        cancellation.

        ``on_complete`` (optional) is invoked on the main thread during the
        deterministic finalization phase with the completed handle.
        ``priority`` orders pending work (higher first). ``pool`` selects the
        ``"cpu"`` (default) or ``"io"`` worker pool.
        """
        with self._shutdown_lock:
            if self._shutdown:
                raise RuntimeError("TaskSystem is shut down; no new submissions accepted")
        worker_pool = self._get_pool(pool)

        task_id = f"task-{next(self._seq)}"
        handle = TaskHandle(task_id)
        with self._handles_lock:
            self._handles[task_id] = handle

        if "cancellation" in kwargs:
            raise TypeError("'cancellation' is a reserved keyword argument")
        if _accepts_kwarg_cached(fn, "cancellation"):
            kwargs = dict(kwargs)
            kwargs["cancellation"] = CancellationToken(handle)
        if _accepts_kwarg_cached(fn, "progress"):
            kwargs = dict(kwargs)
            kwargs["progress"] = handle.set_progress

        def _runner() -> Any:
            handle._set_running()
            try:
                result = fn(*args, **kwargs)
            except BaseException as exc:  # noqa: BLE001 - preserve all failures
                handle._set_failed(exc)
                self._notify_complete(handle, on_complete)
                raise
            if handle.is_cancellation_requested():
                handle._set_cancelled()
            else:
                handle._set_completed(result)
            self._notify_complete(handle, on_complete)
            return result

        worker_pool.submit(priority, _runner)
        return handle

    def _notify_complete(
        self,
        handle: TaskHandle,
        on_complete: Optional[Callable[[TaskHandle], None]],
    ) -> None:
        with self._handles_lock:
            self._handles.pop(handle.id, None)
        if on_complete is None:
            return

        def _callback() -> None:
            try:
                on_complete(handle)
            except Exception:
                pass

        try:
            self.finalize_on_main(_callback)
        except Exception:
            pass

    def cancel(self, handle: TaskHandle) -> bool:
        """Request cancellation of a task.

        PENDING tasks may be cancelled before execution. RUNNING tasks receive a
        cancellation request observable via the token. COMPLETED/FAILED/CANCELLED
        tasks cannot be cancelled.
        """
        with self._handles_lock:
            stored = self._handles.get(handle.id)
        if stored is not None and stored is not handle:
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

    def finalize_main_thread(
        self,
        max_time_s: Optional[float] = None,
        max_callbacks: Optional[int] = None,
    ) -> int:
        """Drain and run pending main-thread finalizers.

        Must be called on the main thread. Optionally bounds work by a time
        budget (``max_time_s``) and/or callback count (``max_callbacks``), leaving
        any remaining callbacks queued for a later frame. Returns the number of
        finalizers run.
        """
        if threading.current_thread().ident != self._main_thread_id:
            raise RuntimeError("finalize_main_thread must be called on the main thread")
        if max_time_s is None and max_callbacks is None:
            # Fast path: drain the whole queue in one lock acquisition.
            with self._finalizers_lock:
                if not self._finalizers:
                    return 0
                batch = list(self._finalizers)
                self._finalizers.clear()
            for callback in batch:
                try:
                    callback()
                except Exception:
                    pass
            return len(batch)
        count = 0
        start = time.perf_counter()
        while True:
            if max_callbacks is not None and count >= max_callbacks:
                break
            if max_time_s is not None and (time.perf_counter() - start) >= max_time_s:
                break
            with self._finalizers_lock:
                if not self._finalizers:
                    break
                callback = self._finalizers.popleft()
            try:
                callback()
            except Exception:
                # A finalizer exception must not abort remaining finalizers.
                pass
            count += 1
        return count

    # ----------------------------------------------------------------- shutdown
    def shutdown(self, wait: bool = True) -> None:
        """Shut down the worker pools.

        No new submissions are accepted after shutdown begins. Pending tasks are
        cancelled; running tasks are allowed to finish when ``wait=True``.
        """
        with self._shutdown_lock:
            if self._shutdown:
                return
            self._shutdown = True

        with self._handles_lock:
            for handle in self._handles.values():
                if handle.state is TaskState.PENDING:
                    handle.request_cancellation()

        with self._pools_lock:
            pools = list(self._pools.values())
            self._pools.clear()
        for pool in pools:
            pool.shutdown(wait=wait)
        self._handles.clear()

    def __enter__(self) -> "TaskSystem":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.shutdown(wait=True)


@functools.lru_cache(maxsize=1024)
def _accepts_kwarg_cached(fn: Callable[..., Any], name: str) -> bool:
    """Return True if ``fn`` accepts a keyword argument named ``name``."""
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        # Builtins / callables whose signature cannot be inspected; assume the
        # traditional behavior of not accepting the token unless in kwargs.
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
