"""Async Runtime Work Core tests (NC-4B).

Tests the TaskSystem's background work submission, main-thread completion
handoff, exception propagation, cancellation, and shutdown behavior.
"""

import engine
from engine.tasks.system import TaskSystem, CancellationToken


def test_async_submission_and_completion():
    ts = TaskSystem()
    ts.start()
    try:
        handle = ts.submit(lambda: 42)
        handle.wait(timeout=5)
        assert handle.state is engine.TaskState.COMPLETED
        assert handle.result == 42
    finally:
        ts.shutdown(wait=True)


def test_async_exception_propagation():
    ts = TaskSystem()
    ts.start()
    try:
        handle = ts.submit(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        handle.wait(timeout=5)
        assert handle.state is engine.TaskState.FAILED
        try:
            handle.result
            assert False, "expected RuntimeError"
        except RuntimeError as e:
            assert str(e) == "boom"
    finally:
        ts.shutdown(wait=True)


def test_async_multiple_tasks():
    ts = TaskSystem()
    ts.start()
    try:
        handles = [ts.submit(lambda i=i: i * i) for i in range(50)]
        for h in handles:
            h.wait(timeout=5)
        results = [h.result for h in handles]
        assert results == [i * i for i in range(50)]
    finally:
        ts.shutdown(wait=True)


def test_async_cancellation_pending():
    ts = TaskSystem()
    ts.start()
    try:
        import threading
        blocker = threading.Event()

        def slow():
            blocker.wait()
            return 1

        handle = ts.submit(slow)
        # Give the task a moment to start running.
        import time
        time.sleep(0.1)
        assert ts.cancel(handle) is True
        blocker.set()
        handle.wait(timeout=5)
        assert handle.state is engine.TaskState.CANCELLED
    finally:
        ts.shutdown(wait=True)


def test_async_main_thread_completion_handoff():
    """Background work result is transferred to the main thread via finalize."""
    ts = TaskSystem()
    ts.start()
    results = []
    try:
        handle = ts.submit(lambda: 99)
        handle.wait(timeout=5)
        assert handle.state is engine.TaskState.COMPLETED

        # Enqueue a main-thread finalizer that consumes the completed result.
        def finalize():
            results.append(handle.result)

        ts.finalize_on_main(finalize)
        count = ts.finalize_main_thread()
        assert count == 1
        assert results == [99]
    finally:
        ts.shutdown(wait=True)


def test_async_shutdown_with_outstanding_work():
    ts = TaskSystem()
    ts.start()
    try:
        import threading
        blocker = threading.Event()

        def slow():
            blocker.wait(timeout=1)
            return 1

        handle = ts.submit(slow)
        # Shutdown while task is pending/running.
        ts.shutdown(wait=True)
        # Task should have completed (wait=True lets running tasks finish).
        assert handle.state in (engine.TaskState.COMPLETED, engine.TaskState.CANCELLED)
    finally:
        pass


def test_async_no_work_unused():
    """The engine operates normally when no async work is submitted."""
    ts = TaskSystem()
    ts.start()
    try:
        count = ts.finalize_main_thread()
        assert count == 0
    finally:
        ts.shutdown(wait=True)


def test_async_cancellation_token_observable():
    ts = TaskSystem()
    ts.start()
    try:
        token_seen = {}

        def worker(cancellation=None):
            token_seen["token"] = cancellation
            token_seen["requested"] = (
                cancellation.is_cancellation_requested if cancellation is not None else False
            )
            return 1

        handle = ts.submit(worker)
        handle.wait(timeout=5)
        assert handle.state is engine.TaskState.COMPLETED
        assert isinstance(token_seen["token"], CancellationToken)
        assert token_seen["requested"] is False
    finally:
        ts.shutdown(wait=True)


def test_async_submission_after_shutdown_fails():
    ts = TaskSystem()
    ts.start()
    try:
        ts.shutdown(wait=True)
        try:
            ts.submit(lambda: 1)
            assert False, "expected RuntimeError"
        except RuntimeError:
            pass
    finally:
        pass


def test_async_repeated_shutdown_safe():
    ts = TaskSystem()
    ts.start()
    try:
        ts.shutdown(wait=True)
        ts.shutdown(wait=True)  # should not raise
    finally:
        pass
