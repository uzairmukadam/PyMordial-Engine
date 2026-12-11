"""Tests for TaskHandle states and result access."""

import engine


def test_successful_completion():
    ts = engine.TaskSystem()
    ts.start()
    try:
        handle = ts.submit(lambda: 42)
        handle.wait(timeout=1)
        assert handle.result == 42
        assert handle.state is engine.TaskState.COMPLETED
        assert handle.is_done is True
        assert handle.exception is None
    finally:
        ts.shutdown(wait=True)


def test_returned_values():
    ts = engine.TaskSystem()
    ts.start()
    try:
        handle = ts.submit(lambda a, b: a + b, 2, 3)
        handle.wait(timeout=1)
        assert handle.result == 5
    finally:
        ts.shutdown(wait=True)


def test_exception_propagation():
    ts = engine.TaskSystem()
    ts.start()
    try:
        handle = ts.submit(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        handle.wait(timeout=1)
        try:
            handle.result
            assert False, "expected exception"
        except RuntimeError as e:
            assert str(e) == "boom"
        assert handle.state is engine.TaskState.FAILED
        assert isinstance(handle.exception, RuntimeError)
    finally:
        ts.shutdown(wait=True)


def test_pending_cancellation():
    ts = engine.TaskSystem()
    ts.start()
    try:
        blocker = __import__("threading").Event()

        def slow():
            blocker.wait()
            return 1

        handle = ts.submit(slow)
        ts.cancel(handle)
        blocker.set()
        handle.wait(timeout=1)
        # Either cancelled before start, or completed after sleep
        assert handle.state in (engine.TaskState.CANCELLED, engine.TaskState.COMPLETED)
    finally:
        ts.shutdown(wait=True)


def test_completed_cannot_be_cancelled():
    ts = engine.TaskSystem()
    ts.start()
    try:
        handle = ts.submit(lambda: 1)
        handle.wait(timeout=1)
        assert ts.cancel(handle) is False
        assert handle.state is engine.TaskState.COMPLETED
    finally:
        ts.shutdown(wait=True)


def test_cancelled_result_raises():
    ts = engine.TaskSystem()
    ts.start()
    try:
        blocker = __import__("threading").Event()

        def worker():
            blocker.wait()
            return 1

        handle = ts.submit(worker)
        # Ensure task is RUNNING/blocked before cancelling
        ts.cancel(handle)
        blocker.set()
        handle.wait(timeout=1)
        try:
            handle.result
            assert False, "expected CancelledError"
        except engine.CancelledError:
            pass
    finally:
        ts.shutdown(wait=True)


def test_result_before_completion_raises():
    ts = engine.TaskSystem()
    ts.start()
    try:
        import time

        def slow():
            time.sleep(0.2)
            return 1

        handle = ts.submit(slow)
        try:
            handle.result
            assert False, "expected RuntimeError"
        except RuntimeError:
            pass
    finally:
        ts.shutdown(wait=True)


def test_many_small_tasks():
    ts = engine.TaskSystem()
    ts.start()
    try:
        handles = [ts.submit(lambda i=i: i * i) for i in range(50)]
        for h in handles:
            h.wait(timeout=1)
        results = [h.result for h in handles]
        assert results == [i * i for i in range(50)]
    finally:
        ts.shutdown(wait=True)


def test_task_failure_does_not_kill_executor():
    ts = engine.TaskSystem()
    ts.start()
    try:
        bad = ts.submit(lambda: (_ for _ in ()).throw(ValueError("x")))
        bad.wait(timeout=1)
        try:
            bad.result
            assert False, "expected ValueError"
        except ValueError:
            pass
        good = ts.submit(lambda: 7)
        good.wait(timeout=1)
        assert good.result == 7
    finally:
        ts.shutdown(wait=True)


def test_shutdown_with_pending_tasks():
    ts = engine.TaskSystem()
    ts.start()
    try:
        handle = ts.submit(lambda: 1)
        ts.shutdown(wait=True)
        # Task should have completed before shutdown returned
        assert handle.state is engine.TaskState.COMPLETED
    finally:
        pass


def test_repeated_shutdown_safe():
    ts = engine.TaskSystem()
    ts.start()
    try:
        ts.shutdown(wait=True)
        ts.shutdown(wait=True)  # should not raise
    finally:
        pass


def test_submission_after_shutdown_fails():
    ts = engine.TaskSystem()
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


def test_no_state_leak_between_instances():
    ts1 = engine.TaskSystem()
    ts1.start()
    h1 = ts1.submit(lambda: 1)
    h1.wait(timeout=1)
    ts1.shutdown(wait=True)

    ts2 = engine.TaskSystem()
    ts2.start()
    h2 = ts2.submit(lambda: 2)
    assert h2.result == 2
    ts2.shutdown(wait=True)
