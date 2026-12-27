"""Tests for main-thread finalization and cooperative cancellation."""

import threading

import engine


def test_finalizer_runs_on_main_thread():
    ts = engine.TaskSystem()
    ts.start()
    try:
        main_thread_id = threading.current_thread().ident
        finalizer_ran_on = []

        def worker():
            # Enqueue a finalizer from the worker thread
            ts.finalize_on_main(lambda: finalizer_ran_on.append(threading.current_thread().ident))
            return "done"

        handle = ts.submit(worker)
        assert handle.result == "done"
        # Drain finalizers on the main thread (simulating the frame loop)
        ts.finalize_main_thread()
        assert finalizer_ran_on == [main_thread_id]
    finally:
        ts.shutdown(wait=True)


def test_finalize_main_thread_must_be_main_thread():
    ts = engine.TaskSystem()
    ts.start()
    try:
        result = []

        def worker():
            try:
                ts.finalize_main_thread()
                result.append("ran-on-worker")
            except RuntimeError:
                result.append("raised-on-worker")
            return 1

        ts.submit(worker)._completed.wait(timeout=1)
        assert result == ["raised-on-worker"]
    finally:
        ts.shutdown(wait=True)


def test_cancellation_token_observable():
    ts = engine.TaskSystem()
    ts.start()
    try:
        observed = []

        def worker(cancellation):
            while not cancellation.is_cancellation_requested:
                pass
            observed.append(True)
            return 1

        handle = ts.submit(worker)
        ts.cancel(handle)
        handle._completed.wait(timeout=1)
        assert observed == [True]
        assert handle.state is engine.TaskState.CANCELLED
    finally:
        ts.shutdown(wait=True)


def test_cancel_pending_before_execution():
    ts = engine.TaskSystem()
    ts.start()
    try:
        ran = []

        def worker():
            ran.append(True)
            return 1

        handle = ts.submit(worker)
        # Cancel immediately; may or may not have started
        ts.cancel(handle)
        handle._completed.wait(timeout=1)
        assert handle.state in (engine.TaskState.CANCELLED, engine.TaskState.COMPLETED)
    finally:
        ts.shutdown(wait=True)


def test_finalizer_exception_does_not_abort_others():
    ts = engine.TaskSystem()
    ts.start()
    try:
        ran = []

        def worker():
            ts.finalize_on_main(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
            ts.finalize_on_main(lambda: ran.append("second"))
            return 1

        ts.submit(worker)._completed.wait(timeout=1)
        ts.finalize_main_thread()
        assert "second" in ran
    finally:
        ts.shutdown(wait=True)


def test_bounded_finalizer_queue():
    ts = engine.TaskSystem()
    ts.start()
    try:
        # Fill the queue to capacity
        for _ in range(engine.tasks.system.MAX_FINALIZERS):
            ts.finalize_on_main(lambda: None)
        try:
            ts.finalize_on_main(lambda: None)
            assert False, "expected RuntimeError"
        except RuntimeError:
            pass
    finally:
        ts.shutdown(wait=True)
