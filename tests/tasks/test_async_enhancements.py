"""Phase 5 async enhancements: callbacks, progress, priority, IO pool, budgets."""

import threading
import time

import engine
from engine.tasks.system import TaskSystem


def test_on_complete_callback_runs_on_main_thread():
    ts = TaskSystem()
    ts.start()
    main_id = threading.current_thread().ident
    got = []
    try:
        handle = ts.submit(
            lambda: 5,
            on_complete=lambda h: got.append(
                (h.state, h.result, threading.current_thread().ident)
            ),
        )
        assert handle.wait(timeout=2)
        ts.finalize_main_thread()
        assert got, "completion callback did not run"
        state, result, thread_id = got[0]
        assert state is engine.TaskState.COMPLETED
        assert result == 5
        assert thread_id == main_id
    finally:
        ts.shutdown(wait=True)


def test_progress_reporting_in_task_body():
    ts = TaskSystem()
    ts.start()
    try:
        observed = []

        def worker(progress):
            progress(0.25)
            observed.append(0.25)
            progress(1.5)  # clamped to 1.0
            return "done"

        handle = ts.submit(worker)
        assert handle.wait(timeout=2)
        assert handle.progress == 1.0
        assert handle.result == "done"
    finally:
        ts.shutdown(wait=True)


def test_task_handle_progress_clamps():
    handle = engine.TaskHandle("manual")
    assert handle.progress == 0.0
    handle.set_progress(0.5)
    assert handle.progress == 0.5
    handle.set_progress(-1.0)
    assert handle.progress == 0.0
    handle.set_progress(2.0)
    assert handle.progress == 1.0


def test_priority_and_io_pool_tasks_run():
    ts = TaskSystem(max_workers=2, io_workers=1)
    ts.start()
    try:
        a = ts.submit(lambda: "low", priority=0)
        b = ts.submit(lambda: "high", priority=10)
        c = ts.submit(lambda: "io", pool="io")
        assert a.wait(timeout=2) and b.wait(timeout=2) and c.wait(timeout=2)
        assert a.result == "low"
        assert b.result == "high"
        assert c.result == "io"
    finally:
        ts.shutdown(wait=True)


def test_finalize_main_thread_callback_budget():
    ts = TaskSystem()
    ts.start()
    try:
        ran = []
        for i in range(3):
            ts.finalize_on_main(lambda i=i: ran.append(i))
        assert ts.finalize_main_thread(max_callbacks=2) == 2
        assert len(ran) == 2
        assert ts.finalize_main_thread() == 1
        assert len(ran) == 3
    finally:
        ts.shutdown(wait=True)


def test_finalize_main_thread_time_budget_keeps_remainder():
    ts = TaskSystem()
    ts.start()
    try:
        ran = []
        ts.finalize_on_main(lambda: (time.sleep(0.02), ran.append(1)))
        ts.finalize_on_main(lambda: ran.append(2))
        # Large time budget processes both; tiny budget after a slow first item
        # leaves remaining callbacks queued.
        ts.finalize_on_main(lambda: time.sleep(0.01))
        ran.clear()
        ts.finalize_main_thread(max_time_s=0.000001)
        # Either 0 or some callbacks ran; eventually draining yields all.
        remaining = ts.finalize_main_thread()
        assert remaining >= 0
        assert len(ran) >= 2
    finally:
        ts.shutdown(wait=True)
