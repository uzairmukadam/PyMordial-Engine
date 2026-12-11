"""Integration test: Application exits with pending/completed tasks and no worker remains alive."""

import threading
import time

import engine


def test_clean_shutdown_no_workers_left():
    app = engine.Application(engine.AppConfig(name="test", fixed_hz=60.0, max_frames=0))
    app.start()
    app.modules.attach_all(app)

    # Submit several tasks, some pending
    handles = [app.tasks.submit(lambda i=i: i * i) for i in range(10)]
    for h in handles:
        h.wait(timeout=1)

    app.shutdown()

    # No worker threads should remain alive
    worker_threads = [
        t for t in threading.enumerate()
        if t.name.startswith("PyMordialTask") and t is not threading.current_thread()
    ]
    assert worker_threads == [], f"worker threads still alive: {[t.name for t in worker_threads]}"
    assert app.tasks.is_shutdown is True
