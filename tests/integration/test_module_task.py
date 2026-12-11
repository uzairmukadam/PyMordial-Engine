"""Integration test: a Module submits background work and finalizes the result safely."""

import threading

import engine


def test_module_submits_background_work_and_finalizes_on_main():
    app = engine.Application(engine.AppConfig(name="test", fixed_hz=60.0, max_frames=0))
    main_thread_id = threading.current_thread().ident
    results = []

    class WorkerModule(engine.Module):
        def on_attach(self, app):
            def work():
                # background-safe computation
                return sum(range(100))

            def on_result():
                # This finalizer must run on the main thread
                results.append(threading.current_thread().ident == main_thread_id)
                h = app.tasks.submit(lambda: 1)
                h.wait(timeout=1)
                results.append(h.result)

            handle = app.tasks.submit(work)
            app.tasks.finalize_on_main(on_result)

    app.add_module("pymordial.worker", lambda: WorkerModule())
    app.start()
    # Drain finalizers on the main thread (as the frame loop does)
    app.tasks.finalize_main_thread()
    app.shutdown()
    assert results == [True, 1]
