"""Phase 5: LoadingState transition while the loop keeps rendering."""

import time

import engine


def test_loading_state_transition_keeps_rendering():
    app = engine.Application(engine.AppConfig(name="loading-test"))
    render_calls = []
    app.loop.on_render = lambda dt: render_calls.append(dt)
    results = {}
    app.start()
    try:
        def prepare():
            time.sleep(0.05)
            return {"assets": 3}

        def activate(result):
            results["activated"] = result

        def deactivate():
            results["deactivated"] = True

        state = engine.LoadingState(
            app.tasks,
            prepare=prepare,
            activate=activate,
            deactivate=deactivate,
            name="test-level",
        )
        state.begin()
        assert results.get("deactivated") is True
        assert state.is_loading

        deadline = time.monotonic() + 2.0
        while state.is_loading and time.monotonic() < deadline:
            app.step(frame_time=1.0 / 60.0)
            time.sleep(0.001)

        assert state.is_ready
        assert results["activated"] == {"assets": 3}
        # The loop kept stepping/rendering while the load ran in the background.
        assert len(render_calls) >= 2
    finally:
        app.shutdown()


def test_loading_state_failure_is_reported():
    app = engine.Application(engine.AppConfig(name="loading-fail"))
    app.start()
    try:
        def prepare():
            raise RuntimeError("boom")

        state = engine.LoadingState(app.tasks, prepare=prepare)
        state.begin()
        deadline = time.monotonic() + 2.0
        while state.is_loading and time.monotonic() < deadline:
            app.step(frame_time=1.0 / 60.0)
            time.sleep(0.001)
        assert state.phase is engine.LoadingPhase.FAILED
        assert isinstance(state.error, RuntimeError)
    finally:
        app.shutdown()
