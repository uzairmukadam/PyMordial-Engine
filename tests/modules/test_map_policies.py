"""Tests for Map module Phase 2 streaming policies."""

import engine
from pymordial_map import (
    ChunkDefinition,
    LinearPolicy,
    MapAnchor,
    MapDefinition,
    MapModule,
    ManualPolicy,
    RadiusPolicy,
)


def _make_dummy_definition(chunks):
    return MapDefinition(
        map_id="policy-test",
        chunks={
            chunk_id: ChunkDefinition(
                chunk_id,
                bounds=bounds,
                nodes=({"name": chunk_id},),
                priority=priority,
            )
            for chunk_id, bounds, priority in chunks
        },
    )


def _session(app_factory):
    app = engine.Application(engine.AppConfig(name="map-policy-test", headless=True))
    module = MapModule()
    app.add_module_instance(module)
    app.start()
    return app, module


def _drive(streamer, steps=1):
    for _ in range(steps):
        streamer.update(1.0 / 60.0)
        streamer.wait_for_pending(5.0)


def test_manual_policy_does_not_stream_automatically():
    app, module = _session(None)
    try:
        definition = _make_dummy_definition(
            [("a", (-10, -10, -10, 10, 10, 10), 0)]
        )
        streamer = module.create_streamer(app, definition, policy=ManualPolicy())
        _drive(streamer, 2)
        assert streamer.active_chunks == ()
    finally:
        app.shutdown()


def test_radius_policy_loads_unloads_and_respects_hysteresis():
    app, module = _session(None)
    try:
        definition = _make_dummy_definition(
            [
                ("near", (-10, -10, -10, 10, 10, 10), 0),
                ("mid", (40, -10, -10, 60, 10, 10), 0),
                ("far", (90, -10, -10, 110, 10, 10), 0),
            ]
        )
        position = [0.0, 0.0, 0.0]
        anchor = MapAnchor(lambda: position)
        policy = RadiusPolicy(
            anchors=[anchor],
            load_radius=20.0,
            unload_radius=60.0,
        )
        streamer = module.create_streamer(app, definition, policy=policy)
        _drive(streamer)
        assert streamer.is_loaded("near")
        assert not streamer.is_loaded("mid")

        # Moving away beyond load radius but inside unload radius keeps it.
        position[:] = [30.0, 0.0, 0.0]
        _drive(streamer)
        assert streamer.is_loaded("near")

        # Moving far beyond unload radius unloads it.
        position[:] = [100.0, 0.0, 0.0]
        _drive(streamer)
        assert not streamer.is_loaded("near")
        assert streamer.is_loaded("far")
    finally:
        app.shutdown()


def test_radius_policy_respects_max_active_budget():
    app, module = _session(None)
    try:
        definition = _make_dummy_definition(
            [
                ("near", (-5, -5, -5, 5, 5, 5), 2),
                ("mid", (20, -5, -5, 30, 5, 5), 1),
            ]
        )
        anchor = MapAnchor.static((0.0, 0.0, 0.0))
        policy = RadiusPolicy(
            anchors=[anchor],
            load_radius=40.0,
            unload_radius=60.0,
            max_active=1,
        )
        streamer = module.create_streamer(app, definition, policy=policy)
        _drive(streamer)
        assert streamer.active_chunks == ("near",)
    finally:
        app.shutdown()


def test_linear_policy_window_loads_current_neighbors_and_unloads_behind():
    app, module = _session(None)
    try:
        definition = _make_dummy_definition(
            [
                ("a", (0, 0, 0, 10, 10, 10), 0),
                ("b", (0, 0, 10, 10, 10, 20), 0),
                ("c", (0, 0, 20, 10, 10, 30), 0),
            ]
        )
        position = [5.0, 0.0, 15.0]  # inside b
        anchor = MapAnchor(lambda: position)
        policy = LinearPolicy(
            order=("a", "b", "c"),
            anchor=anchor,
            behind=1,
            ahead=1,
        )
        streamer = module.create_streamer(app, definition, policy=policy)
        _drive(streamer)
        assert set(streamer.active_chunks) == {"a", "b", "c"}

        position[:] = [5.0, 0.0, 25.0]  # inside c -> window b,c
        _drive(streamer)
        assert set(streamer.active_chunks) == {"b", "c"}
        assert not streamer.is_loaded("a")
    finally:
        app.shutdown()
