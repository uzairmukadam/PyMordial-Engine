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


def test_grid_neighborhood_policy_uses_fixed_rings_and_hysteresis():
    from pymordial_map import ChunkDefinition, MapDefinition, MapGrid, GridNeighborhoodPolicy

    app, module = _session(None)
    try:
        grid = MapGrid(cell_size=(10.0, 10.0))
        chunks = {
            grid.cell_id((x, z)): ChunkDefinition.grid_cell(
                grid, (x, z), nodes=({"name": f"{x}_{z}"},)
            )
            for x in range(-1, 2)
            for z in range(-1, 2)
        }
        definition = MapDefinition("grid-policy", grid=grid, chunks=chunks)
        position = [5.0, 0.0, 5.0]  # cell (0, 0)
        policy = GridNeighborhoodPolicy(
            anchors=[MapAnchor(lambda: position)],
            load_radius_cells=1,
            unload_radius_cells=2,
        )
        streamer = module.create_streamer(app, definition, policy=policy)
        _drive(streamer, 4)
        assert set(streamer.active_chunks) == set(chunks)

        # Move to an empty area far away: everything is unloaded.
        position[:] = [500.0, 0.0, 500.0]
        _drive(streamer, 2)
        assert streamer.active_chunks == ()
    finally:
        app.shutdown()


def test_data_layers_control_streaming_modes_and_toggles():
    from pymordial_map import (
        ChunkDefinition,
        MapDefinition,
        StreamingDecision,
        StreamingPolicy,
    )

    class _AllPolicy(StreamingPolicy):
        def evaluate(self, streamer):
            return StreamingDecision(load=tuple(streamer.definition.chunk_ids()))

    app, module = _session(None)
    try:
        definition = MapDefinition(
            map_id="layered",
            layers={
                "gameplay": {"mode": "streamed"},
                "decor": {"mode": "streamed"},
                "quest": {"mode": "trigger_only"},
                "always": {"mode": "always"},
            },
            chunks={
                "a": ChunkDefinition("a", nodes=({"name": "a"},), layer="gameplay"),
                "b": ChunkDefinition("b", nodes=({"name": "b"},), layer="decor"),
                "c": ChunkDefinition("c", nodes=({"name": "c"},), layer="quest"),
                "d": ChunkDefinition("d", nodes=({"name": "d"},), layer="always"),
            },
        )
        streamer = module.create_streamer(app, definition, policy=ManualPolicy())
        _drive(streamer, 2)
        assert streamer.is_loaded("d")  # always layer loads without a policy
        assert not streamer.is_loaded("a")
        assert not streamer.is_loaded("c")

        streamer.set_policy(_AllPolicy())
        _drive(streamer, 3)
        assert streamer.is_loaded("a")
        assert streamer.is_loaded("b")
        assert not streamer.is_loaded("c")  # trigger-only layer skipped by policy

        streamer.set_layer_enabled("decor", False)
        assert not streamer.is_loaded("b")
        streamer.set_layer_enabled("decor", True)
        _drive(streamer, 2)
        assert streamer.is_loaded("b")

        snapshot = streamer.debug_snapshot()
        assert snapshot["layers"]["always"]["mode"] == "always"
        assert snapshot["layers"]["decor"]["enabled"] is True
    finally:
        app.shutdown()


def test_pin_cancel_and_streaming_diagnostics():
    from pymordial_map import StreamingDecision, StreamingPolicy

    class _UnloadAllPolicy(StreamingPolicy):
        def evaluate(self, streamer):
            return StreamingDecision(unload=tuple(streamer.active_chunks))

    app, module = _session(None)
    try:
        definition = MapDefinition(
            map_id="pin-test",
            chunks={
                "a": ChunkDefinition("a", nodes=({"name": "a"},)),
                "b": ChunkDefinition("b", nodes=({"name": "b"},)),
            },
        )
        streamer = module.create_streamer(app, definition, policy=ManualPolicy())
        streamer.load_chunk("a")
        assert streamer.is_loaded("a")
        streamer.pin_chunk("a")
        assert streamer.pinned_chunks() == ("a",)

        streamer.set_policy(_UnloadAllPolicy())
        _drive(streamer, 2)
        assert streamer.is_loaded("a")  # pinned chunks resist policy unloads
        streamer.unpin_chunk("a")
        _drive(streamer, 2)
        assert not streamer.is_loaded("a")

        # Cancel an in-flight load: its activation is discarded.
        streamer.set_policy(ManualPolicy())
        streamer.request_chunk("b")
        assert streamer.cancel_load("b") is True
        streamer.wait_for_pending(5.0)
        streamer.update(1.0 / 60.0)
        assert not streamer.is_loaded("b")

        diag = streamer.streaming_diagnostics()
        assert diag["loads_cancelled"] >= 1
        assert diag["updates"] >= 2
        snapshot = streamer.debug_snapshot()
        assert "diagnostics" in snapshot and "pinned_chunks" in snapshot
    finally:
        app.shutdown()


def test_grid_neighborhood_policy_supports_2d_and_3d_rings():
    from pymordial_map import ChunkDefinition, MapDefinition, MapGrid, GridNeighborhoodPolicy

    app, module = _session(None)
    try:
        grid = MapGrid(cell_size=(10.0, 10.0, 10.0))
        chunks = {}
        for x in range(-1, 2):
            for y in range(-1, 2):
                for z in range(-1, 2):
                    coords = (x, y, z)
                    chunks[grid.cell_id(coords)] = ChunkDefinition.grid_cell(
                        grid, coords, nodes=({"name": f"{x}_{y}_{z}"},)
                    )
        definition = MapDefinition("space-grid", grid=grid, chunks=chunks)
        position = [5.0, 5.0, 5.0]  # cell (0, 0, 0)

        policy = GridNeighborhoodPolicy(
            anchors=[MapAnchor(lambda: position)],
            load_radius_cells=1,
            unload_radius_cells=1,
            dimensions="auto",
        )
        streamer = module.create_streamer(app, definition, policy=policy)
        _drive(streamer, 12)
        assert len(streamer.active_chunks) == 27

        # Force 2D rings on the same 3D grid: only the anchor's y layer loads.
        streamer.shutdown()
        module.streamers.clear()
        policy2 = GridNeighborhoodPolicy(
            anchors=[MapAnchor(lambda: position)],
            load_radius_cells=1,
            unload_radius_cells=1,
            dimensions="2d",
        )
        streamer2 = module.create_streamer(app, definition, policy=policy2)
        _drive(streamer2, 6)
        assert len(streamer2.active_chunks) == 9
        assert all(
            streamer2.definition.get_chunk(cid).coords[1] == 0
            for cid in streamer2.active_chunks
        )
    finally:
        app.shutdown()


def test_spatial_radius_policy_streams_nearby_3d_volumes():
    from pymordial_map import SpatialRadiusPolicy

    app, module = _session(None)
    try:
        definition = MapDefinition(
            map_id="space",
            chunks={
                "origin": ChunkDefinition(
                    "origin", bounds=(-5, -5, -5, 5, 5, 5), nodes=({"name": "o"},)
                ),
                "near": ChunkDefinition(
                    "near", bounds=(20, -5, -5, 30, 5, 5), nodes=({"name": "n"},)
                ),
                "far": ChunkDefinition(
                    "far", bounds=(200, -5, -5, 210, 5, 5), nodes=({"name": "f"},)
                ),
            },
        )
        position = [0.0, 0.0, 0.0]
        policy = SpatialRadiusPolicy(
            anchors=[MapAnchor(lambda: position)],
            load_radius=30.0,
            unload_radius=40.0,
            bucket_size=16.0,
        )
        streamer = module.create_streamer(app, definition, policy=policy)
        _drive(streamer, 2)
        assert streamer.is_loaded("origin")
        assert streamer.is_loaded("near")
        assert not streamer.is_loaded("far")

        position[:] = [205.0, 0.0, 0.0]
        _drive(streamer, 2)
        assert streamer.is_loaded("far")
        assert not streamer.is_loaded("origin")
    finally:
        app.shutdown()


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
