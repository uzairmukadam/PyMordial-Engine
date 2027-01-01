"""Tests for map schema v2, world partition grid and prefab v2."""

import json
from types import SimpleNamespace

import pytest

from pymordial_map import (
    ChunkDefinition,
    MapComponentRegistry,
    MapDefinition,
    MapGrid,
    MapKit,
    MapModule,
    MapValidationError,
    expand_scene_nodes,
    validate_map_dict,
)


def test_schema_validation_reports_all_errors():
    report = validate_map_dict(
        {
            "schema_version": 1,
            "map_id": "",
            "cells": [
                {"id": "a"},
                {"id": "a", "bounds": [5, 0, 0, 1, 1, 1]},
            ],
        }
    )
    assert not report.ok
    assert any("schema_version" in error for error in report.errors)
    assert any("map_id" in error for error in report.errors)
    assert any("needs bounds or grid coords" in error for error in report.errors)
    assert any("min values" in error for error in report.errors)
    assert any("duplicates" in error for error in report.errors)


def test_invalid_map_manifest_raises_validation_error():
    with pytest.raises(MapValidationError):
        MapDefinition.from_dict({"schema_version": 2, "map_id": "bad", "cells": [{"id": "x"}]})


def test_grid_cells_resolve_bounds_and_lookup():
    grid = MapGrid(cell_size=(16.0, 16.0), origin=(0.0, 0.0))
    definition = MapDefinition(
        map_id="gridmap",
        grid=grid,
        chunks={
            "0_0": ChunkDefinition.grid_cell(grid, (0, 0)),
            "1_0": ChunkDefinition.grid_cell(grid, (1, 0)),
        },
    )
    chunk = definition.get_chunk("1_0")
    assert chunk.coords == (1, 0)
    assert chunk.bounds[0] == 16.0 and chunk.bounds[3] == 32.0
    assert definition.cell_at((4.0, 0.0, 4.0)) == "0_0"
    assert definition.cell_at((20.0, 0.0, 4.0)) == "1_0"
    assert definition.cell_at((100.0, 0.0, 100.0)) is None
    assert definition.grid_cell_id((2, 3)) == "2_3"
    assert MapGrid.parse_cell_id("-2_5") == (-2, 5)


def test_map_grid_supports_3d_cells_for_space_maps():
    grid = MapGrid(cell_size=(16.0, 8.0, 16.0), origin=(0.0, 0.0, 0.0))
    assert grid.is_3d
    coords = grid.cell_coords((17.0, 5.0, 3.0))
    assert coords == (1, 0, 0)
    assert grid.cell_id(coords) == "1_0_0"
    assert grid.parse_cell_id("1_0_0") == (1, 0, 0)
    assert grid.cell_bounds((1, 0, 0)) == (16.0, 0.0, 0.0, 32.0, 8.0, 16.0)


def test_map_manifest_roundtrip_with_grid_and_layers():
    grid = MapGrid(cell_size=(8.0, 8.0))
    definition = MapDefinition(
        map_id="world",
        grid=grid,
        layers={"gameplay": {}, "detail": {"stream_distance": 0.5}},
        chunks={
            "0_0": ChunkDefinition.grid_cell(
                grid, (0, 0), nodes=({"name": "floor"},), layer="gameplay"
            ),
        },
    )
    data = json.loads(definition.to_dict() and json.dumps(definition.to_dict()))
    assert data["schema_version"] == 2
    assert data["grid"]["cell_size"] == [8.0, 8.0]
    decoded = MapDefinition.from_dict(data)
    assert decoded.grid is not None and decoded.grid.cell_size == (8.0, 8.0)
    assert decoded.get_chunk("0_0").layer == "gameplay"
    assert "detail" in decoded.layers


def test_prefab_inheritance_overrides_grid_placement_and_nesting():
    kit = MapKit.from_dict(
        {
            "name": "kit",
            "prefabs": {
                "post": {
                    "nodes": [
                        {
                            "name": "shaft",
                            "position": [0.0, 0.0, 0.0],
                            "components": {"shape": {"kind": "box"}},
                        }
                    ]
                },
                "tall_post": {
                    "extends": "post",
                    "overrides": {"shaft": {"scale": [1.0, 3.0, 1.0]}},
                    "nodes": [{"name": "cap", "position": [0.0, 3.0, 0.0]}],
                },
                "gate": {
                    "nodes": [
                        {
                            "prefab": "tall_post",
                            "name": "left",
                            "position": [-2.0, 0.0, 0.0],
                        },
                        {
                            "prefab": "tall_post",
                            "name": "right",
                            "position": [2.0, 0.0, 0.0],
                        },
                    ]
                },
            },
        }
    )
    nodes = expand_scene_nodes(
        [
            {
                "prefab": "gate",
                "name": "gate_a",
                "position": [10.0, 0.0, 0.0],
                "overrides": {
                    "left:shaft": {"components": {"shape": {"material": "stone"}}},
                },
            },
            {
                "prefab": "post",
                "name": "fence",
                "position": [0.0, 0.0, 5.0],
                "grid": {"count": [2, 1, 2], "step": [2.0, 0.0, 2.0]},
            },
        ],
        kit,
    )
    names = [node["name"] for node in nodes]
    assert "gate_a:left:shaft" in names
    assert "gate_a:right:cap" in names
    assert "fence_0:shaft" in names and "fence_3:shaft" in names

    left = next(n for n in nodes if n["name"] == "gate_a:left:shaft")
    assert left["position"][0] == 8.0
    assert left["scale"][1] == 3.0
    assert left["components"]["shape"]["material"] == "stone"
    assert left["components"]["shape"]["kind"] == "box"


def test_entity_stable_ids_and_save_state_roundtrip():
    import engine
    from pymordial_map import ManualPolicy

    app = engine.Application(engine.AppConfig(name="map-state-test", headless=True))
    module = MapModule()
    app.add_module_instance(module)
    app.start()
    try:
        definition = MapDefinition(
            map_id="state-map",
            chunks={
                "a": ChunkDefinition(
                    "a",
                    nodes=({"name": "door"}, {"name": "chest"}),
                )
            },
        )
        streamer = module.create_streamer(app, definition, policy=ManualPolicy())
        streamer.load_chunk("a")
        chunk = streamer.chunk("a")
        door = next(
            entity
            for entity in chunk.entities
            if streamer.entity_id(entity) == "a:door"
        )
        chest = next(
            entity
            for entity in chunk.entities
            if streamer.entity_id(entity) == "a:chest"
        )
        streamer.entity_state(door)["open"] = True
        streamer.set_entity_state(chest, "looted", True)
        streamer.set_state("quest_stage", 2)

        snapshot = streamer.save_state()
        streamer.unload_chunk("a")
        assert streamer.entity_for_id("a:door") is None

        streamer.load_chunk("a")
        door2 = streamer.entity_for_id("a:door")
        assert door2 is not None
        assert streamer.entity_state(door2)["open"] is True
        chest2 = streamer.entity_for_id("a:chest")
        assert streamer.entity_state(chest2)["looted"] is True

        streamer.set_state("quest_stage", 9)
        streamer.load_state(snapshot)
        assert streamer.get_state("quest_stage") == 2
        assert streamer.save_state()["entity_state"]["a:door"]["open"] is True
    finally:
        app.shutdown()


def test_map_module_discovers_module_component_binders():
    calls = []

    class WaterModule:
        def register_map_components(self, registry):
            registry.register(
                "water:surface",
                lambda app, entity, value, node: calls.append((entity, value)),
            )

    class FakeApp:
        modules = SimpleNamespace(
            attached=[SimpleNamespace(instance=WaterModule())]
        )

    module = MapModule()
    module.on_attach(FakeApp())
    node = SimpleNamespace(
        components={"water:surface": {"height": 2.0}},
    )
    module.component_registry(None, "entity-1", node)
    assert calls == [("entity-1", {"height": 2.0})]

    # Direct convenience registration also works, including detach hooks.
    module.register_component(
        "light:point",
        lambda app, entity, value, node: calls.append((entity, value)),
        detach=lambda app, entity, value, node: calls.append(("detach", entity)),
    )
    node2 = SimpleNamespace(components={"light:point": 1})
    module.component_registry(None, "e2", node2)
    assert ("e2", 1) in calls
    module.component_registry.detach(None, "e2", node2)
    assert ("detach", "e2") in calls
