"""Tests for the first-party Map module (Phase 1: loading and ownership)."""

import json
from dataclasses import dataclass

import engine
from pymordial_map import (
    ChunkDefinition,
    MapComponentRegistry,
    MapDefinition,
    MapModule,
    MapStreamer,
    deserialize_map_definition,
    load_map_definition,
    serialize_map_definition,
)


@dataclass
class _Marker:
    value: object


def test_map_kit_expands_prefab_instances_with_transform_and_repeat():
    from pymordial_map import MapKit, expand_scene_nodes

    kit = MapKit("test_kit")
    kit.add_prefab(
        "post",
        [
            engine.SceneNode(
                name="shaft",
                position=(1.0, 0.0, 0.0),
                components={"shape": {"kind": "box", "half_extents": [0.1, 1.0, 0.1], "material": "metal"}},
            )
        ],
    )
    nodes = expand_scene_nodes(
        [
            {
                "prefab": "post",
                "name": "row",
                "position": [10.0, 0.0, 0.0],
                "repeat": {"count": 3, "step": [0.0, 0.0, 2.0]},
            }
        ],
        kit,
    )
    assert len(nodes) == 3
    positions = [tuple(node["position"]) for node in nodes]
    assert positions == [(11.0, 0.0, 0.0), (11.0, 0.0, 2.0), (11.0, 0.0, 4.0)]
    assert all(node["components"]["shape"]["material"] == "metal" for node in nodes)


def test_map_definition_roundtrip_and_inline_chunks():
    definition = MapDefinition(
        map_id="test",
        metadata={"author": "test"},
        chunks={
            "a": ChunkDefinition(
                "a",
                bounds=(0, 0, 0, 10, 10, 10),
                nodes=(
                    {
                        "name": "root",
                        "position": [1.0, 2.0, 3.0],
                        "children": [
                            {
                                "name": "child",
                                "position": [0.0, 1.0, 0.0],
                                "components": {"marker": 7},
                            }
                        ],
                    },
                ),
                tags=("outdoor",),
                priority=2,
            )
        },
    )
    encoded = serialize_map_definition(definition)
    decoded = deserialize_map_definition(encoded)
    assert decoded.map_id == "test"
    assert decoded.chunk_ids() == ("a",)
    chunk = decoded.get_chunk("a")
    assert chunk.bounds == (0, 0, 0, 10, 10, 10)
    assert chunk.tags == ("outdoor",)
    assert chunk.priority == 2

    scene = decoded.load_chunk_scene("a")
    assert len(scene.nodes) == 1
    assert scene.nodes[0].name == "root"
    assert scene.nodes[0].children[0].components == {"marker": 7}


def test_load_map_manifest_with_external_chunk_file(tmp_path):
    chunk_scene = engine.Scene(
        name="chunk_a",
        nodes=[
            engine.SceneNode(
                name="tower",
                position=(4.0, 1.0, -2.0),
                components={"marker": "tower"},
            )
        ],
    )
    (tmp_path / "chunk_a.json").write_bytes(engine.serialize_scene(chunk_scene))
    manifest = {
        "map_id": "palace",
        "metadata": {"region": "desert"},
        "chunks": [
            {
                "id": "a",
                "bounds": [0, 0, 0, 16, 16, 16],
                "source": "chunk_a.json",
                "depends_on": [],
            }
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    definition = load_map_definition(manifest_path)
    assert definition.map_id == "palace"
    assert definition.metadata == {"region": "desert"}
    scene = definition.load_chunk_scene("a")
    assert scene.nodes[0].name == "tower"
    assert scene.nodes[0].components == {"marker": "tower"}


def test_chunk_state_persists_across_unload_reload_and_debug_snapshot():
    app = engine.Application(engine.AppConfig(name="map-state-test", headless=True))
    module = MapModule()
    app.add_module_instance(module)
    app.start()
    try:
        definition = MapDefinition(
            map_id="state-map",
            chunks={
                "a": ChunkDefinition("a", nodes=({"name": "a"},)),
                "b": ChunkDefinition("b", nodes=({"name": "b"},)),
            },
        )
        streamer = module.create_streamer(app, definition)
        streamer.load_chunk("a", timeout=5.0)
        streamer.chunk_state("a")["door_open"] = True
        assert streamer.chunk("a").state["door_open"] is True

        streamer.unload_chunk("a")
        streamer.load_chunk("a", timeout=5.0)
        assert streamer.chunk("a").state["door_open"] is True
        assert streamer.chunk_state("a") is streamer.chunk("a").state

        snapshot = streamer.debug_snapshot()
        assert snapshot["map_id"] == "state-map"
        assert snapshot["active_chunks"] == ["a"]
        assert snapshot["chunks"]["a"]["entities"] == 1

        streamer.clear_state("a")
        assert streamer.chunk("a").state == {}
        streamer.preload(["b"])
        streamer.wait_for_pending(5.0)
        assert streamer.is_loaded("b")
    finally:
        app.shutdown()


def test_chunk_dependencies_load_first_and_unload_with_dependents():
    app = engine.Application(engine.AppConfig(name="map-deps-test", headless=True))
    module = MapModule()
    app.add_module_instance(module)
    app.start()
    try:
        definition = MapDefinition(
            map_id="deps-map",
            chunks={
                "base": ChunkDefinition("base", nodes=({"name": "base"},)),
                "detail": ChunkDefinition(
                    "detail",
                    nodes=({"name": "detail"},),
                    depends_on=("base",),
                ),
            },
        )
        streamer = module.create_streamer(app, definition)
        chunk = streamer.load_chunk("detail", timeout=5.0)
        assert chunk is not None
        assert streamer.is_loaded("detail")
        assert streamer.is_loaded("base")

        streamer.unload_chunk("base")
        assert not streamer.is_loaded("base")
        assert not streamer.is_loaded("detail")
    finally:
        app.shutdown()


def test_map_streamer_loads_activates_and_unloads_chunks():
    app = engine.Application(engine.AppConfig(name="map-test", headless=True))
    module = MapModule()
    app.add_module_instance(module)
    app.start()
    try:
        definition = MapDefinition(
            map_id="demo",
            chunks={
                "a": ChunkDefinition(
                    "a",
                    nodes=(
                        {
                            "name": "root",
                            "position": [1.0, 2.0, 3.0],
                            "children": [
                                {
                                    "name": "child",
                                    "position": [0.0, 1.0, 0.0],
                                    "components": {"marker": 7},
                                }
                            ],
                        },
                    ),
                ),
                "b": ChunkDefinition("b", nodes=({"name": "b_root"},)),
            },
        )

        registry = MapComponentRegistry()
        seen = []
        registry.register(
            "marker",
            lambda app_, entity, value, node: (
                app_.ecs.add_component(entity, _Marker, _Marker(value)),
                seen.append(value),
            ),
        )
        loaded = []
        unloaded = []
        streamer = module.create_streamer(
            app,
            definition,
            component_binder=registry,
            on_chunk_loaded=lambda chunk: loaded.append(chunk.chunk_id),
            on_chunk_unloaded=lambda chunk_id: unloaded.append(chunk_id),
        )
        assert isinstance(streamer, MapStreamer)

        # Async request + main-thread finalization.
        handle = streamer.request_chunk("a")
        assert handle.wait(5.0)
        app.tasks.finalize_main_thread()
        assert streamer.is_loaded("a")
        assert streamer.active_chunks == ("a",)
        assert loaded == ["a"]
        assert seen == [7]
        chunk = streamer.chunk("a")
        assert chunk is not None
        assert len(chunk.entities) == 2
        root, child = chunk.entities
        assert app.ecs.get_transform(root).position[0] == 1.0
        assert app.ecs.get_transform(child).position[1] == 1.0
        assert app.ecs.get_component(child, _Marker) == _Marker(7)

        streamer.unload_chunk("a")
        assert not streamer.is_loaded("a")
        assert streamer.active_chunks == ()
        assert unloaded == ["a"]
        assert not app.ecs.is_alive(root)
        assert not app.ecs.is_alive(child)

        # Synchronous convenience + MapModule API.
        chunk_b = module.load_chunk("demo", "b", timeout=5.0)
        assert chunk_b is not None
        assert streamer.is_loaded("b")
        module.unload_chunk("demo", "b")
        assert not streamer.is_loaded("b")
    finally:
        app.shutdown()
