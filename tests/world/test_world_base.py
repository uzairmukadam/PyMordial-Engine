"""Phase 5 world base tests: hierarchy, scene serialization, spatial index, streaming."""

import time

import pytest

import engine


def test_ecs_transform_hierarchy_and_world_position():
    ecs = engine.World()
    parent = ecs.create_entity()
    child = ecs.create_entity()
    ecs.add_transform(parent)
    ecs.add_transform(child)
    ecs.set_trs(parent, (10.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
    ecs.set_trs(child, (0.0, 5.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
    ecs.set_parent(child, parent)
    assert ecs.get_parent(child) == parent
    assert ecs.children_of(parent) == (child,)
    wx, wy, wz = ecs.world_position(child)
    assert wx == pytest.approx(10.0)
    assert wy == pytest.approx(5.0)
    assert wz == pytest.approx(0.0)

    # Cycle detection.
    with pytest.raises(ValueError):
        ecs.set_parent(parent, child)

    # Destroying the parent detaches the child.
    ecs.destroy_entity(parent)
    assert ecs.get_parent(child) is None


def test_scene_serialization_round_trip_and_instantiate():
    scene = engine.Scene(
        name="level",
        nodes=[
            engine.SceneNode(
                name="root",
                position=(1.0, 2.0, 3.0),
                children=[engine.SceneNode(name="child", position=(0.0, 1.0, 0.0))],
            )
        ],
        spawn_points={"start": engine.SpawnPoint("start", position=(1.0, 2.0, 3.0))},
    )
    data = engine.serialize_scene(scene)
    restored = engine.deserialize_scene(data)
    assert restored.name == "level"
    assert restored.nodes[0].name == "root"
    assert restored.nodes[0].children[0].name == "child"
    assert restored.spawn_points["start"].position == (1.0, 2.0, 3.0)

    ecs = engine.World()
    roots = engine.instantiate_scene(restored, ecs)
    assert len(roots) == 1
    children = ecs.children_of(roots[0])
    assert len(children) == 1


def test_spatial_index_queries():
    index = engine.SpatialIndex(cell_size=4.0)
    index.insert("a", (0.0, 0.0, 0.0, 1.0, 1.0, 1.0))
    index.insert("b", (10.0, 0.0, 0.0, 11.0, 1.0, 1.0))
    assert len(index) == 2
    assert index.query_point((0.5, 0.5, 0.5)) == ["a"]
    assert sorted(index.query_radius((10.5, 0.5, 0.5), 1.0)) == ["b"]
    hits = sorted(index.query_aabb((0.0, 0.0, 0.0), (10.0, 1.0, 1.0)))
    assert hits == ["a", "b"]
    assert index.remove("a") is True
    assert index.contains("a") is False
    assert index.query_point((0.5, 0.5, 0.5)) == []


def test_world_streamer_loads_and_unloads_chunks():
    app = engine.Application(engine.AppConfig(name="stream-test", headless=True))
    app.start()
    try:
        loaded = []
        unloaded = []
        source = engine.StaticChunkSource({"sector_a": {"objects": [1, 2]}})
        streamer = engine.WorldStreamer(
            None,
            source,
            app.tasks,
            on_chunk_loaded=lambda k, d: loaded.append((k, d)),
            on_chunk_unloaded=lambda k: unloaded.append(k),
        )
        streamer.request_chunk("sector_a")
        assert streamer.status_of("sector_a") is engine.ChunkStatus.LOADING

        deadline = time.monotonic() + 2.0
        while not loaded and time.monotonic() < deadline:
            app.step(frame_time=1.0 / 60.0)
            time.sleep(0.001)

        assert loaded == [("sector_a", {"objects": [1, 2]})]
        assert "sector_a" in streamer.active_chunks

        streamer.unload_chunk("sector_a")
        assert streamer.active_chunks == ()
        assert unloaded == ["sector_a"]
    finally:
        app.shutdown()
