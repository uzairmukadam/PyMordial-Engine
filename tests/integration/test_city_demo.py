"""Headless smoke test for the modular-kit city block demo."""

from core_demo.city_demo import build_city_definition, run


def test_city_kit_contains_required_modular_categories():
    definition = build_city_definition()
    assert definition.kit is not None
    names = set(definition.kit.prefab_names())
    # building parts / buildings
    assert "building_part_wall" in names
    assert "building_part_window" in names
    assert "building_part_door" in names
    assert "building_part_roof" in names
    assert "building_small" in names
    assert "building_tall" in names
    assert "building_shop" in names
    # street decorations
    assert "lamp_post" in names
    assert "bench" in names
    assert "planter" in names
    assert "trash_can" in names
    # sign boards
    assert "street_sign" in names
    assert "shop_sign" in names
    # road blocks
    assert "barricade" in names
    assert "traffic_cone" in names
    assert "road_block" in names
    assert "ground_tile" in names

    # Prefab expansion produces concrete scene nodes for a chunk.
    scene = definition.load_chunk_scene("nw")
    assert len(scene.nodes) > 0
    # Ground tile is a large flat box.
    assert any(
        node.components.get("shape", {}).get("kind") == "box"
        and node.components.get("shape", {}).get("material") == "asphalt"
        for node in scene.nodes
    )


def test_city_demo_runs_headless_with_streamed_chunks():
    context = run(headless=True, frames=3, width=320, height=180)
    assert context["gfx"] is not None
    assert context["renderer"] is not None
    assert context["map_streamer"] is not None
    assert context["kit"] is not None
    assert set(context["definition"].chunk_ids()) == {"nw", "ne", "sw", "se"}
