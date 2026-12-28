"""Headless smoke test for the modular-kit city block demo."""

from core_demo.city_demo import build_city_definition, run


def test_city_kit_contains_required_modular_categories():
    definition = build_city_definition()
    assert definition.kit is not None
    assert definition.map_id == "medieval_quarter"
    names = set(definition.kit.prefab_names())
    # building parts / buildings
    assert "building_part_wall" in names
    assert "building_part_timber" in names
    assert "building_part_window" in names
    assert "building_part_door" in names
    assert "building_part_roof" in names
    assert "house_small" in names
    assert "house_timber" in names
    assert "house_stone" in names
    assert "tavern" in names
    assert "guard_tower" in names
    # street decorations
    assert "torch_post" in names
    assert "well" in names
    assert "barrel" in names
    assert "crate" in names
    assert "market_stall" in names
    assert "banner_pole" in names
    # sign boards
    assert "tavern_sign" in names
    assert "merchant_sign" in names
    assert "road_sign" in names
    assert "quest_board" in names
    # road blocks
    assert "wood_barricade" in names
    assert "spike_barrier" in names
    assert "stone_barricade" in names
    assert "ground_tile" in names

    # Prefab expansion produces concrete scene nodes for a chunk.
    scene = definition.load_chunk_scene("nw")
    assert len(scene.nodes) > 0
    # Ground tile is a large flat cobblestone box.
    assert any(
        node.components.get("shape", {}).get("kind") == "box"
        and node.components.get("shape", {}).get("material") == "cobblestone"
        for node in scene.nodes
    )


def test_city_demo_runs_headless_with_streamed_chunks():
    context = run(headless=True, frames=3, width=320, height=180)
    assert context["gfx"] is not None
    assert context["renderer"] is not None
    assert context["map_streamer"] is not None
    assert context["kit"] is not None
    assert set(context["definition"].chunk_ids()) == {"nw", "ne", "sw", "se"}
