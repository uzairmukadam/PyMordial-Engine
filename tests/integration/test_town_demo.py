"""Headless smoke test for the non-streamed modular town demo."""

from core_demo.town_demo import build_town_definition, run


def test_town_definition_is_single_chunk_and_expands_prefabs():
    definition = build_town_definition()
    assert definition.map_id == "small_town"
    assert definition.chunk_ids() == ("town",)
    scene = definition.load_chunk_scene("town")
    assert len(scene.nodes) > 100
    # Expected expanded prefab categories are present.
    names = [node.name for node in scene.nodes]
    assert any("well:" in name for name in names)
    assert any("house_timber:" in name for name in names)
    assert any("guard_tower:" in name for name in names)
    assert any("tavern_sign:" in name for name in names)
    assert any("wood_barricade:" in name for name in names)
    assert any("ground_tile:" in name for name in names)


def test_town_demo_runs_headless_loaded_all_at_once():
    context = run(headless=True, frames=3, width=320, height=180)
    assert context["gfx"] is not None
    assert context["renderer"] is not None
    assert context["entities"]
    assert len(context["entities"]) > 100
    assert context["kit"] is not None
    assert context["definition"].chunk_ids() == ("town",)
