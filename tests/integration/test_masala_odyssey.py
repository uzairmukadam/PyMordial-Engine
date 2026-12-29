"""Headless smoke and contract tests for the Masala Odyssey Phase 0 slice."""

from masala_odyssey.chapters import CHAPTER_BY_ID, CHAPTERS
from masala_odyssey.interactions import Interaction, InteractionManager
from masala_odyssey.state import WorldState
from masala_odyssey.triggers import AreaTrigger
from masala_odyssey.game import build_village_game, run
from masala_odyssey.launcher import MasalaOdyssey
from masala_odyssey.zones import build_village_definition


def test_village_definition_has_kit_and_streamed_chunks():
    definition = build_village_definition()
    assert definition.map_id == "saanjh_village"
    assert set(definition.chunk_ids()) == {"nw", "ne", "sw", "se"}
    names = set(definition.kit.prefab_names())
    assert {
        "ground_tile",
        "house_saffron",
        "house_teal",
        "house_magenta",
        "well",
        "festive_arch",
        "tree",
        "lantern_post",
    } <= names

    scene = definition.load_chunk_scene("sw")
    assert len(scene.nodes) > 0
    assert any(
        node.components.get("shape", {}).get("kind") == "box"
        and node.components.get("shape", {}).get("material") == "earth"
        for node in scene.nodes
    )


def test_chapter_metadata_lists_village_first():
    assert CHAPTERS[0].chapter_id == "village"
    assert CHAPTER_BY_ID["village"].available is True
    assert CHAPTER_BY_ID["bazaar"].available is False


def test_world_state_tracks_reels_and_completion():
    state = WorldState()
    assert state.collect_reel("reel_a") is True
    assert state.collect_reel("reel_a") is False
    assert state.reel_count == 1
    state.complete_chapter("village")
    assert state.is_chapter_complete("village")
    state.reset_chapter("village")
    assert not state.is_chapter_complete("village")


def test_interaction_manager_prompts_and_activates():
    fired = {"count": 0}
    manager = InteractionManager()
    manager.add(
        Interaction(
            "reel",
            AreaTrigger("reel", (0.0, 0.0, 0.0), radius=2.0),
            "Collect",
            lambda: fired.__setitem__("count", fired["count"] + 1),
        )
    )

    class _Actions:
        def pressed(self, _name):
            return True

    assert manager.nearest((10.0, 0.0, 0.0)) is None
    assert manager.nearest((0.5, 0.0, 0.0)) is not None
    result = manager.update((0.5, 0.0, 0.0), _Actions())
    assert result is not None
    assert fired["count"] == 1


def test_village_demo_runs_headless():
    context = run(headless=True, frames=3, width=320, height=180)
    assert context["gfx"] is not None
    assert context["renderer"] is not None
    assert context["map_streamer"] is not None
    assert context["kit"] is not None
    assert context["player"] is not None
    assert context["gameplay"] is not None
    assert context["state"].current_chapter == "village"
    assert set(context["definition"].chunk_ids()) == {"nw", "ne", "sw", "se"}


def test_village_streams_initial_chunks_around_player():
    app, context = build_village_game(headless=True, width=320, height=180)
    try:
        for _ in range(3):
            app.step(frame_time=1.0 / 60.0)
        # The initial streaming window loads the two southern chunks at spawn.
        assert len(context["map_streamer"].active_chunks) >= 2
    finally:
        app.shutdown()


def test_shell_reuses_single_application_across_menu_and_village():
    game = MasalaOdyssey(headless=True, width=320, height=180)
    app = game.app
    app.start()
    try:
        app.step(frame_time=1.0 / 60.0)
        game.start_village()
        assert game.session is not None
        first_session = game.session
        for _ in range(3):
            app.step(frame_time=1.0 / 60.0)
        assert len(first_session.streamer.active_chunks) >= 2

        game.return_to_menu()
        assert game.session is None
        app.step(frame_time=1.0 / 60.0)
        # Same Application/module host/graphics survive the state transition.
        assert game.app is app
        assert game.app.graphics is game.gfx

        game.start_village()
        assert game.session is not None
        assert game.session is not first_session
        app.step(frame_time=1.0 / 60.0)
    finally:
        app.shutdown()
