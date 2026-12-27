from playability_testbed.playability_state import build_playability_state


def test_playability_state_builds():
    state = build_playability_state()
    assert state["clip"].name == "idle"
    assert state["menu"].current.element_id == "test_menu"
    assert state["hud"].snapshot()["level"] == "a"
    snapshot = state["diagnostics"].collect()
    assert snapshot["character"]["grounded"]
    assert snapshot["animation"]["clip"] == "idle"
    assert state["console"].execute("status").text == "playability-testbed-ready"
