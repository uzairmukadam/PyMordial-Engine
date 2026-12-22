from playability_testbed.wave2_state import build_wave2_state


def test_testbed_wave2_state_builds():
    state = build_wave2_state()
    assert state["clip"].name == "idle"
    assert state["menu"].current.element_id == "test_menu"
    assert state["hud"].snapshot()["level"] == "a"
    snapshot = state["diagnostics"].collect()
    assert snapshot["character"]["grounded"]
    assert snapshot["animation"]["clip"] == "idle"
    assert state["console"].execute("status").text == "playability-testbed-ready"
