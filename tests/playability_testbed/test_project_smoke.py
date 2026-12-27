from pathlib import Path

from playability_testbed import build_level_a, build_level_b
from playability_testbed.game import PlayabilityTestbed, make_actions


def test_project_imports_and_action_configuration_build():
    actions = make_actions()
    assert actions.axis2d("move") == (0.0, 0.0)
    assert "move" in actions.binding_information
    assert "jump" in actions.binding_information
    assert "camera" in actions.binding_information


def test_level_layout_definitions():
    layout_a = build_level_a()
    layout_b = build_level_b()
    assert layout_a.level.level_id == "a"
    assert layout_b.level.level_id == "b"
    assert "start" in layout_a.level.spawn_points
    assert "checkpoint_01" in layout_a.level.spawn_points
    assert "start" in layout_b.level.spawn_points
    names = {block.name for block in layout_a.blocks}
    assert "flat_ground" in names
    assert "head_on_wall" in names
    assert "shallow_ramp" in names
    assert "medium_ramp" in names
    assert "raised_platform" in names
    assert "narrow_walkway" in names
    assert "camera_obstruction" in names


def test_testbed_construction_and_transition_wiring():
    testbed = PlayabilityTestbed()
    assert testbed.motor is None
    assert testbed.level_manager.current is None
    assert testbed.layout_a.level.level_id == "a"
    assert testbed.layout_b.level.level_id == "b"
    assert testbed.camera_rig.target_entity is None


def test_project_does_not_import_provider_implementations():
    project_root = Path(__file__).resolve().parents[2] / "projects" / "playability-testbed"
    forbidden = (
        "rapier",
        "pygame",
        "moderngl",
        "pymordial_physics_rapier",
        "pymordial_input_pygame",
        "pymordial_graphics_opengl",
    )
    for path in project_root.rglob("*.py"):
        source = path.read_text(encoding="utf-8").lower()
        for dependency in forbidden:
            assert dependency not in source, f"{path} imports provider implementation '{dependency}'"
