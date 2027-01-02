"""Checks the Mesh2Motion human asset import in the template."""

from pathlib import Path

import numpy as np

from engine.animation import Pose, load_gltf_character

ASSET = (
    Path(__file__).resolve().parents[2]
    / "projects"
    / "game-template"
    / "game_template"
    / "assets"
    / "character.glb"
)


def test_mesh2motion_character_imports_with_matching_bind_pose():
    if not ASSET.exists():
        return
    character = load_gltf_character(ASSET)
    assert len(character.skeleton.bones) > 10
    assert character.mesh is not None
    assert len(character.skeleton.inverse_bind_matrices) == len(
        character.skeleton.bones
    )

    # Rest pose with correctly remapped inverse bind matrices must produce an
    # identity skin palette (otherwise the mesh renders entangled).
    palette = Pose(character.skeleton).skin_palette()
    matrices = palette.reshape(-1, 4, 4)
    identity = np.eye(4, dtype=np.float32)
    max_deviation = float(np.max(np.abs(matrices - identity[None, :, :])))
    assert max_deviation < 1e-3

    # Skin joint indices must reference valid bones.
    joints = character.mesh.skin_indices
    assert joints is not None
    assert int(joints.max()) < len(character.skeleton.bones)


def test_mesh2motion_animation_library_loads_via_meshopt():
    if not ASSET.exists():
        return
    from engine.animation import load_animation_library

    assets = ASSET.parent
    files = {
        "walk": assets / "walk.glb",
        "sprint": assets / "sprint.glb",
        "strafe_left": assets / "strafe-left.glb",
        "strafe_right": assets / "strafe-right.glb",
        "turn_left_90": assets / "turn-left-90.glb",
        "turn_left_180": assets / "turn-left-180.glb",
    }
    files = {k: v for k, v in files.items() if v.exists()}
    if not files:
        return
    character = load_gltf_character(ASSET)
    clips = load_animation_library(character.skeleton, files)
    assert "walk" in clips
    assert clips["walk"].duration > 0.0
    assert len(clips["walk"].channels) > 10
