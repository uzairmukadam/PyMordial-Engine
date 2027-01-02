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
