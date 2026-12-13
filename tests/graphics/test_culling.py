"""Frustum culling tests.

The culler uses Reversed-Z GL_ZERO_TO_ONE convention: near plane maps to
z_ndc=1, far plane to z_ndc=0. Camera looks down -Z.
"""

import numpy as np
import engine


def _reversed_z_ortho_vp(left=-10, right=10, bottom=-10, top=10, near=1.0, far=100.0):
    """Reversed-Z orthographic VP: z_ndc = (far - z) / (far - near)."""
    rl = right - left
    tb = top - bottom
    fn = far - near
    proj = np.array(
        [
            [2.0 / rl, 0, 0, -(right + left) / rl],
            [0, 2.0 / tb, 0, -(top + bottom) / tb],
            [0, 0, -1.0 / fn, far / fn],
            [0, 0, 0, 1.0],
        ],
        dtype=np.float32,
    )
    view = np.eye(4, dtype=np.float32)
    return proj @ view


def test_culling_inside_outside():
    culler = engine.FrustumCuller()
    vp = _reversed_z_ortho_vp()
    culler.extract_planes(vp)
    # AABB between near and far (inside): z=50
    inside = np.array([[0, 0, 50, 0.5, 0.5, 0.5]], dtype=np.float32)
    mask = culler.cull_aabbs(inside, 1)
    assert bool(mask[0]) is True
    # AABB closer than near (outside): z=-5
    outside_near = np.array([[0, 0, -5, 0.5, 0.5, 0.5]], dtype=np.float32)
    mask = culler.cull_aabbs(outside_near, 1)
    assert bool(mask[0]) is False
    # AABB farther than far (outside): z=150
    outside_far = np.array([[0, 0, 150, 0.5, 0.5, 0.5]], dtype=np.float32)
    mask = culler.cull_aabbs(outside_far, 1)
    assert bool(mask[0]) is False


def test_culling_stats():
    culler = engine.FrustumCuller()
    vp = _reversed_z_ortho_vp()
    culler.extract_planes(vp)
    aabbs = np.array(
        [
            [0, 0, 50, 0.5, 0.5, 0.5],   # inside
            [20, 20, 10, 0.5, 0.5, 0.5],  # outside (x and y too far)
        ],
        dtype=np.float32,
    )
    mask = culler.cull_aabbs(aabbs, 2)
    assert culler.stats_visible == 1
    assert culler.stats_culled == 1
