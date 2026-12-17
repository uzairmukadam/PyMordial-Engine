"""Camera matrix tests."""

import numpy as np
import engine


def test_perspective_matrix():
    cam = engine.PerspectiveCamera(fov_y=60, near=0.1, far=100, aspect=16/9)
    m = cam.projection_matrix()
    assert m.shape == (4, 4)
    assert m.dtype == np.float32


def test_orthographic_matrix():
    cam = engine.OrthographicCamera(left=-1, right=1, bottom=-1, top=1, near=-1, far=1)
    m = cam.projection_matrix()
    assert m.shape == (4, 4)
    assert m.dtype == np.float32


def test_view_projection():
    cam = engine.PerspectiveCamera()
    vp = cam.view_projection_matrix()
    assert vp.shape == (4, 4)


def test_perspective_projects_target_into_ndc():
    cam = engine.PerspectiveCamera(
        fov_y=60.0,
        near=0.1,
        far=100.0,
        aspect=16.0 / 9.0,
        position=np.array([0.0, 2.0, 10.0], dtype=np.float32),
        target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
    )
    vp = cam.view_projection_matrix()
    clip = vp @ np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    assert clip[3] > 0.0
    ndc = clip[:3] / clip[3]
    assert np.allclose(ndc[:2], [0.0, 0.0], atol=1e-5)
    assert -1.0 < ndc[2] < 1.0


def test_orthographic_projects_target_into_ndc():
    cam = engine.OrthographicCamera(
        left=-10.0,
        right=10.0,
        bottom=-10.0,
        top=10.0,
        near=0.1,
        far=100.0,
        position=np.array([0.0, 0.0, 10.0], dtype=np.float32),
        target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
    )
    vp = cam.view_projection_matrix()
    clip = vp @ np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    ndc = clip[:3] / clip[3]
    assert np.allclose(ndc[:2], [0.0, 0.0], atol=1e-5)
    assert -1.0 < ndc[2] < 1.0
