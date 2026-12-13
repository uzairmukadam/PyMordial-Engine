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
