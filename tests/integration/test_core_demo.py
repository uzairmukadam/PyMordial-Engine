"""Smoke test for the light core-demo project using all three modules."""

import numpy as np

from core_demo.main import _pyramid_geometry, run


def test_core_demo_runs_headless():
    context = run(headless=True, frames=3, width=320, height=180)
    assert context["gfx"] is not None
    assert context["renderer"] is not None
    assert context["level"] is not None
    assert context["level"].level_id == "arena"
    assert len(context["level"].spawn_points) == 1
    assert context["character"] is not None
    assert context["player"] is not None
    assert context["map_streamer"] is not None


def test_pyramid_faces_wind_outward():
    verts, idx = _pyramid_geometry()
    centroid = verts.mean(axis=0)
    for tri in idx.reshape(-1, 3):
        p0, p1, p2 = verts[tri[0]], verts[tri[1]], verts[tri[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        face_center = (p0 + p1 + p2) / 3.0
        assert float(np.dot(normal, face_center - centroid)) > 0.0
