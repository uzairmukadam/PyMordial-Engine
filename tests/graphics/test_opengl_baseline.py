"""OpenGL 4.3 baseline enforcement for windowed contexts."""

import pytest

from engine.graphics.device import GraphicsDeviceError
from engine.graphics.opengl import OpenGLBackend


def test_windowed_context_requests_opengl_43(monkeypatch):
    calls = []

    def fake_create(*args, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("no gl context")

    monkeypatch.setattr("moderngl.create_context", fake_create)

    with pytest.raises(GraphicsDeviceError, match="4.3"):
        OpenGLBackend(headless=False)

    assert calls, "create_context was not called"
    assert calls[0].get("require") == 430
