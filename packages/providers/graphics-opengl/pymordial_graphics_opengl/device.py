"""Compatibility shim: the OpenGL backend now lives in Core.

Prefer ``engine.graphics.opengl.OpenGLBackend``. This module is retained while
the legacy provider package is folded into Core.
"""

from engine.graphics.opengl.device import OpenGLBackend

__all__ = ["OpenGLBackend"]
