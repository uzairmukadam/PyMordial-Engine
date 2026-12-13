"""Graphics backend package.

The OpenGL/ModernGL backend is private to this package. Higher layers hold a
GraphicsDevice and never import backend objects directly.
"""

from engine.graphics.backend.opengl import OpenGLBackend

__all__ = ["OpenGLBackend"]
