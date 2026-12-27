"""Opaque Graphics resource handles.

Handles are immutable, cheap to copy, and backend-neutral. They carry a
resource type, a dense index, and a generation so that stale handles cannot
accidentally address a resurrected resource. No backend object is exposed.
"""

from __future__ import annotations


class GraphicsHandle:
    """Base opaque handle for a Graphics resource."""

    __slots__ = ("_kind", "_index", "_generation")

    def __init__(self, kind: str, index: int = -1, generation: int = 0) -> None:
        self._kind = kind
        self._index = index
        self._generation = generation

    @property
    def kind(self) -> str:
        return self._kind

    @property
    def index(self) -> int:
        return self._index

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def is_null(self) -> bool:
        return self.index < 0

    def __eq__(self, other) -> bool:
        if not isinstance(other, GraphicsHandle):
            return NotImplemented
        return (
            self._kind == other._kind
            and self._index == other._index
            and self._generation == other._generation
        )

    def __hash__(self) -> int:
        return hash((self._kind, self._index, self._generation))

    def __repr__(self) -> str:
        return f"{self._kind}Handle(index={self._index}, generation={self._generation})"


class BufferHandle(GraphicsHandle):
    def __init__(self, index: int = -1, generation: int = 0) -> None:
        super().__init__("buffer", index, generation)


class TextureHandle(GraphicsHandle):
    def __init__(self, index: int = -1, generation: int = 0) -> None:
        super().__init__("texture", index, generation)


class SamplerHandle(GraphicsHandle):
    def __init__(self, index: int = -1, generation: int = 0) -> None:
        super().__init__("sampler", index, generation)


class ShaderHandle(GraphicsHandle):
    def __init__(self, index: int = -1, generation: int = 0) -> None:
        super().__init__("shader", index, generation)


class RenderTargetHandle(GraphicsHandle):
    __slots__ = ("_color_texture", "_depth_texture")

    def __init__(
        self,
        index: int = -1,
        generation: int = 0,
        color_texture: "TextureHandle | None" = None,
        depth_texture: "TextureHandle | None" = None,
    ) -> None:
        super().__init__("render_target", index, generation)
        self._color_texture = color_texture
        self._depth_texture = depth_texture

    @property
    def color_texture(self) -> "TextureHandle | None":
        return self._color_texture

    @property
    def depth_texture(self) -> "TextureHandle | None":
        return self._depth_texture


class MeshHandle(GraphicsHandle):
    def __init__(self, index: int = -1, generation: int = 0) -> None:
        super().__init__("mesh", index, generation)


NULL_HANDLE = GraphicsHandle(kind="null", index=-1, generation=0)


__all__ = [
    "GraphicsHandle",
    "BufferHandle",
    "TextureHandle",
    "SamplerHandle",
    "ShaderHandle",
    "RenderTargetHandle",
    "MeshHandle",
    "NULL_HANDLE",
]
