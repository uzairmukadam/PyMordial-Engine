"""Backend-neutral Graphics concepts.

These enums/types express graphics concepts, not renamed OpenGL calls. The
OpenGL backend translates them to backend-specific values.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class BufferUsage(Enum):
    """Expected CPU/GPU access pattern for a buffer."""

    STATIC = "static"      # set once, used many times
    DYNAMIC = "dynamic"    # updated occasionally
    STREAM = "stream"      # updated every frame


class BufferType(Enum):
    """Semantic buffer type."""

    VERTEX = "vertex"
    INDEX = "index"
    UNIFORM = "uniform"
    STORAGE = "storage"


class TextureFormat(Enum):
    """Backend-neutral texture pixel formats."""

    R8_UNORM = "r8_unorm"
    RG8_UNORM = "rg8_unorm"
    RGB8_UNORM = "rgb8_unorm"
    RGBA8_UNORM = "rgba8_unorm"
    R32_FLOAT = "r32_float"
    RG32_FLOAT = "rg32_float"
    RGB32_FLOAT = "rgb32_float"
    RGBA32_FLOAT = "rgba32_float"
    DEPTH24_PLUS = "depth24_plus"
    DEPTH32_FLOAT = "depth32_float"


class TextureUsage(Enum):
    """Expected texture usage."""

    SAMPLED = "sampled"
    RENDER_TARGET = "render_target"
    STORAGE = "storage"


class TextureType(Enum):
    """Texture dimensionality."""

    TEXTURE_2D = "texture_2d"
    TEXTURE_3D = "texture_3d"


class ShaderStage(Enum):
    """Shader pipeline stage."""

    VERTEX = "vertex"
    FRAGMENT = "fragment"
    COMPUTE = "compute"
    TESSELLATION_CONTROL = "tessellation_control"
    TESSELLATION_EVALUATION = "tessellation_evaluation"


class PrimitiveTopology(Enum):
    """Primitive assembly topology."""

    TRIANGLES = "triangles"
    PATCHES = "patches"
    LINES = "lines"
    POINTS = "points"


class CullMode(Enum):
    """Face culling mode."""

    NONE = "none"
    FRONT = "front"
    BACK = "back"


class DepthCompare(Enum):
    """Depth comparison function."""

    NEVER = "never"
    LESS = "less"
    EQUAL = "equal"
    LESS_EQUAL = "less_equal"
    GREATER = "greater"
    NOT_EQUAL = "not_equal"
    GREATER_EQUAL = "greater_equal"
    ALWAYS = "always"


class BlendFactor(Enum):
    """Blend factor."""

    ZERO = "zero"
    ONE = "one"
    SRC_ALPHA = "src_alpha"
    ONE_MINUS_SRC_ALPHA = "one_minus_src_alpha"
    DST_ALPHA = "dst_alpha"
    ONE_MINUS_DST_ALPHA = "one_minus_dst_alpha"


class BlendMode(Enum):
    """Blend equation mode."""

    ADD = "add"
    SUBTRACT = "subtract"
    REVERSE_SUBTRACT = "reverse_subtract"


class PolygonMode(Enum):
    """Rasterization polygon mode."""

    FILL = "fill"
    LINE = "line"
    POINT = "point"


class CompareMode(Enum):
    """Depth/stencil comparison mode."""

    NEVER = "never"
    LESS = "less"
    EQUAL = "equal"
    LESS_EQUAL = "less_equal"
    GREATER = "greater"
    NOT_EQUAL = "not_equal"
    GREATER_EQUAL = "greater_equal"
    ALWAYS = "always"


class StencilAction(Enum):
    """Stencil operation."""

    KEEP = "keep"
    ZERO = "zero"
    REPLACE = "replace"
    INCREMENT = "increment"
    DECREMENT = "decrement"
    INVERT = "invert"


class VertexFormat(Enum):
    """Vertex attribute component format."""

    FLOAT = "float"
    FLOAT2 = "float2"
    FLOAT3 = "float3"
    FLOAT4 = "float4"
    UINT = "uint"
    UINT2 = "uint2"
    UINT3 = "uint3"
    UINT4 = "uint4"


@dataclass(frozen=True, slots=True)
class VertexAttribute:
    """A single vertex attribute description."""

    name: str
    format: VertexFormat
    slot: int = 0
    offset: int = 0


@dataclass(frozen=True, slots=True)
class VertexLayout:
    """Complete vertex layout description."""

    attributes: tuple[VertexAttribute, ...]
    stride: int = 0

    @property
    def attribute_count(self) -> int:
        return len(self.attributes)


@dataclass(frozen=True, slots=True)
class GraphicsCapabilities:
    """Read-only graphics backend capabilities."""

    backend: str
    compute: bool
    instancing: bool
    indirect_draw: bool
    max_texture_size: int
    headless: bool
    compute_shader: bool = False
    storage_texture: bool = False
    mipmapped_texture: bool = False
    memory_barrier: bool = False
    tessellation: bool = False
    texture_3d: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "backend", str(self.backend))


__all__ = [
    "BufferUsage",
    "BufferType",
    "TextureFormat",
    "TextureUsage",
    "ShaderStage",
    "PrimitiveTopology",
    "CullMode",
    "DepthCompare",
    "BlendFactor",
    "BlendMode",
    "VertexFormat",
    "VertexAttribute",
    "VertexLayout",
    "GraphicsCapabilities",
]

