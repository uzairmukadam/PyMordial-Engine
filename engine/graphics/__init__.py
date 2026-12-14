"""Graphics Core (NC-3).

High-level Graphics API plus a backend-neutral GraphicsDevice contract.
Concrete implementations live in the first-party providers package.

Graphics owns GPU resource lifetime. Core Resources owns CPU resource lifetime.
Resources must not import Graphics.
"""

from engine.graphics.device import GraphicsDevice, GraphicsDeviceError
from engine.graphics.graphics import Graphics
from engine.graphics.handles import (
    BufferHandle,
    GraphicsHandle,
    MeshHandle,
    NULL_HANDLE,
    RenderTargetHandle,
    SamplerHandle,
    ShaderHandle,
    TextureHandle,
)
from engine.graphics.types import (
    BlendMode,
    BlendFactor,
    BufferType,
    BufferUsage,
    CullMode,
    DepthCompare,
    GraphicsCapabilities,
    PrimitiveTopology,
    ShaderStage,
    TextureFormat,
    TextureUsage,
    VertexAttribute,
    VertexFormat,
    VertexLayout,
)

__all__ = [
    # device
    "GraphicsDevice",
    "GraphicsDeviceError",
    # high-level
    "Graphics",
    # handles
    "GraphicsHandle",
    "BufferHandle",
    "TextureHandle",
    "SamplerHandle",
    "ShaderHandle",
    "RenderTargetHandle",
    "MeshHandle",
    "NULL_HANDLE",
    # types
    "BufferUsage",
    "BufferType",
    "TextureFormat",
    "TextureUsage",
    "ShaderStage",
    "PrimitiveTopology",
    "CullMode",
    "DepthCompare",
    "BlendMode",
    "BlendFactor",
    "VertexFormat",
    "VertexAttribute",
    "VertexLayout",
    "GraphicsCapabilities",
]
