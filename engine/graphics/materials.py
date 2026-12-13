"""Core Material and render state (NC-3).

A Material owns shader/program selection, scalar/vector parameters, texture
bindings, and render state. It contains no feature booleans like is_water or
use_ssrt; advanced Modules create their own conventions using this mechanism.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from engine.graphics.device import GraphicsDevice
from engine.graphics.handles import NULL_HANDLE, ShaderHandle, TextureHandle
from engine.graphics.types import BlendMode, CullMode, DepthCompare, PrimitiveTopology


@dataclass(slots=True)
class Material:
    """Core material description.

    Attributes:
        program: linked shader program handle (NULL_HANDLE if unlit/custom).
        topology: primitive topology.
        cull_mode: face culling.
        depth_compare: depth comparison.
        depth_write: whether depth writes are enabled.
        blend_mode: blending equation.
        blend_src / blend_dst: blend factors.
        parameters: named scalar/vector parameters.
        textures: named texture bindings.
    """

    program: ShaderHandle = NULL_HANDLE
    topology: PrimitiveTopology = PrimitiveTopology.TRIANGLES
    cull_mode: CullMode = CullMode.BACK
    depth_compare: DepthCompare = DepthCompare.LESS
    depth_write: bool = True
    blend_mode: BlendMode = BlendMode.ADD
    blend_src: str = "src_alpha"
    blend_dst: str = "one_minus_src_alpha"
    parameters: dict[str, object] = field(default_factory=dict)
    textures: dict[str, TextureHandle] = field(default_factory=dict)

    def with_parameter(self, name: str, value: object) -> "Material":
        self.parameters[name] = value
        return self

    def with_texture(self, name: str, handle: TextureHandle) -> "Material":
        self.textures[name] = handle
        return self


@dataclass(slots=True)
class RenderState:
    """Resolved render state applied by the renderer before a draw."""

    program: ShaderHandle
    topology: PrimitiveTopology
    cull_mode: CullMode
    depth_compare: DepthCompare
    depth_write: bool
    blend_mode: BlendMode
    blend_src: str
    blend_dst: str


def default_unlit_material() -> Material:
    """A minimal unlit material (program assigned by the renderer)."""
    return Material(
        program=NULL_HANDLE,
        topology=PrimitiveTopology.TRIANGLES,
        cull_mode=CullMode.BACK,
        depth_compare=DepthCompare.LESS,
        depth_write=True,
        blend_mode=BlendMode.ADD,
        blend_src="src_alpha",
        blend_dst="one_minus_src_alpha",
    )


def default_lit_material() -> Material:
    """A minimal basic-lit material (program assigned by the renderer)."""
    return Material(
        program=NULL_HANDLE,
        topology=PrimitiveTopology.TRIANGLES,
        cull_mode=CullMode.BACK,
        depth_compare=DepthCompare.LESS,
        depth_write=True,
        blend_mode=BlendMode.ADD,
        blend_src="one",
        blend_dst="zero",
    )


__all__ = [
    "Material",
    "RenderState",
    "default_unlit_material",
    "default_lit_material",
]
