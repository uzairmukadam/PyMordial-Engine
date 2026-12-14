"""Default 2D renderer (NC-3).

First-class 2D: orthographic camera, textured/colored quads, lines, layering,
alpha blending, and mandatory sprite batching.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from engine.graphics.cameras import OrthographicCamera
from engine.graphics.device import GraphicsDevice
from engine.graphics.handles import NULL_HANDLE, BufferHandle, MeshHandle, ShaderHandle, TextureHandle
from engine.graphics.types import (
    BufferType,
    BufferUsage,
    PrimitiveTopology,
    ShaderStage,
    VertexAttribute,
    VertexFormat,
    VertexLayout,
)


@dataclass(slots=True)
class SpriteItem:
    """A single 2D sprite submission."""

    texture: TextureHandle = NULL_HANDLE
    # rect in world space: [x, y, w, h]
    rect: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    # uv rect: [u, v, w, h] in [0,1]
    uv_rect: np.ndarray = field(default_factory=lambda: np.array([0, 0, 1, 1], dtype=np.float32))
    color: np.ndarray = field(default_factory=lambda: np.array([1, 1, 1, 1], dtype=np.float32))
    rotation: float = 0.0
    layer: int = 0


# Sprite vertex layout: position(2) + uv0(2) + color(4) = 32 bytes per vertex
_SPRITE_LAYOUT = VertexLayout(
    attributes=(
        VertexAttribute("position", VertexFormat.FLOAT2, 0, 0),
        VertexAttribute("uv0", VertexFormat.FLOAT2, 1, 8),
        VertexAttribute("color", VertexFormat.FLOAT4, 2, 16),
    ),
    stride=32,
)

# Unit quad in [-1, 1] screen space, CCW
_SPRITE_QUAD = np.array(
    [
        -1.0, -1.0, 0.0, 0.0, 1.0, 1.0, 1.0,
         1.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0,
         1.0,  1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        -1.0,  1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
    ],
    dtype=np.float32,
)

_SPRITE_INDICES = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)

_SPRITE_VS = (
    "#version 450\n"
    "in vec2 position;\n"
    "in vec2 uv0;\n"
    "in vec4 color;\n"
    "in vec4 instance_rect;\n"
    "in vec4 instance_uv;\n"
    "in vec4 instance_color;\n"
    "uniform mat4 mvp;\n"
    "out vec4 v_color;\n"
    "out vec2 v_uv;\n"
    "void main(){\n"
    "  vec2 p = position * instance_rect.zw + instance_rect.xy;\n"
    "  gl_Position = mvp * vec4(p, 0.0, 1.0);\n"
    "  v_uv = uv0 * instance_uv.zw + instance_uv.xy;\n"
    "  v_color = color * instance_color;\n"
    "}\n"
)

_SPRITE_FS = (
    "#version 450\n"
    "uniform sampler2D tex;\n"
    "in vec4 v_color;\n"
    "in vec2 v_uv;\n"
    "out vec4 fragColor;\n"
    "void main(){\n"
    "  vec4 t = texture(tex, v_uv);\n"
    "  fragColor = t * v_color;\n"
    "}\n"
)


class ForwardRenderer2D:
    """Batched 2D renderer.

    Compatible sprites (same texture + layer) are batched into a single
    instanced quad draw.
    """

    def __init__(self, device: GraphicsDevice) -> None:
        self._device = device
        self._sprites: list[SpriteItem] = []
        self._camera: Optional[OrthographicCamera] = None

        # Internal unit-quad mesh for sprite instancing.
        self._quad_mesh: MeshHandle = device.create_mesh(
            vertex_layout=_SPRITE_LAYOUT,
            vertex_count=4,
            index_count=6,
            topology=PrimitiveTopology.TRIANGLES,
        )
        device.update_mesh_vertices(self._quad_mesh, _SPRITE_QUAD.tobytes())
        device.update_mesh_indices(self._quad_mesh, _SPRITE_INDICES.tobytes())

        # Internal sprite shader program.
        vs = device.create_shader(ShaderStage.VERTEX, _SPRITE_VS, name="sprite_vs")
        fs = device.create_shader(ShaderStage.FRAGMENT, _SPRITE_FS, name="sprite_fs")
        self._sprite_program: ShaderHandle = device.create_program(
            {ShaderStage.VERTEX: vs, ShaderStage.FRAGMENT: fs}, name="sprite_program"
        )
        device.destroy_shader(vs)
        device.destroy_shader(fs)

        # Per-instance buffer (rect/uv/color = 12 floats per sprite).
        self._instance_buffer: Optional[BufferHandle] = None
        self._instance_capacity = 0

    def set_camera(self, camera: OrthographicCamera) -> None:
        self._camera = camera

    def submit_sprite(
        self,
        texture: TextureHandle = NULL_HANDLE,
        *,
        rect=None,
        uv_rect=None,
        color=None,
        rotation: float = 0.0,
        layer: int = 0,
    ) -> None:
        if rect is None:
            rect = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
        if uv_rect is None:
            uv_rect = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
        if color is None:
            color = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self._sprites.append(
            SpriteItem(
                texture=texture,
                rect=np.asarray(rect, dtype=np.float32),
                uv_rect=np.asarray(uv_rect, dtype=np.float32),
                color=np.asarray(color, dtype=np.float32),
                rotation=rotation,
                layer=layer,
            )
        )

    def clear(self) -> None:
        self._sprites.clear()

    def render(self) -> dict[str, int]:
        """Render all queued sprites. Returns metrics."""
        metrics = {"submitted": len(self._sprites), "draw_calls": 0, "sprites": 0}

        # Group by (texture, layer) for batching.
        groups: dict[tuple, list[SpriteItem]] = {}
        for sprite in self._sprites:
            key = (sprite.texture, sprite.layer)
            groups.setdefault(key, []).append(sprite)

        for (texture, layer), group in groups.items():
            # Build instance data: rect(4) + uv(4) + color(4) = 12 floats per sprite
            instance_data = []
            for sprite in group:
                instance_data.append(
                    np.concatenate([sprite.rect, sprite.uv_rect, sprite.color])
                )
            data = np.asarray(instance_data, dtype=np.float32).reshape(-1, 12)

            # Issue one instanced draw per group.
            self._draw_sprite_batch(texture, data)
            metrics["draw_calls"] += 1
            metrics["sprites"] += len(group)

        self._sprites.clear()
        return metrics

    def _draw_sprite_batch(self, texture: TextureHandle, instance_data: np.ndarray) -> None:
        count = instance_data.shape[0]
        # Grow instance buffer if needed.
        if self._instance_buffer is None or self._instance_capacity < count:
            if self._instance_buffer is not None:
                self._device.destroy_buffer(self._instance_buffer)
            self._instance_buffer = self._device.create_buffer(
                BufferType.VERTEX,
                BufferUsage.DYNAMIC,
                count * instance_data.nbytes,
                data=instance_data.tobytes(),
            )
            self._instance_capacity = count
        else:
            self._device.update_buffer(
                self._instance_buffer, instance_data.tobytes()
            )

        self._device.bind_texture(texture, unit=0)
        if self._camera is not None:
            vp = self._camera.view_projection_matrix()
            self._device.set_uniform(self._sprite_program, "mvp", vp.astype(np.float32).tobytes())

        self._device.draw_instanced(
            mesh=self._quad_mesh,
            program=self._sprite_program,
            instance_buffer=self._instance_buffer,
            instance_count=count,
            vertex_count=4,
            index_count=6,
        )


__all__ = ["ForwardRenderer2D", "SpriteItem"]
