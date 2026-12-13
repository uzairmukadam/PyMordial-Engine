"""Render targets (NC-3).

Backend-neutral render targets with color and optional depth attachments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from engine.graphics.device import GraphicsDevice
from engine.graphics.handles import RenderTargetHandle
from engine.graphics.types import TextureFormat


@dataclass(slots=True)
class RenderTarget:
    """A render target description."""

    width: int
    height: int
    color_format: TextureFormat = TextureFormat.RGBA8_UNORM
    depth_format: Optional[TextureFormat] = None

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("render target dimensions must be positive")


class RenderTargetManager:
    """Creates and tracks render targets through a GraphicsDevice."""

    def __init__(self, device: GraphicsDevice) -> None:
        self._device = device
        self._targets: dict[RenderTargetHandle, RenderTarget] = {}

    def create(
        self,
        width: int,
        height: int,
        color_format: TextureFormat = TextureFormat.RGBA8_UNORM,
        depth_format: Optional[TextureFormat] = None,
    ) -> RenderTargetHandle:
        handle = self._device.create_render_target(width, height, color_format, depth_format)
        self._targets[handle] = RenderTarget(
            width=width, height=height, color_format=color_format, depth_format=depth_format
        )
        return handle

    def resize(self, handle: RenderTargetHandle, width: int, height: int) -> None:
        if width <= 0 or height <= 0:
            return
        target = self._targets.get(handle)
        if target is None:
            return
        self._device.resize_render_target(handle, width, height)
        target.width = width
        target.height = height

    def destroy(self, handle: RenderTargetHandle) -> None:
        self._device.destroy_render_target(handle)
        self._targets.pop(handle, None)

    def get(self, handle: RenderTargetHandle) -> Optional[RenderTarget]:
        return self._targets.get(handle)


__all__ = ["RenderTarget", "RenderTargetManager"]
