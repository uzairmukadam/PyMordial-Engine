"""Graphics CPU->GPU loaders (NC-3).

Loaders that deserialize NC-2 CPU resources from bytes and define main-thread
GPU upload finalizers. Registered on the ResourceManager by Application so that
CPU resources become GPU-resident on the main thread.
"""

from __future__ import annotations

from typing import Optional

from engine.graphics.graphics import Graphics
from engine.graphics.handles import MeshHandle, NULL_HANDLE, TextureHandle
from engine.resources.identity import ResourceKey
from engine.resources.loaders import loader
from engine.resources.mesh_format import deserialize_mesh
from engine.resources.texture_format import deserialize_texture


def mesh_loader(graphics: Graphics):
    """Loader that decodes a CpuMesh from bytes and uploads it to GPU on finalize."""

    def load_bytes(data: bytes, key: ResourceKey):
        return deserialize_mesh(data, key)

    def finalize(resource, key: ResourceKey) -> None:
        handle = graphics.create_mesh_from_cpu(resource)
        return handle

    return loader(load_bytes, finalize=finalize)


def texture_loader(graphics: Graphics):
    """Loader that decodes a CpuTexture from bytes and uploads it to GPU on finalize."""

    def load_bytes(data: bytes, key: ResourceKey):
        return deserialize_texture(data, key)

    def finalize(resource, key: ResourceKey) -> None:
        handle = graphics.create_texture_from_cpu(resource)
        return handle

    return loader(load_bytes, finalize=finalize)


__all__ = ["mesh_loader", "texture_loader"]
