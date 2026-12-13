"""CPU -> GPU resource finalization (NC-3).

Bridges NC-2 Resources (CPU) with NC-3 Graphics (GPU) without letting Resources
import Graphics. Application owns both and calls bind_gpu_finalization() to wire
main-thread GPU upload finalizers onto CPU resource loaders.

The GPU handle for a CPU resource is stored in the returned GpuResourceCache,
keyed by ResourceKey.
"""

from __future__ import annotations

from typing import Optional

from engine.graphics.graphics import Graphics
from engine.graphics.handles import MeshHandle, TextureHandle
from engine.resources.identity import ResourceKey
from engine.resources.loaders import loader
from engine.resources.manager import ResourceManager
from engine.resources.mesh_format import deserialize_mesh
from engine.resources.texture_format import deserialize_texture


class GpuResourceCache:
    """Maps CPU resource keys to their GPU handles."""

    __slots__ = ("_meshes", "_textures")

    def __init__(self) -> None:
        self._meshes: dict[ResourceKey, MeshHandle] = {}
        self._textures: dict[ResourceKey, TextureHandle] = {}

    def mesh_handle(self, key: ResourceKey) -> Optional[MeshHandle]:
        return self._meshes.get(key)

    def texture_handle(self, key: ResourceKey) -> Optional[TextureHandle]:
        return self._textures.get(key)

    def set_mesh(self, key: ResourceKey, handle: MeshHandle) -> None:
        self._meshes[key] = handle

    def set_texture(self, key: ResourceKey, handle: TextureHandle) -> None:
        self._textures[key] = handle

    def clear(self) -> None:
        self._meshes.clear()
        self._textures.clear()


def bind_gpu_finalization(
    resource_manager: ResourceManager,
    graphics: Graphics,
) -> GpuResourceCache:
    """Register main-thread GPU upload finalizers for CPU mesh/texture resources.

    When a CPU mesh/texture becomes READY on the main thread, it is uploaded to
    the GPU and the handle cached in the returned GpuResourceCache.

    Resources does not import Graphics; this binding lives in Graphics and is
    wired by Application which owns both.
    """
    cache = GpuResourceCache()

    def mesh_load_bytes(data: bytes, key: ResourceKey):
        return deserialize_mesh(data, key)

    def mesh_finalize(resource, key: ResourceKey) -> None:
        handle = graphics.create_mesh_from_cpu(resource)
        cache.set_mesh(key, handle)

    def texture_load_bytes(data: bytes, key: ResourceKey):
        return deserialize_texture(data, key)

    def texture_finalize(resource, key: ResourceKey) -> None:
        handle = graphics.create_texture_from_cpu(resource)
        cache.set_texture(key, handle)

    resource_manager.register_loader("mesh", loader(mesh_load_bytes, finalize=mesh_finalize))
    resource_manager.register_loader("texture", loader(texture_load_bytes, finalize=texture_finalize))
    return cache


__all__ = ["GpuResourceCache", "bind_gpu_finalization"]
