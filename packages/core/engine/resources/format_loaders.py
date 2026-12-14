"""Built-in CPU resource format loaders.

Registers loaders for the CPU mesh and CPU texture binary formats used by
Built-in fixtures. These loaders decode bytes into CPU resource objects and define
no GPU finalization.
"""

from __future__ import annotations

from engine.resources.identity import ResourceKey
from engine.resources.loaders import loader
from engine.resources.mesh_format import deserialize_mesh
from engine.resources.texture_format import deserialize_texture


def mesh_loader(data: bytes, key: ResourceKey):
    return deserialize_mesh(data, key)


def texture_loader(data: bytes, key: ResourceKey):
    return deserialize_texture(data, key)


def register_builtin_loaders(manager) -> None:
    """Register the built-in CPU mesh and texture loaders on a ResourceManager."""
    manager.register_loader("mesh", loader(mesh_loader))
    manager.register_loader("texture", loader(texture_loader))


__all__ = ["mesh_loader", "texture_loader", "register_builtin_loaders"]
