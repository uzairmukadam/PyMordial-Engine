"""Built-in CPU resource format loaders.

Registers loaders for the Core CPU mesh/texture fixture formats plus real asset
importers (glTF/GLB meshes, PNG/KTX textures, WAV/OGG audio, scenes).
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


def _gltf_loader(data: bytes, key: ResourceKey):
    from engine.resources.gltf import load_gltf

    return load_gltf(data, key)


def _png_loader(data: bytes, key: ResourceKey):
    from engine.resources.png import decode_png

    return decode_png(data, key)


def _ktx_loader(data: bytes, key: ResourceKey):
    from engine.resources.ktx import decode_ktx

    return decode_ktx(data, key)


def _audio_loader(data: bytes, key: ResourceKey):
    from engine.resources.audio_format import load_audio

    return load_audio(data, key)


def _scene_loader(data: bytes, key: ResourceKey):
    from engine.world.scene import deserialize_scene

    return deserialize_scene(data)


def register_builtin_loaders(manager) -> None:
    """Register the built-in loaders on a ResourceManager."""
    # Legacy fixture formats (still used by Core contract tests).
    manager.register_loader("mesh", loader(mesh_loader))
    manager.register_loader("texture", loader(texture_loader))
    # Real asset importers.
    manager.register_loader("gltf", loader(_gltf_loader))
    manager.register_loader("glb", loader(_gltf_loader))
    manager.register_loader("png", loader(_png_loader))
    manager.register_loader("ktx", loader(_ktx_loader))
    manager.register_loader("audio", loader(_audio_loader))
    manager.register_loader("wav", loader(_audio_loader))
    manager.register_loader("ogg", loader(_audio_loader))
    manager.register_loader("scene", loader(_scene_loader))


__all__ = ["mesh_loader", "texture_loader", "register_builtin_loaders"]
