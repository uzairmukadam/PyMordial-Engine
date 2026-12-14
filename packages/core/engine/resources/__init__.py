"""CPU-side resource management for the engine core.

Resources owns CPU resource lifetime. Future Graphics owns GPU objects.
Resource identity is separate from residency.
"""

from engine.resources.handles import ResourceHandle
from engine.resources.identity import ResourceKey, normalize_virtual_path, validate_resource_type
from engine.resources.manager import ResourceManager
from engine.resources.mesh import CpuMesh, MeshBounds, compute_bounds
from engine.resources.states import ResourceState
from engine.resources.texture import CpuTexture, MipLevel
from engine.resources.vfs import VFS, VFSError

__all__ = [
    # identity
    "ResourceKey",
    "normalize_virtual_path",
    "validate_resource_type",
    # states
    "ResourceState",
    # handle
    "ResourceHandle",
    # manager
    "ResourceManager",
    # VFS
    "VFS",
    "VFSError",
    # CPU formats
    "CpuMesh",
    "MeshBounds",
    "compute_bounds",
    "CpuTexture",
    "MipLevel",
]
