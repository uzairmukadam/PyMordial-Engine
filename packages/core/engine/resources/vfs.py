"""Virtual File System for the engine core.

Provides directory mounts resolved through explicit virtual prefixes. The VFS
knows nothing about resource types (meshes, textures, etc.).

All physical resolution flows through explicit mounts. No implicit
current-working-directory searches are performed.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import BinaryIO, Optional

from engine.resources.identity import normalize_virtual_path


class VFSError(Exception):
    """Raised for VFS mount/resolution failures."""


class VFS:
    """Virtual file system coordinating directory mounts.

    Mounts are checked in reverse registration order (most recently mounted
    first), so later mounts override earlier ones for the same virtual prefix.
    """

    __slots__ = ("_mounts",)

    def __init__(self) -> None:
        # list of (virtual_prefix, physical_path), newest-first priority
        self._mounts: list[tuple[str, Path]] = []

    def mount_directory(self, virtual_prefix: str, physical_path: str | Path) -> None:
        """Mount a physical directory at a virtual prefix.

        The virtual prefix is normalized. The physical path is resolved to an
        absolute directory and must exist.
        """
        prefix = normalize_virtual_path(virtual_prefix)
        physical = Path(physical_path).resolve()
        if not physical.is_dir():
            raise VFSError(f"mount path is not a directory: {physical}")
        # Newest mount takes priority: insert at front.
        self._mounts.insert(0, (prefix, physical))

    def unmount_directory(self, virtual_prefix: str) -> bool:
        """Remove the mount for ``virtual_prefix``. Returns True if removed."""
        prefix = normalize_virtual_path(virtual_prefix)
        for i, (p, _) in enumerate(self._mounts):
            if p == prefix:
                self._mounts.pop(i)
                return True
        return False

    def _resolve(self, virtual_path: str) -> Optional[Path]:
        """Resolve a virtual path to a physical file, checking mounts newest-first."""
        norm = normalize_virtual_path(virtual_path)
        for prefix, physical in self._mounts:
            if norm == prefix or norm.startswith(prefix + "/"):
                rel = norm[len(prefix):].lstrip("/") if norm != prefix else ""
                candidate = physical / rel if rel else physical
                if candidate.is_file():
                    return candidate
        return None

    def exists(self, virtual_path: str) -> bool:
        """Return True if the virtual path resolves to a mounted file."""
        return self._resolve(virtual_path) is not None

    def read_bytes(self, virtual_path: str) -> bytes:
        """Read and return the bytes of a mounted virtual file."""
        target = self._resolve(virtual_path)
        if target is None:
            raise FileNotFoundError(f"VFS could not resolve '{virtual_path}' in any mounted directory")
        return target.read_bytes()

    def read_chunks(self, virtual_path: str, chunk_size: int = 65536):
        """Yield file bytes in chunks (streaming reads for large assets)."""
        target = self._resolve(virtual_path)
        if target is None:
            raise FileNotFoundError(f"VFS could not resolve '{virtual_path}' in any mounted directory")
        size = max(1, int(chunk_size))
        with open(target, "rb") as handle:
            while True:
                chunk = handle.read(size)
                if not chunk:
                    break
                yield chunk

    def read_range(self, virtual_path: str, offset: int, length: int) -> bytes:
        """Read a byte range from a mounted virtual file."""
        target = self._resolve(virtual_path)
        if target is None:
            raise FileNotFoundError(f"VFS could not resolve '{virtual_path}' in any mounted directory")
        with open(target, "rb") as handle:
            handle.seek(max(0, int(offset)))
            return handle.read(max(0, int(length)))

    def file_size(self, virtual_path: str) -> int:
        """Return the size in bytes of a mounted virtual file."""
        target = self._resolve(virtual_path)
        if target is None:
            raise FileNotFoundError(f"VFS could not resolve '{virtual_path}' in any mounted directory")
        return target.stat().st_size

    def open_stream(self, virtual_path: str) -> BinaryIO:
        """Return a binary stream for a mounted virtual file."""
        import io

        target = self._resolve(virtual_path)
        if target is None:
            raise FileNotFoundError(f"VFS could not resolve '{virtual_path}' in any mounted directory")
        return io.BytesIO(target.read_bytes())

    def list_files(self, prefix: str = "") -> list[str]:
        """List all files under an optional virtual prefix, sorted."""
        norm_prefix = normalize_virtual_path(prefix) if prefix else ""
        results: set[str] = set()
        for vprefix, physical in self._mounts:
            if not physical.is_dir():
                continue
            for root, _dirs, files in os.walk(physical):
                for name in files:
                    full = Path(root, name)
                    rel = full.relative_to(physical).as_posix()
                    virtual = f"{vprefix}/{rel}" if vprefix else rel
                    if not norm_prefix or virtual.startswith(norm_prefix + "/") or virtual == norm_prefix:
                        results.add(virtual)
        return sorted(results)

    def close(self) -> None:
        """Clear all mounts."""
        self._mounts.clear()


__all__ = ["VFS", "VFSError"]
