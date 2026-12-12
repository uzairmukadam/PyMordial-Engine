"""Packed-resource (.pak) reader for the engine core.

A .pak is a contiguous archive with a directory table at the end. Supports
uncompressed and zstandard-compressed entries. Reading only; no writing or
cooking tools in NC-2.

Format (little-endian):
  Header: 4s magic "PMPK" + I version + I entry_count + Q table_offset + I flags
  Entry:  Q path_hash + Q offset + Q compressed_size + Q uncompressed_size
          + H compression + H path_len + path_bytes
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Optional

import zstandard

from engine.resources.identity import normalize_virtual_path

PAK_MAGIC = b"PMPK"
PAK_VERSION = 1
PAK_HEADER_SIZE = 24

COMPRESSION_NONE = 0
COMPRESSION_ZSTD = 1


class PakError(Exception):
    """Raised for malformed or unreadable .pak archives."""


@dataclass(frozen=True, slots=True)
class PakEntry:
    """Metadata for a single entry inside a .pak archive."""

    vpath: str
    offset: int
    compressed_size: int
    uncompressed_size: int
    compression: int


class PakReader:
    """Random-access reader for a .pak archive."""

    __slots__ = ("filepath", "_file", "_mmap", "_entries", "_decompressor")

    def __init__(self, filepath: str | Path) -> None:
        self.filepath = Path(filepath)
        if not self.filepath.exists():
            raise PakError(f".pak file not found: {self.filepath}")

        self._file: BinaryIO = open(self.filepath, "rb")
        file_size = os.path.getsize(self.filepath)
        if file_size < PAK_HEADER_SIZE:
            self._file.close()
            raise PakError(
                f"Corrupt .pak: file size ({file_size}) smaller than header ({PAK_HEADER_SIZE})"
            )

        self._mmap = None
        try:
            self._mmap = self._file.__enter__() if hasattr(self._file, "__enter__") else None
            import mmap

            self._mmap = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        except Exception:
            self.close()
            raise

        self._decompressor = zstandard.ZstdDecompressor()
        self._entries: dict[str, PakEntry] = {}
        self._read_directory()

    def _read_directory(self) -> None:
        assert self._mmap is not None
        header = self._mmap[:PAK_HEADER_SIZE]
        magic, version, count, table_offset, _flags = struct.unpack("<4sIIQI", header)

        if magic != PAK_MAGIC:
            self.close()
            raise PakError(f"Invalid .pak magic: {magic!r}, expected {PAK_MAGIC!r}")
        if version != PAK_VERSION:
            self.close()
            raise PakError(f"Unsupported .pak version: {version}")

        m_len = len(self._mmap)
        pos = table_offset
        for _ in range(count):
            if pos + 36 > m_len:
                self.close()
                raise PakError("Corrupt .pak table: truncated entry header")
            p_hash, off, comp_sz, uncomp_sz, method, p_len = struct.unpack(
                "<QQQQHH", self._mmap[pos : pos + 36]
            )
            pos += 36
            if pos + p_len > m_len:
                self.close()
                raise PakError("Corrupt .pak table: truncated path string")
            p_str = self._mmap[pos : pos + p_len].decode("utf-8")
            pos += p_len
            entry = PakEntry(
                vpath=normalize_virtual_path(p_str),
                offset=off,
                compressed_size=comp_sz,
                uncompressed_size=uncomp_sz,
                compression=method,
            )
            self._entries[entry.vpath] = entry

    def has_file(self, vpath: str) -> bool:
        return normalize_virtual_path(vpath) in self._entries

    def list_files(self) -> list[str]:
        return sorted(self._entries.keys())

    def try_read(self, vpath: str) -> Optional[bytes]:
        """Return entry bytes, or None if not present."""
        entry = self._entries.get(normalize_virtual_path(vpath))
        if entry is None:
            return None
        assert self._mmap is not None
        raw = self._mmap[entry.offset : entry.offset + entry.compressed_size]
        if entry.compression == COMPRESSION_NONE:
            return bytes(raw)
        if entry.compression == COMPRESSION_ZSTD:
            return self._decompressor.decompress(raw, max_output_size=entry.uncompressed_size)
        raise PakError(f"Unknown compression method {entry.compression} for {entry.vpath}")

    def read(self, vpath: str) -> bytes:
        data = self.try_read(vpath)
        if data is None:
            raise FileNotFoundError(f"File not found in .pak: '{vpath}'")
        return data

    def close(self) -> None:
        if self._mmap is not None:
            try:
                self._mmap.close()
            except Exception:
                pass
            self._mmap = None
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass
            self._file = None

    def __enter__(self) -> "PakReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


__all__ = ["PakReader", "PakEntry", "PakError", "PAK_MAGIC", "PAK_VERSION"]
