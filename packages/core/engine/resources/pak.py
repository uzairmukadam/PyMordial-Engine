"""Packed-resource (.pak) reader for the engine core.

A .pak is a contiguous archive with a directory table at the end. Supports
uncompressed and zstandard-compressed entries. Reading only; no writing or
cooking tools.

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


def _fnv1a64(data: bytes) -> int:
    h = 1469598103934665603
    for byte in data:
        h ^= byte
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


class PakWriter:
    """Writes a .pak archive compatible with :class:`PakReader`."""

    def __init__(self, *, compress: bool = True) -> None:
        self._compress = bool(compress)
        self._files: dict[str, bytes] = {}
        self._compressor = zstandard.ZstdCompressor()
        self._decompressor = zstandard.ZstdDecompressor()

    def add(self, vpath: str, data: bytes) -> None:
        self._files[normalize_virtual_path(vpath)] = bytes(data)

    def add_file(self, vpath: str, physical_path: str | Path) -> None:
        self.add(vpath, Path(physical_path).read_bytes())

    def write(self, filepath: str | Path) -> Path:
        out_path = Path(filepath)
        blobs: list[bytes] = []
        table_entries: list[tuple[str, int, int, int, int]] = []
        offset = PAK_HEADER_SIZE
        for vpath in sorted(self._files):
            raw = self._files[vpath]
            method = COMPRESSION_NONE
            payload = raw
            if self._compress:
                compressed = self._compressor.compress(raw)
                if len(compressed) < len(raw):
                    payload = compressed
                    method = COMPRESSION_ZSTD
            table_entries.append((vpath, offset, len(payload), len(raw), method))
            blobs.append(payload)
            offset += len(payload)
        table_offset = offset
        table = bytearray()
        for vpath, entry_offset, comp_size, uncomp_size, method in table_entries:
            path_bytes = vpath.encode("utf-8")
            table += struct.pack(
                "<QQQQHH",
                _fnv1a64(path_bytes),
                entry_offset,
                comp_size,
                uncomp_size,
                method,
                len(path_bytes),
            )
            table += path_bytes
        header = struct.pack(
            "<4sIIQI",
            PAK_MAGIC,
            PAK_VERSION,
            len(table_entries),
            table_offset,
            0,
        )
        out_path.write_bytes(header + b"".join(blobs) + bytes(table))
        return out_path


def cook_directory(source_directory: str | Path, pak_path: str | Path, *, compress: bool = True) -> Path:
    """Recursively pack a directory into a .pak archive."""
    root = Path(source_directory)
    writer = PakWriter(compress=compress)
    for physical in sorted(root.rglob("*")):
        if physical.is_file():
            vpath = physical.relative_to(root).as_posix()
            writer.add(vpath, physical.read_bytes())
    return writer.write(pak_path)


__all__ = [
    "PakReader",
    "PakWriter",
    "PakEntry",
    "PakError",
    "PAK_MAGIC",
    "PAK_VERSION",
    "cook_directory",
]
