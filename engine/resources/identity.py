"""Stable resource identity for the engine core.

A resource identity is independent of whether the resource is loaded or
resident. It is suitable for use as a dictionary/cache key and in logs/errors.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Virtual path policy:
#   - separators are normalized to forward slash
#   - paths are relative (no leading slash, no drive, no absolute)
#   - ".." escape segments are rejected
#   - redundant "." and duplicate separators are collapsed
#   - case is preserved (case-sensitive identity); callers may normalize case
#     themselves if they want case-insensitive lookups.
_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.\-]+$")


def normalize_virtual_path(vpath: str) -> str:
    """Normalize a virtual resource path.

    Rules:
      - backslashes become forward slashes
      - leading/trailing slashes are stripped
      - "." segments are removed
      - duplicate slashes are collapsed
      - ".." segments are rejected (path escape)
      - empty result is rejected
    """
    if not isinstance(vpath, str) or not vpath:
        raise ValueError("virtual path must be a non-empty string")

    path = vpath.replace("\\", "/").strip("/")
    if not path:
        raise ValueError("virtual path must not be empty or only separators")

    parts: list[str] = []
    for segment in path.split("/"):
        if segment == "" or segment == ".":
            continue
        if segment == "..":
            raise ValueError(f"virtual path escapes its root: {vpath!r}")
        parts.append(segment)

    normalized = "/".join(parts)
    if not normalized:
        raise ValueError("virtual path resolved to empty after normalization")

    return normalized


def validate_resource_type(type_name: str) -> str:
    """Validate and return a resource type name.

    Type names are simple dotted identifiers used to namespace resources.
    """
    if not isinstance(type_name, str) or not type_name:
        raise ValueError("resource type must be a non-empty string")
    type_name = type_name.strip()
    if not type_name:
        raise ValueError("resource type must be a non-empty string")
    for segment in type_name.split("."):
        if not _ID_PATTERN.match(segment):
            raise ValueError(f"invalid resource type segment: {segment!r}")
    return type_name


@dataclass(frozen=True, slots=True)
class ResourceKey:
    """Immutable, hashable resource identity.

    Consists of a resource type and a normalized virtual path. Independent of
    load/residency state.
    """

    type: str
    path: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "type", validate_resource_type(self.type))
        object.__setattr__(self, "path", normalize_virtual_path(self.path))

    def __str__(self) -> str:
        return f"{self.type}:{self.path}"

    def __repr__(self) -> str:
        return f"ResourceKey(type={self.type!r}, path={self.path!r})"


__all__ = ["ResourceKey", "normalize_virtual_path", "validate_resource_type"]
