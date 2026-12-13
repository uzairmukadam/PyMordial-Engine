"""Shader source model and compilation (NC-3).

Shader source may come from Core, Module, Project, or in-memory/generated
sources. Identity is a ResourceKey so equal filenames in different scopes never
collide. All compilation goes through GraphicsDevice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from engine.graphics.device import GraphicsDevice, GraphicsDeviceError
from engine.graphics.handles import ShaderHandle
from engine.graphics.types import ShaderStage
from engine.resources.identity import ResourceKey


@dataclass(frozen=True, slots=True)
class ShaderSource:
    """A shader source description.

    ``identity`` is a ResourceKey naming the shader (scope + path). ``source``
    is the GLSL source. ``stage`` is the pipeline stage. ``entry`` is the
    entry point name (informational for compute). ``defines`` are optional
    shader defines prepended to the source.
    """

    identity: ResourceKey
    stage: ShaderStage
    source: str
    entry: str = "main"
    defines: tuple[tuple[str, str], ...] = ()

    def with_defines(self, **defines: str) -> "ShaderSource":
        items = tuple(sorted(defines.items()))
        return ShaderSource(
            identity=self.identity,
            stage=self.stage,
            source=self.source,
            entry=self.entry,
            defines=items,
        )


@dataclass(frozen=True, slots=True)
class ShaderIncludeError(Exception):
    """Raised for unsafe or unresolvable shader includes."""

    message: str

    def __str__(self) -> str:
        return self.message


class ShaderCompiler:
    """Compiles shader sources through a GraphicsDevice.

    Handles include expansion, ownership-scope validation, and program linking.
    The GraphicsDevice/backend performs the actual ModernGL compilation.
    """

    def __init__(self, device: GraphicsDevice, vfs) -> None:
        self._device = device
        self._vfs = vfs
        self._expanded_cache: dict[ResourceKey, str] = {}

    # ------------------------------------------------------------------ public
    def compile_stage(self, shader: ShaderSource) -> ShaderHandle:
        """Compile a single shader stage from a ShaderSource."""
        expanded = self._expand_includes(shader)
        return self._device.create_shader(stage=shader.stage, source=expanded, name=str(shader.identity))

    def create_program(
        self,
        stages: dict[ShaderStage, ShaderSource],
        name: str = "",
    ) -> ShaderHandle:
        """Compile and link shader stages into a program."""
        handles: dict[ShaderStage, ShaderHandle] = {}
        for stage, source in stages.items():
            handles[stage] = self.compile_stage(source)
        return self._device.create_program(stages=handles, name=name or name)

    def compile_from_memory(
        self,
        stage: ShaderStage,
        source: str,
        identity: Optional[ResourceKey] = None,
        entry: str = "main",
    ) -> ShaderHandle:
        """Compile a shader from in-memory/generated source."""
        if identity is None:
            identity = ResourceKey(type="generated", path=f"generated/{stage.value}")
        shader = ShaderSource(identity=identity, stage=stage, source=source, entry=entry)
        return self.compile_stage(shader)

    # ------------------------------------------------------------------ includes
    def _expand_includes(self, shader: ShaderSource, seen: Optional[frozenset[ResourceKey]] = None) -> str:
        if seen is None:
            seen = frozenset()
        if shader.identity in seen:
            raise ShaderIncludeError(f"Shader include cycle detected at {shader.identity}")
        seen = seen | {shader.identity}

        source = shader.source
        # Prepend defines
        if shader.defines:
            define_lines = "\n".join(f"#define {k} {v}" for k, v in shader.defines) + "\n"
            source = define_lines + source

        # Expand #include "..." directives (relative to current shader path)
        lines = source.split("\n")
        out_lines: list[str] = []
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("#include"):
                include_path = self._parse_include(stripped)
                if include_path is None:
                    out_lines.append(line)
                    continue
                included = self._resolve_include(shader.identity, include_path, seen)
                out_lines.append(included)
            else:
                out_lines.append(line)
        return "\n".join(out_lines)

    @staticmethod
    def _parse_include(line: str) -> Optional[str]:
        # #include "path"
        start = line.find('"')
        end = line.rfind('"')
        if 0 <= start < end:
            return line[start + 1:end]
        return None

    def _resolve_include(
        self,
        current: ResourceKey,
        include_path: str,
        seen: frozenset[ResourceKey],
    ) -> str:
        # Resolve relative to current shader's virtual path directory.
        parts = current.path.rsplit("/", 1)
        directory = parts[0] if len(parts) > 1 else ""
        resolved_path = f"{directory}/{include_path}" if directory else include_path
        # Reject path escapes
        if ".." in resolved_path.split("/"):
            raise ShaderIncludeError(f"Include escapes mount boundary: {include_path}")
        key = ResourceKey(type=current.type, path=resolved_path)
        if key in seen:
            raise ShaderIncludeError(f"Shader include cycle detected at {key}")
        # Try cache
        if key in self._expanded_cache:
            return self._expanded_cache[key]
        # Read from VFS
        try:
            data = self._vfs.read_bytes(key.path)
        except FileNotFoundError as exc:
            raise ShaderIncludeError(f"Missing shader include: {key}") from exc
        source = data.decode("utf-8")
        # Recursively expand includes in the included file
        included_shader = ShaderSource(identity=key, stage=ShaderStage.FRAGMENT, source=source)
        expanded = self._expand_includes(included_shader, seen=seen)
        self._expanded_cache[key] = expanded
        return expanded


__all__ = [
    "ShaderSource",
    "ShaderIncludeError",
    "ShaderCompiler",
]
