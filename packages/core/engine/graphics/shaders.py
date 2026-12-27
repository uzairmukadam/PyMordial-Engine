"""Shader source model and compilation.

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


def _insert_defines(source: str, defines) -> str:
    """Insert ``#define`` lines after a leading ``#version`` directive."""
    define_lines = "".join(f"#define {key} {value}\n" for key, value in defines)
    lines = source.splitlines(keepends=True)
    for idx, line in enumerate(lines):
        if line.lstrip().startswith("#version"):
            return "".join(lines[: idx + 1]) + define_lines + "".join(lines[idx + 1 :])
    return define_lines + source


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
        # Inject defines after any leading ``#version`` directive (GLSL requires
        # the version line to be first).
        if shader.defines:
            source = _insert_defines(source, shader.defines)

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
    def _parse_include(line: str) -> Optional[str]:  # noqa: D401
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
        # Explicit cross-scope includes use the ``scope:path`` form.
        scope_type = current.type
        include_ref = include_path
        if ":" in include_path:
            scope, _, rest = include_path.partition(":")
            if scope and rest:
                scope_type = scope
                include_ref = rest
        # Resolve relative to current shader's virtual path directory.
        directory = ""
        if not include_ref.startswith("/"):
            parts = current.path.rsplit("/", 1)
            directory = parts[0] if len(parts) > 1 else ""
        resolved_path = f"{directory}/{include_ref}" if directory else include_ref
        # Reject path escapes
        if ".." in resolved_path.split("/"):
            raise ShaderIncludeError(f"Include escapes mount boundary: {include_path}")
        key = ResourceKey(type=scope_type, path=resolved_path)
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
