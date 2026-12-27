"""Side-effect-free Module metadata.

The manifest describes a module's identity, versioning, API compatibility, and
dependencies. Validation occurs before any module is initialized.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

# Module API generations use major-version compatibility. Modules declaring a
# different major version are rejected by the registry.
MODULE_API_VERSION = "1.0"

_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$")
_VERSION_PATTERN = re.compile(r"^\d+\.\d+\.\d+$")
_API_PATTERN = re.compile(r"^\d+(\.\d+)?$")


@dataclass(frozen=True, slots=True)
class ModuleDependency:
    """A declared dependency on another module."""

    module_id: str
    version: str = "*"
    optional: bool = False


@dataclass(frozen=True, slots=True)
class ModuleManifest:
    """Declarative metadata describing a single module."""

    id: str
    version: str = "1.0.0"
    api_version: str = MODULE_API_VERSION
    entry: str = ""
    dependencies: tuple[ModuleDependency, ...] = ()
    optional_dependencies: tuple[ModuleDependency, ...] = ()
    description: str = ""

    @property
    def required_dependencies(self) -> tuple[ModuleDependency, ...]:
        return tuple(d for d in self.dependencies if not d.optional)


def validate_manifest(manifest: ModuleManifest) -> list[str]:
    """Return a list of validation error messages for ``manifest``.

    An empty list means the manifest is valid.
    """
    errors: list[str] = []

    if not manifest.id:
        errors.append("Module manifest is missing a required 'id'.")
    elif not _ID_PATTERN.match(manifest.id):
        errors.append(
            f"Invalid module id '{manifest.id}': expected lowercase dotted segments "
            "(e.g. 'pymordial.foo')."
        )

    if not _VERSION_PATTERN.match(manifest.version):
        errors.append(
            f"Invalid module version '{manifest.version}' for '{manifest.id}': "
            "expected MAJOR.MINOR.PATCH."
        )
    if not _API_PATTERN.match(manifest.api_version):
        errors.append(
            f"Invalid api_version '{manifest.api_version}' for '{manifest.id}': "
            "expected MAJOR or MAJOR.MINOR."
        )
    else:
        declared_major = manifest.api_version.split(".")[0]
        supported_major = MODULE_API_VERSION.split(".")[0]
        if declared_major != supported_major:
            errors.append(
                f"Unsupported api_version '{manifest.api_version}' for '{manifest.id}': "
                f"this engine provides module API {MODULE_API_VERSION}."
            )

    if manifest.entry and ":" not in manifest.entry:
        errors.append(
            f"Invalid entry '{manifest.entry}' for '{manifest.id}': "
            "expected 'module.path:ClassName'."
        )

    seen: set[str] = set()
    for dep in (*manifest.dependencies, *manifest.optional_dependencies):
        if not _ID_PATTERN.match(dep.module_id):
            errors.append(f"Module '{manifest.id}' declares an invalid dependency id '{dep.module_id}'.")
        if dep.module_id == manifest.id:
            errors.append(f"Module '{manifest.id}' cannot depend on itself.")
        if dep.module_id in seen:
            errors.append(f"Module '{manifest.id}' declares duplicate dependency '{dep.module_id}'.")
        seen.add(dep.module_id)

    return errors


def build_manifest(
    module_id: str,
    *,
    version: str = "1.0.0",
    api_version: str = MODULE_API_VERSION,
    entry: str = "",
    dependencies: Iterable[Any] = (),
    optional_dependencies: Iterable[Any] = (),
    description: str = "",
) -> ModuleManifest:
    """Build a manifest from loosely-typed values, normalizing dependencies."""

    def coerce(value: Any) -> ModuleDependency:
        if isinstance(value, ModuleDependency):
            return value
        if isinstance(value, str):
            return ModuleDependency(module_id=value.strip())
        if isinstance(value, Mapping):
            module_id = value.get("id", value.get("module_id"))
            if not isinstance(module_id, str):
                raise ValueError(f"Malformed dependency declaration: {value!r}")
            return ModuleDependency(
                module_id=module_id.strip(),
                version=str(value.get("version", "*")),
                optional=bool(value.get("optional", False)),
            )
        raise ValueError(f"Malformed dependency declaration: {value!r}")

    return ModuleManifest(
        id=module_id,
        version=version,
        api_version=api_version,
        entry=entry,
        dependencies=tuple(coerce(d) for d in dependencies),
        optional_dependencies=tuple(coerce(d) for d in optional_dependencies),
        description=description,
    )


__all__ = [
    "MODULE_API_VERSION",
    "ModuleDependency",
    "ModuleManifest",
    "build_manifest",
    "validate_manifest",
]
