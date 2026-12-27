"""Module registration, dependency resolution, and lifecycle hosting.

Resolution happens once at startup and the resulting attach order is cached.
Per-frame update iterates an already-resolved list; no topological sort occurs
during the frame loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from engine.runtime.manifest import (
    MODULE_API_VERSION,
    ModuleDependency,
    ModuleManifest,
    build_manifest,
    validate_manifest,
)


class ModuleResolutionError(Exception):
    """Raised when the module dependency graph cannot be resolved."""


class ModuleAttachError(Exception):
    """Raised when a module fails during attach; the host has already rolled back."""

    def __init__(self, module_id: str, cause: BaseException) -> None:
        super().__init__(f"Module '{module_id}' failed to attach: {cause}")
        self.module_id = module_id
        self.cause = cause


@dataclass(slots=True)
class ModuleRecord:
    """A registered module: its manifest and the factory that builds it."""

    module_id: str
    factory: Callable[[], Any]
    manifest: ModuleManifest | None = None
    instance: Any = None

    @property
    def dependencies(self) -> tuple[ModuleDependency, ...]:
        if self.manifest is None:
            return ()
        return (*self.manifest.dependencies, *self.manifest.optional_dependencies)


class ModuleRegistry:
    """Collects module declarations and resolves them into a deterministic order."""

    __slots__ = ("_records",)

    def __init__(self) -> None:
        self._records: dict[str, ModuleRecord] = {}

    def register(
        self,
        module_id: str,
        factory: Callable[[], Any],
        manifest: ModuleManifest | None = None,
        instance: Any = None,
    ) -> ModuleRecord:
        """Register a module factory under a unique id.

        Raises:
            ValueError: if the id is already registered.
        """
        if module_id in self._records:
            raise ValueError(f"Module '{module_id}' is already registered.")
        record = ModuleRecord(module_id=module_id, factory=factory, manifest=manifest, instance=instance)
        self._records[module_id] = record
        return record

    def register_instance(self, instance: Any, module_id: str | None = None) -> ModuleRecord:
        """Register an already-constructed module, discovering its manifest if present."""
        manifest = None
        declared = getattr(instance, "MODULE_MANIFEST", None)
        if isinstance(declared, ModuleManifest):
            manifest = declared
        getter = getattr(instance, "get_module_manifest", None)
        if callable(getter):
            candidate = getter()
            if isinstance(candidate, ModuleManifest):
                manifest = candidate
        resolved_id = module_id or (manifest.id if manifest is not None else type(instance).__name__)
        return self.register(resolved_id, lambda: instance, manifest, instance=instance)

    def get(self, module_id: str) -> ModuleRecord | None:
        return self._records.get(module_id)

    def unregister(self, module_id: str) -> bool:
        """Remove a registered module. Returns True if it was present."""
        return self._records.pop(module_id, None) is not None

    def __len__(self) -> int:
        return len(self._records)

    def __contains__(self, module_id: object) -> bool:
        return module_id in self._records

    def ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._records))

    def validate(self) -> list[str]:
        """Validate every manifest and cross-check dependency availability."""
        errors: list[str] = []
        for module_id, record in sorted(self._records.items()):
            if record.manifest is None:
                continue
            for error in validate_manifest(record.manifest):
                errors.append(f"[{module_id}] {error}")
            if record.manifest.id != module_id:
                errors.append(
                    f"[{module_id}] registered as '{module_id}' but manifest declares id '{record.manifest.id}'."
                )

        for module_id, record in sorted(self._records.items()):
            for dep in record.dependencies:
                if dep.module_id in self._records:
                    continue
                if getattr(dep, "optional", False):
                    continue
                errors.append(f"[{module_id}] requires missing dependency '{dep.module_id}'.")
        return errors

    def resolve(self) -> list[ModuleRecord]:
        """Return modules in deterministic dependency order.

        Raises:
            ModuleResolutionError: on invalid manifests, missing required
                dependencies, or dependency cycles.
        """
        errors = self.validate()
        if errors:
            raise ModuleResolutionError("Module graph validation failed:\n" + "\n".join(f"  - {e}" for e in errors))

        ordered: list[ModuleRecord] = []
        state: dict[str, int] = {module_id: 0 for module_id in self._records}
        stack: list[str] = []

        def visit(module_id: str) -> None:
            current = state[module_id]
            if current == 2:
                return
            if current == 1:
                cycle_start = stack.index(module_id)
                cycle = stack[cycle_start:] + [module_id]
                raise ModuleResolutionError("Dependency cycle detected: " + " -> ".join(cycle))
            state[module_id] = 1
            stack.append(module_id)
            record = self._records[module_id]
            for dep in sorted(record.dependencies, key=lambda d: d.module_id):
                if dep.module_id in self._records:
                    visit(dep.module_id)
            stack.pop()
            state[module_id] = 2
            ordered.append(record)

        for module_id in sorted(self._records):
            visit(module_id)

        return ordered


class ModuleHost:
    """Attaches modules in dependency order and guarantees clean rollback."""

    __slots__ = ("registry", "_attached", "_failed", "_fixed_hooks", "_update_hooks")

    def __init__(self, registry: ModuleRegistry | None = None) -> None:
        self.registry = registry if registry is not None else ModuleRegistry()
        self._attached: list[ModuleRecord] = []
        self._failed: str | None = None
        self._fixed_hooks: tuple[tuple[Any, Any], ...] = ()
        self._update_hooks: tuple[tuple[Any, Any], ...] = ()

    @property
    def attached(self) -> tuple[ModuleRecord, ...]:
        return tuple(self._attached)

    def _rebuild_hooks(self) -> None:
        fixed_hooks: list[tuple[Any, Any]] = []
        update_hooks: list[tuple[Any, Any]] = []
        for record in self._attached:
            instance = record.instance
            if instance is None:
                continue
            fixed = getattr(instance, "on_fixed_update", None)
            if callable(fixed):
                fixed_hooks.append((instance, fixed))
            update = getattr(instance, "on_update", None)
            if callable(update):
                update_hooks.append((instance, update))
        self._fixed_hooks = tuple(fixed_hooks)
        self._update_hooks = tuple(update_hooks)

    @property
    def fixed_hooks(self) -> tuple[tuple[Any, Any], ...]:
        """Cached (instance, on_fixed_update callable) pairs for the loop."""
        return self._fixed_hooks

    @property
    def update_hooks(self) -> tuple[tuple[Any, Any], ...]:
        """Cached (instance, on_update callable) pairs for the loop."""
        return self._update_hooks

    def detach_module(self, module_id: str, app: Any) -> bool:
        """Detach a single attached module (reverse-safe) and rebuild hooks."""
        for index, record in enumerate(self._attached):
            if record.module_id != module_id:
                continue
            instance = record.instance
            if instance is not None:
                hook = getattr(instance, "on_detach", None)
                if callable(hook):
                    try:
                        hook(app)
                    except Exception:
                        pass
            self._attached.pop(index)
            record.instance = None
            self._rebuild_hooks()
            return True
        return False

    def get(self, module_id: str) -> Any:
        """Return an attached module instance, or None if unavailable."""
        record = self.registry.get(module_id)
        return None if record is None else record.instance

    def has_module(self, module_id: str) -> bool:
        """Return True if a module instance is currently attached."""
        return self.get(module_id) is not None

    @property
    def failed_module_id(self) -> str | None:
        return self._failed

    def attach_all(self, app: Any) -> list[Any]:
        """Instantiate and attach every registered module in dependency order.

        On failure, all previously attached modules are detached in reverse
        order before raising.
        """
        ordered = self.registry.resolve()
        instances: list[Any] = []

        for record in ordered:
            try:
                instance = record.factory()
                record.instance = instance
                self._attach_one(record, instance, app)
            except Exception as exc:
                self._failed = record.module_id
                self._rollback(app)
                raise ModuleAttachError(record.module_id, exc) from exc
            self._attached.append(record)
            instances.append(instance)

        self._rebuild_hooks()
        return instances

    def _attach_one(self, record: ModuleRecord, instance: Any, app: Any) -> None:
        hook = getattr(instance, "on_attach", None)
        if callable(hook):
            hook(app)

    def detach_all(self, app: Any) -> None:
        """Detach every attached module in reverse order."""
        for record in reversed(self._attached):
            instance = record.instance
            if instance is None:
                continue
            hook = getattr(instance, "on_detach", None)
            if callable(hook):
                try:
                    hook(app)
                except Exception:
                    # A failing detach must not prevent remaining modules from cleaning up.
                    pass
        self._attached.clear()
        self._failed = None
        self._fixed_hooks = ()
        self._update_hooks = ()

    def _rollback(self, app: Any) -> None:
        for record in reversed(self._attached):
            instance = record.instance
            if instance is None:
                continue
            hook = getattr(instance, "on_detach", None)
            if callable(hook):
                try:
                    hook(app)
                except Exception:
                    pass
        self._attached.clear()
        self._failed = None
        self._fixed_hooks = ()
        self._update_hooks = ()

    def forget(self) -> None:
        """Drop host bookkeeping without detaching (app already detached modules)."""
        self._attached.clear()
        self._failed = None
        self._fixed_hooks = ()
        self._update_hooks = ()


__all__ = [
    "ModuleAttachError",
    "ModuleHost",
    "ModuleRecord",
    "ModuleRegistry",
    "ModuleResolutionError",
]
