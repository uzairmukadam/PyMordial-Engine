"""Architecture tests for Module Standard v1 and Project Standard v1.

These tests enforce the Module + Project ownership contract against frozen
Core API v1. They use static source inspection (no import side effects) so
they run quickly and hermetically in the Core suite.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from engine.app.module_manifest import MODULE_API_VERSION, build_manifest, validate_manifest
from engine import CORE_API_VERSION

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ENGINE_DIR = REPO_ROOT / "engine"
MODULES_DIR = REPO_ROOT / "modules"
PROJECTS_DIR = REPO_ROOT / "projects"


def _collect_python_files(root: Path) -> list[Path]:
    """Return all .py files under root, excluding __pycache__ and .pyc."""
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _module_imports_forbidden(source: str, forbidden_prefixes: tuple[str, ...]) -> list[str]:
    """Return list of forbidden import statements found in source."""
    found: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return found
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(forbidden_prefixes):
                    found.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.startswith(forbidden_prefixes):
                found.append(f"from {node.module} import ...")
    return found


# ---------------------------------------------------------------------------
# Core API v1 compatibility
# ---------------------------------------------------------------------------


def test_core_api_version_is_frozen():
    """CORE_API_VERSION is 1 and the module API major matches it."""
    assert CORE_API_VERSION == 1
    assert MODULE_API_VERSION.split(".")[0] == str(CORE_API_VERSION)


def test_manifest_declares_core_api_compatibility():
    """A manifest built with defaults declares api_version matching Core API v1."""
    manifest = build_manifest("test.example", entry="pkg.mod:Cls")
    report = validate_manifest(manifest)
    assert report.is_valid, report.errors
    assert manifest.api_version.split(".")[0] == str(CORE_API_VERSION)


# ---------------------------------------------------------------------------
# Dependency direction
# ---------------------------------------------------------------------------


def test_engine_source_has_no_modules_imports():
    """Engine must never import top-level modules."""
    forbidden = ("modules.", "modules")
    for py_file in _collect_python_files(ENGINE_DIR):
        source = py_file.read_text(encoding="utf-8")
        hits = _module_imports_forbidden(source, forbidden)
        assert not hits, (
            f"{py_file.relative_to(REPO_ROOT)} imports top-level modules: {hits}"
        )


def test_engine_source_has_no_projects_imports():
    """Engine must never import projects."""
    forbidden = ("projects.", "projects")
    for py_file in _collect_python_files(ENGINE_DIR):
        source = py_file.read_text(encoding="utf-8")
        hits = _module_imports_forbidden(source, forbidden)
        assert not hits, (
            f"{py_file.relative_to(REPO_ROOT)} imports projects: {hits}"
        )


def test_modules_do_not_import_projects():
    """Production modules must never import projects."""
    if not MODULES_DIR.is_dir():
        pytest.skip("No top-level modules directory yet")
    forbidden = ("projects.", "projects")
    for py_file in _collect_python_files(MODULES_DIR):
        source = py_file.read_text(encoding="utf-8")
        hits = _module_imports_forbidden(source, forbidden)
        assert not hits, (
            f"{py_file.relative_to(REPO_ROOT)} imports projects: {hits}"
        )


# ---------------------------------------------------------------------------
# Module -> Module allowed (manifest dependency declaration)
# ---------------------------------------------------------------------------


def test_manifest_allows_module_to_module_dependency():
    """A manifest may declare a dependency on another module."""
    manifest = build_manifest(
        "mod.consumer",
        entry="pkg.mod:Cls",
        dependencies=["mod.provider"],
    )
    report = validate_manifest(manifest)
    assert report.is_valid, report.errors
    assert "mod.provider" in manifest.dependency_ids()


# ---------------------------------------------------------------------------
# Zero Modules still supported
# ---------------------------------------------------------------------------


def test_core_operates_with_zero_modules():
    """Core API v1 is valid with no Modules present."""
    assert CORE_API_VERSION == 1
    # The module manifest system itself is side-effect free and requires no
    # registered modules to validate an empty graph.
    from engine.app.module_registry import ModuleRegistry

    registry = ModuleRegistry()
    report = registry.validate()
    assert report.is_valid
    assert len(registry) == 0


# ---------------------------------------------------------------------------
# Public module API (no private-path imports)
# ---------------------------------------------------------------------------


def test_modules_expose_public_package_api():
    """Each production module exposes its public API from the package root."""
    if not MODULES_DIR.is_dir():
        pytest.skip("No top-level modules directory yet")
    for module_dir in sorted(p for p in MODULES_DIR.iterdir() if p.is_dir()):
        if module_dir.name.startswith("__"):
            continue
        init_py = module_dir / "__init__.py"
        assert init_py.is_file(), f"Module '{module_dir.name}' is missing __init__.py"
        source = init_py.read_text(encoding="utf-8")
        assert "__all__" in source, (
            f"Module '{module_dir.name}' should declare __all__ to communicate its public API."
        )


def test_projects_do_not_import_module_internals():
    """Projects must consume a module's public package API, not its internal files.

    Allowed:   from modules.camera import FlyCamera
    Forbidden: from modules.camera.module import FlyCamera
    """
    if not PROJECTS_DIR.is_dir():
        pytest.skip("No projects directory yet")
    for py_file in _collect_python_files(PROJECTS_DIR):
        source = py_file.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                parts = node.module.split(".")
                # modules.<name>.<internal> is a private-path import.
                if len(parts) >= 3 and parts[0] == "modules":
                    raise AssertionError(
                        f"{py_file.relative_to(REPO_ROOT)} imports module internals "
                        f"('{node.module}'); use the public package API instead."
                    )


# ---------------------------------------------------------------------------
# Entity / capability integration
# ---------------------------------------------------------------------------


def test_entity_capability_property_is_supported():
    """Scene entities can declare a capability tag via properties.

    This proves the entity/module integration pattern: scene data declares WHAT
    exists (a capability tag), and a project/module handler supplies HOW it
    behaves. The camera is the reference implementation.
    """
    from engine.world.mapping.schema import EntityDef

    entity = EntityDef.from_dict(
        {
            "id": "test_camera",
            "transform": {"position": [0, 3, 8]},
            "properties": {"capability": "camera", "camera_name": "main"},
        }
    )
    assert entity.get_property("capability") == "camera"
    assert entity.get_property("camera_name") == "main"
    # Round-trips through serialization without losing the capability tag.
    assert entity.to_dict()["properties"]["capability"] == "camera"
