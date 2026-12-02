"""Architectural dependency-direction guards for the Engine/Modules/Projects boundary.

These tests enforce the forbidden import directions:

    engine -> modules   FORBIDDEN
    engine -> projects  FORBIDDEN
    modules -> projects FORBIDDEN

Allowed:

    modules -> engine
    projects -> engine
    projects -> modules

They use static source inspection (no import side effects) so they run quickly
and hermetically in the Core suite.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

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


class TestEngineDoesNotImportModules:
    """Engine must never import top-level modules."""

    def test_engine_source_has_no_modules_imports(self):
        forbidden = ("modules.", "modules")
        for py_file in _collect_python_files(ENGINE_DIR):
            source = py_file.read_text(encoding="utf-8")
            hits = _module_imports_forbidden(source, forbidden)
            assert not hits, (
                f"{py_file.relative_to(REPO_ROOT)} imports top-level modules: {hits}"
            )


class TestEngineDoesNotImportProjects:
    """Engine must never import projects."""

    def test_engine_source_has_no_projects_imports(self):
        forbidden = ("projects.", "projects")
        for py_file in _collect_python_files(ENGINE_DIR):
            source = py_file.read_text(encoding="utf-8")
            hits = _module_imports_forbidden(source, forbidden)
            assert not hits, (
                f"{py_file.relative_to(REPO_ROOT)} imports projects: {hits}"
            )


class TestModulesDoNotImportProjects:
    """Production modules must never import projects."""

    def test_modules_source_has_no_projects_imports(self):
        if not MODULES_DIR.is_dir():
            pytest.skip("No top-level modules directory yet")
        forbidden = ("projects.", "projects")
        for py_file in _collect_python_files(MODULES_DIR):
            source = py_file.read_text(encoding="utf-8")
            hits = _module_imports_forbidden(source, forbidden)
            assert not hits, (
                f"{py_file.relative_to(REPO_ROOT)} imports projects: {hits}"
            )
