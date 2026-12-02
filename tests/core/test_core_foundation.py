"""Core foundation tests for clean-Core baseline.

Verifies:
- Engine imports cleanly with zero production Modules.
- Project-root deterministic resolution via ``ProjectConfig.project_root``.
- Project-root CWD independence.
- Cross-project resource isolation.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

from engine.app.config import ProjectConfig
from engine.app.project_app import ProjectApp


def test_engine_imports_without_production_modules() -> None:
    """Core engine packages import cleanly with zero production modules loaded."""
    for mod_name in (
        "engine",
        "engine.app.config",
        "engine.app.module_manifest",
        "engine.app.module_registry",
        "engine.app.project_app",
        "engine.debug.engine_tweaks",
        "engine.gfx.environment",
    ):
        mod = importlib.import_module(mod_name)
        assert mod is not None

    loaded_prod_modules = [
        name for name in sys.modules if name == "modules" or name.startswith("modules.")
    ]
    assert loaded_prod_modules == []


def test_project_root_deterministic_resolution(tmp_path: Path) -> None:
    """ProjectApp resolves project-relative paths deterministically from project_root."""
    proj_root = tmp_path / "proj_alpha"
    proj_root.mkdir()

    app = ProjectApp(
        ProjectConfig(
            headless=True,
            enable_debug=False,
            max_entities=64,
            particles_enabled=False,
            project_root=proj_root,
        )
    )
    assert app.project_root == proj_root.resolve()
    assert app.resolve_project_path("assets/maps/zone.json") == (
        proj_root.resolve() / "assets/maps/zone.json"
    ).resolve()


def test_project_root_undeclared_raises() -> None:
    """Resolving a project-relative path without project_root raises RuntimeError."""
    app = ProjectApp(
        ProjectConfig(
            headless=True,
            enable_debug=False,
            max_entities=64,
            particles_enabled=False,
            project_root=None,
        )
    )
    assert app.project_root is None
    with pytest.raises(RuntimeError, match="No project root declared"):
        app.resolve_project_path("assets/config.json")


def test_project_root_cwd_independence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Project-root path resolution is independent of caller CWD."""
    proj_root = tmp_path / "proj_cwd_test"
    other_cwd = tmp_path / "unrelated_cwd"
    proj_root.mkdir()
    other_cwd.mkdir()

    monkeypatch.chdir(other_cwd)
    app = ProjectApp(
        ProjectConfig(
            headless=True,
            enable_debug=False,
            max_entities=64,
            particles_enabled=False,
            project_root=proj_root,
        )
    )
    resolved_before = app.resolve_project_path("assets/data.bin")

    monkeypatch.chdir(tmp_path)
    resolved_after = app.resolve_project_path("assets/data.bin")

    assert resolved_before == (proj_root.resolve() / "assets/data.bin").resolve()
    assert resolved_after == resolved_before


def test_cross_project_resource_isolation(tmp_path: Path) -> None:
    """Distinct projects resolve identical relative paths to isolated roots."""
    root_a = tmp_path / "project_a"
    root_b = tmp_path / "project_b"
    root_a.mkdir()
    root_b.mkdir()

    app_a = ProjectApp(
        ProjectConfig(
            headless=True,
            enable_debug=False,
            max_entities=64,
            particles_enabled=False,
            project_root=root_a,
        )
    )
    app_b = ProjectApp(
        ProjectConfig(
            headless=True,
            enable_debug=False,
            max_entities=64,
            particles_enabled=False,
            project_root=root_b,
        )
    )

    path_a = app_a.resolve_project_path("assets/world.json")
    path_b = app_b.resolve_project_path("assets/world.json")

    assert path_a != path_b
    assert path_a.is_relative_to(root_a.resolve())
    assert path_b.is_relative_to(root_b.resolve())
