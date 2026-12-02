"""Project and Engine Application Configuration.

Defines the declarative configuration for any PyMordial project, specifying display,
pipeline quality, physics stepping frequency, debug flags, and asset paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class ProjectConfig:
    """Strongly-typed declarative configuration for a PyMordial project."""

    title: str = "PyMordial Project"
    width: int = 1280
    height: int = 720
    fullscreen: bool = False
    vsync: bool = False
    quality_preset: str = "ultra"  # "low", "medium", "high", "ultra", "cinematic"
    fixed_hz: float = 60.0
    gravity: tuple[float, float, float] = (0.0, -9.81, 0.0)
    enable_debug: bool = True
    particles_enabled: bool = False  # Enables the legacy camera-centered particle field.
    headless: bool = False
    max_frames: int | None = None
    asset_dir: Path | str | None = None
    screenshot: Path | str | None = None
    max_entities: int = 50_000
    # Authoritative project root. Set by a project's config.py from
    # ``Path(__file__).resolve().parent`` so project-owned resources resolve
    # deterministically regardless of caller CWD. None when no project root
    # has been declared (engine-only or ad-hoc usage).
    project_root: Path | str | None = None
    # Engine module selection. Modules are enabled by default so the turnkey
    # path keeps working; a project can disable or configure them declaratively.
    atmosphere_enabled: bool = True
    atmosphere_settings: dict[str, object] = field(default_factory=dict)
    custom_settings: dict[str, object] = field(default_factory=dict)
    # Optional path for user-saved settings. When set, the debug menu offers a
    # "Save Settings" action that writes the live graphics configuration to this
    # INI file. Projects that do not want user-editable settings leave it None.
    settings_export_path: Path | str | None = None
    script_paths: list[str | Path] = field(default_factory=list)
