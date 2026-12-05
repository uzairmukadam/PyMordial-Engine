"""PyMordial Engine Project CLI Tool.

Provides commands to create, validate, test, and run PyMordial game projects.

Usage:
    python -m engine.tools.project validate --project <name_or_path>
    python -m engine.tools.project run --project <name_or_path> [--headless] [--frames N]
    python -m engine.tools.project create --project <name> [--title "My Game"]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from engine.app.project_validator import (
    resolve_project_path,
    validate_project_config,
    validate_project_directory,
)


def cmd_validate(args: argparse.Namespace) -> int:
    """Validates the structure and configuration of a game project."""
    engine_root = Path(__file__).resolve().parent.parent.parent
    project_dir = resolve_project_path(args.project, engine_root)

    print(f"[*] Validating project at: {project_dir}")
    report = validate_project_directory(project_dir)

    for warning in report.warnings:
        print(f"  [WARN] {warning}")

    if not report.is_valid or report.errors:
        print("\n[!] Project validation FAILED:")
        for err in report.errors:
            print(f"  - {err}")
        return 1

    print("[+] Directory structure: VALID")

    # Try importing config.py if it exists
    config_py = project_dir / "config.py"
    if config_py.exists():
        try:
            import importlib.util

            spec = importlib.util.spec_from_file_location(f"{project_dir.name}_config", config_py)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                getter = getattr(mod, "get_project_config", None)
                if callable(getter):
                    cfg = getter()
                    cfg_report = validate_project_config(cfg)
                    for err in cfg_report.errors:
                        print(f"  [ERROR] Config: {err}")
                    if not cfg_report.is_valid:
                        return 1
                    print("[+] Configuration shape: VALID")
        except Exception as e:
            print(f"  [ERROR] Failed to load config.py: {e}")
            return 1

    print("[SUCCESS] Project passed all validation checks.")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Runs a game project entry point."""
    engine_root = Path(__file__).resolve().parent.parent.parent
    project_dir = resolve_project_path(args.project, engine_root)

    report = validate_project_directory(project_dir)
    if not report.is_valid:
        print("[!] Cannot run invalid project:")
        for err in report.errors:
            print(f"  - {err}")
        return 1

    # Launch as a module (python -m projects.<name>.main) so the project's
    # package-relative imports resolve correctly. Running main.py as a bare
    # script breaks relative imports.
    try:
        rel = project_dir.relative_to(engine_root)
        module_name = ".".join(rel.parts) + ".main"
    except ValueError:
        print(f"[!] Project must live under the engine root to be launched: {project_dir}")
        return 1

    cmd = [sys.executable, "-m", module_name]
    if args.headless:
        cmd.append("--headless")
    if args.frames:
        cmd.extend(["--frames", str(args.frames)])

    env = dict(os.environ)
    pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{engine_root}{os.pathsep}{pythonpath}" if pythonpath else str(engine_root)

    print(f"[*] Launching: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(engine_root), env=env)
    return result.returncode


def cmd_create(args: argparse.Namespace) -> int:
    """Scaffolds a new game project with the Project Standard v1 structure."""
    engine_root = Path(__file__).resolve().parent.parent.parent
    project_name = args.project.strip().replace(" ", "_").lower()
    projects_root = engine_root / "projects"
    project_dir = projects_root / project_name

    if project_dir.exists():
        print(f"[!] Target directory already exists: {project_dir}")
        return 1

    project_title = args.title if args.title else project_name.replace("_", " ").title()

    # Create the Project Standard v1 directory structure.
    (project_dir / "game").mkdir(parents=True, exist_ok=True)
    (project_dir / "worlds").mkdir(parents=True, exist_ok=True)
    (project_dir / "assets").mkdir(parents=True, exist_ok=True)
    (project_dir / "tests").mkdir(parents=True, exist_ok=True)

    (project_dir / "__init__.py").write_text("", encoding="utf-8")
    (project_dir / "game" / "__init__.py").write_text("", encoding="utf-8")
    (project_dir / "worlds" / "__init__.py").write_text("", encoding="utf-8")
    (project_dir / "tests" / "__init__.py").write_text("", encoding="utf-8")

    # config.py - Project-owned configuration values.
    (project_dir / "config.py").write_text(
        f'''"""Project configuration for {project_title}."""

from pathlib import Path

from engine.app.config import ProjectConfig

# Authoritative project root so project-owned resources resolve deterministically
# regardless of caller CWD.
PROJECT_ROOT = Path(__file__).resolve().parent


def get_project_config() -> ProjectConfig:
    return ProjectConfig(
        title="{project_title}",
        width=1280,
        height=720,
        quality_preset="high",
        fixed_hz=60.0,
        gravity=(0.0, -9.81, 0.0),
        enable_debug=True,
        project_root=PROJECT_ROOT,
    )
''',
        encoding="utf-8",
    )

    # project.py - Project composition / application setup.
    (project_dir / "project.py").write_text(
        f'''"""Project composition for {project_title}.

Constructs the ProjectApp, registers Modules, and builds the scene.
"""

from __future__ import annotations

from engine.app.module_registry import ModuleRegistry
from engine.app.project_app import ProjectApp

from .config import get_project_config


def build_app() -> ProjectApp:
    """Build and configure the ProjectApp for {project_title}."""
    cfg = get_project_config()
    app = ProjectApp(cfg)

    # Build the scene before loading Modules so the active camera exists when
    # Modules attach.
    from .game.scene import build_scene

    build_scene(app)

    # Register Modules through the ModuleRegistry/ModuleHost.
    registry = ModuleRegistry()
    # from modules.camera import MODULE_MANIFEST, FlyCamera
    # registry.register(MODULE_MANIFEST.id, lambda: FlyCamera(), manifest=MODULE_MANIFEST)
    app.load_modules(registry)

    return app
''',
        encoding="utf-8",
    )

    # game/scene.py - Project scene construction.
    (project_dir / "game" / "scene.py").write_text(
        f'''"""Scene construction for {project_title}."""

from __future__ import annotations

from engine.app.project_app import ProjectApp
from engine.camera.camera import VirtualCamera


def build_scene(app: ProjectApp) -> None:
    """Build the Project scene and register the starting camera."""
    cam = VirtualCamera(position=(0.0, 3.0, 8.0), target=(0.0, 1.0, 0.0), fov=60.0)
    app.camera_manager.register_camera("main", cam, make_active=True)
''',
        encoding="utf-8",
    )

    # main.py - Tiny launcher only.
    (project_dir / "main.py").write_text(
        f'''"""Entry point for {project_title}."""

from __future__ import annotations

import argparse

from .project import build_app


def main() -> None:
    parser = argparse.ArgumentParser(description="{project_title}")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=None)
    args = parser.parse_args()

    app = build_app()
    if args.headless:
        app.config.headless = True
    if args.frames is not None:
        app.config.max_frames = args.frames

    try:
        app.run()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
''',
        encoding="utf-8",
    )

    print(f"[+] Successfully created new game project at: {project_dir}")
    print(f"[*] To run: python -m engine.tools.project run --project {project_name}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m engine.tools.project", description="PyMordial Project Tool")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # validate
    v_parser = subparsers.add_parser("validate", help="Validate a project directory")
    v_parser.add_argument("--project", "-p", required=True, help="Project name under projects/ or directory path")

    # run
    r_parser = subparsers.add_parser("run", help="Run a project")
    r_parser.add_argument("--project", "-p", required=True, help="Project name under projects/ or directory path")
    r_parser.add_argument("--headless", action="store_true", help="Run in hidden headless mode")
    r_parser.add_argument("--frames", type=int, default=None, help="Exit after N frames")

    # create
    c_parser = subparsers.add_parser("create", help="Create a new game project")
    c_parser.add_argument("--project", "-p", required=True, help="Name for new project folder")
    c_parser.add_argument("--title", "-t", default=None, help="Display title for the game")

    args = parser.parse_args()
    if args.command == "validate":
        sys.exit(cmd_validate(args))
    elif args.command == "run":
        sys.exit(cmd_run(args))
    elif args.command == "create":
        sys.exit(cmd_create(args))


if __name__ == "__main__":
    main()
