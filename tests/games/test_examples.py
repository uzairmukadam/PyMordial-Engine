"""Automated regression tests for PyMordial Engine reference examples."""

import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES_DIR = Path(__file__).parent.parent.parent / "examples"


@pytest.mark.parametrize(
    "example_script",
    [
        "01_shapes_flycam.py",
        "02_physics_player.py",
        "03_water_lighting_lab.py",
        "04_data_driven_platformer.py",
        "05_menu_system.py",
        "06_graphics_benchmark.py",
        "08_gi_validation_lab.py",
        "09_renderer_v2_ssrt_validation_lab.py",
        "10_ssrt_feature_test_lab.py",
    ],
)
def test_example_headless_execution(example_script: str) -> None:
    """Verifies that each reference example boots, executes, and cleanly shuts down in headless mode."""
    script_path = EXAMPLES_DIR / example_script
    assert script_path.exists(), f"Example script not found: {script_path}"

    cmd = [sys.executable, str(script_path), "--headless", "--frames", "30"]
    if example_script == "06_graphics_benchmark.py":
        cmd.extend(("--entities", "64"))
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert proc.returncode == 0, (
        f"Example {example_script} failed with return code {proc.returncode}!\n"
        f"--- STDOUT ---\n{proc.stdout}\n"
        f"--- STDERR ---\n{proc.stderr}\n"
    )
