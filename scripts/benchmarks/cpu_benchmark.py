"""Corrected Core CPU benchmark for PyMordial Engine.

Reports THREE conceptually separate timing categories:

A. CPU WORK — actual CPU-side engine work (events, simulation, ECS, physics,
   sync, culling, render preparation, buffer uploads, submission call overhead).

B. GPU WORK — existing GPU profiler/query infrastructure (G-buffer, shadows,
   clustered lighting, deferred resolve, SSRT, volumetrics, temporal upscale,
   post processing).

C. END-TO-END FRAME PACING — wall-clock frame duration including unavoidable
   synchronization/presentation where applicable.

Setup/initialization cost is separated from steady-state per-frame cost.

All workloads use only public Engine Core APIs. No production Module or Game
Project is required.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .workloads import (
    CORE_HEAVY,
    CORE_LIGHT,
    CORE_MEDIUM,
    CORE_STRESS,
    WorkloadConfig,
    apply_workload_overrides,
    build_app,
    create_ecs_workload,
    create_integrated_core_workload,
    create_lighting_workload,
    create_physics_workload,
    create_render_workload,
    split_overrides,
)

PRESETS: dict[str, WorkloadConfig] = {
    "CORE_LIGHT": CORE_LIGHT,
    "CORE_MEDIUM": CORE_MEDIUM,
    "CORE_HEAVY": CORE_HEAVY,
    "CORE_STRESS": CORE_STRESS,
}


def compute_stats(values: list[float]) -> dict[str, float] | None:
    """Returns min/median/mean/p95/p99/max for a timing series (ms)."""
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
        "samples": int(arr.size),
    }


def _git_commit() -> str | None:
    import subprocess

    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode == 0:
            return out.stdout.strip() or None
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Setup cost (one-time per benchmark iteration)
# ---------------------------------------------------------------------------

def measure_setup_cost(
    cfg: WorkloadConfig,
    config_overrides: list[str] | None = None,
) -> dict[str, float]:
    """Measures one-time setup/initialization cost (not per-frame).

    Includes: app construction, ECS workload creation, physics body/collider
    creation, light creation, initial resource upload.
    """
    app = build_app(cfg, headless=True, config_overrides=config_overrides)
    ecs = app.ecs
    physics = app.physics
    pipeline = app.pipeline

    t0 = time.perf_counter()
    create_ecs_workload(ecs, cfg)
    ecs_mark = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    create_physics_workload(ecs, physics, cfg)
    physics_mark = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    create_lighting_workload(pipeline, cfg)
    lighting_mark = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    create_render_workload(app, cfg)
    render_mark = (time.perf_counter() - t0) * 1000.0

    app.shutdown()

    return {
        "setup_ecs_ms": ecs_mark,
        "setup_physics_ms": physics_mark,
        "setup_lighting_ms": lighting_mark,
        "setup_render_ms": render_mark,
        "setup_total_ms": ecs_mark + physics_mark + lighting_mark + render_mark,
    }


# ---------------------------------------------------------------------------
# Steady-state per-frame benchmark
# ---------------------------------------------------------------------------

def bench_steady_state(
    cfg: WorkloadConfig,
    warmup_frames: int,
    measured_frames: int,
    config_overrides: list[str] | None = None,
    external_medium: bool = False,
) -> dict[str, Any]:
    """Runs steady-state per-frame benchmark with CPU/GPU/frame-pacing separation.

    For each measured frame:
      - CPU work: time the engine update + render preparation (excluding
        forced GPU completion).
      - GPU work: harvest existing GpuPassProfiler per-region results.
      - Frame pacing: wall-clock time from frame start to frame end.
    """
    app = build_app(cfg, headless=True, config_overrides=config_overrides)
    ecs = app.ecs
    physics = app.physics
    pipeline = app.pipeline
    profiler = pipeline.gpu_profiler

    # Optional TEST-ONLY external volumetric medium (proves registry -> GPU path).
    external_medium_id: str | None = None
    if external_medium:
        from engine.gfx.volumetrics import (
            VolumetricMedium,
            get_volumetric_medium_registry,
        )

        registry = get_volumetric_medium_registry()
        external_medium_id = "bench.external_medium"
        registry.register(
            VolumetricMedium(
                id=external_medium_id,
                density=0.012,
                height_falloff=0.2,
                anisotropy=0.5,
                ambient=0.25,
                distance=300.0,
            )
        )

    # Build the scene once (steady state; no per-frame creation).
    workload_info = create_integrated_core_workload(app, cfg)
    ecs.mark_static_split(workload_info["ecs"]["static_entities"])

    # Camera
    cam = app.camera_manager.active_camera
    cam_pos = tuple(float(v) for v in cam.position) if cam is not None else (0.0, 10.0, 20.0)
    cam_target = tuple(float(v) for v in cam.target) if cam is not None else (0.0, 0.0, 0.0)

    dt = 1.0 / 60.0

    # CPU per-stage timings (ms)
    cpu_stages: dict[str, list[float]] = {
        "ecs_update": [],
        "physics_step": [],
        "physics_sync": [],
        "lighting_prep": [],
        "render_prep": [],
        "submit_cpu": [],
    }
    # GPU per-pass timings (ms) from profiler
    gpu_passes: dict[str, list[float]] = {}
    # Frame pacing (wall-clock ms)
    frame_pacing: list[float] = []

    def step_frame(frame_index: int) -> None:
        # Deterministic camera orbit for steady-state variation
        t = (frame_index % 240) / 240.0
        ang = t * 2.0 * math.pi
        radius = 16.0
        pos = (math.cos(ang) * radius, 8.0, math.sin(ang) * radius)
        target = (0.0, 1.5, 0.0)
        if cam is not None:
            cam.position[:] = pos
            cam.target[:] = target
            cam.mark_dirty()

        profiler.begin_frame()

        # ---- CPU: ECS update ----
        t0 = time.perf_counter()
        # ECS transforms already set by workload; just advance simulation state
        for eid in range(workload_info["ecs"]["static_entities"], workload_info["ecs"]["total_entities"]):
            ecs.set_position(eid, (0.1, 0.2, 0.3))
        cpu_stages["ecs_update"].append((time.perf_counter() - t0) * 1000.0)

        # ---- CPU: Physics step ----
        t0 = time.perf_counter()
        physics.step_simulation(dt)
        cpu_stages["physics_step"].append((time.perf_counter() - t0) * 1000.0)

        # ---- CPU: Physics -> ECS sync ----
        t0 = time.perf_counter()
        physics.sync_to_ecs(ecs)
        cpu_stages["physics_sync"].append((time.perf_counter() - t0) * 1000.0)

        # ---- CPU: Lighting prep ----
        t0 = time.perf_counter()
        pipeline.lights_pass.clear()
        create_lighting_workload(pipeline, cfg)
        cpu_stages["lighting_prep"].append((time.perf_counter() - t0) * 1000.0)

        # ---- CPU: Render prep (culling + draw batch gather) ----
        t0 = time.perf_counter()
        draw_batches = ecs.mesh_draw_batches
        cpu_stages["render_prep"].append((time.perf_counter() - t0) * 1000.0)

        # ---- CPU: Submit (render_frame CPU preparation + submission) ----
        t0 = time.perf_counter()
        pipeline.render_frame(
            ecs=ecs,
            camera_pos=cam_pos,
            camera_target=cam_target,
            time_elapsed=frame_index * dt,
            sun_dir=(0.35, -0.85, 0.40),
            sun_lux=4.0,
            fovy_deg=60.0,
            draw_batches=draw_batches,
            debug_draw=pipeline.debug,
            dt=dt,
        )
        cpu_stages["submit_cpu"].append((time.perf_counter() - t0) * 1000.0)

        profiler.end_frame()

        # Harvest GPU results (non-blocking; ring-lagged)
        for name, ms in profiler.results().items():
            if ms > 0.0:
                gpu_passes.setdefault(name, []).append(float(ms))

    # Warmup
    for i in range(warmup_frames):
        step_frame(i)

    # Measured frames
    for i in range(measured_frames):
        t0 = time.perf_counter()
        step_frame(warmup_frames + i)
        frame_pacing.append((time.perf_counter() - t0) * 1000.0)

    app.shutdown()

    return {
        "cpu_stages": {k: compute_stats(v) for k, v in cpu_stages.items()},
        "gpu_passes": {k: compute_stats(v) for k, v in gpu_passes.items()},
        "frame_pacing_ms": compute_stats(frame_pacing),
        "workload_info": workload_info,
        "external_medium_id": external_medium_id,
    }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_benchmark(
    preset_name: str,
    warmup_frames: int,
    measured_frames: int,
    output: str | None = None,
    config_overrides: list[str] | None = None,
    external_medium: bool = False,
) -> dict[str, Any]:
    """Run the corrected Core CPU benchmark for a preset."""
    cfg = PRESETS[preset_name.upper()]
    workload_overrides, render_overrides = split_overrides(cfg, config_overrides)
    apply_workload_overrides(cfg, workload_overrides)
    config_overrides = render_overrides

    results: dict[str, Any] = {
        "schema_version": 2,
        "tool": "pymordial-core-cpu-benchmark",
        "git_commit": _git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "preset": preset_name.upper(),
        "workload": {
            "name": cfg.name,
            "static_entities": cfg.static_entities,
            "dynamic_entities": cfg.dynamic_entities,
            "point_lights": cfg.point_lights,
            "spot_lights": cfg.spot_lights,
            "raycasts": cfg.raycasts,
            "frames": cfg.frames,
            "seed": cfg.seed,
        },
        "measurement": {
            "warmup_frames": warmup_frames,
            "measured_frames": measured_frames,
        },
        "cpu": {
            "machine": platform.machine(),
            "processor": platform.processor() or None,
            "python": platform.python_version(),
        },
        "results": {},
    }

    # Setup cost (one-time)
    results["results"]["setup_cost_ms"] = measure_setup_cost(cfg, config_overrides)

    # Steady-state per-frame
    results["results"]["steady_state"] = bench_steady_state(
        cfg, warmup_frames, measured_frames, config_overrides, external_medium
    )

    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="PyMordial Core CPU benchmark (corrected)")
    parser.add_argument("--preset", choices=list(PRESETS), default="CORE_MEDIUM")
    parser.add_argument("--warmup", type=int, default=60)
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        help="Override a RenderConfig field (repeatable, e.g. --set temporal_upscale_enabled=true)",
    )
    parser.add_argument(
        "--external-medium",
        action="store_true",
        help="Register a TEST-ONLY external volumetric medium to exercise the registry->GPU path",
    )
    args = parser.parse_args()

    results = run_benchmark(
        args.preset,
        args.warmup,
        args.frames,
        args.output,
        args.set,
        args.external_medium,
    )
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
