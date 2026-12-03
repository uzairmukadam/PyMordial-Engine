"""Deterministic Core workload generators for Stage D1 benchmarking.

All workloads use only public Engine Core APIs and require no production Module
or Game Project. Workloads are seeded for reproducibility.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from engine.app.config import ProjectConfig
from engine.app.project_app import ProjectApp
from engine.camera.camera import VirtualCamera
from engine.core.ecs import EntityManager
from engine.gfx.quality_presets import RenderConfig, get_quality_preset
from engine.physics.rapier_world import PhysicsManager


@dataclass(slots=True)
class WorkloadConfig:
    """Configuration for a Core workload preset."""

    name: str
    static_entities: int
    dynamic_entities: int
    point_lights: int
    spot_lights: int
    raycasts: int
    frames: int
    seed: int = 42


# Preset workload sizes chosen based on evidence from the current Engine and
# typical hardware. CORE_MEDIUM is the primary Stage D regression workload.
CORE_LIGHT = WorkloadConfig(
    name="CORE_LIGHT",
    static_entities=64,
    dynamic_entities=16,
    point_lights=8,
    spot_lights=4,
    raycasts=16,
    frames=60,
)
CORE_MEDIUM = WorkloadConfig(
    name="CORE_MEDIUM",
    static_entities=256,
    dynamic_entities=64,
    point_lights=32,
    spot_lights=16,
    raycasts=64,
    frames=120,
)
CORE_HEAVY = WorkloadConfig(
    name="CORE_HEAVY",
    static_entities=1024,
    dynamic_entities=256,
    point_lights=128,
    spot_lights=64,
    raycasts=256,
    frames=180,
)
CORE_STRESS = WorkloadConfig(
    name="CORE_STRESS",
    static_entities=4096,
    dynamic_entities=1024,
    point_lights=256,
    spot_lights=128,
    raycasts=1024,
    frames=60,
)

_SHAPES = ("cube", "sphere", "cylinder", "cone", "capsule", "plane")


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def create_ecs_workload(ecs: EntityManager, cfg: WorkloadConfig) -> dict[str, int]:
    """Creates a deterministic ECS workload: static + dynamic entities.

    Returns a dict with entity counts for verification.
    """
    rng = _rng(cfg.seed)
    static_ids: list[int] = []
    dynamic_ids: list[int] = []

    for i in range(cfg.static_entities):
        pos = (
            float(rng.uniform(-20.0, 20.0)),
            float(rng.uniform(0.0, 10.0)),
            float(rng.uniform(-20.0, 20.0)),
        )
        color = (
            float(rng.uniform(0.0, 1.0)),
            float(rng.uniform(0.0, 1.0)),
            float(rng.uniform(0.0, 1.0)),
        )
        eid = ecs.create_entity(
            position=pos,
            color=color,
            roughness=float(rng.uniform(0.0, 1.0)),
            metallic=float(rng.uniform(0.0, 1.0)),
            is_static=True,
        )
        static_ids.append(eid)

    for i in range(cfg.dynamic_entities):
        pos = (
            float(rng.uniform(-20.0, 20.0)),
            float(rng.uniform(0.0, 10.0)),
            float(rng.uniform(-20.0, 20.0)),
        )
        color = (
            float(rng.uniform(0.0, 1.0)),
            float(rng.uniform(0.0, 1.0)),
            float(rng.uniform(0.0, 1.0)),
        )
        eid = ecs.create_entity(
            position=pos,
            color=color,
            roughness=float(rng.uniform(0.0, 1.0)),
            metallic=float(rng.uniform(0.0, 1.0)),
            is_static=False,
        )
        dynamic_ids.append(eid)

    return {
        "static_entities": len(static_ids),
        "dynamic_entities": len(dynamic_ids),
        "total_entities": len(static_ids) + len(dynamic_ids),
    }


def create_physics_workload(
    ecs: EntityManager,
    physics: PhysicsManager,
    cfg: WorkloadConfig,
) -> dict[str, int]:
    """Creates a deterministic physics workload: bodies + colliders + raycasts.

    Returns a dict with body/collider/raycast counts.
    """
    rng = _rng(cfg.seed + 1)
    body_ids: list[int] = []

    # Static bodies (ground-like)
    for i in range(cfg.static_entities // 4):
        eid = ecs.create_entity(
            position=(float(rng.uniform(-30.0, 30.0)), -0.5, float(rng.uniform(-30.0, 30.0))),
            scale=(4.0, 0.5, 4.0),
            color=(0.2, 0.2, 0.2),
            is_static=True,
        )
        physics.create_body(eid, body_type="fixed")
        physics.attach_box_collider(eid, half_x=2.0, half_y=0.25, half_z=2.0)
        body_ids.append(eid)

    # Dynamic bodies
    for i in range(cfg.dynamic_entities // 2):
        eid = ecs.create_entity(
            position=(float(rng.uniform(-15.0, 15.0)), float(rng.uniform(1.0, 8.0)), float(rng.uniform(-15.0, 15.0))),
            scale=(0.5, 0.5, 0.5),
            color=(0.8, 0.8, 0.8),
            is_static=False,
        )
        physics.create_body(eid, body_type="dynamic")
        physics.attach_box_collider(eid, half_x=0.25, half_y=0.25, half_z=0.25)
        body_ids.append(eid)

    # Deterministic raycasts
    ray_hits = 0
    for i in range(cfg.raycasts):
        origin = (
            float(rng.uniform(-10.0, 10.0)),
            float(rng.uniform(5.0, 15.0)),
            float(rng.uniform(-10.0, 10.0)),
        )
        direction = (
            float(rng.uniform(-1.0, 1.0)),
            float(rng.uniform(-1.0, 1.0)),
            float(rng.uniform(-1.0, 1.0)),
        )
        # Normalize direction
        length = math.sqrt(sum(d * d for d in direction)) or 1.0
        direction = tuple(d / length for d in direction)
        try:
            hit = physics.world.raycast(origin, direction, max_distance=50.0)
            if hit is not None:
                ray_hits += 1
        except Exception:
            # Raycast API may vary; count as no-hit for determinism
            pass

    return {
        "static_bodies": cfg.static_entities // 4,
        "dynamic_bodies": cfg.dynamic_entities // 2,
        "total_bodies": len(body_ids),
        "raycasts": cfg.raycasts,
        "ray_hits": ray_hits,
    }


def create_render_workload(
    app: ProjectApp,
    cfg: WorkloadConfig,
) -> dict[str, int]:
    """Creates a deterministic render workload: camera + lights + draw batches.

    Returns a dict with camera/light/draw-batch counts.
    """
    # Camera
    camera = VirtualCamera(position=(0.0, 10.0, 20.0), target=(0.0, 0.0, 0.0), fov=60.0)
    app.camera_manager.register_camera("bench", camera, make_active=True)

    # Lights
    rng = _rng(cfg.seed + 2)
    for i in range(cfg.point_lights):
        app.pipeline.add_point_light(
            position=(
                float(rng.uniform(-15.0, 15.0)),
                float(rng.uniform(2.0, 10.0)),
                float(rng.uniform(-15.0, 15.0)),
            ),
            radius=float(rng.uniform(5.0, 20.0)),
            color=(1.0, 1.0, 1.0),
            intensity=float(rng.uniform(1.0, 4.0)),
        )
    for i in range(cfg.spot_lights):
        app.pipeline.add_spot_light(
            position=(
                float(rng.uniform(-15.0, 15.0)),
                float(rng.uniform(2.0, 10.0)),
                float(rng.uniform(-15.0, 15.0)),
            ),
            direction=(0.0, -1.0, 0.0),
            radius=float(rng.uniform(10.0, 25.0)),
            color=(1.0, 1.0, 1.0),
            intensity=float(rng.uniform(2.0, 6.0)),
        )

    return {
        "cameras": 1,
        "point_lights": cfg.point_lights,
        "spot_lights": cfg.spot_lights,
    }


def create_lighting_workload(
    pipeline,
    cfg: WorkloadConfig,
) -> dict[str, int]:
    """Prepares clustered-lighting CPU state for a representative light count.

    Returns a dict with light counts.
    """
    lights_pass = pipeline.lights_pass
    lights_pass.clear()

    rng = _rng(cfg.seed + 3)
    for i in range(cfg.point_lights):
        lights_pass.add_light(
            position=(
                float(rng.uniform(-20.0, 20.0)),
                float(rng.uniform(1.0, 12.0)),
                float(rng.uniform(-20.0, 20.0)),
            ),
            radius=float(rng.uniform(5.0, 20.0)),
            color=(1.0, 1.0, 1.0),
            intensity=float(rng.uniform(1.0, 4.0)),
        )
    for i in range(cfg.spot_lights):
        lights_pass.add_spot_light(
            position=(
                float(rng.uniform(-20.0, 20.0)),
                float(rng.uniform(1.0, 12.0)),
                float(rng.uniform(-20.0, 20.0)),
            ),
            direction=(0.0, -1.0, 0.0),
            radius=float(rng.uniform(10.0, 25.0)),
            color=(1.0, 1.0, 1.0),
            intensity=float(rng.uniform(2.0, 6.0)),
        )

    return {
        "point_lights": len(lights_pass.lights),
        "spot_lights": len(lights_pass.spot_lights),
    }


def create_integrated_core_workload(
    app: ProjectApp,
    cfg: WorkloadConfig,
) -> dict[str, int]:
    """Creates one deterministic game-like Core workload using only Core APIs.

    Exercises: static/dynamic entities, ECS transforms, physics bodies, physics
    stepping, Physics->ECS sync, lights, culling, render preparation, buffer
    uploads, renderer submission, representative SSRT configuration.

    Returns a dict with workload metadata.
    """
    ecs = app.ecs
    physics = app.physics
    pipeline = app.pipeline

    # ECS workload
    ecs_info = create_ecs_workload(ecs, cfg)

    # Physics workload
    physics_info = create_physics_workload(ecs, physics, cfg)

    # Render workload (camera + lights)
    render_info = create_render_workload(app, cfg)

    # Mark static split after world generation so static entities upload once
    ecs.mark_static_split(ecs_info["static_entities"])

    # Step physics once and sync to ECS
    dt = 1.0 / 60.0
    physics.step_simulation(dt)
    physics.sync_to_ecs(ecs)

    # Prepare clustered lighting CPU state
    lighting_info = create_lighting_workload(pipeline, cfg)

    return {
        "ecs": ecs_info,
        "physics": physics_info,
        "render": render_info,
        "lighting": lighting_info,
        "total_entities": ecs_info["total_entities"],
        "total_lights": render_info["point_lights"] + render_info["spot_lights"],
    }


def apply_render_overrides(
    quality_cfg: RenderConfig,
    overrides: list[str] | None,
) -> RenderConfig:
    """Applies KEY=VALUE overrides to a RenderConfig in place.

    Types are coerced using the dataclass field annotations. Because
    ``from __future__ import annotations`` is active, annotations are strings
    and must be normalized before comparison.
    """
    for override in overrides or []:
        if "=" not in override:
            raise SystemExit(f"--set requires KEY=VALUE, got {override!r}")
        key, value = override.split("=", 1)
        if key not in quality_cfg.__dataclass_fields__:
            raise SystemExit(f"Unknown RenderConfig field {key!r}")
        setattr(quality_cfg, key, _coerce_field(quality_cfg, key, value))
    return quality_cfg


def _coerce_field(target: Any, key: str, value: str) -> Any:
    """Coerces a string value to the annotated type of ``target.key``."""
    field_type = target.__dataclass_fields__[key].type
    if isinstance(field_type, str):
        field_type = field_type.strip("'\"")
    if field_type == "bool":
        return value.lower() in ("true", "1", "yes", "on")
    if field_type == "int":
        return int(value)
    if field_type == "float":
        return float(value)
    return value


def split_overrides(
    cfg: WorkloadConfig,
    overrides: list[str] | None,
) -> tuple[list[str], list[str]]:
    """Splits overrides into (workload_overrides, render_overrides).

    Workload fields are applied to the WorkloadConfig; everything else is
    forwarded to the RenderConfig. Unknown keys are rejected here so the
    error names the offending field.
    """
    workload_overrides: list[str] = []
    render_overrides: list[str] = []
    render_fields = RenderConfig.__dataclass_fields__
    for override in overrides or []:
        if "=" not in override:
            raise SystemExit(f"--set requires KEY=VALUE, got {override!r}")
        key = override.split("=", 1)[0]
        if key in cfg.__dataclass_fields__:
            workload_overrides.append(override)
        elif key in render_fields:
            render_overrides.append(override)
        else:
            raise SystemExit(f"Unknown config field {key!r}")
    return workload_overrides, render_overrides


def apply_workload_overrides(
    cfg: WorkloadConfig,
    overrides: list[str] | None,
) -> WorkloadConfig:
    """Applies KEY=VALUE overrides to a WorkloadConfig in place."""
    for override in overrides or []:
        key, value = override.split("=", 1)
        setattr(cfg, key, _coerce_field(cfg, key, value))
    return cfg


def build_app(
    cfg: WorkloadConfig,
    headless: bool = True,
    config_overrides: list[str] | None = None,
) -> ProjectApp:
    """Builds a headless ProjectApp configured for benchmarking."""
    quality_cfg = get_quality_preset("low")
    # Headroom must cover the ECS workload plus the extra entities created by
    # the physics workload (static//4 fixed bodies + dynamic//2 dynamic bodies).
    physics_extra = cfg.static_entities // 4 + cfg.dynamic_entities // 2
    quality_cfg.max_entities = max(
        4096,
        cfg.static_entities + cfg.dynamic_entities + physics_extra + 256,
    )
    apply_render_overrides(quality_cfg, config_overrides)

    project_cfg = ProjectConfig(
        title="PyMordial Core Benchmark",
        width=1280,
        height=720,
        quality_preset="low",
        enable_debug=False,
        headless=headless,
        max_entities=quality_cfg.max_entities,
        vsync=False,
    )
    app = ProjectApp(project_cfg)
    app.pipeline.apply_config(quality_cfg)
    return app


__all__ = [
    "WorkloadConfig",
    "CORE_LIGHT",
    "CORE_MEDIUM",
    "CORE_HEAVY",
    "CORE_STRESS",
    "create_ecs_workload",
    "create_physics_workload",
    "create_render_workload",
    "create_lighting_workload",
    "create_integrated_core_workload",
    "apply_render_overrides",
    "build_app",
]
