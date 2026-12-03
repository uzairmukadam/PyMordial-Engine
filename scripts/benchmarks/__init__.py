"""PyMordial Core benchmark package.

Provides deterministic Core workload generators, CPU micro/workload benchmarks,
an integrated realistic Core CPU benchmark, and statistics helpers.

All workloads use only public Engine Core APIs and require no production Module
or Game Project.
"""

from __future__ import annotations

from .workloads import (
    CORE_HEAVY,
    CORE_LIGHT,
    CORE_MEDIUM,
    CORE_STRESS,
    WorkloadConfig,
    create_ecs_workload,
    create_integrated_core_workload,
    create_lighting_workload,
    create_physics_workload,
    create_render_workload,
)

__all__ = [
    "CORE_LIGHT",
    "CORE_MEDIUM",
    "CORE_HEAVY",
    "CORE_STRESS",
    "WorkloadConfig",
    "create_ecs_workload",
    "create_physics_workload",
    "create_render_workload",
    "create_lighting_workload",
    "create_integrated_core_workload",
]
