from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pymordial_level import Level, SpawnPoint


@dataclass(frozen=True, slots=True)
class GeometryBlock:
    name: str
    position: tuple[float, float, float]
    half_size: tuple[float, float, float]
    rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    tint: tuple[float, float, float, float] = (0.5, 0.5, 0.5, 1.0)


@dataclass(frozen=True, slots=True)
class LevelLayout:
    level: Level
    blocks: tuple[GeometryBlock, ...]


def build_level_a() -> LevelLayout:
    level = Level("a")
    level.add_spawn_point(SpawnPoint("start", position=(0.0, 1.2, 12.0)))
    level.add_spawn_point(
        SpawnPoint("checkpoint_01", position=(-8.0, 3.0, -8.0))
    )
    blocks = (
        GeometryBlock("flat_ground", (0.0, -0.25, 0.0), (10.0, 0.25, 15.0), tint=(0.25, 0.55, 0.25, 1.0)),
        GeometryBlock("head_on_wall", (5.0, 1.0, 4.0), (1.0, 1.0, 4.0), tint=(0.55, 0.25, 0.25, 1.0)),
        GeometryBlock("corner_a", (8.0, 1.0, -2.0), (2.0, 1.0, 1.0), tint=(0.65, 0.35, 0.25, 1.0)),
        GeometryBlock("corner_b", (8.0, 1.0, -5.0), (1.0, 1.0, 2.0), tint=(0.65, 0.35, 0.25, 1.0)),
        GeometryBlock(
            "shallow_ramp",
            (-4.0, 0.45, 6.0),
            (2.5, 0.18, 5.0),
            (np.sin(-0.12), 0.0, 0.0, np.cos(-0.12)),
            tint=(0.35, 0.35, 0.75, 1.0),
        ),
        GeometryBlock(
            "medium_ramp",
            (-4.0, 1.25, 0.5),
            (2.5, 0.18, 5.0),
            (np.sin(-0.27), 0.0, 0.0, np.cos(-0.27)),
            tint=(0.45, 0.45, 0.85, 1.0),
        ),
        GeometryBlock("raised_platform", (-8.0, 2.0, -8.0), (4.0, 0.25, 4.0), tint=(0.75, 0.65, 0.25, 1.0)),
        GeometryBlock("gap_left", (-1.0, -0.25, -8.0), (2.5, 0.25, 2.0), tint=(0.25, 0.55, 0.25, 1.0)),
        GeometryBlock("gap_right", (-7.0, -0.25, -8.0), (2.5, 0.25, 2.0), tint=(0.25, 0.55, 0.25, 1.0)),
        GeometryBlock("narrow_walkway", (8.0, 0.05, 10.0), (0.65, 0.25, 5.0), tint=(0.75, 0.75, 0.25, 1.0)),
        GeometryBlock("camera_obstruction", (3.0, 1.5, -5.0), (0.35, 1.5, 0.35), tint=(0.85, 0.35, 0.75, 1.0)),
    )
    return LevelLayout(level, blocks)


def build_level_b() -> LevelLayout:
    level = Level("b")
    level.add_spawn_point(SpawnPoint("start", position=(0.0, 1.2, 0.0)))
    blocks = (
        GeometryBlock("level_b_ground", (0.0, -0.25, 0.0), (7.0, 0.25, 7.0), tint=(0.25, 0.35, 0.75, 1.0)),
        GeometryBlock("level_b_platform", (4.0, 1.0, -4.0), (3.0, 0.25, 3.0), tint=(0.75, 0.25, 0.65, 1.0)),
        GeometryBlock("level_b_wall", (-5.0, 1.0, 2.0), (0.5, 1.0, 5.0), tint=(0.85, 0.55, 0.25, 1.0)),
        GeometryBlock("level_b_marker", (0.0, 0.5, -5.0), (0.25, 0.5, 0.25), tint=(1.0, 0.85, 0.15, 1.0)),
    )
    return LevelLayout(level, blocks)
