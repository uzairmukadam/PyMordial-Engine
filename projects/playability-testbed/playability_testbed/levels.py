"""Playability testbed level layouts.

Level A is the PyMordial "Test Hub": a single arena with dedicated zones
arranged around the original playability area:

    north       SSRT lab (GI / AO / SSR / refraction)
    north-east  Volumetric fog zone
    north-west  Particle emitter zone
    west        Materials gallery (metallic x roughness, emissive, unlit, POM)
    east        Shadow cascade / PCSS lab
    south-east  Camera obstruction lab
    south       Movement / playability area (ramps, platforms, walkway)
    south-west  Physics / dynamic crate zone

Level B is the small transition-test level.
"""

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
    # Optional material hints used by the testbed.
    metallic: float = 0.05
    roughness: float = 0.72
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)
    transmission: float = 0.0
    ior: float = 1.5
    thickness: float = 0.0
    shading_model: str = "standard_pbr"
    displacement_mode: str = "none"
    height_scale: float = 0.08
    # Behaviour flags.
    collide: bool = True
    cast_shadow: bool = True
    receive_shadow: bool = True
    dynamic: bool = False
    # Mesh shape: "box" or "sphere".
    shape: str = "box"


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

    blocks: list[GeometryBlock] = []

    def add(
        name: str,
        position: tuple[float, float, float],
        half: tuple[float, float, float],
        *,
        rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        tint: tuple[float, float, float, float] = (0.5, 0.5, 0.5, 1.0),
        metallic: float = 0.05,
        roughness: float = 0.72,
        emissive: tuple[float, float, float] = (0.0, 0.0, 0.0),
        transmission: float = 0.0,
        ior: float = 1.5,
        thickness: float = 0.0,
        shading_model: str = "standard_pbr",
        displacement_mode: str = "none",
        height_scale: float = 0.08,
        collide: bool = True,
        cast_shadow: bool = True,
        receive_shadow: bool = True,
        dynamic: bool = False,
        shape: str = "box",
    ) -> None:
        blocks.append(
            GeometryBlock(
                name=name,
                position=position,
                half_size=half,
                rotation=rotation,
                tint=tint,
                metallic=metallic,
                roughness=roughness,
                emissive=emissive,
                transmission=transmission,
                ior=ior,
                thickness=thickness,
                shading_model=shading_model,
                displacement_mode=displacement_mode,
                height_scale=height_scale,
                collide=collide,
                cast_shadow=cast_shadow,
                receive_shadow=receive_shadow,
                dynamic=dynamic,
                shape=shape,
            )
        )

    # ------------------------------------------------------------------ ground
    add(
        "flat_ground",
        (0.0, -0.25, 0.0),
        (45.0, 0.25, 45.0),
        tint=(0.25, 0.55, 0.25, 1.0),
    )

    # ------------------------------------------------- movement / playability
    add("head_on_wall", (5.0, 1.0, 4.0), (1.0, 1.0, 4.0), tint=(0.55, 0.25, 0.25, 1.0))
    add("corner_a", (8.0, 1.0, -2.0), (2.0, 1.0, 1.0), tint=(0.65, 0.35, 0.25, 1.0))
    add("corner_b", (8.0, 1.0, -5.0), (1.0, 1.0, 2.0), tint=(0.65, 0.35, 0.25, 1.0))
    add(
        "shallow_ramp",
        (-4.0, 0.45, 6.0),
        (2.5, 0.18, 5.0),
        rotation=(np.sin(-0.12), 0.0, 0.0, np.cos(-0.12)),
        tint=(0.35, 0.35, 0.75, 1.0),
    )
    add(
        "medium_ramp",
        (-4.0, 1.25, 0.5),
        (2.5, 0.18, 5.0),
        rotation=(np.sin(-0.27), 0.0, 0.0, np.cos(-0.27)),
        tint=(0.45, 0.45, 0.85, 1.0),
    )
    add(
        "raised_platform",
        (-8.0, 2.0, -8.0),
        (4.0, 0.25, 4.0),
        tint=(0.75, 0.65, 0.25, 1.0),
        metallic=0.75,
        roughness=0.25,
    )
    add("gap_left", (-1.0, -0.25, -8.0), (2.5, 0.25, 2.0), tint=(0.25, 0.55, 0.25, 1.0))
    add("gap_right", (-7.0, -0.25, -8.0), (2.5, 0.25, 2.0), tint=(0.25, 0.55, 0.25, 1.0))
    add(
        "narrow_walkway",
        (8.0, 0.05, 10.0),
        (0.65, 0.25, 5.0),
        tint=(0.75, 0.75, 0.25, 1.0),
        metallic=0.75,
        roughness=0.25,
    )
    add(
        "camera_obstruction",
        (3.0, 1.5, -5.0),
        (0.35, 1.5, 0.35),
        tint=(0.85, 0.35, 0.75, 1.0),
    )

    # Small stair flight for locomotion testing.
    add("stairs_1", (-8.0, 0.2, 18.0), (1.5, 0.2, 0.5), tint=(0.5, 0.5, 0.65, 1.0))
    add("stairs_2", (-8.0, 0.4, 17.0), (1.5, 0.4, 0.5), tint=(0.5, 0.5, 0.65, 1.0))
    add("stairs_3", (-8.0, 0.6, 16.0), (1.5, 0.6, 0.5), tint=(0.5, 0.5, 0.65, 1.0))

    # ----------------------------------------------- camera obstruction zone
    add("camera_pillar_a", (18.0, 2.0, 18.0), (0.4, 2.0, 0.4), tint=(0.6, 0.6, 0.7, 1.0))
    add("camera_pillar_b", (22.0, 2.0, 20.0), (0.4, 2.0, 0.4), tint=(0.6, 0.6, 0.7, 1.0))
    add("camera_pillar_c", (26.0, 2.0, 18.0), (0.4, 2.0, 0.4), tint=(0.6, 0.6, 0.7, 1.0))
    add("camera_wall_a", (25.0, 1.5, 26.0), (3.0, 1.5, 0.4), tint=(0.7, 0.6, 0.5, 1.0))
    add("camera_wall_b", (22.0, 1.5, 23.0), (0.4, 1.5, 3.0), tint=(0.7, 0.6, 0.5, 1.0))

    # ------------------------------------------------------------ shadow lab
    add("shadow_caster_near", (32.0, 1.5, -6.0), (1.5, 1.5, 1.5), tint=(0.9, 0.25, 0.2, 1.0))
    add("shadow_caster_mid", (32.0, 1.5, -14.0), (1.5, 1.5, 1.5), tint=(0.95, 0.6, 0.15, 1.0))
    add("shadow_caster_far", (32.0, 1.5, -24.0), (1.5, 1.5, 1.5), tint=(0.2, 0.7, 0.95, 1.0))
    add("shadow_caster_elevated", (26.0, 4.0, -12.0), (1.2, 1.2, 1.2), tint=(0.85, 0.85, 0.9, 1.0))
    add("shadow_receiver_wall", (38.0, 2.0, -16.0), (0.4, 2.0, 12.0), tint=(0.7, 0.7, 0.75, 1.0))
    add("shadow_post", (26.0, 0.5, -12.0), (0.2, 0.5, 0.2), tint=(0.4, 0.4, 0.4, 1.0))

    # ------------------------------------------------------------- SSRT lab
    add(
        "ssrt_floor",
        (0.0, 0.05, -24.0),
        (8.0, 0.05, 8.0),
        tint=(0.72, 0.72, 0.75, 1.0),
        metallic=0.9,
        roughness=0.12,
    )
    add("ssrt_back_wall", (0.0, 2.0, -37.0), (12.0, 2.0, 0.5), tint=(0.62, 0.62, 0.66, 1.0))
    add("ssrt_wall_left", (-12.0, 2.0, -26.0), (0.5, 2.0, 10.0), tint=(0.62, 0.62, 0.66, 1.0))
    add("ssrt_wall_right", (12.0, 2.0, -26.0), (0.5, 2.0, 10.0), tint=(0.62, 0.62, 0.66, 1.0))
    add(
        "ssrt_glass_panel",
        (0.0, 1.5, -18.0),
        (1.6, 1.4, 0.08),
        tint=(0.85, 0.95, 1.0, 1.0),
        transmission=0.9,
        ior=1.5,
        thickness=0.25,
        roughness=0.05,
        metallic=0.0,
    )
    add(
        "ssrt_glass_sphere",
        (3.6, 1.1, -18.0),
        (0.9, 0.9, 0.9),
        tint=(0.85, 0.95, 1.0, 1.0),
        transmission=0.9,
        ior=1.5,
        thickness=0.9,
        roughness=0.05,
        metallic=0.0,
        collide=False,
        shape="sphere",
    )
    add("ssrt_behind_glass", (0.0, 1.0, -20.5), (0.8, 0.8, 0.2), tint=(0.95, 0.55, 0.15, 1.0))
    add("ssrt_behind_glass_stripe", (1.0, 1.4, -20.5), (0.5, 0.5, 0.2), tint=(0.2, 0.8, 0.95, 1.0))
    add(
        "ssrt_emitter_warm",
        (-4.0, 1.3, -27.0),
        (0.35, 0.5, 0.35),
        tint=(1.0, 0.95, 0.9, 1.0),
        emissive=(4.0, 2.4, 1.2),
        roughness=0.9,
    )
    add(
        "ssrt_emitter_cool",
        (4.0, 1.3, -27.0),
        (0.35, 0.5, 0.35),
        tint=(0.9, 0.95, 1.0, 1.0),
        emissive=(1.2, 2.4, 4.0),
        roughness=0.9,
    )
    add("ssrt_receiver_left", (-4.0, 1.0, -32.0), (1.0, 0.8, 0.2), tint=(0.85, 0.85, 0.85, 1.0))
    add("ssrt_receiver_right", (4.0, 1.0, -32.0), (1.0, 0.8, 0.2), tint=(0.85, 0.85, 0.85, 1.0))

    # ----------------------------------------------------- materials gallery
    for row, metallic in enumerate((0.0, 0.5, 1.0)):
        for col, roughness in enumerate((0.05, 0.25, 0.55, 0.9)):
            add(
                f"mat_m{int(round(metallic * 100))}_r{int(round(roughness * 100))}",
                (-32.0 + row * 4.0, 0.6, -10.0 + col * 4.0),
                (0.6, 0.6, 0.6),
                tint=(0.75, 0.75, 0.78, 1.0),
                metallic=metallic,
                roughness=roughness,
            )
    add(
        "mat_emissive",
        (-20.0, 0.6, 6.0),
        (0.6, 0.6, 0.6),
        tint=(1.0, 0.9, 0.8, 1.0),
        emissive=(3.0, 2.2, 1.4),
        roughness=0.9,
    )
    add(
        "mat_unlit",
        (-24.0, 0.6, 6.0),
        (0.6, 0.6, 0.6),
        tint=(0.2, 0.9, 0.4, 1.0),
        shading_model="unlit",
    )
    add(
        "mat_glass_cube",
        (-28.0, 0.6, 6.0),
        (0.6, 0.6, 0.6),
        tint=(0.85, 0.95, 1.0, 1.0),
        transmission=0.9,
        ior=1.5,
        thickness=0.5,
        roughness=0.05,
        metallic=0.0,
    )
    add(
        "mat_pom_plane",
        (-24.0, 0.05, -16.0),
        (2.5, 0.05, 2.5),
        tint=(0.7, 0.7, 0.7, 1.0),
        displacement_mode="pom",
        height_scale=0.1,
        roughness=0.6,
    )

    # ----------------------------------------------------- volumetric zone
    add("volumetric_pillar_a", (20.0, 2.0, -20.0), (0.4, 2.0, 0.4), tint=(0.6, 0.65, 0.7, 1.0))
    add("volumetric_pillar_b", (26.0, 2.0, -24.0), (0.4, 2.0, 0.4), tint=(0.6, 0.65, 0.7, 1.0))
    add("volumetric_pillar_c", (30.0, 2.0, -19.0), (0.4, 2.0, 0.4), tint=(0.6, 0.65, 0.7, 1.0))

    # ------------------------------------------------------- particle zone
    add("particle_pedestal", (-24.0, 0.25, -26.0), (1.5, 0.25, 1.5), tint=(0.35, 0.4, 0.5, 1.0))

    # --------------------------------------------------------- physics zone
    add("physics_ramp", (-24.0, 0.4, 20.0), (2.0, 0.15, 4.0), tint=(0.4, 0.55, 0.45, 1.0))
    add(
        "crate_a",
        (-24.0, 0.5, 14.0),
        (0.5, 0.5, 0.5),
        tint=(0.8, 0.6, 0.3, 1.0),
        dynamic=True,
    )
    add(
        "crate_b",
        (-23.0, 1.5, 14.0),
        (0.5, 0.5, 0.5),
        tint=(0.8, 0.6, 0.3, 1.0),
        dynamic=True,
    )
    add(
        "crate_c",
        (-25.0, 0.5, 14.5),
        (0.5, 0.5, 0.5),
        tint=(0.75, 0.55, 0.35, 1.0),
        dynamic=True,
    )

    return LevelLayout(level, tuple(blocks))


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
