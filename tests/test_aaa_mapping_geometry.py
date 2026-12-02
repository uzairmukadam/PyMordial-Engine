"""Tests for AAA Mapping Geometry: Architectural Brushes, Custom Meshes, and Compound Colliders."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from engine.app.config import ProjectConfig
from engine.app.project_app import ProjectApp
from engine.assets.mesh_format import build_pm_mesh
from engine.assets.mesh_registry import get_mesh_registry
from engine.physics.character_motor import CharacterMotor, CharacterMotorConfig
from engine.world.mapping.schema import (
    CollisionDef,
    EntityDef,
    SectorDef,
    SubColliderDef,
    TransformDef,
    VisualDef,
)
from engine.world.mapping.sector import SectorInstance


@pytest.fixture
def headless_app() -> ProjectApp:
    cfg = ProjectConfig(
        headless=True,
        enable_debug=False,
        max_entities=1000,
        atmosphere_enabled=False,
        particles_enabled=False,
    )
    app = ProjectApp(cfg)
    yield app
    get_mesh_registry().clear()


def test_architectural_primitives_in_megabuffer_and_ecs(headless_app: ProjectApp) -> None:
    """Verifies all architectural brushes are baked in MegaBuffer and batched by ECS."""
    app = headless_app
    shapes = ("ramp", "stairs", "pyramid", "prism", "arch", "pipe")

    entities = [
        EntityDef(
            id=f"arch_{s}",
            transform=TransformDef(position=(float(i * 4), 1.0, 0.0), scale=(2.0, 2.0, 2.0)),
            visual=VisualDef(shape=s),
        )
        for i, s in enumerate(shapes)
    ]
    sector = SectorInstance(sector_def=SectorDef(name="arch_sector", entities=entities))
    sector.activate(app)

    mega = app.pipeline.mega_buffer
    for s in shapes:
        assert s in mega.allocations, f"Missing MegaBuffer allocation for '{s}'"
        alloc = mega.allocations[s]
        assert alloc.vertex_count > 0
        assert alloc.index_count > 0

    batch_shapes = {b[0] for b in app.ecs.mesh_draw_batches}
    for s in shapes:
        assert s in batch_shapes, f"Missing ECS draw batch for '{s}'"


def test_custom_obj_and_pm_mesh_mapping_instancing(headless_app: ProjectApp, tmp_path: Path) -> None:
    """Verifies loading both .obj and .pm_mesh assets via VisualDef.mesh_path in a map sector."""
    app = headless_app

    # 1. Create a simple tetrahedron .obj file
    obj_path = tmp_path / "monolith.obj"
    obj_path.write_text(
        "\n".join(
            [
                "v -1.0 -1.0 1.0",
                "v 1.0 -1.0 1.0",
                "v 0.0 -1.0 -1.0",
                "v 0.0 2.0 0.0",
                "vt 0.0 0.0",
                "vt 1.0 0.0",
                "vt 0.5 1.0",
                "f 1/1 2/2 4/3",
                "f 2/1 3/2 4/3",
                "f 3/1 1/2 4/3",
                "f 1/1 3/2 2/3",
            ]
        ),
        encoding="utf-8",
    )

    # 2. Create a binary .pm_mesh file
    pm_path = tmp_path / "custom_box.pm_mesh"
    pos = np.array([[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]], dtype=np.float32)
    nrm = np.array([[0.0, 0.0, 1.0]] * 4, dtype=np.float32)
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    tan = np.array([[1.0, 0.0, 0.0]] * 4, dtype=np.float32)
    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    build_pm_mesh(pos, nrm, uvs, tan, idx).save(pm_path)

    sector = SectorInstance(
        sector_def=SectorDef(
            name="custom_mesh_sector",
            entities=[
                EntityDef(
                    id="obj_monolith",
                    transform=TransformDef(position=(0.0, 1.0, 0.0), scale=(1.0, 1.0, 1.0)),
                    visual=VisualDef(shape="cube", mesh_path=str(obj_path)),
                ),
                EntityDef(
                    id="pm_panel",
                    transform=TransformDef(position=(5.0, 1.0, 0.0), scale=(2.0, 2.0, 2.0)),
                    visual=VisualDef(shape="cube", mesh_path=str(pm_path)),
                ),
            ],
        )
    )
    sector.activate(app)

    obj_node = sector.find_entity("obj_monolith")
    pm_node = sector.find_entity("pm_panel")
    assert obj_node is not None and obj_node.ecs_id is not None
    assert pm_node is not None and pm_node.ecs_id is not None

    # Verify both custom meshes were uploaded to MegaBuffer and appear in ECS draw batches
    batch_names = {b[0] for b in app.ecs.mesh_draw_batches}
    assert any("monolith.obj" in name for name in batch_names)
    assert any("custom_box.pm_mesh" in name for name in batch_names)
    for name in batch_names:
        if "monolith.obj" in name or "custom_box.pm_mesh" in name:
            assert name in app.pipeline.mega_buffer.allocations


def test_ramp_auto_derived_slope_walkable_by_character(headless_app: ProjectApp) -> None:
    """Verifies a ramp entity auto-derives an angled collider that CharacterMotor walks up smoothly."""
    app = headless_app
    dt = 1.0 / 60.0

    # Floor + Ramp rising from z=+4 (y=0) to z=-4 (y=2)
    floor_def = EntityDef(
        id="floor",
        transform=TransformDef(position=(0.0, -0.5, 0.0), scale=(20.0, 1.0, 20.0)),
        visual=VisualDef(shape="cube"),
    )
    ramp_def = EntityDef(
        id="walk_ramp",
        transform=TransformDef(position=(0.0, 1.0, 0.0), scale=(4.0, 2.0, 8.0)),
        visual=VisualDef(shape="ramp"),
    )
    sector = SectorInstance(sector_def=SectorDef(name="ramp_sector", entities=[floor_def, ramp_def]))
    sector.activate(app)

    # Spawn player at base of ramp (z = 4.5, y = 0.91) and walk forward (-Z)
    player_id = app.ecs.create_entity(shape="capsule", position=(0.0, 0.91, 4.5))
    motor = CharacterMotor(
        player_id,
        app.physics,
        app.ecs,
        config=CharacterMotorConfig(capsule_half_height=0.55, capsule_radius=0.35, walk_speed=6.0, max_slope_deg=45.0),
        initial_position=(0.0, 0.91, 4.5),
    )

    for _ in range(5):
        motor.update(dt, (0.0, 0.0))
        app.physics.step_simulation(dt)

    start_y = motor.position[1]
    for _ in range(60):
        motor.update(dt, (1.0, 0.0))
        app.physics.step_simulation(dt)

    # Player must have climbed noticeably up the ramp
    assert motor.position[1] > start_y + 0.5
    assert motor.position[2] < 2.0


def test_arch_compound_collider_walkthrough(headless_app: ProjectApp) -> None:
    """Verifies an arch entity auto-derives a compound hollow collider allowing walk-through in the center."""
    app = headless_app
    dt = 1.0 / 60.0

    floor_def = EntityDef(
        id="floor",
        transform=TransformDef(position=(0.0, -0.5, 0.0), scale=(20.0, 1.0, 20.0)),
        visual=VisualDef(shape="cube"),
    )
    arch_def = EntityDef(
        id="gateway_arch",
        transform=TransformDef(position=(0.0, 2.5, 0.0), scale=(6.0, 5.0, 1.0)),
        visual=VisualDef(shape="arch"),
    )
    sector = SectorInstance(sector_def=SectorDef(name="arch_walk_sector", entities=[floor_def, arch_def]))
    sector.activate(app)

    arch_node = sector.find_entity("gateway_arch")
    assert arch_node is not None
    assert len(arch_node.compound_body_ids) == 3

    # Player walks straight through the center opening (x=0) from z=+3 to z=-3
    player_id = app.ecs.create_entity(shape="capsule", position=(0.0, 0.91, 3.0))
    motor = CharacterMotor(
        player_id,
        app.physics,
        app.ecs,
        config=CharacterMotorConfig(capsule_half_height=0.55, capsule_radius=0.35, walk_speed=6.0),
        initial_position=(0.0, 0.91, 3.0),
    )

    for _ in range(5):
        motor.update(dt, (0.0, 0.0))
        app.physics.step_simulation(dt)

    for _ in range(60):
        motor.update(dt, (1.0, 0.0))
        app.physics.step_simulation(dt)

    # Must have passed cleanly through the arch (z < -1.0)
    assert motor.position[2] < -1.0


def test_explicit_compound_collider_serialization_and_teardown(headless_app: ProjectApp) -> None:
    """Verifies SubColliderDef roundtrip serialization and clean teardown of compound bodies."""
    app = headless_app
    c_def = CollisionDef(
        enabled=True,
        body_type="fixed",
        shape="box",
        dimensions=(2.0, 2.0, 1.0),
        compound=[
            SubColliderDef(shape="box", offset=(-1.5, 0.0, 0.0), dimensions=(0.5, 2.0, 1.0)),
            SubColliderDef(shape="box", offset=(1.5, 0.0, 0.0), dimensions=(0.5, 2.0, 1.0)),
        ],
    )
    restored = CollisionDef.from_dict(c_def.to_dict())
    assert restored.compound is not None and len(restored.compound) == 2

    sector = SectorInstance(
        sector_def=SectorDef(
            name="compound_teardown",
            entities=[EntityDef(id="frame", visual=VisualDef(shape="cube"), collision=restored)],
        )
    )
    sector.activate(app)
    node = sector.find_entity("frame")
    assert node is not None and len(node.compound_body_ids) == 2
    sub_ids = list(node.compound_body_ids)

    sector.deactivate(app)
    for sid in sub_ids:
        assert not app.ecs.is_alive(sid)
