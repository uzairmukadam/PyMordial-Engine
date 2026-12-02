"""Contiguous Flat Memory Tables and Entity Manager.

Provides zero-overhead, C-contiguous NumPy float32 storage for transforms,
physics state, and material parameters, mirroring directly into OpenGL SSBOs.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from engine.core.entity_pool import EntityPool
from engine.core.materials import (
    MAT_FLAG_VEHICLE_CHASSIS,
    MAT_FLAG_VEHICLE_WHEEL,
    DisplacementMode,
    MaterialRegistry,
    decode_mat_flags,
    encode_mat_flags,
)
from engine.core.math_utils import (
    batch_nlerp_and_compose_mat4,
    trs_to_mat4,
)
from engine.core.water import WaterProperties

ENTITY_SHAPES = (
    "cube",
    "sphere",
    "plane",
    "capsule",
    "cylinder",
    "cone",
    "water",
    "ramp",
    "stairs",
    "pyramid",
    "prism",
    "arch",
    "pipe",
)
_SHAPE_TO_INDEX = {name: index for index, name in enumerate(ENTITY_SHAPES)}
_SHAPE_HALF_EXTENTS = np.asarray(
    (
        (0.5, 0.5, 0.5),
        (1.0, 1.0, 1.0),
        (0.5, 0.0, 0.5),
        (0.4, 0.9, 0.4),
        (1.0, 0.5, 1.0),
        (0.5, 0.5, 0.5),
        (0.5, 0.0, 0.5),
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5),
    ),
    dtype=np.float32,
)


class TransformProxy:
    """Lightweight zero-allocation property proxy for entity transformation.

    Reads and writes directly into the underlying contiguous memory tables.
    """

    __slots__ = ("_mgr", "_entity_id")

    def __init__(self, mgr: EntityManager, entity_id: int) -> None:
        self._mgr = mgr
        self._entity_id = entity_id

    @property
    def entity_id(self) -> int:
        return self._entity_id

    @property
    def dense_index(self) -> int:
        idx = self._mgr.pool.get_dense_index(self._entity_id)
        if idx < 0:
            raise KeyError(f"Entity {self._entity_id} is no longer active.")
        return idx

    @property
    def position(self) -> np.ndarray:
        """Position [x, y, z] in world space."""
        return self._mgr.rigid_body_state[1, self.dense_index, 0:3]

    @position.setter
    def position(self, val: np.ndarray | tuple[float, float, float] | list[float]) -> None:
        idx = self.dense_index
        self._mgr.rigid_body_state[1, idx, 0:3] = val
        self._mgr.recompute_matrix(idx)

    @property
    def rotation(self) -> np.ndarray:
        """Rotation quaternion [x, y, z, w]."""
        return self._mgr.rigid_body_state[1, self.dense_index, 3:7]

    @rotation.setter
    def rotation(self, val: np.ndarray | tuple[float, float, float, float] | list[float]) -> None:
        idx = self.dense_index
        self._mgr.rigid_body_state[1, idx, 3:7] = val
        self._mgr.recompute_matrix(idx)

    @property
    def scale(self) -> np.ndarray:
        """Local scale [sx, sy, sz]."""
        return self._mgr.scales[self.dense_index]

    @scale.setter
    def scale(self, val: np.ndarray | tuple[float, float, float] | list[float]) -> None:
        idx = self.dense_index
        self._mgr.scales[idx] = val
        self._mgr.recompute_matrix(idx)

    @property
    def dimensions(self) -> np.ndarray:
        """Entity's local-space mesh dimensions after applying its scale."""
        idx = self.dense_index
        return self._mgr.local_half_extents[idx] * (2.0 * np.abs(self._mgr.scales[idx]))

    @dimensions.setter
    def dimensions(self, val: np.ndarray | tuple[float, float, float] | list[float]) -> None:
        self._mgr.set_entity_dimensions(self._entity_id, val)

    @property
    def size(self) -> np.ndarray:
        """Alias for dimensions."""
        return self.dimensions

    @size.setter
    def size(self, val: np.ndarray | tuple[float, float, float] | list[float]) -> None:
        self.dimensions = val

    @property
    def shape(self) -> str:
        return ENTITY_SHAPES[int(self._mgr.shape_ids[self.dense_index])]

    @shape.setter
    def shape(self, val: str) -> None:
        self._mgr.set_entity_shape(self._entity_id, val)

    @property
    def matrix(self) -> np.ndarray:
        """Direct 16 float32 slice into WorldTransforms."""
        return self._mgr.world_transforms[self.dense_index]

    @property
    def mesh_half_extents(self) -> np.ndarray:
        """Local mesh half-extents [hx, hy, hz] for AABB calculation."""
        return self._mgr.local_half_extents[self.dense_index]

    @mesh_half_extents.setter
    def mesh_half_extents(self, val: tuple[float, float, float] | np.ndarray) -> None:
        idx = self.dense_index
        self._mgr.local_half_extents[idx] = val
        self._mgr.recompute_matrix(idx)

    @property
    def material_data(self) -> np.ndarray:
        """Direct 8 float32 slice into MaterialData."""
        return self._mgr.material_data[self.dense_index]

    @property
    def color(self) -> np.ndarray:
        """Base color [R, G, B]."""
        return self._mgr.material_data[self.dense_index, 0:3]

    @color.setter
    def color(self, val: tuple[float, float, float] | list[float] | np.ndarray) -> None:
        self._mgr.material_data[self.dense_index, 0:3] = val

    @property
    def roughness(self) -> float:
        return float(self._mgr.material_data[self.dense_index, 3])

    @roughness.setter
    def roughness(self, val: float) -> None:
        self._mgr.material_data[self.dense_index, 3] = float(val)

    @property
    def metallic(self) -> float:
        return float(self._mgr.material_data[self.dense_index, 4])

    @metallic.setter
    def metallic(self, val: float) -> None:
        self._mgr.material_data[self.dense_index, 4] = float(val)

    @property
    def ao(self) -> float:
        return float(self._mgr.material_data[self.dense_index, 5])

    @ao.setter
    def ao(self, val: float) -> None:
        self._mgr.material_data[self.dense_index, 5] = float(val)

    @property
    def layer_idx(self) -> int:
        return int(self._mgr.material_data[self.dense_index, 6])

    @layer_idx.setter
    def layer_idx(self, val: int) -> None:
        self._mgr.material_data[self.dense_index, 6] = float(val)

    def set_material(
        self,
        material_id: int | str | None = None,
        layer_idx: int | None = None,
        disp_mode: DisplacementMode | int | None = None,
        color: tuple[float, float, float] | None = None,
        roughness: float | None = None,
        metallic: float | None = None,
        ao: float | None = None,
    ) -> None:
        """Applies a registered material or parameter overrides to this entity."""
        self._mgr.set_entity_material(
            self._entity_id,
            material_id=material_id,
            layer_idx=layer_idx,
            disp_mode=disp_mode,
            color=color,
            roughness=roughness,
            metallic=metallic,
            ao=ao,
        )

    @property
    def water(self) -> WaterProperties:
        """Per-entity water rendering properties; only valid for water shapes."""
        properties = self._mgr.water_properties[self.dense_index]
        if properties is None:
            raise TypeError(f"Entity {self._entity_id} is not a water surface.")
        return properties

    @water.setter
    def water(self, properties: WaterProperties) -> None:
        self._mgr.set_entity_water_properties(self._entity_id, properties)


class EntityManager:
    """Manages flat memory tables and entities for the engine."""

    __slots__ = (
        "max_entities",
        "pool",
        "world_transforms",
        "rigid_body_state",
        "material_data",
        "scales",
        "local_half_extents",
        "shape_ids",
        "shape_explicit",
        "water_properties",
        "_mesh_draw_batches",
        "_explicit_mesh_draw_batches",
        "material_registry",
        "aabbs",
        "is_static",
        "static_count",
        "_static_dirty",
        "_shape_names",
        "_shape_to_index",
        "_shape_half_extents",
    )

    def __init__(self, max_entities: int = 100_000) -> None:
        self.max_entities = max_entities
        self.pool = EntityPool(max_entities)
        self.material_registry: MaterialRegistry | None = None

        # 1. WorldTransforms: (N, 16) float32, C-contiguous
        # Mirrors layout(std430, binding = 1) readonly buffer TransformBuffer { mat4 u_WorldTransforms[]; };
        self.world_transforms = np.zeros((max_entities, 16), dtype=np.float32)
        assert self.world_transforms.flags["C_CONTIGUOUS"], "WorldTransforms must be C-contiguous"

        # 2. RigidBodyState Double Buffer: (2, N, 7) float32, C-contiguous
        # [0 = Previous Tick, 1 = Current Tick], Layout: [Px, Py, Pz, Qx, Qy, Qz, Qw]
        self.rigid_body_state = np.zeros((2, max_entities, 7), dtype=np.float32)
        # Default quaternion to identity [0, 0, 0, 1]
        self.rigid_body_state[:, :, 6] = 1.0
        assert self.rigid_body_state.flags["C_CONTIGUOUS"], "RigidBodyState must be C-contiguous"

        # 3. MaterialData: (N, 8) float32, C-contiguous
        # Layout: [R, G, B, Roughness, Metallic, AO, LayerIdx, MatFlags]
        # Mirrors layout(std430, binding = 2) readonly buffer MaterialBuffer
        self.material_data = np.zeros((max_entities, 8), dtype=np.float32)
        # Defaults: Color = (1, 1, 1), Roughness = 0.5, Metallic = 0.0, AO = 1.0
        self.material_data[:, 0:3] = 1.0
        self.material_data[:, 3] = 0.5
        self.material_data[:, 4] = 0.0
        self.material_data[:, 5] = 1.0
        assert self.material_data.flags["C_CONTIGUOUS"], "MaterialData must be C-contiguous"

        # 4. Auxiliary Scales: (N, 3) float32, default 1.0
        self.scales = np.ones((max_entities, 3), dtype=np.float32)
        assert self.scales.flags["C_CONTIGUOUS"], "Scales must be C-contiguous"

        # 5. Local Mesh Half-Extents: (N, 3) float32, default 0.5 (unit cube / primitive)
        self.local_half_extents = np.full((max_entities, 3), 0.5, dtype=np.float32)
        assert self.local_half_extents.flags["C_CONTIGUOUS"], "LocalHalfExtents must be C-contiguous"

        self.shape_ids = np.zeros(max_entities, dtype=np.uint8)
        self.shape_explicit = np.zeros(max_entities, dtype=bool)
        self.water_properties: list[WaterProperties | None] = [None] * max_entities
        self._mesh_draw_batches: list[tuple[str, int, int, bool, bool]] = []
        self._explicit_mesh_draw_batches: list[tuple[str, int, int, bool, bool]] = []

        # 6. World-Space AABBs: (N, 6) float32, C-contiguous [cx, cy, cz, ex, ey, ez]
        self.aabbs = np.zeros((max_entities, 6), dtype=np.float32)
        assert self.aabbs.flags["C_CONTIGUOUS"], "AABBs must be C-contiguous"

        # 7. Static/Dynamic Entity Classification
        self.is_static = np.zeros(max_entities, dtype=bool)
        self.static_count: int = 0
        self._static_dirty: bool = True

        # 8. Dynamic Shape Registry (built-in primitives + custom loaded meshes up to 256)
        self._shape_names: list[str] = list(ENTITY_SHAPES)
        self._shape_to_index: dict[str, int] = dict(_SHAPE_TO_INDEX)
        self._shape_half_extents: list[np.ndarray] = [row.copy() for row in _SHAPE_HALF_EXTENTS]

    def register_shape(
        self,
        name: str,
        half_extents: tuple[float, float, float] | np.ndarray = (0.5, 0.5, 0.5),
    ) -> int:
        """Registers a custom mesh shape name and returns its uint8 shape index."""
        if name in self._shape_to_index:
            return self._shape_to_index[name]
        idx = len(self._shape_names)
        if idx >= 256:
            raise RuntimeError("Maximum number of registered ECS shapes (256) exceeded.")
        self._shape_names.append(name)
        self._shape_to_index[name] = idx
        self._shape_half_extents.append(np.asarray(half_extents, dtype=np.float32))
        return idx

    def set_material_registry(self, registry: MaterialRegistry) -> None:
        """Assigns the central material registry for resolving material names and layer indices."""
        self.material_registry = registry

    @property
    def active_count(self) -> int:
        return self.pool.active_count

    @property
    def mesh_draw_batches(self) -> list[tuple[str, int, int, bool, bool]]:
        """Cached contiguous primitive batches; water entities are rendered by WaterPass."""
        return self._mesh_draw_batches

    @property
    def explicit_mesh_draw_batches(self) -> list[tuple[str, int, int, bool, bool]]:
        """Cached built-in batches for entities whose shape was explicitly selected."""
        return self._explicit_mesh_draw_batches

    def create_entity(
        self,
        position: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
        rotation: tuple[float, float, float, float] | np.ndarray = (0.0, 0.0, 0.0, 1.0),
        scale: tuple[float, float, float] | np.ndarray = (1.0, 1.0, 1.0),
        dimensions: tuple[float, float, float] | np.ndarray | None = None,
        shape: str | None = None,
        mesh_half_extents: tuple[float, float, float] | np.ndarray | None = None,
        color: tuple[float, float, float] | None = None,
        roughness: float | None = None,
        metallic: float | None = None,
        ao: float | None = None,
        material_id: int | str | None = None,
        layer_idx: int | None = None,
        disp_mode: DisplacementMode | int | None = None,
        emissive_intensity: float = 0.0,
        is_static: bool = False,
        is_vehicle_chassis: bool = False,
        is_vehicle_wheel: bool = False,
        is_transmissive: bool = False,
        water: WaterProperties | None = None,
    ) -> int:
        """Creates an entity with a built-in shape, transform, dimensions, and material."""
        shape_name = "cube" if shape is None else shape
        shape_index = self._shape_to_index.get(shape_name)
        if shape_index is None:
            raise ValueError(f"Unsupported entity shape {shape_name!r}; expected one of {tuple(self._shape_names)}.")
        if water is not None and (shape_name != "water" or not isinstance(water, WaterProperties)):
            raise ValueError("water must be a WaterProperties instance and requires shape='water'.")
        if dimensions is not None:
            dimensions_array = np.asarray(dimensions, dtype=np.float32)
            if (
                dimensions_array.shape != (3,)
                or not np.all(np.isfinite(dimensions_array))
                or np.any(dimensions_array < 0.0)
            ):
                raise ValueError("Entity dimensions must be three finite non-negative values.")

        entity_id = self.pool.allocate()
        dense_idx = self.pool.get_dense_index(entity_id)
        self.shape_ids[dense_idx] = shape_index
        self.shape_explicit[dense_idx] = shape is not None
        self.water_properties[dense_idx] = (
            (WaterProperties() if water is None else water) if shape_name == "water" else None
        )

        # Static / dynamic classification
        self.is_static[dense_idx] = bool(is_static)
        if is_static:
            self._static_dirty = True
            if dense_idx == self.static_count:
                self.static_count += 1

        # Initialize current and previous physics state identically
        self.rigid_body_state[0, dense_idx, 0:3] = position
        self.rigid_body_state[0, dense_idx, 3:7] = rotation
        self.rigid_body_state[1, dense_idx, 0:3] = position
        self.rigid_body_state[1, dense_idx, 3:7] = rotation

        self.local_half_extents[dense_idx] = self._shape_half_extents[shape_index]
        if mesh_half_extents is not None:
            self.local_half_extents[dense_idx] = mesh_half_extents
        self.scales[dense_idx] = scale
        if dimensions is not None:
            base_dimensions = self.local_half_extents[dense_idx] * 2.0
            scalable_axes = base_dimensions > 0.0
            self.scales[dense_idx, scalable_axes] = dimensions_array[scalable_axes] / base_dimensions[scalable_axes]

        # Resolve material definition if material_id was provided
        mat_def = None
        if material_id is not None and self.material_registry is not None:
            mat_def = self.material_registry.get(material_id)

        # Base Color / Tint & HDR Emissive Intensity
        emissive_val = emissive_intensity
        if emissive_val <= 0.0 and mat_def is not None:
            emissive_val = getattr(mat_def, "emissive_intensity", 0.0)
        emissive_mult = 1.0 + max(0.0, float(emissive_val))

        if color is not None:
            self.material_data[dense_idx, 0:3] = (
                color[0] * emissive_mult,
                color[1] * emissive_mult,
                color[2] * emissive_mult,
            )
        elif mat_def is not None:
            self.material_data[dense_idx, 0:3] = (
                mat_def.color[0] * emissive_mult,
                mat_def.color[1] * emissive_mult,
                mat_def.color[2] * emissive_mult,
            )
        else:
            self.material_data[dense_idx, 0:3] = 1.0 * emissive_mult

        # Roughness
        if roughness is not None:
            self.material_data[dense_idx, 3] = float(roughness)
        elif mat_def is not None:
            self.material_data[dense_idx, 3] = float(mat_def.roughness)
        else:
            self.material_data[dense_idx, 3] = 0.5

        # Metallic
        if metallic is not None:
            self.material_data[dense_idx, 4] = float(metallic)
        elif mat_def is not None:
            self.material_data[dense_idx, 4] = float(mat_def.metallic)
        else:
            self.material_data[dense_idx, 4] = 0.0

        # Ambient Occlusion
        if ao is not None:
            self.material_data[dense_idx, 5] = float(ao)
        elif mat_def is not None:
            self.material_data[dense_idx, 5] = float(mat_def.ao)
        else:
            self.material_data[dense_idx, 5] = 1.0

        # Layer Index & Texture Usage
        if layer_idx is not None:
            resolved_layer = int(layer_idx)
            has_tex = resolved_layer > 0
        elif mat_def is not None:
            resolved_layer = mat_def.layer_idx
            has_tex = mat_def.has_texture and (resolved_layer > 0)
        elif isinstance(material_id, int):
            resolved_layer = int(material_id)
            has_tex = resolved_layer > 0
        else:
            resolved_layer = 0
            has_tex = False

        # Displacement Mode
        if disp_mode is not None:
            resolved_disp = DisplacementMode(disp_mode)
        elif mat_def is not None:
            resolved_disp = mat_def.disp_mode
        else:
            resolved_disp = DisplacementMode.NONE

        chassis_flag = is_vehicle_chassis or (mat_def.is_vehicle_chassis if mat_def else False)
        wheel_flag = is_vehicle_wheel or (mat_def.is_vehicle_wheel if mat_def else False)

        self.material_data[dense_idx, 6] = float(resolved_layer)
        self.material_data[dense_idx, 7] = encode_mat_flags(
            has_tex, resolved_disp, is_vehicle_chassis=chassis_flag,
            is_vehicle_wheel=wheel_flag, is_transmissive=is_transmissive,
        )

        self.recompute_matrix(dense_idx)
        self._append_entity_draw_batches(dense_idx)
        return entity_id

    def set_entity_shape(self, entity_id: int, shape: str) -> None:
        """Changes an active entity's built-in primitive shape and culling bounds."""
        shape_index = _SHAPE_TO_INDEX.get(shape)
        if shape_index is None:
            raise ValueError(f"Unsupported entity shape {shape!r}; expected one of {ENTITY_SHAPES}.")
        dense_idx = self.pool.get_dense_index(entity_id)
        if dense_idx < 0:
            raise KeyError(f"Invalid or inactive entity ID: {entity_id}")
        if int(self.shape_ids[dense_idx]) == shape_index:
            if not self.shape_explicit[dense_idx]:
                self.shape_explicit[dense_idx] = True
                self._rebuild_mesh_draw_batches()
            return
        previous_dimensions = self.local_half_extents[dense_idx] * (2.0 * np.abs(self.scales[dense_idx]))
        self.shape_ids[dense_idx] = shape_index
        self.water_properties[dense_idx] = WaterProperties() if shape == "water" else None
        self.shape_explicit[dense_idx] = True
        self.local_half_extents[dense_idx] = self._shape_half_extents[shape_index]
        base_dimensions = self.local_half_extents[dense_idx] * 2.0
        scalable_axes = base_dimensions > 0.0
        self.scales[dense_idx, scalable_axes] = previous_dimensions[scalable_axes] / base_dimensions[scalable_axes]
        self.recompute_matrix(dense_idx)
        self._rebuild_mesh_draw_batches()

    def set_entity_water_properties(self, entity_id: int, properties: WaterProperties) -> None:
        """Replaces the water rendering properties on an active water entity."""
        dense_idx = self.pool.get_dense_index(entity_id)
        if dense_idx < 0:
            raise KeyError(f"Invalid or inactive entity ID: {entity_id}")
        if int(self.shape_ids[dense_idx]) != _SHAPE_TO_INDEX["water"]:
            raise TypeError(f"Entity {entity_id} is not a water surface.")
        if not isinstance(properties, WaterProperties):
            raise TypeError("Water properties must be a WaterProperties instance.")
        self.water_properties[dense_idx] = properties

    def set_entity_dimensions(
        self,
        entity_id: int,
        dimensions: tuple[float, float, float] | np.ndarray | list[float],
    ) -> None:
        """Sets local mesh dimensions while preserving scale on degenerate mesh axes."""
        dense_idx = self.pool.get_dense_index(entity_id)
        if dense_idx < 0:
            raise KeyError(f"Invalid or inactive entity ID: {entity_id}")
        values = np.asarray(dimensions, dtype=np.float32)
        if values.shape != (3,) or not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError("Entity dimensions must be three finite non-negative values.")
        base_dimensions = self.local_half_extents[dense_idx] * 2.0
        scalable_axes = base_dimensions > 0.0
        self.scales[dense_idx, scalable_axes] = values[scalable_axes] / base_dimensions[scalable_axes]
        self.recompute_matrix(dense_idx)

    def _rebuild_mesh_draw_batches(self) -> None:
        """Rebuilds cached primitive batches after entity creation, removal, or shape changes."""
        batches = self._mesh_draw_batches
        batches.clear()
        active_count = self.pool.active_count
        batch_start = -1
        batch_shape = -1
        for dense_idx in range(active_count + 1):
            shape_index = int(self.shape_ids[dense_idx]) if dense_idx < active_count else -1
            if shape_index == batch_shape:
                continue
            if batch_shape >= 0 and batch_shape != _SHAPE_TO_INDEX["water"]:
                batches.append((self._shape_names[batch_shape], dense_idx - batch_start, batch_start, False, True))
            batch_shape = shape_index
            batch_start = dense_idx

        explicit_batches = self._explicit_mesh_draw_batches
        explicit_batches.clear()
        batch_shape = -1
        batch_start = -1
        batch_explicit = False
        for dense_idx in range(active_count + 1):
            shape_index = int(self.shape_ids[dense_idx]) if dense_idx < active_count else -1
            is_explicit = bool(self.shape_explicit[dense_idx]) if dense_idx < active_count else False
            if shape_index == batch_shape and is_explicit == batch_explicit:
                continue
            if batch_explicit and batch_shape >= 0 and batch_shape != _SHAPE_TO_INDEX["water"]:
                explicit_batches.append((self._shape_names[batch_shape], dense_idx - batch_start, batch_start, False, True))
            batch_shape = shape_index
            batch_start = dense_idx
            batch_explicit = is_explicit

    def _append_entity_draw_batches(self, dense_idx: int) -> None:
        """Adds a newly allocated entity to cached contiguous primitive batches in O(1)."""
        shape_index = int(self.shape_ids[dense_idx])
        shape_name = self._shape_names[shape_index]
        if shape_name == "water":
            return

        batches = self._mesh_draw_batches
        if batches and batches[-1][0] == shape_name and batches[-1][1] + batches[-1][2] == dense_idx:
            previous = batches[-1]
            batches[-1] = (shape_name, previous[1] + 1, previous[2], False, True)
        else:
            batches.append((shape_name, 1, dense_idx, False, True))

        if not self.shape_explicit[dense_idx]:
            return
        explicit_batches = self._explicit_mesh_draw_batches
        if (
            explicit_batches
            and explicit_batches[-1][0] == shape_name
            and explicit_batches[-1][1] + explicit_batches[-1][2] == dense_idx
        ):
            previous = explicit_batches[-1]
            explicit_batches[-1] = (shape_name, previous[1] + 1, previous[2], False, True)
        else:
            explicit_batches.append((shape_name, 1, dense_idx, False, True))

    def set_entity_material(
        self,
        entity_id: int,
        material_id: int | str | None = None,
        layer_idx: int | None = None,
        disp_mode: DisplacementMode | int | None = None,
        color: tuple[float, float, float] | None = None,
        roughness: float | None = None,
        metallic: float | None = None,
        ao: float | None = None,
        emissive_intensity: float | None = None,
        is_vehicle_chassis: bool | None = None,
        is_vehicle_wheel: bool | None = None,
    ) -> None:
        """Applies a registered material or parameter overrides to an active entity."""
        dense_idx = self.pool.get_dense_index(entity_id)
        if dense_idx < 0:
            raise KeyError(f"Invalid or inactive entity ID: {entity_id}")

        mat_def = None
        if material_id is not None and self.material_registry is not None:
            mat_def = self.material_registry.get(material_id)

        # 1. Color & Emissive
        emissive_val = emissive_intensity
        if emissive_val is None and mat_def is not None:
            emissive_val = getattr(mat_def, "emissive_intensity", 0.0)
        emissive_mult = 1.0 + max(0.0, float(emissive_val)) if emissive_val is not None else 1.0

        if color is not None:
            self.material_data[dense_idx, 0:3] = (
                color[0] * emissive_mult,
                color[1] * emissive_mult,
                color[2] * emissive_mult,
            )
        elif mat_def is not None:
            self.material_data[dense_idx, 0:3] = (
                mat_def.color[0] * emissive_mult,
                mat_def.color[1] * emissive_mult,
                mat_def.color[2] * emissive_mult,
            )
        elif emissive_val is not None:
            self.material_data[dense_idx, 0:3] *= emissive_mult

        # 2. Roughness
        if roughness is not None:
            self.material_data[dense_idx, 3] = float(roughness)
        elif mat_def is not None:
            self.material_data[dense_idx, 3] = float(mat_def.roughness)

        # 3. Metallic
        if metallic is not None:
            self.material_data[dense_idx, 4] = float(metallic)
        elif mat_def is not None:
            self.material_data[dense_idx, 4] = float(mat_def.metallic)

        # 4. AO
        if ao is not None:
            self.material_data[dense_idx, 5] = float(ao)
        elif mat_def is not None:
            self.material_data[dense_idx, 5] = float(mat_def.ao)

        # 5. Layer Index & Texture Flags
        if layer_idx is not None:
            resolved_layer = int(layer_idx)
            has_tex = resolved_layer > 0
        elif mat_def is not None:
            resolved_layer = mat_def.layer_idx
            has_tex = mat_def.has_texture and (resolved_layer > 0)
        elif isinstance(material_id, int):
            resolved_layer = int(material_id)
            has_tex = resolved_layer > 0
        else:
            resolved_layer = int(self.material_data[dense_idx, 6])
            has_tex = resolved_layer > 0

        # 6. Displacement Mode
        curr_raw = int(self.material_data[dense_idx, 7])
        if disp_mode is not None:
            resolved_disp = DisplacementMode(disp_mode)
        elif mat_def is not None:
            resolved_disp = mat_def.disp_mode
        else:
            _, resolved_disp = decode_mat_flags(curr_raw)

        # 7. Vehicle Tag Flags
        if is_vehicle_chassis is not None:
            chassis_flag = is_vehicle_chassis
        elif mat_def is not None:
            chassis_flag = mat_def.is_vehicle_chassis
        else:
            chassis_flag = bool(curr_raw & MAT_FLAG_VEHICLE_CHASSIS)

        if is_vehicle_wheel is not None:
            wheel_flag = is_vehicle_wheel
        elif mat_def is not None:
            wheel_flag = mat_def.is_vehicle_wheel
        else:
            wheel_flag = bool(curr_raw & MAT_FLAG_VEHICLE_WHEEL)

        self.material_data[dense_idx, 6] = float(resolved_layer)
        self.material_data[dense_idx, 7] = encode_mat_flags(
            has_tex, resolved_disp, is_vehicle_chassis=chassis_flag, is_vehicle_wheel=wheel_flag
        )

    def get_entity_material(self, entity_id: int) -> dict[str, Any]:
        """Returns the material parameters for an active entity."""
        dense_idx = self.pool.get_dense_index(entity_id)
        if dense_idx < 0:
            raise KeyError(f"Invalid or inactive entity ID: {entity_id}")
        data = self.material_data[dense_idx]
        has_tex, disp_mode = decode_mat_flags(data[7])
        raw_flags = int(data[7])
        return {
            "color": (float(data[0]), float(data[1]), float(data[2])),
            "roughness": float(data[3]),
            "metallic": float(data[4]),
            "ao": float(data[5]),
            "layer_idx": int(data[6]),
            "has_texture": has_tex,
            "disp_mode": disp_mode,
            "is_vehicle_chassis": bool(raw_flags & MAT_FLAG_VEHICLE_CHASSIS),
            "is_vehicle_wheel": bool(raw_flags & MAT_FLAG_VEHICLE_WHEEL),
        }

    def destroy_entity(self, entity_id: int) -> bool:
        """Destroys an entity and performs O(1) swap-and-pop row consolidation."""
        res = self.pool.free(entity_id)
        if res is None:
            return False

        dense_idx, last_dense_idx = res
        if dense_idx != last_dense_idx:
            # Move the last entity's data into the freed slot to keep buffers dense
            self.world_transforms[dense_idx] = self.world_transforms[last_dense_idx]
            self.rigid_body_state[:, dense_idx, :] = self.rigid_body_state[:, last_dense_idx, :]
            self.material_data[dense_idx] = self.material_data[last_dense_idx]
            self.scales[dense_idx] = self.scales[last_dense_idx]
            self.local_half_extents[dense_idx] = self.local_half_extents[last_dense_idx]
            self.shape_ids[dense_idx] = self.shape_ids[last_dense_idx]
            self.shape_explicit[dense_idx] = self.shape_explicit[last_dense_idx]
            self.water_properties[dense_idx] = self.water_properties[last_dense_idx]
            self.aabbs[dense_idx] = self.aabbs[last_dense_idx]
            self.is_static[dense_idx] = self.is_static[last_dense_idx]

        # Reset the now inactive last slot
        self.world_transforms[last_dense_idx].fill(0.0)
        self.rigid_body_state[:, last_dense_idx, :].fill(0.0)
        self.rigid_body_state[:, last_dense_idx, 6] = 1.0
        self.material_data[last_dense_idx].fill(0.0)
        self.scales[last_dense_idx].fill(1.0)
        self.local_half_extents[last_dense_idx].fill(0.5)
        self.shape_ids[last_dense_idx] = _SHAPE_TO_INDEX["cube"]
        self.shape_explicit[last_dense_idx] = False
        self.water_properties[last_dense_idx] = None
        self.aabbs[last_dense_idx].fill(0.0)
        self.is_static[last_dense_idx] = False

        if dense_idx < self.static_count:
            self.static_count = dense_idx
            self._static_dirty = True
        elif last_dense_idx < self.static_count:
            self._static_dirty = True

        self._rebuild_mesh_draw_batches()
        return True

    def get_transform_proxy(self, entity_id: int) -> TransformProxy:
        """Returns a lightweight TransformProxy for an active entity."""
        if not self.pool.is_valid(entity_id):
            raise KeyError(f"Invalid or inactive entity ID: {entity_id}")
        return TransformProxy(self, entity_id)

    get_transform = get_transform_proxy

    def is_alive(self, entity_id: int) -> bool:
        """Returns True if the entity is active and has not been destroyed."""
        return self.pool.is_valid(entity_id)

    def set_position(self, entity_id: int, pos: tuple[float, float, float] | np.ndarray) -> None:
        """Sets world position for an entity and updates its transform matrix."""
        idx = self.pool.get_dense_index(entity_id)
        if idx >= 0:
            self.rigid_body_state[1, idx, 0:3] = pos
            self.recompute_matrix(idx)

    def set_rotation(self, entity_id: int, rot: tuple[float, float, float, float] | np.ndarray) -> None:
        """Sets rotation quaternion [x, y, z, w] for an entity and updates its transform matrix."""
        idx = self.pool.get_dense_index(entity_id)
        if idx >= 0:
            self.rigid_body_state[1, idx, 3:7] = rot
            self.recompute_matrix(idx)

    def set_scale(self, entity_id: int, scale: tuple[float, float, float] | np.ndarray) -> None:
        """Sets local scale [sx, sy, sz] for an entity and updates its transform matrix."""
        idx = self.pool.get_dense_index(entity_id)
        if idx >= 0:
            self.scales[idx] = scale
            self.recompute_matrix(idx)

    def recompute_matrix(self, dense_idx: int) -> None:
        """Recomputes the 4x4 transform matrix and world-space AABB for a single dense entity slot."""
        pos = self.rigid_body_state[1, dense_idx, 0:3]
        rot = self.rigid_body_state[1, dense_idx, 3:7]
        scl = self.scales[dense_idx]
        mat = trs_to_mat4(pos, rot, scl)
        self.world_transforms[dense_idx] = mat

        # Update world-space AABB (center & half-extents for mesh via Arvo transform)
        # In column-major layout:
        # Col 0: mat[0..2], Col 1: mat[4..6], Col 2: mat[8..10], Col 3 (pos): mat[12..14]
        hx, hy, hz = self.local_half_extents[dense_idx]
        self.aabbs[dense_idx, 0] = mat[12]
        self.aabbs[dense_idx, 1] = mat[13]
        self.aabbs[dense_idx, 2] = mat[14]
        self.aabbs[dense_idx, 3] = abs(mat[0]) * hx + abs(mat[4]) * hy + abs(mat[8]) * hz
        self.aabbs[dense_idx, 4] = abs(mat[1]) * hx + abs(mat[5]) * hy + abs(mat[9]) * hz
        self.aabbs[dense_idx, 5] = abs(mat[2]) * hx + abs(mat[6]) * hy + abs(mat[10]) * hz

        if self.is_static[dense_idx]:
            self._static_dirty = True

    def cache_previous_physics_state(self) -> None:
        """Copies Current State (index 1) to Previous State (index 0) before physics tick."""
        count = self.pool.active_count
        if count > 0:
            np.copyto(self.rigid_body_state[0, :count], self.rigid_body_state[1, :count])

    def interpolate_render_transforms(self, alpha: float) -> None:
        """Sub-frame NLERP interpolation from prev_state to curr_state into WorldTransforms.

        Static entities occupy the contiguous prefix ``[0, static_count)``. Their
        world transforms are produced once by ``recompute_matrix`` (at creation or
        on an explicit transform change) and are not re-interpolated each frame.
        Only the dynamic slice ``[static_count, active_count)`` is interpolated.
        """
        count = self.pool.active_count
        static_count = self.static_count
        if static_count < 0 or static_count > count:
            # Defensive: a corrupt partition falls back to full interpolation.
            static_count = 0
        dynamic_count = count - static_count
        if dynamic_count > 0:
            batch_nlerp_and_compose_mat4(
                self.rigid_body_state[0, static_count:count],
                self.rigid_body_state[1, static_count:count],
                alpha,
                self.world_transforms[static_count:count],
                dynamic_count,
                scales=self.scales[static_count:count],
            )

        # Update dynamic entity AABBs from interpolated world transforms
        self.sync_dynamic_aabbs()

    def sync_dynamic_aabbs(self) -> None:
        """Synchronizes dynamic entity AABB centers and half-extents from current world transforms."""
        count = self.pool.active_count
        if count > self.static_count:
            dyn = slice(self.static_count, count)
            m = self.world_transforms[dyn]
            hx = self.local_half_extents[dyn, 0]
            hy = self.local_half_extents[dyn, 1]
            hz = self.local_half_extents[dyn, 2]
            self.aabbs[dyn, 0:3] = m[:, 12:15]
            self.aabbs[dyn, 3] = np.abs(m[:, 0]) * hx + np.abs(m[:, 4]) * hy + np.abs(m[:, 8]) * hz
            self.aabbs[dyn, 4] = np.abs(m[:, 1]) * hx + np.abs(m[:, 5]) * hy + np.abs(m[:, 9]) * hz
            self.aabbs[dyn, 5] = np.abs(m[:, 2]) * hx + np.abs(m[:, 6]) * hy + np.abs(m[:, 10]) * hz

    @property
    def is_static_dirty(self) -> bool:
        """Returns True if the static prefix of entities needs re-uploading to the GPU."""
        return self._static_dirty

    def clear_static_dirty(self) -> None:
        """Clears static dirty flag after successful GPU SSBO upload."""
        self._static_dirty = False

    def mark_static_split(self, count: int | None = None) -> None:
        """Freezes the static entity partition prefix [0..static_count) after world generation."""
        self.static_count = self.pool.active_count if count is None else int(count)
        self.is_static[: self.static_count] = True
        self._static_dirty = True

    def get_static_transforms_view(self) -> np.ndarray:
        """Returns contiguous (static_count, 16) float32 slice for cached GPU SSBO upload."""
        return self.world_transforms[: self.static_count]

    def get_dynamic_transforms_view(self) -> np.ndarray:
        """Returns contiguous (active_count - static_count, 16) float32 slice for per-frame GPU SSBO upload."""
        return self.world_transforms[self.static_count : self.pool.active_count]

    def get_static_materials_view(self) -> np.ndarray:
        """Returns contiguous (static_count, 8) float32 slice for cached GPU SSBO upload."""
        return self.material_data[: self.static_count]

    def get_dynamic_materials_view(self) -> np.ndarray:
        """Returns contiguous (active_count - static_count, 8) float32 slice for per-frame GPU SSBO upload."""
        return self.material_data[self.static_count : self.pool.active_count]

    def get_active_aabbs_view(self) -> np.ndarray:
        """Returns contiguous (active_count, 6) float32 slice for Frustum Culling."""
        return self.aabbs[: self.pool.active_count]

    def get_active_transforms_view(self) -> np.ndarray:
        """Returns contiguous (active_count, 16) float32 slice for GPU SSBO upload."""
        return self.world_transforms[: self.pool.active_count]

    def get_active_materials_view(self) -> np.ndarray:
        """Returns contiguous (active_count, 8) float32 slice for GPU SSBO upload."""
        return self.material_data[: self.pool.active_count]

    def snapshot_memory(self) -> dict[str, Any]:
        """Creates a zero-allocation memcpy clone of state for Instant Play-In-Editor (PIE)."""
        return {
            "active_count": self.pool.active_count,
            "free_count": self.pool.free_count,
            "sparse": self.pool.sparse.copy(),
            "dense": self.pool.dense.copy(),
            "free_list": self.pool.free_list.copy(),
            "world_transforms": self.world_transforms.copy(),
            "rigid_body_state": self.rigid_body_state.copy(),
            "material_data": self.material_data.copy(),
            "scales": self.scales.copy(),
            "local_half_extents": self.local_half_extents.copy(),
            "shape_ids": self.shape_ids.copy(),
            "shape_explicit": self.shape_explicit.copy(),
            "water_properties": [
                None if properties is None else replace(properties) for properties in self.water_properties
            ],
            "aabbs": self.aabbs.copy(),
            "is_static": self.is_static.copy(),
            "static_count": self.static_count,
            "_static_dirty": self._static_dirty,
        }

    def restore_snapshot(self, snapshot: dict[str, Any]) -> None:
        """Restores memory tables instantaneously from a PIE snapshot."""
        self.pool.active_count = snapshot["active_count"]
        self.pool.free_count = snapshot["free_count"]
        self.pool.sparse[:] = snapshot["sparse"]
        self.pool.dense[:] = snapshot["dense"]
        self.pool.free_list[:] = snapshot["free_list"]
        self.world_transforms[:] = snapshot["world_transforms"]
        self.rigid_body_state[:] = snapshot["rigid_body_state"]
        self.material_data[:] = snapshot["material_data"]
        self.scales[:] = snapshot["scales"]
        if "local_half_extents" in snapshot:
            self.local_half_extents[:] = snapshot["local_half_extents"]
        if "shape_ids" in snapshot:
            self.shape_ids[:] = snapshot["shape_ids"]
        else:
            self.shape_ids.fill(_SHAPE_TO_INDEX["cube"])
        if "shape_explicit" in snapshot:
            self.shape_explicit[:] = snapshot["shape_explicit"]
        else:
            self.shape_explicit.fill(False)
        if "water_properties" in snapshot:
            self.water_properties[:] = snapshot["water_properties"]
        else:
            self.water_properties[:] = [None] * self.max_entities
            water_shape = _SHAPE_TO_INDEX["water"]
            for dense_idx in range(self.pool.active_count):
                if int(self.shape_ids[dense_idx]) == water_shape:
                    self.water_properties[dense_idx] = WaterProperties()
        if "aabbs" in snapshot:
            self.aabbs[:] = snapshot["aabbs"]
        if "is_static" in snapshot:
            self.is_static[:] = snapshot["is_static"]
        self.static_count = snapshot.get("static_count", 0)
        self._static_dirty = snapshot.get("_static_dirty", True)
        self._rebuild_mesh_draw_batches()
