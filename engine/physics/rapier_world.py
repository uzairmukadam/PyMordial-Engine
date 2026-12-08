"""Synchronous in-thread Rapier3D physics manager.

Releases the Python GIL during simulation stepping and batch-syncs
transforms into ECS contiguous memory tables.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pymordial_rapier

from engine.core.ecs import EntityManager


class PhysicsManager:
    """Manages the Rapier3D physics world and synchronizes state with the ECS."""

    __slots__ = (
        "world",
        "_tracked_entities",
        "_dense_indices",
        "_has_direct_sync",
        "_collider_meta",
    )

    def __init__(
        self,
        gravity_x: float = 0.0,
        gravity_y: float = -9.81,
        gravity_z: float = 0.0,
    ) -> None:
        self.world = pymordial_rapier.PyRapierWorld(gravity_x, gravity_y, gravity_z)
        self._tracked_entities: list[int] = []
        self._dense_indices: list[int] = []
        self._has_direct_sync: bool = hasattr(self.world, "sync_transforms_direct")
        # Collider metadata for debug inspection. Maps entity_id -> list of
        # collider descriptors describing the actual runtime physical geometry.
        self._collider_meta: dict[int, list[dict[str, Any]]] = {}

    def create_body(
        self,
        entity_id: int,
        body_type: str = "dynamic",
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    ) -> None:
        """Creates a rigid body for the given entity ID."""
        self.world.create_rigid_body(
            entity_id,
            body_type,
            float(position[0]),
            float(position[1]),
            float(position[2]),
            float(rotation[0]),
            float(rotation[1]),
            float(rotation[2]),
            float(rotation[3]),
        )
        if entity_id not in self._tracked_entities:
            self._tracked_entities.append(entity_id)

    def set_transform(
        self,
        entity_id: int,
        position: tuple[float, float, float] | np.ndarray,
        rotation: tuple[float, float, float, float] | np.ndarray = (0.0, 0.0, 0.0, 1.0),
    ) -> None:
        """Sets an entity's rigid body transform."""
        self.world.set_transform(
            entity_id,
            float(position[0]),
            float(position[1]),
            float(position[2]),
            float(rotation[0]),
            float(rotation[1]),
            float(rotation[2]),
            float(rotation[3]),
        )

    def get_transform(self, entity_id: int) -> tuple[float, float, float, float, float, float, float]:
        """Returns (x, y, z, qx, qy, qz, qw) for an entity's rigid body."""
        return self.world.get_transform(entity_id)

    def create_character_controller(
        self,
        entity_id: int,
        half_height: float = 0.5,
        radius: float = 0.4,
        max_slope_deg: float = 45.0,
        step_height: float = 0.3,
        snap_to_ground: float = 0.2,
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        """Creates a kinematic capsule body + Rapier Kinematic Character Controller.

        This is the collision-aware movement path: use ``move_character`` to move
        the entity so it stops at walls and slides along surfaces.
        """
        self.world.create_character_controller(
            entity_id,
            float(half_height),
            float(radius),
            float(max_slope_deg),
            float(step_height),
            float(snap_to_ground),
            float(position[0]),
            float(position[1]),
            float(position[2]),
        )
        if entity_id not in self._tracked_entities:
            self._tracked_entities.append(entity_id)

    def move_character(
        self,
        entity_id: int,
        desired_dx: float,
        desired_dy: float,
        desired_dz: float,
        dt: float,
    ) -> tuple[float, float, float, bool, bool]:
        """Moves a character entity with collision resolution.

        Returns ``(effective_dx, effective_dy, effective_dz, grounded, sliding)``.
        """
        return self.world.move_character(
            entity_id,
            float(desired_dx),
            float(desired_dy),
            float(desired_dz),
            float(dt),
        )

    def apply_impulse(
        self,
        entity_id: int,
        impulse: tuple[float, float, float] | np.ndarray,
    ) -> None:
        """Applies an instantaneous linear impulse to a dynamic rigid body."""
        self.world.apply_impulse(
            entity_id,
            float(impulse[0]),
            float(impulse[1]),
            float(impulse[2]),
        )

    def apply_torque_impulse(
        self,
        entity_id: int,
        torque: tuple[float, float, float] | np.ndarray,
    ) -> None:
        """Applies an instantaneous rotational torque impulse to a dynamic rigid body."""
        self.world.apply_torque_impulse(
            entity_id,
            float(torque[0]),
            float(torque[1]),
            float(torque[2]),
        )

    def set_linvel(
        self,
        entity_id: int,
        velocity: tuple[float, float, float] | np.ndarray,
    ) -> None:
        """Sets linear velocity for a rigid body."""
        self.world.set_linvel(
            entity_id,
            float(velocity[0]),
            float(velocity[1]),
            float(velocity[2]),
        )

    def get_linvel(self, entity_id: int) -> tuple[float, float, float]:
        """Gets current linear velocity (vx, vy, vz)."""
        return self.world.get_linvel(entity_id)

    def set_angvel(
        self,
        entity_id: int,
        angvel: tuple[float, float, float] | np.ndarray,
    ) -> None:
        """Sets angular velocity (wx, wy, wz)."""
        self.world.set_angvel(
            entity_id,
            float(angvel[0]),
            float(angvel[1]),
            float(angvel[2]),
        )

    def get_angvel(self, entity_id: int) -> tuple[float, float, float]:
        """Gets current angular velocity (wx, wy, wz)."""
        return self.world.get_angvel(entity_id)

    def set_damping(self, entity_id: int, linear: float, angular: float) -> None:
        """Sets linear and angular damping for a rigid body."""
        self.world.set_damping(entity_id, float(linear), float(angular))

    def _record_collider(
        self,
        entity_id: int,
        collider_type: str,
        dimensions: tuple[float, ...] | None = None,
        vertices: list[float] | None = None,
        indices: list[int] | None = None,
        offset: tuple[float, float, float] | None = None,
        rotation: tuple[float, float, float, float] | None = None,
    ) -> None:
        """Records collider metadata for debug inspection."""
        meta = {
            "type": collider_type,
            "dimensions": dimensions,
            "vertices": vertices,
            "indices": indices,
            "offset": offset,
            "rotation": rotation,
        }
        self._collider_meta.setdefault(entity_id, []).append(meta)

    def get_collider_meta(self, entity_id: int) -> list[dict[str, Any]]:
        """Returns collider metadata descriptors for an entity, or empty list."""
        return list(self._collider_meta.get(entity_id, []))

    def get_all_collider_meta(self) -> dict[int, list[dict[str, Any]]]:
        """Returns all collider metadata descriptors keyed by entity ID."""
        return {eid: list(meta) for eid, meta in self._collider_meta.items()}

    def get_gravity(self) -> tuple[float, float, float]:
        """Returns the current global gravity vector (gx, gy, gz)."""
        return self.world.get_gravity()

    def attach_box_collider(
        self,
        entity_id: int,
        half_x: float,
        half_y: float,
        half_z: float,
        density: float | None = None,
        friction: float | None = None,
        restitution: float | None = None,
    ) -> None:
        """Attaches an oriented box collider to an entity's rigid body."""
        try:
            self.world.attach_box_collider(
                entity_id,
                float(half_x),
                float(half_y),
                float(half_z),
                density=float(density) if density is not None else None,
                friction=float(friction) if friction is not None else None,
                restitution=float(restitution) if restitution is not None else None,
            )
        except TypeError:
            self.world.attach_box_collider(
                entity_id,
                float(half_x),
                float(half_y),
                float(half_z),
            )
        self._record_collider(
            entity_id,
            "box",
            dimensions=(float(half_x), float(half_y), float(half_z)),
        )

    def attach_sphere_collider(
        self,
        entity_id: int,
        radius: float,
        density: float | None = None,
        friction: float | None = None,
        restitution: float | None = None,
    ) -> None:
        """Attaches a sphere collider to an entity's rigid body."""
        try:
            self.world.attach_sphere_collider(
                entity_id,
                float(radius),
                density=float(density) if density is not None else None,
                friction=float(friction) if friction is not None else None,
                restitution=float(restitution) if restitution is not None else None,
            )
        except TypeError:
            self.world.attach_sphere_collider(
                entity_id,
                float(radius),
            )
        self._record_collider(
            entity_id,
            "sphere",
            dimensions=(float(radius),),
        )

    def attach_capsule_collider(
        self,
        entity_id: int,
        half_height: float,
        radius: float,
        density: float | None = None,
        friction: float | None = None,
        restitution: float | None = None,
    ) -> None:
        """Attaches a capsule collider (Y-axis aligned) to an entity's rigid body."""
        try:
            self.world.attach_capsule_collider(
                entity_id,
                float(half_height),
                float(radius),
                density=float(density) if density is not None else None,
                friction=float(friction) if friction is not None else None,
                restitution=float(restitution) if restitution is not None else None,
            )
        except TypeError:
            self.world.attach_capsule_collider(
                entity_id,
                float(half_height),
                float(radius),
            )
        self._record_collider(
            entity_id,
            "capsule",
            dimensions=(float(half_height), float(radius)),
        )

    def attach_cylinder_collider(
        self,
        entity_id: int,
        half_height: float,
        radius: float,
        density: float | None = None,
        friction: float | None = None,
        restitution: float | None = None,
    ) -> None:
        """Attaches a cylinder collider (Y-axis aligned) to an entity's rigid body."""
        try:
            self.world.attach_cylinder_collider(
                entity_id,
                float(half_height),
                float(radius),
                density=float(density) if density is not None else None,
                friction=float(friction) if friction is not None else None,
                restitution=float(restitution) if restitution is not None else None,
            )
        except (AttributeError, TypeError):
            self.attach_box_collider(
                entity_id,
                half_x=float(radius),
                half_y=float(half_height),
                half_z=float(radius),
                density=density,
                friction=friction,
                restitution=restitution,
            )
        self._record_collider(
            entity_id,
            "cylinder",
            dimensions=(float(half_height), float(radius)),
        )

    def attach_cone_collider(
        self,
        entity_id: int,
        half_height: float,
        radius: float,
        density: float | None = None,
        friction: float | None = None,
        restitution: float | None = None,
    ) -> None:
        """Attaches a cone collider (Y-axis aligned, apex pointing +Y) to an entity's rigid body."""
        try:
            self.world.attach_cone_collider(
                entity_id,
                float(half_height),
                float(radius),
                density=float(density) if density is not None else None,
                friction=float(friction) if friction is not None else None,
                restitution=float(restitution) if restitution is not None else None,
            )
        except (AttributeError, TypeError):
            self.attach_box_collider(
                entity_id,
                half_x=float(radius),
                half_y=float(half_height),
                half_z=float(radius),
                density=density,
                friction=friction,
                restitution=restitution,
            )
        self._record_collider(
            entity_id,
            "cone",
            dimensions=(float(half_height), float(radius)),
        )

    def attach_plane_collider(
        self,
        entity_id: int,
        half_x: float,
        half_z: float,
        thickness: float = 0.05,
        density: float | None = None,
        friction: float | None = None,
        restitution: float | None = None,
    ) -> None:
        """Attaches a planar slab collider (horizontal in X-Z plane) to an entity's rigid body."""
        try:
            self.world.attach_plane_collider(
                entity_id,
                float(half_x),
                float(half_z),
                thickness=float(thickness),
                density=float(density) if density is not None else None,
                friction=float(friction) if friction is not None else None,
                restitution=float(restitution) if restitution is not None else None,
            )
        except (AttributeError, TypeError):
            self.attach_box_collider(
                entity_id,
                half_x=float(half_x),
                half_y=max(float(thickness) * 0.5, 0.01),
                half_z=float(half_z),
                density=density,
                friction=friction,
                restitution=restitution,
            )
        self._record_collider(
            entity_id,
            "plane",
            dimensions=(float(half_x), float(half_z), float(thickness)),
        )

    def attach_round_box_collider(
        self,
        entity_id: int,
        half_x: float,
        half_y: float,
        half_z: float,
        border_radius: float = 0.05,
        density: float | None = None,
        friction: float | None = None,
        restitution: float | None = None,
    ) -> None:
        """Attaches a beveled rounded box collider to an entity's rigid body."""
        try:
            self.world.attach_round_box_collider(
                entity_id,
                float(half_x),
                float(half_y),
                float(half_z),
                float(border_radius),
                density=float(density) if density is not None else None,
                friction=float(friction) if friction is not None else None,
                restitution=float(restitution) if restitution is not None else None,
            )
        except (AttributeError, TypeError):
            self.attach_box_collider(
                entity_id,
                half_x=float(half_x),
                half_y=float(half_y),
                half_z=float(half_z),
                density=density,
                friction=friction,
                restitution=restitution,
            )
        self._record_collider(
            entity_id,
            "round_box",
            dimensions=(float(half_x), float(half_y), float(half_z)),
        )

    def attach_convex_hull_collider(
        self,
        entity_id: int,
        vertices,
        density: float | None = None,
        friction: float | None = None,
        restitution: float | None = None,
        offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    ) -> None:
        """Attaches a convex-hull collider built from a flat XYZ vertex list.

        Args:
            entity_id: Target entity ID with an existing rigid body.
            vertices: Flat ``[x0, y0, z0, ...]`` sequence or an ``(N, 3)`` array.
                Rapier constructs the hull.
            density/friction/restitution: Optional material overrides.
            offset: Local translation of the collider relative to the body.
            rotation: Local rotation quaternion ``[x, y, z, w]`` relative to the body.

        Raises:
            ValueError: If the vertex data is malformed or no valid hull exists.
        """
        flat = self._flatten_vertices(vertices, "convex hull")
        self.world.attach_convex_hull_collider(
            entity_id,
            flat,
            density=float(density) if density is not None else None,
            friction=float(friction) if friction is not None else None,
            restitution=float(restitution) if restitution is not None else None,
            offset_x=float(offset[0]),
            offset_y=float(offset[1]),
            offset_z=float(offset[2]),
            rot_x=float(rotation[0]),
            rot_y=float(rotation[1]),
            rot_z=float(rotation[2]),
            rot_w=float(rotation[3]),
        )
        self._record_collider(
            entity_id,
            "convex",
            vertices=flat,
            offset=offset,
            rotation=rotation,
        )

    def attach_trimesh_collider(
        self,
        entity_id: int,
        vertices,
        indices,
        friction: float | None = None,
        restitution: float | None = None,
        offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    ) -> None:
        """Attaches a triangle-mesh collider from vertices and triangle indices.

        Args:
            entity_id: Target entity ID with an existing rigid body.
            vertices: Flat ``[x0, y0, z0, ...]`` sequence or an ``(N, 3)`` array.
            indices: Flat triangle index list (length divisible by 3) or ``(M, 3)``.
            friction/restitution: Optional material overrides.
            offset: Local translation of the collider relative to the body.
            rotation: Local rotation quaternion ``[x, y, z, w]`` relative to the body.

        Raises:
            ValueError: If the vertex/index data is malformed or out of range.
        """
        flat_vertices = self._flatten_vertices(vertices, "trimesh")
        flat_indices = self._flatten_indices(indices)
        self.world.attach_trimesh_collider(
            entity_id,
            flat_vertices,
            flat_indices,
            friction=float(friction) if friction is not None else None,
            restitution=float(restitution) if restitution is not None else None,
            offset_x=float(offset[0]),
            offset_y=float(offset[1]),
            offset_z=float(offset[2]),
            rot_x=float(rotation[0]),
            rot_y=float(rotation[1]),
            rot_z=float(rotation[2]),
            rot_w=float(rotation[3]),
        )
        self._record_collider(
            entity_id,
            "trimesh",
            vertices=flat_vertices,
            indices=flat_indices,
            offset=offset,
            rotation=rotation,
        )

    @staticmethod
    def _flatten_vertices(vertices, label: str) -> list[float]:
        """Normalizes an (N, 3) array or flat sequence into a flat float list."""
        arr = np.asarray(vertices, dtype=np.float64)
        if arr.ndim == 2:
            if arr.shape[1] != 3:
                raise ValueError(f"{label} vertices must have shape (N, 3), got {arr.shape}")
            arr = arr.reshape(-1)
        elif arr.ndim != 1:
            raise ValueError(f"{label} vertices must be a flat list or (N, 3) array, got shape {arr.shape}")
        if arr.size == 0:
            raise ValueError(f"{label} vertices must not be empty")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{label} vertices must all be finite")
        return arr.astype(np.float32).tolist()

    @staticmethod
    def _flatten_indices(indices) -> list[int]:
        """Normalizes an (M, 3) array or flat sequence into a flat uint32 list."""
        arr = np.asarray(indices)
        if arr.ndim == 2:
            if arr.shape[1] != 3:
                raise ValueError(f"trimesh indices must have shape (M, 3), got {arr.shape}")
            arr = arr.reshape(-1)
        elif arr.ndim != 1:
            raise ValueError(f"trimesh indices must be a flat list or (M, 3) array, got shape {arr.shape}")
        if arr.size == 0:
            raise ValueError("trimesh indices must not be empty")
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError("trimesh indices must be integers")
        if np.any(arr < 0):
            raise ValueError("trimesh indices must be non-negative")
        return arr.astype(np.uint32).tolist()

    def attach_primitive_collider(
        self,
        entity_id: int,
        shape_type: str,
        dimensions: tuple[float, ...] = (1.0, 1.0, 1.0),
        density: float | None = None,
        friction: float | None = None,
        restitution: float | None = None,
        offset: tuple[float, float, float] | None = None,
        rotation: tuple[float, float, float, float] | None = None,
    ) -> None:
        """Unified primitive shape collider dispatcher.

        Args:
            entity_id: Target entity ID with rigid body.
            shape_type: "box"|"cube", "sphere", "capsule", "cylinder", "cone", "plane".
            dimensions: Shape-specific extents:
                - "box" / "cube": (half_x, half_y, half_z)
                - "sphere": (radius,)
                - "capsule": (half_height, radius)
                - "cylinder": (half_height, radius)
                - "cone": (half_height, radius)
                - "plane": (half_x, half_z, thickness)
            offset: Optional local translation relative to the body (compound use).
            rotation: Optional local rotation quaternion ``[x, y, z, w]``.
        """
        shape = shape_type.lower()
        if offset is not None or rotation is not None:
            off = offset if offset is not None else (0.0, 0.0, 0.0)
            rot = rotation if rotation is not None else (0.0, 0.0, 0.0, 1.0)
            self.world.attach_primitive_collider_at(
                entity_id,
                shape,
                [float(d) for d in dimensions],
                density=float(density) if density is not None else None,
                friction=float(friction) if friction is not None else None,
                restitution=float(restitution) if restitution is not None else None,
                offset_x=float(off[0]),
                offset_y=float(off[1]),
                offset_z=float(off[2]),
                rot_x=float(rot[0]),
                rot_y=float(rot[1]),
                rot_z=float(rot[2]),
                rot_w=float(rot[3]),
            )
            self._record_collider(
                entity_id,
                shape,
                dimensions=tuple(float(d) for d in dimensions),
                offset=off,
                rotation=rot,
            )
            return

        if shape in ("box", "cube"):
            hx = dimensions[0]
            hy = dimensions[1] if len(dimensions) > 1 else dimensions[0]
            hz = dimensions[2] if len(dimensions) > 2 else dimensions[0]
            self.attach_box_collider(entity_id, hx, hy, hz, density, friction, restitution)
        elif shape == "sphere":
            r = dimensions[0]
            self.attach_sphere_collider(entity_id, r, density, friction, restitution)
        elif shape == "capsule":
            hh = dimensions[0]
            r = dimensions[1] if len(dimensions) > 1 else dimensions[0] * 0.5
            self.attach_capsule_collider(entity_id, hh, r, density, friction, restitution)
        elif shape == "cylinder":
            hh = dimensions[0]
            r = dimensions[1] if len(dimensions) > 1 else dimensions[0] * 0.5
            self.attach_cylinder_collider(entity_id, hh, r, density, friction, restitution)
        elif shape == "cone":
            hh = dimensions[0]
            r = dimensions[1] if len(dimensions) > 1 else dimensions[0] * 0.5
            self.attach_cone_collider(entity_id, hh, r, density, friction, restitution)
        elif shape == "plane":
            hx = dimensions[0]
            hz = dimensions[1] if len(dimensions) > 1 else dimensions[0]
            th = dimensions[2] if len(dimensions) > 2 else 0.05
            self.attach_plane_collider(entity_id, hx, hz, th, density, friction, restitution)
        else:
            raise ValueError(f"Unsupported primitive shape type: {shape_type}")

    def get_mass(self, entity_id: int) -> float:
        """Returns the mass of an entity's rigid body in kilograms."""
        return float(self.world.get_mass(entity_id))

    def remove_body(self, entity_id: int) -> bool:
        """Removes a rigid body and its colliders from simulation."""
        if entity_id in self._tracked_entities:
            self._tracked_entities.remove(entity_id)
        self._collider_meta.pop(entity_id, None)
        return self.world.remove_rigid_body(entity_id)

    def step_simulation(self, dt: float) -> None:
        """Steps the Rapier physics world in-thread while releasing the Python GIL."""
        self.world.step(dt)

    def sync_to_ecs(self, ecs: EntityManager) -> None:
        """Batch-synchronizes updated Rapier body transforms into ECS RigidBodyState[1]."""
        n = len(self._tracked_entities)
        if n == 0:
            return

        if len(self._dense_indices) != n:
            self._dense_indices = [0] * n

        pool = ecs.pool
        dense_indices = self._dense_indices
        tracked = self._tracked_entities
        for i in range(n):
            dense_indices[i] = pool.get_dense_index(tracked[i])

        if self._has_direct_sync:
            self.world.sync_transforms_direct(
                tracked,
                dense_indices,
                ecs.rigid_body_state[1],
            )
        else:
            sync_results = self.world.sync_transforms(self._tracked_entities)
            curr_physics = ecs.rigid_body_state[1]
            for i, (ent_id, px, py, pz, qx, qy, qz, qw) in enumerate(sync_results):
                dense_idx = dense_indices[i] if i < len(dense_indices) else pool.get_dense_index(ent_id)
                if dense_idx >= 0:
                    curr_physics[dense_idx, 0] = px
                    curr_physics[dense_idx, 1] = py
                    curr_physics[dense_idx, 2] = pz
                    curr_physics[dense_idx, 3] = qx
                    curr_physics[dense_idx, 4] = qy
                    curr_physics[dense_idx, 5] = qz
                    curr_physics[dense_idx, 6] = qw

    def cast_ray_raw(
        self,
        ox: float,
        oy: float,
        oz: float,
        dx: float,
        dy: float,
        dz: float,
        max_distance: float = 1000.0,
        solid: bool = True,
    ) -> Optional[tuple[int, float, float, float, float]]:
        """Casts a ray using scalar coordinates and returns (hit_entity_id, dist, nx, ny, nz) or None.

        Zero-allocation routine avoiding tuple creation on ray invocation.
        """
        return self.world.cast_ray(
            float(ox),
            float(oy),
            float(oz),
            float(dx),
            float(dy),
            float(dz),
            float(max_distance),
            solid,
        )

    def raycast(
        self,
        origin: tuple[float, float, float] | np.ndarray,
        direction: tuple[float, float, float] | np.ndarray,
        max_distance: float = 1000.0,
        solid: bool = True,
    ) -> Optional[tuple[int, float, tuple[float, float, float]]]:
        """Casts a ray and returns (hit_entity_id, hit_distance, normal_xyz) or None."""
        hit = self.world.cast_ray(
            float(origin[0]),
            float(origin[1]),
            float(origin[2]),
            float(direction[0]),
            float(direction[1]),
            float(direction[2]),
            float(max_distance),
            solid,
        )
        if hit is not None:
            ent_id, dist, nx, ny, nz = hit
            return ent_id, dist, (nx, ny, nz)
        return None
