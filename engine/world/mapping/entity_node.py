"""Hierarchical Map Entity Node Runtime.

Manages runtime instantiations of atomic and compound entity definitions into
PyMordial's contiguous ECS tables and Rapier3D physics simulation.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from engine.world.mapping.schema import CollisionDef, EntityDef, TransformDef
from engine.world.mapping.transform_math import combine_transforms

if TYPE_CHECKING:
    from engine.app.project_app import ProjectApp
    from engine.world.mapping.prefab_manager import PrefabManager


_LOGGER = logging.getLogger(__name__)


class MapEntityNode:
    """Runtime node binding an EntityDef to its ECS entity ID and Rapier physics body."""

    __slots__ = (
        "entity_def",
        "sector_id",
        "world_transform",
        "ecs_id",
        "has_rigid_body",
        "compound_body_ids",
        "children",
        "properties",
        "scripts",
    )

    def __init__(self, entity_def: EntityDef, sector_id: str | None = None) -> None:
        self.entity_def = entity_def
        self.sector_id: str | None = sector_id
        self.world_transform: TransformDef = entity_def.transform
        self.ecs_id: int | None = None
        self.has_rigid_body: bool = False
        self.compound_body_ids: list[int] = []
        self.children: list[MapEntityNode] = []
        self.properties: dict[str, Any] = dict(entity_def.properties)
        self.scripts: list[Any] = []

    @property
    def id(self) -> str:
        return self.entity_def.id

    def spawn(
        self,
        app: ProjectApp,
        parent_transform: TransformDef | None = None,
        prefab_mgr: PrefabManager | None = None,
    ) -> MapEntityNode:
        """Instantiates this entity and all children into ECS and Rapier physics."""
        # 1. Resolve world transform: M_world = M_parent * M_local
        if parent_transform is not None:
            self.world_transform = combine_transforms(parent_transform, self.entity_def.transform)
        else:
            self.world_transform = self.entity_def.transform

        # 2. If this entity references a prefab, resolve template and children
        if self.entity_def.prefab is not None and prefab_mgr is not None:
            prefab_inst = prefab_mgr.instantiate(
                self.entity_def.prefab,
                instance_id=self.entity_def.id,
                property_overrides=self.entity_def.property_overrides,
            )
            # Copy prefab visual/collision if not overridden
            if self.entity_def.visual is None and prefab_inst.visual is not None:
                self.entity_def.visual = prefab_inst.visual
            if self.entity_def.collision is None and prefab_inst.collision is not None:
                self.entity_def.collision = prefab_inst.collision
            if not self.entity_def.children and prefab_inst.children:
                self.entity_def.children = prefab_inst.children
            # Merge properties
            self.properties.update(prefab_inst.properties)

        # 3. Determine visual & collision requirements
        has_visual = (self.entity_def.visual is not None) and self.entity_def.visual.is_visible
        vis = self.entity_def.visual
        mesh_half_extents: tuple[float, float, float] | None = None
        resolved_shape = vis.shape if (has_visual and vis is not None) else "cube"

        if has_visual and vis is not None and vis.mesh_path is not None:
            # Load the cooked .pm_mesh through the existing ResourceCache/MegaBuffer
            # path and register it as a dynamic ECS shape. The mesh key is the
            # vpath so identical meshes dedupe to one MegaBuffer allocation.
            mesh_key = vis.mesh_path
            pm_mesh = app.pipeline.resources.load_mesh(vis.mesh_path)
            app.pipeline.load_cooked_mesh(mesh_key, vis.mesh_path)
            app.ecs.register_shape(mesh_key, (0.5, 0.5, 0.5))
            resolved_shape = mesh_key
            b = pm_mesh.bounds
            mesh_half_extents = (
                max(abs(b.aabb_min[0]), abs(b.aabb_max[0])),
                max(abs(b.aabb_min[1]), abs(b.aabb_max[1])),
                max(abs(b.aabb_min[2]), abs(b.aabb_max[2])),
            )

        collision = self.entity_def.resolved_collision()
        if (
            collision is None
            and mesh_half_extents is not None
            and (self.entity_def.collision is None or self.entity_def.collision.enabled)
            and (self.entity_def.physics is None or self.entity_def.physics.role.value != "none")
        ):
            sx, sy, sz = self.world_transform.scale
            collision = CollisionDef(
                enabled=True,
                body_type="fixed",
                shape="box",
                dimensions=(
                    max(0.01, mesh_half_extents[0] * sx),
                    max(0.01, mesh_half_extents[1] * sy),
                    max(0.01, mesh_half_extents[2] * sz),
                ),
            )

        # 4. Allocate ECS Entity if visual or collision is active
        # (pure triggers without visual or physics do not need an ECS entity)
        if has_visual or (collision is not None and collision.enabled):
            pos = self.world_transform.position
            rot = self.world_transform.rotation
            scale = self.world_transform.scale if has_visual else (0.0, 0.0, 0.0)

            shape = resolved_shape
            color = vis.color if (has_visual and vis is not None) else (0.0, 0.0, 0.0)
            roughness = vis.roughness if (has_visual and vis is not None) else 0.5
            metallic = vis.metallic if (has_visual and vis is not None) else 0.0
            ao = vis.ao if (has_visual and vis is not None) else 1.0
            emissive = vis.emissive_intensity if (has_visual and vis is not None) else 0.0
            layer_idx = vis.layer_idx if (has_visual and vis is not None) else 0
            mat_id = vis.material if (has_visual and vis is not None) else None

            is_static = (collision.body_type == "fixed") if (collision and collision.enabled) else True

            # The sphere primitive mesh is generated with radius 1.0 (diameter 2.0),
            # while every other primitive is a unit shape (half-extent 0.5). Scale
            # the sphere visual by 0.5 so its rendered radius matches the authored
            # transform scale and the collider radius (which uses the same scale).
            visual_scale = scale
            if has_visual and vis is not None and vis.shape == "sphere":
                visual_scale = (scale[0] * 0.5, scale[1] * 0.5, scale[2] * 0.5)

            # Register with ECS
            entity_id = app.ecs.create_entity(
                shape=shape,
                mesh_half_extents=mesh_half_extents,
                position=pos,
                rotation=rot,
                scale=visual_scale,
                color=color,
                roughness=roughness,
                metallic=metallic,
                ao=ao,
                emissive_intensity=emissive,
                layer_idx=layer_idx,
                material_id=mat_id,
                is_static=is_static,
            )
            self.ecs_id = entity_id

            if not has_visual:
                # Suppress AABB culling extent so invisible colliders/triggers are not drawn
                dense_idx = app.ecs.pool.get_dense_index(entity_id)
                if dense_idx >= 0:
                    app.ecs.local_half_extents[dense_idx] = (0.0, 0.0, 0.0)
                    app.ecs.scales[dense_idx] = (0.0, 0.0, 0.0)
                    app.ecs.recompute_matrix(dense_idx)

            # 5. Attach Rapier physics rigid body and collider(s) if enabled
            if collision is not None and collision.enabled:
                self._attach_collision(app, collision, entity_id, pos, rot, is_static)

                # Configure dynamic properties and register with prop manager
                if collision.body_type == "dynamic":
                    phys = self.entity_def.resolved_physics()
                    lin_damp = phys.linear_damping if phys is not None else 0.05
                    ang_damp = phys.angular_damping if phys is not None else 0.1
                    app.physics.set_damping(entity_id, linear=lin_damp, angular=ang_damp)

        # 6. Instantiate attached behavioral scripts
        from engine.world.mapping.script_runner import get_script_class

        for script_def in self.entity_def.scripts:
            cls = get_script_class(script_def.script_type, app=app)
            if cls is not None:
                instance = cls()
                self.scripts.append(instance)
                try:
                    instance.on_spawn(self, app, script_def.params)
                    if hasattr(app, "map_manager") and app.map_manager is not None:
                        app.map_manager.script_runner.attach_script(instance)
                except Exception:
                    # Re-raise so Sector-level activation rollback owns cleanup.
                    raise

        # 7. Register trigger zone if defined or auto-derived from SENSOR role
        trigger_def = self.entity_def.trigger
        if trigger_def is None and self.entity_def.physics is not None:
            from engine.world.mapping.schema import PhysicsRole, TriggerDef

            if self.entity_def.physics.role == PhysicsRole.SENSOR:
                dim = self.entity_def.physics.dimensions
                if dim is None:
                    dim = tuple(0.5 * s for s in self.world_transform.scale)
                trigger_def = TriggerDef(shape=self.entity_def.physics.shape or "box", dimensions=dim)
                self.entity_def.trigger = trigger_def

        if trigger_def is not None:
            if hasattr(app, "map_manager") and app.map_manager is not None:
                app.map_manager.trigger_system.register_trigger(self, trigger_def)

        # 8. Recursively spawn children
        for child_def in self.entity_def.children:
            child_node = MapEntityNode(child_def, sector_id=self.sector_id)
            self.children.append(child_node)
            child_node.spawn(app, parent_transform=self.world_transform, prefab_mgr=prefab_mgr)

        return self

    def _attach_collision(self, app, collision, entity_id, pos, rot, is_static) -> None:
        """Creates one rigid body and attaches the collider(s) for a collision intent.

        Compound collision attaches multiple colliders to a single body using
        local offsets/rotations. Convex/trimesh use the W2A1 mesh collider APIs.
        """
        shape = collision.shape

        if shape == "compound":
            app.physics.create_body(
                entity_id=entity_id,
                body_type=collision.body_type,
                position=pos,
                rotation=rot,
            )
            self.has_rigid_body = True
            for sub in collision.compound or []:
                self._attach_sub_collider(app, entity_id, sub, collision)
            return

        app.physics.create_body(
            entity_id=entity_id,
            body_type=collision.body_type,
            position=pos,
            rotation=rot,
        )
        self.has_rigid_body = True

        if shape == "convex":
            flat = [c for v in (collision.vertices or ()) for c in v]
            app.physics.attach_convex_hull_collider(
                entity_id,
                flat,
                density=collision.density,
                friction=collision.friction,
                restitution=collision.restitution,
            )
        elif shape == "trimesh":
            flat_v = [c for v in (collision.vertices or ()) for c in v]
            flat_i = [i for t in (collision.indices or ()) for i in t]
            app.physics.attach_trimesh_collider(
                entity_id,
                flat_v,
                flat_i,
                friction=collision.friction,
                restitution=collision.restitution,
            )
        else:
            app.physics.attach_primitive_collider(
                entity_id=entity_id,
                shape_type=shape,
                dimensions=collision.dimensions,
                density=collision.density,
                friction=collision.friction,
                restitution=collision.restitution,
            )

    def _attach_sub_collider(self, app, entity_id, sub, collision) -> None:
        """Attaches one compound child collider to the parent body with a local transform."""
        if sub.shape == "convex":
            flat = [c for v in (sub.vertices or ()) for c in v]
            app.physics.attach_convex_hull_collider(
                entity_id,
                flat,
                density=collision.density,
                friction=sub.friction,
                restitution=sub.restitution,
                offset=sub.offset,
                rotation=sub.rotation,
            )
        elif sub.shape == "trimesh":
            flat_v = [c for v in (sub.vertices or ()) for c in v]
            flat_i = [i for t in (sub.indices or ()) for i in t]
            app.physics.attach_trimesh_collider(
                entity_id,
                flat_v,
                flat_i,
                friction=sub.friction,
                restitution=sub.restitution,
                offset=sub.offset,
                rotation=sub.rotation,
            )
        else:
            app.physics.attach_primitive_collider(
                entity_id=entity_id,
                shape_type=sub.shape,
                dimensions=sub.dimensions,
                density=collision.density,
                friction=sub.friction,
                restitution=sub.restitution,
                offset=sub.offset,
                rotation=sub.rotation,
            )

    def teardown(self, app: ProjectApp) -> None:
        """Tears down all children and destroys ECS entities and Rapier bodies."""
        # 1. Teardown children first
        for child in self.children:
            try:
                child.teardown(app)
            except Exception as exc:
                _LOGGER.warning(
                    "Failed to teardown child node '%s'",
                    child.id,
                    exc_info=exc,
                )
        self.children.clear()

        # 2. Detach scripts and trigger zones
        if hasattr(app, "map_manager") and app.map_manager is not None:
            for script in self.scripts:
                try:
                    detached = app.map_manager.script_runner.detach_script(script)
                    if not detached:
                        # A script that failed during on_spawn may never have been
                        # attached to the runner, but it is still owned by this node.
                        script.on_despawn()
                except Exception as exc:
                    _LOGGER.warning(
                        "Failed to detach script '%s'",
                        type(script).__name__,
                        exc_info=exc,
                    )
            if self.entity_def.trigger is not None:
                try:
                    app.map_manager.trigger_system.unregister_node_triggers(self)
                except Exception as exc:
                    _LOGGER.warning(
                        "Failed to unregister triggers for node '%s'",
                        self.id,
                        exc_info=exc,
                    )
        else:
            for script in self.scripts:
                try:
                    script.on_despawn()
                except Exception as exc:
                    _LOGGER.warning(
                        "Failed to call on_despawn for script '%s'",
                        type(script).__name__,
                        exc_info=exc,
                    )
        self.scripts.clear()

        # 3. Unregister dynamic prop and remove Rapier physics body + compound bodies
        for sub_eid in self.compound_body_ids:
            try:
                app.physics.remove_body(sub_eid)
            except Exception as exc:
                _LOGGER.warning(
                    "Failed to remove compound physics body %d",
                    sub_eid,
                    exc_info=exc,
                )
            try:
                if app.ecs.is_alive(sub_eid):
                    app.ecs.destroy_entity(sub_eid)
            except Exception as exc:
                _LOGGER.warning(
                    "Failed to destroy compound ECS entity %d",
                    sub_eid,
                    exc_info=exc,
                )
        self.compound_body_ids.clear()

        if self.ecs_id is not None:
            if self.has_rigid_body:
                try:
                    app.physics.remove_body(self.ecs_id)
                except Exception as exc:
                    _LOGGER.warning(
                        "Failed to remove physics body %d",
                        self.ecs_id,
                        exc_info=exc,
                    )
                self.has_rigid_body = False

        # 4. Destroy ECS entity
        if self.ecs_id is not None:
            try:
                if app.ecs.is_alive(self.ecs_id):
                    app.ecs.destroy_entity(self.ecs_id)
            except Exception as exc:
                _LOGGER.warning(
                    "Failed to destroy ECS entity %d",
                    self.ecs_id,
                    exc_info=exc,
                )
            self.ecs_id = None

    def collect_all_ecs_ids(self) -> list[int]:
        """Collects all active ECS entity IDs in this entity node and its descendant subtree."""
        ids: list[int] = []
        if self.ecs_id is not None:
            ids.append(self.ecs_id)
        ids.extend(self.compound_body_ids)
        for child in self.children:
            ids.extend(child.collect_all_ecs_ids())
        return ids

    def find_by_id(self, target_id: str) -> MapEntityNode | None:
        """Finds this node or any descendant matching the given string ID."""
        if self.entity_def.id == target_id:
            return self
        for child in self.children:
            found = child.find_by_id(target_id)
            if found is not None:
                return found
        return None
