"""Collision Geometry Debug View.

Visualizes the ACTUAL runtime physical collider geometry (as recorded by the
physics backend) over the normally rendered scene. This is a visualization-only
system: it never creates, modifies, or queries physical colliders.

The debug geometry is derived from ``PhysicsManager`` collider metadata, which
records the exact collider descriptors passed to Rapier at attach time. Body
world transforms are read from the live physics runtime each frame, so the
overlay tracks dynamic/moving bodies correctly.

Contract (MFH-2/MFH-3):
    world collider geometry = body_world_transform * collider_local_geometry
    compound child world    = body_world_transform * child_local_transform
Entity visual scale is NOT applied to explicit collider geometry.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from engine.debug.debug_draw import DebugDraw
    from engine.physics.rapier_world import PhysicsManager

# Bright green for active solid colliders.
_COLLIDER_COLOR = (0.15, 1.0, 0.25, 1.0)


class CollisionDebugRenderer:
    """Draws runtime physical collider geometry into a DebugDraw instance."""

    __slots__ = ("_color",)

    def __init__(self, color: tuple[float, float, float, float] = _COLLIDER_COLOR) -> None:
        self._color = color

    def render(
        self,
        debug_draw: "DebugDraw",
        physics: "PhysicsManager",
    ) -> int:
        """Submits collider debug geometry for every tracked body.

        Returns the number of collider descriptors visualized (0 when nothing
        is drawn). Reads current body transforms from the physics runtime.
        """
        if debug_draw is None or physics is None:
            return 0

        all_meta = physics.get_all_collider_meta()
        if not all_meta:
            return 0

        drawn = 0
        for entity_id, colliders in all_meta.items():
            if not colliders:
                continue
            try:
                tx, ty, tz, qx, qy, qz, qw = physics.get_transform(entity_id)
            except Exception:
                # Body may have been removed between metadata read and query.
                continue
            body_pos = (tx, ty, tz)
            body_rot = (qx, qy, qz, qw)
            for meta in colliders:
                self._draw_collider(debug_draw, body_pos, body_rot, meta)
                drawn += 1
        return drawn

    def _draw_collider(
        self,
        debug_draw: "DebugDraw",
        body_pos: tuple[float, float, float],
        body_rot: tuple[float, float, float, float],
        meta: dict[str, Any],
    ) -> None:
        """Draws a single collider descriptor in world space."""
        ctype = meta.get("type")
        dims = meta.get("dimensions")
        offset = meta.get("offset")
        local_rot = meta.get("rotation")
        color = self._color

        # Compose body world transform with collider-local transform.
        world_pos, world_rot = debug_draw._compose(body_pos, body_rot, offset, local_rot)

        if ctype in ("box", "cube", "round_box"):
            if dims is None or len(dims) < 3:
                return
            debug_draw.draw_oriented_box(
                world_pos, (dims[0], dims[1], dims[2]), world_rot, color=color
            )
        elif ctype == "sphere":
            if dims is None or len(dims) < 1:
                return
            debug_draw.draw_oriented_sphere(world_pos, dims[0], color=color)
        elif ctype == "capsule":
            if dims is None or len(dims) < 2:
                return
            debug_draw.draw_oriented_capsule(
                world_pos, dims[0], dims[1], world_rot, color=color
            )
        elif ctype == "cylinder":
            if dims is None or len(dims) < 2:
                return
            debug_draw.draw_oriented_cylinder(
                world_pos, dims[0], dims[1], world_rot, color=color
            )
        elif ctype == "cone":
            if dims is None or len(dims) < 2:
                return
            debug_draw.draw_oriented_cone(
                world_pos, dims[0], dims[1], world_rot, color=color
            )
        elif ctype == "plane":
            if dims is None or len(dims) < 3:
                return
            debug_draw.draw_oriented_plane(
                world_pos, dims[0], dims[1], dims[2], world_rot, color=color
            )
        elif ctype == "convex":
            verts = meta.get("vertices")
            if not verts:
                return
            debug_draw.draw_convex_hull(
                verts, body_pos, body_rot, offset, local_rot, color=color
            )
        elif ctype == "trimesh":
            verts = meta.get("vertices")
            indices = meta.get("indices")
            if not verts or not indices:
                return
            debug_draw.draw_trimesh(
                verts, indices, body_pos, body_rot, offset, local_rot, color=color
            )
        # Unknown collider types are silently skipped (no misleading geometry).


__all__ = ["CollisionDebugRenderer"]
