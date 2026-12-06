"""Player Module — minimal capsule character controller.

A small, reusable player built on public Core APIs only:

- ``engine.physics`` for the capsule rigid body, transform, and ground raycast
- ``engine.input`` for normalized movement/jump intent (keyboard + gamepad)
- the Camera Module's public API for camera-relative movement direction

The Module owns its configuration schema (``PlayerConfig``) and lifecycle. The
Project chooses configuration values and whether to load the Module. The player
entity is declared in world data (a ``player`` capability entity) and bound here
by id, following the "scene declares WHAT exists; a Module supplies HOW it
behaves" pattern.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from engine.app.module import ProjectModule

from .config import PlayerConfig

if TYPE_CHECKING:
    from engine.app.project_app import ProjectApp


class Player(ProjectModule):
    """Minimal capsule player: camera-relative movement, gravity, grounded jump."""

    name = "Player"

    # Entity id declared in world data for the player.
    _ENTITY_ID = "player"

    def __init__(self, config: PlayerConfig | None = None) -> None:
        self.config = config if config is not None else PlayerConfig()
        self._entity_id: int | None = None
        self._attached = False
        self._grounded = False
        self._vy = 0.0

    # -- lifecycle ---------------------------------------------------------

    def on_attach(self, app: "ProjectApp") -> None:
        """Bind to the declared player entity and attach a kinematic capsule body."""
        node = app.map_manager.find_entity(self._ENTITY_ID)
        if node is None or node.ecs_id is None:
            raise RuntimeError(
                f"Player Module requires a '{self._ENTITY_ID}' entity with a visual in the scene"
            )

        entity_id = node.ecs_id
        self._entity_id = entity_id

        proxy = app.ecs.get_transform_proxy(entity_id)
        pos = (float(proxy.position[0]), float(proxy.position[1]), float(proxy.position[2]))

        app.physics.create_body(entity_id, body_type="kinematic_position", position=pos)
        app.physics.attach_primitive_collider(
            entity_id,
            shape_type="capsule",
            dimensions=(self.config.capsule_half_height, self.config.capsule_radius),
            friction=0.0,
            restitution=0.0,
        )
        self._attached = True

    def on_fixed_update(self, app: "ProjectApp", dt: float) -> None:
        """Apply gravity, ground detection, and camera-relative movement."""
        if not self._attached or self._entity_id is None:
            return

        proxy = app.ecs.get_transform_proxy(self._entity_id)
        pos = proxy.position
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])

        # ---- Ground detection via downward raycast from just below the capsule ----
        # The ray must start OUTSIDE the player's own capsule collider, otherwise
        # a solid ray originating inside it self-hits at toi=0 and the player is
        # permanently "grounded" (which also permits infinite air-jumps).
        capsule_bottom = self.config.capsule_half_height + self.config.capsule_radius
        ray_origin = (px, py - capsule_bottom - 0.02, pz)
        hit = app.physics.raycast(
            ray_origin,
            (0.0, -1.0, 0.0),
            max_distance=self.config.ground_check_distance + 0.02,
        )
        self._grounded = hit is not None

        # ---- Vertical velocity (gravity + jump) ----
        if self._grounded:
            if self._vy < 0.0:
                self._vy = 0.0
            if app.input_manager.is_action_pressed("jump"):
                self._vy = self.config.jump_speed
        else:
            self._vy -= self.config.gravity * dt

        # ---- Horizontal movement (camera-relative) ----
        move_x = app.input_manager.get_axis("move_right")
        move_y = app.input_manager.get_axis("move_forward")
        vx = 0.0
        vz = 0.0
        if move_x != 0.0 or move_y != 0.0:
            fwd = self._camera_forward(app)
            right = self._camera_right(app)
            dx = fwd[0] * move_y + right[0] * move_x
            dz = fwd[2] * move_y + right[2] * move_x
            length = math.sqrt(dx * dx + dz * dz)
            if length > 1e-6:
                dx /= length
                dz /= length
            vx = dx * self.config.move_speed
            vz = dz * self.config.move_speed

        # ---- Integrate and write back to physics + ECS ----
        new_x = px + vx * dt
        new_y = py + self._vy * dt
        new_z = pz + vz * dt
        app.physics.set_transform(self._entity_id, (new_x, new_y, new_z))
        proxy.position = (new_x, new_y, new_z)

    def on_detach(self, app: "ProjectApp") -> None:
        if self._entity_id is not None:
            try:
                app.physics.remove_body(self._entity_id)
            except Exception:
                pass
        self._entity_id = None
        self._attached = False
        self._grounded = False
        self._vy = 0.0

    # -- public API --------------------------------------------------------

    @property
    def grounded(self) -> bool:
        """True when the player was grounded on the last fixed tick."""
        return self._grounded

    # -- helpers -----------------------------------------------------------

    def _camera_forward(self, app: "ProjectApp") -> tuple[float, float, float]:
        """Camera horizontal forward via the Camera Module's public API, else world -Z."""
        cam = self._find_camera_module(app)
        if cam is not None:
            return cam.get_horizontal_forward()
        return (0.0, 0.0, -1.0)

    def _camera_right(self, app: "ProjectApp") -> tuple[float, float, float]:
        """Camera horizontal right via the Camera Module's public API, else world +X."""
        cam = self._find_camera_module(app)
        if cam is not None:
            return cam.get_horizontal_right()
        return (1.0, 0.0, 0.0)

    @staticmethod
    def _find_camera_module(app: "ProjectApp"):
        """Locate the attached Camera Module by its public capability, if present."""
        for module in getattr(app, "_modules", ()):
            if hasattr(module, "get_horizontal_forward") and hasattr(module, "get_horizontal_right"):
                return module
        return None


__all__ = ["Player", "PlayerConfig"]
