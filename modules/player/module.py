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
        # Jump request buffer: when a jump press arrives while the player is
        # not yet grounded-eligible, remember it briefly so it can still
        # execute once eligibility is reached within the buffer window.
        self._jump_requested = False
        self._jump_buffer_remaining = 0.0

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

        # Collision-aware kinematic character controller (capsule body + KCC).
        app.physics.create_character_controller(
            entity_id,
            half_height=self.config.capsule_half_height,
            radius=self.config.capsule_radius,
            max_slope_deg=45.0,
            step_height=0.3,
            snap_to_ground=0.2,
            position=pos,
        )
        self._attached = True

    def on_fixed_update(self, app: "ProjectApp", dt: float) -> None:
        """Apply gravity, ground detection, and camera-relative movement."""
        if not self._attached or self._entity_id is None:
            return

        # ---- Vertical velocity (gravity + jump) ----
        # Record a jump request while the buffer window is open.
        if app.input_manager.is_action_pressed("jump"):
            self._jump_requested = True
            self._jump_buffer_remaining = self.config.jump_buffer_seconds

        if self._grounded:
            if self._vy < 0.0:
                self._vy = 0.0
            if self._jump_requested:
                self._vy = self.config.jump_speed
                self._jump_requested = False
                self._jump_buffer_remaining = 0.0
        else:
            self._vy -= self.config.gravity * dt
            # Let an unfulfilled jump request expire while airborne.
            if self._jump_requested:
                self._jump_buffer_remaining -= dt
                if self._jump_buffer_remaining <= 0.0:
                    self._jump_requested = False
                    self._jump_buffer_remaining = 0.0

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

        # ---- One collision-aware movement resolver (horizontal + vertical) ----
        desired = (vx * dt, self._vy * dt, vz * dt)
        _edx, _edy, _edz, grounded, _sliding = app.physics.move_character(
            self._entity_id, desired[0], desired[1], desired[2], dt
        )
        self._grounded = grounded

        # ---- Write resolved position back to ECS (physics already updated) ----
        tx, ty, tz, _qx, _qy, _qz, _qw = app.physics.get_transform(self._entity_id)
        proxy = app.ecs.get_transform_proxy(self._entity_id)
        proxy.position = (tx, ty, tz)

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
