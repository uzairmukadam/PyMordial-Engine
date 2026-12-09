"""Player Module — minimal capsule character controller.

A small, reusable player built on public Core APIs only:

- ``engine.physics`` for the capsule rigid body, transform, and ground raycast
- ``engine.input`` for normalized movement/jump intent (keyboard + gamepad)
- the Camera Module's public API for camera-relative movement direction

The Module owns its configuration schema (``PlayerConfig``) and lifecycle. The
Project chooses configuration values and whether to load the Module.

Ownership model (SLH-1C): the authored ``player`` entity is a *spawn/config
descriptor* only. The Player Module creates and owns the actual runtime ECS
entity for the current Map, so the runtime player survives individual Sector
activation/deactivation. The runtime player is Map-bounded: it is destroyed on
``on_map_end`` and recreated on ``on_map_start``.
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

    # Authored descriptor id used to read spawn/config data from the Map.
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
        # Jump input trace (temporary diagnostic)
        self._jump_trace_enabled = False
        self._jump_trace_log: list[str] = []
        # Jump press detected during variable update (runs every frame)
        self._jump_pressed_this_frame = False
        self._app: "ProjectApp | None" = None

    # -- lifecycle ---------------------------------------------------------

    def on_attach(self, app: "ProjectApp") -> None:
        """Attach the Module. Runtime player creation is Map-bounded.

        If a Map is already authoritative when the Module attaches, create the
        runtime player immediately; otherwise ``on_map_start`` will do it.
        """
        self._app = app
        self._attached = True
        if app.map_manager.active_sectors:
            self._create_runtime_player(app)

    def on_map_start(self, app: "ProjectApp") -> None:
        """Create the current-Map runtime player from the authored descriptor."""
        self._create_runtime_player(app)

    def on_map_end(self, app: "ProjectApp") -> None:
        """Destroy the current-Map runtime player. Idempotent."""
        self._destroy_runtime_player(app)

    def _spawn_descriptor(self, app: "ProjectApp"):
        """Return the authored player descriptor EntityDef, if present."""
        for sector in app.map_manager.active_sectors.values():
            sector_def = getattr(sector, "sector_def", None)
            if sector_def is None:
                continue
            for entity in sector_def.entities:
                if entity.id == self._ENTITY_ID and entity.get_property("capability") == "player":
                    return entity
        return None

    def _create_runtime_player(self, app: "ProjectApp") -> None:
        """Create the Module-owned runtime player ECS entity + controller."""
        if self._entity_id is not None:
            return

        descriptor = self._spawn_descriptor(app)
        if descriptor is None:
            return

        pos = tuple(float(c) for c in descriptor.transform.position)
        rot = tuple(float(c) for c in descriptor.transform.rotation)
        scale = tuple(float(c) for c in descriptor.transform.scale)

        entity_id = app.ecs.create_entity(
            position=pos,
            rotation=rot,
            scale=scale,
            shape="capsule",
            color=(0.25, 0.55, 0.95),
            roughness=0.45,
            metallic=0.0,
            is_static=False,
        )
        self._entity_id = entity_id

        app.physics.create_character_controller(
            entity_id,
            half_height=self.config.capsule_half_height,
            radius=self.config.capsule_radius,
            max_slope_deg=45.0,
            step_height=0.3,
            snap_to_ground=0.2,
            position=pos,
        )

    def _destroy_runtime_player(self, app: "ProjectApp") -> None:
        """Destroy the Module-owned runtime player and reset movement state."""
        entity_id = self._entity_id
        self._entity_id = None
        self._grounded = False
        self._vy = 0.0
        self._jump_requested = False
        self._jump_buffer_remaining = 0.0
        if entity_id is None:
            return
        try:
            app.physics.remove_body(entity_id)
        except Exception:
            pass
        try:
            if app.ecs.is_alive(entity_id):
                app.ecs.destroy_entity(entity_id)
        except Exception:
            pass

    def on_fixed_update(self, app: "ProjectApp", dt: float) -> None:
        """Apply gravity, ground detection, and camera-relative movement."""
        if not self._attached or self._entity_id is None:
            return

        # ---- Vertical velocity (gravity + jump) ----
        # Jump request is now created in on_update (runs every frame).
        # Here we only handle execution and buffer expiration.

        if self._grounded:
            if self._vy < 0.0:
                self._vy = 0.0
            if self._jump_requested:
                self._jump_trace("JUMP_EXECUTED", app, dt)
                self._vy = self.config.jump_speed
                self._jump_requested = False
                self._jump_buffer_remaining = 0.0
        else:
            self._vy -= self.config.gravity * dt
            # Let an unfulfilled jump request expire while airborne.
            if self._jump_requested:
                self._jump_buffer_remaining -= dt
                if self._jump_buffer_remaining <= 0.0:
                    self._jump_trace("JUMP_REQUEST_EXPIRED", app, dt)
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

    def on_update(self, app: "ProjectApp", dt: float) -> None:
        """Variable update: runs every frame. Detect jump presses here so they
        are captured even on frames where no fixed update runs."""
        if not self._attached or self._entity_id is None:
            return
        
        # Detect jump press during variable update (runs every frame)
        if app.input_manager.is_action_pressed("jump"):
            if not self._jump_requested:
                self._jump_trace("JUMP_REQUEST_CREATED", app, 0.0, reason="pressed_in_update")
            self._jump_requested = True
            self._jump_buffer_remaining = self.config.jump_buffer_seconds
            self._jump_pressed_this_frame = True
        else:
            self._jump_pressed_this_frame = False

    def on_detach(self, app: "ProjectApp") -> None:
        self._destroy_runtime_player(app)
        self._attached = False

    # -- public API --------------------------------------------------------

    @property
    def grounded(self) -> bool:
        """True when the player was grounded on the last fixed tick."""
        return self._grounded

    @property
    def entity_id(self) -> int | None:
        """Current-Map runtime player ECS ID (ephemeral), or None."""
        return self._entity_id

    def get_position(self) -> tuple[float, float, float] | None:
        """Current runtime player world position, or None when no player exists."""
        if self._entity_id is None or self._app is None:
            return None
        try:
            proxy = self._app.ecs.get_transform_proxy(self._entity_id)
        except Exception:
            return None
        p = proxy.position
        return (float(p[0]), float(p[1]), float(p[2]))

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

    def _jump_trace(self, event: str, app: "ProjectApp", dt: float, reason: str = "") -> None:
        """Emit a jump trace event for diagnostics."""
        if not self._jump_trace_enabled:
            return
        engine_loop = getattr(app, "engine_loop", None)
        frame = getattr(engine_loop, "total_frames", 0) if engine_loop else 0
        fixed = getattr(engine_loop, "fixed_tick_count", 0) if engine_loop else 0
        grounded = self._grounded
        requested = self._jump_requested
        buffer = self._jump_buffer_remaining
        vy = self._vy
        self._jump_trace_log.append(
            f"[JumpTrace] frame={frame} fixed={fixed} event={event} "
            f"grounded={grounded} requested={requested} buffer={buffer:.3f} vy={vy:.3f} reason={reason}"
        )

    def enable_jump_trace(self, enabled: bool = True) -> None:
        """Enable or disable jump input tracing."""
        self._jump_trace_enabled = enabled
        if enabled:
            self._jump_trace_log.clear()

    def get_jump_trace(self) -> list[str]:
        """Return the collected jump trace log."""
        return list(self._jump_trace_log)

    @staticmethod
    def _find_camera_module(app: "ProjectApp"):
        """Locate the attached Camera Module by its public capability, if present."""
        for module in getattr(app, "_modules", ()):
            if hasattr(module, "get_horizontal_forward") and hasattr(module, "get_horizontal_right"):
                return module
        return None

    def on_update(self, app: "ProjectApp", dt: float) -> None:
        """Variable update: runs every frame. Detect jump presses here so they
        are captured even on frames where no fixed update runs."""
        if not self._attached or self._entity_id is None:
            return
        
        # Detect jump press during variable update (runs every frame)
        if app.input_manager.is_action_pressed("jump"):
            if not self._jump_requested:
                self._jump_trace("JUMP_REQUEST_CREATED", app, 0.0, reason="pressed_in_update")
            self._jump_requested = True
            self._jump_buffer_remaining = self.config.jump_buffer_seconds
            self._jump_pressed_this_frame = True
        else:
            self._jump_pressed_this_frame = False


__all__ = ["Player", "PlayerConfig"]
