"""Capsule-based character controller (Core-only module).

A character is a dynamic capsule rigid body. The controller samples the
semantic Input Actions (``move``, ``jump``) and produces camera-relative
horizontal movement with gravity/jumping handled by physics. The camera rig is
supplied as a yaw source so movement always follows where the player looks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from engine import (
    BodyDescription,
    BodyType,
    ColliderDescription,
    ColliderShape,
    Module,
    PhysicsBody,
    QueryFilter,
    build_manifest,
)


@dataclass(slots=True)
class CharacterSettings:
    """Tunables for the capsule character controller."""

    radius: float = 0.35
    half_height: float = 0.55
    move_speed: float = 5.5
    sprint_speed: float = 8.5
    acceleration: float = 40.0
    air_control: float = 0.35
    jump_speed: float = 7.0
    ground_check_extra: float = 0.15
    move_action: str = "move"
    jump_action: str = "jump"
    sprint_action: str = "sprint"


def _move_towards(current: float, target: float, max_delta: float) -> float:
    delta = target - current
    if abs(delta) <= max_delta:
        return target
    return current + math.copysign(max_delta, delta)


class CharacterController:
    """Drives a dynamic capsule character body from semantic actions."""

    def __init__(self, settings: CharacterSettings | None = None) -> None:
        self.settings = settings if settings is not None else CharacterSettings()
        self.entity = None
        self.body = None
        self.actions = None
        self._camera_yaw_resolver: Callable[[], float] | None = None
        self.grounded = False
        self.velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.facing_yaw = 0.0

    # ------------------------------------------------------------------ setup
    def spawn(self, app, position=(0.0, 1.0, 0.0), rotation=(0.0, 0.0, 0.0, 1.0)):
        """Create the character entity, capsule body and collider."""
        if app.physics is None:
            raise RuntimeError("CharacterController.spawn requires app.start_physics()")
        app.start_world()
        settings = self.settings
        pos = (float(position[0]), float(position[1]), float(position[2]))
        rot = tuple(float(v) for v in rotation)
        entity = app.world.create_entity()
        app.ecs.add_transform(entity)
        # Visual scale stays unit; the capsule mesh is built at the real size
        # by the project (radius/half_height).
        app.ecs.set_trs(entity, pos, rot, (1.0, 1.0, 1.0))
        body = app.world.create_body_for_entity(
            entity,
            BodyDescription(
                body_type=BodyType.DYNAMIC,
                position=pos,
                rotation=rot,
                linear_damping=0.0,
                angular_damping=2.0,
                ccd_enabled=True,
            ),
            ColliderDescription(
                shape=ColliderShape.CAPSULE,
                dimensions=(float(settings.half_height), float(settings.radius)),
                friction=0.0,
                restitution=0.0,
            ),
        )
        # Keep the capsule upright: lock physics rotation so collisions
        # cannot tip it over.
        if app.physics is not None:
            app.physics.set_body_rotation_locked(body, True)
        self.entity = entity
        self.body = body
        self.grounded = False
        self.velocity = (0.0, 0.0, 0.0)
        return entity

    def bind(self, app, entity, body=None):
        """Bind the controller to an existing entity and its physics body."""
        if body is None:
            component = app.ecs.get_component(entity, PhysicsBody)
            if component is None:
                raise RuntimeError("Entity has no PhysicsBody component")
            body = component.body
        if app.physics is not None:
            app.physics.set_body_rotation_locked(body, True)
        self.entity = entity
        self.body = body
        return entity

    def set_actions(self, actions) -> None:
        self.actions = actions

    def set_camera_yaw_resolver(self, resolver: Callable[[], float] | None) -> None:
        self._camera_yaw_resolver = resolver

    def set_camera_rig(self, rig) -> None:
        """Use a camera rig's yaw as the movement reference direction."""
        if rig is None:
            self._camera_yaw_resolver = None
            return
        self._camera_yaw_resolver = lambda: float(getattr(rig, "yaw", 0.0))

    # ------------------------------------------------------------------ state
    def position(self, app) -> tuple[float, float, float]:
        """Current world position of the character."""
        return self._read_position(app)

    def _read_position(self, app) -> tuple[float, float, float]:
        if self.body is not None and app.physics is not None:
            result = app.physics.get_body_transform(self.body)
            if result is not None:
                return result[0]
        transform = app.ecs.get_transform(self.entity)
        if transform is None:
            return (0.0, 0.0, 0.0)
        p = transform.position
        return (float(p[0]), float(p[1]), float(p[2]))

    def _check_grounded(self, app, position: tuple[float, float, float]) -> bool:
        physics = app.physics
        if physics is None or self.body is None:
            return False
        settings = self.settings
        max_distance = float(settings.half_height) + float(settings.radius) + float(
            settings.ground_check_extra
        )
        hit = physics.raycast(
            position,
            (0.0, -1.0, 0.0),
            max_distance,
            query_filter=QueryFilter(exclude_body=self.body, include_sensors=False),
        )
        return hit is not None

    # ------------------------------------------------------------------ update
    def update(self, app, dt: float) -> None:
        """Fixed-step movement/jump logic."""
        if self.entity is None or self.body is None:
            return
        physics = app.physics
        if physics is None:
            return
        if not app.ecs.is_alive(self.entity):
            return
        dt = max(0.0, float(dt))
        if dt <= 0.0:
            return

        position = self._read_position(app)
        grounded = self._check_grounded(app, position)

        move_x = 0.0
        move_y = 0.0
        jump_pressed = False
        sprint = False
        if self.actions is not None:
            try:
                mx, my = self.actions.axis2d(self.settings.move_action)
                if math.isfinite(mx) and math.isfinite(my):
                    move_x, move_y = float(mx), float(my)
            except Exception:
                move_x, move_y = 0.0, 0.0
            try:
                jump_pressed = bool(self.actions.pressed(self.settings.jump_action))
            except Exception:
                jump_pressed = False
            try:
                sprint = bool(self.actions.held(self.settings.sprint_action))
            except Exception:
                sprint = False

        yaw = self.facing_yaw
        if self._camera_yaw_resolver is not None:
            try:
                yaw = float(self._camera_yaw_resolver())
            except Exception:
                yaw = self.facing_yaw
        if not math.isfinite(yaw):
            yaw = 0.0

        # Camera-relative horizontal basis (matches CameraRig yaw convention).
        forward_x = math.sin(yaw)
        forward_z = -math.cos(yaw)
        right_x = math.cos(yaw)
        right_z = math.sin(yaw)
        desired_x = right_x * move_x + forward_x * move_y
        desired_z = right_z * move_x + forward_z * move_y
        mag = math.hypot(desired_x, desired_z)
        if mag > 1.0:
            desired_x /= mag
            desired_z /= mag
            mag = 1.0
        speed = self.settings.sprint_speed if sprint else self.settings.move_speed
        target_vx = desired_x * speed
        target_vz = desired_z * speed

        current = physics.get_body_linear_velocity(self.body)
        if current is None:
            current = (0.0, 0.0, 0.0)
        vx, vy, vz = float(current[0]), float(current[1]), float(current[2])
        control = 1.0 if grounded else float(self.settings.air_control)
        max_delta = float(self.settings.acceleration) * max(0.0, control) * dt
        vx = _move_towards(vx, target_vx, max_delta)
        vz = _move_towards(vz, target_vz, max_delta)

        jumped = False
        if jump_pressed and grounded:
            vy = float(self.settings.jump_speed)
            grounded = False
            jumped = True

        physics.set_body_linear_velocity(self.body, (vx, vy, vz))
        self.velocity = (vx, vy, vz)
        self.grounded = grounded and not jumped

        if mag > 1e-4:
            self.facing_yaw = math.atan2(desired_x, -desired_z)


class CharacterModule(Module):
    MODULE_MANIFEST = build_manifest(
        "pymordial.character",
        entry="pymordial_character.character:CharacterModule",
        description="Capsule character controller with move/jump",
    )

    def __init__(self) -> None:
        self.characters: list[CharacterController] = []

    def add_character(self, character: CharacterController) -> CharacterController:
        self.characters.append(character)
        return character

    def on_attach(self, app) -> None:
        actions_module = app.modules.get("pymordial.input_actions")
        if actions_module is None:
            actions_module = app.modules.get("pymordial.gameplay.actions")
        actions = getattr(actions_module, "actions", None) if actions_module else None
        camera_module = app.modules.get("pymordial.camera")
        rigs = getattr(camera_module, "rigs", ()) if camera_module is not None else ()
        for character in self.characters:
            if actions is not None:
                character.set_actions(actions)
            if len(rigs) == 1:
                character.set_camera_rig(rigs[0])

    def on_fixed_update(self, app, dt: float) -> None:
        for character in self.characters:
            character.update(app, dt)
