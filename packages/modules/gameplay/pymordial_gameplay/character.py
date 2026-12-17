from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from engine import (
    BodyDescription,
    BodyType,
    ColliderDescription,
    ColliderShape,
    Module,
    build_manifest,
)


@dataclass(slots=True)
class CharacterConfig:
    acceleration: float = 20.0
    deceleration: float = 25.0
    max_speed: float = 6.0
    jump_impulse: float = 7.0
    gravity_scale: float = 1.0
    ground_probe_distance: float = 0.15
    collider_half_height: float = 0.45
    collider_radius: float = 0.30

    def __post_init__(self) -> None:
        if self.acceleration < 0.0 or self.deceleration < 0.0:
            raise ValueError("CharacterConfig acceleration and deceleration must be >= 0")
        if self.max_speed < 0.0:
            raise ValueError("CharacterConfig.max_speed must be >= 0")
        if self.jump_impulse < 0.0:
            raise ValueError("CharacterConfig.jump_impulse must be >= 0")
        if self.ground_probe_distance < 0.0:
            raise ValueError("CharacterConfig.ground_probe_distance must be >= 0")
        if self.collider_half_height <= 0.0 or self.collider_radius <= 0.0:
            raise ValueError("CharacterConfig collider dimensions must be > 0")


@dataclass(frozen=True, slots=True)
class MovementIntent:
    planar: tuple[float, float] = (0.0, 0.0)
    jump_requested: bool = False


@dataclass(slots=True)
class CharacterState:
    grounded: bool = False
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    movement_direction: tuple[float, float, float] = (0.0, 0.0, 0.0)
    facing_direction: tuple[float, float, float] = (0.0, 0.0, -1.0)
    ground_normal: tuple[float, float, float] = (0.0, 1.0, 0.0)
    jump_active: bool = False


class CharacterMotor:
    """Deterministic physics-backed planar character motion."""

    def __init__(
        self,
        entity,
        ecs,
        physics,
        body,
        *,
        world=None,
        config: CharacterConfig | None = None,
    ) -> None:
        self.entity = entity
        self.ecs = ecs
        self.physics = physics
        self.world = world
        self.body = body
        self.config = config if config is not None else CharacterConfig()
        self.state = CharacterState()
        self._intent = MovementIntent()
        self._external_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._external_velocity_decay = 1.0

    @classmethod
    def spawn(
        cls,
        world,
        physics,
        *,
        position=(0.0, 1.0, 0.0),
        config: CharacterConfig | None = None,
    ) -> "CharacterMotor":
        entity = world.create_entity()
        world.ecs.add_transform(entity)
        world.ecs.set_position(entity, position)
        body = world.create_body_for_entity(
            entity,
            BodyDescription(
                body_type=BodyType.DYNAMIC,
                position=tuple(position),
                gravity_scale=(config.gravity_scale if config is not None else 1.0),
                linear_damping=0.0,
                angular_damping=1.0,
                can_sleep=False,
            ),
            ColliderDescription(
                shape=ColliderShape.CAPSULE,
                dimensions=(
                    (config.collider_half_height if config is not None else 0.45),
                    (config.collider_radius if config is not None else 0.30),
                ),
                friction=0.0,
            ),
        )
        motor = cls(
            entity,
            world.ecs,
            physics,
            body,
            world=world,
            config=config,
        )
        motor._sync_facing()
        return motor

    def set_movement_intent(
        self,
        planar: tuple[float, float],
        *,
        jump_requested: bool = False,
    ) -> None:
        raw_x = float(planar[0])
        raw_y = float(planar[1])
        if not (math.isfinite(raw_x) and math.isfinite(raw_y)):
            raw_x, raw_y = 0.0, 0.0
        x = max(-1.0, min(1.0, raw_x))
        y = max(-1.0, min(1.0, raw_y))
        self._intent = MovementIntent((x, y), jump_requested)

    def request_jump(self) -> None:
        planar = self._intent.planar
        self._intent = MovementIntent(planar, True)

    def clear_jump_request(self) -> None:
        self._intent = MovementIntent(self._intent.planar, False)

    def apply_external_impulse(self, impulse: tuple[float, float, float]) -> None:
        self.physics.apply_impulse(self.body, tuple(impulse))

    def apply_external_velocity(
        self,
        velocity: tuple[float, float, float],
        *,
        decay: float = 1.0,
    ) -> None:
        self._external_velocity = tuple(float(v) for v in velocity)
        self._external_velocity_decay = max(0.0, min(1.0, float(decay)))

    def fixed_update(self, dt: float) -> None:
        if not math.isfinite(dt) or dt <= 0.0:
            return
        transform = self.ecs.get_transform(self.entity)
        if transform is not None:
            position = tuple(float(v) for v in transform.position)
        else:
            body_transform = self.physics.get_body_transform(self.body)
            position = body_transform[0] if body_transform is not None else (0.0, 0.0, 0.0)

        grounded_before = self.state.grounded
        self._update_ground(position)
        velocity = self.physics.get_body_linear_velocity(self.body)
        vx, vy, vz = velocity if velocity is not None else (0.0, 0.0, 0.0)

        mx, my = self._intent.planar
        desired_x = mx * self.config.max_speed
        desired_z = my * self.config.max_speed
        respond = self.config.acceleration if (mx != 0.0 or my != 0.0) else self.config.deceleration
        vx = self._move_toward(vx, desired_x, respond * dt)
        vz = self._move_toward(vz, desired_z, respond * dt)

        ex, ey, ez = self._external_velocity
        vx += ex
        vy += ey
        vz += ez
        planar_speed = math.sqrt(vx * vx + vz * vz)
        if planar_speed > self.config.max_speed:
            scale = self.config.max_speed / planar_speed
            vx *= scale
            vz *= scale

        if self._intent.jump_requested and (self.state.grounded or grounded_before):
            vy = max(vy, 0.0) + self.config.jump_impulse
            self.state.jump_active = True
        else:
            self.state.jump_active = False

        self.physics.set_body_linear_velocity(self.body, (vx, vy, vz))
        self._intent = MovementIntent(self._intent.planar, False)
        self._external_velocity = (
            ex * self._external_velocity_decay,
            ey * self._external_velocity_decay,
            ez * self._external_velocity_decay,
        )
        self.state.velocity = (vx, vy, vz)
        magnitude = math.sqrt(mx * mx + my * my)
        if magnitude > 0.1:
            self.state.movement_direction = (mx, 0.0, my)
            self.state.facing_direction = (mx, 0.0, my)
            self._sync_facing()

    @staticmethod
    def _move_toward(current: float, target: float, max_delta: float) -> float:
        if current < target:
            return min(current + max_delta, target)
        return max(current - max_delta, target)

    def _update_ground(self, position: tuple[float, float, float]) -> None:
        x, y, z = position
        hit = self.physics.raycast(
            (x, y - self.config.collider_half_height, z),
            (0.0, -1.0, 0.0),
            self.config.ground_probe_distance,
        )
        if hit is not None and hit.body != self.body:
            self.state.grounded = True
            self.state.ground_normal = tuple(float(v) for v in hit.normal)
            if self.state.velocity[1] < 0.0:
                self.state.velocity = (
                    self.state.velocity[0],
                    0.0,
                    self.state.velocity[2],
                )
        else:
            self.state.grounded = False
            self.state.ground_normal = (0.0, 1.0, 0.0)

    def _sync_facing(self) -> None:
        fx, _, fz = self.state.facing_direction
        if abs(fx) + abs(fz) < 1e-6:
            return
        yaw = math.atan2(fx, -fz)
        self.ecs.set_rotation(
            self.entity,
            (0.0, math.sin(yaw * 0.5), 0.0, math.cos(yaw * 0.5)),
        )

    def destroy(self) -> None:
        if self.world is not None:
            self.world.destroy_entity(self.entity)


class PlayerControllerModule(Module):
    MODULE_MANIFEST = build_manifest(
        "pymordial.gameplay.player",
        entry="pymordial_gameplay.character:PlayerControllerModule",
        dependencies=("pymordial.gameplay.actions",),
        description="Thin semantic-input player controller over CharacterMotor",
    )

    def __init__(self) -> None:
        self.motor: CharacterMotor | None = None
        self.actions = None
        self.camera = None
        self._camera_module = None

    def bind_motor(self, motor: CharacterMotor) -> None:
        self.motor = motor

    def bind_camera(self, camera) -> None:
        self.camera = camera

    def on_attach(self, app) -> None:
        module = app.modules.get("pymordial.gameplay.actions")
        self.actions = None if module is None else getattr(module, "actions", None)
        self._camera_module = app.modules.get("pymordial.gameplay.camera")

    def _horizontal_camera_basis(self) -> tuple[tuple[float, float], tuple[float, float]]:
        cam = self.camera
        if cam is None and self._camera_module is not None:
            rigs = getattr(self._camera_module, "rigs", None)
            if rigs:
                cam = getattr(rigs[0], "camera", None)
        if cam is None:
            return (1.0, 0.0), (0.0, -1.0)
        fwd_x = float(cam.target[0] - cam.position[0])
        fwd_z = float(cam.target[2] - cam.position[2])
        fwd_len = math.hypot(fwd_x, fwd_z)
        if fwd_len > 1e-6:
            fwd_x /= fwd_len
            fwd_z /= fwd_len
        else:
            fwd_x, fwd_z = 0.0, -1.0
        # World up is (0, 1, 0): right = cross(forward_xz, up) = (-fwd_z, fwd_x).
        right = (-fwd_z, fwd_x)
        forward = (fwd_x, fwd_z)
        return right, forward

    def on_fixed_update(self, app, dt: float) -> None:
        if self.motor is None or self.actions is None:
            return
        move_right, move_forward = self.actions.axis2d("move")
        if not (math.isfinite(move_right) and math.isfinite(move_forward)):
            move_right, move_forward = 0.0, 0.0
        mag = math.hypot(move_right, move_forward)
        if mag > 1.0:
            move_right /= mag
            move_forward /= mag
        right, forward = self._horizontal_camera_basis()
        world_x = right[0] * move_right + forward[0] * move_forward
        world_z = right[1] * move_right + forward[1] * move_forward
        self.motor.set_movement_intent(
            (world_x, world_z),
            jump_requested=self.actions.pressed("jump"),
        )
        self.motor.fixed_update(dt)
