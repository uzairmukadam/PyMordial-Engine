"""Player Module configuration.

Small, project-facing configuration for a capsule character controller.
"""

from __future__ import annotations


class PlayerConfig:
    """Project-facing player configuration.

    Attributes:
        move_speed: Horizontal movement speed in units per second.
        jump_speed: Upward velocity applied on a grounded jump (units/second).
        capsule_half_height: Half-height of the capsule's cylindrical section.
        capsule_radius: Capsule radius.
        gravity: Downward acceleration applied while airborne (units/s^2).
        ground_check_distance: Ray length below the capsule used to detect ground.
    """

    __slots__ = (
        "move_speed",
        "jump_speed",
        "capsule_half_height",
        "capsule_radius",
        "gravity",
        "ground_check_distance",
        "jump_buffer_seconds",
    )

    def __init__(
        self,
        move_speed: float = 6.0,
        jump_speed: float = 6.5,
        capsule_half_height: float = 0.6,
        capsule_radius: float = 0.35,
        gravity: float = 20.0,
        ground_check_distance: float = 0.15,
        jump_buffer_seconds: float = 0.10,
    ) -> None:
        self.move_speed = float(move_speed)
        self.jump_speed = float(jump_speed)
        self.capsule_half_height = float(capsule_half_height)
        self.capsule_radius = float(capsule_radius)
        self.gravity = float(gravity)
        self.ground_check_distance = float(ground_check_distance)
        self.jump_buffer_seconds = float(jump_buffer_seconds)


__all__ = ["PlayerConfig"]
