"""Graphics camera primitives (NC-3).

Cameras describe views: transform/view, projection, viewport, near/far, aspect,
matrices. Camera behavior (fly, follow, orbit) is implemented by Modules later.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class PerspectiveCamera:
    """Perspective projection camera."""

    fov_y: float = 60.0
    near: float = 0.1
    far: float = 1000.0
    aspect: float = 16.0 / 9.0
    position: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 5.0], dtype=np.float32))
    target: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0], dtype=np.float32))
    up: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0], dtype=np.float32))

    def projection_matrix(self) -> np.ndarray:
        f = 1.0 / np.tan(np.radians(self.fov_y) * 0.5)
        nf = 1.0 / (self.near - self.far)
        return np.array(
            [
                [f / self.aspect, 0, 0, 0],
                [0, f, 0, 0],
                [0, 0, (self.far + self.near) * nf, -1.0],
                [0, 0, 2.0 * self.far * self.near * nf, 0],
            ],
            dtype=np.float32,
        )

    def view_matrix(self) -> np.ndarray:
        forward = self.target - self.position
        forward = forward / np.linalg.norm(forward)
        right = np.cross(forward, self.up)
        right = right / np.linalg.norm(right)
        up = np.cross(right, forward)
        m = np.eye(4, dtype=np.float32)
        m[0:3, 0] = right
        m[0:3, 1] = up
        m[0:3, 2] = -forward
        m[0:3, 3] = -np.array(
            [np.dot(right, self.position), np.dot(up, self.position), -np.dot(forward, self.position)]
        )
        return m

    def view_projection_matrix(self) -> np.ndarray:
        return self.projection_matrix() @ self.view_matrix()


@dataclass(slots=True)
class OrthographicCamera:
    """Orthographic projection camera."""

    left: float = -1.0
    right: float = 1.0
    bottom: float = -1.0
    top: float = 1.0
    near: float = -1.0
    far: float = 1.0
    position: np.ndarray = None  # type: ignore[assignment]
    target: np.ndarray = None  # type: ignore[assignment]
    up: np.ndarray = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.position is None:
            self.position = np.array([0.0, 0.0, 5.0], dtype=np.float32)
        if self.target is None:
            self.target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        if self.up is None:
            self.up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    def projection_matrix(self) -> np.ndarray:
        rl = self.right - self.left
        tb = self.top - self.bottom
        fn = self.far - self.near
        return np.array(
            [
                [2.0 / rl, 0, 0, -(self.right + self.left) / rl],
                [0, 2.0 / tb, 0, -(self.top + self.bottom) / tb],
                [0, 0, -2.0 / fn, -(self.far + self.near) / fn],
                [0, 0, 0, 1.0],
            ],
            dtype=np.float32,
        )

    def view_matrix(self) -> np.ndarray:
        forward = self.target - self.position
        forward = forward / np.linalg.norm(forward)
        right = np.cross(forward, self.up)
        right = right / np.linalg.norm(right)
        up = np.cross(right, forward)
        m = np.eye(4, dtype=np.float32)
        m[0:3, 0] = right
        m[0:3, 1] = up
        m[0:3, 2] = -forward
        m[0:3, 3] = -np.array(
            [np.dot(right, self.position), np.dot(up, self.position), -np.dot(forward, self.position)]
        )
        return m

    def view_projection_matrix(self) -> np.ndarray:
        return self.projection_matrix() @ self.view_matrix()


__all__ = ["PerspectiveCamera", "OrthographicCamera"]
