"""Default forward 3D renderer (NC-3).

A small batched forward renderer. High-level submit() enqueues render items;
at render time work is gathered, culled, grouped by mesh+program, and issued
as batched instanced draws.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from engine.graphics.cameras import PerspectiveCamera
from engine.graphics.culling import FrustumCuller
from engine.graphics.device import GraphicsDevice
from engine.graphics.handles import MeshHandle, NULL_HANDLE, ShaderHandle, TextureHandle
from engine.graphics.materials import Material, default_unlit_material
from engine.graphics.types import PrimitiveTopology


class RenderQueue:
    """Render queue ordering (lower drawn first)."""

    OPAQUE_3D = 0
    TRANSPARENT_3D = 1
    WORLD_2D = 2
    OVERLAY_2D = 3
    CUSTOM_FEATURE = 4


@dataclass(slots=True)
class RenderItem:
    """A single render submission."""

    mesh: MeshHandle
    program: ShaderHandle = NULL_HANDLE
    material: Optional[Material] = None
    transform: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float32))
    bounds: Optional[np.ndarray] = None  # (6,) [cx, cy, cz, ex, ey, ez]
    queue: int = RenderQueue.OPAQUE_3D
    layer: int = 0


class ForwardRenderer3D:
    """Batched forward 3D renderer."""

    def __init__(self, device: GraphicsDevice) -> None:
        self._device = device
        self._items: list[RenderItem] = []
        self._culler = FrustumCuller()
        self._vp_matrix = np.eye(4, dtype=np.float32)

    # ------------------------------------------------------------------ submission
    def submit(
        self,
        mesh: MeshHandle,
        program: ShaderHandle = NULL_HANDLE,
        *,
        material: Optional[Material] = None,
        transform: Optional[np.ndarray] = None,
        bounds: Optional[np.ndarray] = None,
        queue: int = RenderQueue.OPAQUE_3D,
        layer: int = 0,
    ) -> None:
        """Enqueue a single render item."""
        self._items.append(
            RenderItem(
                mesh=mesh,
                program=program,
                material=material or default_unlit_material(),
                transform=np.eye(4, dtype=np.float32) if transform is None else transform,
                bounds=bounds,
                queue=queue,
                layer=layer,
            )
        )

    def submit_instances(
        self,
        mesh: MeshHandle,
        program: ShaderHandle = NULL_HANDLE,
        *,
        material: Optional[Material] = None,
        transforms: Optional[np.ndarray] = None,
        bounds: Optional[np.ndarray] = None,
        queue: int = RenderQueue.OPAQUE_3D,
        layer: int = 0,
    ) -> None:
        """Enqueue multiple instances of the same mesh+material as one item."""
        if transforms is None:
            transforms = np.eye(4, dtype=np.float32).reshape(1, 16)
        transforms = np.asarray(transforms, dtype=np.float32).reshape(-1, 16)
        self._items.append(
            RenderItem(
                mesh=mesh,
                program=program,
                material=material or default_unlit_material(),
                transform=transforms,
                bounds=bounds,
                queue=queue,
                layer=layer,
            )
        )

    def clear(self) -> None:
        self._items.clear()

    # ------------------------------------------------------------------ frame
    def set_view_projection(self, camera: PerspectiveCamera) -> None:
        self._vp_matrix = camera.view_projection_matrix()

    def render(self) -> dict[str, int]:
        """Render all queued items. Returns metrics."""
        metrics = {"submitted": 0, "culled": 0, "visible": 0, "draw_calls": 0, "instances": 0}

        # Group items by queue, then by (mesh, program) for batching.
        queues: dict[int, list[RenderItem]] = {}
        for item in self._items:
            queues.setdefault(item.queue, []).append(item)
        metrics["submitted"] = len(self._items)

        for queue in sorted(queues):
            items = queues[queue]
            # Cull bounded items.
            visible_items: list[RenderItem] = []
            aabbs = []
            for item in items:
                if item.bounds is None:
                    visible_items.append(item)
                    continue
                aabbs.append(item.bounds)
            if aabbs:
                aabb_arr = np.asarray(aabbs, dtype=np.float32)
                mask = self._culler.cull_aabbs(aabb_arr, len(aabbs))
                idx = 0
                for item in items:
                    if item.bounds is None:
                        visible_items.append(item)
                    else:
                        if mask[idx]:
                            visible_items.append(item)
                        idx += 1
            metrics["culled"] = len(items) - len(visible_items)
            metrics["visible"] = len(visible_items)

            # Group by (mesh, program) for instanced batching.
            groups: dict[tuple, list[RenderItem]] = {}
            for item in visible_items:
                key = (item.mesh, item.program)
                groups.setdefault(key, []).append(item)

            for (mesh, program), group in groups.items():
                # Collect transforms into a flat (N, 16) array.
                transforms = []
                for item in group:
                    tr = np.asarray(item.transform, dtype=np.float32)
                    if tr.ndim == 1:
                        transforms.append(tr.reshape(1, 16))
                    elif tr.ndim == 2 and tr.shape[1] == 16:
                        transforms.append(tr)
                    else:
                        transforms.append(tr.reshape(-1, 16))
                transform_data = np.vstack(transforms).reshape(-1, 16)

                # Issue one instanced draw per group.
                self._draw_instanced(mesh, program, transform_data)
                metrics["draw_calls"] += 1
                metrics["instances"] += len(transform_data)

        self._items.clear()
        return metrics

    def _draw_instanced(
        self,
        mesh: MeshHandle,
        program: ShaderHandle,
        transforms: np.ndarray,
    ) -> None:
        count = transforms.shape[0]
        vertex_count = self._device.mesh_vertex_count(mesh)
        # Issue one instanced draw for all instances (true instancing).
        self._device.draw(
            mesh=mesh,
            program=program,
            vertex_count=vertex_count,
            instance_count=count,
            first_vertex=0,
            base_instance=0,
        )


__all__ = ["ForwardRenderer3D", "RenderItem", "RenderQueue"]
