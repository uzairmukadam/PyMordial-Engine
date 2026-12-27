"""Shared SSRT transport infrastructure for GI, AO, SSR, and refraction.

Consumes SceneDepth, Hi-Z, SurfaceNormal/SurfaceData, and camera/projection
data. Produces a shared SSRTHit that effects interpret independently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np


@dataclass(slots=True)
class SSRTHit:
    """Shared transport-level hit result.

    Transport-level information only; effect-specific radiance is computed
    by consumers (GI, AO, SSR, refraction) from this hit.
    """

    valid: bool = False
    hit_uv: tuple[float, float] = (0.0, 0.0)
    hit_depth: float = 1.0
    hit_position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    distance: float = 0.0
    confidence: float = 0.0
    travel_steps: int = 0
    hierarchy_skips: int = 0
    coarse_tests: int = 0
    fine_tests: int = 0


@dataclass(slots=True)
class SSRTTraceParams:
    """Parameters for a single SSRT trace."""

    origin_uv: tuple[float, float]
    origin_depth: float
    origin_position: tuple[float, float, float]
    direction: tuple[float, float, float]
    max_steps: int
    max_distance: float
    start_bias: float
    hit_thickness: float
    refinement_steps: int
    jitter_strength: float
    inverse_screen_size: tuple[float, float]
    inv_projection: np.ndarray
    inv_view: np.ndarray


# --------------------------------------------------------------------------- #
# Stable spatial jitter (bounded, no temporal history, no animated white noise)
# --------------------------------------------------------------------------- #

_JITTER_TABLE: list[tuple[float, float]] = []


def _build_jitter_table(count: int = 64) -> None:
    """Build a bounded spatial jitter table using a low-discrepancy pattern.

    Neighboring pixels do not share identical step phase; amplitude is bounded
    to [-strength, strength] in UV space.
    """
    global _JITTER_TABLE
    if _JITTER_TABLE:
        return
    _JITTER_TABLE = []
    for i in range(count):
        # Golden-ratio spiral in UV space: stable, bounded, well-distributed.
        phi = i * 0.618033988749895
        u = (i * 0.618033988749895) % 1.0
        v = (i * 1.618033988749895) % 1.0
        _JITTER_TABLE.append((u - 0.5, v - 0.5))


def jitter_for_pixel(px: int, py: int, strength: float, table_size: int = 64) -> tuple[float, float]:
    """Return bounded jitter offset for a pixel in UV space."""
    _build_jitter_table(table_size)
    idx = (px * 73856093 ^ py * 19349663) % table_size
    u, v = _JITTER_TABLE[idx]
    return (u * strength, v * strength)


# --------------------------------------------------------------------------- #
# Depth <-> position reconstruction (PyMordial depth convention: linear 0..1)
# --------------------------------------------------------------------------- #

def depth_to_view_position(
    uv: tuple[float, float],
    depth: float,
    inv_projection: np.ndarray,
) -> np.ndarray:
    """Reconstruct view-space position from depth + UV + inverse projection."""
    ndc_x = uv[0] * 2.0 - 1.0
    ndc_y = uv[1] * 2.0 - 1.0
    ndc_z = depth * 2.0 - 1.0
    ndc_w = 1.0
    ndc = np.array([ndc_x, ndc_y, ndc_z, ndc_w], dtype=np.float32)
    view = inv_projection @ ndc
    if abs(view[3]) > 1e-6:
        view = view / view[3]
    return view[:3]


def view_to_world_position(view_pos: np.ndarray, inv_view: np.ndarray) -> np.ndarray:
    """Transform view-space position to world space."""
    world = inv_view @ np.append(view_pos, 1.0)
    if abs(world[3]) > 1e-6:
        world = world / world[3]
    return world[:3]


def world_to_uv(world_pos: np.ndarray, view_projection: np.ndarray) -> tuple[float, float]:
    """Project world position to UV (0..1)."""
    clip = view_projection @ np.append(world_pos, 1.0)
    if abs(clip[3]) < 1e-6:
        return (0.0, 0.0)
    ndc = clip[:3] / clip[3]
    return (float(ndc[0] * 0.5 + 0.5), float(ndc[1] * 0.5 + 0.5))


# --------------------------------------------------------------------------- #
# Shared SSRT transport
# --------------------------------------------------------------------------- #

class SSRTTransport:
    """Single shared hierarchical screen-space ray traversal.

    Uses W3-2 Hi-Z as the actual hierarchical traversal structure. Does not
    build another depth pyramid. Coarse hierarchy tests reject empty regions;
    fine full-resolution tests confirm candidates; bounded refinement reduces
    stepping artifacts.
    """

    def __init__(self, graphics, hiz_pyramid, settings) -> None:
        self.graphics = graphics
        self.hiz = hiz_pyramid
        self.settings = settings
        self.diagnostics = {
            "coarse_tests": 0,
            "fine_tests": 0,
            "candidate_hits": 0,
            "confirmed_hits": 0,
            "misses": 0,
            "hierarchy_skips": 0,
        }

    def trace(self, params: SSRTTraceParams, depth_texture, normal_texture=None) -> SSRTHit:
        """Trace a ray through the Hi-Z hierarchy and return a shared hit."""
        settings = self.settings
        if not settings.enabled:
            return SSRTHit()

        hit = SSRTHit()
        origin_uv = np.array(params.origin_uv, dtype=np.float32)
        origin_depth = params.origin_depth + params.start_bias
        origin_pos = np.array(params.origin_position, dtype=np.float32)
        direction = np.array(params.direction, dtype=np.float32)
        direction = direction / max(np.linalg.norm(direction), 1e-6)

        inv_proj = params.inv_projection
        inv_view = params.inv_view
        inv_size = np.array(params.inverse_screen_size, dtype=np.float32)

        # Apply bounded spatial jitter to break coherent banding.
        jitter = jitter_for_pixel(
            int(params.origin_uv[0] * self.graphics.width),
            int(params.origin_uv[1] * self.graphics.height),
            params.jitter_strength,
        )
        jitter_uv = origin_uv + np.array(jitter, dtype=np.float32) * inv_size

        # Start at the origin, march forward along the ray.
        current_uv = jitter_uv.copy()
        current_depth = origin_depth
        current_pos = origin_pos.copy()

        step_size = params.hit_thickness * 0.5
        max_steps = params.max_steps
        max_distance = params.max_distance

        mip_count = self.hiz.mip_count
        mip_dims = self.hiz.mip_dimensions()

        steps = 0
        hierarchy_skips = 0
        coarse_tests = 0
        fine_tests = 0
        candidate_hits = 0

        while steps < max_steps:
            steps += 1

            # World-space distance traveled.
            travel = np.linalg.norm(current_pos - origin_pos)
            if travel > max_distance:
                break

            # Select hierarchy level based on distance (coarser farther away).
            level = min(mip_count - 1, max(0, int(travel * 0.1)))
            mip_w, mip_h = mip_dims[level]
            mip_uv = current_uv * np.array([mip_w / self.graphics.width, mip_h / self.graphics.height], dtype=np.float32)
            mip_uv = np.clip(mip_uv, 0.0, 1.0)

            # Read conservative depth from Hi-Z at this level.
            # In a real GPU implementation this samples the Hi-Z texture.
            # Here we use the CPU reference pyramid for correctness.
            mip_depth = self._sample_hiz(mip_uv, level)

            self.diagnostics["coarse_tests"] += 1
            coarse_tests += 1

            # Conservative reject: ray depth smaller than the cell's minimum
            # depth means the ray is in front of every surface in the cell,
            # so the cell is empty and can be skipped. Matches hiz.py
            # conservative_reject (depth < mip) and the GPU traversal
            # (ray_depth < mip_depth - 0.001).
            if current_depth < mip_depth - 0.001:
                self.diagnostics["hierarchy_skips"] += 1
                hierarchy_skips += 1
                # Advance by a larger step when hierarchy says empty.
                advance = step_size * (2.0 ** level)
                current_uv += direction[:2] * advance * inv_size
                current_depth += advance * abs(direction[2])
                current_pos += direction * advance
                continue

            # Possible intersection — refine to full resolution.
            self.diagnostics["fine_tests"] += 1
            fine_tests += 1

            # Full-resolution depth test.
            full_depth = self._sample_depth(current_uv, depth_texture)
            if full_depth < 0.0 or full_depth > 1.0:
                # Out of valid depth range — miss.
                break

            depth_diff = current_depth - full_depth
            if abs(depth_diff) <= params.hit_thickness:
                # Candidate hit found.
                self.diagnostics["candidate_hits"] += 1
                candidate_hits += 1

                # Bounded refinement to reduce stepping artifacts.
                refined = self._refine_hit(
                    current_uv, current_depth, direction, inv_proj, inv_view,
                    params, depth_texture,
                )
                if refined.valid:
                    self.diagnostics["confirmed_hits"] += 1
                    hit.valid = True
                    hit.hit_uv = (float(refined.hit_uv[0]), float(refined.hit_uv[1]))
                    hit.hit_depth = float(refined.hit_depth)
                    hit.hit_position = (float(refined.hit_position[0]), float(refined.hit_position[1]), float(refined.hit_position[2]))
                    hit.distance = float(refined.distance)
                    hit.confidence = float(refined.confidence)
                    hit.travel_steps = steps
                    hit.hierarchy_skips = hierarchy_skips
                    hit.coarse_tests = coarse_tests
                    hit.fine_tests = fine_tests
                    return hit

                # Refinement failed — step past and continue.
                current_uv += direction[:2] * step_size * inv_size
                current_depth += step_size * abs(direction[2])
                current_pos += direction * step_size
                continue

            # Not yet at surface — advance.
            current_uv += direction[:2] * step_size * inv_size
            current_depth += step_size * abs(direction[2])
            current_pos += direction * step_size

        self.diagnostics["misses"] += 1
        hit.valid = False
        hit.travel_steps = steps
        hit.hierarchy_skips = hierarchy_skips
        hit.coarse_tests = coarse_tests
        hit.fine_tests = fine_tests
        return hit

    def _sample_hiz(self, uv: np.ndarray, level: int) -> float:
        """Sample conservative depth from Hi-Z CPU reference pyramid."""
        if not self.hiz._mips:
            return 1.0
        level = min(level, len(self.hiz._mips) - 1)
        mip = self.hiz._mips[level]
        h, w = mip.shape
        x = int(np.clip(uv[0] * w, 0, w - 1))
        y = int(np.clip(uv[1] * h, 0, h - 1))
        return float(mip[y, x])

    def _sample_depth(self, uv: np.ndarray, depth_texture) -> float:
        """Sample full-resolution depth.

        Accepts a 2D numpy depth map (for the CPU reference / tests) or a GPU
        texture handle. Returns 1.0 (background/miss sentinel) when no
        samplable source is available, so the trace proceeds conservatively.
        """
        if depth_texture is None:
            return 1.0
        if isinstance(depth_texture, np.ndarray) and depth_texture.ndim == 2:
            h, w = depth_texture.shape
            x = int(np.clip(uv[0] * w, 0, w - 1))
            y = int(np.clip(uv[1] * h, 0, h - 1))
            return float(depth_texture[y, x])
        # GPU texture handle: not directly readable from the CPU reference.
        return 1.0

    def _refine_hit(
        self,
        uv: np.ndarray,
        depth: float,
        direction: np.ndarray,
        inv_proj: np.ndarray,
        inv_view: np.ndarray,
        params: SSRTTraceParams,
        depth_texture,
    ) -> SSRTHit:
        """Bounded binary refinement around a candidate intersection."""
        hit = SSRTHit()
        # Binary refinement: narrow the interval around the candidate.
        lo = depth - params.hit_thickness
        hi = depth + params.hit_thickness
        best_uv = uv.copy()
        best_depth = depth
        for _ in range(params.refinement_steps):
            mid = (lo + hi) * 0.5
            mid_uv = uv + direction[:2] * (mid - depth) * 0.1  # small UV nudge
            mid_uv = np.clip(mid_uv, 0.0, 1.0)
            full_depth = self._sample_depth(mid_uv, depth_texture)
            if full_depth < 0.0 or full_depth > 1.0:
                break
            if abs(mid - full_depth) <= params.hit_thickness:
                best_depth = mid
                best_uv = mid_uv
                hi = mid
            else:
                lo = mid

        hit_depth = best_depth
        hit_uv = best_uv
        view_pos = depth_to_view_position((float(hit_uv[0]), float(hit_uv[1])), hit_depth, inv_proj)
        world_pos = view_to_world_position(view_pos, inv_view)
        distance = float(np.linalg.norm(world_pos - np.array(params.origin_position, dtype=np.float32)))

        # Confidence based on distance and depth agreement.
        confidence = 1.0 - min(distance / params.max_distance, 1.0)
        confidence *= 1.0 - min(abs(hit_depth - depth) / params.hit_thickness, 1.0)

        hit.valid = True
        hit.hit_uv = (float(hit_uv[0]), float(hit_uv[1]))
        hit.hit_depth = hit_depth
        hit.hit_position = (float(world_pos[0]), float(world_pos[1]), float(world_pos[2]))
        hit.distance = distance
        hit.confidence = max(0.0, min(1.0, confidence))
        hit.travel_steps = 0
        hit.hierarchy_skips = 0
        hit.coarse_tests = 0
        hit.fine_tests = 0
        return hit


__all__ = [
    "SSRTHit",
    "SSRTTraceParams",
    "SSRTTransport",
    "jitter_for_pixel",
    "depth_to_view_position",
    "view_to_world_position",
    "world_to_uv",
]
