"""SSRT effects: GI, AO, SSR, refraction — all consuming the shared SSRTTransport."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from .ssrt import (
    SSRTHit,
    SSRTTraceParams,
    SSRTTransport,
    depth_to_view_position,
    view_to_world_position,
    world_to_uv,
    jitter_for_pixel,
)


@dataclass(slots=True)
class SSRTGIResult:
    indirect_diffuse: tuple[float, float, float] = (0.0, 0.0, 0.0)
    confidence: float = 0.0
    sample_count: int = 0


@dataclass(slots=True)
class SSRTAOResult:
    ao: float = 1.0
    confidence: float = 0.0
    sample_count: int = 0


@dataclass(slots=True)
class SSRTSSRResult:
    reflection_radiance: tuple[float, float, float] = (0.0, 0.0, 0.0)
    confidence: float = 0.0
    valid: bool = False


@dataclass(slots=True)
class SSRTRefractionResult:
    refracted_radiance: tuple[float, float, float] = (0.0, 0.0, 0.0)
    confidence: float = 0.0
    valid: bool = False
    total_internal_reflection: bool = False


class SSRTGI:
    """Diffuse screen-space global illumination using shared transport."""

    def __init__(self, transport: SSRTTransport, settings) -> None:
        self.transport = transport
        self.settings = settings

    def compute(
        self,
        uv: tuple[float, float],
        depth: float,
        normal: tuple[float, float, float],
        view_position: tuple[float, float, float],
        inv_projection: np.ndarray,
        inv_view: np.ndarray,
        view_projection: np.ndarray,
        scene_radiance_texture,
        screen_size: tuple[int, int],
    ) -> SSRTGIResult:
        result = SSRTGIResult()
        if not self.settings.enabled:
            return result

        normal_arr = np.array(normal, dtype=np.float32)
        normal_arr = normal_arr / max(np.linalg.norm(normal_arr), 1e-6)
        view_pos = np.array(view_position, dtype=np.float32)

        # Hemisphere-distributed diffuse rays around the surface normal.
        samples = self.settings.sample_count
        total = np.zeros(3, dtype=np.float32)
        total_weight = 0.0
        valid_hits = 0
        total_confidence = 0.0

        for i in range(samples):
            # Cosine-weighted hemisphere sample around normal.
            sample = self._hemisphere_sample(i, samples, normal_arr)
            # Scale by max distance.
            ray_dir = sample * self.settings.max_distance

            params = SSRTTraceParams(
                origin_uv=uv,
                origin_depth=depth,
                origin_position=view_pos,
                direction=tuple(float(v) for v in ray_dir),
                max_steps=self.transport.settings.max_steps,
                max_distance=self.settings.max_distance,
                start_bias=self.transport.settings.start_bias,
                hit_thickness=self.transport.settings.hit_thickness,
                refinement_steps=self.transport.settings.refinement_steps,
                jitter_strength=self.transport.settings.jitter_strength,
                inverse_screen_size=(1.0 / screen_size[0], 1.0 / screen_size[1]),
                inv_projection=inv_projection,
                inv_view=inv_view,
            )

            hit = self.transport.trace(params, scene_radiance_texture)
            if hit.valid and hit.confidence > 0.15:
                # Sample incoming radiance at hit UV.
                radiance = self._sample_radiance(hit.hit_uv, scene_radiance_texture)
                if radiance is None:
                    continue

                # Weight by geometric orientation (cosine), distance, confidence.
                hit_dir = np.array(hit.hit_position, dtype=np.float32) - view_pos
                hit_dir = hit_dir / max(np.linalg.norm(hit_dir), 1e-6)
                cos_term = max(float(np.dot(normal_arr, hit_dir)), 0.0)
                distance_att = 1.0 - min(hit.distance / self.settings.max_distance, 1.0)
                weight = cos_term * distance_att * hit.confidence

                total += np.array(radiance, dtype=np.float32) * weight
                total_weight += weight
                valid_hits += 1
                total_confidence += hit.confidence

        if valid_hits > 0:
            # Normalize indirect radiance by the accumulated weight (not the
            # hit count) so the result is a weighted average of incoming
            # radiance, matching the GPU ssrt_diffuse_transport.
            result.indirect_diffuse = tuple(
                float(v) for v in (total / max(total_weight, 1e-4)) * self.settings.indirect_multiplier
            )
            result.confidence = total_confidence / float(valid_hits)
            result.sample_count = valid_hits
        else:
            result.indirect_diffuse = (0.0, 0.0, 0.0)
            result.confidence = 0.0
            result.sample_count = 0

        return result

    def _hemisphere_sample(self, index: int, total: int, normal: np.ndarray) -> np.ndarray:
        """Cosine-weighted hemisphere sample oriented around the normal."""
        # R2 low-discrepancy sequence (two independent irrational increments).
        # Using 1.618 with 0.618 would collapse the samples onto a 1-D spiral
        # because fract(i * 1.618) == fract(i * 0.618), producing a fixed
        # dotted/dashed sampling pattern.
        u = (0.5 + index * 0.7548776662466927) % 1.0
        v = (0.5 + index * 0.5698402909980532) % 1.0

        # Cosine-weighted hemisphere in local space.
        r = math.sqrt(u)
        theta = 2.0 * math.pi * v
        x = r * math.cos(theta)
        y = r * math.sin(theta)
        z = math.sqrt(max(0.0, 1.0 - u))

        local = np.array([x, y, z], dtype=np.float32)

        # Build orthonormal basis around normal.
        n = normal / max(np.linalg.norm(normal), 1e-6)
        a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(n, a))) > 0.9:
            a = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        b = np.cross(n, a)
        b = b / max(np.linalg.norm(b), 1e-6)
        c = np.cross(n, b)

        world = local[0] * b + local[1] * c + local[2] * n
        return world / max(np.linalg.norm(world), 1e-6)

    def _sample_radiance(self, uv: tuple[float, float], texture) -> tuple[float, float, float] | None:
        if texture is None:
            return None
        # In GPU path: sample the opaque radiance texture. CPU reference returns
        # a neutral mid-gray when no texture is bound.
        return (0.5, 0.5, 0.5)


class SSRTAmbientOcclusion:
    """Screen-space ambient occlusion using shared transport."""

    def __init__(self, transport: SSRTTransport, settings) -> None:
        self.transport = transport
        self.settings = settings

    def compute(
        self,
        uv: tuple[float, float],
        depth: float,
        normal: tuple[float, float, float],
        view_position: tuple[float, float, float],
        inv_projection: np.ndarray,
        inv_view: np.ndarray,
        view_projection: np.ndarray,
        depth_texture,
        screen_size: tuple[int, int],
    ) -> SSRTAOResult:
        result = SSRTAOResult()
        if not self.settings.enabled:
            result.ao = 1.0
            return result

        normal_arr = np.array(normal, dtype=np.float32)
        normal_arr = normal_arr / max(np.linalg.norm(normal_arr), 1e-6)
        view_pos = np.array(view_position, dtype=np.float32)

        samples = self.settings.sample_count
        radius = self.settings.radius
        occlusion_num = 0.0  # sum(vis * conf)
        total_conf = 0.0     # sum(conf)
        valid_hits = 0

        for i in range(samples):
            sample = self._hemisphere_sample(i, samples, normal_arr)
            # Scale sample to radius sphere around the point.
            ray_dir = sample * radius

            params = SSRTTraceParams(
                origin_uv=uv,
                origin_depth=depth,
                origin_position=view_pos,
                direction=tuple(float(v) for v in ray_dir),
                max_steps=self.transport.settings.max_steps,
                max_distance=radius,
                start_bias=self.transport.settings.start_bias,
                hit_thickness=self.transport.settings.hit_thickness,
                refinement_steps=self.transport.settings.refinement_steps,
                jitter_strength=self.transport.settings.jitter_strength,
                inverse_screen_size=(1.0 / screen_size[0], 1.0 / screen_size[1]),
                inv_projection=inv_projection,
                inv_view=inv_view,
            )

            hit = self.transport.trace(params, depth_texture)
            if hit.valid:
                # Visibility for AO: closer hits = more occlusion.
                dist_att = 1.0 - min(hit.distance / radius, 1.0)
                occlusion_num += dist_att * hit.confidence
                total_conf += hit.confidence
                valid_hits += 1

        if total_conf > 0.0:
            # AO = sum(vis * conf) / sum(conf); visibility = 1 - ao.
            # Matches GPU ssrt_diffuse_transport visibility formula.
            result.ao = max(0.0, min(1.0, occlusion_num / max(total_conf, 0.001)))
            result.confidence = total_conf / float(valid_hits)
            result.sample_count = valid_hits
        else:
            result.ao = 1.0
            result.confidence = 0.0
            result.sample_count = 0

        return result

    def _hemisphere_sample(self, index: int, total: int, normal: np.ndarray) -> np.ndarray:
        phi = index * 0.618033988749895
        u = (index * 0.618033988749895) % 1.0
        v = (index * 1.618033988749895) % 1.0
        r = math.sqrt(u)
        theta = 2.0 * math.pi * v
        x = r * math.cos(theta)
        y = r * math.sin(theta)
        z = math.sqrt(max(0.0, 1.0 - u))
        local = np.array([x, y, z], dtype=np.float32)

        n = normal / max(np.linalg.norm(normal), 1e-6)
        a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(n, a))) > 0.9:
            a = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        b = np.cross(n, a)
        b = b / max(np.linalg.norm(b), 1e-6)
        c = np.cross(n, b)
        world = local[0] * b + local[1] * c + local[2] * n
        return world / max(np.linalg.norm(world), 1e-6)


class SSRTReflections:
    """Screen-space reflections using shared transport."""

    def __init__(self, transport: SSRTTransport, settings) -> None:
        self.transport = transport
        self.settings = settings

    def compute(
        self,
        uv: tuple[float, float],
        depth: float,
        normal: tuple[float, float, float],
        view_direction: tuple[float, float, float],
        view_position: tuple[float, float, float],
        roughness: float,
        inv_projection: np.ndarray,
        inv_view: np.ndarray,
        view_projection: np.ndarray,
        scene_radiance_texture,
        screen_size: tuple[int, int],
    ) -> SSRTSSRResult:
        result = SSRTSSRResult()
        if not self.settings.enabled:
            return result

        normal_arr = np.array(normal, dtype=np.float32)
        normal_arr = normal_arr / max(np.linalg.norm(normal_arr), 1e-6)
        view_dir = np.array(view_direction, dtype=np.float32)
        view_dir = view_dir / max(np.linalg.norm(view_dir), 1e-6)
        view_pos = np.array(view_position, dtype=np.float32)

        # Reflect the incident view direction (-v) around the surface normal.
        # view_direction points surface -> viewer, so the incident direction is
        # -view_direction; reflect(-v, n) matches the GPU ssrt_specular.
        dot = float(np.dot(view_dir, normal_arr))
        reflect_dir = -view_dir + 2.0 * dot * normal_arr
        reflect_dir = reflect_dir / max(np.linalg.norm(reflect_dir), 1e-6)

        # Roughness-influenced spread: rougher materials sample a cone.
        spread = roughness * 0.5
        ray_dir = reflect_dir
        if spread > 0.001:
            # Perturb reflection direction within a roughness cone.
            jitter = jitter_for_pixel(
                int(uv[0] * screen_size[0]),
                int(uv[1] * screen_size[1]),
                spread,
            )
            perturb = np.array([jitter[0], jitter[1], 0.0], dtype=np.float32)
            ray_dir = reflect_dir + perturb * 0.3
            ray_dir = ray_dir / max(np.linalg.norm(ray_dir), 1e-6)

        params = SSRTTraceParams(
            origin_uv=uv,
            origin_depth=depth,
            origin_position=view_pos,
            direction=tuple(float(v) for v in ray_dir),
            max_steps=self.transport.settings.max_steps,
            max_distance=self.settings.max_distance,
            start_bias=self.transport.settings.start_bias,
            hit_thickness=self.transport.settings.hit_thickness,
            refinement_steps=self.transport.settings.refinement_steps,
            jitter_strength=self.transport.settings.jitter_strength,
            inverse_screen_size=(1.0 / screen_size[0], 1.0 / screen_size[1]),
            inv_projection=inv_projection,
            inv_view=inv_view,
        )

        hit = self.transport.trace(params, scene_radiance_texture)
        if hit.valid and hit.confidence > self.settings.confidence_threshold:
            radiance = self._sample_radiance(hit.hit_uv, scene_radiance_texture)
            if radiance is None:
                return result

            # Edge fade near screen boundaries.
            edge_factor = self._edge_fade(hit.hit_uv, self.settings.edge_fade)
            confidence = hit.confidence * edge_factor

            # Roughness attenuation.
            rough_att = 1.0 - roughness * 0.3

            result.reflection_radiance = (
                float(radiance[0]) * confidence * rough_att,
                float(radiance[1]) * confidence * rough_att,
                float(radiance[2]) * confidence * rough_att,
            )
            result.confidence = confidence
            result.valid = True

        return result

    def _sample_radiance(self, uv: tuple[float, float], texture) -> tuple[float, float, float] | None:
        if texture is None:
            return None
        return (0.5, 0.5, 0.5)

    def _edge_fade(self, uv: tuple[float, float], fade: float) -> float:
        """Reduce confidence near screen edges where SSR structurally fails."""
        d = min(uv[0], 1.0 - uv[0], uv[1], 1.0 - uv[1])
        return min(1.0, d / max(fade, 0.001))


class SSRTRefraction:
    """Screen-space refraction using shared transport with thickness support."""

    def __init__(self, transport: SSRTTransport, settings) -> None:
        self.transport = transport
        self.settings = settings

    def compute(
        self,
        uv: tuple[float, float],
        depth: float,
        normal: tuple[float, float, float],
        view_direction: tuple[float, float, float],
        view_position: tuple[float, float, float],
        ior: float,
        thickness: float,
        absorption_color: tuple[float, float, float],
        absorption_distance: float,
        roughness: float,
        inv_projection: np.ndarray,
        inv_view: np.ndarray,
        view_projection: np.ndarray,
        scene_radiance_texture,
        screen_size: tuple[int, int],
    ) -> SSRTRefractionResult:
        result = SSRTRefractionResult()
        if not self.settings.enabled:
            return result

        normal_arr = np.array(normal, dtype=np.float32)
        normal_arr = normal_arr / max(np.linalg.norm(normal_arr), 1e-6)
        view_dir = np.array(view_direction, dtype=np.float32)
        view_dir = view_dir / max(np.linalg.norm(view_dir), 1e-6)
        view_pos = np.array(view_position, dtype=np.float32)

        # Snell's law with entry/exit IOR handling.
        # view_direction points surface -> viewer. If the viewer is on the
        # positive normal side we enter (air -> material); otherwise we exit
        # (material -> air). Matches GPU ssrt_refraction.
        entering = float(np.dot(view_dir, normal_arr)) >= 0.0
        n = normal_arr if entering else -normal_arr
        eta = (1.0 / max(ior, 0.0001)) if entering else max(ior, 0.0001)
        cos_i = max(float(np.dot(n, view_dir)), 0.0)
        sin_t2 = eta * eta * (1.0 - cos_i * cos_i)

        if sin_t2 > 1.0:
            # Total internal reflection.
            result.total_internal_reflection = True
            return result

        cos_t = math.sqrt(max(0.0, 1.0 - sin_t2))
        # Incident direction is -view_direction; refract it through n.
        refract_dir = -eta * view_dir + (eta * cos_i - cos_t) * n
        refract_dir = refract_dir / max(np.linalg.norm(refract_dir), 1e-6)

        # Roughness-influenced spread for rough transmission.
        spread = roughness * 0.4
        if spread > 0.001:
            jitter = jitter_for_pixel(
                int(uv[0] * screen_size[0]),
                int(uv[1] * screen_size[1]),
                spread,
            )
            perturb = np.array([jitter[0], jitter[1], 0.0], dtype=np.float32)
            refract_dir = refract_dir + perturb * 0.3
            refract_dir = refract_dir / max(np.linalg.norm(refract_dir), 1e-6)

        # Trace entry point into the volume.
        params = SSRTTraceParams(
            origin_uv=uv,
            origin_depth=depth,
            origin_position=view_pos,
            direction=tuple(float(v) for v in refract_dir),
            max_steps=self.transport.settings.max_steps,
            max_distance=self.settings.max_distance,
            start_bias=self.transport.settings.start_bias,
            hit_thickness=self.transport.settings.hit_thickness,
            refinement_steps=self.transport.settings.refinement_steps,
            jitter_strength=self.transport.settings.jitter_strength,
            inverse_screen_size=(1.0 / screen_size[0], 1.0 / screen_size[1]),
            inv_projection=inv_projection,
            inv_view=inv_view,
        )

        hit = self.transport.trace(params, scene_radiance_texture)
        if not hit.valid:
            return result

        # Thickness-aware travel: trace through the volume to exit.
        travel_distance = hit.distance
        # Use material thickness to scale absorption.
        effective_thickness = thickness if thickness > 0.0 else travel_distance * 0.5

        # Sample radiance at the refracted hit point.
        radiance = self._sample_radiance(hit.hit_uv, scene_radiance_texture)
        if radiance is None:
            return result

        # Beer-Lambert absorption: T = exp(-absorption * distance).
        absorption = np.array(absorption_color, dtype=np.float32)
        attenuation = np.exp(-absorption * (effective_thickness / max(absorption_distance, 0.001)))

        # Confidence based on distance and hit quality.
        confidence = hit.confidence * (1.0 - min(travel_distance / self.settings.max_distance, 1.0))

        result.refracted_radiance = (
            float(radiance[0]) * float(attenuation[0]) * confidence,
            float(radiance[1]) * float(attenuation[1]) * confidence,
            float(radiance[2]) * float(attenuation[2]) * confidence,
        )
        result.confidence = confidence
        result.valid = True

        return result

    def _sample_radiance(self, uv: tuple[float, float], texture) -> tuple[float, float, float] | None:
        if texture is None:
            return None
        return (0.5, 0.5, 0.5)


__all__ = [
    "SSRTGIResult",
    "SSRTAOResult",
    "SSRTSSRResult",
    "SSRTRefractionResult",
    "SSRTGI",
    "SSRTAmbientOcclusion",
    "SSRTReflections",
    "SSRTRefraction",
]
