"""Demand-driven Screen-Space Ray Tracing (SSRT) requirement planning.

Stage 11 introduces a single place that answers one question:

    "Given the current graphics configuration, which SSRT transport work
     must actually run this frame?"

The engine has these SSRT consumers today:

    SSRT-GI       screen-space ray-traced diffuse global illumination
    SSRT-AO       ambient occlusion driven by the shared diffuse visibility
    Directional AO  reorients ambient integration along the bent direction
    SSRT-Reflections  screen-space specular reflections
    Specular Occlusion  attenuates indirect specular by short-range visibility
    Refraction    screen-space transmission for transmissive materials

SSRT-GI and SSRT-AO already share one diffuse trace: ``ssrt_diffuse_trace.comp``
accumulates radiance and near-range visibility from the *same* rays, gated by
``u_RadianceRequested`` / ``u_VisibilityRequested``. SSRT-Reflections is an
independent specular workload and never shares rays with the diffuse trace.

This module only *describes* requirements. It allocates nothing and dispatches
nothing; the passes own their resources and the pipeline owns activation.

Capability vocabulary
---------------------

``DIFFUSE_TRACE``       the shared diffuse ray march must run
``DIFFUSE_RADIANCE``    incoming indirect diffuse radiance is consumed (GI)
``DIFFUSE_VISIBILITY``  local near-range visibility is consumed (SSRT AO)
``DIFFUSE_SUPPORT``     per-pixel hit support is consumed (GI lone rejection)
``DIFFUSE_DIRECTION``   dominant open/bent direction is consumed (directional AO)
``SPECULAR_TRACE``      the specular reflection ray march must run (SSRT-Reflections)
``SPECULAR_RADIANCE``   reflected radiance is consumed (SSRT-Reflections)
``SPECULAR_VISIBILITY`` short-range specular visibility is consumed (specular occlusion)
``REFRACTION_TRACE``    the screen-space refraction march must run
``REFRACTION_RADIANCE`` transmitted radiance is consumed (refraction composite)

The directed transport family (contact shadows) was removed in the final SSRT
cleanup stage; it had no remaining consumer.

Final SSRT data contract
------------------------

DIFFUSE (producer: ``ssrt_diffuse_trace.comp``, trace resolution)

    ``ssrt_gi_texture`` / ``ssrt_gi_raw_texture``  RGBA16F
        RGB = cosine-weighted mean incoming radiance (irradiance / PI),
              linear HDR, clamped by the consumer.
        A   = confidence in [0, 1].
    ``ssrt_diffuse_visibility_raw``  R16F
        R = near-range local visibility in [0, 1] (1 = open). Consumed by
            SSRT-AO. A miss reads as open.
    ``ssrt_diffuse_direction_raw``  RGBA16F
        RG = octahedral-encoded VIEW-space bent direction (decode then rotate
             by ``u_InvView`` for world-space use).
        B  = direction support/confidence in [0, 1] (0 = fallback to normal).
        A  = 1.0 validity marker.
        Fallback (no evidence): geometric normal with support 0.
    ``ssrt_gi_support_texture``  R16F
        R = useful-hit support in [0, 1] (GI lone-sample rejection).

SPECULAR (producer: ``ssrt_reflections.frag``, reflection resolution)

    ``ssrt_reflections_texture``  RGBA16F
        RGB = reflected radiance, A = reflection confidence.
    ``ssrt_specular_visibility_raw``  RGBA16F
        R = short-range visibility in [0, 1] (1 = open).
        G = hit distance / occlusion range in [0, 1] (0 on miss).
        B = validity (1 = a specular hit was found, 0 = miss / no evidence).
        A = material roughness in [0, 1].
        Miss default: ``vec4(1, 0, 0, 0)`` (open, no evidence).
    ``ssrt_specular_visibility``  RGBA16F
        Geometry-aware bilateral filter of the raw signal (same channel layout).
        This is what the specular-occlusion consumer reads.
    ``ssrt_specular_direction``  RGBA16F
        RG = octahedral-encoded VIEW-space reflection direction.
        B  = validity, A = 1.0. Never multiplied by visibility.

TRANSMISSION (producer: ``ssrt_transmission.frag``, full resolution)

    ``ssrt_transmission_mask``   R16F   R = 1 where a transmissive surface is
                                        present, 0 elsewhere.
    ``ssrt_transmission_normal`` RGBA16F RG = octahedral VIEW-space normal,
                                        B = roughness.
    ``ssrt_transmission_tint``   RGBA16F RGB = material tint, A = IOR.
    ``ssrt_transmission_depth``  R32F   R = front-surface VIEW depth (metres),
                                        0 = no transmissive surface.
    ``ssrt_refraction_texture``  RGBA16F (producer: ``ssrt_refraction.comp``)
        RGB = sampled opaque-scene radiance through the surface.
        A   = validity in [0, 1] (0 = miss / TIR / off-screen -> fallback).

Ownership rule
--------------

* **Shared SSRT** owns the reusable trace outputs: the diffuse trace itself,
  diffuse radiance/confidence, near-range visibility, support, and bent
  direction, plus the specular trace and its reflected radiance / visibility /
  validity / roughness. These are consumed by more than one effect (GI, AO,
  directional AO, specular occlusion) and keep ``ssrt_*`` names.
* **SSRT-GI** owns GI reconstruction and GI-specific post-processing: the
  resolved/history outputs, temporal accumulation, temporal sample/history
  length, lone-ray rejection, and denoising. These keep ``ssrt_gi_*`` names.
* **SSRT-Reflections** owns the separate specular trace workload, reflection
  filtering, reflection temporal state, and reflection composition.
* **Diagnostic fields are not automatically canonical transport fields.**

Noncanonical (diagnostic-only) data
-----------------------------------

The following values exist in tracing or diagnostics but are NOT part of the
canonical reusable transport contract. They are retained for development and
debug views only; do not promote them into shared transport without a design
change:

* diffuse nearest-hit distance (``ssrt_gi_aux_texture.r``)
* diffuse range class (``ssrt_gi_aux_texture.g``)
* specular hit distance (``ssrt_specular_visibility_raw.g``)
* hit UV outside immediate trace consumption
* hit position, hit normal, surface/material ID
* trace step count, hit flags
* per-ray radiance, per-ray distance
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntFlag
from typing import Any


class SSRTCapability(IntFlag):
    """Bitmask of SSRT transport capabilities required by active consumers."""

    NONE = 0
    DIFFUSE_TRACE = 1 << 0
    DIFFUSE_RADIANCE = 1 << 1
    DIFFUSE_VISIBILITY = 1 << 2
    DIFFUSE_SUPPORT = 1 << 3
    SPECULAR_TRACE = 1 << 4
    SPECULAR_RADIANCE = 1 << 5
    # Stage 12.1: dominant open/bent direction derived from the SAME diffuse
    # rays. Requested only by consumers that genuinely use it (directional AO).
    DIFFUSE_DIRECTION = 1 << 6
    # Stage 12.3: short-range specular visibility derived from the SAME specular
    # rays. Requested only by specular occlusion.
    SPECULAR_VISIBILITY = 1 << 7
    # Stage 12.6: screen-space refraction for transmissive materials.
    REFRACTION_TRACE = 1 << 8
    REFRACTION_RADIANCE = 1 << 9


class SSRTFamily(Enum):
    """Transport families."""

    DIFFUSE = "diffuse"
    SPECULAR = "specular"
    REFRACTION = "refraction"


class SSRTResourceState(Enum):
    """Lifecycle of an optional SSRT resource bundle.

    ``ABSENT``  never allocated (the family was never enabled this session)
    ``READY``   allocated but not required by the active plan (dormant)
    ``ACTIVE``  allocated and used by the active plan
    """

    ABSENT = "ABSENT"
    READY = "READY"
    ACTIVE = "ACTIVE"


# Consumer identifiers used in diagnostics and requirement resolution.
CONSUMER_GI = "GI"
CONSUMER_AO = "AO"
CONSUMER_DIRECTIONAL_AO = "DIRECTIONAL_AO"
CONSUMER_REFLECTIONS = "REFLECTIONS"
CONSUMER_SPECULAR_OCCLUSION = "SPECULAR_OCCLUSION"
CONSUMER_REFRACTION = "REFRACTION"


@dataclass(frozen=True)
class SSRTPlan:
    """Immutable description of the SSRT work required by one configuration."""

    capabilities: SSRTCapability = SSRTCapability.NONE
    consumers: frozenset[str] = frozenset()

    # -- capability queries ------------------------------------------------

    def has(self, capability: SSRTCapability) -> bool:
        """True when every bit in ``capability`` is required by this plan."""
        return (self.capabilities & capability) == capability

    @property
    def diffuse_active(self) -> bool:
        return bool(self.capabilities & SSRTCapability.DIFFUSE_TRACE)

    @property
    def specular_active(self) -> bool:
        return bool(self.capabilities & SSRTCapability.SPECULAR_TRACE)

    @property
    def refraction_active(self) -> bool:
        return bool(self.capabilities & SSRTCapability.REFRACTION_TRACE)

    @property
    def needs_refraction(self) -> bool:
        """The refraction bundle must be allocated."""
        return self.refraction_active

    @property
    def needs_diffuse_trace(self) -> bool:
        """The shared half-resolution diffuse trace bundle must be allocated."""
        return self.diffuse_active

    @property
    def needs_direction(self) -> bool:
        """The bent/open direction output is required by an active consumer."""
        return self.has(SSRTCapability.DIFFUSE_DIRECTION)

    @property
    def needs_gi_bundle(self) -> bool:
        """The full-resolution GI reconstruction/denoise bundle is required."""
        return self.has(SSRTCapability.DIFFUSE_RADIANCE)

    @property
    def needs_specular_bundle(self) -> bool:
        """The SSRT-Reflections trace/blur/history bundle is required."""
        return self.specular_active

    @property
    def needs_specular_visibility(self) -> bool:
        """Short-range specular visibility is required (specular occlusion)."""
        return self.has(SSRTCapability.SPECULAR_VISIBILITY)

    @property
    def shares_diffuse(self) -> bool:
        """True when GI and AO both consume the same diffuse trace."""
        return (
            self.has(SSRTCapability.DIFFUSE_RADIANCE)
            and self.has(SSRTCapability.DIFFUSE_VISIBILITY)
        )

    @property
    def is_empty(self) -> bool:
        return self.capabilities == SSRTCapability.NONE

    # -- diagnostics -------------------------------------------------------

    def capability_names(self) -> list[str]:
        """Stable, human-readable list of active capability names."""
        return [c.name for c in SSRTCapability if c is not SSRTCapability.NONE and self.has(c)]

    def family_states(self) -> dict[str, bool]:
        return {
            SSRTFamily.DIFFUSE.value: self.diffuse_active,
            SSRTFamily.SPECULAR.value: self.specular_active,
            SSRTFamily.REFRACTION.value: self.refraction_active,
        }

    def describe(self) -> dict[str, Any]:
        """Compact dict for debug overlays and benchmark logs."""
        return {
            "consumers": sorted(self.consumers),
            "capabilities": self.capability_names(),
            "families": self.family_states(),
            "shares_diffuse": self.shares_diffuse,
        }


def resolve_ssrt_plan(config: Any) -> SSRTPlan:
    """Derives the required SSRT plan from the current graphics configuration.

    Only capabilities consumed by the *current* implementations are emitted:

    * SSRT-GI consumes diffuse radiance and per-pixel hit support.
    * SSRT-AO consumes the shared diffuse visibility.
    * SSRT-Reflections consumes specular radiance.

    ``DIFFUSE_TRACE`` is emitted whenever either diffuse consumer is enabled,
    because the trace is a single atomic dispatch that produces both outputs.
    """
    capabilities = SSRTCapability.NONE
    consumers: set[str] = set()

    gi_enabled = bool(getattr(config, "ssrt_gi_enabled", False))
    ao_enabled = bool(getattr(config, "ssrt_ao_enabled", False))
    reflections_enabled = bool(getattr(config, "ssrt_reflections_enabled", False))

    if gi_enabled:
        consumers.add(CONSUMER_GI)
        capabilities |= (
            SSRTCapability.DIFFUSE_TRACE
            | SSRTCapability.DIFFUSE_RADIANCE
            | SSRTCapability.DIFFUSE_SUPPORT
        )

    if ao_enabled:
        consumers.add(CONSUMER_AO)
        capabilities |= SSRTCapability.DIFFUSE_TRACE | SSRTCapability.DIFFUSE_VISIBILITY

    # Stage 12.2: directional AO consumes the bent direction. It is a property of
    # the diffuse trace itself (the same rays produce it), so it must be requested
    # whenever the user enables it -- not only when SSRT-AO is enabled.
    if bool(getattr(config, "ssrt_ao_directional", False)):
        consumers.add(CONSUMER_DIRECTIONAL_AO)
        capabilities |= SSRTCapability.DIFFUSE_TRACE | SSRTCapability.DIFFUSE_DIRECTION

    if reflections_enabled:
        consumers.add(CONSUMER_REFLECTIONS)
        capabilities |= SSRTCapability.SPECULAR_TRACE | SSRTCapability.SPECULAR_RADIANCE

    # Stage 12.3: specular occlusion needs a short-range specular visibility
    # signal. It shares the reflection trace when reflections are enabled;
    # otherwise it runs the same trace with radiance output disabled (no
    # reflection composition).
    if bool(getattr(config, "ssrt_specular_occlusion", False)):
        consumers.add(CONSUMER_SPECULAR_OCCLUSION)
        capabilities |= (
            SSRTCapability.SPECULAR_TRACE | SSRTCapability.SPECULAR_VISIBILITY
        )

    # Stage 12.6: screen-space refraction for transmissive materials.
    if bool(getattr(config, "ssrt_refraction", False)):
        consumers.add(CONSUMER_REFRACTION)
        capabilities |= (
            SSRTCapability.REFRACTION_TRACE | SSRTCapability.REFRACTION_RADIANCE
        )

    return SSRTPlan(capabilities=capabilities, consumers=frozenset(consumers))


__all__ = [
    "CONSUMER_AO",
    "CONSUMER_DIRECTIONAL_AO",
    "CONSUMER_GI",
    "CONSUMER_REFLECTIONS",
    "CONSUMER_REFRACTION",
    "CONSUMER_SPECULAR_OCCLUSION",
    "SSRTCapability",
    "SSRTFamily",
    "SSRTPlan",
    "SSRTResourceState",
    "resolve_ssrt_plan",
]
