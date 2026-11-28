"""Demand-driven Screen-Space Ray Tracing (SSRT) requirement planning.

Stage 11 introduces a single place that answers one question:

    "Given the current graphics configuration, which SSRT transport work
     must actually run this frame?"

The engine has three SSRT consumers today:

    AMRGI        screen-space ray-traced diffuse global illumination
    SSRT AO      ambient occlusion driven by the shared diffuse visibility
    SSR          screen-space specular reflections

AMRGI and SSRT AO already share one diffuse trace: ``amrgi_trace.comp``
accumulates radiance and near-range visibility from the *same* rays, gated by
``u_RadianceRequested`` / ``u_VisibilityRequested``. SSR is an independent
specular workload and never shares rays with the diffuse trace.

This module only *describes* requirements. It allocates nothing and dispatches
nothing; the passes own their resources and the pipeline owns activation.

Capability vocabulary
---------------------

``DIFFUSE_TRACE``       the shared diffuse ray march must run
``DIFFUSE_RADIANCE``    incoming indirect diffuse radiance is consumed (GI)
``DIFFUSE_VISIBILITY``  local near-range visibility is consumed (SSRT AO)
``DIFFUSE_SUPPORT``     per-pixel hit support is consumed (GI lone rejection)
``SPECULAR_TRACE``      the specular reflection ray march must run (SSR)
``SPECULAR_RADIANCE``   reflected radiance is consumed (SSR)

``DIRECTED_TRACE`` / ``DIRECTED_VISIBILITY`` are deliberately *not* defined.
Stage 12 may add directed transport (contact shadows, refraction); until an
existing effect genuinely needs it, representing it would only invite
speculative allocation. The family enum below reserves the conceptual slot.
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


class SSRTFamily(Enum):
    """Transport families. ``DIRECTED`` is reserved and currently inert."""

    DIFFUSE = "diffuse"
    SPECULAR = "specular"
    DIRECTED = "directed"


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
CONSUMER_SSR = "SSR"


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
    def directed_active(self) -> bool:
        """Directed transport is reserved for Stage 12 and never active here."""
        return False

    @property
    def needs_diffuse_trace(self) -> bool:
        """The shared half-resolution diffuse trace bundle must be allocated."""
        return self.diffuse_active

    @property
    def needs_gi_bundle(self) -> bool:
        """The full-resolution GI reconstruction/denoise bundle is required."""
        return self.has(SSRTCapability.DIFFUSE_RADIANCE)

    @property
    def needs_specular_bundle(self) -> bool:
        """The SSR trace/blur/history bundle is required."""
        return self.specular_active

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
            SSRTFamily.DIRECTED.value: self.directed_active,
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

    * AMRGI consumes diffuse radiance and per-pixel hit support.
    * SSRT AO consumes the shared diffuse visibility.
    * SSR consumes specular radiance.

    ``DIFFUSE_TRACE`` is emitted whenever either diffuse consumer is enabled,
    because the trace is a single atomic dispatch that produces both outputs.
    """
    capabilities = SSRTCapability.NONE
    consumers: set[str] = set()

    gi_mode = str(getattr(config, "gi_mode", "OFF")).upper()
    ao_mode = str(getattr(config, "ao_mode", "OFF")).upper()
    ssr_enabled = bool(getattr(config, "ssr_enabled", False))

    if gi_mode == "AMRGI":
        consumers.add(CONSUMER_GI)
        capabilities |= (
            SSRTCapability.DIFFUSE_TRACE
            | SSRTCapability.DIFFUSE_RADIANCE
            | SSRTCapability.DIFFUSE_SUPPORT
        )

    if ao_mode == "SSRT":
        consumers.add(CONSUMER_AO)
        capabilities |= SSRTCapability.DIFFUSE_TRACE | SSRTCapability.DIFFUSE_VISIBILITY

    if ssr_enabled:
        consumers.add(CONSUMER_SSR)
        capabilities |= SSRTCapability.SPECULAR_TRACE | SSRTCapability.SPECULAR_RADIANCE

    return SSRTPlan(capabilities=capabilities, consumers=frozenset(consumers))


__all__ = [
    "CONSUMER_AO",
    "CONSUMER_GI",
    "CONSUMER_SSR",
    "SSRTCapability",
    "SSRTFamily",
    "SSRTPlan",
    "SSRTResourceState",
    "resolve_ssrt_plan",
]
