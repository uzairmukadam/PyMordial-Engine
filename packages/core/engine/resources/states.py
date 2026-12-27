"""Explicit resource lifecycle states.

States distinguish background preparation, main-thread finalization, usable
ready state, failure, and cancellation.
"""

from __future__ import annotations

from enum import Enum, auto


class ResourceState(Enum):
    """Lifecycle state of a resource request."""

    UNLOADED = auto()   # not known to the manager / never requested
    REQUESTED = auto()  # request accepted, not yet started
    LOADING = auto()    # worker reading/decoding
    CPU_READY = auto()  # CPU data prepared, awaiting main-thread finalization
    FINALIZING = auto() # main-thread finalizer running
    READY = auto()      # usable
    FAILED = auto()     # load failed; exception retained
    CANCELLED = auto()  # cancelled before completion

    @property
    def is_terminal(self) -> bool:
        return self in (ResourceState.READY, ResourceState.FAILED, ResourceState.CANCELLED)

    @property
    def is_ready(self) -> bool:
        return self is ResourceState.READY


__all__ = ["ResourceState"]
