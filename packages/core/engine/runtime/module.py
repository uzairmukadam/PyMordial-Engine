"""Minimal Module base contract for the engine core.

A Module is a reusable engine capability layered over Core. Its lifecycle is
limited to generic phases meaningful before Graphics, Physics, Input, or
Mapping exist:

    on_attach(app)      once, after dependencies are attached
    on_fixed_update(dt) fixed simulation tick
    on_update(dt)       variable frame update
    on_detach()         once, during shutdown or module removal

Map-specific, render, and UI hooks are deliberately absent; they belong to
later NC stages and to subsystem-specific extension APIs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from engine.runtime.app import Application


class Module:
    """Base class for reusable engine capabilities layered over Core."""

    enabled: bool = True

    def on_attach(self, app: "Application") -> None:
        """Called once when the module is attached to the application."""
        return None

    def on_fixed_update(self, app: "Application", dt: float) -> None:
        """Called during a fixed simulation tick."""
        return None

    def on_update(self, app: "Application", dt: float) -> None:
        """Called during a variable frame update."""
        return None

    def on_detach(self, app: "Application") -> None:
        """Called when the module is detached or the application shuts down."""
        return None


__all__ = ["Module"]
