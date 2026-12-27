"""Initialization-time composition hooks for first-party providers.

Core keeps these hooks provider-neutral. An outer standard-distribution
bootstrap supplies factories explicitly; Core modules never import providers.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


_factories: dict[str, Callable[..., Any]] = {}


def set_default_device_factory(subsystem: str, factory: Callable[..., Any]) -> None:
    if subsystem not in {"physics", "input", "audio", "graphics"}:
        raise ValueError(f"Unknown subsystem: {subsystem}")
    _factories[subsystem] = factory


def create_default_device(subsystem: str, **kwargs: Any) -> Any:
    factory = _factories.get(subsystem)
    if factory is None:
        factory = _builtin_factory(subsystem)
    if factory is None:
        raise RuntimeError(
            f"No default provider is configured for {subsystem}. "
            "Supply a device explicitly or use the standard PyMordial bootstrap."
        )
    return factory(**kwargs)


def _builtin_factory(subsystem: str) -> Optional[Callable[..., Any]]:
    """Return the built-in Core device factory for a subsystem, if any.

    Core-owned backends are migrated here over the roadmap; graphics is the
    first. External factories registered via ``set_default_device_factory``
    still take precedence.
    """
    if subsystem == "graphics":
        from engine.graphics.opengl import OpenGLBackend

        return OpenGLBackend
    if subsystem == "input":
        from engine.input.pygame import PygameInputDevice

        return PygameInputDevice
    return None


def clear_default_device_factories() -> None:
    _factories.clear()
