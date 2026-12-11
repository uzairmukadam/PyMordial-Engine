"""Generic runtime configuration variable (CVar) system.

Provides typed values, defaults, current values, optional numeric min/max
validation, and ownership-safe change callbacks. Core registers only the
settings NC-1 itself requires; future services register their own.
"""

from __future__ import annotations

from dataclasses import dataclass, field, field
from typing import Any, Callable, Generic, TypeVar

T = TypeVar("T", int, float, bool, str)


@dataclass(slots=True)
class CVar(Generic[T]):
    """A strongly typed configuration variable with change notifications."""

    name: str
    default: T
    description: str = ""
    min: T | None = None
    max: T | None = None

    _value: T = field(init=False)
    _callbacks: list[Callable[[T, T], None]] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self._value = self.default
        object.__setattr__(self, "name", self.name.lower())

    @property
    def value(self) -> T:
        return self._value

    def get(self) -> T:
        return self._value

    def set(self, new_value: Any) -> bool:
        """Assign a new value with type conversion, clamping, and notification."""
        try:
            if self._value is not None and type(self._value) is bool and isinstance(new_value, str):
                parsed: Any = new_value.strip().lower() in ("true", "1", "yes", "on")
            else:
                parsed = type(self._value)(new_value)
        except (ValueError, TypeError):
            return False

        if type(self._value) in (int, float):
            if self.min is not None:
                parsed = max(self.min, parsed)  # type: ignore[assignment]
            if self.max is not None:
                parsed = min(self.max, parsed)  # type: ignore[assignment]

        if parsed == self._value:
            return True

        old_val = self._value
        self._value = parsed  # type: ignore[assignment]
        for cb in list(self._callbacks):
            try:
                cb(old_val, self._value)  # type: ignore[arg-type]
            except Exception:
                pass
        return True

    def add_callback(self, callback: Callable[[T, T], None]) -> object:
        """Register a change listener. Returns an opaque removal token."""
        if callback not in self._callbacks:
            self._callbacks.append(callback)
        return _CallbackToken(self, callback)

    def remove_callback(self, callback: Callable[[T, T], None]) -> bool:
        """Remove a previously registered listener. Returns True if removed."""
        if callback in self._callbacks:
            self._callbacks.remove(callback)
            return True
        return False

    def reset(self) -> None:
        self._value = self.default

    def __repr__(self) -> str:
        return f"<CVar '{self.name}' = {self._value!r}>"


class _CallbackToken:
    """Opaque ownership token for a CVar callback. Removes only its own callback."""

    __slots__ = ("_cvar", "_callback")

    def __init__(self, cvar: CVar[Any], callback: Callable[[Any, Any], None]) -> None:
        self._cvar = cvar
        self._callback = callback

    def remove(self) -> bool:
        return self._cvar.remove_callback(self._callback)


class ConfigRegistry:
    """Registry of named CVars with ownership-safe callback management."""

    __slots__ = ("_cvars",)

    def __init__(self) -> None:
        self._cvars: dict[str, CVar[Any]] = {}

    def register(self, cvar: CVar[Any]) -> CVar[Any]:
        """Register a CVar. Re-registering the same name replaces it."""
        self._cvars[cvar.name] = cvar
        return cvar

    def get(self, name: str) -> CVar[Any] | None:
        return self._cvars.get(name.lower())

    def get_value(self, name: str, fallback: Any = None) -> Any:
        cvar = self.get(name)
        return cvar.value if cvar is not None else fallback

    def set_value(self, name: str, value: Any) -> bool:
        cvar = self.get(name)
        if cvar is None:
            return False
        return cvar.set(value)

    def all(self) -> dict[str, CVar[Any]]:
        return dict(self._cvars)


__all__ = ["CVar", "ConfigRegistry"]
