"""Custom debug option interface (F3 menu).

Modules and game projects describe their own debug controls by registering
``DebugOption`` instances on a ``DebugOptions`` registry. The registry is
sectioned so the F3 menu can group options; each option owns how it is
displayed and how it reacts to user input. No backend or UI library types are
exposed here.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any


class DebugOption:
    """Base class for a mutable debug menu row.

    ``display_value`` yields the current value text. ``activate`` receives a
    direction (``+1``/``-1`` for navigation keys, ``0`` for activation such as
    Enter or a click). Options that need no interaction just report text.
    """

    kind: str = "option"

    def __init__(self, label: str) -> None:
        self.label = str(label)

    def display_value(self) -> str:
        return ""

    def activate(self, direction: int = 0) -> None:
        """Apply a user interaction. Default: no-op."""
        return None

    def is_interactive(self) -> bool:
        return True

    def row_text(self) -> str:
        value = self.display_value()
        return f"{self.label}: {value}" if value else self.label

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{type(self).__name__}({self.label!r})"


class ToggleOption(DebugOption):
    """A boolean option toggled by Enter/click."""

    kind = "toggle"

    def __init__(
        self,
        label: str,
        getter: Callable[[], bool],
        setter: Callable[[bool], None],
    ) -> None:
        super().__init__(label)
        self._getter = getter
        self._setter = setter

    def display_value(self) -> str:
        try:
            return "ON" if bool(self._getter()) else "OFF"
        except Exception:
            return "?"

    def value(self) -> bool:
        try:
            return bool(self._getter())
        except Exception:
            return False

    def set_value(self, value: bool) -> None:
        try:
            self._setter(bool(value))
        except Exception:
            return None

    def activate(self, direction: int = 0) -> None:
        try:
            self._setter(not bool(self._getter()))
        except Exception:
            return None


class ChoiceOption(DebugOption):
    """A single-value choice cycled with Left/Right or toggled with Enter."""

    kind = "choice"

    def __init__(
        self,
        label: str,
        choices: Sequence[Any],
        getter: Callable[[], Any],
        setter: Callable[[Any], None],
        *,
        formatter: Callable[[Any], str] | None = None,
    ) -> None:
        super().__init__(label)
        self._choices = list(choices)
        self._getter = getter
        self._setter = setter
        self._formatter = formatter

    def _index(self) -> int:
        try:
            current = self._getter()
        except Exception:
            return 0
        for index, choice in enumerate(self._choices):
            if choice == current:
                return index
        # Options backed by plain strings may store normalized values.
        current_text = str(current)
        for index, choice in enumerate(self._choices):
            if str(choice) == current_text:
                return index
        return 0

    def _format(self, value: Any) -> str:
        if self._formatter is not None:
            try:
                return str(self._formatter(value))
            except Exception:
                pass
        enum_value = getattr(value, "value", None)
        if enum_value is not None:
            return str(enum_value)
        return str(value)

    def choices(self) -> tuple[Any, ...]:
        return tuple(self._choices)

    def index(self) -> int:
        return self._index()

    def value(self) -> Any:
        if not self._choices:
            return None
        return self._choices[self._index()]

    def format_value(self, value: Any) -> str:
        return self._format(value)

    def set_value(self, value: Any) -> None:
        try:
            self._setter(value)
        except Exception:
            return None

    def display_value(self) -> str:
        if not self._choices:
            return ""
        return self._format(self._choices[self._index()])

    def activate(self, direction: int = 0) -> None:
        if not self._choices:
            return
        index = self._index()
        step = 0 if direction == 0 else (1 if direction > 0 else -1)
        if step == 0:
            step = 1
        index = (index + step) % len(self._choices)
        try:
            self._setter(self._choices[index])
        except Exception:
            return None


class NumberOption(DebugOption):
    """A clamped numeric option adjusted with Left/Right."""

    kind = "number"

    def __init__(
        self,
        label: str,
        minimum: float,
        maximum: float,
        getter: Callable[[], float],
        setter: Callable[[float], None],
        *,
        step: float = 1.0,
        integer: bool = False,
        formatter: Callable[[float], str] | None = None,
    ) -> None:
        super().__init__(label)
        if maximum < minimum:
            raise ValueError("maximum must be >= minimum")
        if step <= 0.0:
            raise ValueError("step must be positive")
        self.minimum = float(minimum)
        self.maximum = float(maximum)
        self._getter = getter
        self._setter = setter
        self.step = float(step)
        self.integer = bool(integer)
        self._formatter = formatter

    def display_value(self) -> str:
        try:
            value = float(self._getter())
        except Exception:
            return "?"
        if self._formatter is not None:
            try:
                return str(self._formatter(value))
            except Exception:
                pass
        if self.integer:
            return str(int(round(value)))
        return f"{value:.2f}"

    def activate(self, direction: int = 0) -> None:
        if direction == 0:
            return
        try:
            current = float(self._getter())
        except Exception:
            current = self.minimum
        magnitude = abs(int(direction)) or 1
        value = current + (self.step * magnitude if direction > 0 else -self.step * magnitude)
        value = max(self.minimum, min(self.maximum, value))
        if self.integer:
            value = float(int(round(value)))
        try:
            self._setter(int(round(value)) if self.integer else value)
        except Exception:
            return None

    def value(self) -> float:
        try:
            return float(self._getter())
        except Exception:
            return self.minimum

    def set_value(self, value: float) -> None:
        try:
            clamped = max(self.minimum, min(self.maximum, float(value)))
            if self.integer:
                clamped = float(int(round(clamped)))
            self._setter(int(round(clamped)) if self.integer else clamped)
        except Exception:
            return None

    def fraction(self) -> float:
        value = self.value()
        span = max(self.maximum - self.minimum, 1e-9)
        return max(0.0, min(1.0, (value - self.minimum) / span))

    def slider_text(self, width: int = 12) -> str:
        width = max(4, int(width))
        filled = int(round(self.fraction() * width))
        return f"[{'#' * filled}{'-' * (width - filled)}]"

    def row_text(self) -> str:
        value = self.display_value()
        base = f"{self.label}: {value}" if value else self.label
        return f"{base} {self.slider_text()}"


class ActionOption(DebugOption):
    """A button row that invokes a callback when activated."""

    kind = "action"

    def __init__(self, label: str, callback: Callable[[], None]) -> None:
        super().__init__(label)
        self._callback = callback

    def display_value(self) -> str:
        return "RUN"

    def activate(self, direction: int = 0) -> None:
        try:
            self._callback()
        except Exception:
            return None


class InfoOption(DebugOption):
    """A read-only information row."""

    kind = "info"

    def __init__(self, label: str, getter: Callable[[], Any]) -> None:
        super().__init__(label)
        self._getter = getter

    def display_value(self) -> str:
        try:
            return str(self._getter())
        except Exception:
            return "?"

    def is_interactive(self) -> bool:
        return False

    def activate(self, direction: int = 0) -> None:
        return None


@dataclass(slots=True)
class DebugSection:
    """A named group of options shown as one panel in the F3 menu."""

    name: str
    options: list[DebugOption] = field(default_factory=list)


class DebugOptions:
    """Registry of custom options contributed by modules and projects."""

    def __init__(self) -> None:
        self._sections: dict[str, DebugSection] = {}

    # ------------------------------------------------------------------ sections
    def section(self, name: str) -> DebugSection:
        key = str(name)
        section = self._sections.get(key)
        if section is None:
            section = DebugSection(name=key)
            self._sections[key] = section
        return section

    def sections(self) -> tuple[DebugSection, ...]:
        return tuple(self._sections.values())

    @property
    def is_empty(self) -> bool:
        return not any(section.options for section in self._sections.values())

    def clear(self, section: str | None = None) -> None:
        if section is None:
            self._sections.clear()
            return
        existing = self._sections.get(str(section))
        if existing is not None:
            existing.options.clear()

    def remove(self, option: DebugOption) -> bool:
        for section in self._sections.values():
            try:
                section.options.remove(option)
                return True
            except ValueError:
                continue
        return False

    # ------------------------------------------------------------------ adders
    def add(self, section: str, option: DebugOption) -> DebugOption:
        self.section(section).options.append(option)
        return option

    def add_toggle(
        self,
        section: str,
        label: str,
        getter: Callable[[], bool],
        setter: Callable[[bool], None],
    ) -> ToggleOption:
        return self.add(section, ToggleOption(label, getter, setter))  # type: ignore[return-value]

    def add_choice(
        self,
        section: str,
        label: str,
        choices: Sequence[Any],
        getter: Callable[[], Any],
        setter: Callable[[Any], None],
        *,
        formatter: Callable[[Any], str] | None = None,
    ) -> ChoiceOption:
        return self.add(  # type: ignore[return-value]
            section, ChoiceOption(label, choices, getter, setter, formatter=formatter)
        )

    def add_number(
        self,
        section: str,
        label: str,
        minimum: float,
        maximum: float,
        getter: Callable[[], float],
        setter: Callable[[float], None],
        *,
        step: float = 1.0,
        integer: bool = False,
        formatter: Callable[[float], str] | None = None,
    ) -> NumberOption:
        return self.add(  # type: ignore[return-value]
            section,
            NumberOption(
                label,
                minimum,
                maximum,
                getter,
                setter,
                step=step,
                integer=integer,
                formatter=formatter,
            ),
        )

    def add_action(
        self,
        section: str,
        label: str,
        callback: Callable[[], None],
    ) -> ActionOption:
        return self.add(section, ActionOption(label, callback))  # type: ignore[return-value]

    def add_info(
        self,
        section: str,
        label: str,
        getter: Callable[[], Any],
    ) -> InfoOption:
        return self.add(section, InfoOption(label, getter))  # type: ignore[return-value]

    # ------------------------------------------------------------------ queries
    def flatten(self) -> tuple[tuple[str, DebugOption], ...]:
        rows: list[tuple[str, DebugOption]] = []
        for section in self._sections.values():
            for option in section.options:
                rows.append((section.name, option))
        return tuple(rows)

    def interactive_options(self) -> tuple[DebugOption, ...]:
        return tuple(option for _, option in self.flatten() if option.is_interactive())


__all__ = [
    "DebugOption",
    "ToggleOption",
    "ChoiceOption",
    "NumberOption",
    "ActionOption",
    "InfoOption",
    "DebugSection",
    "DebugOptions",
]
