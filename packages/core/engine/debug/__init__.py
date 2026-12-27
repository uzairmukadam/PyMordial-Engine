"""Core developer debug tooling.

The debug menus (F1 performance, F2 graphics, F3 custom) are Core-owned and
strictly opt-in. Activate them with ``PYMORDIAL_DEBUG_MENU=1`` (or
``PYMORDIAL_DEBUG=1``), or set ``AppConfig(debug_menu=True)``.
"""

from engine.debug.config import (
    ENV_DEBUG,
    ENV_DEBUG_MENU,
    debug_menu_enabled_from_env,
)
from engine.debug.menu import (
    MENU_CUSTOM,
    MENU_GRAPHICS,
    MENU_OFF,
    MENU_PERF,
    DebugMenuSystem,
    DebugOverlayPanel,
    DebugOverlaySnapshot,
)
from engine.debug.metrics import PerformanceMetrics, PerformanceMonitor, format_bytes
from engine.debug.options import (
    ActionOption,
    ChoiceOption,
    DebugOption,
    DebugOptions,
    DebugSection,
    InfoOption,
    NumberOption,
    ToggleOption,
)

__all__ = [
    "ENV_DEBUG",
    "ENV_DEBUG_MENU",
    "debug_menu_enabled_from_env",
    "DebugMenuSystem",
    "DebugOverlayPanel",
    "DebugOverlaySnapshot",
    "MENU_OFF",
    "MENU_PERF",
    "MENU_GRAPHICS",
    "MENU_CUSTOM",
    "PerformanceMetrics",
    "PerformanceMonitor",
    "format_bytes",
    "DebugOption",
    "ToggleOption",
    "ChoiceOption",
    "NumberOption",
    "ActionOption",
    "InfoOption",
    "DebugSection",
    "DebugOptions",
]
