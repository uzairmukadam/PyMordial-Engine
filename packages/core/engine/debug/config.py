"""Debug tooling activation.

Debug tools are strictly opt-in. They activate when an explicit environment
variable is set (useful for launching a game in developer mode) or when the
application configuration enables them. When inactive the Core allocates no
debug menu state and performs no per-frame debug work.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

#: Primary environment variable that turns on the F1/F2/F3 debug menus.
ENV_DEBUG_MENU = "PYMORDIAL_DEBUG_MENU"
#: General development flag also accepted for convenience.
ENV_DEBUG = "PYMORDIAL_DEBUG"

_TRUTHY = ("1", "true", "yes", "on", "enabled")


def _truthy(value: object) -> bool:
    if value is None:
        return False
    return str(value).strip().lower() in _TRUTHY


def debug_menu_enabled_from_env(environ: Mapping[str, str] | None = None) -> bool:
    """Return True when the debug menus are enabled via environment."""
    env = os.environ if environ is None else environ
    return _truthy(env.get(ENV_DEBUG_MENU)) or _truthy(env.get(ENV_DEBUG))


__all__ = [
    "ENV_DEBUG_MENU",
    "ENV_DEBUG",
    "debug_menu_enabled_from_env",
]
