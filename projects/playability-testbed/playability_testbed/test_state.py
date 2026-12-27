from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class TestState:
    active_level_name: str = "a"
    active_scheme: str = "KeyboardMouse"
    level_status: str = "starting"
    async_status: str = "idle"
    checkpoint_name: str = "start"
