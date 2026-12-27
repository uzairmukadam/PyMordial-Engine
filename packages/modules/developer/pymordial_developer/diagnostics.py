from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True, slots=True)
class DebugSnapshot:
    application: dict[str, object]
    world: dict[str, object]
    input: dict[str, object]
    character: dict[str, object]
    physics: dict[str, object]
    graphics: dict[str, object]
    resources: dict[str, object]
    tasks: dict[str, object]
    level: dict[str, object]
    custom: dict[str, dict[str, object]]

    def as_dict(self) -> dict[str, object]:
        return {
            "application": dict(self.application),
            "world": dict(self.world),
            "input": dict(self.input),
            "character": dict(self.character),
            "physics": dict(self.physics),
            "graphics": dict(self.graphics),
            "resources": dict(self.resources),
            "tasks": dict(self.tasks),
            "level": dict(self.level),
            "custom": {k: dict(v) for k, v in self.custom.items()},
        }

    def format_text(self) -> str:
        lines = []
        for section, values in self.as_dict().items():
            lines.append(f"[{section}]")
            if isinstance(values, dict):
                for key, value in values.items():
                    lines.append(f"{key}: {value}")
        return "\n".join(lines)


class DiagnosticRegistry:
    def __init__(self) -> None:
        self._sources: dict[str, Callable[[], dict[str, object]]] = {}
        self.enabled = True

    def register(self, name: str, source: Callable[[], dict[str, object]]) -> None:
        self._sources[name] = source

    def unregister(self, name: str) -> bool:
        return self._sources.pop(name, None) is not None

    def collect(self) -> dict[str, dict[str, object]]:
        if not self.enabled:
            return {}
        result = {}
        for name, source in sorted(tuple(self._sources.items())):
            try:
                value = source()
                result[name] = dict(value) if isinstance(value, dict) else {"value": value}
            except Exception as exc:
                result[name] = {"error": type(exc).__name__, "message": str(exc)}
        return result

    def collect_from_app(self, app) -> DebugSnapshot:
        custom = self.collect()
        application = {
            "started": getattr(app, "_started", False),
            "frame_count": getattr(app.time, "frame_count", 0),
            "fixed_tick_count": getattr(app.time, "fixed_tick_count", 0),
            "real_delta": getattr(app.time, "real_delta_time", 0.0),
            "game_delta": getattr(app.time, "game_delta_time", 0.0),
        }
        world = {
            "entity_count": getattr(app.ecs, "active_count", 0),
            "world_active": getattr(app.world, "is_active", False),
        }
        input_data = {
            "scheme": getattr(getattr(app, "_debug_control_scheme", None), "value", "unknown"),
            "devices": len(app.input.gamepad_devices()) if app.input is not None else 0,
        }
        character = custom.pop("character", {})
        animation = custom.pop("animation", {})
        level = custom.pop("level", {})
        physics = {
            "started": app.physics is not None,
            "capabilities": str(app.physics.capabilities) if app.physics is not None else "inactive",
        }
        graphics = {
            "started": app.graphics is not None,
            "capabilities": str(app.graphics.capabilities) if app.graphics is not None else "inactive",
        }
        resources = {
            "diagnostics": app.diagnostics.snapshot(),
        }
        tasks = {
            "shutdown": app.tasks.is_shutdown,
        }
        if animation:
            custom["animation"] = animation
        return DebugSnapshot(
            application=application,
            world=world,
            input=input_data,
            character=character,
            physics=physics,
            graphics=graphics,
            resources=resources,
            tasks=tasks,
            level=level,
            custom=custom,
        )
