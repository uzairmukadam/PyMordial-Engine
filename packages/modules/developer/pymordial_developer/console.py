from __future__ import annotations

from dataclasses import dataclass
import shlex
from typing import Callable


@dataclass(frozen=True, slots=True)
class CommandResult:
    success: bool
    text: str


class DeveloperConsole:
    def __init__(self, config_registry=None) -> None:
        self._commands: dict[str, Callable[[list[str]], CommandResult | str | object]] = {}
        self.history: list[str] = []
        self.output: list[str] = []
        self.config_registry = config_registry

    def register(self, name: str, callback: Callable[[list[str]], object]) -> None:
        name = name.strip().lower()
        if not name or any(ch.isspace() for ch in name):
            raise ValueError("Command name must be a single non-empty token")
        self._commands[name] = callback

    def unregister(self, name: str) -> bool:
        return self._commands.pop(name.lower(), None) is not None

    def execute(self, line: str) -> CommandResult:
        line = line.strip()
        if not line:
            return CommandResult(False, "")
        self.history.append(line)
        try:
            argv = shlex.split(line)
        except ValueError as exc:
            result = CommandResult(False, f"Parse error: {exc}")
            self.output.append(result.text)
            return result
        name = argv[0].lower()
        args = argv[1:]
        if name in ("get", "set") and self.config_registry is not None:
            return self._execute_cvar(name, args)
        callback = self._commands.get(name)
        if callback is None:
            result = CommandResult(False, f"Unknown command: {name}")
        else:
            try:
                raw = callback(args)
                if isinstance(raw, CommandResult):
                    result = raw
                else:
                    result = CommandResult(True, str(raw) if raw is not None else "")
            except Exception as exc:
                result = CommandResult(False, f"Command error: {exc}")
        if result.text:
            self.output.append(result.text)
        return result

    def _execute_cvar(self, name: str, args: list[str]) -> CommandResult:
        if name == "get":
            if len(args) != 1:
                return CommandResult(False, "Usage: get <cvar>")
            cvar = self.config_registry.get(args[0])
            if cvar is None:
                return CommandResult(False, f"Unknown CVar: {args[0]}")
            return CommandResult(True, str(cvar.value))
        if len(args) != 2:
            return CommandResult(False, "Usage: set <cvar> <value>")
        if not self.config_registry.set_value(args[0], args[1]):
            return CommandResult(False, f"Could not set CVar: {args[0]}")
        cvar = self.config_registry.get(args[0])
        return CommandResult(True, str(cvar.value if cvar is not None else args[1]))
