"""Runtime rebinding and user-override layer for semantic input actions.

This module operates on the *existing* :class:`InputActions` / ``ActionContext`` /
``ActionMap`` / ``Binding`` objects. It never re-implements evaluation.

Design
------
- **Project defaults** are the bindings produced by the configuration loader.
  They are treated as immutable from the rebinding layer's perspective.
- **User overrides** are a small, serializable set of ``(context, action,
  binding_index, slot) -> control`` changes. Applying an override mutates the
  *effective* runtime binding only; the original default control is remembered
  so it can be restored.
- **Reset** restores effective behavior from the remembered project defaults.

Override file shape (JSON)::

    {
      "overrides": [
        {"context": "camera", "action": "boost", "binding": 0,
         "slot": "control", "control": "keyboard.f"}
      ]
    }
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from engine.input.action_map import Control, InputActions, parse_control


class RebindError(ValueError):
    """Raised when a rebind/reset request cannot be satisfied."""


class BindingOverrides:
    """Tracks user overrides against project-default bindings.

    Each override records the original default control so it can be restored
    without reconstructing the action map.
    """

    __slots__ = ("_overrides", "_defaults")

    def __init__(self) -> None:
        # (context, action, binding_index, slot) -> new control identifier
        self._overrides: dict[tuple[str, str, int, str], str] = {}
        # (context, action, binding_index, slot) -> original Control
        self._defaults: dict[tuple[str, str, int, str], Control] = {}

    # -- rebinding ---------------------------------------------------------

    def rebind(
        self,
        actions: InputActions,
        *,
        context: str,
        action: str,
        control: str,
        binding: int = 0,
        slot: str | None = None,
    ) -> None:
        """Change one binding slot of an action to a new physical control.

        ``binding`` selects the binding index within the action; ``slot``
        selects which control of that binding (defaults to the binding's first
        slot). The project default is preserved for later reset.
        """
        ctx, act, bnd, slot_name = self._resolve(actions, context, action, binding, slot)
        new_control = self._parse(control)

        key = (context, action, binding, slot_name)
        if key not in self._defaults:
            self._defaults[key] = bnd.get_slot(slot_name)
        bnd.set_slot(slot_name, new_control)
        self._overrides[key] = control

    # -- reset -------------------------------------------------------------

    def reset_binding(
        self,
        actions: InputActions,
        *,
        context: str,
        action: str,
        binding: int = 0,
        slot: str | None = None,
    ) -> bool:
        """Restore one overridden binding slot to its project default."""
        ctx, act, bnd, slot_name = self._resolve(actions, context, action, binding, slot)
        key = (context, action, binding, slot_name)
        default = self._defaults.pop(key, None)
        self._overrides.pop(key, None)
        if default is None:
            return False
        bnd.set_slot(slot_name, default)
        return True

    def reset_action(self, actions: InputActions, *, context: str, action: str) -> int:
        """Restore all overridden bindings of one action. Returns count reset."""
        ctx = actions.contexts.get(context)
        if ctx is None:
            raise RebindError(f"Unknown context {context!r}.")
        if ctx.action_map.get(action) is None:
            raise RebindError(f"Unknown action {action!r} in context {context!r}.")
        keys = [k for k in self._overrides if k[0] == context and k[1] == action]
        for key in keys:
            _, _, bnd, slot_name = self._resolve(actions, context, action, key[2], key[3])
            default = self._defaults.pop(key, None)
            self._overrides.pop(key, None)
            if default is not None:
                bnd.set_slot(slot_name, default)
        return len(keys)

    def reset_all(self, actions: InputActions) -> int:
        """Restore every overridden binding to its project default."""
        keys = list(self._overrides)
        for key in keys:
            context, action, binding, slot_name = key
            _, _, bnd, slot_name = self._resolve(actions, context, action, binding, slot_name)
            default = self._defaults.pop(key, None)
            self._overrides.pop(key, None)
            if default is not None:
                bnd.set_slot(slot_name, default)
        return len(keys)

    # -- queries -----------------------------------------------------------

    def is_overridden(self, *, context: str, action: str, binding: int = 0, slot: str | None = None) -> bool:
        if slot is None:
            return any(k[0] == context and k[1] == action and k[2] == binding for k in self._overrides)
        return (context, action, binding, slot) in self._overrides

    def count(self) -> int:
        return len(self._overrides)

    # -- serialization -----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "overrides": [
                {
                    "context": context,
                    "action": action,
                    "binding": binding,
                    "slot": slot,
                    "control": control,
                }
                for (context, action, binding, slot), control in self._overrides.items()
            ]
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def load(self, actions: InputActions, data: dict[str, Any]) -> int:
        """Apply overrides from a dict. Returns the number applied."""
        if not isinstance(data, dict):
            raise RebindError("Override data must be a JSON object.")
        entries = data.get("overrides", [])
        if not isinstance(entries, list):
            raise RebindError("'overrides' must be a list.")
        applied = 0
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise RebindError(f"overrides[{index}] must be an object.")
            try:
                self.rebind(
                    actions,
                    context=entry["context"],
                    action=entry["action"],
                    control=entry["control"],
                    binding=int(entry.get("binding", 0)),
                    slot=entry.get("slot"),
                )
            except KeyError as exc:
                raise RebindError(f"overrides[{index}] missing field {exc}.") from exc
            applied += 1
        return applied

    def load_file(self, actions: InputActions, path: str | Path) -> int:
        file_path = Path(path)
        try:
            raw = json.loads(file_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise RebindError(f"Override file not found: {file_path}") from exc
        except json.JSONDecodeError as exc:
            raise RebindError(f"Invalid JSON in override file {file_path}: {exc}") from exc
        return self.load(actions, raw)

    # -- internals ---------------------------------------------------------

    def _resolve(self, actions: InputActions, context: str, action: str, binding: int, slot: str | None):
        ctx = actions.contexts.get(context)
        if ctx is None:
            raise RebindError(f"Unknown context {context!r}.")
        act = ctx.action_map.get(action)
        if act is None:
            raise RebindError(f"Unknown action {action!r} in context {context!r}.")
        if not isinstance(binding, int) or binding < 0 or binding >= len(act.bindings):
            raise RebindError(
                f"Action {action!r} in context {context!r} has no binding index {binding}."
            )
        bnd = act.bindings[binding]
        slots = bnd.slot_names()
        if not slots:
            raise RebindError(f"Binding {binding} of action {action!r} is not rebindable.")
        slot_name = slot if slot is not None else slots[0]
        if slot_name not in slots:
            raise RebindError(
                f"Binding {binding} of action {action!r} has no slot {slot_name!r}; "
                f"available: {list(slots)}."
            )
        return ctx, act, bnd, slot_name

    @staticmethod
    def _parse(control: str) -> Control:
        try:
            return parse_control(control)
        except ValueError as exc:
            raise RebindError(str(exc)) from exc


__all__ = ["BindingOverrides", "RebindError"]
