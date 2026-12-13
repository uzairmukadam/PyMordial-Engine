"""Small validated RenderGraph (NC-3).

A pass declares inputs/outputs and ordering constraints. The graph validates
missing inputs, duplicate outputs, unknown ordering references, and cycles
before execution, then produces a deterministic execution order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional


@dataclass(slots=True)
class RenderPass:
    """A render graph pass."""

    name: str
    enabled: bool = True
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    after: tuple[str, ...] = ()
    before: tuple[str, ...] = ()
    execute: Optional[Callable[[dict], None]] = None

    def prepare(self, frame: dict) -> None:
        return None

    def run(self, frame: dict) -> None:
        if self.execute is not None:
            self.execute(frame)


@dataclass(slots=True)
class RenderGraphReport:
    is_valid: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def raise_for_errors(self) -> None:
        if not self.is_valid or self.errors:
            msg = "Render graph validation failed:\n" + "\n".join(f"  - {e}" for e in self.errors)
            raise RenderGraphError(msg)


class RenderGraphError(Exception):
    pass


class RenderGraph:
    """Coordinates pass execution order and validation."""

    def __init__(self) -> None:
        self._passes: list[RenderPass] = []
        self._pass_map: dict[str, RenderPass] = {}
        self._external_inputs: set[str] = set()
        self._compiled: Optional[list[RenderPass]] = None

    def add_pass(self, render_pass: RenderPass) -> RenderPass:
        if render_pass.name in self._pass_map:
            raise ValueError(f"Render pass '{render_pass.name}' already registered.")
        self._passes.append(render_pass)
        self._pass_map[render_pass.name] = render_pass
        self._compiled = None
        return render_pass

    def remove_pass(self, name: str) -> bool:
        render_pass = self._pass_map.pop(name, None)
        if render_pass is None:
            return False
        self._passes.remove(render_pass)
        self._compiled = None
        return True

    def get_pass(self, name: str) -> Optional[RenderPass]:
        return self._pass_map.get(name)

    def set_pass_enabled(self, name: str, enabled: bool) -> None:
        p = self._pass_map.get(name)
        if p is not None:
            p.enabled = enabled

    def declare_external_input(self, *names: str) -> None:
        self._external_inputs.update(names)

    def validate(self) -> RenderGraphReport:
        report = RenderGraphReport()
        for p in self._passes:
            for ref in p.after + p.before:
                if ref not in self._pass_map:
                    report.errors.append(
                        f"Pass '{p.name}' references unknown pass '{ref}'."
                    )
        producers: dict[str, str] = {}
        for p in self._passes:
            for out in p.outputs:
                if out in producers:
                    report.errors.append(
                        f"Resource '{out}' produced by both '{producers[out]}' and '{p.name}'."
                    )
                else:
                    producers[out] = p.name
        try:
            self._topological_order()
        except RenderGraphError as exc:
            report.errors.append(str(exc))
        if not report.errors:
            available = set(self._external_inputs)
            for p in self._compiled or []:
                for name in p.inputs:
                    if name not in available:
                        report.errors.append(
                            f"Pass '{p.name}' requires resource '{name}' which no earlier pass produces."
                        )
                available.update(p.outputs)
        report.is_valid = len(report.errors) == 0
        return report

    def compile(self) -> list[RenderPass]:
        report = self.validate()
        report.raise_for_errors()
        return list(self._compiled or [])

    def _topological_order(self) -> list[RenderPass]:
        if self._compiled is not None:
            return self._compiled
        index = {p.name: i for i, p in enumerate(self._passes)}
        successors = {p.name: set() for p in self._passes}
        indegree = {p.name: 0 for p in self._passes}

        def add_edge(before: str, after: str) -> None:
            if after not in successors[before]:
                successors[before].add(after)
                indegree[after] += 1

        for p in self._passes:
            for ref in p.after:
                if ref in self._pass_map:
                    add_edge(ref, p.name)
            for ref in p.before:
                if ref in self._pass_map:
                    add_edge(p.name, ref)

        ready = sorted((n for n, d in indegree.items() if d == 0), key=lambda n: index[n])
        ordered: list[RenderPass] = []
        while ready:
            name = ready.pop(0)
            ordered.append(self._pass_map[name])
            for succ in sorted(successors[name], key=lambda n: index[n]):
                indegree[succ] -= 1
                if indegree[succ] == 0:
                    ready.append(succ)
            ready.sort(key=lambda n: index[n])

        if len(ordered) != len(self._passes):
            remaining = [n for n, d in indegree.items() if d > 0]
            raise RenderGraphError("Render graph cycle involving: " + ", ".join(sorted(remaining)))
        self._compiled = ordered
        return ordered

    def execute(self, frame: dict) -> None:
        for p in self.compile():
            if p.enabled:
                p.prepare(frame)
                p.run(frame)

    def destroy(self) -> None:
        self._passes.clear()
        self._pass_map.clear()
        self._compiled = None


__all__ = ["RenderPass", "RenderGraph", "RenderGraphError", "RenderGraphReport"]
