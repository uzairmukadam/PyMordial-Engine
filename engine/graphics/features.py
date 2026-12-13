"""RenderFeature extension contract (NC-3).

A RenderFeature contributes passes to a RenderGraph using only public Graphics
APIs. It owns its shaders/resources and releases them on destroy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

from engine.graphics.render_graph import RenderGraph, RenderGraphReport, RenderPass


@dataclass(slots=True)
class RenderFeature:
    """Base class for a renderer extension contributed by a Module/Project."""

    name: str = "RenderFeature"
    after: tuple[str, ...] = ()
    before: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()

    def create_passes(self, frame_context: dict) -> Iterable[RenderPass]:
        """Build and return the passes owned by this feature."""
        return ()

    def initialize(self, frame_context: dict) -> None:
        """Called once during setup/configuration."""
        return None

    def destroy(self) -> None:
        """Release resources owned by this feature."""
        return None


class RenderFeatureRegistry:
    """Collects render features and applies their ordering constraints."""

    __slots__ = ("_features",)

    def __init__(self) -> None:
        self._features: list[RenderFeature] = []

    def __len__(self) -> int:
        return len(self._features)

    @property
    def features(self) -> tuple[RenderFeature, ...]:
        return tuple(self._features)

    def register(self, feature: RenderFeature) -> RenderFeature:
        if any(f.name == feature.name for f in self._features):
            raise ValueError(f"Render feature '{feature.name}' is already registered.")
        self._features.append(feature)
        return feature

    def unregister(self, feature: RenderFeature) -> bool:
        if feature in self._features:
            self._features.remove(feature)
            return True
        return False

    def apply_to(
        self,
        graph: RenderGraph,
        frame_context: dict,
        capabilities: Optional[dict] = None,
    ) -> RenderGraphReport:
        report = RenderGraphReport()
        capabilities = capabilities or {}
        for feature in self._features:
            for capability in feature.requires:
                if capability not in capabilities:
                    report.errors.append(
                        f"Render feature '{feature.name}' requires capability '{capability}'."
                    )
            if report.errors:
                continue
            feature.initialize(frame_context)
            for render_pass in feature.create_passes(frame_context):
                if graph.get_pass(render_pass.name) is not None:
                    report.errors.append(
                        f"Render feature '{feature.name}' produced duplicate pass '{render_pass.name}'."
                    )
                    continue
                render_pass.after = tuple(render_pass.after) + tuple(feature.after)
                render_pass.before = tuple(render_pass.before) + tuple(feature.before)
                graph.add_pass(render_pass)
        if not report.errors:
            graph_report = graph.validate()
            report.errors.extend(graph_report.errors)
            report.warnings.extend(graph_report.warnings)
        report.is_valid = len(report.errors) == 0
        return report

    def destroy_all(self) -> None:
        for feature in reversed(self._features):
            try:
                feature.destroy()
            except Exception:
                pass
        self._features.clear()


__all__ = ["RenderFeature", "RenderFeatureRegistry"]
