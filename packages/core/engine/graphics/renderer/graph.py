from __future__ import annotations

from engine.graphics.render_graph import RenderGraph, RenderPass


SEMANTIC_RESOURCES = (
    "SceneDepth",
    "HiZ",
    "SurfaceNormal",
    "SurfaceBaseColor",
    "SurfaceMaterial",
    "SurfaceEmission",
    "SurfaceObjectID",
    "SceneRadiance",
    "DirectRadiance",
    "ShadowVisibility",
    "FinalHDR",
    "FinalDisplay",
)


class RendererGraph:
    def __init__(self) -> None:
        self.graph = RenderGraph()
        self.graph.declare_external_input("View", "Scene", "Settings")

    def build(self, surface_execute, direct_execute, post_execute) -> RenderGraph:
        self.graph.add_pass(RenderPass(
            name="SurfaceData",
            enabled=True,
            inputs=("View", "Scene"),
            outputs=("SceneDepth", "SurfaceNormal", "SurfaceBaseColor", "SurfaceMaterial", "SurfaceEmission", "SurfaceObjectID"),
            execute=surface_execute,
            after=("ShadowDepth",),
        ))
        self.graph.add_pass(RenderPass(
            name="HiZBuild",
            enabled=True,
            inputs=("SceneDepth",),
            outputs=("HiZ",),
            after=("SurfaceData",),
        ))
        self.graph.add_pass(RenderPass(
            name="ShadowDepth",
            enabled=True,
            inputs=("View", "Scene"),
            outputs=("ShadowVisibility",),
        ))
        self.graph.add_pass(RenderPass(
            name="Surface",
            enabled=True,
            inputs=("View", "Scene"),
            outputs=("SceneDepth", "SurfaceNormal", "SurfaceBaseColor", "SurfaceMaterial", "SurfaceEmission", "SurfaceObjectID"),
            execute=surface_execute,
            after=("ShadowDepth",),
        ))
        self.graph.add_pass(RenderPass(
            name="DirectLighting",
            enabled=True,
            inputs=("SceneDepth", "SurfaceNormal", "SurfaceBaseColor", "SurfaceMaterial", "SurfaceEmission", "ShadowVisibility"),
            outputs=("DirectRadiance",),
            execute=direct_execute,
        ))
        self.graph.add_pass(RenderPass(
            name="ToneMapFXAA",
            enabled=True,
            inputs=("DirectRadiance", "Settings"),
            outputs=("FinalHDR", "FinalDisplay"),
            execute=post_execute,
        ))
        return self.graph
