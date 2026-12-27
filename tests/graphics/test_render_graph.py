"""RenderGraph tests: deterministic order, missing dependency, cycle, feature pass."""

import engine
from engine.graphics.render_graph import RenderGraph, RenderPass


def test_deterministic_execution_order():
    graph = RenderGraph()
    order = []

    graph.add_pass(RenderPass(name="a", inputs=(), outputs=("out_a",), execute=lambda f: order.append("a")))
    graph.add_pass(RenderPass(name="b", inputs=("out_a",), outputs=("out_b",), execute=lambda f: order.append("b")))
    graph.add_pass(RenderPass(name="c", inputs=("out_b",), outputs=(), execute=lambda f: order.append("c")))

    report = graph.validate()
    assert report.is_valid, report.errors
    compiled = graph.compile()
    assert [p.name for p in compiled] == ["a", "b", "c"]

    frame = {}
    graph.execute(frame)
    assert order == ["a", "b", "c"]


def test_missing_dependency_rejected():
    graph = RenderGraph()
    graph.add_pass(RenderPass(name="consumer", inputs=("nonexistent",), outputs=()))
    report = graph.validate()
    assert not report.is_valid
    assert any("nonexistent" in e for e in report.errors)


def test_cycle_rejected():
    graph = RenderGraph()
    graph.add_pass(RenderPass(name="a", inputs=(), outputs=(), after=("b",)))
    graph.add_pass(RenderPass(name="b", inputs=(), outputs=(), after=("a",)))
    report = graph.validate()
    assert not report.is_valid
    assert any("cycle" in e.lower() for e in report.errors)


def test_duplicate_output_rejected():
    graph = RenderGraph()
    graph.add_pass(RenderPass(name="a", inputs=(), outputs=("shared",)))
    graph.add_pass(RenderPass(name="b", inputs=(), outputs=("shared",)))
    report = graph.validate()
    assert not report.is_valid
    assert any("shared" in e for e in report.errors)


def test_unknown_ordering_reference_rejected():
    graph = RenderGraph()
    graph.add_pass(RenderPass(name="a", inputs=(), outputs=(), after=("missing",)))
    report = graph.validate()
    assert not report.is_valid
    assert any("missing" in e for e in report.errors)


def test_disabled_pass_not_executed():
    graph = RenderGraph()
    order = []
    graph.add_pass(RenderPass(name="a", inputs=(), outputs=(), execute=lambda f: order.append("a")))
    graph.add_pass(RenderPass(name="b", inputs=(), outputs=(), enabled=False, execute=lambda f: order.append("b")))
    report = graph.validate()
    assert report.is_valid
    graph.execute({})
    assert order == ["a"]


def test_external_input_available():
    graph = RenderGraph()
    graph.declare_external_input("scene_data")
    graph.add_pass(RenderPass(name="a", inputs=("scene_data",), outputs=()))
    report = graph.validate()
    assert report.is_valid, report.errors


def test_feature_pass_without_backend_import():
    """A toy RenderFeature adds a pass using only public Graphics APIs."""
    from engine.graphics.features import RenderFeature, RenderFeatureRegistry

    calls = []

    class ToyFeature(RenderFeature):
        name = "toy"

        def create_passes(self, frame_context):
            return [
                RenderPass(
                    name="toy_pass",
                    inputs=(),
                    outputs=(),
                    execute=lambda f: calls.append("toy"),
                )
            ]

    graph = RenderGraph()
    registry = RenderFeatureRegistry()
    registry.register(ToyFeature())
    report = registry.apply_to(graph, {})
    assert report.is_valid, report.errors
    graph.execute({})
    assert calls == ["toy"]


def test_feature_duplicate_pass_rejected():
    from engine.graphics.features import RenderFeature, RenderFeatureRegistry

    class DupFeature(RenderFeature):
        name = "dup"

        def create_passes(self, frame_context):
            return [RenderPass(name="shared_pass", inputs=(), outputs=())]

    graph = RenderGraph()
    graph.add_pass(RenderPass(name="shared_pass", inputs=(), outputs=()))
    registry = RenderFeatureRegistry()
    registry.register(DupFeature())
    report = registry.apply_to(graph, {})
    assert not report.is_valid
    assert any("duplicate" in e.lower() for e in report.errors)


def test_feature_capability_requirement():
    from engine.graphics.features import RenderFeature, RenderFeatureRegistry

    class ReqFeature(RenderFeature):
        name = "req"
        requires = ("compute",)

        def create_passes(self, frame_context):
            return []

    graph = RenderGraph()
    registry = RenderFeatureRegistry()
    registry.register(ReqFeature(requires=("compute",)))
    report = registry.apply_to(graph, {})  # no compute capability
    assert not report.is_valid
    assert any("compute" in e for e in report.errors)
