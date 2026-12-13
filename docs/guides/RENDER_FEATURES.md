# Render Features (NC-3)

`RenderFeature` is the Graphics extension API. A feature contributes passes to
a `RenderGraph` using only public Graphics APIs. It owns its shaders/resources
and releases them on `destroy`.

## RenderFeature contract

```python
from engine.graphics.features import RenderFeature
from engine.graphics.render_graph import RenderPass

class MyFeature(RenderFeature):
    name = "my_feature"
    after = ("gbuffer",)
    before = ("postprocess",)
    requires = ("compute",)

    def initialize(self, frame_context):
        # Called once during setup. Create shaders, buffers, etc.
        pass

    def create_passes(self, frame_context):
        # Return the passes owned by this feature.
        return [
            RenderPass(
                name="my_pass",
                inputs=(),
                outputs=(),
                after=self.after,
                before=self.before,
                execute=lambda frame: ...,
            )
        ]

    def destroy(self):
        # Release resources owned by this feature.
        pass
```

- `name`: unique feature identifier.
- `after`/`before`: ordering constraints applied to all passes contributed by
  this feature.
- `requires`: capabilities the feature needs (e.g. `"compute"`). If missing,
  registration is rejected.
- `initialize(frame_context)`: one-time setup.
- `create_passes(frame_context)`: build and return passes.
- `destroy()`: release owned resources.

## RenderFeatureRegistry

```python
from engine.graphics.features import RenderFeatureRegistry

registry = RenderFeatureRegistry()
registry.register(MyFeature())
report = registry.apply_to(graph, frame_context, capabilities={"compute": True})
assert report.is_valid, report.errors
```

`apply_to` validates capability requirements, initializes features, adds their
passes to the graph, and validates the graph. `destroy_all()` destroys all
features in reverse registration order.

## Toy feature without editing renderer internals

```python
class ToyFeature(RenderFeature):
    name = "toy"
    def create_passes(self, frame_context):
        return [RenderPass(name="toy_pass", inputs=(), outputs=(),
                           execute=lambda f: print("toy pass ran"))]

registry.register(ToyFeature())
```

No changes to `renderer3d.py`, `renderer2d.py`, or the OpenGL backend are
required.

## What a feature must not do

- Import ModernGL/OpenGL directly (use the public Graphics API).
- Mutate live ECS from workers.
- Depend on private renderer internals.
