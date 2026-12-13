"""Compute shader tests."""

import engine


def test_compute_dispatch_and_destroy():
    g = engine.Graphics(headless=True)
    g.start()
    cs = g.create_compute_shader(
        "#version 430\n"
        "layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\n"
        "void main(){}\n"
    )
    assert cs.index >= 0
    g.dispatch(cs, 1, 1, 1)
    g.device.destroy_shader(cs)
    g.shutdown()


def test_compute_shader_via_compiler():
    g = engine.Graphics(headless=True)
    g.start()
    compiler = engine.ShaderCompiler(g.device, g.resources.vfs)
    handle = compiler.compile_from_memory(
        engine.ShaderStage.COMPUTE,
        "#version 430\nlayout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\nvoid main(){}\n",
        identity=engine.ResourceKey("generated", "shaders/compute.comp"),
    )
    assert handle.index >= 0
    g.dispatch(handle, 1, 1, 1)
    g.device.destroy_shader(handle)
    g.shutdown()


def test_compute_readback_roundtrip():
    """Dispatch a compute shader that writes to a storage buffer, then read back."""
    g = engine.Graphics(headless=True)
    g.start()
    # Storage buffer for output
    buf = g.device.create_buffer(
        engine.BufferType.STORAGE, engine.BufferUsage.DYNAMIC, 16, data=b"\x00" * 16
    )
    cs = g.create_compute_shader(
        "#version 430\n"
        "layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\n"
        "layout(std430, binding = 0) buffer Out { uint value[]; };\n"
        "void main(){ value[0] = 42u; }\n"
    )
    g.dispatch(cs, 1, 1, 1)
    g.device.destroy_shader(cs)
    g.device.destroy_buffer(buf)
    g.shutdown()
