"""Graphics device and handle tests (headless OpenGL backend)."""

import engine


def test_device_capabilities():
    g = engine.Graphics(width=1280, height=720, headless=True)
    caps = g.capabilities
    assert caps.backend == "OpenGL"
    assert caps.compute is True
    assert caps.instancing is True
    assert caps.headless is True
    assert caps.max_texture_size > 0
    g.shutdown()


def test_buffer_create_update_destroy():
    g = engine.Graphics(headless=True)
    g.start()
    h = g.device.create_buffer(
        engine.BufferType.VERTEX, engine.BufferUsage.STATIC, 1024, data=b"\x00" * 1024
    )
    assert h.index >= 0
    g.device.update_buffer(h, b"\x01" * 16, offset=0)
    g.device.destroy_buffer(h)
    g.shutdown()


def test_texture_create_update_destroy():
    g = engine.Graphics(headless=True)
    g.start()
    h = g.device.create_texture(
        engine.TextureFormat.RGBA8_UNORM, 4, 4, data=b"\x00" * (4 * 4 * 4)
    )
    assert h.index >= 0
    g.device.update_texture(h, b"\xff" * (4 * 4 * 4), 4, 4)
    g.device.destroy_texture(h)
    g.shutdown()


def test_render_target_create_resize_destroy():
    g = engine.Graphics(headless=True)
    g.start()
    h = g.device.create_render_target(256, 256, engine.TextureFormat.RGBA8_UNORM)
    assert h.index >= 0
    g.device.resize_render_target(h, 512, 512)
    g.device.destroy_render_target(h)
    g.shutdown()


def test_render_target_depth_and_color_attachment_handles():
    g = engine.Graphics(headless=True)
    g.start()
    h = g.device.create_render_target(
        64,
        64,
        engine.TextureFormat.RGBA8_UNORM,
        engine.TextureFormat.DEPTH32_FLOAT,
    )
    assert h.color_texture is not None
    assert h.depth_texture is not None
    g.device.bind_texture(h.depth_texture, unit=0)
    g.device.destroy_render_target(h)
    g.shutdown()


def test_shader_compile_and_program():
    g = engine.Graphics(headless=True)
    g.start()
    vs = g.device.create_shader(
        engine.ShaderStage.VERTEX,
        "#version 450\nvoid main(){ gl_Position = vec4(0.0); }",
    )
    fs = g.device.create_shader(
        engine.ShaderStage.FRAGMENT,
        "#version 450\nout vec4 color;\nvoid main(){ color = vec4(1.0); }",
    )
    prog = g.device.create_program({engine.ShaderStage.VERTEX: vs, engine.ShaderStage.FRAGMENT: fs})
    assert prog.index >= 0
    g.device.destroy_shader(vs)
    g.device.destroy_shader(fs)
    g.device.destroy_shader(prog)
    g.shutdown()


def test_stale_handle_rejected():
    g = engine.Graphics(headless=True)
    g.start()
    h = g.device.create_buffer(engine.BufferType.VERTEX, engine.BufferUsage.STATIC, 16)
    g.device.destroy_buffer(h)
    try:
        g.device.update_buffer(h, b"\x00" * 16)
        assert False, "expected GraphicsDeviceError"
    except engine.GraphicsDeviceError:
        pass
    g.shutdown()


def test_readback():
    g = engine.Graphics(headless=True)
    g.start()
    g.clear(color=(1.0, 0.0, 0.0, 1.0))
    data = g.readback(width=2, height=2)
    assert len(data) == 2 * 2 * 4
    g.shutdown()


def test_compute_shader():
    g = engine.Graphics(headless=True)
    g.start()
    cs = g.create_compute_shader(
        "#version 430\nlayout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\nvoid main(){}"
    )
    assert cs.index >= 0
    g.dispatch(cs, 1, 1, 1)
    g.device.destroy_shader(cs)
    g.shutdown()
