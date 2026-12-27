"""Shader system tests (Core/Module/Project namespaces, includes, generated)."""

import tempfile
import os

import engine


def _mount_scope(mgr, prefix, files):
    for rel, content in files.items():
        p = os.path.join(prefix, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(content)
    mgr.mount_directory(prefix, prefix)


def test_core_shader_compile():
    g = engine.Graphics(headless=True)
    g.start()
    compiler = engine.ShaderCompiler(g.device, g.resources.vfs)
    src = engine.ShaderSource(
        identity=engine.ResourceKey("core", "shaders/test.vert"),
        stage=engine.ShaderStage.VERTEX,
        source="#version 450\nvoid main(){ gl_Position = vec4(0.0); }",
    )
    handle = compiler.compile_stage(src)
    assert handle.index >= 0
    g.device.destroy_shader(handle)
    g.shutdown()


def test_generated_shader():
    g = engine.Graphics(headless=True)
    g.start()
    compiler = engine.ShaderCompiler(g.device, g.resources.vfs)
    handle = compiler.compile_from_memory(
        engine.ShaderStage.FRAGMENT,
        "#version 450\nout vec4 color;\nvoid main(){ color = vec4(1.0); }",
        identity=engine.ResourceKey("generated", "shaders/gen.frag"),
    )
    assert handle.index >= 0
    g.device.destroy_shader(handle)
    g.shutdown()


def test_same_filename_different_namespaces():
    g = engine.Graphics(headless=True)
    g.start()
    compiler = engine.ShaderCompiler(g.device, g.resources.vfs)
    src_a = engine.ShaderSource(
        identity=engine.ResourceKey("core", "shaders/default.frag"),
        stage=engine.ShaderStage.FRAGMENT,
        source="#version 450\nout vec4 color;\nvoid main(){ color = vec4(1.0,0,0,1); }",
    )
    src_b = engine.ShaderSource(
        identity=engine.ResourceKey("module", "shaders/default.frag"),
        stage=engine.ShaderStage.FRAGMENT,
        source="#version 450\nout vec4 color;\nvoid main(){ color = vec4(0,1.0,0,1); }",
    )
    h_a = compiler.compile_stage(src_a)
    h_b = compiler.compile_stage(src_b)
    assert h_a.index >= 0 and h_b.index >= 0
    g.device.destroy_shader(h_a)
    g.device.destroy_shader(h_b)
    g.shutdown()


def test_relative_include():
    g = engine.Graphics(headless=True)
    g.start()
    compiler = engine.ShaderCompiler(g.device, g.resources.vfs)
    with tempfile.TemporaryDirectory() as d:
        _mount_scope(
            g.resources,
            d,
            {
                "shaders/common.glsl": "vec3 tint(vec3 c){ return c; }\n",
                "shaders/main.frag": (
                    '#version 450\n#include "common.glsl"\n'
                    "out vec4 color;\nvoid main(){ color = vec4(tint(vec3(1,0,0)),1); }\n"
                ),
            },
        )
        g.resources.mount_directory("assets", d)
        with open(os.path.join(d, "shaders", "main.frag")) as f:
            file_source = f.read()
        src = engine.ShaderSource(
            identity=engine.ResourceKey("core", "assets/shaders/main.frag"),
            stage=engine.ShaderStage.FRAGMENT,
            source=file_source,
        )
        handle = compiler.compile_stage(src)
        assert handle.index >= 0
        g.device.destroy_shader(handle)
    g.shutdown()


def test_missing_include():
    g = engine.Graphics(headless=True)
    g.start()
    compiler = engine.ShaderCompiler(g.device, g.resources.vfs)
    src = engine.ShaderSource(
        identity=engine.ResourceKey("core", "shaders/main.frag"),
        stage=engine.ShaderStage.FRAGMENT,
        source='#include "missing.glsl"\nvoid main(){}\n',
    )
    try:
        compiler.compile_stage(src)
        assert False, "expected ShaderIncludeError"
    except engine.ShaderIncludeError:
        pass
    g.shutdown()


def test_include_cycle():
    g = engine.Graphics(headless=True)
    g.start()
    compiler = engine.ShaderCompiler(g.device, g.resources.vfs)
    with tempfile.TemporaryDirectory() as d:
        _mount_scope(
            g.resources,
            d,
            {
                "shaders/a.glsl": '#include "b.glsl"\n',
                "shaders/b.glsl": '#include "a.glsl"\n',
            },
        )
        g.resources.mount_directory("assets", d)
        src = engine.ShaderSource(
            identity=engine.ResourceKey("core", "shaders/a.glsl"),
            stage=engine.ShaderStage.FRAGMENT,
            source='#include "a.glsl"\nvoid main(){}\n',
        )
        try:
            compiler.compile_stage(src)
            assert False, "expected ShaderIncludeError"
        except engine.ShaderIncludeError:
            pass
    g.shutdown()


def test_shader_compile_failure_diagnostics():
    g = engine.Graphics(headless=True)
    g.start()
    compiler = engine.ShaderCompiler(g.device, g.resources.vfs)
    src = engine.ShaderSource(
        identity=engine.ResourceKey("core", "shaders/bad.frag"),
        stage=engine.ShaderStage.FRAGMENT,
        source="#version 450\nout vec4 color;\nvoid main(){ color = vec4(1.0);\n",  # missing brace
    )
    # Fragment shader compilation happens at program link time in ModernGL.
    try:
        compiler.create_program({engine.ShaderStage.FRAGMENT: src})
        assert False, "expected GraphicsDeviceError"
    except engine.GraphicsDeviceError:
        pass
    g.shutdown()
