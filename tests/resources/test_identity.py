"""Tests for resource identity and virtual path normalization."""

from engine.resources.identity import ResourceKey, normalize_virtual_path


def test_normalize_separators():
    assert normalize_virtual_path("assets\\textures\\foo.png") == "assets/textures/foo.png"


def test_normalize_strips_and_collapses():
    assert normalize_virtual_path("/foo//bar/./baz/") == "foo/bar/baz"


def test_normalize_rejects_escape():
    try:
        normalize_virtual_path("assets/../secret.txt")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_normalize_rejects_empty():
    try:
        normalize_virtual_path("")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_key_immutable_hashable():
    k1 = ResourceKey("mesh", "assets/cube.mesh")
    k2 = ResourceKey("mesh", "assets/cube.mesh")
    assert k1 == k2
    assert hash(k1) == hash(k2)
    assert str(k1) == "mesh:assets/cube.mesh"


def test_key_type_separation():
    k_mesh = ResourceKey("mesh", "assets/cube.mesh")
    k_tex = ResourceKey("texture", "assets/cube.mesh")
    assert k_mesh != k_tex


def test_key_invalid_type():
    try:
        ResourceKey("bad type!", "x.mesh")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_key_path_escape_rejected():
    try:
        ResourceKey("mesh", "assets/../x.mesh")
        assert False, "expected ValueError"
    except ValueError:
        pass
