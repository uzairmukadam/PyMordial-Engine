from engine.shared.config import CVar, ConfigRegistry


def test_register_get_set():
    reg = ConfigRegistry()
    cvar = CVar("test.count", 5, description="a counter")
    reg.register(cvar)
    assert reg.get("test.count").value == 5
    assert reg.get_value("test.count") == 5
    assert reg.set_value("test.count", 10) is True
    assert reg.get_value("test.count") == 10


def test_type_validation():
    reg = ConfigRegistry()
    cvar = CVar("test.count", 5)
    reg.register(cvar)
    assert reg.set_value("test.count", "not-a-number") is False
    assert reg.get_value("test.count") == 5


def test_numeric_bounds():
    reg = ConfigRegistry()
    cvar = CVar("test.level", 1, min=0, max=10)
    reg.register(cvar)
    assert reg.set_value("test.level", -5) is True
    assert reg.get_value("test.level") == 0
    assert reg.set_value("test.level", 100) is True
    assert reg.get_value("test.level") == 10


def test_bool_parsing():
    reg = ConfigRegistry()
    cvar = CVar("test.flag", False)
    reg.register(cvar)
    assert reg.set_value("test.flag", "true") is True
    assert reg.get_value("test.flag") is True
    assert reg.set_value("test.flag", "no") is True
    assert reg.get_value("test.flag") is False


def test_callback_invocation():
    reg = ConfigRegistry()
    cvar = CVar("test.count", 0)
    reg.register(cvar)
    changes = []
    token = cvar.add_callback(lambda old, new: changes.append((old, new)))
    cvar.set(3)
    cvar.set(7)
    assert changes == [(0, 3), (3, 7)]


def test_callback_removal():
    reg = ConfigRegistry()
    cvar = CVar("test.count", 0)
    reg.register(cvar)
    changes = []
    cb = lambda old, new: changes.append((old, new))
    token = cvar.add_callback(cb)
    cvar.set(1)
    assert changes == [(0, 1)]
    token.remove()
    cvar.set(2)
    assert changes == [(0, 1)]


def test_unrelated_callbacks_unaffected():
    reg = ConfigRegistry()
    a = CVar("test.a", 0)
    b = CVar("test.b", 0)
    reg.register(a)
    reg.register(b)
    changes_a = []
    changes_b = []
    a.add_callback(lambda old, new: changes_a.append((old, new)))
    b.add_callback(lambda old, new: changes_b.append((old, new)))
    a.set(5)
    assert changes_a == [(0, 5)]
    assert changes_b == []


def test_get_value_fallback():
    reg = ConfigRegistry()
    assert reg.get_value("missing", fallback=42) == 42
    assert reg.set_value("missing", 1) is False


def test_name_lowercased():
    reg = ConfigRegistry()
    cvar = CVar("Test.Name", 1)
    reg.register(cvar)
    assert reg.get("test.name") is cvar


def test_reset():
    reg = ConfigRegistry()
    cvar = CVar("test.count", 5)
    reg.register(cvar)
    cvar.set(99)
    cvar.reset()
    assert cvar.value == 5
