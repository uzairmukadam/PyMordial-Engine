"""Tests for the shared event system."""

from engine.shared.events import (
    Event,
    EventBus,
    get_event_bus,
    publish_event,
    subscribe_event,
    unsubscribe_event,
)


def _make_event_cls():
    class MyEvent(Event):
        def __init__(self, value=0):
            super().__init__()
            self.value = value

    return MyEvent


def test_subscribe_publish_unsubscribe():
    bus = EventBus()
    received = []
    MyEvent = _make_event_cls()

    def handler(event):
        received.append(event.value)

    bus.subscribe(MyEvent, handler)
    bus.publish(MyEvent(value=1))
    assert received == [1]

    bus.unsubscribe(MyEvent, handler)
    bus.publish(MyEvent(value=2))
    assert received == [1]


def test_queued_event_flush():
    bus = EventBus()
    received = []
    MyEvent = _make_event_cls()

    bus.subscribe(MyEvent, lambda e: received.append(e.value))
    bus.queue(MyEvent(value=1))
    bus.queue(MyEvent(value=2))
    assert received == []
    assert bus.flush() == 2
    assert received == [1, 2]


def test_deterministic_priority_order():
    bus = EventBus()
    order = []
    MyEvent = _make_event_cls()

    bus.subscribe(MyEvent, lambda e: order.append("low"), priority=0)
    bus.subscribe(MyEvent, lambda e: order.append("high"), priority=10)
    bus.subscribe(MyEvent, lambda e: order.append("mid"), priority=5)
    bus.publish(MyEvent())
    assert order == ["high", "mid", "low"]


def test_stop_propagation():
    bus = EventBus()
    calls = []
    MyEvent = _make_event_cls()

    bus.subscribe(MyEvent, lambda e: (calls.append("first"), e.stop_propagation()), priority=10)
    bus.subscribe(MyEvent, lambda e: calls.append("second"), priority=0)
    bus.publish(MyEvent())
    assert calls == ["first"]


def test_no_subscription_leak_after_removal():
    bus = EventBus()
    received = []
    MyEvent = _make_event_cls()

    h = lambda e: received.append(e)
    bus.subscribe(MyEvent, h)
    bus.unsubscribe(MyEvent, h)
    bus.publish(MyEvent())
    assert received == []


def test_convenience_functions():
    calls = []
    MyEvent = _make_event_cls()

    subscribe_event(MyEvent, lambda e: calls.append(e.value))
    publish_event(MyEvent(value=7))
    assert calls == [7]
    assert unsubscribe_event(MyEvent, lambda e: None) is False


def test_default_bus_is_shared():
    assert get_event_bus() is get_event_bus()


def test_event_defaults():
    e = Event()
    assert e.handled is False
    e.stop_propagation()
    assert e.handled is True
