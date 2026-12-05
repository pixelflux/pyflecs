"""
Tests Flecs 4.2 systems, pipeline phases, observers, custom events,
and Python exception propagation across C callbacks.
"""
import numpy as np
import pytest
import flecs


def test_system_and_progress():
    world = flecs.World()
    pos = world.component("Position", "float32", 2)
    vel = world.component("Velocity", "float32", 2)

    e1 = world.entity().set(pos, np.array([0.0, 0.0], dtype="float32")).set(
        vel, np.array([1.0, 2.0], dtype="float32")
    )
    e2 = world.entity().set(pos, np.array([10.0, 10.0], dtype="float32")).set(
        vel, np.array([-1.0, 0.5], dtype="float32")
    )

    def move(it: flecs.Iter):
        p = it["Position"]
        v = it["Velocity"]
        p += v * it.delta_time

    sys = world.system_builder(pos, vel, name="Move").run(move)
    assert sys.is_alive
    assert sys.name == "Move"

    assert world.tick == 0
    world.progress(0.5)
    assert world.tick == 1
    np.testing.assert_allclose(e1.get(pos), [0.5, 1.0])
    np.testing.assert_allclose(e2.get(pos), [9.5, 10.25])

    world.progress(2.0)
    assert world.tick == 2
    np.testing.assert_allclose(e1.get(pos), [2.5, 5.0])
    np.testing.assert_allclose(e2.get(pos), [7.5, 11.25])

    # Run a single system directly
    world.run_system(sys, 1.0)
    np.testing.assert_allclose(e1.get(pos), [3.5, 7.0])


def test_pipeline_phase_ordering():
    world = flecs.World()
    tag = world.tag("Item")
    world.entity().add(tag)

    order = []

    world.system_builder(tag, name="Store", phase=world.on_store).run(
        lambda it: order.append("on_store")
    )
    world.system_builder(tag, name="Load", phase=world.on_load).run(
        lambda it: order.append("on_load")
    )
    world.system_builder(tag, name="Post", phase=world.post_update).run(
        lambda it: order.append("post_update")
    )
    world.system_builder(tag, name="Pre", phase=world.pre_update).run(
        lambda it: order.append("pre_update")
    )
    world.system_builder(tag, name="Update", phase=world.on_update).run(
        lambda it: order.append("on_update")
    )

    world.progress(0.016)
    assert order == ["on_load", "pre_update", "on_update", "post_update", "on_store"]


def test_system_rate_and_interval():
    world = flecs.World()
    tag = world.tag("Tickable")
    world.entity().add(tag)

    rate_hits = [0]
    world.system_builder(tag, name="EveryThird").rate(3).run(
        lambda it: rate_hits.__setitem__(0, rate_hits[0] + 1)
    )

    for _ in range(9):
        world.progress(0.1)
    assert rate_hits[0] == 3

    interval_hits = [0]
    world.system_builder(tag, name="EveryHalfSec").interval(0.5).run(
        lambda it: interval_hits.__setitem__(0, interval_hits[0] + 1)
    )
    for _ in range(10):
        world.progress(0.1)
    assert interval_hits[0] == 2


def test_world_quit_and_info():
    world = flecs.World()
    assert not world.should_quit
    assert world.progress(0.1) is True

    world.quit()
    assert world.should_quit
    assert world.progress(0.1) is False

    info = world.info()
    assert info["frame_count_total"] >= 1
    assert info["table_count"] >= 1


def test_observers_add_set_remove_monitor():
    world = flecs.World()
    pos = world.component("Position", "float32", 2)
    vel = world.component("Velocity", "float32", 2)

    events_log = []

    world.observer_builder(pos, name="OnPosAdd").event(world.on_add).run(
        lambda it: events_log.append(("add", it.entity_ids.tolist()))
    )
    world.observer_builder(pos, name="OnPosSet").event(world.on_set).run(
        lambda it: events_log.append(("set", it.entity_ids.tolist(), it["Position"].copy()))
    )
    world.observer_builder(pos, name="OnPosRemove").event(world.on_remove).run(
        lambda it: events_log.append(("remove", it.entity_ids.tolist()))
    )

    monitor_log = []
    world.observer_builder(pos, vel, name="MovableMonitor").event(world.monitor).run(
        lambda it: monitor_log.append((it.event.name, it.entity_ids.tolist()))
    )

    e = world.entity("Agent")
    e.set(pos, np.array([1.0, 2.0], dtype="float32"))
    e.set(vel, np.array([3.0, 4.0], dtype="float32"))
    e.remove(pos)

    event_types = [ev[0] for ev in events_log]
    assert "add" in event_types
    assert "set" in event_types
    assert "remove" in event_types

    set_events = [ev for ev in events_log if ev[0] == "set"]
    np.testing.assert_array_equal(set_events[0][2][0], [1.0, 2.0])

    # Monitor fires OnAdd when entity matches all terms, OnRemove when it stops matching
    assert len(monitor_log) == 2
    assert monitor_log[0][0] == "OnAdd"
    assert monitor_log[1][0] == "OnRemove"


def test_observer_yield_existing_and_custom_event():
    world = flecs.World()
    pos = world.component("Position", "float32", 2)

    e1 = world.entity().set(pos, np.array([1, 2], dtype="float32"))
    e2 = world.entity().set(pos, np.array([3, 4], dtype="float32"))

    seen = []
    world.observer_builder(pos).event(world.on_add).yield_existing(True).run(
        lambda it: seen.extend(it.entity_ids.tolist())
    )
    assert set(seen) == {int(e1), int(e2)}

    # Custom event
    clicked = world.entity("Clicked")
    custom_seen = []
    world.observer_builder(pos).event(clicked).run(
        lambda it: custom_seen.extend(it.entity_ids.tolist())
    )
    world.emit(clicked, e1, pos)
    assert custom_seen == [int(e1)]


def test_callback_exception_propagation():
    world = flecs.World()
    tag = world.tag("Boom")
    world.entity().add(tag)

    def bad_system(it):
        raise ValueError("system failure")

    world.system_builder(tag).run(bad_system)
    with pytest.raises(ValueError, match="system failure"):
        world.progress(0.1)

    world2 = flecs.World()
    tag2 = world2.tag("Boom2")

    def bad_observer(it):
        raise KeyError("observer failure")

    world2.observer_builder(tag2).event(world2.on_add).run(bad_observer)
    with pytest.raises(KeyError, match="observer failure"):
        world2.entity().add(tag2)
