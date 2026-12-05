"""
Tests entity operations, traits, scopes, deferred/staged mutations,
vectorized bulk ID operations, JSON serialization, and GC safety.
"""
import gc
import json
import numpy as np
import pytest
import flecs


def test_entity_lifecycle_and_helpers():
    world = flecs.World()
    pos = world.component("Position", "float32", 3)

    e = world.entity("Hero")
    assert e.is_valid
    assert e.is_alive
    assert e.get(pos) is None

    # ensure() allocates and returns zero-copy view
    view = e.ensure(pos)
    assert view is not None
    view[:] = [7.0, 8.0, 9.0]
    e.modified(pos)
    np.testing.assert_array_equal(e.get(pos), [7.0, 8.0, 9.0])

    # set_name
    e.set_name("SuperHero")
    assert e.name == "SuperHero"
    assert world.lookup("SuperHero") == e

    # clone with copy_value=True
    e_copy = e.clone(copy_value=True)
    assert e_copy != e
    assert e_copy.has(pos)
    np.testing.assert_array_equal(e_copy.get(pos), [7.0, 8.0, 9.0])
    # Mutating clone doesn't mutate original
    e_copy.get(pos)[:] = [1.0, 1.0, 1.0]
    np.testing.assert_array_equal(e.get(pos), [7.0, 8.0, 9.0])

    # clear removes all components/tags
    e.clear()
    assert e.is_alive
    assert not e.has(pos)


def test_pairs_get_pair_and_target():
    world = flecs.World()
    pos = world.component("Position", "float32", 2)
    local = world.tag("Local")
    likes = world.tag("Likes")
    alice = world.entity("Alice")
    bob = world.entity("Bob")

    bob.set_pair(pos, local, np.array([3.0, 4.0], dtype="float32"))
    np.testing.assert_array_equal(bob.get_pair(pos, local), [3.0, 4.0])
    assert bob.get_pair(pos, alice) is None

    bob.add_pair(likes, alice)
    assert bob.target(likes) == alice


def test_enable_disable_and_toggleable_components():
    world = flecs.World()
    pos = world.component("Position", "float32", 2)
    pos.add(world.can_toggle)

    e = world.entity().set(pos, np.array([1.0, 2.0], dtype="float32"))
    assert e.enabled
    assert e.is_enabled(pos)

    q = world.query_builder(pos).build()
    assert q.entity_count() == 1

    # Disable component only (entity stays alive & enabled)
    e.disable(pos)
    assert not e.is_enabled(pos)
    assert q.entity_count() == 0

    e.enable(pos)
    assert e.is_enabled(pos)
    assert q.entity_count() == 1

    # Disable whole entity
    e.disable()
    assert not e.enabled
    assert q.entity_count() == 0
    e.enable()
    assert e.enabled
    assert q.entity_count() == 1


def test_relationship_traits_exclusive_and_on_delete_target():
    world = flecs.World()

    # Exclusive relationship: only one target at a time
    state = world.tag("State").add(world.exclusive)
    idle = world.tag("Idle")
    running = world.tag("Running")

    e = world.entity()
    e.add_pair(state, idle)
    assert e.has_pair(state, idle)
    e.add_pair(state, running)
    assert e.has_pair(state, running)
    assert not e.has_pair(state, idle)

    # OnDeleteTarget -> Delete
    owned_by = world.tag("OwnedBy").add_pair(world.on_delete_target, world.delete_action)
    owner = world.entity("Owner")
    item = world.entity("Item").add_pair(owned_by, owner)
    assert item.is_alive
    owner.destruct()
    assert not item.is_alive


def test_scopes_and_children_iteration():
    world = flecs.World()
    parent = world.entity("Parent")

    with world.scope(parent):
        c1 = world.entity("Child1")
        c2 = world.entity("Child2")

    assert c1.parent == parent
    assert c2.parent == parent
    assert c1.path == "Parent.Child1"

    child_ids = []
    for it in world.children(parent):
        child_ids.extend(it.entity_ids.tolist())
    assert set(child_ids) == {int(c1), int(c2)}


def test_defer_context_manager():
    world = flecs.World()
    pos = world.component("Position", "float32", 2)
    dead = world.tag("Dead")

    entities = [
        world.entity().set(pos, np.array([i, 0], dtype="float32"))
        for i in range(5)
    ]

    q = world.query_builder(pos).build()

    # Safely add tags / delete entities while iterating via world.defer()
    with world.defer() as stage:
        assert world.is_readonly
        assert stage.is_stage
        for it in q:
            p = it["Position"]
            ids = it.entity_ids
            for idx in range(len(it)):
                if p[idx, 0] >= 3:
                    stage.lookup_by_id(int(ids[idx])).add(dead)

    assert not world.is_readonly
    assert world.count(dead) == 2
    assert entities[3].has(dead)
    assert entities[4].has(dead)
    assert not entities[2].has(dead)


def test_vectorized_bulk_operations_and_world_bulk_ops():
    world = flecs.World()
    world.dim(2000)

    pos = world.component("Position", "float32", 3)
    meta_dtype = np.dtype([("id", "uint32"), ("score", "float32")])
    meta = world.component("Meta", meta_dtype, 1)
    active = world.tag("Active")
    stale = world.tag("Stale")

    n = 1000
    rng = np.random.default_rng(42)
    pos_in = rng.normal(size=(n, 3)).astype("float32")
    meta_in = np.zeros((n, 1), dtype=meta_dtype)
    meta_in["id"] = np.arange(n, dtype="uint32").reshape(n, 1)
    meta_in["score"] = rng.random((n, 1)).astype("float32")

    builder = world.bulk_entity_builder(n)
    builder.add(pos, pos_in)
    builder.add(meta, meta_in)
    builder.add_tag(active)
    ids = builder.build_ids()

    assert ids.dtype == np.uint64
    assert len(ids) == n
    assert world.count(active) == n

    # bulk_get gathers arbitrary subset of entity IDs
    subset = ids[10:20]
    gathered_pos = world.bulk_get(subset, pos)
    np.testing.assert_array_equal(gathered_pos, pos_in[10:20])

    gathered_meta = world.bulk_get(subset, meta)
    np.testing.assert_array_equal(gathered_meta, meta_in[10:20])

    # bulk_set updates arbitrary subset in C++
    new_pos = np.full((10, 3), 99.0, dtype="float32")
    world.bulk_set(subset, pos, new_pos)
    np.testing.assert_array_equal(world.bulk_get(subset, pos), new_pos)

    # bulk_add / bulk_has / bulk_remove
    world.bulk_add(subset, stale)
    has_stale = world.bulk_has(ids[:30], stale)
    assert has_stale.dtype == np.bool_
    assert has_stale[:10].sum() == 0
    assert has_stale[10:20].sum() == 10
    assert has_stale[20:30].sum() == 0

    world.bulk_remove(subset[:5], stale)
    assert world.count(stale) == 5

    # world.remove_all & world.delete_with
    world.delete_with(stale)
    assert world.count(active) == n - 5

    # bulk_delete
    world.bulk_delete(ids[:10])
    assert world.count(active) == n - 15

    world.remove_all(active)
    assert world.count(active) == 0


def test_json_serialization():
    world = flecs.World()
    e = world.entity("Tracker1")
    tag = world.tag("Confirmed")
    e.add(tag)

    ent_json = e.to_json()
    parsed = json.loads(ent_json)
    assert parsed["name"] == "Tracker1"

    world_json = world.to_json()
    parsed_world = json.loads(world_json)
    assert "results" in parsed_world


def test_dtype_and_size_validation_errors():
    world = flecs.World()
    pos = world.component("Position", "float32", 3)
    e = world.entity()

    with pytest.raises(RuntimeError, match="dtype"):
        e.set(pos, np.array([1, 2, 3], dtype="float64"))

    with pytest.raises(RuntimeError, match="size"):
        e.set(pos, np.array([1, 2], dtype="float32"))


def test_query_survives_world_gc():
    world = flecs.World()
    pos = world.component("Position", "float32", 2)
    q = world.query_builder(pos).build()

    # Query holds a reference to world, so dropping the local world reference
    # keeps it safely alive until the query itself is garbage collected.
    del world
    gc.collect()
    assert list(q) == []
    del q
    gc.collect()
