"""
Tests advanced Flecs 4.2 query features: operators, caching, change detection,
grouping, tables, sparse components, flags, and NumPy helpers.
"""
import gc
import numpy as np
import pytest
import flecs


def test_flecs_version():
    assert flecs.FLECS_VERSION[0] == 4
    assert flecs.FLECS_VERSION[1] >= 2


def test_query_operators_not_optional_or():
    world = flecs.World()
    pos = world.component("Position", "float32", 2)
    vel = world.component("Velocity", "float32", 2)
    frozen = world.tag("Frozen")
    tag_a = world.tag("TagA")
    tag_b = world.tag("TagB")

    e1 = world.entity("e1").set(pos, np.array([1, 2], dtype="float32")).set(vel, np.array([10, 20], dtype="float32")).add(tag_a)
    e2 = world.entity("e2").set(pos, np.array([3, 4], dtype="float32")).add(tag_b)
    e3 = world.entity("e3").set(pos, np.array([5, 6], dtype="float32")).set(vel, np.array([30, 40], dtype="float32")).add(frozen).add(tag_a)

    # Not operator: Position without Frozen
    q_not = world.query_builder(pos).without(frozen).build()
    matched_ids = set(q_not.entity_ids().tolist())
    assert matched_ids == {int(e1), int(e2)}
    assert q_not.entity_count() == 2
    assert q_not.is_true()

    # Optional operator: Position with optional Velocity
    q_opt = world.query_builder(pos).optional(vel).build()
    total = 0
    has_vel_count = 0
    no_vel_count = 0
    for it in q_opt:
        total += len(it)
        if it.is_set("Velocity"):
            has_vel_count += len(it)
            assert len(it["Velocity"]) == len(it)
        else:
            no_vel_count += len(it)
            assert len(it["Velocity"]) == 0
    assert total == 3
    assert has_vel_count == 2
    assert no_vel_count == 1

    # Or operator: Position and (TagA || TagB)
    q_or = world.query_builder(pos).or_(tag_a, tag_b).build()
    assert q_or.entity_count() == 3


def test_query_cache_kinds_and_introspection():
    world = flecs.World()
    pos = world.component("Position", "float32", 3)
    vel = world.component("Velocity", "float32", 3)

    q_cached = world.query_builder(pos, vel).cached().build()
    q_uncached = world.query_builder(pos, vel).uncached().build()

    assert not q_cached.is_true()
    assert q_cached.entity_count() == 0
    assert "Position" in q_cached.str()
    assert "Velocity" in q_cached.str()
    assert isinstance(q_uncached.plan(), str)

    for i in range(10):
        world.entity().set(pos, np.array([i, 0, 0], dtype="float32")).set(
            vel, np.array([1, 2, 3], dtype="float32")
        )

    assert q_cached.is_true()
    assert q_cached.entity_count() == 10
    assert q_uncached.entity_count() == 10
    cnt = q_cached.count()
    assert cnt.entities == 10
    assert cnt.tables >= 1

    all_pos = q_cached.to_numpy(pos)
    assert all_pos.shape == (10, 3)
    assert all_pos.dtype == np.float32


def test_query_to_numpy_empty():
    world = flecs.World()
    pos = world.component("Position", "float64", (2, 3))
    q = world.query_builder(pos).build()

    arr = q.to_numpy(pos)
    assert arr.shape == (0, 2, 3)
    assert arr.dtype == np.float64
    assert len(q.entity_ids()) == 0


def test_query_change_detection_and_skip():
    world = flecs.World()
    pos = world.component("Position", "float32", 2)

    e1 = world.entity().set(pos, np.array([1, 2], dtype="float32"))
    q = world.query_builder(flecs.Term(pos, inout=flecs.InOut.In)).detect_changes().build()

    # First check: changed should be True because entity was added
    assert q.changed()

    # Iterate and consume changes
    for it in q:
        assert it.changed()

    # Now unchanged
    assert not q.changed()

    # Modify component -> triggers change detection
    e1.set(pos, np.array([3, 4], dtype="float32"))
    assert q.changed()

    # Calling skip() leaves the table dirty/unconsumed for change detection
    for it in q:
        assert it.changed()
        it.skip()
    assert q.changed()

    # Consuming without skip() resets change detection
    for it in q:
        assert it.changed()
    assert not q.changed()


def test_query_early_break_and_context_manager():
    world = flecs.World()
    pos = world.component("Position", "float32", 2)
    tags = [world.tag(f"T{i}") for i in range(5)]

    for i, t in enumerate(tags):
        world.entity().set(pos, np.array([i, i], dtype="float32")).add(t)

    q = world.query_builder(pos).build()

    # Early break inside context manager
    visited = 0
    with q.iter() as it:
        for batch in it:
            visited += 1
            break
    assert visited == 1

    # Early break without context manager (relies on destructor calling fini)
    visited = 0
    for batch in q:
        visited += 1
        break
    gc.collect()
    assert visited == 1

    # World must remain completely usable after early breaks
    assert q.entity_count() == 5


def test_query_group_by():
    world = flecs.World()
    pos = world.component("Position", "float32", 2)
    group_rel = world.tag("Group")
    g1 = world.entity("Group1")
    g2 = world.entity("Group2")

    for i in range(3):
        world.entity().set(pos, np.array([1, i], dtype="float32")).add_pair(group_rel, g1)
    for i in range(5):
        world.entity().set(pos, np.array([2, i], dtype="float32")).add_pair(group_rel, g2)

    q = world.query_builder(pos).group_by(group_rel).build()

    g1_count = sum(len(it) for it in q.iter(group_id=g1))
    g2_count = sum(len(it) for it in q.iter(group_id=g2))
    assert g1_count == 3
    assert g2_count == 5


def test_query_flags_match_prefab_and_disabled():
    world = flecs.World()
    pos = world.component("Position", "float32", 2)

    p = world.prefab("MyPrefab").set(pos, np.array([0, 0], dtype="float32"))
    e_active = world.entity("Active").set(pos, np.array([1, 1], dtype="float32"))
    e_disabled = world.entity("Disabled").set(pos, np.array([2, 2], dtype="float32"))
    e_disabled.disable()

    q_default = world.query_builder(pos).build()
    assert set(q_default.entity_ids().tolist()) == {int(e_active)}

    q_with_disabled = world.query_builder(pos).match_disabled().build()
    assert set(q_with_disabled.entity_ids().tolist()) == {int(e_active), int(e_disabled)}

    q_with_prefab = world.query_builder(pos).match_prefab().build()
    assert set(q_with_prefab.entity_ids().tolist()) == {int(e_active), int(p)}


def test_table_inspection_and_column_access():
    world = flecs.World()
    pos = world.component("Position", "float32", 2)
    vel = world.component("Velocity", "float32", 2)

    for i in range(4):
        world.entity().set(pos, np.array([i, i * 2], dtype="float32")).set(
            vel, np.array([1, 1], dtype="float32")
        )

    q = world.query_builder(pos, vel).build()
    for it in q:
        tbl = it.table
        assert tbl.is_valid
        assert len(tbl) == 4
        assert tbl.count == 4
        assert tbl.has(pos)
        assert tbl.has(vel)
        assert "Position" in str(tbl)

        col = tbl.column(pos)
        assert col is not None
        assert col.shape == (4, 2)
        # Zero-copy mutation through table column
        col += 10.0

    # Verify mutation persisted
    arr = q.to_numpy(pos)
    np.testing.assert_array_equal(arr[0], [10.0, 10.0])
    np.testing.assert_array_equal(arr[3], [13.0, 16.0])


def test_sparse_component():
    world = flecs.World()
    pos = world.component("Position", "float32", 2)
    sparse_tag = world.component("SparseScore", "float32", 1)
    sparse_tag.add(world.sparse)

    e1 = world.entity().set(pos, np.array([1, 2], dtype="float32")).set(sparse_tag, np.array([42.0], dtype="float32"))
    e2 = world.entity().set(pos, np.array([3, 4], dtype="float32")).set(sparse_tag, np.array([99.0], dtype="float32"))

    np.testing.assert_array_equal(e1.get(sparse_tag), [42.0])
    np.testing.assert_array_equal(e2.get(sparse_tag), [99.0])

    q = world.query_builder(pos, sparse_tag).build()
    scores = []
    for it in q:
        assert it.is_sparse("SparseScore")
        assert not it.is_sparse("Position")
        # Both batch access (gathered) and per-row field_at work
        batch = it["SparseScore"]
        assert batch.shape == (len(it), 1)
        scores.extend(batch.ravel().tolist())

        # Per-row zero-copy access
        row0 = it.field_at("SparseScore", 0)
        assert row0 is not None
        assert row0[0] == batch[0, 0]

    assert sorted(scores) == [42.0, 99.0]
