"""Views into flecs memory: stale-view detection, field indices, singleton has/remove."""
import numpy as np
import pytest

import flecs
from flecs import StaleViewError, Term


def _world(n=100):
    w = flecs.World()
    x = w.component("X", np.float64, (3,))
    tag = w.tag("T")
    b = w.bulk_entity_builder(n)
    b.add(x, np.arange(3.0 * n).reshape(n, 3))
    ids = b.build_ids()
    return w, x, tag, ids


def test_generation_moves_only_on_structural_change():
    w, x, tag, ids = _world()
    g0 = w.ptr.generation()
    w.bulk_set(ids[:5], x, np.zeros((5, 3)))           # writing values is not structural
    assert w.ptr.generation() == g0
    w.bulk_add(ids[:5], tag)
    g1 = w.ptr.generation()
    assert g1 > g0
    w.bulk_delete(ids[5:6])
    assert w.ptr.generation() > g1


def test_query_view_raises_after_structural_change():
    w, x, tag, ids = _world()
    q = w.query_builder(x).build()
    view = next(iter(q))["X"]
    assert isinstance(view, flecs.ComponentView)
    row0 = view[0].copy()                               # a copy is independent
    total = (view + 1.0).sum()                          # arithmetic gives plain arrays
    assert type(row0) is np.ndarray and not view.is_stale
    w.bulk_add(ids[:50], tag)                           # moves rows to another table
    assert view.is_stale
    for use in (lambda: view[0], lambda: view + 1, lambda: view.sum(), lambda: view.copy(), lambda: np.mean(view),
                lambda: view.tolist(), lambda: view.__setitem__(0, 1.0)):
        with pytest.raises(StaleViewError):
            use()
    np.testing.assert_array_equal(row0, [0.0, 1.0, 2.0])  # copies stay usable
    assert np.isfinite(total)
    assert "stale" in repr(view)


def test_entity_and_world_views_are_guarded():
    w, x, tag, ids = _world(3)
    e = flecs.Entity(w.ptr.lookup_by_id(int(ids[0])).as_entity())
    v = e.get(x)
    np.testing.assert_array_equal(v, [0.0, 1.0, 2.0])
    g = w.component("G", np.float64, (2,))
    w.set(g, np.array([[1.0, 2.0]]))
    s = w.get(g)
    e.add(tag)
    with pytest.raises(StaleViewError):
        v[0]
    with pytest.raises(StaleViewError):
        s[0]
    np.testing.assert_array_equal(e.get(x), [0.0, 1.0, 2.0])   # read again: fine


def test_system_writes_in_place_through_views():
    w, x, tag, ids = _world(10)

    def double(it):
        v = it["X"]
        v[:] = v * 2.0
    w.system_builder(x, name="Double").run(double)
    w.progress(0.0)
    np.testing.assert_array_equal(w.bulk_get(ids, x), 2.0 * np.arange(30.0).reshape(10, 3))


def test_bulk_get_results_are_plain_copies():
    w, x, tag, ids = _world(4)
    a = w.bulk_get(ids, x)
    w.bulk_add(ids, tag)
    assert type(a) is np.ndarray
    np.testing.assert_array_equal(a[1], [3.0, 4.0, 5.0])


def test_integer_field_index_is_the_flecs_field_index():
    w = flecs.World()
    a = w.component("A", np.float64, (2,))
    b = w.component("B", np.int64, (1,))
    rel, tgt = w.tag("Rel"), w.entity("target")
    e = w.bulk_entity_builder(2)
    e.add(a, np.ones((2, 2)))
    e.add(b, np.array([[7], [8]]))
    e.add_tag(w.pair(rel, tgt))
    e.build_ids()
    q = w.query_builder(a).with_(w.pair(rel, tgt)).term(Term(b)).build()   # fields: 0 A, 1 (Rel, target), 2 B
    it = next(iter(q))
    np.testing.assert_array_equal(it[0], np.ones((2, 2)))
    np.testing.assert_array_equal(it[2][:, 0], [7, 8])
    np.testing.assert_array_equal(it[2], it["B"])
    with pytest.raises(KeyError):
        it[1]                                           # the pair of tags has no data
    with pytest.raises(IndexError):
        it[3]
    assert it.field_id(2) == int(b)


def test_remove_all_handles_dont_fragment_components():
    w, x, tag, ids = _world(1000)
    tmp = w.component("Tmp", np.float64, (2,))
    tmp.add(w.dont_fragment)
    sub = ids[::3]
    w.bulk_set(sub, tmp, np.ones((len(sub), 2)))
    assert w.query_builder(x).build().count().tables == 1          # no new tables
    assert w.query_builder(tmp).build().entity_count() == len(sub)
    q = w.query_builder(x).build()          # keep the query: deleting it (its entity) is a structural change too
    view = next(iter(q))["X"]
    g = w.ptr.generation()
    w.remove_all(tmp)
    assert w.ptr.generation() == g and not view.is_stale            # sparse ids move no rows: views stay valid
    assert not w.bulk_has(ids, tmp).any()
    assert w.query_builder(tmp).build().entity_count() == 0
    np.testing.assert_array_equal(w.bulk_get(ids[:2], x), [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])


def test_iterating_a_temporary_query():
    """An iterator keeps its query alive: iterating a query nobody else references still yields its tables."""
    import gc
    w, x, tag, ids = _world(10)
    it = iter(w.query_builder(x).build())
    gc.collect()
    assert [len(t) for t in it] == [10]
    assert len(next(iter(w.query_builder(x).build()))["X"]) == 10


def test_world_singleton_has_and_remove():
    w = flecs.World()
    g = w.component("Gravity", np.float64, (3,))
    assert not w.has(g)
    w.set(g, np.array([[0.0, 0.0, -9.81]]))
    assert w.has(g) and w.has("Gravity")
    np.testing.assert_array_equal(w.get(g), [0.0, 0.0, -9.81])
    w.remove(g)
    assert not w.has(g) and w.get(g) is None
