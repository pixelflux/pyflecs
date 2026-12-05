"""Bulk operations on deleted entity ids raise instead of aborting the process."""
import numpy as np
import pytest

import flecs


def test_bulk_ops_on_dead_ids_raise():
    w = flecs.World()
    a = w.component("A", np.float64, (2,))
    tag = w.tag("T")
    b = w.bulk_entity_builder(3)
    b.add(a, np.arange(6.0).reshape(3, 2))
    ids = b.build_ids()
    w.bulk_delete(ids[2:])
    dead = ids[2:]
    for call in (lambda: w.bulk_get(dead, a), lambda: w.bulk_set(dead, a, np.zeros((1, 2))),
                 lambda: w.bulk_add(dead, tag), lambda: w.bulk_remove(dead, tag), lambda: w.bulk_delete(dead)):
        with pytest.raises(RuntimeError, match="not alive"):
            call()
    np.testing.assert_array_equal(w.bulk_has(ids, a), [True, True, False])
    np.testing.assert_array_equal(w.bulk_get(ids[:2], a), [[0.0, 1.0], [2.0, 3.0]])
