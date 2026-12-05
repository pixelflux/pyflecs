"""
Guarded NumPy views into flecs storage.

A view returned by a query iterator, ``Entity.get``/``ensure``, ``World.get`` or ``Table.column`` points directly into
flecs table memory.  Any structural change in the world (an entity created or deleted, or a component, tag or pair
added or removed) may move rows or reallocate that memory, after which the view would read freed memory.  The world
keeps a structural generation counter (bumped by C observers on every add/remove); a ``ComponentView`` remembers the
generation it was created at and raises ``StaleViewError`` when it is read or written after that generation changed.

Copies are never guarded: anything NumPy allocates (``view.copy()``, ``view + 1``, ``np.concatenate``...) is a plain,
independent array.  ``np.asarray(view)`` strips the guard and is the one way around it.
"""
from typing import Callable, Optional, Tuple

import numpy as np

Guard = Tuple[Callable[[], int], int]


class StaleViewError(RuntimeError):
    """A flecs view was used after a structural change invalidated it."""


def guard_of(ptr) -> Guard:
    """Guard for a view created now from any raw object with a ``generation()`` method (world, entity, iter, table)."""
    fn = ptr.generation
    return fn, fn()


def _unwrap(x):
    if isinstance(x, ComponentView):
        x._check()
        return x.view(np.ndarray)
    if isinstance(x, (tuple, list)):
        return type(x)(_unwrap(v) for v in x)
    return x


class ComponentView(np.ndarray):
    """NumPy view into flecs memory, valid until the next structural change of its world."""

    _guard: Optional[Guard] = None

    @staticmethod
    def wrap(arr: np.ndarray, guard: Optional[Guard]) -> np.ndarray:
        if guard is None:
            return arr
        v = arr.view(ComponentView)
        v._guard = guard
        return v

    def __array_finalize__(self, obj):
        # views of a view keep its guard; freshly allocated arrays (copies) own their memory and need none
        self._guard = getattr(obj, "_guard", None) if self.base is not None else None

    def _check(self):
        g = self._guard
        if g is not None and g[0]() != g[1]:
            raise StaleViewError(
                "flecs view used after a structural change (an entity was created or deleted, or gained or lost a "
                "component, tag or pair); read it again from the query, entity or world")

    @property
    def is_stale(self) -> bool:
        g = self._guard
        return g is not None and g[0]() != g[1]

    # ---- element access
    def __getitem__(self, key):
        self._check()
        return super().__getitem__(key)

    def __setitem__(self, key, value):
        self._check()
        super().__setitem__(key, _unwrap(value))

    # ---- NumPy protocols: check, then compute on plain arrays (results are plain arrays)
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        args = _unwrap(inputs)
        out = kwargs.get("out")
        if out is not None:
            kwargs["out"] = _unwrap(out)
        result = getattr(ufunc, method)(*args, **kwargs)
        if out is not None:
            return out[0] if len(out) == 1 else out
        return result

    def __array_function__(self, func, types, args, kwargs):
        args = _unwrap(args)
        kwargs = {k: _unwrap(v) for k, v in kwargs.items()}
        return func(*args, **kwargs)

    # ---- methods that read data without going through a ufunc
    def copy(self, order="C"):
        self._check()
        return np.array(self.view(np.ndarray), order=order, copy=True)

    def astype(self, *args, **kwargs):
        self._check()
        return self.view(np.ndarray).astype(*args, **kwargs)

    def tolist(self):
        self._check()
        return self.view(np.ndarray).tolist()

    def tobytes(self, order="C"):
        self._check()
        return self.view(np.ndarray).tobytes(order)

    def item(self, *args):
        self._check()
        return self.view(np.ndarray).item(*args)

    def __iter__(self):
        self._check()
        return iter(self.view(np.ndarray))

    def __array__(self, dtype=None, copy=None):
        self._check()
        base = self.view(np.ndarray)
        if dtype is not None and dtype != base.dtype:
            return base.astype(dtype)
        return base.copy() if copy else base

    def __repr__(self):
        if self.is_stale:
            return "ComponentView(<stale>)"
        return "ComponentView(" + repr(self.view(np.ndarray))[6:]

    def __str__(self):
        if self.is_stale:
            return "<stale flecs view>"
        return str(self.view(np.ndarray))

    def __reduce__(self):
        self._check()
        return self.view(np.ndarray).__reduce__()
