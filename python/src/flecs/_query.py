"""
Wraps Flecs 4.2 queries, terms, iterators, systems, and observers.
"""
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Union
from collections import namedtuple

import numpy as np

import flecs._flecs as _flecs

from ._component import Component
from ._entity import Entity, Pair
from ._table import Table
from ._view import guard_of

if TYPE_CHECKING:
    from ._world import World


ComponentEntry = namedtuple("ComponentEntry", ["component", "index"])
"""Stores a component and its 0-based field index in an iterator."""

InOut = _flecs.ecs_inout_kind_t
Oper = _flecs.ecs_oper_kind_t
CacheKind = _flecs.ecs_query_cache_kind_t


class QueryFlag:
    """Bitflags for configuring Flecs queries."""
    MatchPrefab = _flecs.EcsQueryMatchPrefab
    MatchDisabled = _flecs.EcsQueryMatchDisabled
    MatchEmptyTables = _flecs.EcsQueryMatchEmptyTables
    AllowUnresolvedByName = _flecs.EcsQueryAllowUnresolvedByName
    TableOnly = _flecs.EcsQueryTableOnly
    DetectChanges = _flecs.EcsQueryDetectChanges
    GroupByOrdered = _flecs.EcsQueryGroupByOrdered
    GroupByDesc = _flecs.EcsQueryGroupByDesc


class Traverse:
    """Term traversal and reference flags."""
    Self = _flecs.EcsSelf
    Up = _flecs.EcsUp
    Trav = _flecs.EcsTrav
    Cascade = _flecs.EcsCascade
    Desc = _flecs.EcsDesc
    IsVariable = _flecs.EcsIsVariable
    IsEntity = _flecs.EcsIsEntity
    IsName = _flecs.EcsIsName


def _resolve_component(world: 'World', eid: int) -> Optional[Entity]:
    """Resolves an ecs_id_t to its Component (handling pairs) or Entity."""
    obj = world.lookup_by_id(eid)
    if isinstance(obj, Pair):
        if obj.relation.is_component:
            return obj.relation
        elif obj.object.is_component:
            return obj.object
        return obj
    return obj


class Term:
    """
    Wraps a Flecs ecs_term_t for building structured query terms.
    """
    def __init__(
        self,
        id: Optional[Union[Entity, Pair]] = None,
        *,
        first: Optional[Entity] = None,
        second: Optional[Entity] = None,
        inout: Optional[InOut] = None,
        oper: Optional[Oper] = None,
        src: Optional[Union[Entity, int]] = None,
        trav: Optional[Entity] = None,
    ):
        self._ptr = _flecs.ecs_term_t()
        self._id = id
        if id is not None:
            self._ptr.id = id.ptr.raw()
        if first is not None:
            ref = self._ptr.first
            ref.id = first.ptr.raw()
            self._ptr.first = ref
        if second is not None:
            ref = self._ptr.second
            ref.id = second.ptr.raw()
            self._ptr.second = ref
        if inout is not None:
            self._ptr.inout = int(inout)
        if oper is not None:
            self._ptr.oper = int(oper)
        if src is not None:
            self.set_src(src)
        if trav is not None:
            self._ptr.trav = trav.ptr.raw()

    @property
    def ptr(self):
        return self._ptr

    @property
    def id(self) -> Optional[Union[Entity, Pair]]:
        return self._id

    @id.setter
    def id(self, val: Union[Entity, Pair]):
        self._id = val
        self._ptr.id = val.ptr.raw()

    def set_inout(self, kind: InOut) -> 'Term':
        self._ptr.inout = int(kind)
        return self

    def set_oper(self, kind: Oper) -> 'Term':
        self._ptr.oper = int(kind)
        return self

    def set_src(self, src: Union[Entity, int]) -> 'Term':
        ref = self._ptr.src
        ref.id = src.ptr.raw() if isinstance(src, Entity) else int(src)
        self._ptr.src = ref
        return self

    def set_trav(self, rel: Entity) -> 'Term':
        self._ptr.trav = rel.ptr.raw()
        return self

    def optional(self) -> 'Term':
        return self.set_oper(Oper.Optional)

    def not_(self) -> 'Term':
        return self.set_oper(Oper.Not)

    def or_(self) -> 'Term':
        return self.set_oper(Oper.Or)

    def up(self, rel: Optional[Entity] = None) -> 'Term':
        ref = self._ptr.src
        ref.id |= Traverse.Up
        self._ptr.src = ref
        if rel is not None:
            self._ptr.trav = rel.ptr.raw()
        return self

    def cascade(self, rel: Optional[Entity] = None, desc: bool = False) -> 'Term':
        ref = self._ptr.src
        ref.id |= Traverse.Cascade | (Traverse.Desc if desc else 0)
        self._ptr.src = ref
        if rel is not None:
            self._ptr.trav = rel.ptr.raw()
        return self

    def self_up(self, rel: Optional[Entity] = None) -> 'Term':
        ref = self._ptr.src
        ref.id |= Traverse.Self | Traverse.Up
        self._ptr.src = ref
        if rel is not None:
            self._ptr.trav = rel.ptr.raw()
        return self


class EntitiesIter:
    """
    Provides indexed/slice/iterable access to the entities in the current
    iterator table.
    """
    def __init__(self, ptr, world: 'World'):
        self._ptr = ptr
        self._world = world
        self._idx = 0

    def __len__(self) -> int:
        return self._ptr.count()

    def __getitem__(self, item) -> Union[List[Entity], Entity]:
        count = len(self)
        if isinstance(item, slice):
            start, stop, step = item.indices(count)
            return [
                self._world.lookup_by_id(self._ptr.get_entity(idx))
                for idx in range(start, stop, step)
            ]
        if item < 0:
            item += count
        if item < 0 or item >= count:
            raise IndexError("Entity index out of range")
        return self._world.lookup_by_id(self._ptr.get_entity(item))

    def __next__(self) -> Entity:
        if self._idx >= len(self):
            raise StopIteration
        val = self[self._idx]
        self._idx += 1
        return val

    def __iter__(self) -> 'EntitiesIter':
        self._idx = 0
        return self


class Iter:
    """
    Provides a wrapper around a Flecs ecs_iter_t for table-at-a-time NumPy
    iteration (used by Query, Filter, World.each, Systems, and Observers).
    """
    def __init__(
        self,
        ptr,
        world: 'World',
        components: Optional[List[ComponentEntry]] = None,
        owner=None,
    ):
        self._ptr = ptr
        self._world = world
        # the query the iterator runs on: kept alive while iterating (a temporary Query would otherwise be finalized
        # by the garbage collector and the iterator would silently yield nothing)
        self._owner = owner
        self._components: Optional[List[ComponentEntry]] = components
        self._component_dict: Optional[Dict[str, ComponentEntry]] = None
        self._by_field: Optional[Dict[int, ComponentEntry]] = None
        if components is not None:
            self._index(components)

    def _index(self, components: List[ComponentEntry]):
        self._component_dict, self._by_field = {}, {}
        for val in components:
            self._by_field.setdefault(val.index, val)
            if hasattr(val.component, 'name') and val.component.name:
                self._component_dict.setdefault(val.component.name, val)

    def _ensure_dynamic_fields(self):
        if self._components is not None:
            return
        comps: List[ComponentEntry] = []
        for idx in range(self._ptr.field_count()):
            fid = self._ptr.field_id(idx)
            comps.append(ComponentEntry(component=_resolve_component(self._world, fid), index=idx))
        self._components = comps
        self._index(comps)

    def _entry(self, item: Union[int, str, Component]) -> ComponentEntry:
        """Field entry by flecs field index (int), component or component name."""
        self._ensure_dynamic_fields()
        if isinstance(item, int):
            entry = self._by_field.get(item)
            if entry is None:
                if 0 <= item < self._ptr.field_count():
                    raise KeyError(f"field {item} is a tag or a pair of tags: it has no data")
                raise IndexError(f"field index {item} out of range ({self._ptr.field_count()} fields)")
            return entry
        name = item.name if isinstance(item, Component) else item
        return self._component_dict[name]

    def _resolve_field_index(self, item: Union[int, str, Component]) -> int:
        """Integers are flecs field indices (the term order of the query, tags included)."""
        if isinstance(item, int):
            return item
        return self._entry(item).index

    def __contains__(self, item) -> bool:
        self._ensure_dynamic_fields()
        key = item.name if isinstance(item, Entity) else item
        return key in self._component_dict

    def __len__(self) -> int:
        return self._ptr.count()

    def __next__(self) -> 'Iter':
        if self._ptr.next():
            return self
        raise StopIteration

    def __iter__(self) -> 'Iter':
        return self

    def __enter__(self) -> 'Iter':
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.fini()
        return False

    def fini(self):
        self._ptr.fini()

    def skip(self):
        self._ptr.skip()

    def changed(self) -> bool:
        return self._ptr.changed()

    def set_group(self, group_id: Union[int, Entity]) -> 'Iter':
        gid = int(group_id)
        self._ptr.set_group(gid)
        return self

    def __getitem__(self, item: Union[int, str, Component]) -> np.ndarray:
        """Zero-copy view of a field in the current table: by flecs field index (int, the query's term order with
        tags counted), component or name.  The view raises ``StaleViewError`` once the world's structure changes."""
        info = self._entry(item)
        data = self._ptr.data(info.index)
        if isinstance(info.component, Component):
            return info.component.create_view(data, guard_of(self._world.ptr))
        return data

    def is_set(self, field: Union[int, str, Component]) -> bool:
        return self._ptr.field_is_set(self._resolve_field_index(field))

    def is_self(self, field: Union[int, str, Component]) -> bool:
        return self._ptr.field_is_self(self._resolve_field_index(field))

    def is_readonly(self, field: Union[int, str, Component]) -> bool:
        return self._ptr.field_is_readonly(self._resolve_field_index(field))

    def is_writeonly(self, field: Union[int, str, Component]) -> bool:
        return self._ptr.field_is_writeonly(self._resolve_field_index(field))

    def is_sparse(self, field: Union[int, str, Component]) -> bool:
        return self._ptr.field_is_sparse(self._resolve_field_index(field))

    def field_at(self, field: Union[int, str, Component], row: int) -> Optional[np.ndarray]:
        self._ensure_dynamic_fields()
        idx = self._resolve_field_index(field)
        raw = self._ptr.field_at(idx, row)
        if raw is None:
            return None
        comp = _resolve_component(self._world, self._ptr.field_id(idx))
        if isinstance(comp, Component):
            return comp.create_view(raw, guard_of(self._world.ptr))[0]
        return raw

    def field_id(self, field: Union[int, str, Component]) -> int:
        return self._ptr.field_id(self._resolve_field_index(field))

    def field_src(self, field: Union[int, str, Component]) -> Optional[Entity]:
        src = self._ptr.field_src(self._resolve_field_index(field))
        return self._world.lookup_by_id(src) if src else None

    @property
    def field_count(self) -> int:
        return self._ptr.field_count()

    @property
    def term_count(self) -> int:
        return self._ptr.field_count()

    @property
    def count(self) -> int:
        return self._ptr.count()

    @property
    def offset(self) -> int:
        return self._ptr.offset()

    @property
    def delta_time(self) -> float:
        return self._ptr.delta_time()

    @property
    def delta_system_time(self) -> float:
        return self._ptr.delta_system_time()

    @property
    def event(self) -> Optional[Entity]:
        ev = self._ptr.event()
        return self._world.lookup_by_id(ev) if ev else None

    @property
    def event_id(self) -> int:
        return self._ptr.event_id()

    @property
    def system(self) -> Optional[Entity]:
        sys_id = self._ptr.system()
        return self._world.lookup_by_id(sys_id) if sys_id else None

    @property
    def table(self) -> Table:
        return Table(self._ptr.table())

    @property
    def entity_ids(self) -> np.ndarray:
        """
        Zero-copy NumPy uint64 array of entity IDs in the current table.
        """
        return self._ptr.entity_ids()

    @property
    def entities(self) -> EntitiesIter:
        """
        Returns an EntitiesIter for indexing/iterating Entity wrappers.
        """
        return EntitiesIter(self._ptr, self._world)


# Backwards-compatible alias
FilterIter = Iter


class Query:
    """
    Wraps a Flecs 4.2 query (cached or uncached).
    """
    def __init__(self, ptr, world: 'World'):
        self._ptr = ptr
        self._world = world

        # Build field entries from query terms (0-based field_index in Flecs 4.2)
        self._components: List[ComponentEntry] = []
        seen_fields = set()
        for idx in range(ptr.term_count()):
            term = ptr.term(idx)
            fidx = term.field_index
            if fidx < 0 or fidx in seen_fields:
                continue
            seen_fields.add(fidx)
            component = _resolve_component(world, term.id)
            if isinstance(component, Pair):
                # Pair of tags (no data)
                continue
            self._components.append(ComponentEntry(component=component, index=fidx))

    @property
    def ptr(self):
        return self._ptr

    @property
    def term_count(self) -> int:
        return self._ptr.term_count()

    @property
    def field_count(self) -> int:
        return self._ptr.field_count()

    def iter(self, group_id: Optional[Union[int, Entity]] = None) -> Iter:
        it = Iter(self._ptr.iter(), self._world, self._components, owner=self)
        if group_id is not None:
            it.set_group(group_id)
        return it

    def __iter__(self) -> Iter:
        return self.iter()

    def count(self):
        """Returns ecs_query_count_t with .entities, .tables, and .results."""
        return self._ptr.count()

    def entity_count(self) -> int:
        """Returns the total number of entities matching this query."""
        return self._ptr.count().entities

    def is_true(self) -> bool:
        """Returns True if at least one entity matches this query."""
        return self._ptr.is_true()

    def changed(self) -> bool:
        """Returns True if any matched table changed since last iteration."""
        return self._ptr.changed()

    def str(self) -> str:
        return self._ptr.str()

    def plan(self) -> str:
        return self._ptr.plan()

    def to_numpy(self, field: Union[int, str, Component]) -> np.ndarray:
        """
        Concatenates all matching tables' data for the given field into a
        single contiguous NumPy array.
        """
        chunks = [it[field] for it in self]
        if not chunks:
            if isinstance(field, Component):
                return np.empty((0, *field.shape), dtype=field.dtype)
            if isinstance(field, str):
                comp = self._world.lookup(field)
                if isinstance(comp, Component):
                    return np.empty((0, *comp.shape), dtype=comp.dtype)
            return np.empty((0,), dtype=np.uint8)
        return np.concatenate(chunks, axis=0)

    def entity_ids(self) -> np.ndarray:
        """
        Concatenates all matching entity IDs across all matched tables into a
        single uint64 NumPy array.
        """
        chunks = [it.entity_ids.copy() for it in self]
        if not chunks:
            return np.empty((0,), dtype=np.uint64)
        return np.concatenate(chunks, axis=0)

    def __str__(self) -> str:
        return self.str()

    def __repr__(self) -> str:
        return f"Query({self.str()!r})"


class QueryBuilder:
    """
    Fluent builder for Flecs 4.2 queries.
    """
    def __init__(
        self,
        world: 'World',
        *args,
        name: str = '',
        expr: str = '',
        instanced: bool = False,
        cache_kind: Optional[CacheKind] = None,
        flags: int = 0,
        group_by: Optional[Union[Entity, int]] = None,
    ):
        self._world = world
        self._terms = []
        self._expr = expr
        self._name = name
        # In Flecs 4.2, queries are always instanced; parameter kept for compat.
        self._instanced = instanced
        self._cache_kind = cache_kind if cache_kind is not None else CacheKind.Auto
        self._flags = int(flags)
        self._group_by = int(group_by) if group_by is not None else 0

        for arg in args:
            self.term(arg)

    def term(self, val: Union[Term, Entity, Pair]) -> 'QueryBuilder':
        if not isinstance(val, Term):
            val = Term(val)
        self._terms.append(val.ptr)
        return self

    def with_(self, val: Union[Term, Entity, Pair], **kwargs) -> 'QueryBuilder':
        if isinstance(val, Term):
            self._terms.append(val.ptr)
        else:
            self._terms.append(Term(val, **kwargs).ptr)
        return self

    def without(self, val: Union[Entity, Pair]) -> 'QueryBuilder':
        self._terms.append(Term(val, oper=Oper.Not).ptr)
        return self

    def optional(self, val: Union[Entity, Pair]) -> 'QueryBuilder':
        self._terms.append(Term(val, oper=Oper.Optional).ptr)
        return self

    def or_(self, *vals: Union[Entity, Pair]) -> 'QueryBuilder':
        if len(vals) < 2:
            raise ValueError("or_() requires at least 2 terms")
        for idx, val in enumerate(vals):
            oper = Oper.Or if idx < len(vals) - 1 else Oper.And
            self._terms.append(Term(val, oper=oper).ptr)
        return self

    def cache_kind(self, kind: CacheKind) -> 'QueryBuilder':
        self._cache_kind = kind
        return self

    def cached(self) -> 'QueryBuilder':
        self._cache_kind = CacheKind.Auto
        return self

    def uncached(self) -> 'QueryBuilder':
        self._cache_kind = CacheKind.NoCache
        return self

    def detect_changes(self) -> 'QueryBuilder':
        self._flags |= QueryFlag.DetectChanges
        return self

    def match_prefab(self) -> 'QueryBuilder':
        self._flags |= QueryFlag.MatchPrefab
        return self

    def match_disabled(self) -> 'QueryBuilder':
        self._flags |= QueryFlag.MatchDisabled
        return self

    def match_empty_tables(self) -> 'QueryBuilder':
        self._flags |= QueryFlag.MatchEmptyTables
        return self

    def group_by(self, component_or_id: Union[Entity, int]) -> 'QueryBuilder':
        self._group_by = int(component_or_id)
        return self

    @property
    def expr(self) -> str:
        return self._expr

    @expr.setter
    def expr(self, val: str):
        self._expr = val

    @property
    def name(self) -> str:
        return self._name

    @name.setter
    def name(self, val: str):
        self._name = val

    def build(self) -> Query:
        ptr = self._world.ptr.create_query(
            self._name,
            self._expr,
            self._cache_kind,
            self._flags,
            self._terms,
            self._group_by,
        )
        return Query(ptr, self._world)


class SystemBuilder:
    """
    Fluent builder for Flecs systems executing Python/NumPy callbacks.
    """
    def __init__(
        self,
        world: 'World',
        *args,
        name: str = '',
        expr: str = '',
        phase: Optional[Entity] = None,
        interval: float = 0.0,
        rate: int = 0,
        immediate: bool = False,
    ):
        self._world = world
        self._terms = []
        self._name = name
        self._expr = expr
        self._phase = phase if phase is not None else world.on_update
        self._interval = float(interval)
        self._rate = int(rate)
        self._immediate = bool(immediate)

        for arg in args:
            self.term(arg)

    def term(self, val: Union[Term, Entity, Pair]) -> 'SystemBuilder':
        if not isinstance(val, Term):
            val = Term(val)
        self._terms.append(val.ptr)
        return self

    def without(self, val: Union[Entity, Pair]) -> 'SystemBuilder':
        self._terms.append(Term(val, oper=Oper.Not).ptr)
        return self

    def optional(self, val: Union[Entity, Pair]) -> 'SystemBuilder':
        self._terms.append(Term(val, oper=Oper.Optional).ptr)
        return self

    def kind(self, phase: Optional[Entity]) -> 'SystemBuilder':
        self._phase = phase
        return self

    def interval(self, seconds: float) -> 'SystemBuilder':
        self._interval = float(seconds)
        return self

    def rate(self, tick_rate: int) -> 'SystemBuilder':
        self._rate = int(tick_rate)
        return self

    def immediate(self, value: bool = True) -> 'SystemBuilder':
        self._immediate = bool(value)
        return self

    def run(self, callback: Callable[[Iter], None]) -> Entity:
        """
        Registers the system with the given Python callback receiving an Iter
        and returns the system Entity.
        """
        world = self._world

        def _wrapped(raw_it):
            callback(Iter(raw_it, world))

        phase_id = self._phase.ptr.raw() if self._phase is not None else 0
        sys_ptr = self._world.ptr.create_system(
            self._name,
            self._expr,
            self._terms,
            phase_id,
            self._interval,
            self._rate,
            self._immediate,
            _wrapped,
        )
        return Entity(sys_ptr)


class ObserverBuilder:
    """
    Fluent builder for Flecs observers reacting to component/tag events.
    """
    def __init__(
        self,
        world: 'World',
        *args,
        name: str = '',
        expr: str = '',
        events: Optional[List[Entity]] = None,
        yield_existing: bool = False,
    ):
        self._world = world
        self._terms = []
        self._name = name
        self._expr = expr
        self._events: List[int] = [e.ptr.raw() for e in (events or [])]
        self._yield_existing = bool(yield_existing)

        for arg in args:
            self.term(arg)

    def term(self, val: Union[Term, Entity, Pair]) -> 'ObserverBuilder':
        if not isinstance(val, Term):
            val = Term(val)
        self._terms.append(val.ptr)
        return self

    def event(self, ev: Entity) -> 'ObserverBuilder':
        self._events.append(ev.ptr.raw())
        return self

    def yield_existing(self, value: bool = True) -> 'ObserverBuilder':
        self._yield_existing = bool(value)
        return self

    def run(self, callback: Callable[[Iter], None]) -> Entity:
        """
        Registers the observer with the given Python callback receiving an Iter
        and returns the observer Entity.
        """
        if not self._events:
            raise ValueError("Observer requires at least one event (e.g. world.on_add, world.on_set).")
        world = self._world

        def _wrapped(raw_it):
            callback(Iter(raw_it, world))

        obs_ptr = self._world.ptr.create_observer(
            self._name,
            self._expr,
            self._terms,
            self._events,
            self._yield_existing,
            _wrapped,
        )
        return Entity(obs_ptr)
