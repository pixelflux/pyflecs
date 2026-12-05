"""
Provides access to the flecs world. Matches and extends the flecs::world C++ API.
"""
from contextlib import contextmanager
from typing import Dict, List, Optional, Union

import numpy as np
import numpy.typing as npt

import flecs._flecs as _flecs
from ._component import Component
from ._entity import BulkEntityBuilder, Entity, Pair, _as_uint8_view
from ._filter import FilterBuilder
from ._query import (
    ComponentEntry,
    Iter,
    ObserverBuilder,
    QueryBuilder,
    SystemBuilder,
    Term,
)
from ._types import ShapeLike
from ._view import guard_of


class World:
    """
    Wraps the Flecs World concept using an API similar to the C++ flecs::world API.
    """
    def __init__(self, _raw_ptr=None, _components: Optional[Dict[str, Component]] = None):
        self._ptr = _raw_ptr if _raw_ptr is not None else _flecs.world()
        self._components: Dict[str, Component] = (
            _components if _components is not None else {}
        )

    @property
    def ptr(self):
        return self._ptr

    # ------------------------------------------------------------------
    # Built-in entities, relationships, traits, events, and phases
    # ------------------------------------------------------------------
    @property
    def prefab_entity(self) -> Entity:
        return Entity(self._ptr.EcsPrefab())

    @property
    def childof_entity(self) -> Entity:
        return Entity(self._ptr.EcsChildOf())

    @property
    def isa_entity(self) -> Entity:
        return Entity(self._ptr.EcsIsA())

    @property
    def depends_on(self) -> Entity:
        return Entity(self._ptr.EcsDependsOn())

    @property
    def wildcard(self) -> Entity:
        return Entity(self._ptr.EcsWildcard())

    @property
    def any(self) -> Entity:
        return Entity(self._ptr.EcsAny())

    @property
    def disabled(self) -> Entity:
        return Entity(self._ptr.EcsDisabled())

    # Traits
    @property
    def exclusive(self) -> Entity:
        return Entity(self._ptr.EcsExclusive())

    @property
    def symmetric(self) -> Entity:
        return Entity(self._ptr.EcsSymmetric())

    @property
    def transitive(self) -> Entity:
        return Entity(self._ptr.EcsTransitive())

    @property
    def reflexive(self) -> Entity:
        return Entity(self._ptr.EcsReflexive())

    @property
    def traversable(self) -> Entity:
        return Entity(self._ptr.EcsTraversable())

    @property
    def acyclic(self) -> Entity:
        return Entity(self._ptr.EcsAcyclic())

    @property
    def can_toggle(self) -> Entity:
        return Entity(self._ptr.EcsCanToggle())

    @property
    def on_delete(self) -> Entity:
        return Entity(self._ptr.EcsOnDelete())

    @property
    def on_delete_target(self) -> Entity:
        return Entity(self._ptr.EcsOnDeleteTarget())

    @property
    def delete_action(self) -> Entity:
        return Entity(self._ptr.EcsDelete())

    @property
    def remove_action(self) -> Entity:
        return Entity(self._ptr.EcsRemove())

    @property
    def panic_action(self) -> Entity:
        return Entity(self._ptr.EcsPanic())

    @property
    def on_instantiate(self) -> Entity:
        return Entity(self._ptr.EcsOnInstantiate())

    @property
    def copy_trait(self) -> Entity:
        return Entity(self._ptr.EcsCopy())

    @property
    def inherit_trait(self) -> Entity:
        return Entity(self._ptr.EcsInherit())

    @property
    def dont_inherit_trait(self) -> Entity:
        return Entity(self._ptr.EcsDontInherit())

    @property
    def inheritable(self) -> Entity:
        return Entity(self._ptr.EcsInheritable())

    @property
    def singleton(self) -> Entity:
        return Entity(self._ptr.EcsSingleton())

    @property
    def sparse(self) -> Entity:
        return Entity(self._ptr.EcsSparse())

    @property
    def dont_fragment(self) -> Entity:
        return Entity(self._ptr.EcsDontFragment())

    @property
    def pair_is_tag(self) -> Entity:
        return Entity(self._ptr.EcsPairIsTag())

    @property
    def final(self) -> Entity:
        return Entity(self._ptr.EcsFinal())

    @property
    def one_of(self) -> Entity:
        return Entity(self._ptr.EcsOneOf())

    @property
    def ordered_children(self) -> Entity:
        return Entity(self._ptr.EcsOrderedChildren())

    # Events
    @property
    def on_add(self) -> Entity:
        return Entity(self._ptr.EcsOnAdd())

    @property
    def on_remove(self) -> Entity:
        return Entity(self._ptr.EcsOnRemove())

    @property
    def on_set(self) -> Entity:
        return Entity(self._ptr.EcsOnSet())

    @property
    def monitor(self) -> Entity:
        return Entity(self._ptr.EcsMonitor())

    # Pipeline phases
    @property
    def on_load(self) -> Entity:
        return Entity(self._ptr.EcsOnLoad())

    @property
    def post_load(self) -> Entity:
        return Entity(self._ptr.EcsPostLoad())

    @property
    def pre_update(self) -> Entity:
        return Entity(self._ptr.EcsPreUpdate())

    @property
    def on_update(self) -> Entity:
        return Entity(self._ptr.EcsOnUpdate())

    @property
    def on_validate(self) -> Entity:
        return Entity(self._ptr.EcsOnValidate())

    @property
    def post_update(self) -> Entity:
        return Entity(self._ptr.EcsPostUpdate())

    @property
    def pre_store(self) -> Entity:
        return Entity(self._ptr.EcsPreStore())

    @property
    def on_store(self) -> Entity:
        return Entity(self._ptr.EcsOnStore())

    # ------------------------------------------------------------------
    # Entity / Prefab / Bulk creation
    # ------------------------------------------------------------------
    def prefab(self, name: str = '') -> Entity:
        """Creates a new prefab entity (optionally named)."""
        return Entity(self._ptr.prefab(name))

    def entity(self, arg: Optional[Union[str, Entity, Pair]] = None) -> Entity:
        """
        Creates an entity (anonymous, named, or with an initial component/pair).
        """
        if arg is None:
            return Entity(self._ptr.entity())
        if isinstance(arg, Pair):
            return Entity(self._ptr.entity_w_id(arg.ptr.raw()))
        if isinstance(arg, Entity):
            return Entity(self._ptr.entity(arg.ptr))
        return Entity(self._ptr.entity(arg))

    def bulk_entity_w_id(self, eid: Union[Pair, Entity], count: int) -> List[Entity]:
        results = self._ptr.bulk_entity_w_id(eid.ptr.raw(), count)
        return [Entity(val) for val in results]

    def bulk_ids_w_id(self, eid: Union[Pair, Entity], count: int) -> np.ndarray:
        ids = self._ptr.bulk_ids_w_id(eid.ptr.raw(), count)
        return np.asarray(ids, dtype=np.uint64)

    def bulk_entity_builder(self, count: int) -> BulkEntityBuilder:
        return BulkEntityBuilder(self._ptr.bulk_entity_builder(count))

    def bulk_delete(self, entity_ids: npt.ArrayLike):
        """Deletes all entities in the given uint64 array of entity IDs."""
        ids = np.ascontiguousarray(entity_ids, dtype=np.uint64).ravel()
        self._ptr.bulk_delete(ids)

    def bulk_add(self, entity_ids: npt.ArrayLike, component: Union[Entity, Pair, int]):
        """Adds a component, tag, or pair to all entities in entity_ids."""
        ids = np.ascontiguousarray(entity_ids, dtype=np.uint64).ravel()
        self._ptr.bulk_add(ids, int(component))

    def bulk_remove(self, entity_ids: npt.ArrayLike, component: Union[Entity, Pair, int]):
        """Removes a component, tag, or pair from all entities in entity_ids."""
        ids = np.ascontiguousarray(entity_ids, dtype=np.uint64).ravel()
        self._ptr.bulk_remove(ids, int(component))

    def bulk_has(self, entity_ids: npt.ArrayLike, component: Union[Entity, Pair, int]) -> np.ndarray:
        """Returns a boolean NumPy array indicating which entities have component."""
        ids = np.ascontiguousarray(entity_ids, dtype=np.uint64).ravel()
        return self._ptr.bulk_has(ids, int(component))

    def bulk_set(self, entity_ids: npt.ArrayLike, component: Component, data: npt.ArrayLike):
        """Sets component data for all entities in entity_ids in a single C++ loop."""
        ids = np.ascontiguousarray(entity_ids, dtype=np.uint64).ravel()
        arr = np.asarray(data)
        if arr.dtype != component.dtype:
            raise RuntimeError(
                f"bulk_set dtype mismatch for {component.name}: "
                f"expected {component.dtype}, got {arr.dtype}"
            )
        self._ptr.bulk_set(ids, component.ptr, _as_uint8_view(arr))

    def bulk_get(self, entity_ids: npt.ArrayLike, component: Component) -> np.ndarray:
        """Gathers component data for all entities in entity_ids into a NumPy array."""
        ids = np.ascontiguousarray(entity_ids, dtype=np.uint64).ravel()
        raw = self._ptr.bulk_get(ids, component.ptr)
        return component.create_view(raw)

    def pair(self, first: Entity, second: Entity) -> Pair:
        return Pair(self._ptr.pair(first.ptr, second.ptr), first, second)

    # ------------------------------------------------------------------
    # Lookups
    # ------------------------------------------------------------------
    def lookup(self, name: str) -> Optional[Entity]:
        if name in self._components:
            return self._components[name]
        ptr = self._ptr.lookup(name)
        return None if ptr.raw() == 0 else Entity(ptr)

    def lookup_path(self, name: str) -> Optional[Entity]:
        ptr = self._ptr.lookup_path(name)
        return None if ptr.raw() == 0 else Entity(ptr)

    def lookup_symbol(self, symbol: str) -> Optional[Entity]:
        ptr = self._ptr.lookup_symbol(symbol)
        return None if ptr.raw() == 0 else Entity(ptr)

    def lookup_by_id(self, eid: int) -> Union[Entity, Pair]:
        raw_id = self._ptr.lookup_by_id(int(eid))
        if raw_id.is_pair():
            relation = self.lookup_by_id(raw_id.first().raw())
            obj = self.lookup_by_id(raw_id.second().raw())
            return Pair(raw_id, relation, obj)
        e = raw_id.as_entity()
        name = e.name()
        if name in self._components:
            return self._components[name]
        return Entity(e)

    # ------------------------------------------------------------------
    # Components & Tags
    # ------------------------------------------------------------------
    def component(
        self,
        name: str,
        dtype: npt.DTypeLike,
        shape: ShapeLike = 1,
    ) -> Component:
        """
        Creates or retrieves a component backed by a NumPy dtype and shape.
        """
        if name in self._components:
            return self._components[name]
        dtype = np.dtype(dtype)
        shape_tuple = (shape,) if isinstance(shape, int) else tuple(shape)
        nbytes = int(np.prod(shape_tuple)) * dtype.itemsize
        raw_component = self._ptr.component(name, nbytes, dtype.alignment)
        c = Component(raw_component, dtype, shape_tuple)
        self._components[name] = c
        return c

    def component_from_example(self, name: str, example: npt.ArrayLike) -> Component:
        """
        Creates or retrieves a component matching the dtype and shape of an
        example NumPy array.
        """
        if name in self._components:
            return self._components[name]
        arr = np.asarray(example)
        raw_component = self._ptr.component(
            name, arr.nbytes, arr.dtype.alignment
        )
        c = Component(raw_component, arr.dtype, arr.shape)
        self._components[name] = c
        return c

    def tag(self, name: str) -> Entity:
        """Creates a zero-sized tag entity."""
        return Entity(self._ptr.tag(name))

    # ------------------------------------------------------------------
    # Queries, Filters, Iteration, Systems, Observers
    # ------------------------------------------------------------------
    def filter_builder(self, *args, **kwargs) -> FilterBuilder:
        return FilterBuilder(self, *args, **kwargs)

    def query_builder(self, *args, **kwargs) -> QueryBuilder:
        return QueryBuilder(self, *args, **kwargs)

    def system_builder(self, *args, **kwargs) -> SystemBuilder:
        return SystemBuilder(self, *args, **kwargs)

    def observer_builder(self, *args, **kwargs) -> ObserverBuilder:
        return ObserverBuilder(self, *args, **kwargs)

    def each(self, term: Union[str, Component, Entity, Pair, Term]) -> Iter:
        """
        Iterates over all entities matching a single component, tag, or pair.
        """
        if isinstance(term, str):
            comp = self._components.get(term, None)
            if comp is None:
                ent = self.lookup(term)
                if ent is None:
                    raise RuntimeError(
                        f"Attempting to iterate over {term!r} but component/entity does not exist."
                    )
                comp = ent
            eid = comp.ptr.raw()
        elif isinstance(term, Term):
            eid = term.ptr.id
            comp = self.lookup_by_id(eid)
        else:
            eid = term.ptr.raw()
            comp = term

        raw_iter = self._ptr.each_id(eid)
        return Iter(raw_iter, self, [ComponentEntry(comp, 0)])

    def children(self, parent: Entity) -> Iter:
        """Iterates over the direct children of a parent entity."""
        return Iter(self._ptr.children(parent.ptr), self)

    # ------------------------------------------------------------------
    # Singletons
    # ------------------------------------------------------------------
    def set(self, component: Union[str, Component], data: np.ndarray) -> 'World':
        arr = np.asarray(data)
        if isinstance(component, str):
            name = component
            comp = self._components.get(name, None)
            if comp is None:
                comp = self.component_from_example(name, arr)
        else:
            comp = component
        if arr.dtype != comp.dtype:
            raise RuntimeError(
                f"Attempting to set singleton {comp.name} of dtype {comp.dtype} "
                f"to value with dtype {arr.dtype}"
            )
        self._ptr.set(comp.ptr, _as_uint8_view(arr))
        return self

    def get(self, component: Union[str, Component]) -> Optional[np.ndarray]:
        if isinstance(component, str):
            name = component
            comp = self._components.get(name, None)
            if comp is None:
                raise RuntimeError(
                    f"Attempting to get singleton {name!r} which does not exist."
                )
        else:
            comp = component
        raw = self._ptr.get(comp.ptr)
        if raw is None:
            return None
        return comp.create_view(raw, guard_of(self._ptr))[0]

    def has(self, component: Union[str, Component, Entity]) -> bool:
        if isinstance(component, str):
            comp = self.lookup(component)
            if comp is None:
                return False
        else:
            comp = component
        return comp.has(comp)

    def remove(self, component: Union[str, Component, Entity]) -> 'World':
        if isinstance(component, str):
            comp = self.lookup(component)
            if comp is None:
                return self
        else:
            comp = component
        comp.remove(comp)
        return self

    # ------------------------------------------------------------------
    # Staging / Readonly / Deferred Execution
    # ------------------------------------------------------------------
    def readonly_begin(self, multi_threaded: bool = False) -> bool:
        return self._ptr.readonly_begin(multi_threaded)

    def readonly_end(self):
        self._ptr.readonly_end()

    @property
    def is_readonly(self) -> bool:
        return self._ptr.is_readonly()

    def merge(self):
        self._ptr.merge()

    def stage(self, stage_id: int = 0) -> 'World':
        return World(_raw_ptr=self._ptr.get_stage(stage_id), _components=self._components)

    @property
    def stage_count(self) -> int:
        return self._ptr.get_stage_count()

    def set_stage_count(self, stages: int):
        self._ptr.set_stage_count(stages)

    @property
    def is_stage(self) -> bool:
        return self._ptr.is_stage()

    @contextmanager
    def defer(self):
        """
        Context manager that puts the world in readonly mode and yields a stage
        for deferred structural mutations, flushing all commands on exit.
        """
        self.readonly_begin(False)
        try:
            yield self.stage(0)
        finally:
            self.readonly_end()

    # ------------------------------------------------------------------
    # Scopes
    # ------------------------------------------------------------------
    def set_scope(self, scope: Optional[Entity]) -> Entity:
        if scope is None:
            prev = self._ptr.set_scope(Entity(self._ptr.lookup_by_id(0).as_entity()).ptr)
        else:
            prev = self._ptr.set_scope(scope.ptr)
        return Entity(prev)

    def get_scope(self) -> Optional[Entity]:
        e = self._ptr.get_scope()
        return Entity(e) if e.raw() else None

    @contextmanager
    def scope(self, scope_entity: Entity):
        """Context manager that temporarily sets the world's active scope."""
        prev = self._ptr.set_scope(scope_entity.ptr)
        try:
            yield scope_entity
        finally:
            self._ptr.set_scope(prev)

    # ------------------------------------------------------------------
    # Bulk world operations & preallocation
    # ------------------------------------------------------------------
    def delete_with(self, id_or_entity: Union[Entity, Pair, int]):
        self._ptr.delete_with(int(id_or_entity))

    def remove_all(self, id_or_entity: Union[Entity, Pair, int]):
        self._ptr.remove_all(int(id_or_entity))

    def count(self, id_or_entity: Union[Entity, Pair, int]) -> int:
        return self._ptr.count_id(int(id_or_entity))

    def dim(self, entity_count: int):
        """Preallocates memory in the entity index for entity_count entities."""
        self._ptr.dim(entity_count)

    # ------------------------------------------------------------------
    # Pipeline / Progress / Timing / Events
    # ------------------------------------------------------------------
    def progress(self, delta_time: float = 0.0) -> bool:
        return self._ptr.progress(float(delta_time))

    def run_system(self, system: Entity, delta_time: float = 0.0):
        self._ptr.run_system(system.ptr, float(delta_time))

    def set_pipeline(self, pipeline: Entity):
        self._ptr.set_pipeline(pipeline.ptr)

    def get_pipeline(self) -> Entity:
        return Entity(self._ptr.get_pipeline())

    def set_target_fps(self, fps: float):
        self._ptr.set_target_fps(float(fps))

    def set_time_scale(self, scale: float):
        self._ptr.set_time_scale(float(scale))

    def quit(self):
        self._ptr.quit()

    @property
    def should_quit(self) -> bool:
        return self._ptr.should_quit()

    @property
    def tick(self) -> int:
        return self._ptr.get_tick()

    @property
    def delta_time(self) -> float:
        return self._ptr.delta_time()

    def info(self) -> dict:
        return self._ptr.info()

    def emit(
        self,
        event: Entity,
        entity: Entity,
        component: Optional[Union[Entity, Pair, int]] = None,
    ):
        cid = int(component) if component is not None else 0
        self._ptr.emit(event.ptr.raw(), cid, entity.ptr)

    # ------------------------------------------------------------------
    # JSON serialization
    # ------------------------------------------------------------------
    def to_json(self) -> str:
        return self._ptr.to_json()

    def from_json(self, json_str: str):
        self._ptr.from_json(json_str)
