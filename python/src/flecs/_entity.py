"""
Provides access to the flecs entity, type, pair, and bulk entity builder.
"""
from typing import TYPE_CHECKING, Optional, List, Union
import numpy as np

from ._view import guard_of

if TYPE_CHECKING:
    from ._component import Component


def _as_uint8_view(value: np.ndarray) -> np.ndarray:
    """Returns a 1-D C-contiguous uint8 view of any NumPy array."""
    arr = np.ascontiguousarray(value)
    return arr.reshape(-1).view(np.uint8)


class Type:
    """
    Provides a wrapper around ecs_type_t (the archetype/list of IDs on an entity).
    """
    def __init__(self, ptr):
        self._ptr = ptr

    @property
    def ids(self) -> List[int]:
        return self._ptr.ids()

    def __repr__(self) -> str:
        return self._ptr.string()

    def __str__(self) -> str:
        return self._ptr.string()

    def __len__(self) -> int:
        return self._ptr.length()

    def __eq__(self, other) -> bool:
        if isinstance(other, str):
            return str(self) == other
        if isinstance(other, Type):
            return self.ids == other.ids
        return NotImplemented


class Entity:
    """
    Provides a wrapper around the Flecs entity object.
    """
    def __init__(self, ptr):
        """
        Creates the entity wrapper. All entities must be created through the world.
        """
        self._ptr = ptr

    def destruct(self):
        self._ptr.destruct()

    def clear(self) -> 'Entity':
        self._ptr.clear()
        return self

    @property
    def ptr(self):
        return self._ptr

    @property
    def id(self) -> int:
        return self._ptr.raw()

    @property
    def is_alive(self) -> bool:
        return self._ptr.is_alive()

    @property
    def is_component(self) -> bool:
        return False

    @property
    def is_valid(self) -> bool:
        return self._ptr.is_valid()

    @property
    def type(self) -> Type:
        return Type(self._ptr.type())

    @property
    def name(self) -> str:
        return self._ptr.name()

    def set_name(self, name: str) -> 'Entity':
        self._ptr.set_name(name)
        return self

    @property
    def symbol(self) -> str:
        return self._ptr.symbol()

    def add(self, component: Union['Entity', 'Pair']) -> 'Entity':
        if isinstance(component, Pair):
            self._ptr.add_id(component.ptr.raw())
        else:
            self._ptr.add(component.ptr)
        return self

    def add_id(self, eid: int) -> 'Entity':
        self._ptr.add_id(eid)
        return self

    def set(self, component: 'Component', value: np.ndarray) -> 'Entity':
        arr = np.asarray(value)
        if arr.dtype != component.dtype:
            raise RuntimeError(
                f"Attempting to set component {component.name} "
                f"of dtype {component.dtype} to value with dtype {arr.dtype}"
            )
        if arr.nbytes != component.nbytes:
            raise RuntimeError(
                f"Attempting to set component {component.name} "
                f"of size {component.nbytes} bytes to value with {arr.nbytes} bytes"
            )
        self._ptr.set(component.ptr, _as_uint8_view(arr))
        return self

    def ensure(self, component: 'Component') -> Optional[np.ndarray]:
        raw = self._ptr.ensure(component.ptr)
        if raw is None:
            return None
        return component.create_view(raw, guard_of(self._ptr))[0]

    def modified(self, component: 'Entity') -> 'Entity':
        self._ptr.modified(component.ptr)
        return self

    def get(self, component: 'Component') -> Optional[np.ndarray]:
        raw = self._ptr.get(component.ptr)
        if raw is None:
            return None
        return component.create_view(raw, guard_of(self._ptr))[0]

    def remove(self, component: Union['Entity', 'Pair']) -> 'Entity':
        if isinstance(component, Pair):
            self._ptr.remove_id(component.ptr.raw())
        else:
            self._ptr.remove(component.ptr)
        return self

    def remove_id(self, eid: int) -> 'Entity':
        self._ptr.remove_id(eid)
        return self

    def has(self, component: Union['Entity', 'Pair']) -> bool:
        if isinstance(component, Pair):
            return self._ptr.has_id(component.ptr.raw())
        return self._ptr.has(component.ptr)

    def has_id(self, eid: int) -> bool:
        return self._ptr.has_id(eid)

    # Pairs
    def add_pair(self, first: 'Entity', second: 'Entity') -> 'Entity':
        self._ptr.add_pair(first.ptr, second.ptr)
        return self

    def remove_pair(self, first: 'Entity', second: 'Entity') -> 'Entity':
        self._ptr.remove_pair(first.ptr, second.ptr)
        return self

    def set_pair(self, first: 'Component', second: 'Entity',
                 value: np.ndarray) -> 'Entity':
        arr = np.asarray(value)
        comp = first if first.is_component else second
        if hasattr(comp, 'dtype') and arr.dtype != comp.dtype:
            raise RuntimeError(
                f"Attempting to set pair ({first.name}, {second.name}) "
                f"of dtype {comp.dtype} to value with dtype {arr.dtype}"
            )
        self._ptr.set_pair(first.ptr, second.ptr, _as_uint8_view(arr))
        return self

    def get_pair(self, first: 'Entity', second: 'Entity') -> Optional[np.ndarray]:
        raw = self._ptr.get_pair(first.ptr, second.ptr)
        if raw is None:
            return None
        comp = first if first.is_component else second
        if comp.is_component:
            return comp.create_view(raw, guard_of(self._ptr))[0]
        return raw

    def has_pair(self, first: 'Entity', second: 'Entity') -> bool:
        return self._ptr.has_pair(first.ptr, second.ptr)

    def target(self, first: 'Entity', index: int = 0) -> Optional['Entity']:
        e = self._ptr.target(first.ptr, index)
        return Entity(e) if e.raw() else None

    # Hierarchies
    @property
    def path(self) -> str:
        return self._ptr.path()

    def get_path(self, sep: str = ".", prefix: str = "") -> str:
        return self._ptr.path(sep, prefix)

    def add_child(self, child: 'Entity') -> 'Entity':
        self._ptr.add_child(child.ptr)
        return self

    def child_of(self, parent: 'Entity') -> 'Entity':
        self._ptr.child_of(parent.ptr)
        return self

    @property
    def parent(self) -> Optional['Entity']:
        p = self._ptr.parent()
        return Entity(p) if p.raw() else None

    def lookup(self, name: str) -> Optional['Entity']:
        e = self._ptr.lookup(name)
        return Entity(e) if e.raw() else None

    # Instancing / Prefabs
    def is_a(self, base: 'Entity') -> 'Entity':
        self._ptr.is_a(base.ptr)
        return self

    def auto_override(self, component: 'Entity') -> 'Entity':
        self._ptr.auto_override(component.ptr)
        return self

    # Enable / Disable
    def enable(self, component: Optional['Entity'] = None) -> 'Entity':
        if component is None:
            self._ptr.enable()
        else:
            self._ptr.enable_component(component.ptr)
        return self

    def disable(self, component: Optional['Entity'] = None) -> 'Entity':
        if component is None:
            self._ptr.disable()
        else:
            self._ptr.disable_component(component.ptr)
        return self

    @property
    def enabled(self) -> bool:
        return self._ptr.enabled()

    def is_enabled(self, component: Optional['Entity'] = None) -> bool:
        if component is None:
            return self._ptr.enabled()
        return self._ptr.is_enabled_component(component.ptr)

    # Cloning
    def clone(self, copy_value: bool = True) -> 'Entity':
        return Entity(self._ptr.clone(copy_value))

    # Serialization
    def to_json(self) -> str:
        return self._ptr.to_json()

    def from_json(self, json_str: str) -> 'Entity':
        self._ptr.from_json(json_str)
        return self

    def __repr__(self) -> str:
        n = self.name
        if n:
            return f"Entity({self._ptr.raw()}, name={n!r})"
        return f"Entity({self._ptr.raw()})"

    def __str__(self) -> str:
        return str(self._ptr.raw())

    def __int__(self) -> int:
        return self._ptr.raw()

    def __hash__(self) -> int:
        return hash(self._ptr.raw())

    def __eq__(self, other) -> bool:
        if isinstance(other, (Entity, Pair, int)):
            return int(self) == int(other)
        return False


class Pair:
    """
    Wraps a Flecs relationship pair (first, second).
    """
    def __init__(self, ptr, relation: Entity, obj: Entity):
        self._ptr = ptr
        self._relation = relation
        self._object = obj

    @property
    def ptr(self):
        return self._ptr

    @property
    def first(self) -> Entity:
        return self._relation

    @property
    def second(self) -> Entity:
        return self._object

    @property
    def relation(self) -> Entity:
        return self._relation

    @property
    def object(self) -> Entity:
        return self._object

    def __int__(self) -> int:
        return self._ptr.raw()

    def __hash__(self) -> int:
        return hash(self._ptr.raw())

    def __eq__(self, other) -> bool:
        if isinstance(other, (Pair, Entity, int)):
            return int(self) == int(other)
        return False

    def __repr__(self) -> str:
        return f"Pair({self._relation!r}, {self._object!r})"


class BulkEntityBuilder:
    """
    Provides a mechanism for creating entities in bulk with pre-populated
    NumPy component arrays and/or tags.
    """
    def __init__(self, ptr):
        self._ptr = ptr
        # Keep references to contiguous byte arrays alive until build() completes.
        self._buffers: List[np.ndarray] = []

    @property
    def count(self) -> int:
        return self._ptr.count()

    def add(self, component: Entity, data: Optional[np.ndarray] = None) -> 'BulkEntityBuilder':
        if data is None:
            self._ptr.add_tag(component.ptr.raw())
            return self
        arr = np.asarray(data)
        if component.is_component:
            if arr.dtype != component.dtype:
                raise RuntimeError(
                    f"Bulk add dtype mismatch for {component.name}: "
                    f"expected {component.dtype}, got {arr.dtype}"
                )
            expected_bytes = self.count * component.nbytes
            if arr.nbytes != expected_bytes:
                raise RuntimeError(
                    f"Bulk add size mismatch for {component.name}: "
                    f"expected {expected_bytes} bytes for {self.count} entities, "
                    f"got {arr.nbytes} bytes"
                )
        buf = _as_uint8_view(arr)
        self._buffers.append(buf)
        self._ptr.add(component.ptr, buf)
        return self

    def add_tag(self, tag: Union[Entity, Pair]) -> 'BulkEntityBuilder':
        self._ptr.add_tag(tag.ptr.raw())
        return self

    def build(self) -> List[Entity]:
        results = self._ptr.build()
        self._buffers.clear()
        return [Entity(val) for val in results]

    def build_ids(self) -> np.ndarray:
        ids = self._ptr.build_ids()
        self._buffers.clear()
        return np.asarray(ids, dtype=np.uint64)
