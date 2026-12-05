"""
Provides access to Flecs tables (archetypes).
"""
from typing import Optional, Union, TYPE_CHECKING
import numpy as np

from ._entity import Entity, Pair, Type
from ._view import guard_of

if TYPE_CHECKING:
    from ._component import Component


class Table:
    """
    Wraps a Flecs ecs_table_t* for archetype inspection and direct zero-copy
    column access.
    """
    def __init__(self, ptr):
        self._ptr = ptr

    @property
    def ptr(self):
        return self._ptr

    @property
    def is_valid(self) -> bool:
        return self._ptr.is_valid()

    @property
    def count(self) -> int:
        return self._ptr.count()

    def __len__(self) -> int:
        return self._ptr.count()

    @property
    def type(self) -> Type:
        return Type(self._ptr.type())

    def has(self, item: Union[Entity, Pair]) -> bool:
        return self._ptr.has_id(item.ptr.raw())

    def column_index(self, item: Union[Entity, Pair]) -> int:
        return self._ptr.get_column_index(item.ptr.raw())

    def column(self, component: 'Component') -> Optional[np.ndarray]:
        """
        Returns a zero-copy NumPy view of the entire column for the given
        component, or None if the table does not contain the component.
        """
        raw = self._ptr.column(component.ptr)
        if raw is None:
            return None
        return component.create_view(raw, guard_of(self._ptr))

    def __str__(self) -> str:
        return self._ptr.str()

    def __repr__(self) -> str:
        return f"Table({self._ptr.str()})"
