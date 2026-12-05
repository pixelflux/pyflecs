from . import _flecs
from ._component import Component
from ._entity import BulkEntityBuilder, Entity, Pair, Type
from ._filter import Filter, FilterBuilder, FilterIter
from ._query import (
    CacheKind,
    InOut,
    Iter,
    ObserverBuilder,
    Oper,
    Query,
    QueryBuilder,
    QueryFlag,
    SystemBuilder,
    Term,
    Traverse,
)
from ._table import Table
from ._view import ComponentView, StaleViewError
from ._world import World

FLECS_VERSION = (
    _flecs.FLECS_VERSION_MAJOR,
    _flecs.FLECS_VERSION_MINOR,
    _flecs.FLECS_VERSION_PATCH,
)

__all__ = [
    "FLECS_VERSION",
    "World",
    "Entity",
    "Component",
    "Pair",
    "Type",
    "Table",
    "ComponentView",
    "StaleViewError",
    "BulkEntityBuilder",
    "Term",
    "Iter",
    "FilterIter",
    "Query",
    "QueryBuilder",
    "Filter",
    "FilterBuilder",
    "SystemBuilder",
    "ObserverBuilder",
    "InOut",
    "Oper",
    "CacheKind",
    "QueryFlag",
    "Traverse",
]
