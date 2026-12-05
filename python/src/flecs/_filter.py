"""
Backwards-compatible Filter / FilterBuilder wrappers backed by Flecs 4.2
uncached queries (CacheKind.NoCache).
"""
from ._query import (
    CacheKind,
    ComponentEntry,
    EntitiesIter,
    FilterIter,
    Iter,
    Query,
    QueryBuilder,
    Term,
)

Filter = Query


class FilterBuilder(QueryBuilder):
    """
    Builder for an uncached Flecs 4.2 query (equivalent to Flecs v3 filters).
    """
    def __init__(self, world, *args, **kwargs):
        kwargs.setdefault("cache_kind", CacheKind.NoCache)
        super().__init__(world, *args, **kwargs)
