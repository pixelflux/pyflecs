"""
Provides access to the flecs component.
"""
from typing import Optional

import numpy as np
from numpy.typing import DTypeLike

from ._entity import Entity
from ._types import ShapeLike
from ._view import ComponentView, Guard


class Component(Entity):
    """
    Wraps a flecs component backed by a NumPy dtype and shape.
    """
    def __init__(self, ptr, dtype: DTypeLike, shape: ShapeLike):
        super().__init__(ptr)
        self._dtype = np.dtype(dtype)

        if isinstance(shape, int):
            shape = (shape,)
        else:
            shape = tuple(shape)
        self._shape = shape

        # Store the total bytes per component instance
        self._nbytes = int(np.prod(self._shape)) * self._dtype.itemsize

    @property
    def is_component(self) -> bool:
        return True

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    @property
    def shape(self) -> tuple:
        return self._shape

    @property
    def nbytes(self) -> int:
        return self._nbytes

    def create_view(self, buffer: np.ndarray, guard: Optional[Guard] = None) -> np.ndarray:
        """
        Creates a zero-copy view into the raw uint8 buffer matching the
        component's dtype and shape.

        Args:
            buffer: A 1-D uint8 numpy array of raw component bytes.
            guard: ``(generation function, generation)`` when ``buffer`` points into
                flecs storage: the result is then a ``ComponentView`` that raises
                once the world's structure changed.  ``None`` for owned buffers
                (``bulk_get`` results).

        Returns:
            A numpy array view with shape (num_elem, *self._shape) and
            dtype self._dtype.
        """
        if self._nbytes == 0 or buffer.nbytes == 0:
            return np.empty((0, *self._shape), dtype=self._dtype)
        num_elem = buffer.nbytes // self._nbytes
        new_shape = (num_elem, *self._shape)
        return ComponentView.wrap(buffer.view(self._dtype).reshape(new_shape), guard)
