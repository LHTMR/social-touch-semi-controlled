"""A small bounded cache of loaded blocks: the shown block and its neighbours (no Qt)."""

from __future__ import annotations

from typing import Any, Optional


class BlockCache:
    """Keeps the entries within ``neighbours`` positions of the shown block, drops the rest.

    Bounds memory to ``2 * neighbours + 1`` blocks (the current, the previous and
    the next one for ``neighbours=1``).
    """

    def __init__(self, neighbours: int = 1) -> None:
        if neighbours < 0:
            raise ValueError("neighbours must be >= 0")
        self._neighbours = neighbours
        self._items: dict[int, Any] = {}

    def get(self, index: int) -> Optional[Any]:
        return self._items.get(index)

    def put(self, index: int, value: Any) -> None:
        self._items[index] = value

    def trim(self, centre: int) -> None:
        for key in [k for k in self._items if abs(k - centre) > self._neighbours]:
            del self._items[key]

    def keys(self) -> list:
        return sorted(self._items)

    def __len__(self) -> int:
        return len(self._items)
