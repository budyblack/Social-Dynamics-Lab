"""Generic keyed registry used for models, topologies and metrics."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """Ordered mapping ``key -> item`` populated through ``register``.

    Items must expose a ``key`` attribute. ``register`` returns its argument,
    so it can be used as a class decorator.
    """

    def __init__(self, kind: str) -> None:
        self._kind = kind
        self._items: dict[str, T] = {}

    def register(self, item: T) -> T:
        key = getattr(item, "key")
        if key in self._items:
            raise ValueError(f"Duplicate {self._kind} key '{key}'.")
        self._items[key] = item
        return item

    def get(self, key: str) -> T:
        try:
            return self._items[key]
        except KeyError:
            available = ", ".join(self._items)
            raise KeyError(f"Unknown {self._kind} '{key}'. Available: {available}.") from None

    def keys(self) -> list[str]:
        return list(self._items)

    def __contains__(self, key: object) -> bool:
        return key in self._items

    def __iter__(self) -> Iterator[T]:
        return iter(self._items.values())

    def __len__(self) -> int:
        return len(self._items)
