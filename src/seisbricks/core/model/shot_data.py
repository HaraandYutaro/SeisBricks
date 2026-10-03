"""ShotDataRef: the read-only handle a Lane holds onto its source shot data.

This is a Protocol rather than a base class: any object that satisfies this
shape (existing loaders included, via adapters/ in a later prompt) can serve
as ``Lane.data`` without inheriting from anything defined here.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from src.seisbricks.core.model.geometry import SensorGeometry


@runtime_checkable
class ShotDataRef(Protocol):
    """A reference to one shot's data, decoupled from how it is loaded.

    ``fingerprint()`` must be a pure function of the referenced content: two
    refs pointing at the same underlying data (same values, same geometry)
    must return the same fingerprint, and it must change whenever either
    would change. The execution engine (prompt2) keys its cache on it.
    """

    def fingerprint(self) -> str: ...

    def load(self) -> Any: ...

    @property
    def geometry(self) -> SensorGeometry | None: ...
