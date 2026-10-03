"""Opaque identifier types used across core/model and app/commands."""

from __future__ import annotations

from typing import NewType

LaneId = NewType("LaneId", str)
BlockId = NewType("BlockId", str)
