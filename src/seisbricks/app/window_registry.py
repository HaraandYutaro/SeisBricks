"""WindowRegistry: lane/block -> open waveform window (prompt3.md タスク6).

The registry lives in ``app/`` because differential re-execution results are
routed here, and ``app/`` is the GUI-independent layer
(architecture_layers.svg: "Selection / ViewState / WindowRegistry"). It
therefore never imports PySide6: windows are held through the
``WaveformWindowHandle`` Protocol, which ``ui/output/waveform_window.py``
satisfies. That is also what makes the registry testable headlessly — a
plain object with the three methods stands in for a real window.

Why a registry at all: prompt3.md タスク6 requires that upstream edits
update the *same* window in place instead of spawning a new one, so a
result arriving for ``(lane, block)`` needs a way back to whichever window
is already showing that output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Protocol, runtime_checkable

from src.seisbricks.app.waveform_frame import WaveformFrame
from src.seisbricks.core.model.ids import BlockId, LaneId


@dataclass(frozen=True)
class WindowKey:
    """What a waveform window is showing.

    ``block_id is None`` means "this lane's chain tip" — the output after
    every block currently applied to the lane, which is what the MVP opens.
    Per-block taps (prompt4's block-level preview) get the block's id, and
    the two never collide.
    """

    lane_id: LaneId
    block_id: BlockId | None = None


@runtime_checkable
class WaveformWindowHandle(Protocol):
    """The bit of a waveform window that ``app/`` is allowed to know about."""

    def set_frame(self, frame: WaveformFrame) -> None:
        """Replace the displayed waveform *in place* (no new window)."""

    def set_stale(self, stale: bool) -> None:
        """Mark the currently displayed waveform as being recomputed.

        stale-while-revalidate (prompt3.md 前提コンテキスト): the old
        waveform must stay on screen while the new one is computed, so this
        may only change an indicator — never clear the plot.
        """

    def close(self) -> None: ...


class WindowRegistry:
    """``WindowKey`` -> handle, with cleanup for closed windows/removed lanes."""

    def __init__(self) -> None:
        self._windows: dict[WindowKey, WaveformWindowHandle] = {}

    def register(self, key: WindowKey, handle: WaveformWindowHandle) -> None:
        self._windows[key] = handle

    def unregister(self, key: WindowKey) -> WaveformWindowHandle | None:
        return self._windows.pop(key, None)

    def unregister_handle(self, handle: WaveformWindowHandle) -> list[WindowKey]:
        """Drop every key pointing at ``handle`` (a window was closed)."""
        removed = [k for k, h in self._windows.items() if h is handle]
        for key in removed:
            del self._windows[key]
        return removed

    def get(self, key: WindowKey) -> WaveformWindowHandle | None:
        return self._windows.get(key)

    def keys_for_lane(self, lane_id: LaneId) -> list[WindowKey]:
        return [k for k in self._windows if k.lane_id == lane_id]

    def handles_for_lane(self, lane_id: LaneId) -> list[WaveformWindowHandle]:
        return [h for k, h in self._windows.items() if k.lane_id == lane_id]

    def prune_lanes(self, live_lane_ids: set[LaneId]) -> list[WindowKey]:
        """Close and drop entries whose lane no longer exists.

        prompt3.md タスク6: "対象が消えたレーンのエントリも掃除する".
        """
        removed = [k for k in self._windows if k.lane_id not in live_lane_ids]
        for key in removed:
            handle = self._windows.pop(key)
            handle.close()
        return removed

    def set_stale(self, stale: bool, *, lane_ids: set[LaneId] | None = None) -> None:
        """Flag windows as recomputing; ``None`` means every open window."""
        for key, handle in self._windows.items():
            if lane_ids is None or key.lane_id in lane_ids:
                handle.set_stale(stale)

    def __contains__(self, key: object) -> bool:
        return key in self._windows

    def __iter__(self) -> Iterator[WindowKey]:
        return iter(dict(self._windows))

    def __len__(self) -> int:
        return len(self._windows)

    def items(self) -> list[tuple[WindowKey, WaveformWindowHandle]]:
        return list(self._windows.items())
