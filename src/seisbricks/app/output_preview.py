"""Output-row preview plumbing (prompt8.md タスク2, UImodify_v1.pdf p.3).

Two Qt-free pieces the output row needs, kept in ``app/`` because
``GridStackView`` must not import :mod:`ui.controller`
(prompt8.md 前提コンテキスト) and ``app/`` must not import PySide6
(architecture_layers.svg):

* :class:`OutputPreviewSource` — the thin protocol the view is injected
  with. Whoever supplies previews only has to answer "what is this lane's
  chain output" and "is it current", which is exactly what a
  ``StudioController`` already knows and exactly what a test double can
  fake in four lines.
* :class:`AnalysisPreviewSource` — the same two questions asked per
  *group analysis* instead of per data column (prompt21, v5 p.2).
* :class:`ThumbnailCache` — an LRU keyed by *content*, not by object
  identity. ``GridStackView.rebuild()`` calls ``scene.clear()`` and builds
  brand new items every time the Document changes, so a cache living in an
  item would be thrown away on every edit; this one lives in the view (or
  the app layer) and survives. Its value type is a ``TypeVar`` so the
  rasterized ``QPixmap`` never has to be named down here.

Frame identity: the executor already computes a content-addressed
fingerprint for every lane's chain tip (``ExecutionResult.fingerprint``),
so a source that has one hands it over via :class:`RevisionedPreviewSource`
and the cache keys on that — no hashing of megabytes of samples per
refresh. :func:`frame_content_key` is the fallback for a frame that came
from somewhere without a fingerprint (a hand-built one in a test, say).
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from typing import Callable, Generic, Literal, Protocol, TypeVar, runtime_checkable

import numpy as np

from src.seisbricks.app.section_frame import SectionFrame
from src.seisbricks.app.section_frame import content_key as section_content_key
from src.seisbricks.app.waveform_frame import WaveformFrame
from src.seisbricks.core.model.ids import LaneId

PreviewState = Literal["loading", "ready", "stale", "invalid"]
"""What one output cell shows.

``loading``  — no frame yet: the ``[load]`` icon (p.3 の 3 列目).
``ready``    — the current chain output.
``stale``    — a *previous* chain output, dimmed, because a recompute is in
flight or the last one failed. stale-while-revalidate (prompt5 の確定挙動)
means this never falls back to ``loading``: a failure must not wipe a
waveform that is still the best answer available.
``invalid``  — 描ける軸が 1 本も無い: ⚠ (UImodify_v6.pdf p.1「万が一、
有効な axis がない場合、output には「⚠」のようなエラー明示アイコンを
表示して下さい」)。

``loading`` と ``invalid`` は**別の状態**である。``loading`` は
「まだ結果が無い」、``invalid`` は「結果はあるが描ける軸が無い」——
後者を ``loading`` に混ぜると、永久に回り続ける ⟳ になって理由が
何も伝わらない。
"""

DEFAULT_CACHE_ENTRIES = 96
"""Enough for ~30 columns at a few sizes without unbounded growth."""


@runtime_checkable
class OutputPreviewSource(Protocol):
    """What the output row needs to know, and nothing else."""

    def frame_for(self, lane_id: LaneId) -> WaveformFrame | None:
        """This lane's chain output, or ``None`` if it has never been run."""

    def state_for(self, lane_id: LaneId) -> PreviewState:
        """How current :meth:`frame_for`'s answer is."""


@runtime_checkable
class RevisionedPreviewSource(OutputPreviewSource, Protocol):
    """A source that can name its frames cheaply.

    Optional: :func:`revision_of` falls back to hashing the frame's own
    contents for a source that does not implement this.
    """

    def revision_for(self, lane_id: LaneId) -> str | None: ...


@runtime_checkable
class AnalysisPreviewSource(Protocol):
    """What the *analysis* preview needs to know (prompt21, v5 p.2).

    The same two questions :class:`OutputPreviewSource` asks, one axis over:
    that row is per data column, this one is per group analysis. Kept a
    separate protocol rather than a widened one because the two are answered
    by different objects — ``StudioController`` knows lanes, and
    ``GroupController`` knows analyses — and a single protocol would force
    each of them to stub the other's half.

    :meth:`section_frame_for` must **never run the analysis**: Group tools
    run only when ``Run`` is pressed (prompt6 の確定方針), and drawing a
    preview cannot be what pulls that trigger.
    """

    def section_frame_for(self, block_id: str) -> SectionFrame | None:
        """This analysis's result as a 2-D grid, or ``None`` if it has none
        (never run) or cannot be drawn as one (プレビュー非対応)."""

    def preview_state_for(self, block_id: str) -> PreviewState:
        """How current :meth:`section_frame_for`'s answer is."""


def revision_of(source: OutputPreviewSource, lane_id: LaneId) -> str | None:
    """``source``'s revision for ``lane_id``, or ``None`` if it has none."""
    revision_for = getattr(source, "revision_for", None)
    if revision_for is None:
        return None
    return revision_for(lane_id)


def frame_content_key(frame: WaveformFrame) -> str:
    """A stable key derived from what the frame *contains*.

    ``id()`` will not do: ``build_waveform_frame`` mints a new object on
    every run, so identity-keying would miss every time even when the
    samples are bit-identical (which is the normal case — an edit to one
    lane leaves the other 29 alone). Shape + dtype + bytes of the three
    arrays, plus the title, is the whole of what ``render_thumbnail``
    draws.
    """
    digest = hashlib.blake2b(digest_size=16)
    for array in (frame.values, frame.t_sec, frame.spacing_array):
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.shape).encode("utf-8"))
        digest.update(str(contiguous.dtype).encode("utf-8"))
        digest.update(contiguous.tobytes())
    digest.update(frame.title.encode("utf-8"))
    digest.update(repr((frame.interval, frame.source_x)).encode("utf-8"))
    return digest.hexdigest()


def frame_identity(
    frame: WaveformFrame | SectionFrame, revision: str | None = None
) -> str:
    """``revision`` when the source has one, else a content hash.

    Dispatches on the frame type rather than making the caller remember to
    pass a revision for a :class:`SectionFrame`: forgetting would silently
    key every analysis preview on a ``WaveformFrame`` hash of attributes a
    section does not have, which is an ``AttributeError`` at best and a
    cache that never invalidates at worst.
    """
    if revision is not None:
        return revision
    if isinstance(frame, SectionFrame):
        return section_content_key(frame)
    return frame_content_key(frame)


V = TypeVar("V")

CacheKey = tuple[str, str, int, int]
"""``(lane_id または block_id, frame identity, width, height)``.

第 1 要素が ``str`` なので、解析ブロックの ``BlockId`` もそのまま入る
(prompt21: 断面プレビューは同じ ``ThumbnailCache`` を流用する)。"""


class ThumbnailCache(Generic[V]):
    """LRU of rasterized previews, keyed by lane + frame identity + size.

    Generic on the value so ``app/`` never names ``QPixmap``: the view
    hands in a factory that returns one and gets the same type back.
    """

    def __init__(self, max_entries: int = DEFAULT_CACHE_ENTRIES) -> None:
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1 (got {max_entries})")
        self.max_entries = max_entries
        self._entries: "OrderedDict[CacheKey, V]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(
        lane_id: LaneId | str,
        frame: WaveformFrame | SectionFrame,
        size: tuple[int, int],
        revision: str | None = None,
    ) -> CacheKey:
        width, height = size
        return (str(lane_id), frame_identity(frame, revision), int(width), int(height))

    def get(self, key: CacheKey) -> V | None:
        value = self._entries.get(key)
        if value is None:
            return None
        self._entries.move_to_end(key)
        return value

    def put(self, key: CacheKey, value: V) -> None:
        self._entries[key] = value
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)  # 一番古いものから落とす

    def get_or_create(
        self,
        *,
        lane_id: LaneId | str,
        frame: WaveformFrame | SectionFrame,
        size: tuple[int, int],
        factory: Callable[[], V],
        revision: str | None = None,
    ) -> V:
        """The cached raster for this (lane, frame, size), or a new one."""
        key = self.key(lane_id, frame, size, revision)
        cached = self.get(key)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        value = factory()
        self.put(key, value)
        return value

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def keys(self) -> list[CacheKey]:
        """Oldest first — the order entries are evicted in."""
        return list(self._entries)


class StaticPreviewSource:
    """A source backed by a plain dict. Test double and default for a view
    that wants an output row without a controller behind it."""

    def __init__(
        self,
        frames: dict[LaneId, WaveformFrame] | None = None,
        states: dict[LaneId, PreviewState] | None = None,
    ) -> None:
        self.frames: dict[LaneId, WaveformFrame] = dict(frames or {})
        self.states: dict[LaneId, PreviewState] = dict(states or {})

    def frame_for(self, lane_id: LaneId) -> WaveformFrame | None:
        return self.frames.get(LaneId(str(lane_id)))

    def state_for(self, lane_id: LaneId) -> PreviewState:
        lane_id = LaneId(str(lane_id))
        if lane_id not in self.frames:
            return "loading"
        return self.states.get(lane_id, "ready")

    def set_frame(
        self, lane_id: LaneId, frame: WaveformFrame, state: PreviewState = "ready"
    ) -> None:
        lane_id = LaneId(str(lane_id))
        self.frames[lane_id] = frame
        self.states[lane_id] = state
