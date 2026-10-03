"""``app/output_preview.py`` (prompt8.md タスク2).

Qt を一切 import しない — ``ThumbnailCache`` の値型がジェネリックなのは
まさにこれを可能にするためで、ここでは ``QPixmap`` の代わりに ``object()``
を焼いている。
"""

from __future__ import annotations

import numpy as np
import pytest

from src.seisbricks.app.output_preview import (
    AnalysisPreviewSource,
    OutputPreviewSource,
    StaticPreviewSource,
    ThumbnailCache,
    frame_content_key,
    frame_identity,
    revision_of,
)
from src.seisbricks.app.section_frame import SectionFrame
from src.seisbricks.app.section_frame import content_key as section_content_key
from src.seisbricks.app.waveform_frame import WaveformFrame
from src.seisbricks.core.model.ids import LaneId

LANE = LaneId("lane-1")


def _frame(values: np.ndarray | None = None, title: str = "shot1 [Y] raw"):
    if values is None:
        values = np.array([[0.0, 1.0, 0.0, -1.0], [0.0, 0.5, 0.0, -0.5]])
    return WaveformFrame(
        values=values,
        t_sec=np.array([0.0, 0.001, 0.002, 0.003]),
        spacing_array=np.array([0.0, 1.0]),
        interval=1.0,
        source_x=0.5,
        horizontal="s",
        title=title,
        name="shot1",
        axis="y",
        analysis="raw",
    )


class _Counter:
    """A factory that records how often it actually rasterized."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> object:
        self.calls += 1
        return object()


# ------------------------------------------------------------- cache hits
def test_same_frame_and_size_is_not_rasterized_twice():
    cache: ThumbnailCache[object] = ThumbnailCache()
    frame = _frame()
    factory = _Counter()

    first = cache.get_or_create(
        lane_id=LANE, frame=frame, size=(168, 76), factory=factory
    )
    second = cache.get_or_create(
        lane_id=LANE, frame=frame, size=(168, 76), factory=factory
    )

    assert first is second
    assert factory.calls == 1
    assert (cache.hits, cache.misses) == (1, 1)


def test_an_equal_but_distinct_frame_object_still_hits():
    """``build_waveform_frame`` は毎回新しいオブジェクトを作るので、
    ``id()`` で鍵にすると 30 列すべてが毎回ミスする。"""
    cache: ThumbnailCache[object] = ThumbnailCache()
    factory = _Counter()

    cache.get_or_create(lane_id=LANE, frame=_frame(), size=(168, 76), factory=factory)
    cache.get_or_create(lane_id=LANE, frame=_frame(), size=(168, 76), factory=factory)

    assert factory.calls == 1


def test_changed_contents_make_a_new_entry():
    cache: ThumbnailCache[object] = ThumbnailCache()
    factory = _Counter()
    other = np.array([[0.0, 2.0, 0.0, -2.0], [0.0, 0.5, 0.0, -0.5]])

    cache.get_or_create(lane_id=LANE, frame=_frame(), size=(168, 76), factory=factory)
    cache.get_or_create(
        lane_id=LANE, frame=_frame(other), size=(168, 76), factory=factory
    )

    assert factory.calls == 2
    assert len(cache) == 2


def test_a_different_size_or_lane_makes_a_new_entry():
    cache: ThumbnailCache[object] = ThumbnailCache()
    factory = _Counter()
    frame = _frame()

    cache.get_or_create(lane_id=LANE, frame=frame, size=(168, 76), factory=factory)
    cache.get_or_create(lane_id=LANE, frame=frame, size=(168, 90), factory=factory)
    cache.get_or_create(
        lane_id=LaneId("lane-2"), frame=frame, size=(168, 76), factory=factory
    )

    assert factory.calls == 3


def test_lru_drops_the_oldest_entry_first():
    cache: ThumbnailCache[object] = ThumbnailCache(max_entries=2)
    frame = _frame()
    for index in range(3):
        cache.get_or_create(
            lane_id=LaneId(f"lane-{index}"),
            frame=frame,
            size=(168, 76),
            factory=lambda: object(),
        )

    assert len(cache) == 2
    lanes = [key[0] for key in cache.keys()]
    assert lanes == ["lane-1", "lane-2"]  # lane-0 が落ちる


def test_reading_an_entry_makes_it_the_most_recently_used():
    cache: ThumbnailCache[object] = ThumbnailCache(max_entries=2)
    frame = _frame()
    for index in range(2):
        cache.get_or_create(
            lane_id=LaneId(f"lane-{index}"),
            frame=frame,
            size=(168, 76),
            factory=lambda: object(),
        )
    # lane-0 を触ってから 3 本目を入れると、落ちるのは lane-1 の側。
    cache.get_or_create(
        lane_id=LaneId("lane-0"), frame=frame, size=(168, 76), factory=lambda: object()
    )
    cache.get_or_create(
        lane_id=LaneId("lane-2"), frame=frame, size=(168, 76), factory=lambda: object()
    )

    assert [key[0] for key in cache.keys()] == ["lane-0", "lane-2"]


def test_max_entries_must_be_positive():
    with pytest.raises(ValueError):
        ThumbnailCache(max_entries=0)


# -------------------------------------------------------------- identity
def test_revision_wins_over_the_content_hash():
    """executor の fingerprint があるなら、サンプルを hash し直さない。"""
    frame = _frame()
    assert frame_identity(frame, "fp-abc") == "fp-abc"
    assert frame_identity(frame) == frame_content_key(frame)


def test_the_revision_is_what_the_cache_keys_on():
    cache: ThumbnailCache[object] = ThumbnailCache()
    factory = _Counter()
    changed = np.array([[9.0, 1.0, 0.0, -1.0], [0.0, 0.5, 0.0, -0.5]])

    # 中身が違っても revision が同じなら同じエントリ (fingerprint が
    # 一致するなら、それは executor が「同じ結果」と言っている)。
    cache.get_or_create(
        lane_id=LANE, frame=_frame(), size=(1, 1), factory=factory, revision="fp-1"
    )
    cache.get_or_create(
        lane_id=LANE,
        frame=_frame(changed),
        size=(1, 1),
        factory=factory,
        revision="fp-1",
    )
    assert factory.calls == 1

    cache.get_or_create(
        lane_id=LANE, frame=_frame(), size=(1, 1), factory=factory, revision="fp-2"
    )
    assert factory.calls == 2


def test_content_key_is_stable_and_covers_shape_dtype_and_bytes():
    assert frame_content_key(_frame()) == frame_content_key(_frame())
    assert frame_content_key(_frame()) != frame_content_key(_frame(title="別タイトル"))

    wide = np.zeros((2, 4))
    tall = np.zeros((2, 4), dtype=np.float32)
    assert frame_content_key(_frame(wide)) != frame_content_key(_frame(tall))


# ---------------------------------------------------------------- source
def test_static_source_satisfies_the_protocol_and_defaults_to_loading():
    source = StaticPreviewSource()
    assert isinstance(source, OutputPreviewSource)
    assert source.frame_for(LANE) is None
    assert source.state_for(LANE) == "loading"

    source.set_frame(LANE, _frame())
    assert source.state_for(LANE) == "ready"
    assert revision_of(source, LANE) is None  # revision を持たない source


# ============ prompt21: 断面プレビューが同じキャッシュに乗る (v5 p.2) ============
BLOCK = "blk-analysis-1"


def _section(values: np.ndarray | None = None, **kwargs) -> SectionFrame:
    if values is None:
        values = np.array([[120.0, 240.0, np.nan], [300.0, 360.0, 480.0]])
    defaults = dict(x=np.arange(3.0), y=np.arange(2.0), values=values)
    defaults.update(kwargs)
    return SectionFrame(**defaults)


def test_the_cache_keys_a_section_frame_on_its_own_content():
    """``frame_identity`` が型で分岐する —— 呼び手が revision を渡し忘れても
    ``WaveformFrame`` のハッシュを試して落ちたりしない。"""
    assert frame_identity(_section()) == section_content_key(_section())
    assert frame_identity(_section()) != frame_identity(
        _section(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    )


def test_the_cache_works_with_a_block_id_as_its_first_key_element():
    """回帰: キーの第 1 要素は ``str`` なので ``BlockId`` もそのまま入る。"""
    cache: ThumbnailCache[object] = ThumbnailCache()
    factory = _Counter()

    first = cache.get_or_create(
        lane_id=BLOCK, frame=_section(), size=(168, 140), factory=factory
    )
    second = cache.get_or_create(
        lane_id=BLOCK, frame=_section(), size=(168, 140), factory=factory
    )

    assert first is second
    assert factory.calls == 1
    assert cache.hits == 1 and cache.misses == 1


def test_a_changed_section_misses_and_a_changed_size_misses():
    cache: ThumbnailCache[object] = ThumbnailCache()
    factory = _Counter()

    cache.get_or_create(lane_id=BLOCK, frame=_section(), size=(168, 140), factory=factory)
    cache.get_or_create(
        lane_id=BLOCK,
        frame=_section(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])),
        size=(168, 140),
        factory=factory,
    )
    cache.get_or_create(lane_id=BLOCK, frame=_section(), size=(84, 70), factory=factory)

    assert factory.calls == 3


def test_two_analyses_with_the_same_section_do_not_share_an_entry():
    """鍵の第 1 要素が効いていること —— 別の解析は別のエントリ。"""
    cache: ThumbnailCache[object] = ThumbnailCache()
    factory = _Counter()

    a = cache.get_or_create(lane_id="blk-a", frame=_section(), size=(10, 10), factory=factory)
    b = cache.get_or_create(lane_id="blk-b", frame=_section(), size=(10, 10), factory=factory)

    assert a is not b
    assert factory.calls == 2


def test_waveform_frames_still_key_the_way_they_did():
    """回帰: 波形サムネイル側の振る舞いは 1 つも変わっていない。"""
    cache: ThumbnailCache[object] = ThumbnailCache()
    factory = _Counter()

    first = cache.get_or_create(lane_id=LANE, frame=_frame(), size=(168, 76), factory=factory)
    second = cache.get_or_create(lane_id=LANE, frame=_frame(), size=(168, 76), factory=factory)

    assert first is second and factory.calls == 1
    assert frame_identity(_frame()) == frame_content_key(_frame())


def test_the_analysis_preview_protocol_is_structural():
    """``GroupController`` を import せずに満たせること (テスト用の替え玉)。"""

    class _Source:
        def section_frame_for(self, block_id: str):
            return _section() if block_id == BLOCK else None

        def preview_state_for(self, block_id: str):
            return "ready" if block_id == BLOCK else "loading"

    source = _Source()
    assert isinstance(source, AnalysisPreviewSource)
    assert source.section_frame_for(BLOCK) is not None
    assert source.section_frame_for("other") is None
    assert source.preview_state_for("other") == "loading"


def test_invalid_is_one_of_the_preview_states():
    """v6 p.1: 「結果はあるが描ける軸が無い」= ⚠。

    ``loading`` (まだ結果が無い) とは別の状態である —— 混ぜると
    永久に回り続ける ⟳ になって理由が何も伝わらない。
    """
    from typing import get_args

    from src.seisbricks.app.output_preview import PreviewState

    assert set(get_args(PreviewState)) == {"loading", "ready", "stale", "invalid"}
