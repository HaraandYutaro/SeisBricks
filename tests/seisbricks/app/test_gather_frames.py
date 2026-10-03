"""GatherSeries / build_gather_series (prompt18 タスク2, v4 p.1-2).

Qt は要らない —— ``app/`` は GUI を知らない層で、ここで確かめるのは
「adapters の結果を duck typing で読み、1 target を 1 枚の
``WaveformFrame`` にする」という 1 本の変換だけである。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.seisbricks.app.gather_frames import (
    build_gather_series,
    format_target,
)

FS = 2000.0
N_SAMPLES = 32


def _result(targets=(-0.25, 0.0, 1.1875, 18.75), folds=(1, 3, 4, 2), **overrides):
    """``CmpGatherResult`` と同じ 7 属性を持つだけのオブジェクト.

    ``adapters`` を import しないのは意図的 —— 契約が属性名だけであること
    (duck typing) をテスト自身が体現する。
    """
    targets = np.asarray(targets, dtype=float)
    cmp = {
        float(target): np.arange(fold * N_SAMPLES, dtype=float).reshape(
            fold, N_SAMPLES
        )
        for target, fold in zip(targets, folds)
    }
    offsets = {
        float(target): np.arange(fold, dtype=float) * 0.5
        for target, fold in zip(targets, folds)
    }
    payload = dict(
        targets=targets,
        cmp=cmp,
        offsets=offsets,
        fs=FS,
        interval=0.5,
        axis="y",
        analysis_name="shot_CMP",
    )
    payload.update(overrides)
    return SimpleNamespace(**payload)


# ------------------------------------------------------------ duck typing
def test_build_gather_series_reads_the_seven_attribute_contract():
    series = build_gather_series(_result())

    assert series is not None
    assert series.count == 4
    assert series.axis == "y"
    assert series.analysis == "shot_CMP"
    np.testing.assert_allclose(series.targets, [-0.25, 0.0, 1.1875, 18.75])


@pytest.mark.parametrize(
    "missing", ["targets", "cmp", "offsets", "fs", "interval", "axis", "analysis_name"]
)
def test_an_object_missing_any_contract_attribute_is_not_previewable(missing):
    """欠けていれば ``None`` —— それが「プレビュー非対応」の判定そのもの."""
    payload = vars(_result()).copy()
    del payload[missing]
    assert build_gather_series(SimpleNamespace(**payload)) is None


def test_an_unrelated_result_object_is_not_previewable():
    assert build_gather_series({"section": np.zeros((2, 2))}) is None
    assert build_gather_series(None) is None


def test_targets_without_a_gather_are_dropped():
    result = _result()
    result.cmp.pop(1.1875)
    series = build_gather_series(result)

    assert series is not None
    np.testing.assert_allclose(series.targets, [-0.25, 0.0, 18.75])


def test_targets_are_sorted_and_deduplicated():
    result = _result(targets=(1.1875, -0.25, 1.1875, 0.0), folds=(4, 1, 4, 3))
    series = build_gather_series(result)

    assert series is not None
    np.testing.assert_allclose(series.targets, [-0.25, 0.0, 1.1875])


# ------------------------------------------------------------ フレーム
def test_frame_at_carries_that_targets_gather():
    result = _result()
    series = build_gather_series(result)

    frame = series.frame_at(2)  # 1.1875

    np.testing.assert_allclose(frame.values, result.cmp[1.1875])
    np.testing.assert_allclose(frame.spacing_array, result.offsets[1.1875])
    assert frame.values.shape == (4, N_SAMPLES)


def test_frame_time_axis_steps_by_one_over_fs():
    frame = build_gather_series(_result()).frame_at(0)

    assert frame.t_sec.shape == (N_SAMPLES,)
    assert frame.t_sec[0] == pytest.approx(0.0)
    assert np.diff(frame.t_sec) == pytest.approx(1.0 / FS)


def test_the_horizontal_axis_is_the_offset_not_a_line_coordinate():
    """確認事項(5): CMP ギャザーの横軸は測線上の位置ではない."""
    frame = build_gather_series(_result()).frame_at(1)

    assert frame.horizontal == "offset"
    assert frame.x_label == "オフセット [m]"
    assert frame.y_label == "時間 [s]"


def test_an_offset_array_of_the_wrong_length_falls_back_to_even_spacing():
    result = _result()
    result.offsets[0.0] = np.array([1.0])  # fold は 3
    frame = build_gather_series(result).frame_at(1)

    np.testing.assert_allclose(frame.spacing_array, [0.0, 0.5, 1.0])


# ------------------------------------------------------------ index と値
def test_index_of_nearest_snaps_on_an_unevenly_spaced_target_list():
    series = build_gather_series(_result())

    assert series.index_of_nearest(-10.0) == 0  # 左端の外
    assert series.index_of_nearest(-0.2) == 0
    assert series.index_of_nearest(0.4) == 1
    assert series.index_of_nearest(1.0) == 2
    assert series.index_of_nearest(9.0) == 2  # 1.1875 と 18.75 の間、近いのは左
    assert series.index_of_nearest(10.5) == 3
    assert series.index_of_nearest(1e6) == 3  # 右端の外


def test_clamp_keeps_the_index_inside_the_series():
    series = build_gather_series(_result())

    assert series.clamp(-5) == 0
    assert series.clamp(0) == 0
    assert series.clamp(3) == 3
    assert series.clamp(99) == 3


# ------------------------------------------------------------ 表示書式
def test_title_and_label_follow_the_mock():
    series = build_gather_series(_result())

    assert series.title_for(2) == "CMP target = 1.1875"
    assert series.label_for(2) == "CMP target (3/4)"  # 1 始まり
    assert series.label_for(0) == "CMP target (1/4)"
    assert series.label_for(3) == "CMP target (4/4)"
    assert series.frame_at(2).title == "CMP target = 1.1875"


@pytest.mark.parametrize(
    ("value", "text"),
    [(1.1875, "1.1875"), (-0.25, "-0.25"), (18.75, "18.75"), (2.0, "2"), (0.0, "0")],
)
def test_format_target_keeps_four_digits_and_drops_trailing_zeros(value, text):
    assert format_target(value) == text


def test_format_target_rounds_to_the_round_targets_default():
    """``cmp_gathering(round_targets=4)`` に合わせ、5 桁目は出さない."""
    assert format_target(1.18754321) == "1.1875"


# ------------------------------------------------------------ 遅延生成
def test_frames_are_built_lazily_and_the_recent_ones_are_reused():
    series = build_gather_series(_result())

    assert series.cached_indices == [], "開いた時点では 1 枚も作らない"
    first = series.frame_at(1)
    assert series.frame_at(1) is first, "同じ index は同じオブジェクト"
    series.frame_at(2)
    assert series.cached_indices == [1, 2]
    assert len(series.cached_indices) < series.count


def test_the_frame_cache_holds_only_the_recent_few():
    """81 target を送っても、持っているのは直近数枚だけ."""
    series = build_gather_series(
        _result(targets=tuple(float(i) for i in range(20)), folds=(2,) * 20)
    )
    for index in range(20):
        series.frame_at(index)

    assert len(series.cached_indices) <= 4
    assert series.cached_indices[-1] == 19


# ============ prompt22: CMP-CC も同じ 7 属性で読めること (v5 p.4)
def test_a_cmp_cc_shaped_result_opens_in_the_same_window():
    """``app/`` を 1 行も変えずに通ること = 契約が守られている証拠.

    ``adapters/group_ops.py::CmpCcResult`` は CC 固有の ``fold`` /
    ``meta`` / ``qc`` を足しているが、**7 属性の名前と意味は同じ**なので
    ``build_gather_series`` はそれと知らずに読める —— それが p.4 の
    「トレースの表示は、cmp 重合時の波形表示の形式を踏襲する」に対して
    新しい窓を 1 つも書かずに済む理由である。
    """
    cc = _result(
        targets=(0.88, 1.0, 5.38),
        folds=(12, 12, 12),
        analysis_name="filter(hp)_CMP-CC",
        # CC 固有の属性 —— 契約の外なので無視されるだけであること
        fold={0.88: np.ones(12), 1.0: np.ones(12), 5.38: np.ones(12)},
        meta={"lag_side": "causal"},
        qc={},
    )

    series = build_gather_series(cc, label="CMP-cc target")

    assert series is not None
    assert series.count == 3
    assert series.analysis == "filter(hp)_CMP-CC"
    frame = series.frame_at(0)
    assert frame.values.shape == (12, N_SAMPLES)
    # ラグは非負のみ (lag_side="causal") なので CMP 重合と同じ時間軸でよい
    assert frame.t_sec[0] == 0.0
    np.testing.assert_allclose(frame.t_sec[1] - frame.t_sec[0], 1.0 / FS)
    assert frame.horizontal == "offset"


def test_the_cmp_cc_label_reaches_the_title_and_the_scrollbar():
    """確認事項(4): CMP 重合のポップアップと同じタイトルにならないこと."""
    series = build_gather_series(_result(), label="CMP-cc target")
    default = build_gather_series(_result())

    assert series is not None and default is not None
    assert series.title_for(2) == "CMP-cc target = 1.1875"
    assert series.label_for(2) == "CMP-cc target (3/4)"
    assert default.title_for(2) == "CMP target = 1.1875", "prompt18 側は不変"
