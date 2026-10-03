"""``app/section_frame.py`` (prompt21 タスク1, ``UImodify_v5.pdf`` p.2)。

Qt を一切要らない層。固定するのは 4 つ:

* **2 段の duck typing** —— ``RayleighRunResult`` 風 (``.section``) からも、
  ``Pseudo2DVsSection`` 風 (結果そのもの) からも同じ frame が出ること;
* **軸順の正規化** —— ``(K, Z)`` で来ても ``(Z, K)`` に直ること;
* **``None`` = プレビュー非対応** —— 属性が欠ける / 全 NaN / ``section`` が
  ``None``;
* **色域が 2–98 パーセンタイル** —— 外れ値 1 セルに引きずられないこと。
"""

from __future__ import annotations

import numpy as np
import pytest

from src.seisbricks.app.section_frame import (
    PERCENTILE_CLIP,
    SectionFrame,
    build_section_frame,
    content_key,
    write_section_csv,
)


class _Section:
    """``Pseudo2DVsSection`` の読まれる 3 属性だけを持つ替え玉。

    本物を import しないのは、``build_section_frame`` が duck typing しか
    していないことを**テスト側でも**言うため —— 本物を渡して通っても、
    それが「型で通った」のか「属性で通った」のか区別が付かない。
    """

    def __init__(self, cmpx, depthz, vsgrid) -> None:
        self.cmpx = np.asarray(cmpx, dtype=float)
        self.depthz = np.asarray(depthz, dtype=float)
        self.vsgrid = np.asarray(vsgrid, dtype=float)


class _RunResult:
    """``RayleighRunResult`` 風 —— 断面を ``section`` にぶら下げる。"""

    def __init__(self, section) -> None:
        self.section = section
        self.analysis_name = "Rayleigh Wave Inversion"


def _grid(n_z: int = 4, n_k: int = 6) -> np.ndarray:
    """``(Z, K)``。値が全部違うので、転置の取り違えが必ず見える。"""
    return 100.0 + np.arange(n_z * n_k, dtype=float).reshape(n_z, n_k)


# ------------------------------------------------------- 2 段の duck typing
def test_reads_a_pseudo_2d_section_directly():
    section = _Section(np.arange(6.0), np.arange(4.0), _grid())
    frame = build_section_frame(section, name="Rayleigh Wave Inversion")

    assert isinstance(frame, SectionFrame)
    assert frame.shape == (4, 6)
    assert frame.title == "Rayleigh Wave Inversion"
    np.testing.assert_allclose(frame.values, _grid())


def test_reads_a_run_result_through_its_section_attribute():
    """prompt20 の ``RayleighRunResult`` —— 1 段目で拾う。"""
    section = _Section(np.arange(6.0), np.arange(4.0), _grid())
    direct = build_section_frame(section)
    wrapped = build_section_frame(_RunResult(section))

    assert wrapped is not None and direct is not None
    np.testing.assert_allclose(wrapped.values, direct.values)
    np.testing.assert_allclose(wrapped.x, direct.x)
    np.testing.assert_allclose(wrapped.y, direct.y)


def test_a_run_result_whose_section_is_none_is_not_previewable():
    """``section is None`` は「断面は出ていない」(単一 target / LCI)。

    結果そのものを読み直しに行ってはいけない —— そこに断面が無いことは
    もう分かっている (``RayleighRunResult`` の契約)。
    """
    assert build_section_frame(_RunResult(None)) is None


# ------------------------------------------------------------- 軸順の正規化
def test_a_transposed_grid_is_normalized_to_z_by_k():
    """``(K, Z)`` で来ても ``(Z, K)`` になる (タスク1)。

    実物は ``Pseudo2DVsSection.__post_init__`` が ``(Z, K)`` を強制するが、
    読む相手は duck typing の相手であって本物とは限らない。
    """
    values = _grid(n_z=4, n_k=6)
    transposed = _Section(np.arange(6.0), np.arange(4.0), values.T)

    frame = build_section_frame(transposed)

    assert frame is not None
    assert frame.shape == (4, 6)
    np.testing.assert_allclose(frame.values, values)


def test_a_square_grid_is_read_as_z_by_k():
    """``Z == K`` は曖昧なので、契約どおり ``(Z, K)`` と読む。"""
    values = _grid(n_z=5, n_k=5)
    frame = build_section_frame(_Section(np.arange(5.0), np.arange(5.0), values))

    assert frame is not None
    np.testing.assert_allclose(frame.values, values)


def test_a_grid_matching_neither_orientation_is_not_previewable():
    assert build_section_frame(_Section(np.arange(6.0), np.arange(4.0), _grid(3, 7))) is None


# --------------------------------------------------- None = プレビュー非対応
@pytest.mark.parametrize("missing", ["cmpx", "depthz", "vsgrid"])
def test_a_missing_attribute_is_not_previewable(missing):
    section = _Section(np.arange(6.0), np.arange(4.0), _grid())
    delattr(section, missing)
    assert build_section_frame(section) is None


def test_an_object_with_none_of_the_attributes_is_not_previewable():
    """走時トモグラフィのように断面を返さない解析 —— 何も足さずに落ちる。"""
    assert build_section_frame(object()) is None
    assert build_section_frame(None) is None


def test_an_all_nan_section_is_not_previewable():
    """``sensitivitycutoff`` が全部を落とした断面は「絵にならない」。"""
    section = _Section(np.arange(6.0), np.arange(4.0), np.full((4, 6), np.nan))
    assert build_section_frame(section) is None


def test_an_empty_axis_is_not_previewable():
    section = _Section(np.array([]), np.arange(4.0), np.zeros((4, 0)))
    assert build_section_frame(section) is None


def test_zero_is_treated_as_missing_like_the_matplotlib_backend():
    """``_vs_section_impl`` は ``vsgrid[vsgrid == 0] = np.nan`` をする。

    同じ絵に見せる以上、同じところを欠測にする (受け入れ条件: 既存
    ``vs_section`` と同じ配色)。
    """
    values = _grid()
    values[1, 2] = 0.0
    frame = build_section_frame(_Section(np.arange(6.0), np.arange(4.0), values))

    assert frame is not None
    assert np.isnan(frame.values[1, 2])
    assert np.isfinite(frame.values[0, 0])


def test_a_section_that_is_only_zeros_is_not_previewable():
    section = _Section(np.arange(6.0), np.arange(4.0), np.zeros((4, 6)))
    assert build_section_frame(section) is None


# ------------------------------------------------------------ vmin / vmax
def test_levels_are_the_2_and_98_percentiles():
    values = _grid()
    frame = build_section_frame(_Section(np.arange(6.0), np.arange(4.0), values))

    assert frame is not None
    expected = np.percentile(values.ravel(), PERCENTILE_CLIP)
    assert frame.vmin == pytest.approx(expected[0])
    assert frame.vmax == pytest.approx(expected[1])


def test_one_outlier_cell_does_not_drag_the_color_range():
    """外れ値 1 セルで色が飛ばないこと —— これがパーセンタイルの理由。"""
    values = _grid(n_z=10, n_k=10)
    clean = build_section_frame(_Section(np.arange(10.0), np.arange(10.0), values.copy()))

    spiked = values.copy()
    spiked[0, 0] = 1.0e6
    dirty = build_section_frame(_Section(np.arange(10.0), np.arange(10.0), spiked))

    assert clean is not None and dirty is not None
    # 生の max なら 1e6 に飛ぶ。98 パーセンタイルなら元の断面のままに近い。
    assert dirty.vmax < 2.0 * clean.vmax
    assert dirty.vmax == pytest.approx(clean.vmax, rel=0.05)


def test_nan_cells_are_ignored_when_taking_the_percentiles():
    values = _grid()
    values[0, :] = np.nan
    frame = build_section_frame(_Section(np.arange(6.0), np.arange(4.0), values))

    assert frame is not None
    assert np.isfinite(frame.vmin) and np.isfinite(frame.vmax)


def test_levels_falls_back_to_the_finite_range_without_vmin_vmax():
    frame = SectionFrame(
        x=np.arange(3.0), y=np.arange(2.0), values=np.array([[1.0, np.nan, 3.0], [2.0, 4.0, 5.0]])
    )
    assert frame.levels == (1.0, 5.0)


def test_levels_never_returns_a_degenerate_range():
    """全部同じ値の断面でも ``vmax > vmin`` —— 割り算が 0 で落ちない。"""
    frame = SectionFrame(x=np.arange(3.0), y=np.arange(2.0), values=np.full((2, 3), 7.0))
    low, high = frame.levels
    assert high > low


# ------------------------------------------------------------ content_key
def test_content_key_is_stable_for_the_same_contents():
    a = build_section_frame(_Section(np.arange(6.0), np.arange(4.0), _grid()))
    b = build_section_frame(_Section(np.arange(6.0), np.arange(4.0), _grid()))

    assert a is not None and b is not None
    assert a is not b  # 別オブジェクト: id() で引いていたら必ず外れる
    assert content_key(a) == content_key(b)


def test_content_key_changes_when_one_cell_changes():
    values = _grid()
    a = build_section_frame(_Section(np.arange(6.0), np.arange(4.0), values))
    values[2, 3] += 1.0
    b = build_section_frame(_Section(np.arange(6.0), np.arange(4.0), values))

    assert a is not None and b is not None
    assert content_key(a) != content_key(b)


def test_content_key_changes_when_an_axis_changes():
    a = build_section_frame(_Section(np.arange(6.0), np.arange(4.0), _grid()))
    b = build_section_frame(_Section(np.arange(6.0) * 2.0, np.arange(4.0), _grid()))

    assert a is not None and b is not None
    assert content_key(a) != content_key(b)


def test_content_key_changes_with_the_labels_and_orientation():
    """ラベルと ``y_down`` も絵を変える —— 拡大窓の軸がそれを描く。"""
    base = SectionFrame(x=np.arange(3.0), y=np.arange(2.0), values=np.ones((2, 3)))
    assert content_key(base) != content_key(
        SectionFrame(x=base.x, y=base.y, values=base.values, y_down=False)
    )
    assert content_key(base) != content_key(
        SectionFrame(x=base.x, y=base.y, values=base.values, y_label="位相速度 [m/s]")
    )


# ------------------------------------------------------------ write_section_csv
def test_write_section_csv_writes_a_depth_by_cmp_grid_with_blank_missing_cells(
    tmp_path,
):
    frame = SectionFrame(
        x=np.array([0.0, 1.0, 2.0]),
        y=np.array([0.0, 5.0]),
        values=np.array([[1.0, np.nan, 3.0], [4.0, 5.0, 6.0]]),
    )
    path = tmp_path / "section.csv"

    write_section_csv(frame, str(path))

    rows = [line.split(",") for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows[0] == ["depth(m)", "0", "1", "2"]
    assert rows[1] == ["0", "1", "", "3"]  # 縦=depth の 1 行目、NaN は空セル
    assert rows[2] == ["5", "4", "5", "6"]
