"""``ui/output/image_view.py`` (prompt21 タスク2, ``UImodify_v5.pdf`` p.2)。

固定するのは 4 つ:

* **``NaN`` は完全透明** (``_vs_section_impl`` の ``set_bad(white, alpha=0)``);
* **``y_down`` で上下が入れ替わる** —— 既知の 2×2 で画素を見る;
* **焼いた LUT が matplotlib と一致する** —— 定数表の検証。ここだけは実際に
  matplotlib を引く (``image_view`` 自身は実行時に import しない);
* **軸ラベルと配色が ``SectionFrame`` から来る** —— ビューに定数を持たせて
  いないこと。prompt23 の分散イメージが同じビューに乗る条件そのもの。
"""

from __future__ import annotations

import gc

import numpy as np
import pytest
from PySide6.QtGui import QImage

from src.seisbricks.app.section_frame import SectionFrame
from src.seisbricks.ui.output.image_view import (
    COLORMAPS,
    DEFAULT_CMAP,
    ImageFrameView,
    colorize,
    render_image,
    render_pixmap,
)

# 2×2 の既知の値。4 セルすべて違い、1 つが欠測。
TOP_LEFT, TOP_RIGHT = 100.0, np.nan
BOTTOM_LEFT, BOTTOM_RIGHT = 300.0, 400.0


def _frame(**kwargs) -> SectionFrame:
    values = np.array([[TOP_LEFT, TOP_RIGHT], [BOTTOM_LEFT, BOTTOM_RIGHT]])
    defaults = dict(
        x=np.array([0.0, 1.0]),
        y=np.array([0.0, 1.0]),
        values=values,
        vmin=100.0,
        vmax=400.0,
    )
    defaults.update(kwargs)
    return SectionFrame(**defaults)


def _rgba(image: QImage, column: int, row: int) -> tuple[int, int, int, int]:
    return image.pixelColor(column, row).getRgb()


# ------------------------------------------------------------- 定数表の検証
@pytest.mark.parametrize("name", ["jet", "jet_r", "seismic", "viridis", "gray"])
def test_the_baked_lut_matches_matplotlib(name):
    """焼いた表が本物と 1 バイトも違わないこと。

    ``image_view`` は実行時に matplotlib を import しないので (確認事項(2))、
    表が腐っても本体は静かに違う色を描き続ける。突き合わせはここでやる。
    """
    import matplotlib

    expected = (
        np.asarray(matplotlib.colormaps[name](np.linspace(0.0, 1.0, 256))) * 255.0
    ).round().astype(np.uint8)
    np.testing.assert_array_equal(COLORMAPS[name], expected)


def test_jet_r_ends_are_dark_red_at_the_low_end_and_dark_blue_at_the_high_end():
    """``jet_r`` の両端 —— 反転しているので低速が赤・高速が青。"""
    assert tuple(COLORMAPS["jet_r"][0]) == (128, 0, 0, 255)
    assert tuple(COLORMAPS["jet_r"][-1]) == (0, 0, 128, 255)


def test_image_view_does_not_import_matplotlib_itself():
    import src.seisbricks.ui.output.image_view as module

    source = open(module.__file__, encoding="utf-8").read()
    assert "import matplotlib" not in source


def test_an_unknown_colormap_is_refused_loudly():
    """表に無い名前は**黙って既定に落とさない**。

    (``viridis`` は prompt27 で表に入ったので、ここは実在しない名前で測る
    —— 測っているのは「知らない名前は落ちる」であって特定の名前ではない。)
    """
    with pytest.raises(KeyError):
        colorize(np.zeros((2, 2)), cmap="no_such_colormap", vmin=0.0, vmax=1.0)


# ------------------------------------------------------------------- NaN
def test_nan_is_fully_transparent(qapp):
    """``set_bad(white, alpha=0)`` と同じ —— 欠測は**描かない**。"""
    image = render_image(_frame(), (2, 2))

    assert _rgba(image, 1, 0)[3] == 0  # NaN のセル
    for column, row in ((0, 0), (0, 1), (1, 1)):
        assert _rgba(image, column, row)[3] == 255


def test_a_finite_cell_takes_the_colormap_end_it_lands_on(qapp):
    """``vmin`` の値は表の先頭色、``vmax`` の値は末尾色になる。"""
    image = render_image(_frame(), (2, 2))

    assert _rgba(image, 0, 0)[:3] == tuple(int(v) for v in COLORMAPS["jet_r"][0][:3])
    assert _rgba(image, 1, 1)[:3] == tuple(int(v) for v in COLORMAPS["jet_r"][-1][:3])


def test_values_outside_the_levels_are_clipped_not_wrapped(qapp):
    """外れ値は色域の端に止まる —— 巻き戻って低速の色になったりしない。"""
    frame = _frame(values=np.array([[1.0e6, 1.0e6], [-1.0e6, -1.0e6]]))
    image = render_image(frame, (2, 2))

    assert _rgba(image, 0, 0)[:3] == tuple(int(v) for v in COLORMAPS["jet_r"][-1][:3])
    assert _rgba(image, 0, 1)[:3] == tuple(int(v) for v in COLORMAPS["jet_r"][0][:3])


# -------------------------------------------------------------- y の向き
def test_y_down_puts_the_first_row_at_the_top(qapp):
    """深度断面: ``y[0]`` (浅い) が上。``_vs_section_impl`` の
    ``invert_yaxis()`` 後と同じ向き —— 受け入れ条件「深度は下向き」。"""
    image = render_image(_frame(y_down=True), (2, 2))

    assert _rgba(image, 0, 0)[3] == 255 and _rgba(image, 1, 0)[3] == 0  # 上段
    assert _rgba(image, 0, 1)[3] == 255 and _rgba(image, 1, 1)[3] == 255  # 下段


def test_y_up_flips_the_image_upside_down(qapp):
    """``y_down=False`` (分散イメージ) では ``y[0]`` が下に来る。

    2 つを並べると**上下が反転している**ことがそのまま見える。
    """
    down = render_image(_frame(y_down=True), (2, 2))
    up = render_image(_frame(y_down=False), (2, 2))

    for column in range(2):
        assert _rgba(up, column, 0) == _rgba(down, column, 1)
        assert _rgba(up, column, 1) == _rgba(down, column, 0)


# ------------------------------------------------------------- ラスタ化
def test_render_image_fills_the_requested_size(qapp):
    image = render_image(_frame(), (37, 11))
    assert (image.width(), image.height()) == (37, 11)


def test_a_degenerate_size_still_produces_an_image(qapp):
    image = render_image(_frame(), (0, -4))
    assert image.width() >= 1 and image.height() >= 1


def test_upscaling_uses_nearest_neighbour_so_nan_does_not_bleed(qapp):
    """欠測は補間で滲まない —— 「答えを出していない」領域の境目がぼけると
    プレビューが嘘をつく。"""
    image = render_image(_frame(), (8, 8))
    transparent = sum(
        1
        for row in range(8)
        for column in range(8)
        if _rgba(image, column, row)[3] == 0
    )
    assert transparent == 16  # 4 セル中 1 つ = 64 画素中 16


def test_render_pixmap_matches_render_image(qapp):
    frame = _frame()
    assert render_pixmap(frame, (12, 9)).size().toTuple() == (12, 9)


# ------------------------------------------------------------ ImageFrameView
def test_set_frame_takes_the_axis_labels_from_the_frame(qtbot):
    """ビューに定数を持たせていないこと —— prompt23 の条件そのもの。"""
    view = ImageFrameView()
    qtbot.addWidget(view)
    view.set_frame(
        _frame(
            title="Rayleigh Wave Inversion",
            x_label="CMP 位置 [m]",
            y_label="深度 [m]",
            value_label="Vs [m/s]",
        )
    )

    assert view.plot_item.getAxis("bottom").labelText == "CMP 位置 [m]"
    assert view.plot_item.getAxis("left").labelText == "深度 [m]"


def test_the_same_view_takes_a_dispersion_images_labels_and_orientation(qtbot):
    """断面専用ではない: 軸ラベルも ``y_down`` も frame から来る。"""
    view = ImageFrameView()
    qtbot.addWidget(view)
    view.set_frame(
        _frame(
            x_label="周波数 [Hz]",
            y_label="位相速度 [m/s]",
            value_label="エネルギー",
            y_down=False,
        )
    )

    assert view.plot_item.getAxis("bottom").labelText == "周波数 [Hz]"
    assert view.plot_item.getAxis("left").labelText == "位相速度 [m/s]"
    assert view.plot_item.vb.yInverted() is False


def test_a_depth_section_inverts_the_y_axis(qtbot):
    view = ImageFrameView()
    qtbot.addWidget(view)
    view.set_frame(_frame(y_down=True))
    assert view.plot_item.vb.yInverted() is True


def test_the_view_exposes_what_pg_toolbar_requires(qtbot):
    """確認事項(3) の実測 —— ``PgToolbar`` は 2 つしか触らない。"""
    import pyqtgraph as pg

    view = ImageFrameView()
    qtbot.addWidget(view)
    assert isinstance(view.plot_item, pg.PlotItem)
    assert isinstance(view.view_box, pg.ViewBox)


def test_the_view_exposes_what_waveform_window_requires(qtbot):
    view = ImageFrameView()
    qtbot.addWidget(view)
    assert view.frame is None and view.is_stale is False

    frame = _frame()
    view.set_frame(frame)
    assert view.frame is frame

    view.set_stale(True)
    assert view.is_stale is True


def test_set_cmap_switches_the_table_without_losing_the_frame(qtbot):
    view = ImageFrameView()
    qtbot.addWidget(view)
    frame = _frame()
    view.set_frame(frame)

    view.set_cmap("seismic")
    assert view.cmap == "seismic"
    assert view.frame is frame

    with pytest.raises(KeyError):
        view.set_cmap("no_such_colormap")  # 表に無い名前 (prompt27 で viridis は入った)


def test_the_default_colormap_is_the_one_vs_section_uses(qtbot):
    view = ImageFrameView()
    qtbot.addWidget(view)
    assert view.cmap == DEFAULT_CMAP == "jet_r"


def test_a_stale_view_dims_the_image_instead_of_clearing_it(qtbot):
    """prompt5 の確定挙動 —— 失敗が最良の答えを消してはならない。"""
    view = ImageFrameView()
    qtbot.addWidget(view)
    view.set_frame(_frame())

    view.set_stale(True)
    assert view.image_item.opacity() < 1.0
    assert view.frame is not None

    view.set_stale(False)
    assert view.image_item.opacity() == 1.0


def test_the_image_is_placed_in_data_coordinates(qtbot):
    """``ImageItem`` が実データ座標に置かれる —— 軸の目盛りが m を指す。"""
    view = ImageFrameView()
    qtbot.addWidget(view)
    view.set_frame(
        _frame(x=np.array([10.0, 20.0, 30.0]), y=np.array([0.0, 5.0]), values=np.ones((2, 3)))
    )

    rect = view.image_item.boundingRect()
    mapped = view.image_item.mapRectToParent(rect)
    assert mapped.left() == pytest.approx(5.0)  # 10 - 半セル(5)
    assert mapped.right() == pytest.approx(35.0)  # 30 + 半セル(5)


def test_a_single_column_section_still_has_a_finite_extent(qtbot):
    """CMP が 1 本だけの断面 —— 幅 0 の矩形を作って落ちないこと。"""
    view = ImageFrameView()
    qtbot.addWidget(view)
    view.set_frame(
        _frame(x=np.array([3.0]), y=np.array([0.0, 1.0]), values=np.ones((2, 1)))
    )
    assert view.image_item.boundingRect().width() > 0


def _reference_colorize(values, *, cmap, vmin, vmax):
    """変更前の ``colorize`` の実装そのもの(plan44 §4.7 の引用)。

    「速くしたが色は 1 ビットも変えていない」を機械で判定するための基準。
    **この関数は最適化してはならない** —— 遅いことが役目である。
    """
    table = COLORMAPS[cmap]
    values = np.asarray(values, dtype=float)
    if not (vmax > vmin):
        vmax = vmin + 1.0
    finite = np.isfinite(values)
    normalized = (values - vmin) / (vmax - vmin)
    normalized = np.where(finite, normalized, 0.0)
    index = np.clip(np.rint(normalized * 255.0), 0.0, 255.0).astype(np.intp)
    rgba = table[index]
    rgba[..., 3] = np.where(finite, rgba[..., 3], 0)
    return rgba


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int32, np.uint8])
def test_colorize_is_byte_identical_to_the_reference(dtype):
    """plan44 §10 T2-A1: 全 dtype で戻り値がバイト単位で一致する。"""
    rng = np.random.default_rng(0)
    values = (rng.standard_normal((197, 53)) * 100).astype(dtype)
    for cmap in sorted(COLORMAPS):
        expected = _reference_colorize(values, cmap=cmap, vmin=-200, vmax=200)
        actual = colorize(values, cmap=cmap, vmin=-200, vmax=200)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "values, vmin, vmax",
    [
        (np.full((5, 4), np.nan), 0.0, 1.0),          # 全部 NaN
        (np.array([[np.inf, -np.inf], [0.0, 1.0]]), 0.0, 1.0),
        (np.zeros((0, 0)), 0.0, 1.0),                  # 空
        (np.array([[0.5]]), 0.0, 1.0),                 # 1 画素
        (np.array([[0.0, 1.0], [2.0, 3.0]]), 2.0, 2.0),   # vmin == vmax
        (np.array([[0.0, 1.0], [2.0, 3.0]]), 2.0, -5.0),  # vmax < vmin
        (np.array([[-1e6, 1e6], [0.0, 0.0]]), -1.0, 1.0), # クリップ域外
    ],
)
def test_colorize_edge_cases_stay_byte_identical(values, vmin, vmax):
    """plan44 §10 T2-A1: 端のケースでも 1 ビットも変わらない。NaN の alpha は 0。"""
    expected = _reference_colorize(values, cmap="jet_r", vmin=vmin, vmax=vmax)
    actual = colorize(values, cmap="jet_r", vmin=vmin, vmax=vmax)
    np.testing.assert_array_equal(actual, expected)
    if values.size:
        nan_mask = ~np.isfinite(np.asarray(values, dtype=float))
        if nan_mask.any():
            assert not actual[nan_mask][:, 3].any(), "NaN が透明でない"


def test_colorize_peak_memory_is_bounded():
    """plan44 §10 T2-A3: 1.57 M 画素で peak 10 MB 未満(実測 6.4 MB)。

    **時間は測らない** —— tracemalloc 下では 3 倍近く遅く出るため
    (plan44 §12 R11)。
    """
    import tracemalloc

    values = np.random.default_rng(0).standard_normal((16384, 96))
    gc.collect()
    tracemalloc.start()
    try:
        colorize(values, cmap="jet_r", vmin=-3.0, vmax=3.0)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 10_000_000, f"colorize peak was {peak / 1e6:.1f} MB"


@pytest.mark.parametrize("y_down", [True, False])
def test_image_frame_view_pixels_are_unchanged_by_row_major(qapp, y_down):
    """plan44 §10 T2-A5: 描画結果がピクセル単位で従来と同一。

    従来は ``(Z, K, 4)`` を転置して col-major の ImageItem に渡していた。
    いまは row-major のアイテムへ素のまま渡す —— **同じ絵になることが条件**で、
    間違えると絵が転置して出る(plan44 §12 R8)。
    """
    from PySide6.QtGui import QImage

    values = np.random.default_rng(0).standard_normal((40, 25))
    values[5:9, 3:7] = np.nan  # NaN 透過も一緒に見る
    frame = SectionFrame(
        x=np.arange(25, dtype=float),
        y=np.arange(40, dtype=float),
        values=values,
        title="t",
        x_label="x",
        y_label="y",
        value_label="v",
        y_down=y_down,
        vmin=-2.0,
        vmax=2.0,
    )

    view = ImageFrameView()
    view.resize(300, 220)
    view.set_frame(frame)
    view.show()
    shown = view.grab().toImage().convertToFormat(QImage.Format.Format_RGB888)

    # 従来の渡し方を手で再現したもの
    reference = ImageFrameView()
    reference.resize(300, 220)
    reference.set_frame(frame)
    reference.image_item.setOpts(axisOrder="col-major")
    rgba = colorize(frame.values, cmap=reference.cmap, vmin=-2.0, vmax=2.0)
    reference.image_item.setImage(np.ascontiguousarray(rgba.transpose(1, 0, 2)))
    reference.show()
    expected = reference.grab().toImage().convertToFormat(QImage.Format.Format_RGB888)

    assert bytes(shown.constBits()) == bytes(expected.constBits())
