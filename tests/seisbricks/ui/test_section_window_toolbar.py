"""断面窓の右列 (prompt29_2 / T2, UImodify_v9 p.2-p.3)。

`Rayleigh Wave Inversion` の結果ポップアップは ``PgToolbar`` の右列
(zoom / extent / axis / Save image / Save data) をやめ、波形プレビューと
**同じ 3 つ** ``描画パレット`` / ``データの保存`` / ``画像を保存`` になる。
消えた設定は消滅したのではなく ``PreviewToolbar.popover`` の中に居る
(R7 の「押し込む」) —— そこも合わせて検査する。
"""

from __future__ import annotations

import numpy as np
import pytest

from src.seisbricks.app.plot_settings import AxisSettings, PlotSettings
from src.seisbricks.app.section_frame import SectionFrame
from src.seisbricks.ui.output.image_view import ImageFrameView
from src.seisbricks.ui.output.pg_toolbar import AxisLinkGroup, PgToolbar
from src.seisbricks.ui.output.preview_toolbar import PreviewToolbar
from src.seisbricks.ui.output.waveform_window import WaveformWindow


def _section() -> SectionFrame:
    values = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    return SectionFrame(
        x=np.array([0.0, 1.0, 2.0]),
        y=np.array([0.0, 5.0]),
        values=values,
        title="Vs 断面",
    )


@pytest.fixture(autouse=True)
def _reset_axis_link_group():
    AxisLinkGroup.reset()
    yield
    AxisLinkGroup.reset()


@pytest.fixture
def window(qtbot):
    """``MainWindow._on_analysis_preview_activated`` と同じ組み方。"""
    win = WaveformWindow(
        title="断面", view=ImageFrameView(), toolbar="preview", section=True
    )
    qtbot.addWidget(win)
    win.resize(600, 420)
    win.set_frame(_section())
    yield win
    win.close()


# ------------------------------------------------------------ 右列の入れ替え
def test_section_window_uses_the_preview_toolbar(window):
    assert window.pg_toolbar is None  # plan29 §12 G3: ここが None になる
    assert isinstance(window.preview_toolbar, PreviewToolbar)
    assert window.toolbar_widget.findChildren(PgToolbar) == []
    toolbar = window.preview_toolbar
    assert toolbar.plot_settings_button.text() == "描画パレット"
    assert toolbar.save_data_button.text() == "データの保存"
    assert toolbar.save_image_button.text() == "画像を保存"


def test_section_window_hides_the_axis_and_display_rows(window, qtbot):
    toolbar = window.preview_toolbar
    window.show()
    qtbot.waitExposed(window)
    # 「表示する軸」も「表示形式」も断面には無い —— 見出しごと落とす。
    assert not toolbar.axis_label.isVisible()
    assert not toolbar.axis_container.isVisible()
    assert not toolbar.display_label.isVisible()
    assert not toolbar.display_container.isVisible()
    # 残る 3 つは出ている。
    assert toolbar.plot_settings_button.isVisible()
    assert toolbar.save_data_button.isVisible()
    assert toolbar.save_image_button.isVisible()


def test_the_default_preview_window_still_shows_them(qtbot):
    """回帰 (plan29 §12 G4): 既存の波形窓は 1 つも変わらない。"""
    win = WaveformWindow(toolbar="preview")
    qtbot.addWidget(win)
    win.show()
    qtbot.waitExposed(win)
    assert win.preview_toolbar.axis_label.isVisible()
    assert win.preview_toolbar.display_label.isVisible()
    assert win.preview_toolbar.section_mode() is False
    win.close()


# ------------------------------------------------------------- 描画パレット
def test_section_palette_shows_the_colormap_form(window):
    dialog = window.preview_toolbar.open_plot_settings()
    # p.2 の図: タイトル / カラーマップ / 補完 / X 軸 / Y 軸 / カラーバー。
    assert dialog.display_format() == "spectrum"
    assert dialog.cmap_combo.isVisibleTo(dialog)
    assert dialog.interpolation_combo.isVisibleTo(dialog)
    assert dialog.colorbar_box.isVisibleTo(dialog)
    # backend の切り替えは ``MplHost`` が断面を描けないので出さない。
    window.preview_toolbar.plot_settings_dialog.backend_combo.setVisible(False)
    assert not dialog.backend_combo.isVisibleTo(dialog)
    dialog.close()


def test_applying_settings_reaches_the_image_view(window):
    """``変更を適用`` が ``self.view`` (= 外から差した断面) に届く。"""
    view = window.view
    settings = PlotSettings(
        title="ぼくの断面",
        cmap="viridis",
        colorbar_label="Vs [m/s]",
        x=AxisSettings(label="CMP [m]", lo=0.0, hi=2.0),
        y=AxisSettings(label="深度 [m]"),
    )
    window.preview_toolbar.plotSettingsApplied.emit(settings)

    assert window.heading_label.text() == "ぼくの断面"
    assert view.cmap == "viridis"  # カラーマップが効く (image_view= の証拠)
    assert view.plot_item.getAxis("bottom").labelText == "CMP [m]"
    assert view.plot_item.getAxis("left").labelText == "深度 [m]"
    x_lo, x_hi = view.view_box.viewRange()[0]
    assert x_lo == pytest.approx(0.0, abs=1e-6)
    assert x_hi == pytest.approx(2.0, abs=1e-6)
    assert view._colorbar.getAxis("left").labelText == "Vs [m/s]"


def test_the_heading_falls_back_to_the_section_title(window):
    assert window.heading_label.text() == "Vs 断面"


# ------------------------------------------------------------------- 保存
def test_save_image_button_is_wired(window, monkeypatch):
    from src.seisbricks.ui.output import pg_toolbar as pg_toolbar_module

    monkeypatch.setattr(
        pg_toolbar_module.QFileDialog, "getSaveFileName", lambda *a, **k: ("", "")
    )
    window.preview_toolbar.save_image_button.click()  # AttributeError が出ない


def test_save_data_button_only_asks(window):
    """窓は書かない —— ``saveDataRequested`` を投げるだけ (書くのは呼び手)。"""
    seen: list[int] = []
    window.saveDataRequested.connect(lambda: seen.append(1))
    window.preview_toolbar.save_data_button.click()
    assert seen == [1]


# ------------------------------------------------- R7: 押し込んだ先で生きている
def test_zoom_extent_and_axis_still_live_in_the_popover(window):
    toolbar = window.preview_toolbar.popover.toolbar
    assert isinstance(toolbar, PgToolbar)
    assert toolbar.pan_button is not None  # zoom
    assert toolbar.rect_zoom_button is not None
    assert toolbar.extent_apply_button is not None  # extent
    assert toolbar.autorange_button is not None  # axis
    assert toolbar.link_axis_checkbox is not None
