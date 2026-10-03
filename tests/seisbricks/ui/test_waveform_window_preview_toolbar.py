"""``WaveformWindow(toolbar="preview")`` の窓側 (prompt25 タスク3, v6 p.2)。

回帰条件が半分を占める: ``toolbar`` は既定が ``"pg"`` で、gather 窓と
断面窓と ``test_pg_toolbar.py`` が**そのまま**通ることが確認事項(1) の
採用理由そのものだからである。
"""

from __future__ import annotations

import numpy as np
import pytest

from src.seisbricks.app.waveform_frame import WaveformFrame
from src.seisbricks.ui.output.pg_toolbar import AxisLinkGroup, PgToolbar
from src.seisbricks.ui.output.preview_toolbar import PreviewToolbar
from src.seisbricks.ui.output.plot_settings_dialog import PlotSettingsDialog
from src.seisbricks.ui.output.toolbar_popover import ToolbarPopover
from src.seisbricks.ui.output.waveform_window import WaveformWindow


def _frame(axis: str = "y", name: str = "776") -> WaveformFrame:
    values = np.array([[0.0, 1.0, 0.0, -1.0], [0.0, 0.5, 0.0, -0.5]])
    return WaveformFrame(
        values=values,
        t_sec=np.array([0.0, 0.001, 0.002, 0.003]),
        spacing_array=np.array([0.0, 1.0]),
        interval=1.0,
        source_x=0.5,
        horizontal="s",
        title=f"{name} [{axis.upper()}] raw",
        name=name,
        axis=axis,
        analysis="raw",
    )


@pytest.fixture(autouse=True)
def _reset_axis_link_group():
    AxisLinkGroup.reset()
    yield
    AxisLinkGroup.reset()


@pytest.fixture
def window(qtbot):
    win = WaveformWindow(toolbar="preview")
    qtbot.addWidget(win)
    win.resize(600, 420)
    yield win
    win.close()


# ------------------------------------------------------------ 右列の入れ替え
def test_the_preview_window_has_no_pg_toolbar_in_its_right_column(window):
    assert window.pg_toolbar is None  # 属性の有無で分岐させない
    assert isinstance(window.preview_toolbar, PreviewToolbar)
    assert window.toolbar_widget.findChildren(PgToolbar) == []


def test_the_default_window_is_unchanged(qtbot):
    """確認事項(1) の回帰: 既定は従来どおり ``PgToolbar``。"""
    win = WaveformWindow()
    qtbot.addWidget(win)

    assert isinstance(win.pg_toolbar, PgToolbar)
    assert win.preview_toolbar is None
    assert win.toolbar_kind == "pg"
    assert win.heading_label.isHidden()  # 見出しは出ない


def test_an_unknown_toolbar_kind_is_refused(qtbot):
    with pytest.raises(ValueError):
        WaveformWindow(toolbar="whatever")


# ------------------------------------------------------------------ 題
def test_the_frame_title_goes_to_the_heading_not_the_window_frame(window):
    """確認事項(6): 窓枠は ``{name}``、見出しが ``{name} axis:[Y]``。"""
    window.set_frame(_frame(axis="y", name="776"))

    assert window.windowTitle() == "776"
    assert window.heading_label.text() == "776 axis:[Y]"
    assert window.heading_label.isHidden() is False


def test_the_plot_keeps_no_title_of_its_own(window):
    """題が 2 つ出ないこと (見出しは ``QLabel`` の側にだけある)。"""
    window.set_frame(_frame())

    assert window.view.plot_item.titleLabel.text == ""


def test_the_heading_follows_the_axis(window):
    window.set_frame(_frame(axis="y"))
    window.set_frame(_frame(axis="ax1"))

    assert window.heading_label.text() == "776 axis:[AX1]"


def test_the_default_window_still_titles_itself_with_frame_title(qtbot):
    win = WaveformWindow()
    qtbot.addWidget(win)
    frame = _frame()

    win.set_frame(frame)

    assert win.windowTitle() == frame.title
    assert win.view.plot_item.titleLabel.text == frame.title


# ------------------------------------------------------------- 軸ボタン
def test_set_axes_reaches_the_right_column(window):
    window.set_axes(("x", "y", "z"), current="y")

    assert window.current_axis() == "y"
    assert window.preview_toolbar.current_axis() == "y"


def test_set_axes_on_a_pg_window_is_a_no_op(qtbot):
    win = WaveformWindow()
    qtbot.addWidget(win)

    win.set_axes(("x", "y"), current="x")  # 落ちないこと

    assert win.current_axis() is None


def test_the_window_re_emits_the_axis_signal(window):
    window.set_axes(("x", "y"), current="y")
    seen: list[str] = []
    window.axisSelected.connect(seen.append)

    window.preview_toolbar.axis_layout.itemAt(0).widget().click()  # X

    assert seen == ["x"]


def test_the_window_re_emits_the_save_data_request(window):
    seen: list[int] = []
    window.saveDataRequested.connect(lambda: seen.append(1))

    window.preview_toolbar.save_data_button.click()

    assert seen == [1]


# --------------------------------------------------------- 描画パレット
def test_the_palette_opens_the_plot_settings_form(window):
    """prompt26: パレットの中身は v6 p.3 の「タイトル / X 軸 / Y 軸」。

    ``PgToolbar`` は消えたのではなく ``画像を保存`` の実装として残る
    (``ToolbarPopover`` は ``DispersionPickingWindow`` 用に生きている)。
    """
    dialog = window.preview_toolbar.open_plot_settings()

    assert isinstance(dialog, PlotSettingsDialog)
    assert dialog.isVisible()
    assert isinstance(window.preview_toolbar.popover, ToolbarPopover)
    assert isinstance(window.preview_toolbar.pg_toolbar, PgToolbar)
    assert window.preview_toolbar.popover.isVisible() is False


def test_closing_the_window_closes_the_palette(window):
    dialog = window.preview_toolbar.open_plot_settings()
    assert dialog.isVisible()

    window.close()

    assert dialog.isVisible() is False


# ------------------------------------------------------ 開いたときの初期値
def test_opening_the_palette_shows_the_currently_applied_settings(window):
    """prompt27 タスク2: 開いた瞬間の欄は、空欄でも固定値でもなく**いま
    プレビューに適用されている値**であること。"""
    from src.seisbricks.app.plot_settings import AxisSettings, PlotSettings

    window.set_frame(_frame())
    settings = PlotSettings(
        title="現場 A",
        x=AxisSettings(label="距離 [m]", lo=0.0, hi=10.0),
        y=AxisSettings(label="時間 [s]"),
    )
    window.preview_toolbar.plot_settings_dialog.set_settings(settings)
    window.preview_toolbar.plot_settings_dialog.apply_button.click()

    dialog = window.preview_toolbar.open_plot_settings()

    assert dialog.settings() == settings


def test_unapplied_edits_do_not_survive_a_reopen(window):
    """パレットを開いて触ったが適用せずに閉じたら、次に開いたときは
    実際に効いている値 (この場合は既定=全部自動) が出ること。"""
    window.set_frame(_frame())
    dialog = window.preview_toolbar.open_plot_settings()
    dialog.title_edit.setText("まだ適用していない題")
    dialog.close()

    reopened = window.preview_toolbar.open_plot_settings()

    assert reopened.title_edit.text() == ""
    assert reopened.settings().is_default


def test_applying_with_no_changes_leaves_the_heading_untouched(window):
    """完了条件: 設定を変更せずに適用した場合、既存表示が変化しない。"""
    window.set_frame(_frame(axis="y", name="776"))
    before_heading = window.heading_label.text()

    dialog = window.preview_toolbar.open_plot_settings()
    dialog.apply_button.click()

    assert window.heading_label.text() == before_heading


# --------------------------------------------------------- 画像を保存
def test_save_image_writes_a_png(window, tmp_path, monkeypatch):
    window.set_frame(_frame())
    window.show()
    out = tmp_path / "wave.png"
    monkeypatch.setattr(
        "src.seisbricks.ui.output.pg_toolbar.QFileDialog.getSaveFileName",
        staticmethod(lambda *a, **k: (str(out), "PNG (*.png)")),
    )

    window.preview_toolbar.save_image_button.click()

    assert out.exists() and out.stat().st_size > 0


# --------------------------------------------------------- レンジの退避
def test_the_view_range_round_trips(window):
    window.set_frame(_frame())
    window.set_view_range([[0.2, 0.3], [0.005, 0.006]])

    kept = window.view_range()

    np.testing.assert_allclose(kept, [[0.2, 0.3], [0.005, 0.006]], atol=1e-9)


# ============================================ 表示形式 (v7 p.1, prompt27)
# 窓側の受け持ちは 3 つ —— **中身を差し替える** (別窓を出さない)、
# **計算できないデータは理由を出す** (黙って空にしない)、
# **描画設定の signal と混ぜない**。
class _FakeSpectrumSource:
    """``_spectra_core`` / ``_fk_core`` を持つ最小のデータ (duck typing)。"""

    name = "776"
    fs = 1000.0
    interval = 1.0

    def _spectra_core(self, axis, freq, transfunc, zeropadding):
        res = np.arange(12.0).reshape(4, 3)  # (N_freq, N_sensor)
        return res, np.array([10.0, 20.0, 30.0, 40.0]), list(freq), "raw"

    def _fk_core(self, axis, freq):
        res = np.arange(12.0).reshape(4, 3) + 0j  # (周波数, 波数)
        return res, -0.5, 0.5, 0.0, 40.0, "raw"


class _NoSpectrumSource:
    """合成データ相当 —— 波形は描けるがスペクトルは計算できない。"""

    name = "synthetic"


def test_switching_to_the_spectrum_swaps_the_content_of_the_same_window(window):
    window.set_frame(_frame())
    window.set_spectrum_source(_FakeSpectrumSource())

    window.set_display_format("spectrum")

    assert window.display_format == "spectrum"
    assert window.image_view is not None
    assert window._stack.currentWidget() is window.image_view
    assert window.section_frame.y_label == "周波数(Hz)"
    # 別窓ではなく**同じ窓の中身**である (確認事項(1))。
    assert window.image_view.window() is window
    assert window._stack.indexOf(window.image_view) >= 0


def test_the_fk_format_uses_the_wavenumber_labels(window):
    window.set_frame(_frame())
    window.set_spectrum_source(_FakeSpectrumSource())

    window.set_display_format("fk")

    assert window.section_frame.x_label == "波数(1/m)"
    assert window.section_frame.y_label == "周波数(Hz)"
    assert window.section_frame.value_label == "振幅"


def test_going_back_to_the_waveform_shows_the_wiggle_again(window):
    window.set_frame(_frame())
    window.set_spectrum_source(_FakeSpectrumSource())
    window.set_display_format("spectrum")

    window.set_display_format("waveform")

    assert window._stack.currentWidget() is window.view
    assert window.frame is not None


def test_data_that_cannot_do_spectra_gets_a_reason_in_the_middle(window):
    """確認事項(2): 黙って空のプロットにしない。"""
    from src.seisbricks.ui.output.waveform_window import NO_SPECTRUM_REASON

    window.set_frame(_frame())
    window.set_spectrum_source(_NoSpectrumSource())

    window.set_display_format("spectrum")

    assert window._stack.currentWidget() is window.message_label
    assert window.message_label.text() == NO_SPECTRUM_REASON
    # ボタンは押せた (表示形式は切り替わっている) —— 断っただけである。
    assert window.display_format == "spectrum"


def test_switching_the_display_does_not_emit_plot_settings_changed(window):
    """表示形式は**別の signal** である (受け入れ条件)。"""
    window.set_frame(_frame())
    window.set_spectrum_source(_FakeSpectrumSource())
    settings_seen: list[object] = []
    display_seen: list[str] = []
    window.plotSettingsChanged.connect(settings_seen.append)
    window.displayFormatSelected.connect(display_seen.append)

    window.preview_toolbar._display_buttons["spectrum"].click()

    assert settings_seen == []
    assert display_seen == ["spectrum"]


def test_the_heading_is_the_spectrum_title_and_the_plot_has_no_second_one(window):
    """題は 1 つだけ (prompt26 確認事項(2) と同じ約束)。"""
    window.set_frame(_frame())
    window.set_spectrum_source(_FakeSpectrumSource())

    window.set_display_format("spectrum")

    assert window.heading_label.text() == "776 axis:[Y] 周波数スペクトル"
    assert window.image_view.plot_item.titleLabel.isVisible() is False


def test_the_palette_title_still_wins_over_the_automatic_one(window):
    from src.seisbricks.app.plot_settings import PlotSettings

    window.set_frame(_frame())
    window.set_spectrum_source(_FakeSpectrumSource())
    window.set_display_format("spectrum")

    window.set_plot_settings(PlotSettings(title="現場 A のスペクトル"))

    assert window.heading_label.text() == "現場 A のスペクトル"


def test_the_colorbar_range_reaches_the_image(window):
    """受け入れ条件: 最大値・最小値が**色域**に効き、空にすると自動に戻る。"""
    from src.seisbricks.app.plot_settings import PlotSettings

    window.set_frame(_frame())
    window.set_spectrum_source(_FakeSpectrumSource())
    window.set_display_format("spectrum")
    automatic = window.image_view.levels

    window.set_plot_settings(PlotSettings(colorbar_vmin=0.0, colorbar_vmax=5.0))
    assert window.image_view.levels == (0.0, 5.0)

    window.set_plot_settings(PlotSettings())
    assert window.image_view.levels == automatic


def test_the_colormap_and_the_colorbar_label_reach_the_image(window):
    from src.seisbricks.app.plot_settings import PlotSettings

    window.set_frame(_frame())
    window.set_spectrum_source(_FakeSpectrumSource())
    window.set_display_format("spectrum")

    window.set_plot_settings(
        PlotSettings(cmap="viridis", colorbar_label="エネルギー")
    )

    assert window.image_view.cmap == "viridis"
    assert window.image_view._colorbar.getAxis("left").labelText == "エネルギー"


def test_the_waveform_plot_never_gets_the_colour_settings(window):
    """波形の ``PlotItem`` には掛けない (確認事項(4))。"""
    from src.seisbricks.app.plot_settings import PlotSettings

    window.set_frame(_frame())

    window.set_plot_settings(PlotSettings(cmap="viridis", colorbar_vmax=1.0))

    # 波形のビューには配色も色域も無い —— 触れる先が無いので何も起きない。
    assert window.image_view is None
    assert window._stack.currentWidget() is window.view


def test_the_image_view_is_only_built_when_a_spectrum_is_asked_for(qtbot):
    """``toolbar="pg"`` の窓 (gather 窓・断面窓) は 1 px も変わらない。"""
    plain = WaveformWindow()
    qtbot.addWidget(plain)

    assert plain.image_view is None
    assert plain._stack.count() == 2  # WiggleView と理由のラベルだけ
    plain.close()


def test_the_backend_choice_survives_a_trip_through_the_spectrum(window):
    """スペクトルの間は backend でページを切り替えない (覚えておくだけ)。"""
    window.set_frame(_frame())
    window.set_spectrum_source(_FakeSpectrumSource())
    window.set_display_format("spectrum")

    window.set_backend("matplotlib")

    assert window.backend == "matplotlib"
    assert window._stack.currentWidget() is window.image_view

    window.set_display_format("waveform")

    assert window._stack.currentWidget() is window.mpl_host
