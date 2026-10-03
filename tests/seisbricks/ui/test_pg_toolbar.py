"""ui/output/pg_toolbar.py tests (prompt5.md タスク3).

``WaveformWindow`` and ``PgToolbar`` are exercised together — the toolbar
has no life of its own outside a window (prompt3.md タスク4's container
split), and 受け入れ条件 is about what shows up *inside* the window.
"""

from __future__ import annotations

import csv

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtCore import Qt

from src.seisbricks.app.waveform_frame import WaveformFrame
from src.seisbricks.ui.output.pg_toolbar import AxisLinkGroup, PgToolbar
from src.seisbricks.ui.output.waveform_window import TOOLBAR_WIDTH, WaveformWindow


def _frame() -> WaveformFrame:
    values = np.array([[0.0, 1.0, 0.0, -1.0], [0.0, 0.5, 0.0, -0.5]])
    return WaveformFrame(
        values=values,
        t_sec=np.array([0.0, 0.001, 0.002, 0.003]),
        spacing_array=np.array([0.0, 1.0]),
        interval=1.0,
        source_x=0.5,
        horizontal="s",
        title="test",
        name="test",
        axis="y",
        analysis="raw",
    )


@pytest.fixture(autouse=True)
def _reset_axis_link_group():
    AxisLinkGroup.reset()
    yield
    AxisLinkGroup.reset()


@pytest.fixture
def window(qtbot):
    win = WaveformWindow()
    qtbot.addWidget(win)
    win.set_frame(_frame())
    win.resize(500, 400)
    win.show()
    qtbot.waitExposed(win)
    return win


# ---------------------------------------------------------------- layout
def test_toolbar_is_embedded_in_the_window(window):
    """prompt5.md 受け入れ条件: 独立した描画調整ダイアログが存在しないこと。"""
    assert isinstance(window.pg_toolbar, PgToolbar)
    assert window.toolbar_widget.width() == TOOLBAR_WIDTH
    assert window.pg_toolbar.parent() is window.toolbar_widget


# ---------------------------------------------------------------- zoom
def test_default_zoom_mode_is_pan(window):
    toolbar = window.pg_toolbar
    assert toolbar.pan_button.isChecked()
    assert not toolbar.is_rect_zoom
    assert window.view.view_box.state["mouseMode"] == pg.ViewBox.PanMode


def test_toggling_to_rect_zoom_changes_the_view_box_mode(window):
    toolbar = window.pg_toolbar
    toolbar.set_zoom_mode(rect=True)
    assert toolbar.is_rect_zoom
    assert not toolbar.pan_button.isChecked()
    assert window.view.view_box.state["mouseMode"] == pg.ViewBox.RectMode

    toolbar.set_zoom_mode(rect=False)
    assert not toolbar.is_rect_zoom
    assert window.view.view_box.state["mouseMode"] == pg.ViewBox.PanMode


# ---------------------------------------------------------------- extent
def test_apply_extent_sets_the_view_range(window):
    toolbar = window.pg_toolbar
    toolbar.apply_extent(-2.0, 3.0, 0.0, 0.5)
    (xmin, xmax), (ymin, ymax) = window.view.view_box.viewRange()
    assert (xmin, xmax) == pytest.approx((-2.0, 3.0))
    assert (ymin, ymax) == pytest.approx((0.0, 0.5))


def test_sync_extent_from_view_fills_the_spin_boxes(window):
    toolbar = window.pg_toolbar
    toolbar.apply_extent(-1.0, 4.0, 0.0, 1.0)
    toolbar.sync_extent_from_view()
    assert toolbar.xmin_spin.value() == pytest.approx(-1.0)
    assert toolbar.xmax_spin.value() == pytest.approx(4.0)
    assert toolbar.ymin_spin.value() == pytest.approx(0.0)
    assert toolbar.ymax_spin.value() == pytest.approx(1.0)


# ---------------------------------------------------------------- axis link
def test_axis_link_checkbox_links_two_windows(qtbot):
    win_a = WaveformWindow()
    win_b = WaveformWindow()
    qtbot.addWidget(win_a)
    qtbot.addWidget(win_b)
    win_a.set_frame(_frame())
    win_b.set_frame(_frame())

    win_a.pg_toolbar.link_axis_checkbox.setChecked(True)
    win_b.pg_toolbar.link_axis_checkbox.setChecked(True)

    assert win_b.view.view_box.state["linkedViews"][0]() is win_a.view.view_box

    win_b.pg_toolbar.link_axis_checkbox.setChecked(False)
    assert win_b.view.view_box.state["linkedViews"][0] is None


# ---------------------------------------------------------------- save image
def test_save_image_png(window, tmp_path):
    out = tmp_path / "out.png"
    window.pg_toolbar.save_image(str(out), svg=False)
    assert out.exists()
    assert out.stat().st_size > 0


def test_save_image_svg_invokes_the_svg_exporter(window, tmp_path, monkeypatch):
    """SVG export is routed through pyqtgraph's own ``SVGExporter`` — this
    checks the wiring (right item, right path), not pyqtgraph's SVG
    rendering itself."""
    calls = []

    class _FakeExporter:
        def __init__(self, item):
            calls.append(item)

        def export(self, path):
            calls.append(path)

    monkeypatch.setattr("src.seisbricks.ui.output.pg_toolbar.SVGExporter", _FakeExporter)
    out = tmp_path / "out.svg"

    window.pg_toolbar.save_image(str(out), svg=True)

    assert calls == [window.view.plot_item, str(out)]


# ---------------------------------------------------------------- save data
def test_save_data_writes_a_csv_of_the_curves(window, tmp_path):
    out = tmp_path / "out.csv"
    window.pg_toolbar.save_data(str(out))

    assert out.exists()
    with open(out, newline="") as handle:
        rows = list(csv.reader(handle))
    assert len(rows) > 1  # header + at least one data row
    assert len(rows[0]) == 4  # 2 traces x (x, y) columns
    assert any("x" in cell.lower() for cell in rows[0])
    assert any("y" in cell.lower() for cell in rows[0])


# ---------------------------------------------------------------- close
def test_close_button_closes_the_window(qtbot, window):
    closed = []
    window.closed.connect(lambda: closed.append(True))
    qtbot.mouseClick(window.pg_toolbar.close_button, Qt.MouseButton.LeftButton)
    assert closed == [True]
    assert not window.isVisible()
