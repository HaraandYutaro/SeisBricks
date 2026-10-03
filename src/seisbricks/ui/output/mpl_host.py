"""MplHost: embeds an existing matplotlib plotter's ``Figure`` inside
``WaveformWindow`` via ``FigureCanvasQTAgg`` (prompt5.md タスク5).

A parity view next to ``WiggleView``'s native pyqtgraph rendering — same
``WaveformFrame``, drawn through the *existing* ``MatplotlibPlotter.
seismogram(...)`` instead of pyqtgraph, for the cases where matching the
legacy matplotlib look (or reusing a plotting path pyqtgraph has no
equivalent for) matters more than interactive performance.

Requires the approved diff to ``src/plotting/backend_base.py`` /
``src/plotting/backends/matplotlib_backend.py`` (prompt5.md「既存コード実測
メモ」の承認済み差分・案A, applied under the repository's approval-first
rule in ``library/docs/ai_refactor.md``):

1. ``_finalize(..., *, close: bool = True)`` — only closes the figure when
   ``close`` is true.
2. Every ``_finalize(fig, save_name, show)`` call site forwards
   ``close=kw.get("close", True)`` — the default preserves every existing
   caller's behavior exactly; only a caller that explicitly passes
   ``close=False`` (this module) changes anything.
3. ``PlotterBase``'s public methods (and matching ``_*_impl``s) return their
   already-built ``BackendResult`` instead of discarding it.

This host calls with ``show=False, save_name=None, close=False`` and takes
over the Figure's lifecycle itself — a Figure handed back with
``close=False`` is never closed by the backend, so :meth:`set_frame`
explicitly closes whatever Figure it previously embedded before swapping in
the new one (module docstring's task 5: 「ホスト側で Figure のライフサイクル
(close)を持つこと」).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PySide6.QtWidgets import QVBoxLayout, QWidget

from src.plotting.backends.matplotlib_backend import MatplotlibPlotter
from src.seisbricks.app.plot_settings import PlotSettings
from src.seisbricks.app.waveform_frame import WaveformFrame
from src.seisbricks.ui.output.plot_settings_apply import PlotDefaults
from src.seisbricks.ui.output.plot_settings_apply_mpl import apply_plot_settings_mpl

_SPACING = 0.8


class MplHost(QWidget):
    """Shows one :class:`WaveformFrame` through the matplotlib backend."""

    def __init__(
        self, parent: QWidget | None = None, *, plotter: MatplotlibPlotter | None = None
    ) -> None:
        super().__init__(parent)
        self._plotter = plotter if plotter is not None else MatplotlibPlotter()
        self._canvas: FigureCanvasQTAgg | None = None
        self._figure = None  # the Figure currently embedded; ours to close

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)

    @property
    def figure(self):
        return self._figure

    def set_frame(self, frame: WaveformFrame) -> None:
        result = self._plotter.seismogram(
            frame.values,
            t_sec=frame.t_sec,
            interval=frame.interval,
            distance=frame.spacing_array,
            source_x=frame.source_x,
            spacing=_SPACING,
            fill=True,
            xlabel=frame.x_label,
            ylabel=frame.y_label,
            title=frame.title,
            show=False,
            save_name=None,
            close=False,
        )
        self._embed(result.figure)

    def apply_settings(
        self, settings: PlotSettings, *, defaults: PlotDefaults
    ) -> None:
        """描画パレットの設定を、いま埋め込んでいる ``Figure`` の ``Axes``
        へ掛け直す (prompt27 タスク1)。

        ``set_frame`` とは別メソッドにしてあるのは、``set_frame`` の契約
        (呼び出しは常にプロッタへ ``show=False``/``save_name=None``/
        ``close=False`` で渡す) を変えないため ―― 既存テスト
        (``test_mpl_host.py``) はスタブのプロッタで測っており、この
        メソッドはそちらに影響しない。
        """
        if self._figure is None or not self._figure.axes:
            return
        apply_plot_settings_mpl(self._figure.axes[0], settings, defaults=defaults)
        if self._canvas is not None:
            self._canvas.draw_idle()

    def _embed(self, figure) -> None:
        old_canvas, self._canvas = self._canvas, FigureCanvasQTAgg(figure)
        old_figure, self._figure = self._figure, figure

        self._layout.addWidget(self._canvas)
        self._canvas.draw()

        if old_canvas is not None:
            self._layout.removeWidget(old_canvas)
            old_canvas.setParent(None)
            old_canvas.deleteLater()
        if old_figure is not None:
            plt.close(old_figure)

    def clear(self) -> None:
        if self._canvas is not None:
            self._layout.removeWidget(self._canvas)
            self._canvas.setParent(None)
            self._canvas.deleteLater()
            self._canvas = None
        if self._figure is not None:
            plt.close(self._figure)
            self._figure = None
