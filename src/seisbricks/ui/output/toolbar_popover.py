"""ToolbarPopover: ``PgToolbar`` を載せたモードレスの小窓 (prompt25 タスク1)。

実体は prompt23b が ``ui/output/dispersion_window.py`` に置いた
``_ToolbarPopover`` である。prompt25 の ``描画パレット`` (v6 p.2) が
**まったく同じもの**を要るので、2 か所に置かず、ここへ引っ越して共有する。

なぜ ``QMenu`` ではなく ``QDialog`` か (prompt23 確認事項(3))
------------------------------------------------------------
``QMenu`` に ``QWidgetAction`` で載せると、``extent`` の
``QDoubleSpinBox`` にフォーカスが入った瞬間にメニューが閉じる。描画設定は
「開いたまま数値を入れて適用する」ものなので、モードレスの小窓のほうが
素直である。

**prompt26 での差し替え (済)**
-----------------------------
prompt26 は ``描画パレット`` の中身を
:class:`~src.seisbricks.ui.output.plot_settings_dialog.PlotSettingsDialog`
(題 / X 軸 / Y 軸 の書式, v6 p.3) に差し替えた。**このモジュールは 1 行も
変わっていない** —— 差し替わったのは ``PreviewToolbar.open_plot_settings()``
が「何を開くか」だけである。

したがってこのクラスの用途は 2 つ残っている:

1. ``DispersionPickingWindow.open_image_settings()`` の ``Image setting``
   (prompt23b。あちらは ``PgToolbar`` のままである);
2. ``PreviewToolbar`` が持ち続ける 1 枚 —— ``画像を保存`` が
   ``PgToolbar.prompt_save_image`` を呼ぶための器で、``描画パレット``
   からは**開かない**。

``apply_plot_settings`` は ``pg.PlotItem`` を受けるので、1 の側を同じ
フォームに揃えるのは後から 1 本の配線で済む。そのとき用途 1 が消えるなら、
そこでこのクラスを畳める。
"""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import QDialog, QVBoxLayout, QWidget

from src.seisbricks.ui.output.pg_toolbar import PgToolbar

__all__ = ["ToolbarPopover"]


class ToolbarPopover(QDialog):
    """``PgToolbar`` 1 枚だけを持つモードレス小窓。

    :param parent: 親ウィンドウ。閉じたときに一緒に消える先。
    :param view: ``PgToolbar`` が読み書きするプロット
        (``view_box`` / ``plot_item`` を持つもの —— ``WiggleView`` でも
        ``ImageFrameView`` でもよい)。
    :param title: 窓枠の題。既定は分散ピッキング窓の従来値。
    :param show_backend: ``backend`` の箱を出すか。**既定は ``False``**
        —— ``MplHost`` は ``WaveformFrame`` しか描けず、``SectionFrame``
        を映している窓 (分散ピッキング) では押させてはならないため
        (``MainWindow._on_analysis_preview_activated`` と同じ判断)。
        v6 p.2 の ``描画パレット`` は「描画設定は全部ここに押し込む」と
        言っているので、そちらは ``True`` を渡す (prompt25 確認事項(5))。
    :param backend_target: ``backend`` の 2 ボタンが呼ぶ ``set_backend``
        の持ち主。``PgToolbar`` は ``window=`` に渡された相手へ
        ``set_backend()`` を送るが、ここでは ``window=self`` (= この小窓)
        にしてある —— そうしないと ``×`` が親窓ごと閉じてしまう。
        backend だけを本物の窓へ中継するのが :meth:`set_backend`。
    """

    def __init__(
        self,
        parent: QWidget,
        view: Any,
        *,
        title: str = "Image setting",
        show_backend: bool = False,
        backend_target: Any = None,
    ) -> None:
        super().__init__(parent)
        self.setModal(False)
        self.setWindowTitle(title)
        self._backend_target = backend_target
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        self.toolbar = PgToolbar(view, window=self, parent=self)
        self.toolbar.backend_group.setVisible(show_backend)
        layout.addWidget(self.toolbar)

    def set_backend(self, backend: str) -> None:
        """``backend`` の 2 ボタンを本物の窓へ中継する。

        ``PgToolbar`` は ``window`` (= この小窓) に ``set_backend`` を
        送ってくるが、``QStackedWidget`` を持っているのは
        ``WaveformWindow`` の側である。``backend_target`` が無いとき
        (``show_backend=False`` の分散ピッキング窓) は押せないので、
        ここへは来ない。
        """
        if self._backend_target is None:
            raise AttributeError(
                "backend_target が無い ToolbarPopover に set_backend が来た "
                "(show_backend=True なら backend_target も渡すこと)"
            )
        self._backend_target.set_backend(backend)
