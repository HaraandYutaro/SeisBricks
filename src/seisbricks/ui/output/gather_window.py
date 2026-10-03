"""GatherPreviewWindow: フレーム列を 1 枚ずつ送って見るポップアップ
(prompt18 タスク4, ``UImodify_v4.pdf`` p.2)。

``WaveformWindow`` との違いは**下段と左右端**だけである:

* 下段に :class:`~src.seisbricks.ui.output.target_bar.TargetBar` ——
  距離軸のスクロールバー;
* プロットの左右端・上下中央に ``◁`` / ``▷`` —— index を ∓1 / ±1。

右列のツールバー (zoom / extent / axis / backend / Save image / Save data /
``×``) は基底クラスの ``PgToolbar`` がそのまま乗る。p.2 の右側は現行の
``WaveformWindow`` の見た目そのものなので、作り直さない。

**CMP 専用ではない。** 窓が知っているのは「``count`` 枚の
``WaveformFrame`` を index で引ける列」だけで、``CMP target`` という文字列も
``[m]`` という単位も :class:`~src.seisbricks.app.gather_frames.GatherSeries`
から来る。NMO 補正の中間結果が同じ窓に乗るかどうかは
``build_gather_series()`` が ``None`` を返すかどうかだけで決まる
(prompt18 今後への含み)。

**表示レンジを保つ**のはこの層の責任。``WiggleView.set_frame()`` は毎回
``setXRange`` / ``setYRange`` を呼ぶ (実測: レンジ ``(1.0, 3.0)`` が
``(-1.25, 15.25)`` に飛ぶ) ため、そのまま target を送ると拡大して見比べる
操作ができない。:meth:`GatherPreviewWindow.show_index` が切り替えの前後で
レンジを退避・復元し、合わせ直すのはユーザが ``自動範囲`` を押したときだけ
にする。
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtWidgets import QToolButton, QWidget

from src.seisbricks.ui.output.nav_buttons import (
    BUTTON_HEIGHT,
    BUTTON_MARGIN,
    BUTTON_WIDTH,
    NEXT_LABEL,
    PREV_LABEL,
    arrow_button,
    place_arrow_buttons,
)
from src.seisbricks.ui.output.target_bar import TargetBar, step_index
from src.seisbricks.ui.output.waveform_window import WaveformWindow

__all__ = [
    "BUTTON_HEIGHT",
    "BUTTON_MARGIN",
    "BUTTON_WIDTH",
    "GatherPreviewWindow",
    "NEXT_LABEL",
    "PREV_LABEL",
]


class GatherPreviewWindow(WaveformWindow):
    """``GatherSeries`` を 1 枚ずつ送って見るモードレス窓。"""

    indexChanged = Signal(int)
    """表示中の index が変わった (テストと呼び出し元の観測点)。"""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        title: str = "プレビュー",
        view: Any = None,
        toolbar: str = "pg",
        section: bool = False,
    ) -> None:
        """v10 p.2/p.4: NMO の 2 stage だけが ``toolbar="preview"`` で開かれる。

        既定は従来どおり ``"pg"`` / ``False`` —— Rayleigh の ``CMP-CC`` 窓と
        単体 ``CMP Gathering`` の窓は 1 ピクセルも変わらない (plan30 §12 G7)。
        """
        super().__init__(
            parent, title=title, view=view, toolbar=toolbar, section=section
        )
        self.series: Any = None
        self._index: int | None = None
        self._pending_index: int | None = None
        self._flush_armed = False

        self.target_bar = TargetBar(self.navigator_widget)
        self.target_bar.indexChanged.connect(self._on_bar_index_changed)
        self.set_navigator(self.target_bar)

        self.prev_button = self._arrow_button(PREV_LABEL, "1 つ小さい target")
        self.next_button = self._arrow_button(NEXT_LABEL, "1 つ大きい target")
        self.prev_button.clicked.connect(lambda: self.step(-1))
        self.next_button.clicked.connect(lambda: self.step(+1))
        self._update_buttons()

    def _arrow_button(self, text: str, tip: str) -> QToolButton:
        """プロットに重ねる中抜き三角 (v4 p.2 の ``◁`` / ``▷``)。

        寸法も字の大きさも ``ui/output/nav_buttons.py`` が持つ —— p.5 の
        分散ピッキング窓 (prompt23b) が**同じ見た目**の送りボタンを要求
        しており、2 か所に置けば必ず片方だけがずれる。
        """
        return arrow_button(self, text, tip)

    # -- 列 --------------------------------------------------------------
    def set_series(self, series: Any) -> None:
        """フレーム列を差し替え、先頭を表示する。"""
        self.series = series
        self._index = None
        self._pending_index = None
        self.target_bar.set_series(
            series.targets,
            label_for=series.label_for,
            unit_label=series.unit_label,
        )
        self.show_index(0)

    @property
    def current_index(self) -> int | None:
        return self._index

    @property
    def count(self) -> int:
        return int(getattr(self.series, "count", 0))

    def show_index(self, index: int) -> None:
        """``index`` 番目のフレームを出し、タイトル・バー・ボタンを揃える。"""
        if self.series is None or self.count == 0:
            return
        index = self.series.clamp(index)
        # 1 枚目だけは自動レンジに任せ、以降は切り替えでレンジを保つ。
        keep = self._view_range() if self._index is not None else None
        self.set_frame(self.series.frame_at(index))
        if keep is not None:
            self._set_view_range(keep)
        self._index = index
        self.target_bar.set_index(index)
        self._update_buttons()
        self.indexChanged.emit(index)

    def step(self, delta: int) -> None:
        """``◁`` / ``▷`` および ``←`` / ``→`` の 1 手 (端でクランプ)。"""
        if self.series is None or self.count == 0:
            return
        self.show_index(step_index(self._index or 0, delta, self.count))

    # -- レンジの保存 ------------------------------------------------------
    # 実装は ``WaveformWindow.view_range`` / ``set_view_range`` に上げた
    # (prompt25 確認事項(2)) —— v6 p.2 の軸切り替えが**まったく同じ**
    # 退避・復元を要るためである。この 2 つは既存テストの観測点なので
    # 名前だけ残してある。
    def _view_range(self) -> list[list[float]]:
        return self.view_range()

    def _set_view_range(self, view_range: list[list[float]]) -> None:
        self.set_view_range(view_range)

    # -- スクロールバー ----------------------------------------------------
    def _on_bar_index_changed(self, index: int) -> None:
        """ドラッグ中の再描画を間引く (prompt18 確認事項(3))。

        ラベルとハンドルは ``TargetBar`` 自身が即座に追随する。重いのは
        gather の再描画だけなので、**保留 index を 1 つ持ち、次のイベント
        ループで最後の 1 枚だけ**描く。81 枚を全部描かないための最小限の
        仕掛けで、``QTimer`` を持ち回らずに済む。
        """
        self._pending_index = index
        if self._flush_armed:
            return
        self._flush_armed = True
        QTimer.singleShot(0, self._flush_pending)

    def _flush_pending(self) -> None:
        self._flush_armed = False
        index, self._pending_index = self._pending_index, None
        if index is not None:
            self.show_index(index)

    def flush_pending(self) -> None:
        """保留中の切り替えを今すぐ描く (イベントループを回さないテスト用)。"""
        if self._pending_index is not None:
            self._flush_pending()

    def _update_buttons(self) -> None:
        index = self._index or 0
        self.prev_button.setEnabled(self.count > 0 and index > 0)
        self.next_button.setEnabled(self.count > 0 and index < self.count - 1)

    # -- 配置 / 入力 -------------------------------------------------------
    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._place_buttons()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._place_buttons()

    def _place_buttons(self) -> None:
        """``◁`` / ``▷`` をプロットの左右端・上下方向の中央へ。"""
        place_arrow_buttons(
            self.prev_button,
            self.next_button,
            origin=self._stack.mapTo(self, QPoint(0, 0)),
            size=self._stack.size(),
        )

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        """``←`` / ``→`` は ``◁`` / ``▷`` と同じ (ユーザ確認済みの追加)。"""
        if event.key() == Qt.Key.Key_Left:
            self.step(-1)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Right:
            self.step(+1)
            event.accept()
            return
        super().keyPressEvent(event)
