"""ZoomPalette: the [-][slider][+][label] block floated over ``GridStackView``
(prompt33_2, T2 → prompt34_1, T1: v13 design edit → prompt36_1, T1: moved to
``ui/palette/`` and pinned in front of the block UI, immune to scrolling).

``ZoomPalette`` stays a pure display: clamping and applying the zoom value
is ``GridStackView``'s job (plan33 §4.4.4, plan34 §6.1). It holds no zoom
state of its own — the slider position and label text are derived displays,
updated only via ``set_zoom_display``. Placement (``move``/``resize``/
``raise_()``) is likewise not this widget's job — that is
``GridStackView._position_zoom_palette()`` (plan36 §6.4).
"""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QWidget,
)

SLIDER_STEPS = 1000


def zoom_to_fraction(zoom: float, zoom_min: float, zoom_max: float) -> float:
    """Zoom factor -> slider position in ``[0.0, 1.0]``.

    0.5 is exactly 100% (original size) by construction, regardless of
    ``zoom_min``/``zoom_max`` — required by v13 requirement Z11 (plan34
    §4.4.2). A naive linear map would put 100% at 1/3 for the current
    0.5-2.0 range, breaking the "midpoint = 100%" requirement.
    """
    if zoom <= 1.0:
        span = 1.0 - zoom_min
        return 0.0 if span <= 0 else 0.5 * (zoom - zoom_min) / span
    span = zoom_max - 1.0
    return 1.0 if span <= 0 else 0.5 + 0.5 * (zoom - 1.0) / span


def fraction_to_zoom(fraction: float, zoom_min: float, zoom_max: float) -> float:
    """Inverse of :func:`zoom_to_fraction`. 0.5 maps back to exactly 100%."""
    if fraction <= 0.5:
        return zoom_min + (fraction / 0.5) * (1.0 - zoom_min)
    return 1.0 + ((fraction - 0.5) / 0.5) * (zoom_max - 1.0)


class ZoomSlider(QSlider):
    """Horizontal slider styled after the v13 mock: a thin black groove, a
    black rectangular handle (Z12), and a self-painted reference tick at
    100% (Z11, plan34 §4.4.3).
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        zoom_min: float = 0.5,
        zoom_max: float = 2.0,
    ) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._zoom_min = zoom_min
        self._zoom_max = zoom_max
        self.setRange(0, SLIDER_STEPS)
        self.setFixedWidth(160)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setStyleSheet(
            "QSlider::groove:horizontal {"
            " height: 2px;"
            " background: #000;"
            "}"
            "QSlider::handle:horizontal {"
            " width: 4px;"
            " height: 12px;"
            " background: #000;"
            " border-radius: 0px;"
            " margin: -5px 0;"
            "}"
        )

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        rect = self.contentsRect()
        handle_w = 4
        fraction = zoom_to_fraction(1.0, self._zoom_min, self._zoom_max)
        x = rect.left() + handle_w / 2 + fraction * (rect.width() - handle_w)
        center_y = rect.center().y()
        painter.fillRect(
            int(round(x)), int(center_y - 6), 1, 12, Qt.GlobalColor.black
        )
        painter.end()
        super().paintEvent(event)


class ZoomPalette(QWidget):
    """A small rounded-frame widget: ``[-] [slider] [+] [label]`` (v13, Z9).

    Holds no zoom state — ``GridStackView._zoom`` is the single source of
    truth (plan34 §6.1). This widget only requests changes
    (``zoomInRequested`` / ``zoomOutRequested`` / ``zoomRequested``) and
    displays them (``set_zoom_display``).
    """

    zoomInRequested = Signal()
    zoomOutRequested = Signal()
    zoomRequested = Signal(float)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        zoom_min: float = 0.5,
        zoom_max: float = 2.0,
    ) -> None:
        super().__init__(parent)
        self._zoom_min = zoom_min
        self._zoom_max = zoom_max
        self.setStyleSheet(
            "ZoomPalette {"
            " background: rgba(255, 255, 255, 220);"
            " border: 1px solid rgba(0, 0, 0, 60);"
            " border-radius: 6px;"
            "}"
        )

        self.zoom_out_button = QPushButton("-", self)
        self.slider = ZoomSlider(self, zoom_min=zoom_min, zoom_max=zoom_max)
        self.zoom_in_button = QPushButton("+", self)
        self.zoom_label = QLabel("100%", self)
        self.zoom_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.zoom_label.setMinimumWidth(34)

        for button in (self.zoom_out_button, self.zoom_in_button):
            button.setFixedSize(24, 24)
            button.setFlat(True)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)
        layout.addWidget(self.zoom_out_button)
        layout.addWidget(self.slider)
        layout.addWidget(self.zoom_in_button)
        layout.addWidget(self.zoom_label)

        self.zoom_out_button.clicked.connect(self.zoomOutRequested)
        self.zoom_in_button.clicked.connect(self.zoomInRequested)
        self.slider.valueChanged.connect(self._on_slider_value_changed)

    def _on_slider_value_changed(self, value: int) -> None:
        fraction = value / SLIDER_STEPS
        zoom = fraction_to_zoom(fraction, self._zoom_min, self._zoom_max)
        self.zoomRequested.emit(zoom)

    def set_zoom_display(self, zoom: float) -> None:
        """Update the slider position and label to reflect ``zoom``.

        Does not own or store the value (plan34 §6.1). ``QSignalBlocker``
        prevents ``slider.valueChanged`` from re-entering the
        ``zoomRequested`` -> ``set_zoom`` -> ``zoomChanged`` loop
        (plan34 §4.4.4, §12 R2).
        """
        fraction = zoom_to_fraction(zoom, self._zoom_min, self._zoom_max)
        with QSignalBlocker(self.slider):
            self.slider.setValue(round(fraction * SLIDER_STEPS))
        self.zoom_label.setText(f"{round(zoom * 100)}%")
