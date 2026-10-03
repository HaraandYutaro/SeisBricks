"""ui/docks/progress.py tests (prompt5.md タスク6)."""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt

from src.seisbricks.ui.docks.progress import ProgressDock, format_tqdm_line


def _approx(value: float):
    return pytest.approx(value, abs=1e-3)


def test_starts_idle_and_hidden(qtbot):
    dock = ProgressDock()
    qtbot.addWidget(dock)
    assert dock.fraction == 0.0
    assert not dock.isVisible()
    assert not dock.cancel_button.isEnabled()


def test_set_progress_shows_bar_and_label(qtbot):
    dock = ProgressDock()
    qtbot.addWidget(dock)
    dock.show()

    dock.set_progress(0.42, "inversion")

    assert dock.isVisible()
    assert dock.fraction == _approx(0.42)
    assert dock.stage_label.text() == "inversion"
    assert dock.cancel_button.isEnabled()


def test_set_progress_clamps_out_of_range_values(qtbot):
    dock = ProgressDock()
    qtbot.addWidget(dock)

    dock.set_progress(1.5)
    assert dock.fraction == _approx(1.0)

    dock.set_progress(-0.5)
    assert dock.fraction == _approx(0.0)


def test_cancel_button_emits_cancel_requested(qtbot):
    dock = ProgressDock()
    qtbot.addWidget(dock)
    dock.set_progress(0.1)

    with qtbot.waitSignal(dock.cancelRequested, timeout=1000):
        qtbot.mouseClick(dock.cancel_button, Qt.MouseButton.LeftButton)


def test_set_idle_resets_and_hides(qtbot):
    dock = ProgressDock()
    qtbot.addWidget(dock)
    dock.set_progress(0.9, "running")

    dock.set_idle()

    assert dock.fraction == 0.0
    assert dock.stage_label.text() == ""
    assert not dock.isVisible()
    assert not dock.cancel_button.isEnabled()


@pytest.mark.parametrize(
    ("done", "total", "kwargs", "expected"),
    [
        (
            0,
            16,
            {"desc": "Travel Time Tomography"},
            "Travel Time Tomography:   0%|"
            "░░░░░░░░░░░░░░░░░░░░░░░░| 0/16 [00:00<??:??, ?it/s]",
        ),
        (
            4,
            16,
            {"desc": "T", "elapsed_s": 12.0},
            "T:  25%|██████░░░░░░░░░░░░░░░░░░| 4/16 [00:12<00:36, 3.00s/it]",
        ),
        (
            16,
            16,
            {"desc": "T", "elapsed_s": 48.0},
            "T: 100%|████████████████████████| 16/16 [00:48<00:00, 3.00s/it]",
        ),
        (
            4,
            16,
            {"desc": "T", "elapsed_s": 12.0, "postfix": "776"},
            "T:  25%|██████░░░░░░░░░░░░░░░░░░| 4/16 [00:12<00:36, 3.00s/it] 776",
        ),
        (
            3,
            0,
            {},
            "3it [00:00, ?it/s]",
        ),
    ],
)
def test_format_tqdm_line_matches_expected_string(done, total, kwargs, expected):
    assert format_tqdm_line(done, total, **kwargs) == expected
