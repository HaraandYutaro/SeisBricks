"""Left palette section minimize/restore (prompt10.md, UImodify_v2.pdf p.1).

Offscreen (``QT_QPA_PLATFORM=offscreen``, pinned in
``tests/seisbricks/conftest.py``).
"""

from __future__ import annotations

import pytest

from src.seisbricks.adapters.group_ops import build_group_registry
from src.seisbricks.ui.palette.section_frame import (
    MINIMIZE_GLYPH,
    RESTORE_GLYPH,
    SectionFrame,
)

SMALL = {"n_channels": 6, "n_samples": 256, "noise": 0.0}


@pytest.fixture
def group_registry():
    return build_group_registry(include_synthetic=True)


# ------------------------------------------------------------ SectionFrame
def test_section_frame_toggle_hides_and_restores_the_body(qtbot):
    from PySide6.QtWidgets import QLabel

    body = QLabel("body")
    section = SectionFrame("Tools", body)
    qtbot.addWidget(section)

    assert section.is_expanded is True
    assert body.isVisible() or not section.isVisible()  # not yet shown

    section.show()
    qtbot.waitExposed(section)
    assert body.isVisible() is True

    section._minimize_button.click()
    assert section.is_expanded is False
    assert body.isVisible() is False

    section._minimize_button.click()
    assert section.is_expanded is True
    assert body.isVisible() is True


def test_section_frame_glyph_flips_on_collapse(qtbot):
    from PySide6.QtWidgets import QLabel

    section = SectionFrame("Tools", QLabel("body"))
    qtbot.addWidget(section)

    assert section._minimize_button.text() == MINIMIZE_GLYPH

    section._minimize_button.click()
    assert section._minimize_button.text() == RESTORE_GLYPH

    section._minimize_button.click()
    assert section._minimize_button.text() == MINIMIZE_GLYPH


def test_section_frame_set_expanded_by_user_marks_the_flag(qtbot):
    from PySide6.QtWidgets import QLabel

    section = SectionFrame("Group tools", QLabel("body"))
    qtbot.addWidget(section)

    assert section.was_toggled_by_user is False
    section.set_expanded(False)  # programmatic (auto-control)
    assert section.was_toggled_by_user is False

    section.set_expanded(True, by_user=True)
    assert section.was_toggled_by_user is True


# ----------------------------------------------------------- CommandPalette
def test_open_input_data_has_no_minimize_button(main_window):
    assert main_window.command_palette.open_data_section._minimize_button is None


def test_section_titles_still_matches_pdf_order(main_window):
    """Regression: prompt10 must not disturb the PDF-ordered section list."""
    assert main_window.command_palette.section_titles() == [
        "Open/input data",
        "Tools",
        "Group tools",
        "Parameter settings",
    ]


def test_collapsing_a_section_grows_parameter_settings(qtbot, main_window):
    main_window.show()
    qtbot.waitExposed(main_window)

    palette = main_window.command_palette
    before = palette.param_section.height()

    # "Group tools" starts collapsed with no groups (タスク3), so exercise
    # the space hand-off with "Tools", which starts expanded.
    palette.set_section_expanded("Tools", False)
    qtbot.wait(10)

    after = palette.param_section.height()
    assert after > before


def test_collapsing_a_section_zeroes_its_stretch(main_window):
    palette = main_window.command_palette
    palette.set_section_expanded("Tools", False)
    index = palette._layout.indexOf(palette.tools_section)
    assert palette._layout.stretch(index) == 0

    palette.set_section_expanded("Tools", True)
    index = palette._layout.indexOf(palette.tools_section)
    assert palette._layout.stretch(index) == 1


def test_all_sections_collapsed_does_not_break_layout(qtbot, main_window):
    main_window.show()
    qtbot.waitExposed(main_window)

    palette = main_window.command_palette
    for name in ("Tools", "Group tools", "Parameter settings"):
        palette.set_section_expanded(name, False)
    qtbot.wait(10)

    assert palette.isVisible() is True
    for name in ("Tools", "Group tools", "Parameter settings"):
        assert palette.is_section_expanded(name) is False


# ------------------------------------------------------- auto-minimize
def test_group_tools_starts_collapsed_with_no_groups(main_window):
    assert main_window.command_palette.is_section_expanded("Group tools") is False


def test_group_tools_auto_expands_when_a_group_is_made(qtbot, registry, cache, group_registry):
    from src.seisbricks.ui.main_window import MainWindow

    window = MainWindow(registry=registry, cache=cache, group_registry=group_registry)
    qtbot.addWidget(window)
    assert window.command_palette.is_section_expanded("Group tools") is False

    lanes = [
        window.controller.add_synthetic_lane(name=f"s{i}", **SMALL) for i in range(2)
    ]
    window.controller.recompute_now()
    window.grid_view.select_lanes([lane.id for lane in lanes])
    window.make_group()

    assert window.controller.document.all_groups()
    assert window.command_palette.is_section_expanded("Group tools") is True


def test_group_tools_auto_collapses_when_groups_go_back_to_zero(
    qtbot, registry, cache, group_registry
):
    from src.seisbricks.ui.main_window import MainWindow

    window = MainWindow(registry=registry, cache=cache, group_registry=group_registry)
    qtbot.addWidget(window)

    lanes = [
        window.controller.add_synthetic_lane(name=f"s{i}", **SMALL) for i in range(2)
    ]
    window.controller.recompute_now()
    window.grid_view.select_lanes([lane.id for lane in lanes])
    window.make_group()
    assert window.command_palette.is_section_expanded("Group tools") is True

    # No dissolve command exists yet (that is prompt11's territory) — drop
    # the group directly and re-notify to exercise the "back to zero" path.
    document = window.controller.document
    document.grid.group_lanes.clear()
    document.notify()

    assert document.all_groups() == []
    assert window.command_palette.is_section_expanded("Group tools") is False


def test_manual_toggle_disables_auto_control(qtbot, registry, cache, group_registry):
    from src.seisbricks.ui.main_window import MainWindow

    window = MainWindow(registry=registry, cache=cache, group_registry=group_registry)
    qtbot.addWidget(window)
    assert window.command_palette.is_section_expanded("Group tools") is False

    # User manually opens it while there are still no groups.
    window.command_palette.set_section_expanded("Group tools", True, by_user=True)
    assert window.command_palette.is_section_expanded("Group tools") is True

    # Document changes (e.g. adding a plain lane) must not re-close it.
    window.controller.add_synthetic_lane(name="s0", **SMALL)
    window.controller.recompute_now()
    assert window.command_palette.is_section_expanded("Group tools") is True

    # Nor does making an actual group (which would otherwise auto-expand
    # an untouched section) get to override the user's choice back to closed
    # first, and dissolving must not auto-close it either.
    lanes = [
        window.controller.add_synthetic_lane(name=f"g{i}", **SMALL) for i in range(2)
    ]
    window.controller.recompute_now()
    window.grid_view.select_lanes([lane.id for lane in lanes])
    window.make_group()
    document = window.controller.document
    document.grid.group_lanes.clear()
    document.notify()
    assert window.command_palette.is_section_expanded("Group tools") is True


def test_set_group_selected_enable_disable_unaffected_by_collapse(
    qtbot, registry, cache, group_registry
):
    """既存の enable/disable(GroupLane 選択)は、開閉と独立していること。"""
    from src.seisbricks.ui.main_window import MainWindow

    window = MainWindow(registry=registry, cache=cache, group_registry=group_registry)
    qtbot.addWidget(window)

    lanes = [
        window.controller.add_synthetic_lane(name=f"s{i}", **SMALL) for i in range(2)
    ]
    window.controller.recompute_now()
    window.grid_view.select_lanes([lane.id for lane in lanes])
    window.make_group()
    group = window.controller.document.all_groups()[0]

    # Force the section back closed (as if the user did it) and confirm the
    # unrelated enable/disable channel still flips on selection.
    window.command_palette.set_section_expanded("Group tools", False, by_user=True)
    window.grid_view.select_group(group.id)
    assert window.command_palette.group_tool_palette.is_enabled_for_group is True
