"""Row placement for a newly applied tool (prompt4.md タスク2, R6 / INV-1).

Applying a tool to a span has to answer one question: **does the new Block
join an existing Row, or does a new Row have to be inserted?** The mock
(``Seismo_UI.pdf`` p.16-23) shows both outcomes:

* p.16-17 — ``High-pass`` is applied to data 2 while data 1 already has one
  in row 0. The new block is *absorbed* into row 0, so the two boxes line
  up horizontally.
* p.19-21 — ``Gain`` is then applied to data 2, whose chain already ends at
  row 0. There is no row after it, so a **new** row 1 is inserted.
* p.22-23 — ``Gain`` for data 1 is absorbed into that same row 1.

The rule that reproduces all three is one line long once stated correctly:

    Find the highest row index that already carries a block touching any
    lane in the span (the span's *chain tip*). The new block must land
    strictly after it, because a lane's Row order **is** its op order
    (``Grid.chains()``). The first existing row past the tip is therefore
    both free for the whole span — by construction, nothing past the tip
    touches these lanes — and the visually aligned choice, so it wins.
    Only when no row exists past the tip is a new row appended.

Keeping this out of the View matters: R6 is described as "行整列の UI 強制",
but the decision is model arithmetic, so it lives in ``app/`` where a test
can drive it with no QApplication (and where ``Document`` can share it).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

from src.seisbricks.core.model.grid import Grid
from src.seisbricks.core.model.ids import LaneId

Reason = Literal["absorbed", "appended"]


@dataclass(frozen=True)
class RowPlacement:
    """Where a new Block over ``span`` goes, and why."""

    row_index: int
    is_new_row: bool
    reason: Reason

    @property
    def absorbed(self) -> bool:
        return self.reason == "absorbed"


def chain_tip_row(grid: Grid, span: Iterable[LaneId]) -> int:
    """Highest row index carrying a block that touches any lane in ``span``.

    ``-1`` when the span is untouched so far (a brand-new column), which is
    exactly the value that makes "the first row after the tip" mean "row 0"
    without a special case.
    """
    lanes = set(span)
    tip = -1
    for row in grid.rows:
        if row.index <= tip:
            continue
        if any(block.span & lanes for block in row.blocks):
            tip = row.index
    return tip


def plan_row_for(grid: Grid, span: Iterable[LaneId]) -> RowPlacement:
    """Decide the Row a new Block over ``span`` belongs in (R6)."""
    lanes = set(span)
    tip = chain_tip_row(grid, lanes)
    later = sorted(row.index for row in grid.rows if row.index > tip)
    if later:
        return RowPlacement(row_index=later[0], is_new_row=False, reason="absorbed")
    next_index = max((row.index for row in grid.rows), default=-1) + 1
    return RowPlacement(row_index=next_index, is_new_row=True, reason="appended")
