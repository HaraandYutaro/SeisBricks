"""``GridMetrics`` の output 行ジオメトリ (prompt8.md タスク1 / p.3).

``layout.py`` は Qt を import しない純算術なので、QApplication 抜きで
座標規則そのものを固定できる — output 行の「row が増えたら下がる」は
まさにその種のルールなので、描画テストではなくここで押さえる。
"""

from __future__ import annotations

import pytest

from src.seisbricks.core.model.grid import Grid, Lane
from src.seisbricks.core.model.group import GroupLane
from src.seisbricks.core.model.ids import LaneId
from src.seisbricks.ui.grid_view.layout import (
    GridMetrics,
    column_slots,
    slot_spans,
    total_slots,
)


def test_output_rule_and_row_follow_the_row_count_linearly():
    """p.3「フィルターの追加などで row が増えたときは output 行も下に移動」。

    1 本増えるごとに正確に 1 row ピッチ (row_height + row_gap) 下がること。
    0 -> 1 本の段差もそこに含まれる。
    """
    metrics = GridMetrics()
    pitch = metrics.row_height + metrics.row_gap
    for n_rows in range(0, 6):
        assert metrics.output_rule_y(n_rows + 1) - metrics.output_rule_y(
            n_rows
        ) == pytest.approx(pitch)
        assert metrics.output_row_y(n_rows + 1) - metrics.output_row_y(
            n_rows
        ) == pytest.approx(pitch)
        assert metrics.output_bottom(n_rows + 1) - metrics.output_bottom(
            n_rows
        ) == pytest.approx(pitch)


def test_output_row_sits_below_the_last_row_in_the_documented_order():
    """最下段 row -> 黒線 -> output 行、の順に並ぶ (p.3)。"""
    metrics = GridMetrics()
    last_row_bottom = metrics.row_y(2) + metrics.row_height

    rule_y = metrics.output_rule_y(3)
    row_y = metrics.output_row_y(3)

    assert rule_y == pytest.approx(last_row_bottom + metrics.output_rule_gap)
    assert row_y == pytest.approx(
        rule_y + metrics.output_rule_width + metrics.output_row_gap
    )
    assert metrics.output_bottom(3) == pytest.approx(row_y + metrics.output_row_height)


def test_output_row_exists_with_zero_rows():
    """row が 1 本も無くても成立すること (ヘッダの直下に出る)。"""
    metrics = GridMetrics()
    header_bottom = metrics.header_y + metrics.header_height

    assert metrics.output_rule_y(0) == pytest.approx(
        header_bottom + metrics.output_rule_gap
    )
    assert metrics.output_row_y(0) > metrics.output_rule_y(0)
    assert metrics.output_bottom(0) > metrics.output_row_y(0)


def test_output_cell_width_matches_the_lane_width():
    """p.3「プレビューアイコン幅は data の横幅に一致させる」。"""
    metrics = GridMetrics()
    for column in range(4):
        x, y, width, height = metrics.output_cell_rect(column, n_rows=2)
        assert x == pytest.approx(metrics.lane_x(column))
        assert width == pytest.approx(metrics.lane_width)
        assert y == pytest.approx(metrics.output_row_y(2))
        assert height == pytest.approx(metrics.output_row_height)


def test_output_cell_is_taller_than_a_row():
    """サムネイルは row より高い (p.3 の実測で 1.5〜2 倍)。"""
    metrics = GridMetrics()
    ratio = metrics.output_row_height / metrics.row_height
    assert 1.5 <= ratio <= 2.0


def test_output_rule_spans_the_same_width_as_a_row_band():
    """黒線はガター込み・最終列の右端まで (row_band_rect と同じ幅)。"""
    metrics = GridMetrics()
    _bx, _by, band_width, _bh = metrics.row_band_rect(0, 5)
    x, y, width, height = metrics.output_rule_rect(2, 5)

    assert x == pytest.approx(metrics.margin_left)
    assert width == pytest.approx(band_width)
    assert y == pytest.approx(metrics.output_rule_y(2))
    assert height == pytest.approx(metrics.output_rule_width)


def test_output_caption_sits_in_the_gutter_like_row_guide():
    """``output`` は ``row N`` と同じ左ガター位置に出る。"""
    metrics = GridMetrics()
    x, y, width, _height = metrics.output_caption_rect(1)
    assert x == pytest.approx(metrics.margin_left)
    assert width == pytest.approx(metrics.gutter_width)
    assert y == pytest.approx(metrics.output_row_y(1))


def test_content_size_keeps_its_existing_meaning():
    """既存テストが参照するので、``content_size`` の戻り値は変えない。

    output 行の分は ``output_bottom`` として別に足す (タスク1)。
    """
    metrics = GridMetrics()
    _width, height = metrics.content_size(3, 2)
    assert height == pytest.approx(
        metrics.row_y(1) + metrics.row_height + metrics.margin_bottom
    )
    assert metrics.output_bottom(2) > metrics.row_y(1) + metrics.row_height


# -- 行の隙間と [+] (prompt13, UImodify_v3.pdf p.1 ①) ------------------------
def test_row_gap_rect_sits_exactly_between_two_row_bands():
    """隙間は「前の row の下端」と「次の row の上端」にぴたりと収まる。"""
    metrics = GridMetrics()
    for position in (1, 2, 3):
        x, y, width, height = metrics.row_gap_rect(position, 4)
        assert y == pytest.approx(metrics.row_y(position - 1) + metrics.row_height)
        assert y + height == pytest.approx(metrics.row_y(position))
        _bx, _by, band_width, _bh = metrics.row_band_rect(position, 4)
        assert x == pytest.approx(metrics.margin_left)
        assert width == pytest.approx(band_width)


def test_the_first_row_gap_sits_under_the_header():
    """先頭の隙間はヘッダ下端と ``row_y(0)`` の間。"""
    metrics = GridMetrics()
    _x, y, _width, height = metrics.row_gap_rect(0, 3)
    assert y == pytest.approx(metrics.header_y + metrics.header_height)
    assert y + height == pytest.approx(metrics.row_y(0))


def test_the_trailing_row_gap_stops_at_the_output_rule():
    """末尾の隙間は最終 row と ``output`` の黒罫線の間に収まる (v3 p.1)。"""
    metrics = GridMetrics()
    for n_rows in (0, 1, 3):
        _x, y, _width, height = metrics.row_gap_rect(n_rows, 3)
        last_bottom = (
            metrics.row_y(n_rows - 1) + metrics.row_height
            if n_rows
            else metrics.header_y + metrics.header_height
        )
        assert y == pytest.approx(last_bottom)
        assert y + height == pytest.approx(metrics.output_rule_y(n_rows))


def test_row_gap_at_answers_inside_a_gap_and_none_inside_a_row():
    metrics = GridMetrics()
    n_rows = 2
    for position in range(n_rows + 1):
        _x, y, _w, height = metrics.row_gap_rect(position, 3)
        assert metrics.row_gap_at(y + height / 2, n_rows) == position
    for position in range(n_rows):
        middle = metrics.row_y(position) + metrics.row_height / 2
        assert metrics.row_gap_at(middle, n_rows) is None
    assert metrics.row_gap_at(metrics.index_row_y, n_rows) is None
    assert metrics.row_gap_at(metrics.output_row_y(n_rows), n_rows) is None


def test_a_grid_with_n_rows_has_n_plus_one_gaps():
    """「row が 2 本なら + は 3 個」(v3 p.1 の赤丸①)。"""
    metrics = GridMetrics()
    for n_rows in range(0, 4):
        positions = [
            metrics.row_gap_at(
                metrics.row_gap_rect(position, 3)[1] + metrics.row_gap / 2, n_rows
            )
            for position in range(n_rows + 1)
        ]
        assert positions == list(range(n_rows + 1))


def test_row_plus_rect_sits_in_the_gutter_inside_its_gap():
    metrics = GridMetrics()
    for position in (0, 1, 2):
        px, py, pw, ph = metrics.row_plus_rect(position)
        gx, gy, _gw, gh = metrics.row_gap_rect(position, 3)
        assert px >= gx
        assert px + pw <= metrics.margin_left + metrics.gutter_width
        assert gy <= py and py + ph <= gy + gh
        # ``row N`` ラベルと同じ右端に揃う (v3 p.1 は縦一列に並べている)
        assert px + pw == pytest.approx(
            metrics.margin_left + metrics.gutter_width - metrics.gutter_text_inset
        )


def test_the_widened_row_gap_is_still_a_gap_not_a_row():
    """クリックできる太さにはしたが、``ui_compsition.pdf`` の比率は崩さない。"""
    metrics = GridMetrics()
    assert metrics.row_gap >= 10.0
    assert metrics.row_gap < metrics.row_height / 3


def test_widening_the_row_gap_keeps_the_output_row_one_pitch_per_row():
    """既存テスト (output 行は 1 row = 1 ピッチ) が広げた後も成り立つ。"""
    wide = GridMetrics(row_gap=24.0, output_rule_gap=24.0)
    pitch = wide.row_height + wide.row_gap
    for n_rows in range(0, 4):
        assert wide.output_row_y(n_rows + 1) - wide.output_row_y(
            n_rows
        ) == pytest.approx(pitch)
        _x, y, _w, height = wide.row_gap_rect(n_rows, 3)
        assert y + height == pytest.approx(wide.output_rule_y(n_rows))


# ============ スロット幾何 (prompt19.md タスク1, UImodify_v4.pdf p.3) =======
def _lane(name: str, order: int) -> Lane:
    return Lane(id=LaneId(name), data=None, order=order)


def _group(name: str, order: int, members: int) -> GroupLane:
    """A GroupLane that folded ``members`` plain lanes."""
    return GroupLane(
        id=LaneId(name),
        name=name,
        child=Grid(lanes=[_lane(f"{name}.{i}", i) for i in range(members)]),
        order=order,
    )


def test_slot_spans_gives_a_group_as_many_slots_as_it_folded():
    """v4 p.3 修正案 1「Group 化したときに、group の横幅を小さくしない」。

    ``Lane`` は 1 スロット、``GroupLane`` は ``member_count()`` スロット。
    先頭スロットは左から詰まっている (穴は開かない) こと。
    """
    columns = [_lane("a", 0), _group("g", 1, 5), _lane("b", 2)]

    assert [column_slots(column) for column in columns] == [1, 5, 1]
    assert columns[1].member_count() == 5
    assert [(first, n) for _c, first, n in slot_spans(columns)] == [
        (0, 1),
        (1, 5),
        (6, 1),
    ]
    assert total_slots(columns) == 7
    assert [c for c, _f, _n in slot_spans(columns)] == columns


def test_a_column_right_of_a_group_keeps_the_x_it_had_unfolded():
    """畳んでも右の列は動かない —— これが「幅を小さくしない」の見える形。"""
    metrics = GridMetrics()
    flat = [_lane(f"l{i}", i) for i in range(7)]
    folded = [_lane("l0", 0), _group("g", 1, 5), _lane("l6", 2)]

    _c, flat_last, _n = slot_spans(flat)[-1]
    _c, folded_last, _n = slot_spans(folded)[-1]

    assert flat_last == folded_last == 6
    assert metrics.lane_x(folded_last) == pytest.approx(metrics.lane_x(flat_last))


def test_column_rect_spans_exactly_its_slots():
    """5 スロットの箱 = 5 列ぶん、内側の隙間まで含めた幅。"""
    metrics = GridMetrics()

    x, y, width, height = metrics.column_rect(1, 5, metrics.header_y, 46.0)

    assert x == pytest.approx(metrics.slot_x(1))
    assert width == pytest.approx(5 * metrics.lane_pitch - metrics.lane_gap)
    assert (y, height) == (metrics.header_y, 46.0)
    # 5 列を並べたときの左端から右端までと、1 px も違わないこと
    assert x + width == pytest.approx(metrics.lane_x(5) + metrics.lane_width)


def test_the_group_bar_and_its_analysis_block_line_up():
    """v4 p.3「group と group 解析ブロックの横幅は合わせる。」

    左端も右端も —— 赤い点線が縦に 2 本引かれているのはそのため。
    """
    metrics = GridMetrics()
    bar = metrics.header_rect(2, n_slots=3)
    block = metrics.analysis_rect(400.0, 2, 3, 60.0)

    assert block[0] == pytest.approx(bar[0])
    assert block[2] == pytest.approx(bar[2])
    assert block[0] + block[2] == pytest.approx(bar[0] + bar[2])


def test_a_narrow_group_widens_only_its_analysis_block():
    """確認事項(2): 文字が収まらないと解析ブロックだけが右へ伸びる。

    上段のバーは動かない (「いちいち group の横幅が変化したらチャカチャカ
    やかましい」)。左端は揃ったままであること。
    """
    metrics = GridMetrics()
    bar = metrics.header_rect(1, n_slots=1)
    block = metrics.analysis_rect(400.0, 1, 1, 60.0, min_width=520.0)

    assert block[0] == pytest.approx(bar[0]), "左端は揃ったまま"
    assert block[2] == pytest.approx(520.0)
    assert block[2] > bar[2]
    # 十分広いグループでは min_width は効かない (幅はグループのまま)
    wide = metrics.analysis_rect(400.0, 1, 5, 60.0, min_width=520.0)
    assert wide[2] == pytest.approx(metrics.slot_width(5))


# ------------------- 解析プレビュー (prompt21, UImodify_v5.pdf p.2)
def test_the_preview_shares_the_analysis_blocks_x_and_width():
    """受け入れ条件「プレビューの横幅が解析ブロックと揃っている」.

    幅の式が 1 本しかないこと (``analysis_span_width``) をここで固定する ——
    2 か所に書けば、``Run`` の文字が 1 つ増えた日に片方だけ広がる。
    """
    metrics = GridMetrics()
    for first_slot, n_slots, min_width in ((0, 1, 0.0), (2, 3, 0.0), (1, 1, 520.0)):
        block = metrics.analysis_rect(400.0, first_slot, n_slots, 60.0, min_width=min_width)
        preview = metrics.analysis_preview_rect(
            460.0, first_slot, n_slots, min_width=min_width
        )
        assert preview[0] == pytest.approx(block[0])
        assert preview[2] == pytest.approx(block[2])


def test_the_preview_height_is_fixed_and_independent_of_the_block():
    """固定高 —— Run のたびに違う量だけ縦が動くのを避ける。"""
    metrics = GridMetrics()
    short = metrics.analysis_preview_rect(100.0, 0, 2)
    tall = metrics.analysis_preview_rect(900.0, 0, 2)

    assert short[3] == pytest.approx(metrics.analysis_preview_height)
    assert short[3] == pytest.approx(tall[3])
    assert metrics.analysis_preview_height == pytest.approx(140.0)


def test_the_preview_starts_where_it_is_told_to():
    metrics = GridMetrics()
    assert metrics.analysis_preview_rect(377.0, 0, 2)[1] == pytest.approx(377.0)


def test_the_preview_honours_the_analysis_min_width_floor():
    """グループが狭すぎるときの下限も共有する。"""
    metrics = GridMetrics()
    preview = metrics.analysis_preview_rect(0.0, 0, 1)
    assert preview[2] >= metrics.analysis_min_width


def test_column_at_answers_a_slot_and_still_none_in_the_gaps():
    """当たり判定はスロット番号を返す。列間の隙間は今までどおり ``None``。"""
    metrics = GridMetrics()

    assert metrics.column_at(metrics.slot_x(0) + 1.0, 7) == 0
    assert metrics.column_at(metrics.slot_x(3) + metrics.lane_width / 2, 7) == 3
    assert metrics.column_at(metrics.slot_x(6) + metrics.lane_width - 1, 7) == 6
    # 隙間 / ガター / 端の外
    assert metrics.column_at(metrics.slot_x(1) - metrics.lane_gap / 2, 7) is None
    assert metrics.column_at(metrics.content_left - 1.0, 7) is None
    assert metrics.column_at(metrics.slot_x(7) + 1.0, 7) is None
