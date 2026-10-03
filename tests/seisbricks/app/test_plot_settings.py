"""app/plot_settings.py (prompt26 タスク1, UImodify_v6.pdf p.3)。

**``QApplication`` を作らない**。p.3 のフォームの判断 ——「空欄 = 自動」
「``log`` は 0 以下と両立しない」「補助間隔は主軸間隔とセット」「上端 <
下端でも矛盾なく効く」—— はすべてここで測る。``QDialog`` の中に書いて
あったら 1 行も測れない類の判断だからこそ、``app/`` に置いてある。
"""

from __future__ import annotations

import math

import pytest

from src.seisbricks.app.plot_settings import (
    AxisSettings,
    PlotSettings,
    format_optional_float,
    parse_optional_float,
    sanitized,
    validate,
    view_range,
)


# ------------------------------------------------ parse_optional_float
def test_an_empty_field_means_automatic():
    """確認事項(1) の芯: **空欄 = 自動**。だから ``QDoubleSpinBox`` は使えない。"""
    assert parse_optional_float("") is None
    assert parse_optional_float("   ") is None
    assert parse_optional_float(None) is None


def test_a_full_width_space_is_still_an_empty_field():
    """日本語 IME で数値を打つと全角空白が混ざる。"""
    assert parse_optional_float("　") is None
    assert parse_optional_float(" 　 ") is None


def test_a_number_is_parsed_with_the_surrounding_spaces_stripped():
    assert parse_optional_float("1.5") == 1.5
    assert parse_optional_float(" -2 ") == -2.0
    assert parse_optional_float("1e-3") == 1e-3
    assert parse_optional_float("１．５") == 1.5  # 全角も読む


def test_a_non_number_is_refused_with_a_japanese_reason():
    with pytest.raises(ValueError) as error:
        parse_optional_float("abc")
    assert "数値" in str(error.value)


def test_format_optional_float_is_the_inverse():
    assert format_optional_float(None) == ""
    assert format_optional_float(1.5) == "1.5"
    assert parse_optional_float(format_optional_float(0.25)) == 0.25


# ------------------------------------------------------------ view_range
def test_the_range_is_sorted_even_when_the_top_is_below_the_bottom():
    """「上端」「下端」は**表示の**上下であって値の大小ではない。

    時間軸は下向き (``invertY(True)``) なので上端 < 下端になる。
    ユーザが逆に入れても ``setRange`` には ``(min, max)`` を渡す
    (p.3 左, 読み取り 1)。
    """
    assert view_range(AxisSettings(lo=2.0, hi=0.1)) == (0.1, 2.0)
    assert view_range(AxisSettings(lo=0.1, hi=2.0)) == (0.1, 2.0)


def test_one_sided_bounds_mean_automatic():
    """半端なレンジは作らない。"""
    assert view_range(AxisSettings(lo=1.0)) is None
    assert view_range(AxisSettings(hi=1.0)) is None
    assert view_range(AxisSettings()) is None


def test_log_ranges_are_converted_to_log10():
    """確認事項(3) の実測: ``log`` では ``ViewBox`` のレンジは ``log10`` 値。"""
    span = view_range(AxisSettings(lo=0.1, hi=100.0, scale="log"))
    assert span == pytest.approx((-1.0, 2.0))


def test_a_log_range_that_touches_zero_is_not_converted():
    """``log10(0) = -inf`` のレンジは作らない (``validate`` が先に断る)。"""
    assert view_range(AxisSettings(lo=0.0, hi=10.0, scale="log")) is None
    assert view_range(AxisSettings(lo=-5.0, hi=10.0, scale="log")) is None


# -------------------------------------------------------------- validate
def test_the_default_settings_are_applied_without_complaint():
    assert validate(PlotSettings()) == []


def test_log_with_a_bound_at_or_below_zero_is_refused_in_japanese():
    reasons = validate(
        PlotSettings(y=AxisSettings(lo=0.0, hi=1.0, scale="log"))
    )
    assert len(reasons) == 1
    assert "Y 軸" in reasons[0] and "log" in reasons[0] and "上端" in reasons[0]


def test_log_with_data_at_or_below_zero_is_refused():
    """範囲を空にしても、**データ**が 0 以下なら断る (確認事項(3))。

    時間軸は ``t=0`` から始まるので、これが実際に効く道である ——
    黙って空のプロットにしない。
    """
    reasons = validate(
        PlotSettings(y=AxisSettings(scale="log")), data_min_y=0.0
    )
    assert len(reasons) == 1
    assert "データ" in reasons[0]


def test_a_minor_spacing_without_a_major_one_is_refused():
    """確認事項(4): 補助間隔は主軸間隔が無いと意味を持てない。"""
    reasons = validate(PlotSettings(x=AxisSettings(minor=0.5)))
    assert reasons == ["X 軸: 補助間隔は主軸間隔と一緒に指定してください。"]

    assert validate(PlotSettings(x=AxisSettings(major=1.0, minor=0.5))) == []
    assert validate(PlotSettings(x=AxisSettings(major=1.0))) == []


def test_equal_bounds_are_refused():
    reasons = validate(PlotSettings(x=AxisSettings(lo=3.0, hi=3.0)))
    assert len(reasons) == 1
    assert "左端" in reasons[0] and "右端" in reasons[0]


def test_a_non_positive_spacing_is_refused():
    """``setTickSpacing(0)`` は pyqtgraph の中でゼロ除算になる。"""
    reasons = validate(PlotSettings(x=AxisSettings(major=0.0)))
    assert len(reasons) == 1
    assert "主軸間隔" in reasons[0]


def test_a_view_that_cannot_do_log_refuses_with_its_own_reason():
    """確認事項(3): 選択肢は消さない —— **押せるが断る**。"""
    reasons = validate(
        PlotSettings(y=AxisSettings(lo=1.0, hi=10.0, scale="log")),
        log_unsupported={"y": "この波形図では log スケールを使えません。"},
    )
    assert reasons == ["Y 軸: この波形図では log スケールを使えません。"]


def test_every_reason_is_collected_not_just_the_first():
    reasons = validate(
        PlotSettings(
            x=AxisSettings(minor=0.5),
            y=AxisSettings(lo=0.0, hi=1.0, scale="log"),
        )
    )
    assert len(reasons) == 2


# ------------------------------------------------------------- sanitized
def test_sanitized_drops_only_the_log_that_would_be_refused():
    """保存済みプロジェクトが持ち帰った ``log`` の受け皿。"""
    settings = PlotSettings(
        x=AxisSettings(lo=1.0, hi=10.0, scale="log"),
        y=AxisSettings(lo=1.0, hi=10.0, scale="log"),
    )
    result = sanitized(settings, log_unsupported={"y": "使えません。"})

    assert result.x.scale == "log"
    assert result.y.scale == "linear"
    assert result.y.lo == 1.0  # ほかの欄は落とさない


def test_sanitized_returns_the_same_object_when_nothing_is_refused():
    settings = PlotSettings(title="題")
    assert sanitized(settings) is settings


# ---------------------------------------------------- to_dict / from_dict
def test_the_round_trip_is_lossless():
    settings = PlotSettings(
        title="現場 A の記録",
        x=AxisSettings(label="距離 [m]", lo=0.0, hi=48.0, major=10.0, minor=2.0),
        y=AxisSettings(label="時間 [s]", lo=0.0, hi=0.5, scale="linear"),
    )
    assert PlotSettings.from_dict(settings.to_dict()) == settings


def test_unknown_keys_are_ignored_and_missing_ones_default_to_automatic():
    """キーが無い旧いプロジェクトは「全部自動」で開ける (確認事項(6))。"""
    restored = PlotSettings.from_dict(
        {"title": "題", "future": 1, "x": {"lo": 1.0, "unknown": "?"}}
    )
    assert restored.title == "題"
    assert restored.x.lo == 1.0
    assert restored.x.hi is None
    assert restored.y == AxisSettings()
    assert PlotSettings.from_dict({}) == PlotSettings()
    assert PlotSettings.from_dict(None).is_default


def test_an_unknown_scale_falls_back_to_linear():
    assert PlotSettings.from_dict({"x": {"scale": "ln"}}).x.scale == "linear"


def test_is_default_is_true_only_for_the_untouched_form():
    assert PlotSettings().is_default
    assert not PlotSettings(title="題").is_default
    assert not PlotSettings(x=AxisSettings(lo=1.0)).is_default


def test_the_title_survives_a_json_round_trip_in_japanese():
    import json

    settings = PlotSettings(title="速度構造 (S 波)")
    payload = json.loads(json.dumps(settings.to_dict(), ensure_ascii=False))
    assert PlotSettings.from_dict(payload).title == "速度構造 (S 波)"


def test_log10_of_the_view_range_matches_math_log10():
    span = view_range(AxisSettings(lo=2.0, hi=2000.0, scale="log"))
    assert span == pytest.approx((math.log10(2.0), math.log10(2000.0)))


# ============================ v7 (prompt27): カラーマップ / 補完 / カラーバー
# p.2/p.3 右欄でフォームに加わった 5 つ。測るのは往復と検証だけで、
# 「どの欄を出すか」は ``ui/test_plot_settings_dialog.py`` の持ち物である。
def test_the_v7_fields_round_trip():
    settings = PlotSettings(
        cmap="viridis",
        interpolation="bilinear",
        colorbar_label="振幅",
        colorbar_vmin=0.0,
        colorbar_vmax=0.2,
    )

    assert PlotSettings.from_dict(settings.to_dict()) == settings


def test_a_project_saved_before_v7_opens_with_everything_automatic():
    """キーが無い旧形式 —— prompt26 までに保存したプロジェクト。"""
    old = {"title": "現場 A", "x": {"label": "距離 [m]"}, "y": {}}

    settings = PlotSettings.from_dict(old)

    assert settings.title == "現場 A"
    assert settings.cmap == ""
    assert settings.interpolation == ""
    assert settings.colorbar_label == ""
    assert settings.colorbar_vmin is None
    assert settings.colorbar_vmax is None


def test_the_v7_fields_do_not_disturb_is_default():
    assert PlotSettings().is_default
    assert not PlotSettings(cmap="jet").is_default
    assert not PlotSettings(colorbar_vmax=1.0).is_default


def test_a_collapsed_colorbar_range_is_refused_in_japanese():
    """最大値 = 最小値 は正規化が 0 除算になる (タスク3)。"""
    reasons = validate(PlotSettings(colorbar_vmin=0.5, colorbar_vmax=0.5))

    assert reasons == ["カラーバー: 最大値と最小値が同じ値です (0.5)。"]


def test_a_reversed_colorbar_range_is_allowed():
    """大小が逆でも断らない —— 軸の 上端/下端 と同じ扱いである。"""
    assert validate(PlotSettings(colorbar_vmin=1.0, colorbar_vmax=0.0)) == []


def test_one_sided_colorbar_bounds_are_allowed():
    """片側だけ = もう片方は自動 (フレーム由来の 2–98% クリップ)。"""
    assert validate(PlotSettings(colorbar_vmax=0.2)) == []
    assert validate(PlotSettings(colorbar_vmin=0.0)) == []


def test_the_colormap_and_interpolation_are_not_validated():
    """``QComboBox`` が有効な名前しか選ばせないので、ここでは見ない
    (タスク3)。腐った文字列が届いても**断らない**ことを固定しておく。"""
    assert validate(PlotSettings(cmap="腐った名前", interpolation="???")) == []
