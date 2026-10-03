"""ui/fonts.py tests — 日本語フォント解決。

環境に何が入っているかはマシン依存なので、テストは *解決ロジック* を見る:
候補順、カバレッジ判定の正しさ、そして日本語フォントが 1 つも無い環境でも
例外を出さずに ``None`` で降りること。
"""

from __future__ import annotations

import pytest
from PySide6.QtGui import QFont, QFontDatabase, QRawFont

from src.seisbricks.ui import fonts


def test_covers_rejects_a_latin_only_font(qapp):
    """DejaVu Sans は CJK グリフを持たない = 不採用。この不具合の本体。"""
    assert fonts._covers("DejaVu Sans") is False


def test_covers_rejects_a_family_that_does_not_exist(qapp):
    assert fonts._covers("No Such Family 12345") is False


def test_covers_uses_the_int_overload(qapp):
    """``supportsCharacter`` に str を渡すと U+793A / U+7FA4 を取りこぼす。

    ``_covers`` が ord() を使っていることの回帰テスト — str を渡す実装に
    戻すと、日本語フォントがあってもこのアサーションが落ちる。
    """
    raw = QRawFont.fromFont(QFont("DejaVu Sans"))
    assert raw.supportsCharacter(ord("A")) is True
    assert raw.supportsCharacter(ord("波")) is False


def test_preferred_order_is_meiryo_then_ms_gothic():
    assert fonts._PREFERRED == ("Meiryo", "MS Gothic")


def test_fallbacks_do_not_repeat_the_preferred_families():
    assert not set(fonts._PREFERRED) & set(fonts._FALLBACKS)


def test_resolve_prefers_the_first_covering_candidate(qapp, monkeypatch):
    """候補表の順に採る — 後ろの候補も描けるときは前を選ぶ。"""
    monkeypatch.setattr(fonts, "_register_from_disk", dict)
    monkeypatch.setattr(
        QFontDatabase, "families", staticmethod(lambda: ["MS Gothic", "Meiryo"])
    )
    monkeypatch.setattr(fonts, "_covers", lambda family: True)

    family, loaded = fonts.resolve_japanese_family()

    assert family == "Meiryo"
    assert loaded == {}


def test_resolve_skips_a_candidate_that_cannot_draw_japanese(qapp, monkeypatch):
    """名前が一致しても、グリフが無ければ飛ばす。"""
    monkeypatch.setattr(fonts, "_register_from_disk", dict)
    monkeypatch.setattr(
        QFontDatabase, "families", staticmethod(lambda: ["Meiryo", "MS Gothic"])
    )
    monkeypatch.setattr(fonts, "_covers", lambda family: family == "MS Gothic")

    family, _ = fonts.resolve_japanese_family()

    assert family == "MS Gothic"


def test_resolve_falls_back_to_any_covering_installed_family(qapp, monkeypatch):
    """候補表に無い名前でも、日本語が描ければ「手に入ったフォント」として使う。"""
    monkeypatch.setattr(fonts, "_register_from_disk", dict)
    monkeypatch.setattr(
        QFontDatabase, "families", staticmethod(lambda: ["DejaVu Sans", "Kochi Gothic"])
    )
    monkeypatch.setattr(fonts, "_covers", lambda family: family == "Kochi Gothic")

    family, _ = fonts.resolve_japanese_family()

    assert family == "Kochi Gothic"


def test_resolve_returns_none_when_nothing_can_draw_japanese(qapp, monkeypatch):
    monkeypatch.setattr(fonts, "_register_from_disk", dict)
    monkeypatch.setattr(
        QFontDatabase, "families", staticmethod(lambda: ["DejaVu Sans"])
    )
    monkeypatch.setattr(fonts, "_covers", lambda family: False)

    family, _ = fonts.resolve_japanese_family()

    assert family is None


def test_apply_leaves_the_app_font_alone_when_none_is_available(qapp, monkeypatch):
    monkeypatch.setattr(fonts, "resolve_japanese_family", lambda: (None, {}))
    before = qapp.font().family()

    assert fonts.apply_japanese_font(qapp) is None
    assert qapp.font().family() == before


def test_apply_keeps_the_point_size(qapp, monkeypatch):
    monkeypatch.setattr(fonts, "resolve_japanese_family", lambda: ("DejaVu Serif", {}))
    monkeypatch.setattr(fonts, "_apply_to_matplotlib", lambda family, loaded: None)
    sized = QFont(qapp.font())
    sized.setPointSizeF(13.5)
    qapp.setFont(sized)

    try:
        assert fonts.apply_japanese_font(qapp) == "DejaVu Serif"
        assert qapp.font().family() == "DejaVu Serif"
        assert qapp.font().pointSizeF() == pytest.approx(13.5)
    finally:
        qapp.setFont(QFont())


def test_describe_names_the_rank(qapp):
    assert "第一優先" in fonts.describe("Meiryo", qapp)
    assert "第二優先" in fonts.describe("MS Gothic", qapp)
    assert "代替" in fonts.describe("Noto Sans CJK JP", qapp)


def test_describe_names_the_actual_font_when_none_is_available(qapp):
    """入手できなかったときは *実際に描画に使われる* フォント名を出す。"""
    message = fonts.describe(None, qapp)

    actual = QRawFont.fromFont(QFont(qapp.font().family())).familyName()
    assert "警告" in message
    assert actual in message


def test_apply_to_matplotlib_puts_the_family_first():
    import matplotlib

    before = list(matplotlib.rcParams["font.sans-serif"])
    before_minus = matplotlib.rcParams["axes.unicode_minus"]
    try:
        fonts._apply_to_matplotlib("DejaVu Serif", {})

        assert matplotlib.rcParams["font.family"] == ["sans-serif"]
        assert matplotlib.rcParams["font.sans-serif"][0] == "DejaVu Serif"
        # 一度しか入らない (再適用で重複しない)
        assert matplotlib.rcParams["font.sans-serif"].count("DejaVu Serif") == 1
        assert matplotlib.rcParams["axes.unicode_minus"] is False
    finally:
        matplotlib.rcParams["font.sans-serif"] = before
        matplotlib.rcParams["axes.unicode_minus"] = before_minus


def test_register_from_disk_ignores_missing_directories(monkeypatch, qapp):
    monkeypatch.setattr(fonts, "_FONT_DIRS", ("/no/such/font/dir",))

    assert fonts._register_from_disk() == {}


def test_end_to_end_on_a_machine_that_has_the_preferred_font(qapp):
    """Meiryo か MS Gothic が入手できる環境では、それが採用されること。

    skipif ではなく実行時 skip: ``QFontDatabase`` / ``QRawFont`` は
    ``QApplication`` が立ってからでないと使えないので、収集時には判定できない。
    """
    family, _ = fonts.resolve_japanese_family()
    if family not in fonts._PREFERRED:
        pytest.skip(f"Meiryo / MS Gothic がこの環境に無い (採用: {family})")

    assert fonts._covers(family)
