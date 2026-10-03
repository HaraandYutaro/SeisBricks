"""日本語 (漢字/かな) を描けるフォントを起動時に解決して適用する。

このリポジトリの GUI 文字列は日本語が主体 (``app/waveform_frame.py`` の軸
ラベル、``ui/`` 各所のステータス文言) だが、Qt の既定フォント ``Sans Serif``
は Linux では DejaVu Sans に解決され、DejaVu Sans は CJK グリフを 1 文字も
持たない。フォントを指定しないまま起動すると日本語がすべて豆腐 (□) になる
——という不具合の修正。

優先順はユーザ指定に従い **第一 Meiryo → 第二 MS Gothic**、どちらも入手でき
なければ「手に入ったフォント」(:data:`_FALLBACKS` → インストール済み全
family の走査) に落とす。1 つも見つからなければ既定フォントのまま続行し、
実際に使うフォント名を呼び出し側が表示できるよう ``None`` を返す。

WSL では Meiryo / MS Gothic は Linux 側に *インストールされていない* が、
``/mnt/c/Windows/Fonts`` 越しにファイルとして見える。:func:`_register_from_disk`
がそれを ``QFontDatabase.addApplicationFont`` へ流し込むので、システムへの
フォントインストールは不要 (プロセス内でのみ有効)。
"""

from __future__ import annotations

import glob
import os

# 実際に UI に出る文字種を代表させたプローブ (漢字・ひらがな・カタカナ)。
# family が「存在する」ことと「日本語が描ける」ことは別なので、名前ではなく
# グリフの有無で採否を決める。
_PROBE = "波形解析群読込設定表示時間距離ぁアグルプ座標"

#: 第一優先 Meiryo → 第二優先 MS Gothic (ユーザ指定)。
_PREFERRED: tuple[str, ...] = ("Meiryo", "MS Gothic")

#: 上の 2 つが入手できないときに順に試す「手に入ったフォント」候補。
_FALLBACKS: tuple[str, ...] = (
    "Meiryo UI",
    "MS PGothic",
    "MS UI Gothic",
    "Yu Gothic",
    "Yu Gothic UI",
    "MS Mincho",
    "Noto Sans CJK JP",
    "Noto Sans JP",
    "Source Han Sans JP",
    "IPAexGothic",
    "IPAGothic",
    "IPAPGothic",
    "TakaoGothic",
    "VL Gothic",
    "Droid Sans Japanese",
    "Hiragino Sans",
    "Hiragino Kaku Gothic ProN",
)

#: fontconfig が拾わない場所にあるフォントを family 名からファイル名で探す表。
_FONT_FILES: dict[str, tuple[str, ...]] = {
    "Meiryo": ("meiryo.ttc",),
    "MS Gothic": ("msgothic.ttc",),
    "Yu Gothic": ("YuGothR.ttc", "YuGothM.ttc"),
    "MS Mincho": ("msmincho.ttc",),
}

#: 探索先。glob パターン可 (WSL から見える Windows のフォント置き場を含む)。
_FONT_DIRS: tuple[str, ...] = (
    "/mnt/c/Windows/Fonts",
    "/mnt/c/Users/*/AppData/Local/Microsoft/Windows/Fonts",
    os.path.expanduser("~/.local/share/fonts"),
    os.path.expanduser("~/.fonts"),
    "/usr/share/fonts",
)


def _covers(family: str) -> bool:
    """``family`` が :data:`_PROBE` の全文字を持つか。"""
    from PySide6.QtGui import QFont, QRawFont

    raw = QRawFont.fromFont(QFont(family))
    if raw.familyName() != family:
        # Qt が別フォントに差し替えた = その family は実在しない
        return False
    # NOTE: ``supportsCharacter()`` に Python の str を渡すと一部の符号位置
    # (U+793A「示」, U+7FA4「群」など) を誤って False と報告する。int を取る
    # オーバーロードは正しく答えるので、必ず ord() で渡すこと。
    return all(raw.supportsCharacter(ord(ch)) for ch in _PROBE)


def _register_from_disk() -> dict[str, str]:
    """既知のフォントファイルを ``QFontDatabase`` に登録する。

    Returns:
        登録できた family 名 -> 読み込んだファイルパス。
    """
    from PySide6.QtGui import QFontDatabase

    loaded: dict[str, str] = {}
    installed = set(QFontDatabase.families())
    for family, filenames in _FONT_FILES.items():
        if family in installed:
            continue
        for pattern in _FONT_DIRS:
            for directory in glob.glob(pattern):
                for filename in filenames:
                    path = os.path.join(directory, filename)
                    if not os.path.isfile(path):
                        continue
                    font_id = QFontDatabase.addApplicationFont(path)
                    if font_id >= 0:
                        for fam in QFontDatabase.applicationFontFamilies(font_id):
                            loaded.setdefault(fam, path)
                        break
                if family in loaded:
                    break
            if family in loaded:
                break
    return loaded


def resolve_japanese_family() -> tuple[str | None, dict[str, str]]:
    """使うべき日本語フォントを決める。

    Returns:
        ``(family, loaded)``。``family`` は採用した family 名、日本語を描ける
        フォントが 1 つも無ければ ``None``。``loaded`` はディスクから登録した
        family 名 -> ファイルパス。
    """
    from PySide6.QtGui import QFontDatabase

    loaded = _register_from_disk()
    installed = set(QFontDatabase.families())
    for family in (*_PREFERRED, *_FALLBACKS):
        if family in installed and _covers(family):
            return family, loaded
    # 名前を知らないフォントでも、日本語が描けるものがあればそれを使う
    for family in sorted(installed):
        if _covers(family):
            return family, loaded
    return None, loaded


def _apply_to_matplotlib(family: str, loaded: dict[str, str]) -> None:
    """matplotlib バックエンド (``ui/output/mpl_host.py``) 側も同じ family に。

    ``WaveformFrame`` の軸ラベルは日本語 (``水平距離 x [m]`` / ``時間 [s]``)
    なので、Qt 側だけ直しても matplotlib 表示に切り替えた瞬間に豆腐へ戻る。
    ``axes.unicode_minus`` を落とすのは、和文フォントに U+2212 が無い場合に
    負の目盛りが豆腐になるのを避けるため (ASCII のハイフンで描く)。
    """
    import matplotlib
    from matplotlib import font_manager

    for path in set(loaded.values()):
        try:
            font_manager.fontManager.addfont(path)
        except Exception:  # noqa: BLE001 - フォント 1 本の失敗で起動は止めない
            continue
    matplotlib.rcParams["font.family"] = "sans-serif"
    sans = [f for f in matplotlib.rcParams["font.sans-serif"] if f != family]
    matplotlib.rcParams["font.sans-serif"] = [family, *sans]
    matplotlib.rcParams["axes.unicode_minus"] = False


def apply_japanese_font(app) -> str | None:
    """``app`` の既定フォントを日本語が描けるものに差し替える。

    Args:
        app: 生成済みの ``QApplication``。

    Returns:
        採用した family 名。日本語フォントが 1 つも無ければ ``None`` (この
        場合 ``app`` は変更しない)。
    """
    from PySide6.QtGui import QFont

    family, loaded = resolve_japanese_family()
    if family is None:
        return None

    current = app.font()
    font = QFont(family)
    # 既定のサイズ感を保つ (ポイント指定でない環境ではピクセル側が入る)
    if current.pointSizeF() > 0:
        font.setPointSizeF(current.pointSizeF())
    elif current.pixelSize() > 0:
        font.setPixelSize(current.pixelSize())
    app.setFont(font)

    _apply_to_matplotlib(family, loaded)
    return family


def describe(family: str | None, app) -> str:
    """起動時にコンソールへ出す 1 行を組み立てる。

    日本語フォントが入手できなかった場合は、ご要望どおり *実際に使われる*
    フォント名を出す。
    """
    if family is None:
        from PySide6.QtGui import QFont, QRawFont

        actual = QRawFont.fromFont(QFont(app.font().family())).familyName()
        return (
            f"[font] 警告: 日本語フォントが見つかりません。'{actual}' で描画します "
            "(漢字は □ になります)"
        )
    if family == _PREFERRED[0]:
        rank = "第一優先"
    elif family == _PREFERRED[1]:
        rank = "第二優先"
    else:
        rank = "代替"
    return f"[font] 採用: '{family}' ({rank})"
