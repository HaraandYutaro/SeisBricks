"""ImageFrameView / render_image: :class:`SectionFrame` を 1 枚の絵にする
(prompt21 タスク2, ``UImodify_v5.pdf`` p.2)。

``WiggleView`` の隣に並ぶもう 1 種類のビューで、同じ口 (``set_frame`` /
``set_stale`` / ``frame`` / ``is_stale`` / ``plot_item`` / ``view_box``) を
持つ —— ``WaveformWindow(view=ImageFrameView())`` に差せることが条件で、
実測でも ``PgToolbar`` が ``view`` に要求しているのは ``plot_item`` と
``view_box`` の 2 つだけだった (確認事項(3))。

**断面専用ではない。** 軸ラベルも配色も ``y_down`` も
:class:`~src.seisbricks.app.section_frame.SectionFrame` から取り、この
ファイルには「深度」も「CMP」も現れない。prompt23 の分散イメージ
(横軸 周波数、縦軸 位相速度)がそのまま乗るのはそのためで、ここに定数を
1 つ置くたびに 2 つ目のビューを書く未来が近づく。

配色 (確認事項(2))
------------------
``COLORMAPS`` は matplotlib の ``jet`` / ``jet_r`` / ``seismic`` / ``viridis``
を 256 段で焼いた**定数表**で、実行時に matplotlib を import しない。サムネイルは
``refresh_analysis_previews()`` から何度でも呼ばれ得るのに対し、
``Figure`` を 1 枚作るコストはサムネイル 1 枚あたりで見ると重く、
``MplHost`` を持ち出すと ``QGraphicsItem`` の中に**ウィジェット**が要る
ことになる。表の出どころは

    matplotlib.colormaps[name](np.linspace(0, 1, 256)) * 255

(matplotlib 3.10.8) で、``tests/seisbricks/ui/test_image_view.py`` が
matplotlib を実際に引いて両端の色を突き合わせている。

``jet_r`` は ``_vs_section_impl`` (``src/plotting/backends/
matplotlib_backend.py``) がそのまま使っている配色で、``set_bad(white,
alpha=0)`` —— つまり **NaN は完全透明** —— も同じ。同じ絵に見せるための
出典であって、選び直したものではない。
"""

from __future__ import annotations

import base64
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QVBoxLayout, QWidget

from src.seisbricks.app.section_frame import SectionFrame, regular_grid

_JET_R_B64 = (
    "gAAA/4QAAP+JAAD/jQAA/5IAAP+WAAD/mwAA/58AAP+kAAD/qAAA/60AAP+yAAD/tgAA"
    "/7sAAP+/AAD/xAAA/8gAAP/NAAD/0QAA/9YAAP/aAAD/3wAA/+QAAP/oAAD/7QQA//EI"
    "AP/2CwD/+g8A//8TAP//FgD//xoA//8eAP//IgD//yUA//8pAP//LQD//zAA//80AP//"
    "OAD//zsA//8/AP//QwD//0cA//9KAP//TgD//1IA//9VAP//WQD//10A//9gAP//ZAD/"
    "/2gA//9sAP//bwD//3MA//93AP//egD//34A//+CAP//hgD//4kA//+NAP//kQD//5QA"
    "//+YAP//nAD//58A//+jAP//pwD//6sA//+uAP//sgD//7YA//+5AP//vQD//8EA///E"
    "AP//yAD//8wA///QAP//0wD//9cA///bAP//3gD//+IA///mAP//6gD//u0A//vxAP/4"
    "9QD/9PgC//H8Bv/u/wn/6/8M/+f/D//k/xP/4f8W/97/Gf/b/xz/1/8f/9T/I//R/yb/"
    "zv8p/8r/LP/H/zD/xP8z/8H/Nv++/zn/uv88/7f/QP+0/0P/sf9G/63/Sf+q/03/p/9Q"
    "/6T/U/+g/1b/nf9a/5r/Xf+X/2D/lP9j/5D/Zv+N/2r/iv9t/4f/cP+D/3P/gP93/33/"
    "ev96/33/d/+A/3P/g/9w/4f/bf+K/2r/jf9m/5D/Y/+U/2D/l/9d/5r/Wv+d/1b/oP9T"
    "/6T/UP+n/03/qv9J/63/Rv+x/0P/tP9A/7f/PP+6/zn/vv82/8H/M//E/zD/x/8s/8r/"
    "Kf/O/yb/0f8j/9T/H//X/xz/2/8Z/97/Fv/h/xP85P8P+Of/DPTr/wnw7v8G7fH/Auj0"
    "/wDk+P8A4Pv/ANz+/wDY//8A1P//AND//wDM//8AyP//AMT//wDA//8AvP//ALj//wC0"
    "//8AsP//AK3//wCo//8ApP//AKD//wCc//8AmP//AJT//wCQ//8AjP//AIj//wCE//8A"
    "gP//AH3//wB4//8Adf//AHD//wBt//8AaP//AGX//wBg//8AXf//AFj//wBV//8AUP//"
    "AE3//wBI//8ARf//AED//wA9//8AOP//ADX//wAw//8ALf//ACj//wAl//8AIP//AB3/"
    "/wAY//8AFf//ABD//wAN//8ACP//AAX//wAA//8AAP//AAD//wAA//8AAP//AAD6/wAA"
    "9v8AAPH/AADt/wAA6P8AAOT/AADf/wAA2v8AANb/AADR/wAAzf8AAMj/AADE/wAAv/8A"
    "ALv/AAC2/wAAsv8AAK3/AACo/wAApP8AAJ//AACb/wAAlv8AAJL/AACN/wAAif8AAIT/"
    "AACA/w=="
)

_SEISMIC_B64 = (
    "AABM/wAAT/8AAFL/AABV/wAAWP8AAFr/AABd/wAAYP8AAGP/AABm/wAAaP8AAGv/AABu"
    "/wAAcf8AAHT/AAB2/wAAef8AAHz/AAB//wAAgv8AAIT/AACH/wAAiv8AAI3/AACQ/wAA"
    "kv8AAJX/AACY/wAAm/8AAJ7/AACg/wAAo/8AAKb/AACp/wAArP8AAK7/AACx/wAAtP8A"
    "ALf/AAC6/wAAvP8AAL//AADC/wAAxf8AAMj/AADK/wAAzf8AAND/AADT/wAA1v8AANj/"
    "AADb/wAA3v8AAOH/AADk/wAA5v8AAOn/AADs/wAA7/8AAPL/AAD0/wAA9/8AAPr/AAD9"
    "/wEB//8FBf//CQn//w0N//8REf//FRX//xkZ//8dHf//ISH//yUl//8pKf//LS3//zEx"
    "//81Nf//OTn//z09//9BQf//RUX//0lJ//9NTf//UVH//1VV//9ZWf//XV3//2Fh//9l"
    "Zf//aWn//21t//9xcf//dXX//3l5//99ff//gYH//4WF//+Jif//jY3//5GR//+Vlf//"
    "mZn//52d//+hof//paX//6mp//+trf//sbH//7W1//+5uf//vb3//8HB///Fxf//ycn/"
    "/83N///R0f//1dX//9nZ///d3f//4eH//+Xl///p6f//7e3///Hx///19f//+fn///39"
    "/////f3///n5///19f//8fH//+3t///p6f//5eX//+Hh///d3f//2dn//9XV///R0f//"
    "zc3//8nJ///Fxf//wcH//729//+5uf//tbX//7Gx//+trf//qan//6Wl//+hof//nZ3/"
    "/5mZ//+Vlf//kZH//42N//+Jif//hYX//4GB//99ff//eXn//3V1//9xcf//bW3//2lp"
    "//9lZf//YWH//11d//9ZWf//VVX//1FR//9NTf//SUn//0VF//9BQf//PT3//zk5//81"
    "Nf//MTH//y0t//8pKf//JSX//yEh//8dHf//GRn//xUV//8REf//DQ3//wkJ//8FBf//"
    "AQH//gAA//wAAP/6AAD/+AAA//YAAP/0AAD/8gAA//AAAP/uAAD/7AAA/+oAAP/oAAD/"
    "5gAA/+MAAP/iAAD/4AAA/94AAP/cAAD/2gAA/9gAAP/WAAD/0wAA/9IAAP/QAAD/zgAA"
    "/8wAAP/KAAD/yAAA/8YAAP/DAAD/wgAA/8AAAP++AAD/vAAA/7oAAP+4AAD/tgAA/7MA"
    "AP+yAAD/sAAA/64AAP+sAAD/qgAA/6gAAP+mAAD/owAA/6IAAP+gAAD/ngAA/5wAAP+a"
    "AAD/mAAA/5YAAP+TAAD/kgAA/5AAAP+OAAD/jAAA/4oAAP+IAAD/hgAA/4QAAP+CAAD/"
    "gAAA/w=="
)


_JET_B64 = (
    "AACA/wAAhP8AAIn/AACN/wAAkv8AAJb/AACb/wAAn/8AAKT/AACo/wAArf8AALL/AAC2"
    "/wAAu/8AAL//AADE/wAAyP8AAM3/AADR/wAA1v8AANr/AADf/wAA4/8AAOj/AADt/wAA"
    "8f8AAPb/AAD6/wAA//8AAP//AAD//wAA//8AAP//AAT//wAI//8ADP//ABD//wAU//8A"
    "GP//ABz//wAg//8AJP//ACj//wAs//8AMP//ADT//wA4//8APP//AED//wBE//8ASP//"
    "AEz//wBQ//8AVP//AFj//wBc//8AYP//AGT//wBo//8AbP//AHD//wB0//8AeP//AHz/"
    "/wCA//8AhP//AIj//wCM//8AkP//AJT//wCY//8AnP//AKD//wCk//8AqP//AKz//wCw"
    "//8AtP//ALj//wC8//8AwP//AMT//wDI//8AzP//AND//wDU//8A2P//ANz+/wDg+/8A"
    "5Pj/Auj0/wbs8f8J8O7/DPTr/w/45/8T/OT/Fv/h/xn/3v8c/9v/H//X/yP/1P8m/9H/"
    "Kf/O/yz/yv8w/8f/M//E/zb/wf85/77/PP+6/0D/t/9D/7T/Rv+x/0n/rf9N/6r/UP+n"
    "/1P/pP9W/6D/Wv+d/13/mv9g/5f/Y/+U/2b/kP9q/43/bf+K/3D/h/9z/4P/d/+A/3r/"
    "ff99/3r/gP93/4P/c/+H/3D/iv9t/43/av+Q/2b/lP9j/5f/YP+a/13/nf9a/6D/Vv+k"
    "/1P/p/9Q/6r/Tf+t/0n/sf9G/7T/Q/+3/0D/uv88/77/Of/B/zb/xP8z/8f/MP/K/yz/"
    "zv8p/9H/Jv/U/yP/1/8f/9v/HP/e/xn/4f8W/+T/E//n/w//6/8M/+7/Cf/x/Ab/9PgC"
    "//j1AP/78QD//u0A///qAP//5gD//+IA///eAP//2wD//9cA///TAP//0AD//8wA///I"
    "AP//xAD//8EA//+9AP//uQD//7YA//+yAP//rgD//6sA//+nAP//owD//58A//+cAP//"
    "mAD//5QA//+RAP//jQD//4kA//+GAP//ggD//34A//96AP//dwD//3MA//9vAP//bAD/"
    "/2gA//9kAP//YAD//10A//9ZAP//VQD//1IA//9OAP//SgD//0cA//9DAP//PwD//zsA"
    "//84AP//NAD//zAA//8tAP//KQD//yUA//8iAP//HgD//xoA//8WAP//EwD/+g8A//YL"
    "AP/xCAD/7QQA/+gAAP/kAAD/3wAA/9oAAP/WAAD/0QAA/80AAP/IAAD/xAAA/78AAP+7"
    "AAD/tgAA/7IAAP+tAAD/qAAA/6QAAP+fAAD/mwAA/5YAAP+SAAD/jQAA/4kAAP+EAAD/"
    "gAAA/w=="
)

_VIRIDIS_B64 = (
    "RAFU/0QCVv9FBFf/RQVZ/0YHWv9GCFz/Rgpd/0YLXv9HDWD/Rw5h/0cQY/9HEWT/RxNl"
    "/0gUZ/9IFmj/SBdp/0gYav9IGmz/SBtt/0gcbv9IHW//SB9w/0ggcf9IIXP/SCN0/0gk"
    "df9IJXb/SCZ3/0goeP9IKXn/Ryp6/0csev9HLXv/Ry58/0cvff9GMH7/RjJ+/0Yzf/9G"
    "NID/RTWB/0U3gf9FOIL/RDmD/0Q6g/9EO4T/Qz2E/0M+hf9CP4X/QkCG/0JBhv9BQof/"
    "QUSH/0BFiP9ARoj/P0eI/z9Iif8+SYn/PkqJ/z5Miv89TYr/PU6K/zxPiv88UIv/O1GL"
    "/ztSi/86U4v/OlSM/zlVjP85Voz/OFiM/zhZjP83Woz/N1uN/zZcjf82XY3/NV6N/zVf"
    "jf80YI3/NGGN/zNijf8zY43/MmSO/zJljv8xZo7/MWeO/zFojv8waY7/MGqO/y9rjv8v"
    "bI7/Lm2O/y5ujv8ub47/LXCO/y1xjv8scY7/LHKO/yxzjv8rdI7/K3WO/yp2jv8qd47/"
    "KniO/yl5jv8peo7/KXuO/yh8jv8ofY7/J36O/yd/jv8ngI7/JoGO/yaCjv8mgo7/JYOO"
    "/yWEjv8lhY7/JIaO/ySHjv8jiI7/I4mO/yOKjf8ii43/IoyN/yKNjf8hjo3/IY+N/yGQ"
    "jf8hkYz/IJKM/yCSjP8gk4z/H5SM/x+Vi/8flov/H5eL/x+Yi/8fmYr/H5qK/x6biv8e"
    "nIn/Hp2J/x+eif8fn4j/H6CI/x+hiP8foYf/H6KH/yCjhv8gpIb/IaWF/yGmhf8ip4X/"
    "IqiE/yOpg/8kqoP/JauC/yWsgv8mrYH/J62B/yiugP8pr3//KrB//yyxfv8tsn3/LrN8"
    "/y+0fP8xtXv/MrZ6/zS2ef81t3n/N7h4/zi5d/86unb/O7t1/z28dP8/vHP/QL1y/0K+"
    "cf9Ev3D/RsBv/0jBbv9KwW3/TMJs/07Da/9QxGr/UsVp/1TFaP9Wxmf/WMdl/1rIZP9c"
    "yGP/Xsli/2DKYP9jy1//Zcte/2fMXP9pzVv/bM1a/27OWP9wz1f/c9BW/3XQVP930VP/"
    "etFR/3zSUP9/007/gdNN/4TUS/+G1Un/idVI/4vWRv+O1kX/kNdD/5PXQf+V2ED/mNg+"
    "/5vZPP+d2Tv/oNo5/6LaN/+l2zb/qNs0/6rcMv+t3DD/sN0v/7LdLf+13iv/uN4p/7re"
    "KP+93yb/wN8l/8LfI//F4CH/yOAg/8rhH//N4R3/0OEc/9LiG//V4hr/2OIZ/9rjGf/d"
    "4xj/3+MY/+LkGP/l5Bn/5+QZ/+rlGv/s5Rv/7+Uc//HlHf/05h7/9uYg//jmIf/75yP/"
    "/ecl/w=="
)

_GRAY_B64 = (
    "AAAA/wEBAf8CAgL/AwMD/wQEBP8FBQX/BgYG/wcHB/8ICAj/CQkJ/woKCv8LCwv/DAwM"
    "/w0NDf8ODg7/Dw8P/xAQEP8RERH/EhIS/xMTE/8UFBT/FRUV/xYWFv8XFxf/GBgY/xkZ"
    "Gf8aGhr/Gxsb/xwcHP8dHR3/Hh4e/x8fH/8gICD/ISEh/yIiIv8jIyP/JCQk/yUlJf8m"
    "Jib/Jycn/ygoKP8pKSn/Kioq/ysrK/8sLCz/LS0t/y4uLv8vLy//MDAw/zExMf8yMjL/"
    "MzMz/zQ0NP81NTX/NjY2/zc3N/84ODj/OTk5/zo6Ov87Ozv/PDw8/z09Pf8+Pj7/Pz8/"
    "/0BAQP9BQUH/QkJC/0NDQ/9ERET/RUVF/0ZGRv9HR0f/SEhI/0lJSf9KSkr/S0tL/0xM"
    "TP9NTU3/Tk5O/09PT/9QUFD/UVFR/1JSUv9TU1P/VFRU/1VVVf9WVlb/V1dX/1hYWP9Z"
    "WVn/Wlpa/1tbW/9cXFz/XV1d/15eXv9fX1//YGBg/2FhYf9iYmL/Y2Nj/2RkZP9lZWX/"
    "ZmZm/2dnZ/9oaGj/aWlp/2pqav9ra2v/bGxs/21tbf9ubm7/b29v/3BwcP9xcXH/cnJy"
    "/3Nzc/90dHT/dXV1/3Z2dv93d3f/eHh4/3l5ef96enr/e3t7/3x8fP99fX3/fn5+/39/"
    "f/+AgID/gYGB/4KCgv+Dg4P/hISE/4WFhf+Ghob/h4eH/4iIiP+JiYn/ioqK/4uLi/+M"
    "jIz/jY2N/46Ojv+Pj4//kJCQ/5GRkf+SkpL/k5OT/5SUlP+VlZX/lpaW/5eXl/+YmJj/"
    "mZmZ/5qamv+bm5v/nJyc/52dnf+enp7/n5+f/6CgoP+hoaH/oqKi/6Ojo/+kpKT/paWl"
    "/6ampv+np6f/qKio/6mpqf+qqqr/q6ur/6ysrP+tra3/rq6u/6+vr/+wsLD/sbGx/7Ky"
    "sv+zs7P/tLS0/7W1tf+2trb/t7e3/7i4uP+5ubn/urq6/7u7u/+8vLz/vb29/76+vv+/"
    "v7//wMDA/8HBwf/CwsL/w8PD/8TExP/FxcX/xsbG/8fHx//IyMj/ycnJ/8rKyv/Ly8v/"
    "zMzM/83Nzf/Ozs7/z8/P/9DQ0P/R0dH/0tLS/9PT0//U1NT/1dXV/9bW1v/X19f/2NjY"
    "/9nZ2f/a2tr/29vb/9zc3P/d3d3/3t7e/9/f3//g4OD/4eHh/+Li4v/j4+P/5OTk/+Xl"
    "5f/m5ub/5+fn/+jo6P/p6en/6urq/+vr6//s7Oz/7e3t/+7u7v/v7+//8PDw//Hx8f/y"
    "8vL/8/Pz//T09P/19fX/9vb2//f39//4+Pj/+fn5//r6+v/7+/v//Pz8//39/f/+/v7/"
    "/////w=="
)


def _lut(encoded: str) -> np.ndarray:
    """base64 の 1024 バイトを ``(256, 4)`` uint8 RGBA に戻す。

    数値 2048 個をソースに並べる代わりに焼いてある。読めなくてよい ——
    読むのはテストの仕事で、そこは matplotlib を引いて突き合わせる。
    """
    table = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)
    return table.reshape(256, 4).copy()  # frombuffer は read-only


COLORMAPS: dict[str, np.ndarray] = {
    "jet": _lut(_JET_B64),
    "jet_r": _lut(_JET_R_B64),
    "seismic": _lut(_SEISMIC_B64),
    "viridis": _lut(_VIRIDIS_B64),
    "gray": _lut(_GRAY_B64),
}
"""名前 → ``(256, 4)`` uint8 RGBA。既定は ``jet_r`` (``_vs_section_impl``)。

``jet`` と ``viridis`` は prompt27 (v7 p.2/p.3) の ``カラーマップ`` の欄が
選ばせるために足したもので、**名前はどちらも matplotlib のもの**である ——
フォームは「pyqtgraph でも matplotlib でも同じ絵になる名前」だけを出す
約束なので、ここに無い名前は欄にも出ない (「選べるのに効かない」を作らない)。
出どころは既存の 2 つと同じ

    matplotlib.colormaps[name](np.linspace(0, 1, 256)) * 255

で、``tests/seisbricks/ui/test_image_view.py`` が 5 つとも突き合わせる。
``jet`` は p.2/p.3 左の注記の「Backend matplotlib 場合は default = jet」。
``gray`` は v10 p.7 の「カラーマップ欄 default 〔gray〕」のために足した。
"""

DEFAULT_CMAP = "jet_r"

STALE_OPACITY = 0.45
"""``WiggleView`` / ``OutputPreviewItem`` と同じ薄め方 (prompt5)。"""

_COLORIZE_CHUNK = 4096
"""``colorize`` が一度に触る画素数。

全画素ぶんの float64 中間を作らないための唯一の仕掛け。4,096 要素なら
足場は 32 KB で CPU キャッシュに収まり、1.57 M 画素の peak が
39.3 MB → 6.4 MB になる(plan44 §3.2 B2)。値そのものに意味は無く、
**これを変えても出力は 1 ビットも変わらない**。
"""


def colorize(
    values: np.ndarray,
    *,
    cmap: str = DEFAULT_CMAP,
    vmin: float,
    vmax: float,
) -> np.ndarray:
    """``(H, W)`` の値を ``(H, W, 4)`` uint8 RGBA にする。**NaN は alpha=0**。

    ラスタ化 (:func:`render_image`) とビュー (:class:`ImageFrameView`) の
    両方がこれを通る。2 か所で色を作ると、拡大した絵とサムネイルの色が
    静かにずれる —— しかもずれていることは並べてみるまで分からない。
    """
    table = COLORMAPS.get(cmap)
    if table is None:
        raise KeyError(f"unknown colormap: {cmap!r} (have {sorted(COLORMAPS)})")
    values = np.asarray(values)
    if not (vmax > vmin):
        vmax = vmin + 1.0

    # 全画素ぶんの float64 中間 (正規化前・正規化後・intp インデックス) を
    # 3 本作る代わりに、4,096 画素ずつ同じ足場で使い回す。演算の順序は
    # 従来と 1 つも変えていない —— 変えると丸めが 1 ULP ずれ、
    # 「同じ絵に見えるが色が違う」という一番厄介な差分になる。
    flat = values.reshape(-1)
    n_pixels = flat.size
    rgba = np.empty((n_pixels, 4), dtype=np.uint8)
    if n_pixels:
        span = vmax - vmin
        scratch = np.empty(min(_COLORIZE_CHUNK, n_pixels), dtype=np.float64)
        for start in range(0, n_pixels, _COLORIZE_CHUNK):
            stop = min(start + _COLORIZE_CHUNK, n_pixels)
            work = scratch[: stop - start]
            # 従来の ``np.asarray(values, dtype=float)`` と同じく、
            # **引く前に float64 へ上げる**。float32 入力で引き算を
            # float32 のまま行うと丸めが変わる (実測で不一致になった)。
            np.copyto(work, flat[start:stop], casting="unsafe")
            work -= vmin
            work /= span
            finite = np.isfinite(work)
            # NaN のまま丸めると警告が出るうえ結果が未定義なので、先に潰しておく。
            # そのセルの色は下で alpha=0 にするので、何であっても画面には出ない。
            np.copyto(work, 0.0, where=~finite)
            work *= 255.0
            np.rint(work, out=work)
            np.clip(work, 0.0, 255.0, out=work)
            block = rgba[start:stop]
            np.take(table, work.astype(np.uint8), axis=0, out=block)
            block[:, 3] = np.where(finite, block[:, 3], 0)
    return rgba.reshape(values.shape + (4,))


def _resample(values: np.ndarray, *, width: int, height: int) -> np.ndarray:
    """最近傍で ``(height, width)`` に伸縮する。

    線形補間ではないのは、欠測が NaN で表現されているため —— 補間すると
    NaN が隣のセルへ滲み、「感度が足りず答えを出していない」領域と
    「答えを出した」領域の境目が絵の上でぼやける。
    """
    n_y, n_x = values.shape
    rows = np.minimum((np.arange(height) * n_y) // max(height, 1), n_y - 1)
    columns = np.minimum((np.arange(width) * n_x) // max(width, 1), n_x - 1)
    return values[np.ix_(rows, columns)]


def render_image(
    frame: SectionFrame,
    size: tuple[int, int],
    *,
    cmap: str = DEFAULT_CMAP,
    vmin: float | None = None,
    vmax: float | None = None,
) -> QImage:
    """``frame`` を ``size`` ピクセルの RGBA ``QImage`` にする。

    行の向き: ``values`` の行 0 は ``y[0]`` である。``y_down`` が真なら
    ``y[0]`` は**上**に描かれ (深度断面: 浅い側が上、``_vs_section_impl``
    の ``ax.invert_yaxis()`` 後と同じ)、偽なら**下**に描かれる
    (分散イメージ: 位相速度は上向きに増える)。QImage の行 0 は上端なので、
    上下を入れ替えるのは ``y_down`` が**偽**のときになる。
    """
    width = max(int(size[0]), 1)
    height = max(int(size[1]), 1)
    low, high = frame.levels
    if vmin is not None:
        low = float(vmin)
    if vmax is not None:
        high = float(vmax)

    _, _, values = regular_grid(
        frame.x, frame.y, frame.values, y_edges=frame.y_edges, cells=(width, height)
    )
    values = _resample(np.asarray(values, dtype=float), width=width, height=height)
    if not frame.y_down:
        values = values[::-1]
    rgba = np.ascontiguousarray(colorize(values, cmap=cmap, vmin=low, vmax=high))

    image = QImage(
        rgba.data, width, height, 4 * width, QImage.Format.Format_RGBA8888
    )
    # QImage は渡されたバッファを**参照**する。``rgba`` はこの関数を抜けると
    # 回収されるので、必ず複製を返す (さもないと解放済みメモリを描く)。
    return image.copy()


def render_pixmap(
    frame: SectionFrame, size: tuple[int, int], *, cmap: str = DEFAULT_CMAP
) -> QPixmap:
    """:func:`render_image` の ``QPixmap`` 版 (``QGraphicsItem`` が描く先)。"""
    return QPixmap.fromImage(render_image(frame, size, cmap=cmap))


def color_map(name: str = DEFAULT_CMAP) -> pg.ColorMap:
    """定数表を pyqtgraph の ``ColorMap`` にする (カラーバー用)。"""
    table = COLORMAPS[name]
    return pg.ColorMap(pos=np.linspace(0.0, 1.0, table.shape[0]), color=table)


class ImageFrameView(QWidget):
    """2 次元格子を軸とカラーバー付きで 1 枚描く pyqtgraph ビュー。

    ``WiggleView`` と同じ口を持つ (``set_frame`` / ``set_stale`` / ``frame``
    / ``is_stale`` / ``plot_item`` / ``view_box`` / ``plot_widget``) ので
    ``WaveformWindow(view=...)`` にそのまま差せる。

    ``ImageItem`` に渡すのは値ではなく :func:`colorize` 済みの RGBA である。
    値と ``levels`` を渡す方が pyqtgraph らしいが、``NaN`` の扱いが
    ``levels`` の外側として未定義になる —— 欠測を確実に**透明**にし、かつ
    サムネイルと 1 ビットも違わない色にするには、色を作る側を 1 か所に
    まとめるしかない。
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        cmap: str = DEFAULT_CMAP,
        background: str = "w",
    ) -> None:
        super().__init__(parent)
        self._cmap = cmap if cmap in COLORMAPS else DEFAULT_CMAP
        self._frame: SectionFrame | None = None
        self._stale = False
        self._levels: tuple[float | None, float | None] = (None, None)
        """ユーザ指定の色域 (v7 の ``◆ 最大値`` / ``◆ 最小値``)。
        ``(None, None)`` = フレーム由来の自動。"""
        self._colorbar_label = ""
        """ユーザ指定のカラーバーのラベル。空 = ``frame.value_label``。"""
        self._title_enabled = True
        """プロットの**内側**に題を出すか (``WiggleView`` と同じ口)。
        題を窓の見出し (``QLabel``) に出す窓では偽にする —— 題が 2 つ
        出ないための 1 か所 (prompt26 確認事項(2))。"""

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        # カラーバーは PlotItem の**隣のセル**に置くので、単独の PlotWidget
        # ではなく GraphicsLayoutWidget を使う (p.2 の右のカラーバー)。
        self._layout_widget = pg.GraphicsLayoutWidget()
        self._layout_widget.setBackground(background)
        layout.addWidget(self._layout_widget)

        self._plot: pg.PlotItem = self._layout_widget.addPlot(row=0, col=0)
        self._plot.setMenuEnabled(False)
        self._plot.showGrid(x=True, y=True, alpha=0.12)

        self._image = pg.ImageItem()
        # pyqtgraph の既定の軸順は col-major (``image[x, y]``)。**アイテム単位で**
        # row-major に切り替えられる (pyqtgraph 0.14.0) ので、_redraw が毎回
        # 全画素を転置コピーする必要が無い。``pg.setConfigOptions`` の
        # グローバル設定は触らない —— この 1 枚のために他の描画まで
        # 巻き添えにしないため。
        self._image.setOpts(axisOrder="row-major")
        self._plot.addItem(self._image)

        self._colorbar = pg.ColorBarItem(
            colorMap=color_map(self._cmap), values=(0.0, 1.0), interactive=False
        )
        self._layout_widget.addItem(self._colorbar, row=0, col=1)

        self._stale_label = pg.TextItem("再計算中…", color=(180, 90, 0), anchor=(0, 0))
        self._stale_label.setVisible(False)
        self._plot.addItem(self._stale_label, ignoreBounds=True)
        self._markers: dict[str, Any] = {}
        """``set_markers`` が作った重ね描き (**既定は空**)。

        呼ばれるまで 1 つも作らないので、``WiggleView`` を含む既存の
        利用者への影響はゼロである (prompt28 タスク6)。
        """
        self._marker_legend: pg.LegendItem | None = None

    # -- WiggleView と同じ口 -------------------------------------------
    @property
    def frame(self) -> SectionFrame | None:
        return self._frame

    @property
    def is_stale(self) -> bool:
        return self._stale

    @property
    def cmap(self) -> str:
        return self._cmap

    @property
    def levels(self) -> tuple[float, float]:
        """いま実際に描いている色域 (絵とカラーバーが共有する 1 組)。

        ユーザ指定 (:meth:`set_levels`) が勝ち、空いている側だけ
        ``SectionFrame.levels`` が埋める。
        """
        frame = self._frame
        low, high = frame.levels if frame is not None else (0.0, 1.0)
        override_low, override_high = self._levels
        if override_low is not None:
            low = float(override_low)
        if override_high is not None:
            high = float(override_high)
        if not (high > low):
            high = low + 1.0
        return (low, high)

    @property
    def colorbar_label(self) -> str:
        """いまカラーバーに出しているラベル (上書きが無ければ ``frame.value_label``)。"""
        if self._colorbar_label:
            return self._colorbar_label
        return self._frame.value_label if self._frame is not None else ""

    def export_skip_items(self) -> tuple[object, ...]:
        """画像保存 (``figure_capture``) が重ね描きとして写さない自前アイテム。

        マーカーと凡例は重ね描きとして写すので含めない (plan52 D-9)。
        """
        return (self._image, self._stale_label)

    @property
    def plot_widget(self) -> pg.GraphicsLayoutWidget:
        return self._layout_widget

    @property
    def plot_item(self) -> pg.PlotItem:
        """``PgToolbar`` の Save image / Save data が書き出す先。"""
        return self._plot

    @property
    def view_box(self) -> pg.ViewBox:
        """``PgToolbar`` の zoom / extent / axis link が触る先。"""
        return self._plot.vb

    @property
    def image_item(self) -> pg.ImageItem:
        return self._image

    def set_frame(self, frame: SectionFrame) -> None:
        """``frame`` を描く。**軸ラベルも配色の範囲も frame から取る。**"""
        self._frame = frame
        self._plot.setTitle(frame.title or None if self._title_enabled else None)
        self._plot.setLabel("bottom", frame.x_label)
        self._plot.setLabel("left", frame.y_label)
        # y_down: 深度は下向き (``_vs_section_impl`` の invert_yaxis)。
        self._plot.invertY(bool(frame.y_down))
        self._redraw()
        self.set_stale(False)

    def set_levels(self, vmin: float | None, vmax: float | None) -> None:
        """色域を上書きする (prompt27 タスク7, v7 p.2/p.3 の ``カラーバー``)。

        **どちらも ``None`` で自動に戻る** —— ``SectionFrame.levels``
        (= ``build_spectrum_frame`` が入れた 2–98% クリップ) が再び効く。
        片方だけの指定も許す (``levels`` が片側だけ埋める)。

        絵とカラーバーは :meth:`_redraw` が**同じ 1 組の値**から作るので、
        「色は変わったがカラーバーの数字が古い」が起こらない。
        """
        self._levels = (vmin, vmax)
        self._redraw()

    def set_title_enabled(self, enabled: bool) -> None:
        """プロット内の題を出す/消す (``WiggleView.set_title_enabled`` と同じ)。

        消す側は ``setTitle(None)`` なので ``titleLabel`` ごと隠れ、縦の
        場所も取らない。``SectionFrame.title`` 自体は書き換えない ——
        サムネイルと窓の見出しが同じ文字列を見ている。
        """
        self._title_enabled = bool(enabled)
        frame = self._frame
        self._plot.setTitle(
            (frame.title or None if frame is not None else None)
            if self._title_enabled
            else None
        )

    def set_colorbar_label(self, text: str) -> None:
        """カラーバーのラベルを上書きする (空 = ``frame.value_label`` に戻る)。

        :meth:`_redraw` が毎回書き直す場所なので、**上書きも同じところに
        覚えさせる** —— そうしないと配色を変えた拍子にラベルだけ自動へ
        戻る (``set_frame`` / ``set_cmap`` / ``set_levels`` はどれも
        ``_redraw`` を通る)。
        """
        self._colorbar_label = str(text or "")
        self._redraw()

    def set_cmap(self, name: str) -> None:
        if name not in COLORMAPS:
            raise KeyError(f"unknown colormap: {name!r} (have {sorted(COLORMAPS)})")
        self._cmap = name
        self._colorbar.setColorMap(color_map(name))
        self._redraw()

    def set_stale(self, stale: bool) -> None:
        """新しい結果を待っている間、絵を**消さずに**薄くする (prompt5)。"""
        self._stale = bool(stale)
        self._image.setOpacity(STALE_OPACITY if self._stale else 1.0)
        self._stale_label.setVisible(self._stale)


    # -- 断面へのマーカー重畳 (prompt28 タスク6, v8 p.2) -----------------
    #
    # ``ground surface`` / ``receivers`` / ``source`` の 3 種だけ。
    # 既定は**無効**で、:meth:`set_markers` を呼ばない限り 1 アイテムも
    # 作らない —— 走時トモグラフィの断面専用の足しものであって、
    # ``ImageFrameView`` の既定の姿を変えるものではない。
    SURFACE_COLOR = (40, 40, 40)
    RECEIVER_COLOR = (30, 90, 220)
    """p.2 のミニマップと同じ「受信機 = 青」。"""
    SOURCE_COLOR = (214, 39, 40)
    """同じく「震源 = 赤」。"""

    SURFACE_LABEL = "ground surface"
    RECEIVER_LABEL = "receivers"
    SOURCE_LABEL = "source"

    def set_markers(
        self,
        *,
        surface: tuple[Any, Any] | None = None,
        receivers: tuple[Any, Any] | None = None,
        source: tuple[float, float] | None = None,
        legend: bool = True,
    ) -> None:
        """地表 / 受信機 / 震源を断面に重ねる (``None`` の種はしまう)。

        座標は**断面と同じ**もの —— 横は測線位置 [m]、縦は絶対標高 [m]。
        ``SectionFrame`` の格子を決めるのは断面であってマーカーではない
        ので、どれも ``ignoreBounds=True`` で足す。
        """
        self._ensure_markers()
        self._set_marker_data(self.SURFACE_LABEL, surface)
        self._set_marker_data(self.RECEIVER_LABEL, receivers)
        self._set_marker_data(
            self.SOURCE_LABEL,
            None if source is None else ([source[0]], [source[1]]),
        )
        if self._marker_legend is not None:
            self._marker_legend.setVisible(bool(legend) and self.has_markers)

    def clear_markers(self) -> None:
        """全部しまう (アイテムは残すが何も描かない)。"""
        for item in self._markers.values():
            item.setData([], [])
            item.setVisible(False)
        if self._marker_legend is not None:
            self._marker_legend.setVisible(False)

    @property
    def has_markers(self) -> bool:
        """いま 1 種でも見えているか (テストと凡例の可否の共通の問い)。"""
        return any(item.isVisible() for item in self._markers.values())

    def marker_items(self) -> dict[str, Any]:
        """種 -> pyqtgraph アイテム (テストの観測点)。"""
        return dict(self._markers)

    def _ensure_markers(self) -> None:
        if self._markers:
            return
        surface = pg.PlotDataItem(
            pen=pg.mkPen(self.SURFACE_COLOR, width=1.6),
            name=self.SURFACE_LABEL,
        )
        receivers = pg.ScatterPlotItem(
            size=7,
            symbol="o",
            brush=pg.mkBrush(*self.RECEIVER_COLOR),
            pen=pg.mkPen((10, 30, 90), width=0.8),
            name=self.RECEIVER_LABEL,
        )
        source = pg.ScatterPlotItem(
            size=15,
            symbol="star",
            brush=pg.mkBrush(*self.SOURCE_COLOR),
            pen=pg.mkPen((110, 10, 10), width=0.8),
            name=self.SOURCE_LABEL,
        )
        self._markers = {
            self.SURFACE_LABEL: surface,
            self.RECEIVER_LABEL: receivers,
            self.SOURCE_LABEL: source,
        }
        for z, item in enumerate(self._markers.values(), start=20):
            item.setZValue(z)
            item.setVisible(False)
            self._plot.addItem(item, ignoreBounds=True)

        # 凡例は p.2 右下。``PlotItem.addLegend`` は既存の利用者にも効いて
        # しまうので、この層だけの ``LegendItem`` を自分で置く。
        legend = pg.LegendItem(offset=(-10, -10), labelTextSize="8pt")
        legend.setParentItem(self._plot.vb)
        legend.anchor((1, 1), (1, 1), offset=(-10, -10))
        for label, item in self._markers.items():
            legend.addItem(item, label)
        legend.setVisible(False)
        self._marker_legend = legend

    def _set_marker_data(self, key: str, data: tuple[Any, Any] | None) -> None:
        item = self._markers[key]
        if data is None:
            item.setData([], [])
            item.setVisible(False)
            return
        x = np.asarray(data[0], dtype=float).ravel()
        y = np.asarray(data[1], dtype=float).ravel()
        if x.size == 0 or x.shape != y.shape:
            item.setData([], [])
            item.setVisible(False)
            return
        item.setData(x, y)
        item.setVisible(True)

    # -- 描画 -----------------------------------------------------------
    def _redraw(self) -> None:
        frame = self._frame
        if frame is None:
            return
        low, high = self.levels
        # ImageItem は全部の行・列を同じ大きさで描くので、不等間隔の軸は先に
        # 等間隔へ割り当て直す。``self._frame`` (CSV や読み取りの元) は変えない。
        x, y, values = regular_grid(
            frame.x, frame.y, frame.values, y_edges=frame.y_edges
        )
        rgba = colorize(values, cmap=self._cmap, vmin=low, vmax=high)
        # 軸順は __init__ で **このアイテムだけ** row-major にしてあるので、
        # ``(Z, K, 4)`` をそのまま渡せる (転置と全画素コピーが要らない)。
        self._image.setImage(rgba)
        self._image.setRect(_extent(x, y))
        self._colorbar.setLevels((low, high))
        self._colorbar.setLabel("left", self._colorbar_label or frame.value_label)
        self._plot.vb.autoRange(padding=0.0)
        self._stale_label.setPos(float(frame.x[0]), float(frame.y[0]))


def _extent(x: np.ndarray, y: np.ndarray) -> QRectF:
    """``ImageItem`` を実データ座標へ置くための矩形。

    格子点は**セルの中心**なので、両端に半セルずつ足して端が切れないように
    する (``pcolormesh(..., shading="auto")`` が中心格子に対してやることと
    同じ)。1 点しかない軸は隣が無く幅を測れないので、幅 1 とみなす。
    """
    x0, x1 = _span(x)
    y0, y1 = _span(y)
    return QRectF(x0, y0, x1 - x0, y1 - y0)


def _span(axis: np.ndarray) -> tuple[float, float]:
    axis = np.asarray(axis, dtype=float)
    if axis.size < 2:
        center = float(axis[0]) if axis.size else 0.0
        return (center - 0.5, center + 0.5)
    half_lo = (axis[1] - axis[0]) / 2.0
    half_hi = (axis[-1] - axis[-2]) / 2.0
    return (float(axis[0] - half_lo), float(axis[-1] + half_hi))

