"""Stage 行を開いたときに出す窓の登録表 (seam S-3, split_design.md §4.3 (a)).

``MainWindow._on_stage_activated`` は、もともと stage id を見て
``Tomographyウィンドウ`` / ``BackscatterWindow`` / 分散ピッキング窓 /
``GatherPreviewWindow`` に分岐していた。前者 2 つは有料機能の窓なので、
共通の UI がその module を名指しすると無料版の tree に有料の file が
要る。ここに「窓を出せる側が自分を登録する」表を置き、共通側は
**登録された provider を順に当たるだけ**にする。

``app/`` に置き、``app/window_registry.py`` と同じ約束で **PySide6 を
import しない** —— 窓は :class:`StageWindowProvider` という Protocol
越しにだけ知る。おかげでこの表自体は headless の test で素の object を
登録して確かめられる。

登録するのは provider そのものではなく **factory** である。provider は
窓の辞書とジョブ manager を抱える (``MainWindow`` 1 枚につき 1 つ) ので、
窓が 2 枚あるときに状態が混ざってはいけない。``MainWindow.__init__`` が
:func:`providers_for` を呼び、自分専用の provider を作る。

登録を呼ぶのは ``src/seisbricks/edition.py`` ただ 1 本である (G2 の案
(ii'))。無料版の ``edition.py`` は何も登録せず、表は空のままになる。
"""

from __future__ import annotations

from typing import Any, Callable, Protocol, runtime_checkable


@runtime_checkable
class StageWindowProvider(Protocol):
    """ある種類の解析の「結果を見る窓」一式を抱える側。

    1 つの ``MainWindow`` に 1 つ。窓の寿命 (モードレス、同じ Stage には
    1 枚だけ) は provider の側が持つ —— 共通側は辞書の中身を知らない。
    """

    def matches(self, block_id: str, stage_id: str) -> bool:
        """その Stage 行を自分が開くかどうか。**解析は走らせない。**"""

    def open(self, block_id: str, stage_id: str) -> None:
        """Stage 行の窓を出す (既に開いていれば前に出すだけ)。"""

    def open_block_preview(self, block_id: str) -> bool:
        """解析ブロック直下のプレビューを両クリックされた。

        断面を持たない解析 (後方散乱分布など) が、Stage 行と同じ窓を
        開くための口。開いたら ``True``、自分の相手でなければ ``False``
        で、呼び手は次の provider か「対応していません」に落ちる。
        """

    def close(self) -> None:
        """アプリ終了時の後始末 (走っている別プロセスを止める)。"""


StageWindowFactory = Callable[[Any], StageWindowProvider]
"""``MainWindow`` を受け取って provider を 1 つ作る。"""


_FACTORIES: dict[str, StageWindowFactory] = {}


def register(name: str, factory: StageWindowFactory) -> None:
    """``name`` で factory を登録する (同じ名前なら差し替え)。

    差し替えにしてあるのは、``MainWindow`` が作られるたびに登録口が
    呼ばれても二重に並ばないようにするため (test は窓を何枚も作る)。
    """
    _FACTORIES[str(name)] = factory


def unregister(name: str) -> StageWindowFactory | None:
    return _FACTORIES.pop(str(name), None)


def clear() -> None:
    """表を空にする (test 用。free edition の状態を作れる)。"""
    _FACTORIES.clear()


def registered_names() -> tuple[str, ...]:
    return tuple(sorted(_FACTORIES))


def providers_for(window: Any) -> tuple[StageWindowProvider, ...]:
    """``window`` 専用の provider を、登録順ではなく **名前順**で作る。

    名前順にしてあるのは、当たる順序が登録の書き方 (import の順) で
    変わらないようにするため。provider は互いに素な stage を見るので、
    順序が結果を変えてはいけない。
    """
    return tuple(_FACTORIES[name](window) for name in sorted(_FACTORIES))
