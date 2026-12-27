"""グループ解析の「次の操作」を決める純関数 (plan56 §5.2・§5.4)。Qt に依存しない。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

GuideTarget = Literal["open_button", "group_button", "group_tools", "add_button", "grid"]
AnalysisState = Literal["none", "not_run", "stale", "failed", "completed"]


@dataclass(frozen=True)
class GuideInputs:
    n_lanes: int = 0
    """グループに入っていない列 (= root の列) の数。"""
    n_selected: int = 0
    """そのうち選択中の数。グループの中の列は数えない。"""
    n_groups: int = 0
    group_selected: bool = False
    tool_name: str | None = None
    """Group tools で選択中の解析の表示名。"""
    analysis: AnalysisState = "none"
    """選択中の解析ブロックの状態。選んでいなければ ``none``。"""
    running: bool = False


@dataclass(frozen=True)
class GuideStep:
    step_id: str
    title: str
    body: str
    target: GuideTarget


def next_step(s: GuideInputs) -> GuideStep:
    """上から順に、最初に当てはまったものを返す (plan56 §5.4 の表)。"""
    if s.running:
        return GuideStep("running", "⑤ 解析を実行しています",
                         "終わるまでそのままお待ちください。進み具合は下の「実行ログ」に出ます。", "grid")
    if s.n_selected >= 2:
        return GuideStep("make_group", "③ グループ化する",
                         f"左上の「グループ化 (group)」を押すと、選んだ {s.n_selected} 列が 1 つのグループにまとまり、"
                         "グループ解析を置けるようになります。", "group_button")
    if s.analysis == "failed":
        return GuideStep("failed", "⑤ 解析が途中で止まりました",
                         "理由は下の「実行ログ」に出ています。左の「Parameter settings」で条件を直し、"
                         "もう一度「Run」を押してください。", "grid")
    if s.analysis == "stale":
        return GuideStep("stale", "⑤ もう一度実行する",
                         "条件かデータが変わったので、いまの結果は古くなっています。"
                         "「Run」を押すと、新しい条件で計算し直します。", "grid")
    if s.analysis == "completed":
        return GuideStep("completed", "解析が終わりました",
                         "結果の図をダブルクリックすると、大きな窓で開きます。"
                         "別の解析を足すときは、オレンジ色のグループの見出しをクリックします。", "grid")
    if s.analysis == "not_run":
        return GuideStep("run", "⑤ 解析を実行する",
                         "解析ブロックの右にある赤い「Run」を押すと、計算が始まります。"
                         "条件は左の「Parameter settings」で変えられます。", "grid")
    if s.group_selected and s.tool_name:
        return GuideStep("add_analysis", "④ 解析を追加する",
                         f"「解析を追加」を押すと、{s.tool_name} がグループに置かれます。", "add_button")
    if s.group_selected:
        return GuideStep("pick_tool", "④ 解析を選ぶ",
                         "左の「Group tools」から、行いたい解析（色の付いたボタン）を 1 つ押します。", "group_tools")
    if s.n_groups >= 1:
        return GuideStep("select_group", "④ グループを選ぶ",
                         "オレンジ色のグループの見出しをクリックすると、左の「Group tools」が使えるようになります。",
                         "grid")
    if s.n_lanes == 0:
        return GuideStep("open", "① データを開く",
                         "左上の「データを開く (open)」を押して、波形ファイルを選びます。"
                         "グループ解析には 2 つ以上のファイルが必要です。", "open_button")
    if s.n_lanes == 1:
        return GuideStep("open_more", "① データをもう 1 つ開く",
                         "グループ解析には 2 つ以上のファイルが必要です。"
                         "「データを開く (open)」をもう一度押して追加します。", "open_button")
    if s.n_selected == 1:
        return GuideStep("select_more", "② もう 1 列選ぶ",
                         "Ctrl キーを押しながら、別の列の見出し（青い枠）をクリックすると、選ぶ列が増えます。", "grid")
    return GuideStep("select_lanes", "② まとめる列を選ぶ",
                     "列の見出し（番号の下の枠）をクリックします。2 列目からは Ctrl キーを押しながらクリックします。",
                     "grid")


def group_button_hint(*, n_lanes: int, n_selected: int, n_selected_in_group: int) -> tuple[bool, str]:
    """「グループ化」ボタンの ``(押せるか, 下に出す 1 行)`` (plan56 §5.2)。"""
    if n_selected >= 2:
        return True, f"選択中の {n_selected} 列を 1 つのグループにまとめます。"
    if n_selected_in_group:
        return False, "グループの中の列は、さらにグループ化できません。"
    if n_lanes < 2:
        return False, "データを 2 つ以上開くと使えます。"
    return False, f"列の見出しを 2 つ以上選ぶと押せます（Ctrl+クリックで追加）。いま {n_selected} 列。"
