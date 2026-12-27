"""Per-op presentation hints for the generated parameter form.

``form_generator`` builds widgets straight from the pydantic schema
(prompt3.md タスク5), but three things are genuinely UI-only and have no
business in ``core``/``adapters``:

* which fields belong under ``Advanced settings`` (PDF p.13),
* a starting value for fields the schema leaves required-without-default
  (``HighpassParams.fpass`` etc. — a form must open with *something* in the
  box), and
* Japanese labels and spin-box ranges.

The generator also honours ``Field(json_schema_extra={"advanced": True})``
when a schema declares it inline; this table is the out-of-band route used
for the ops that prompt2 already shipped, so their files stay untouched
(prompt3.md 編集ポリシー: 既存ファイルの変更は要許可).

``order`` / ``colors`` (prompt9.md タスク2) add the filter palette's fixed
field order and per-field label colors (``UImodify_v1.pdf`` p.4-6). The
order is fixed per op rather than sorted dynamically by value, so a field
never jumps position while the user is mid-edit.

``hidden_fields`` / ``visible_when`` (prompt20 タスク4, ``UImodify_v5.pdf``
p.1) add the two things ``Rayleigh Wave Inversion`` needs and no earlier op
did: an argument that exists in the schema but must never reach the form,
and a row that only appears once another field takes a particular value.
Both are presentation-only — neither changes what ``values()`` reports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# フィルタの gpass / gstop は既存実装の既定値 (3 dB / 40 dB) をそのまま使う。
# axis は UI 全体で Parameter settings の先頭行 (コンボ) に置く —— Advanced
# には入れない。既定値は used axis (``app.axis_resolution.resolve_used_axis``)。
_FILTER_ADVANCED = frozenset({"gpass", "gstop"})

# UImodify_v1.pdf p.4-6: red / orange / blue / purple, 周波数の高い順に上から。
_RED = "#d0021b"
_ORANGE = "#f5a623"
_BLUE = "#1f6fd0"
_PURPLE = "#8b2fc9"

_PAVEMENT_TOOLTIP = (
    "舗装の上で測ったときだけ、厚さと Vs の両方を入れます。\n"
    "舗装はこの値に固定し、その下の地盤だけを解きます。\n"
    "分からないときの目安:\n"
    "  交通量の多い道  0.25 m・1300 m/s\n"
    "  生活道路        0.10 m・800 m/s"
)
_BOUNDARY_TOOLTIP = (
    "ボーリングや貫入試験で、層の境目の深さが分かっているときだけ入れます。\n"
    "地表から浅い順に、コンマで区切ります（例 2, 5）。\n"
    "層をこの深さで区切って解くので、境目の上下の Vs の差がはっきり出ます。\n"
    "深さは測線全体で 1 組です。境目が大きく変わる測線では使いません。"
)


DATA_AXIS_PRIORITY: tuple[str, ...] = ("y", "z", "x")
"""``axis_from_data`` を宣言した op のコンボに並べる順。"""


@dataclass(frozen=True)
class OpUiHints:
    advanced_fields: frozenset[str] = frozenset()
    defaults: dict[str, Any] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)
    ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    order: tuple[str, ...] = ()
    colors: dict[str, str] = field(default_factory=dict)

    hidden_fields: frozenset[str] = frozenset()
    """ウィジェットを作らない欄 (prompt20 確認事項(5), UImodify_v5.pdf p.1)。

    「advanced にも載せません。ユーザーには触らせない引数です」——
    ``Advanced settings`` に置いて畳んでおくのとは違い、**editor 自体を
    作らない**。値はスキーマ既定値 (または ``initial``) のまま
    ``ParamForm.values()`` に出るので、``Block.params`` には残り、
    fingerprint にも入る (案 A: 何で走ったかが params に残るほうが
    再現性が高い)。
    """

    blank_texts: dict[str, str] = field(default_factory=dict)
    """空欄にできる数値欄 (``Optional[float]``) の、空欄のときの表示。既定は「（自動）」。"""

    tooltips: dict[str, str] = field(default_factory=dict)
    """欄にマウスを重ねたときの説明 (ラベルと入力欄の両方に付ける)。無い欄には付けない。"""

    axis_from_data: bool = False
    """``axis`` のコンボを、グループのデータが**実際に持つ**軸だけに絞るか。

    並びは :data:`DATA_AXIS_PRIORITY` (y > z > x)。既定値はどの op も
    used axis (``app.axis_resolution.resolve_used_axis``) で、この宣言は
    その候補をデータの軸に絞るだけである。
    候補を解くのは ``GroupController.data_axes_for``、フォームへ渡すのは
    ``MainWindow`` (配置時の初期値と、フォームを開くときの選択肢の両方)。
    宣言した op でだけ効くので、既存の Group tool の挙動は変わらない。
    """

    visible_when: dict[str, tuple[str, tuple[Any, ...]]] = field(default_factory=dict)
    """条件付き表示: ``field -> (制御する field, その値の集合)``。

    制御側の現在値が集合に入るときだけ、その行 (ラベル + editor) を出す。
    ``method='haskell'`` を選んだときだけ ``forward`` / ``engine`` /
    ``n_layers`` を出す、という v5 p.1 赤字の要求がこれ。

    **隠れている行の値も ``values()`` には出る。** 行を消すのは表示の
    話であって、スキーマ検証は隠し欄込みで通す必要があるため
    (``n_layers`` は ``method='wavelength'`` では mixin が無視する引数
    なので、値が残っていても害が無い)。
    """


EMPTY_HINTS = OpUiHints()

OP_UI_HINTS: dict[str, OpUiHints] = {
    "core_bridge.highpass": OpUiHints(
        advanced_fields=_FILTER_ADVANCED,
        # fpass > fstop for a high-pass (ex_traveltimetomo.py of the amenomiya20260629 survey,
        # traveltime_tomography: highpass(AXIS, fpass=20, fstop=5)).
        defaults={"fpass": 20, "fstop": 5},
        labels={
            "fpass": "通過域[Hz]",
            "fstop": "阻止域[Hz]",
            "gpass": "通過域最大損失 gpass [dB]",
            "gstop": "阻止域最小減衰 gstop [dB]",
            "axis": "対象軸",
        },
        ranges={"fpass": (0.0, 100000.0), "fstop": (0.0, 100000.0)},
        # 作図どおり (仕様の衝突と解決 (3)): 周波数の高い順 fpass > fstop。
        order=("axis", "fpass", "fstop"),
        colors={"fpass": _RED, "fstop": _BLUE},
    ),
    "core_bridge.lowpass": OpUiHints(
        advanced_fields=_FILTER_ADVANCED,
        defaults={"fpass": 200, "fstop": 800},
        labels={
            "fpass": "通過域[Hz]",
            "fstop": "阻止域[Hz]",
            "gpass": "通過域最大損失 gpass [dB]",
            "gstop": "阻止域最小減衰 gstop [dB]",
            "axis": "対象軸",
        },
        ranges={"fpass": (0.0, 100000.0), "fstop": (0.0, 100000.0)},
        # 箇条書きどおり (仕様の衝突と解決 (3)): 周波数の高い順 fstop > fpass。
        order=("axis", "fstop", "fpass"),
        colors={"fstop": _RED, "fpass": _BLUE},
    ),
    "core_bridge.bandpass": OpUiHints(
        advanced_fields=_FILTER_ADVANCED,
        defaults={
            "fpass_low": 20.0,
            "fpass_high": 200.0,
            "fstop_low": 5.0,
            "fstop_high": 400.0,
        },
        labels={
            "fpass_low": "通過域-下端[Hz]",
            "fpass_high": "通過域-上端[Hz]",
            "fstop_low": "阻止域-下端[Hz]",
            "fstop_high": "阻止域-上端[Hz]",
            "axis": "対象軸",
        },
        # 作図どおり (仕様の衝突と解決 (2)): 周波数の高い順に上から。
        order=("axis", "fstop_high", "fpass_high", "fpass_low", "fstop_low"),
        colors={
            "fstop_high": _RED,
            "fpass_high": _ORANGE,
            "fpass_low": _BLUE,
            "fstop_low": _PURPLE,
        },
    ),
    "core_bridge.gain_agc": OpUiHints(
        advanced_fields=frozenset({"clip"}),
        labels={
            "batchsize": "バッチ幅 [sample]",
            "clip": "ゲイン上限",
            "axis": "対象軸",
        },
        ranges={"batchsize": (1, 100000), "clip": (1, 1000)},
        order=("axis",),
    ),
    # axis は remove() が全軸一括除去になって未使用 (スキーマには後方互換で
    # 残っている)。選んでも何も変わらない欄なので出さない。
    "core_bridge.remove_channels": OpUiHints(
        labels={"ui_channels": "削除 ch (1 始まり, カンマ区切り)"},
        hidden_fields=frozenset({"axis"}),
    ),
    # 近震源オフセットの ch 除去。引数は offset ただ 1 つで、advanced は
    # 設けない (Parameter settings に 1 行だけ出る)。axis はスキーマにも
    # 無い —— mute_near_offset は remove() と同じく全軸一括除去なので。
    "core_bridge.mute_near_offset": OpUiHints(
        advanced_fields=frozenset(),
        labels={"offset": "オフセット閾値(m)"},
        ranges={"offset": (0.0, 100000.0)},
    ),
    "core_bridge.trace_amp_regularize": OpUiHints(
        labels={"amp": "正規化振幅", "axis": "対象軸"},
        order=("axis",),
    ),
    "core_bridge.sort_distance": OpUiHints(),
    # UImodify_v12.pdf p.3 の 5 op。axis は Parameter settings の先頭行
    # (報告1 で advanced から移した)。
    "core_bridge.timepick": OpUiHints(
        labels={
            "axis": "取得軸",
            "t_from": "開始時刻(s)",
            "t_to": "終端時刻(s)",
        },
        ranges={"t_from": (0.0, 100000.0), "t_to": (0.0, 100000.0)},
        order=("axis", "t_from", "t_to"),
    ),
    "core_bridge.mute_initial": OpUiHints(
        advanced_fields=frozenset({"taper_sample"}),
        labels={
            "axis": "取得軸",
            "velocity": "ミュート速度(m/s)",
            "offset_time": "時刻オフセット(s)",
            "taper_sample": "テーパ長(サンプル, 0=自動)",
        },
        ranges={
            "velocity": (0.0, 100000.0),
            "offset_time": (0.0, 100000.0),
            "taper_sample": (0, 100000),
        },
        order=("axis", "velocity", "offset_time"),
    ),
    # 初動前ミュートと同じ形 (taper_sample: 0 = 自動)。
    "core_bridge.mute_subsequent": OpUiHints(
        advanced_fields=frozenset({"taper_sample"}),
        labels={
            "axis": "取得軸",
            "velocity": "ミュート速度(m/s)",
            "offset_time": "時刻オフセット(s)",
            "taper_sample": "テーパ長(サンプル, 0=自動)",
        },
        ranges={
            "velocity": (0.0, 100000.0),
            "offset_time": (0.0, 100000.0),
            "taper_sample": (0, 100000),
        },
        order=("axis", "velocity", "offset_time"),
    ),
    "core_bridge.wiener_deconv": OpUiHints(
        advanced_fields=frozenset({"Nit", "lam", "batchsize"}),
        labels={
            "axis": "取得軸",
            "Nit": "最適化反復回数",
            "lam": "正規化パラメータ",
            "batchsize": "バッチサイズ",
        },
        ranges={"Nit": (1, 100000)},
        order=("axis",),
    ),
    "core_bridge.deconvolution_pred": OpUiHints(
        advanced_fields=frozenset({"n", "alpha"}),
        labels={
            "axis": "取得軸",
            "n": "オペレータサイズ",
            "alpha": "予測オーダー",
        },
        ranges={"n": (1, 100000), "alpha": (1, 100000)},
        order=("axis",),
    ),
    "core_bridge.fk_filter": OpUiHints(
        advanced_fields=frozenset({"gain"}),
        labels={
            "axis": "取得軸",
            "v_min": "除去速度帯-下端(m/s)",
            "v_max": "除去速度帯-上端(m/s)",
            "f_min": "周波数レンジ-下端(Hz)",
            "f_max": "周波数レンジ-上端(Hz)",
            "gain": "ゲイン",
        },
        ranges={
            "v_min": (0.0, 100000.0),
            "v_max": (0.0, 100000.0),
            "f_min": (0.0, 100000.0),
            "f_max": (0.0, 100000.0),
            "gain": (0.0, 1000.0),
        },
        order=("axis", "v_min", "v_max", "f_min", "f_max"),
    ),
    "synthetic.gain": OpUiHints(
        labels={"factor": "ゲイン倍率"},
        ranges={"factor": (-1000.0, 1000.0)},
    ),
    # UImodify_v5.pdf p.1: 「立ち上げ時に指定する引数は [解析最大深度(m)] のみ
    # にし、ほかはすべて advanced setting 行きにする」。
    # 対応表は archive/finished_tasks/ui/prompts_claude/prompt20.md「参考: 引数の対応表」。
    "group.surface_wave_inversion": OpUiHints(
        advanced_fields=frozenset(
            {
                "vel_min",
                "vel_max",
                "freq_min",
                "freq_max",
                "depth_factor",
                "method",
                "forward",
                "engine",
                "n_layers",
                "init_vs_rule",
                "vp_rule",
                "trim_picks",
                "pavement_thickness",
                "pavement_vs",
                "layer_boundaries",
                "basement_vs",
                "love_n_layers",
                "love_higher_mode_max",
                "love_pso_n_runs",
                "love_pso_max_iter",
                "love_sensitivity_cutoff",
            }
        ),
        labels={
            "axis": "対象軸 — 軸を選択してください",
            "max_depth": "解析最大深度 [m]",
            "vel_min": "位相速度範囲-下限 [m/s]",
            "vel_max": "位相速度範囲-上限 [m/s]",
            "freq_min": "周波数範囲-下限 [Hz]",
            "freq_max": "周波数範囲-上限 [Hz]",
            "depth_factor": "深度換算係数",
            "method": "解析手法",
            "forward": "順解析ソルバ",
            "engine": "逆解析エンジン",
            "n_layers": "層数",
            "init_vs_rule": "初期 Vs の作り方",
            "vp_rule": "Vp・密度の扱い",
            "trim_picks": "誤ピックの除去",
            "pavement_thickness": "舗装の厚さ [m]（空欄＝舗装なし）",
            "pavement_vs": "舗装の Vs [m/s]（空欄＝舗装なし）",
            "layer_boundaries": "層の境目の深さ [m]（例 2, 5。空欄＝指定なし）",
            "basement_vs": "基盤 Vs [m/s]（空欄＝自動で概算）",
            "love_n_layers": "層数 (Love)",
            "love_higher_mode_max": "高次モード上限 (Love)",
            "love_pso_n_runs": "PSO 試行回数 (Love)",
            "love_pso_max_iter": "PSO 反復上限 (Love)",
            "love_sensitivity_cutoff": "感度カットオフ (Love)",
        },
        ranges={
            "max_depth": (0.1, 1000.0),
            "vel_min": (0.1, 10000.0),
            "vel_max": (0.1, 10000.0),
            "freq_min": (0.1, 10000.0),
            "freq_max": (0.1, 10000.0),
            "depth_factor": (0.1, 10.0),
            "n_layers": (1, 100),
            "basement_vs": (1.0, 10000.0),
            "pavement_thickness": (0.01, 5.0),
            "pavement_vs": (1.0, 5000.0),
            "love_n_layers": (1, 100),
            "love_higher_mode_max": (0, 10),
            "love_pso_n_runs": (1, 200),
            "love_pso_max_iter": (10, 5000),
            "love_sensitivity_cutoff": (0.0, 1.0),
        },
        blank_texts={
            "pavement_thickness": "（舗装なし）",
            "pavement_vs": "（舗装なし）",
        },
        tooltips={
            "pavement_thickness": _PAVEMENT_TOOLTIP,
            "pavement_vs": _PAVEMENT_TOOLTIP,
            "layer_boundaries": _BOUNDARY_TOOLTIP,
        },
        # axis (対象軸) を最上段に。以下は plan40 §9 T1-3 の並び。
        order=(
            "axis",
            "max_depth",
            "vel_min",
            "vel_max",
            "freq_min",
            "freq_max",
            "depth_factor",
            "basement_vs",
            "method",
            "forward",
            "engine",
            "n_layers",
            "init_vs_rule",
            "vp_rule",
            "trim_picks",
            "pavement_thickness",
            "pavement_vs",
            "layer_boundaries",
            "love_n_layers",
            "love_higher_mode_max",
            "love_pso_n_runs",
            "love_pso_max_iter",
            "love_sensitivity_cutoff",
        ),
        # 「advanced にも載せません。ユーザーには触らせない引数です」(p.1)。
        hidden_fields=frozenset({"df", "dc", "picking_mode", "cmp_mode"}),
        # p.1 赤字: engine / forward / n_layers は method='haskell' のときだけ
        # 設定欄が出現する。Love 欄は axis='y' のときだけ出す。
        # visible_when は 1 欄につき 1 条件のみ (多条件 AND への拡張はしない、
        # plan40 §12 G7) —— axis='y' で Rayleigh 専用欄が見えていても
        # call_kwargs() が無視するため実害はない。
        visible_when={
            "forward": ("method", ("haskell",)),
            "engine": ("method", ("haskell",)),
            "n_layers": ("method", ("haskell", "recommended")),
            "init_vs_rule": ("method", ("recommended",)),
            "vp_rule": ("method", ("recommended",)),
            "trim_picks": ("method", ("recommended",)),
            "pavement_thickness": ("method", ("haskell", "recommended")),
            "pavement_vs": ("method", ("haskell", "recommended")),
            "layer_boundaries": ("method", ("recommended",)),
            "love_n_layers": ("axis", ("y",)),
            "love_higher_mode_max": ("axis", ("y",)),
            "love_pso_n_runs": ("axis", ("y",)),
            "love_pso_max_iter": ("axis", ("y",)),
            "love_sensitivity_cutoff": ("axis", ("y",)),
        },
    ),
    # UImodify_v8.pdf p.1: 見える引数は「取得軸」と「深度(m)」の 2 つだけ。
    # Advanced settings は 8 欄、それ以外 (nx / nz / picking_mode /
    # representative_index) は「一切 UI に出さない」。
    "group.traveltime_tomography": OpUiHints(
        advanced_fields=frozenset(
            {
                "vmin_init",
                "vmax_init",
                "dh",
                "initial_method",
                "inversion_method",
                "n_iter",
                "s_min",
                "s_max",
            }
        ),
        labels={
            "axis": "取得軸",
            "depth_m": "深度(m)",
            "vmin_init": "vmin_init",
            "vmax_init": "vmax_init",
            "dh": "グリッド幅dh(m)",
            "initial_method": "初期モデル作成",
            "inversion_method": "inversion_method",
            "n_iter": "n_iter",
            "s_min": "s_min",
            "s_max": "s_max",
        },
        ranges={
            "depth_m": (0.1, 10000.0),
            "vmin_init": (0.1, 100000.0),
            "vmax_init": (0.1, 100000.0),
            "dh": (0.001, 1000.0),
            "n_iter": (1, 100000),
            "s_min": (1e-6, 10.0),
            "s_max": (1e-6, 10.0),
        },
        # 見える 2 欄が先頭、以下は Advanced settings の並び (p.1 の順)。
        order=(
            "axis",
            "depth_m",
            "vmin_init",
            "vmax_init",
            "dh",
            "initial_method",
            "inversion_method",
            "n_iter",
            "s_min",
            "s_max",
        ),
        # 「その他、tomography の引数は全て見せない」(p.1)。``nx``/``nz`` は
        # ``dh`` と ``深度(m)`` から導く値で上書きされる (確認事項(3))。
        hidden_fields=frozenset(
            {
                "nx",
                "nz",
                "picking_mode",
                "representative_index",
                # 標高静補正の置換速度。既定 (None) はショットごとの
                # 近オフセット見かけ速度から自動推定するので、p.1 の
                # 「その他の引数は全て見せない」に従って伏せる。
                "elevation_replacement_velocity",
            }
        ),
    ),
    # UImodify_v10.pdf p.1 の 7 欄 + depth_vel が Advanced settings。ただし
    # axis だけは報告1 (UI 全体で axis を Parameter settings の先頭に置く) で
    # 基本欄に移した。非表示 6 個は「ユーザーに編集させない変数」。
    # 8 欄目の depth_vel は PDF に無く、ユーザ決定 (2026-09-05, plan30 R5c) で足したもの
    # ―― depth_conversion_mode を "dix_interval_velocity" に固定しても、
    # surface statics (shift_to_surface Step A) には効き続けるため。
    "group.nmo_correction": OpUiHints(
        advanced_fields=frozenset(
            {"v_min", "v_max", "gate_len", "gate_step",
             "round_targets", "criterion", "depth_vel"}
        ),
        labels={
            "axis": "取得軸",
            "v_min": "最小解析速度",
            "v_max": "最大解析速度",
            "gate_len": "窓長",
            "gate_step": "窓間隔",
            "round_targets": "丸目少数位",
            "criterion": "打切基準",
            "depth_vel": "静的補正速度",
        },
        ranges={
            "v_min": (0.1, 100000.0),
            "v_max": (0.1, 100000.0),
            "gate_len": (0.0001, 100.0),
            "gate_step": (0.0001, 100.0),
            "round_targets": (0, 12),
            "criterion": (1, 100000),
            "depth_vel": (0.1, 100000.0),
        },
        # 先頭 7 つは PDF p.1 の並びのまま。depth_vel は PDF 外なので末尾に置く。
        order=("axis", "v_min", "v_max", "gate_len", "gate_step",
               "round_targets", "criterion", "depth_vel"),
        hidden_fields=frozenset(
            {"show_est_vel", "return_stacking_velocity", "depth_conversion_mode",
             "n_depth_samples", "plot_x_as_distance", "n_vel"}
        ),
    ),
    # 見える欄は 取得軸 / 速度モデル (上端・下端) の 3 つ。それ以外は Advanced。
    # 描画引数 (title / figsize / cmap ...) は描画設定で編集するのでスキーマに無い。
    "group.fk_migration": OpUiHints(
        advanced_fields=frozenset(
            {"z_max", "dz", "velocity_mode", "v_const", "fmin", "fmax",
             "pad_t", "pad_x", "mute_evanescent", "jacobian_weight"}
        ),
        labels={
            "axis": "取得軸",
            "vs_model_top": "速度モデル 上端 [m/s]",
            "vs_model_bottom": "速度モデル 下端 [m/s]",
            "z_max": "解析最大深度 [m]",
            "dz": "深度グリッド幅 [m]",
            "velocity_mode": "マイグレーション速度の算出法",
            "v_const": "一定速度 [m/s]",
            "fmin": "周波数下限 [Hz] (0=DC)",
            "fmax": "周波数上限 [Hz] (0=Nyquist)",
            "pad_t": "時間軸パディング倍率",
            "pad_x": "CMP軸パディング倍率",
            "mute_evanescent": "evanescent 領域をミュート",
            "jacobian_weight": "Jacobian 振幅補正",
        },
        ranges={
            "vs_model_top": (0.1, 100000.0),
            "vs_model_bottom": (0.1, 100000.0),
            "z_max": (0.01, 100000.0),
            "dz": (0.0001, 1000.0),
            "v_const": (0.1, 100000.0),
            "fmin": (0.0, 100000.0),
            "fmax": (0.0, 100000.0),
            "pad_t": (1, 64),
            "pad_x": (1, 64),
        },
        order=("axis", "vs_model_top", "vs_model_bottom", "z_max", "dz",
               "velocity_mode", "v_const", "fmin", "fmax",
               "pad_t", "pad_x", "mute_evanescent", "jacobian_weight"),
        visible_when={"v_const": ("velocity_mode", ("const",))},
    ),
    # axis だけを持つ / axis が先頭の Group tool。ラベルと先頭行の宣言のみ。
    "group.cmp_gathering": OpUiHints(labels={"axis": "取得軸"}, order=("axis",)),
    "group.cmp_cc": OpUiHints(labels={"axis": "取得軸"}, order=("axis",)),
    "group.geomet_align_stack": OpUiHints(labels={"axis": "取得軸"}, order=("axis",)),
    # UImodify_v11.pdf p.1: Parameter settings に見せる引数は無し。
    # VS_MODEL は 2 欄に割る (ユーザ回答 2026-09-06, plan32 §13 (2))。
    "group.kirchhoff_migration": OpUiHints(
        advanced_fields=frozenset(
            {"vs_model_top", "vs_model_bottom", "z_max", "dz"}
        ),
        labels={
            "vs_model_top": "速度モデル 上端 [m/s]",
            "vs_model_bottom": "速度モデル 下端 [m/s]",
            "z_max": "解析最大深度 [m]",
            "dz": "深度グリッド幅 [m]",
        },
        ranges={
            "vs_model_top": (0.1, 100000.0),
            "vs_model_bottom": (0.1, 100000.0),
            "z_max": (0.01, 100000.0),
            "dz": (0.0001, 1000.0),
        },
        order=("vs_model_top", "vs_model_bottom", "z_max", "dz"),
        hidden_fields=frozenset({"aperture_half", "amplitude_weight"}),
    ),
    # Backscatter Distribution: 見える欄は 取得軸 / 周波数レンジ / 速度レンジ、
    # Advanced settings は 窓枠サイズ (N) のみ。consider_nearoffset /
    # window_position / mode は UI に出さない。
    "group.backscatter_distribution": OpUiHints(
        advanced_fields=frozenset({"N"}),
        labels={
            "axis": "取得軸",
            "freq": "周波数レンジ[Hz]",
            "v_range": "速度レンジ[m/s]",
            "N": "窓枠サイズ",
        },
        ranges={"N": (1, 100000)},
        order=("axis", "freq", "v_range", "N"),
        hidden_fields=frozenset(
            {"consider_nearoffset", "window_position", "mode"}
        ),
        axis_from_data=True,
    ),
    "synthetic.highpass": OpUiHints(
        advanced_fields=frozenset({"cutoff_bin"}),
        labels={"cutoff_bin": "カットオフ bin"},
        ranges={"cutoff_bin": (0, 100000)},
    ),
}


def hints_for(op_id: str) -> OpUiHints:
    return OP_UI_HINTS.get(op_id, EMPTY_HINTS)
