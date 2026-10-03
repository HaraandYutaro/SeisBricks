"""DispersionSeries / build_dispersion_series (prompt23a タスク1, v5 p.5-6).

Qt は要らない —— ``app/`` は GUI を知らない層で、ここで確かめるのは
「adapters の ``RayleighRunResult`` を duck typing で読み、1 target を
1 枚の ``SectionFrame`` (分散イメージ) とピック曲線にする」という
変換だけである。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.seisbricks.app.dispersion_series import build_dispersion_series
from src.seisbricks.app.section_frame import SectionFrame

N_F = 6
N_C = 4
F_MESH = np.linspace(2.0, 30.0, N_F)
C_MESH = np.linspace(100.0, 400.0, N_C)


def _picks(seed: int) -> SimpleNamespace:
    """``PickedDispersionCurve`` と同じく ``.f`` / ``.c`` を持つだけのもの.

    **f 降順**で返す —— ``picks_at`` が昇順に整えることの確認に使う。
    """
    f = F_MESH[::-1].copy()
    c = (150.0 + 10.0 * np.arange(N_F) + seed)[::-1].copy()
    return SimpleNamespace(f=f, c=c, mode=0)


def _result(targets=(-0.25, 1.1875, 18.75), **overrides):
    """``RayleighRunResult`` と同じ属性を持つだけのオブジェクト.

    ``adapters`` を import しないのは意図的 —— 契約が属性名だけであること
    (duck typing) をテスト自身が体現する (``test_gather_frames.py`` と同じ)。
    """
    count = len(targets)
    payload = dict(
        cmp_x=np.asarray(targets, dtype=float),
        picks=[_picks(i) for i in range(count)],
        # 契約どおり (n_f, n_c) —— _dispersion_image_impl が input.T を
        # imshow している向き。
        res_maps=[
            np.arange(N_F * N_C, dtype=float).reshape(N_F, N_C) * (i + 1)
            for i in range(count)
        ],
        f_meshes=[F_MESH.copy() for _ in range(count)],
        c_meshes=[C_MESH.copy() for _ in range(count)],
        method="wavelength",
        depth_factor=2.5,
        qc=[
            SimpleNamespace(
                c_min_valid=2.0 * F_MESH, c_max_valid=30.0 * F_MESH
            )
            for _ in range(count)
        ],
    )
    payload.update(overrides)
    return SimpleNamespace(**payload)


# ------------------------------------------------------------ duck typing
def test_build_dispersion_series_reads_the_contract():
    series = build_dispersion_series(_result())

    assert series is not None
    assert series.count == 3
    np.testing.assert_allclose(series.targets, [-0.25, 1.1875, 18.75])


@pytest.mark.parametrize(
    "missing",
    ["cmp_x", "picks", "res_maps", "f_meshes", "c_meshes", "method", "depth_factor"],
)
def test_an_object_missing_any_contract_attribute_is_not_editable(missing):
    """1 つでも欠ければ ``None`` —— 「ピッキング編集非対応」の判定そのもの."""
    payload = vars(_result()).copy()
    del payload[missing]
    assert build_dispersion_series(SimpleNamespace(**payload)) is None


def test_an_unrelated_result_object_is_not_editable():
    assert build_dispersion_series({"section": np.zeros((2, 2))}) is None
    assert build_dispersion_series(None) is None


def test_ragged_parallel_arrays_are_not_editable():
    """長さの揃わない並列配列は回収側の契約違反 —— 黙って非対応に落ちる."""
    result = _result()
    result.picks = result.picks[:2]
    assert build_dispersion_series(result) is None


def test_empty_targets_are_not_editable():
    assert build_dispersion_series(_result(targets=())) is None


def test_a_res_map_that_does_not_fit_the_grid_is_not_editable():
    """形の食い違いは「非対応」—— ``image_at`` まで持ち越して落ちない.

    窓 (prompt23b) は ``set_series`` の中で 1 枚目を描くので、ここで
    ``None`` にしておかないと「開いた瞬間に落ちる」ことになる。
    """
    result = _result()
    result.res_maps = [np.zeros((3, 3)) for _ in range(result.cmp_x.size)]

    assert build_dispersion_series(result) is None


def test_the_grid_check_does_not_build_any_image():
    """前検査は**形だけ**を見る —— キャッシュは空のまま (遅延生成を壊さない)."""
    series = build_dispersion_series(_result())

    assert series is not None
    assert series.cached_indices == []


def test_has_profile_fn_says_whether_the_1d_preview_can_be_drawn():
    """描画層が「プレビューを出すか」を、例外を出さずに聞ける口."""
    assert build_dispersion_series(_result()).has_profile_fn is False
    with_fn = build_dispersion_series(
        _result(), profile_fn=lambda f, c: (f, c)
    )
    assert with_fn.has_profile_fn is True


def test_unsorted_cmp_x_is_sorted_with_the_parallel_arrays():
    """昇順の保証はこちら側で持つ —— 並列配列も同じ順に並ぶこと."""
    result = _result(targets=(18.75, -0.25, 1.1875))
    base = np.arange(N_F * N_C, dtype=float).reshape(N_F, N_C)
    # target ごとの目印: 18.75→×10, -0.25→×20, 1.1875→×30 (この順で渡す)
    result.res_maps = [base * 10, base * 20, base * 30]

    series = build_dispersion_series(result)

    assert series is not None
    np.testing.assert_allclose(series.targets, [-0.25, 1.1875, 18.75])
    for index, multiplier in enumerate((20, 30, 10)):
        np.testing.assert_allclose(
            series.image_at(index).values, (base * multiplier).T
        )


# ------------------------------------------------------------ 画像
def test_image_at_returns_a_section_frame_on_frequency_velocity_axes():
    series = build_dispersion_series(_result())

    frame = series.image_at(1)

    assert isinstance(frame, SectionFrame)
    np.testing.assert_allclose(frame.x, F_MESH)
    np.testing.assert_allclose(frame.y, C_MESH)
    assert frame.x_label == "周波数 [Hz]"
    assert frame.y_label == "位相速度 [m/s]"
    assert frame.value_label == "振幅"
    assert frame.y_down is False, "位相速度は上向きに増える (深度断面と逆)"


def test_image_at_transposes_the_res_map_onto_z_k():
    """``res`` は (n_f, n_c) —— ``SectionFrame.values`` は (Z=n_c, K=n_f)."""
    result = _result()
    series = build_dispersion_series(result)

    frame = series.image_at(2)

    assert frame.values.shape == (N_C, N_F)
    np.testing.assert_allclose(frame.values, np.asarray(result.res_maps[2]).T)


def test_image_at_uses_the_window_title():
    series = build_dispersion_series(_result())

    assert series.image_at(1).title == "CMP-cc target = 1.1875 m"


def test_image_cache_is_lazy_and_holds_only_the_recent_few():
    series = build_dispersion_series(_result())

    assert series.cached_indices == [], "開いた時点では 1 枚も作らない"
    first = series.image_at(1)
    assert series.image_at(1) is first, "同じ index は同じオブジェクト"
    series.image_at(2)
    assert series.cached_indices == [1, 2]
    assert len(series.cached_indices) < series.count


def test_the_image_cache_evicts_the_oldest():
    series = build_dispersion_series(
        _result(targets=tuple(float(i) for i in range(20)))
    )
    for index in range(20):
        series.image_at(index)

    assert len(series.cached_indices) <= 4
    assert series.cached_indices[-1] == 19


# ------------------------------------------------------------ ピックと帯
def test_picks_at_returns_the_curve_sorted_by_frequency():
    result = _result()
    series = build_dispersion_series(result)

    f, c = series.picks_at(1)

    assert np.all(np.diff(f) > 0), "f は昇順"
    np.testing.assert_allclose(f, F_MESH)
    # 元データは降順で入れてある —— 対応する c も一緒に並ぶこと
    np.testing.assert_allclose(c, 150.0 + 10.0 * np.arange(N_F) + 1)


def test_band_at_reads_the_nyquist_band_from_qc():
    series = build_dispersion_series(_result())

    band = series.band_at(0)

    assert band is not None
    c_min, c_max = band
    np.testing.assert_allclose(c_min, 2.0 * F_MESH)
    np.testing.assert_allclose(c_max, 30.0 * F_MESH)


def test_band_at_is_none_without_qc_or_band():
    assert build_dispersion_series(_result(qc=None)).band_at(0) is None

    no_band = _result(
        qc=[SimpleNamespace(c_min_valid=None, c_max_valid=None) for _ in range(3)]
    )
    assert build_dispersion_series(no_band).band_at(0) is None


# ------------------------------------------------------------ プロファイル
def test_profile_from_calls_the_injected_function():
    calls = []

    def fake_profile(f, c):
        calls.append((np.asarray(f), np.asarray(c)))
        return np.asarray([1.0, 2.0]), np.asarray([100.0, 200.0])

    series = build_dispersion_series(_result(), profile_fn=fake_profile)

    z, vs = series.profile_from([30.0, 2.0], [300.0, 150.0])

    np.testing.assert_allclose(z, [1.0, 2.0])
    np.testing.assert_allclose(vs, [100.0, 200.0])
    assert len(calls) == 1, "注入された関数を呼ぶだけ"


def test_profile_from_without_injection_says_what_is_missing():
    series = build_dispersion_series(_result())

    with pytest.raises(RuntimeError, match="profile_fn"):
        series.profile_from([10.0], [200.0])


# ------------------------------------------------------------ index と値
def test_index_of_nearest_snaps_on_an_unevenly_spaced_target_list():
    series = build_dispersion_series(_result())

    assert series.index_of_nearest(-10.0) == 0  # 左端の外
    assert series.index_of_nearest(0.4) == 0  # -0.25 (0.65) < 1.1875 (0.7875)
    assert series.index_of_nearest(1.0) == 1
    assert series.index_of_nearest(9.0) == 1  # 1.1875 と 18.75 の間、近いのは左
    assert series.index_of_nearest(10.5) == 2
    assert series.index_of_nearest(1e6) == 2  # 右端の外


def test_clamp_keeps_the_index_inside_the_series():
    series = build_dispersion_series(_result())

    assert series.clamp(-5) == 0
    assert series.clamp(99) == 2
    assert series.value_at(99) == 18.75
    assert series.vmin == -0.25
    assert series.vmax == 18.75


# ------------------------------------------------------------ 表示書式
def test_title_and_label_follow_the_mock():
    series = build_dispersion_series(_result())

    assert series.title_for(1) == "CMP-cc target = 1.1875 m"  # p.5 のタイトル
    assert series.label_for(1) == "分散曲線 取得位置 (2/3)"  # 1 始まり
    assert series.label_for(0) == "分散曲線 取得位置 (1/3)"
    assert series.label_for(2) == "分散曲線 取得位置 (3/3)"
