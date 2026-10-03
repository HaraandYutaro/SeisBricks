"""``ShotDataRef`` の ``valid_axes`` (UImodify_v6.pdf p.1 修正案 1).

「そのデータが実際に持っている軸」を、**読み込みコストを増やさずに**
出す (仕様確認事項(6))。読む口 (``valid_axes``) と読まない口
(``known_valid_axes``) が分かれているのがこのファイルの主題である。
"""

from __future__ import annotations

import numpy as np
import pytest

from src.seisbricks.adapters.shot_data import (
    NpzShotDataRef,
    SyntheticShotDataRef,
)

SMALL = {"n_channels": 4, "n_samples": 64, "noise": 0.0}


# ------------------------------------------------- SyntheticShotDataRef


def test_synthetic_ref_has_only_y():
    ref = SyntheticShotDataRef(name="shot", **SMALL)
    assert ref.valid_axes == ("y",)


def test_synthetic_valid_axes_does_not_regenerate_the_shot():
    ref = SyntheticShotDataRef(name="shot", **SMALL)
    assert ref.valid_axes == ("y",)
    shot = ref._shot
    assert ref.valid_axes == ("y",)
    assert ref._shot is shot


def test_synthetic_known_valid_axes_is_none_until_something_loads():
    ref = SyntheticShotDataRef(name="shot", **SMALL)
    assert ref.known_valid_axes is None
    ref.load()
    assert ref.known_valid_axes == ("y",)


# ------------------------------------------------------ NpzShotDataRef


@pytest.fixture
def npz_path(tmp_path):
    """``x`` / ``z`` が「``None`` を包んだ 0 次元 object 配列」の npz。

    実測 (``sample_data/npz/realdata/*.npz`` 29 本) の形をそのまま
    写したもの —— ここが ``valid_axes`` の一番効くところである。
    """
    path = tmp_path / "shot.npz"
    np.savez(
        path,
        y=np.zeros((4, 32), dtype=np.int32),
        x=np.array(None, dtype=object),
        z=np.array(None, dtype=object),
        fs=10000.0,
        interval=0.25,
        source_x=-0.125,
        distance=np.arange(4, dtype=float),
        name="shot",
    )
    return str(path)


def test_npz_ref_reports_only_the_two_dimensional_axis(npz_path):
    assert NpzShotDataRef(npz_path).valid_axes == ("y",)


def test_valid_axes_loads_once(npz_path):
    """2 回目は ``load()`` を呼ばない (仕様確認事項(6))。"""
    ref = NpzShotDataRef(npz_path)
    calls = []
    original = ref.load

    def counted():
        calls.append(1)
        return original()

    ref.load = counted  # type: ignore[method-assign]
    assert ref.valid_axes == ("y",)
    assert len(calls) == 1
    assert ref.valid_axes == ("y",)
    assert len(calls) == 1


def test_geometry_and_valid_axes_share_one_load(npz_path):
    """``geometry`` を先に触っても、``valid_axes`` は開き直さない。

    別々にキャッシュすると 1 列につき 24×16384 を 2 度読むことになる。
    """
    ref = NpzShotDataRef(npz_path)
    calls = []
    original = ref.load

    def counted():
        calls.append(1)
        return original()

    ref.load = counted  # type: ignore[method-assign]
    assert ref.geometry is not None
    assert ref.valid_axes == ("y",)
    assert len(calls) == 1


def test_a_broken_path_gives_an_empty_tuple_and_never_raises(tmp_path):
    """壊れた npz が 1 本混ざっているだけで GUI が落ちてはいけない。"""
    ref = NpzShotDataRef(str(tmp_path / "does_not_exist.npz"))
    assert ref.valid_axes == ()
    assert ref.valid_axes == ()  # 2 回目も静かに ()


def test_a_broken_path_is_not_reopened_on_every_call(tmp_path):
    ref = NpzShotDataRef(str(tmp_path / "does_not_exist.npz"))
    calls = []
    original = ref.load

    def counted():
        calls.append(1)
        return original()

    ref.load = counted  # type: ignore[method-assign]
    assert ref.valid_axes == ()
    assert ref.valid_axes == ()
    assert len(calls) == 1


def test_known_valid_axes_never_opens_the_file(npz_path):
    """``GridStackView.rebuild()`` が使う口: 列を置いただけで npz を
    開かないための境目 (仕様確認事項(6))。"""
    ref = NpzShotDataRef(npz_path)
    calls = []
    original = ref.load

    def counted():
        calls.append(1)
        return original()

    ref.load = counted  # type: ignore[method-assign]
    assert ref.known_valid_axes is None
    assert calls == []
    assert ref.valid_axes == ("y",)
    assert ref.known_valid_axes == ("y",)
    assert len(calls) == 1


def test_known_valid_axes_reports_empty_after_a_failure(tmp_path):
    """「まだ読んでいない」(``None``) と「読んだが無い」(``()``) の別。"""
    ref = NpzShotDataRef(str(tmp_path / "gone.npz"))
    assert ref.known_valid_axes is None
    assert ref.valid_axes == ()
    assert ref.known_valid_axes == ()


# ------------------------------------------- 読込時の距離順ソート

_GEO5_DAT = (
    __import__("pathlib").Path(__file__).resolve().parents[3]
    / "sample_data"
    / "sg2"
    / "GEO_1021.DAT"
)


@pytest.mark.skipif(not _GEO5_DAT.exists(), reason="sample_data が無い")
def test_npz_ref_load_sorts_by_distance():
    """GEO_1021 はファイル内の ch 順が距離順ではない: 読込で並べ替わる。"""
    ref = NpzShotDataRef(str(_GEO5_DAT))
    data = ref.load()
    assert np.all(np.diff(data.distance) >= 0)
    assert data.analysis_y.endswith("_sorted")
    assert list(ref.geometry.channels.x) == list(data.x_distance)
