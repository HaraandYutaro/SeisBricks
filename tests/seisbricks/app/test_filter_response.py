"""app/filter_response.py (prompt9.md タスク3, Qt 不要)."""

from __future__ import annotations

import numpy as np
import pytest

from src.seisbricks.app.filter_response import filter_response
from src.seisbricks.ui.palette.op_hints import hints_for

FS = 2000.0  # lowpass の既定 fstop=800Hz が Nyquist を超えないように
HIGHPASS_PARAMS = {"axis": "y", "fpass": 20, "fstop": 5, "gpass": 3, "gstop": 40}
LOWPASS_PARAMS = {"axis": "y", "fpass": 200, "fstop": 800, "gpass": 3, "gstop": 40}
BANDPASS_PARAMS = {
    "axis": "y",
    "fpass_low": 20.0,
    "fpass_high": 200.0,
    "fstop_low": 5.0,
    "fstop_high": 400.0,
    "gpass": 3,
    "gstop": 40,
}


def _gain_at(curve, freq: float) -> float:
    """Nearest sample's gain (worN is coarse; exact freq rarely lands on a bin)."""
    idx = np.argmin(np.abs(curve.freq - freq))
    return float(curve.gain[idx])


def test_highpass_gain_rises_from_fstop_to_fpass():
    curve = filter_response("core_bridge.highpass", HIGHPASS_PARAMS, FS)
    assert curve is not None
    at_fstop = _gain_at(curve, HIGHPASS_PARAMS["fstop"])
    at_fpass = _gain_at(curve, HIGHPASS_PARAMS["fpass"])
    assert at_fstop < at_fpass


def test_lowpass_gain_falls_from_fpass_to_fstop():
    curve = filter_response("core_bridge.lowpass", LOWPASS_PARAMS, FS)
    assert curve is not None
    at_fpass = _gain_at(curve, LOWPASS_PARAMS["fpass"])
    at_fstop = _gain_at(curve, LOWPASS_PARAMS["fstop"])
    assert at_fpass > at_fstop


def test_bandpass_is_a_trapezoid_maximal_inside_the_passband():
    curve = filter_response("core_bridge.bandpass", BANDPASS_PARAMS, FS)
    assert curve is not None
    passband_mid = (BANDPASS_PARAMS["fpass_low"] + BANDPASS_PARAMS["fpass_high"]) / 2
    inside = _gain_at(curve, passband_mid)
    below = _gain_at(curve, BANDPASS_PARAMS["fstop_low"] * 0.5)
    above = _gain_at(curve, BANDPASS_PARAMS["fstop_high"] * 1.5)
    assert inside > below
    assert inside > above
    assert inside == pytest.approx(max(curve.gain), rel=0.05)


@pytest.mark.parametrize(
    "op_id, params, edge",
    [
        ("core_bridge.highpass", HIGHPASS_PARAMS, "fpass"),
        ("core_bridge.lowpass", LOWPASS_PARAMS, "fpass"),
    ],
)
def test_gain_at_fpass_matches_the_double_pass_design_point(op_id, params, edge):
    """ゼロ位相 (filtfilt) は |H|^2 を波形に掛ける — fpass の gain は
    10**(-gpass/10) 近傍になる(|H| の -3dB ではなく、二重通過の -6dB 相当)。
    """
    curve = filter_response(op_id, params, FS)
    assert curve is not None
    expected = 10 ** (-params["gpass"] / 10)
    assert _gain_at(curve, params[edge]) == pytest.approx(expected, rel=0.15)


@pytest.mark.parametrize(
    "op_id, labels, n_markers",
    [
        ("core_bridge.highpass", HIGHPASS_PARAMS, 2),
        ("core_bridge.lowpass", LOWPASS_PARAMS, 2),
        ("core_bridge.bandpass", BANDPASS_PARAMS, 4),
    ],
)
def test_markers_match_op_hints_colors(op_id, labels, n_markers):
    curve = filter_response(op_id, labels, FS)
    assert curve is not None
    assert len(curve.markers) == n_markers
    colors = hints_for(op_id).colors
    for name, _freq in curve.markers:
        assert name in colors


@pytest.mark.parametrize(
    "op_id, params",
    [
        # fpass == fstop: 大小関係が崩れている
        ("core_bridge.highpass", {**HIGHPASS_PARAMS, "fpass": 5, "fstop": 5}),
        # fstop > fs/2
        ("core_bridge.lowpass", {**LOWPASS_PARAMS, "fstop": FS}),
        # 負値
        ("core_bridge.highpass", {**HIGHPASS_PARAMS, "fpass": -20}),
        # バンドパス: 大小関係が崩れている
        ("core_bridge.bandpass", {**BANDPASS_PARAMS, "fpass_low": 300.0}),
    ],
)
def test_invalid_input_returns_none_without_raising(op_id, params):
    assert filter_response(op_id, params, FS) is None


def test_unknown_op_returns_none():
    assert filter_response("core_bridge.gain_agc", {}, FS) is None
