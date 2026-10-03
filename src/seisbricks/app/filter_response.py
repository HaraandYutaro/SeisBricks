"""Amplitude-response curve for the three filter ops (prompt9.md タスク3).

Qt-free on purpose (``ui/palette/filter_response_view.py`` is the Qt half).
Mirrors ``src/mixins/single/filter.py``'s ``_get_params_for_filter`` ->
``buttord`` -> ``butter`` -> ``freqz``/``sosfreqz`` chain exactly, using the
same ``wp = fpass / (fs/2)`` normalization, so the curve's corner
frequencies line up with what ``Filter.highpass``/``lowpass``/``bandpass``
actually do to the waveform.

``highpass``/``lowpass``/``bandpass`` all apply their filter with
``filtfilt``/``sosfiltfilt`` (forward-backward, zero-phase), which is
equivalent to running the single-pass filter ``H(f)`` twice with the phase
cancelling out — so the amplitude the waveform actually experiences is
``|H(f)|**2``, not ``|H(f)|``. That is why ``gain`` below is squared: at
``fpass`` (the point ``buttord`` places ``gpass`` dB of loss for `H`),
``gain`` lands at ``10**(-gpass/10)`` — a *further* -3dB below where a
naive |H| plot would show the corner, i.e. the -6dB point of the
double-pass system rather than the -3dB point of a single pass.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

# op_hints の highpass/lowpass/bandpass 既定値 (fstop 最大 800Hz) の
# Nyquist を余裕を持って超える値。列の fs が分からないときだけ使う。
DEFAULT_FS = 4000.0


@dataclass(frozen=True)
class ResponseCurve:
    freq: np.ndarray  # Hz
    gain: np.ndarray  # |H|^2 (線形)。log 軸で描く
    markers: tuple[tuple[str, float], ...]  # (field_name, コーナー周波数[Hz])
    fs: float
    used_default_fs: bool = False


def filter_response(
    op_id: str,
    params: dict,
    fs: float,
    *,
    worN: int = 2048,
    used_default_fs: bool = False,
) -> ResponseCurve | None:
    """The op's amplitude-response curve, or ``None`` when it can't be drawn.

    Never raises: an inverted fpass/fstop, a corner past ``fs/2``, a
    non-positive frequency, or anything ``buttord``/``butter`` itself
    rejects all come back as ``None`` so the caller can simply skip
    drawing rather than crash mid-keystroke.
    """
    try:
        if op_id == "core_bridge.highpass":
            return _single_band_response(
                params, fs, worN, used_default_fs, btype="high"
            )
        if op_id == "core_bridge.lowpass":
            return _single_band_response(
                params, fs, worN, used_default_fs, btype="low"
            )
        if op_id == "core_bridge.bandpass":
            return _bandpass_response(params, fs, worN, used_default_fs)
    except Exception:  # noqa: BLE001 - any scipy failure means "don't draw"
        return None
    return None


def _single_band_response(
    params: dict, fs: float, worN: int, used_default_fs: bool, *, btype: str
) -> ResponseCurve | None:
    fpass = float(params["fpass"])
    fstop = float(params["fstop"])
    gpass = float(params.get("gpass", 3))
    gstop = float(params.get("gstop", 40))
    nyquist = fs / 2
    if fpass <= 0 or fstop <= 0 or fpass >= nyquist or fstop >= nyquist:
        return None
    if btype == "high" and not (fpass > fstop):
        return None
    if btype == "low" and not (fpass < fstop):
        return None

    order, wn = signal.buttord(fpass / nyquist, fstop / nyquist, gpass, gstop)
    b, a = signal.butter(order, wn, btype)
    freq, response = signal.freqz(b, a, worN=worN, fs=fs)
    gain = np.abs(response) ** 2
    markers = (("fpass", fpass), ("fstop", fstop))
    return ResponseCurve(
        freq=freq, gain=gain, markers=markers, fs=fs, used_default_fs=used_default_fs
    )


def _bandpass_response(
    params: dict, fs: float, worN: int, used_default_fs: bool
) -> ResponseCurve | None:
    fpass_low = float(params["fpass_low"])
    fpass_high = float(params["fpass_high"])
    fstop_low = float(params["fstop_low"])
    fstop_high = float(params["fstop_high"])
    gpass = float(params.get("gpass", 3))
    gstop = float(params.get("gstop", 40))
    nyquist = fs / 2

    corners = (fstop_low, fpass_low, fpass_high, fstop_high)
    if any(f <= 0 or f >= nyquist for f in corners):
        return None
    if not (fstop_low < fpass_low < fpass_high < fstop_high):
        return None

    wp = np.array([fpass_low, fpass_high]) / nyquist
    ws = np.array([fstop_low, fstop_high]) / nyquist
    order, wn = signal.buttord(wp, ws, gpass, gstop)
    sos = signal.butter(order, wn, btype="band", output="sos")
    freq, response = signal.sosfreqz(sos, worN=worN, fs=fs)
    gain = np.abs(response) ** 2
    markers = (
        ("fstop_high", fstop_high),
        ("fpass_high", fpass_high),
        ("fpass_low", fpass_low),
        ("fstop_low", fstop_low),
    )
    return ResponseCurve(
        freq=freq, gain=gain, markers=markers, fs=fs, used_default_fs=used_default_fs
    )
