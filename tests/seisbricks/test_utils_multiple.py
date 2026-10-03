"""Contract of ``src.utils.utils.multiple`` (the gain multiply).

``multiple`` is the one function the application still calls out of
``src/utils/utils.py`` (``mixins/single/trace_editor.py`` and
``plotting/wrapper.py``). It scales a waveform array by a gain array in place.
The point of the function is that integer waveforms must *saturate* instead of
wrapping around, so the tests below pin the dtype rules and the clipping
behaviour: they were written against the implementation that shipped before
the 2026-10-02 rewrite and must keep passing after it.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.utils import utils


def test_scales_in_place_and_returns_none():
    a = np.array([1.0, 2.0, 3.0])
    assert utils.multiple(a, np.array([2.0, 2.0, 2.0])) is None
    assert a.tolist() == [2.0, 4.0, 6.0]


def test_integer_waveform_times_float_gain_stays_integer():
    a = np.array([100, -100, 300], dtype=np.int16)
    utils.multiple(a, np.array([2.5, 2.5, 200.0]))
    assert a.dtype == np.int16
    # 300 * 200 = 60000 does not fit in int16 and saturates at the maximum.
    assert a.tolist() == [250, -250, 32767]


@pytest.mark.parametrize(
    ("values", "dtype", "gain", "gain_dtype", "expected"),
    [
        ([30000, -30000], np.int16, [2.0, 2.0], np.float64, [32767, -32768]),
        ([200, 3], np.uint8, [2, 4], np.uint8, [255, 12]),
        ([100, -100], np.int8, [2, 2], np.int8, [127, -128]),
        ([70000, -2], np.int32, [70000, 3], np.int32, [2147483647, -6]),
    ],
)
def test_integer_results_saturate_at_the_dtype_limits(
    values, dtype, gain, gain_dtype, expected
):
    a = np.array(values, dtype=dtype)
    utils.multiple(a, np.array(gain, dtype=gain_dtype))
    assert a.dtype == dtype
    assert a.tolist() == expected


def test_int64_input_is_not_promoted_further():
    a = np.array([2, 3], dtype=np.int64)
    utils.multiple(a, np.array([4, 5], dtype=np.int32))
    assert a.dtype == np.int64
    assert a.tolist() == [8, 15]


def test_float32_input_multiplies_at_float64_then_narrows():
    a = np.array([1.5, 2.5], dtype=np.float32)
    utils.multiple(a, np.array([1 / 3, 1 / 3]))
    assert a.dtype == np.float32
    assert a.tolist() == [np.float32(0.5), np.float32(2.5 / 3)]


def test_float64_input_keeps_the_widened_float32_gain():
    a = np.array([1.5, 2.5])
    utils.multiple(a, np.array([1 / 3, 1 / 3], dtype=np.float32))
    assert a.dtype == np.float64
    assert a.tolist() == [1.5 * np.float32(1 / 3), 2.5 * np.float32(1 / 3)]


def test_float_input_times_integer_gain():
    a = np.array([1.5, 2.5], dtype=np.float32)
    utils.multiple(a, np.array([2, 3], dtype=np.int32))
    assert a.dtype == np.float32
    assert a.tolist() == [3.0, 7.5]


def test_gain_broadcasts_over_rows():
    a = np.array([[1, 2], [3, 4]], dtype=np.int16)
    utils.multiple(a, np.array([[10.0], [100.0]]))
    assert a.tolist() == [[10, 20], [300, 400]]


def test_out_leaves_the_input_untouched():
    a = np.array([100, 200], dtype=np.int16)
    out = np.zeros(2, dtype=np.float32)
    utils.multiple(a, np.array([2.5, 2.5]), out=out)
    assert out.dtype == np.float32
    assert out.tolist() == [250.0, 500.0]
    assert a.tolist() == [100, 200]


def test_out_of_a_narrower_integer_dtype_saturates():
    a = np.array([100, 200], dtype=np.int16)
    out = np.zeros(2, dtype=np.int8)
    utils.multiple(a, np.array([2.5, 2.5]), out=out)
    assert out.tolist() == [127, 127]


def test_infinite_gain_saturates_and_nan_casts_to_zero():
    # Clipping happens before the cast, so +inf lands on the dtype maximum.
    # NaN survives the clip and casts to 0. NumPy would warn about the invalid
    # cast, but importing this module installs a process-wide
    # ``warnings.filterwarnings("ignore")``, so nothing is reported -- see N-11
    # in the distribution design report.
    a = np.array([1, 2], dtype=np.int16)
    with np.errstate(invalid="ignore"):
        utils.multiple(a, np.array([np.nan, np.inf]))
    assert a.tolist() == [0, 32767]
