"""Array helper shared by the trace editor and the plotting wrapper.

Historically this module also held one-off analysis and plotting helpers.
Those were unreachable from the application and moved to
``legacy_utils.py`` of the private shared tools (``_shared/common_tools``); a few that merely re-implemented NumPy/SciPy
primitives were dropped. See the distribution design report (§13.1).
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np

# Kept as-is: importing this module has always set these globals, and the
# plotting layer relies on the "fast" style being active.
warnings.filterwarnings("ignore")
plt.style.use("fast")


def multiple(a: np.ndarray, b: np.ndarray, *, out=None) -> None:
    """Multiply ``a`` by ``b``, saturating instead of wrapping around.

    Waveform samples are often stored as integers while gains are floats, so a
    plain ``a *= b`` would either refuse the cast or silently wrap on overflow.
    The product is therefore computed in a dtype wide enough to hold it and
    only then stored back, clamped to the destination's range when the
    destination is integral.

    Args:
        a: Array to scale. Updated in place unless ``out`` is given.
        b: Gain, broadcastable against ``a``.
        out: Destination, shaped like ``a``. Defaults to ``a`` itself.

    Returns:
        None. The result is written to ``out``, or to ``a`` when ``out`` is None.
    """
    dest = a if out is None else out
    product = np.multiply(a, b, dtype=_product_dtype(a.dtype, b.dtype))
    if product.dtype != dest.dtype:
        if dest.dtype.kind in "iu":
            bounds = np.iinfo(dest.dtype)
            np.clip(product, bounds.min, bounds.max, out=product)
        product = product.astype(dest.dtype)
    np.copyto(dest, product)


def _product_dtype(a_dtype: np.dtype, b_dtype: np.dtype) -> np.dtype:
    """Width to multiply in, so the multiplication itself cannot overflow."""
    if a_dtype.kind in "iu":
        if b_dtype.kind == "f":
            return np.dtype(np.float64)
        if b_dtype.kind in "iu" and a_dtype.itemsize < 8:
            return np.dtype(np.int64)
    return np.result_type(a_dtype, b_dtype)
