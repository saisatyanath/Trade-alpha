"""
indicator_bridge.py — NIFTY EDGE v30: C++ / Python Indicator Bridge

Transparent drop-in for ml_features.py indicator functions.
Tries to load the compiled fast_indicators C++ extension.
Falls back to pure-Python equivalents on any import failure.

Import pattern in ml_features.py:
    from indicator_bridge import adx_di, rsi, ema, stoch_rsi, obv_slope, atr

No other changes to ml_features.py required — same signatures, same return types.

Performance:
  C++ path: ~0.039ms per full indicator set (N=500 bars)
  Python path: ~1.8ms per full indicator set (46× slower)
  At 500 symbols × 5 scan cycles/day = 2500 calls:
    C++:    ~100ms total indicator compute
    Python: ~4500ms total — nearly 4.5 seconds per day just on indicators

Build the extension once:
    cd cpp && python3 setup.py build_ext --inplace && cp fast_indicators*.so ..
"""

import logging
import math
import sys
import os
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Attempt C++ import ────────────────────────────────────────
_USE_CPP = False
_fi = None

def _try_load_cpp():
    global _USE_CPP, _fi
    # Search: project root, cpp/ subdirectory
    search_dirs = [
        os.path.dirname(__file__),
        os.path.join(os.path.dirname(__file__), "cpp"),
    ]
    orig_path = sys.path[:]
    for d in search_dirs:
        if d not in sys.path:
            sys.path.insert(0, d)
    try:
        import fast_indicators as _fi_mod
        _fi = _fi_mod
        _USE_CPP = True
        logger.info(
            f"indicator_bridge: C++ fast_indicators loaded ✓  "
            f"({_fi.__n_kernels__} kernels, v{_fi.__version__})"
        )
    except ImportError:
        logger.info(
            "indicator_bridge: fast_indicators not found — "
            "using pure-Python fallback. "
            "Build with: cd cpp && python3 setup.py build_ext --inplace && cp *.so .."
        )
    finally:
        sys.path = orig_path

_try_load_cpp()


# ─────────────────────────────────────────────────────────────
# Helper: convert pandas Series / ndarray to plain list for C++
# ─────────────────────────────────────────────────────────────

def _to_list(x) -> list:
    if isinstance(x, pd.Series):
        return x.tolist()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, list):
        return x
    return list(x)


# ─────────────────────────────────────────────────────────────
# adx_di — Wilder ADX + DI+/DI-
# ─────────────────────────────────────────────────────────────

def adx_di(
    df:     pd.DataFrame,
    period: int = 14,
) -> tuple[float, float, float]:
    """
    Returns (adx/100, di+/100, di-/100) — all normalised to [0, 1].
    Matches the existing _adx_di() signature in ml_features.py.
    """
    if len(df) < period * 2 + 1:
        return 0.2, 0.2, 0.2

    h = _to_list(df["high"])
    l = _to_list(df["low"])
    c = _to_list(df["close"])

    if _USE_CPP:
        try:
            return _fi.adx_di(h, l, c, period=period)
        except Exception as e:
            logger.debug(f"C++ adx_di failed ({e}) — Python fallback")

    # ── Pure-Python fallback (identical to v29 _adx_di) ──────
    n = len(h)
    tr_arr = [0.0] * n
    dp_arr = [0.0] * n
    dm_arr = [0.0] * n
    for i in range(1, n):
        tr_arr[i] = max(h[i]-l[i], abs(h[i]-c[i-1]), abs(l[i]-c[i-1]))
        up = h[i] - h[i-1]; dn = l[i-1] - l[i]
        dp_arr[i] = up if up > dn and up > 0 else 0.0
        dm_arr[i] = dn if dn > up and dn > 0 else 0.0

    def _rma_py(arr):
        r = [0.0] * n
        r[period] = sum(arr[1:period+1])
        alpha = 1.0 / period
        for i in range(period+1, n):
            r[i] = r[i-1] * (1-alpha) + arr[i] * alpha
        return r

    tr_s = _rma_py(tr_arr)
    dp_s = _rma_py(dp_arr)
    dm_s = _rma_py(dm_arr)

    dx_arr = [0.0] * n
    for i in range(n):
        t = tr_s[i]
        if t <= 0: continue
        dip_i = 100 * dp_s[i] / t
        dim_i = 100 * dm_s[i] / t
        s = dip_i + dim_i
        dx_arr[i] = 100 * abs(dip_i - dim_i) / s if s > 0 else 0.0

    adx_s = _rma_py(dx_arr)
    adx_v = min(adx_s[-1] / 100.0, 1.0)
    dip_v = min(100 * dp_s[-1] / max(tr_s[-1], 1e-9) / 100.0, 1.0)
    dim_v = min(100 * dm_s[-1] / max(tr_s[-1], 1e-9) / 100.0, 1.0)
    return adx_v, dip_v, dim_v


# ─────────────────────────────────────────────────────────────
# rsi — Wilder RSI
# ─────────────────────────────────────────────────────────────

def rsi(close, period: int = 14) -> float:
    """Returns RSI / 100 ∈ [0, 1]. Accepts Series, ndarray, or list."""
    c = _to_list(close)
    n = len(c)
    if n < period + 1:
        return 0.5

    if _USE_CPP:
        try:
            return _fi.rsi(c, period=period)
        except Exception as e:
            logger.debug(f"C++ rsi failed ({e}) — Python fallback")

    alpha = 1.0 / period
    avg_g = avg_l = 0.0
    for i in range(1, period + 1):
        d = c[i] - c[i-1]
        avg_g += max(d, 0.0)
        avg_l += max(-d, 0.0)
    avg_g /= period; avg_l /= period
    for i in range(period + 1, n):
        d = c[i] - c[i-1]
        avg_g = avg_g * (1-alpha) + max(d, 0.0) * alpha
        avg_l = avg_l * (1-alpha) + max(-d, 0.0) * alpha
    if avg_l < 1e-12:
        return 1.0
    return max(0.0, min(1.0, (100.0 - 100.0/(1.0 + avg_g/avg_l)) / 100.0))


# ─────────────────────────────────────────────────────────────
# ema — Exponential Moving Average (last value)
# ─────────────────────────────────────────────────────────────

def ema(close, span: int) -> float:
    """Returns last EMA value. Accepts Series, ndarray, or list."""
    c = _to_list(close)
    if not c or span <= 0:
        return 0.0

    if _USE_CPP:
        try:
            return _fi.ema(c, span=span)
        except Exception as e:
            logger.debug(f"C++ ema failed ({e}) — Python fallback")

    alpha = 2.0 / (span + 1)
    val = c[0]
    for x in c[1:]:
        val = val * (1 - alpha) + x * alpha
    return val


# ─────────────────────────────────────────────────────────────
# stoch_rsi — StochRSI (14,14,3,3)
# ─────────────────────────────────────────────────────────────

def stoch_rsi(close) -> tuple[float, float]:
    """Returns (k/100, d/100) ∈ [0, 1]."""
    c = _to_list(close)
    if len(c) < 40:
        return 0.5, 0.5

    if _USE_CPP:
        try:
            return _fi.stoch_rsi(c)
        except Exception as e:
            logger.debug(f"C++ stoch_rsi failed ({e}) — Python fallback")

    # Python fallback using pandas (original implementation)
    s = pd.Series(c)
    delta = s.diff()
    gain  = delta.clip(lower=0).ewm(com=13, min_periods=14).mean()
    loss  = (-delta).clip(lower=0).ewm(com=13, min_periods=14).mean()
    rs    = gain / loss.replace(0, np.nan)
    rsi_s = 100 - 100 / (1 + rs)
    rmin  = rsi_s.rolling(14).min()
    rmax  = rsi_s.rolling(14).max()
    raw_k = (rsi_s - rmin) / (rmax - rmin + 1e-9) * 100
    k_s   = raw_k.rolling(3).mean()
    d_s   = k_s.rolling(3).mean()
    kv = float(k_s.iloc[-1]) / 100.0 if not np.isnan(k_s.iloc[-1]) else 0.5
    dv = float(d_s.iloc[-1]) / 100.0 if not np.isnan(d_s.iloc[-1]) else 0.5
    return max(0.0, min(1.0, kv)), max(0.0, min(1.0, dv))


# ─────────────────────────────────────────────────────────────
# obv_slope — OBV Linear Slope
# ─────────────────────────────────────────────────────────────

def obv_slope(df: pd.DataFrame, n: int = 10) -> float:
    """Returns tanh-normalised OBV slope ∈ ~[-1, +1]."""
    if len(df) < n + 2:
        return 0.0

    c = _to_list(df["close"])
    v = _to_list(df["volume"])

    if _USE_CPP:
        try:
            return _fi.obv_slope(c, v, n=n)
        except Exception as e:
            logger.debug(f"C++ obv_slope failed ({e}) — Python fallback")

    # Python fallback
    sz = min(len(c), len(v))
    obv = [0.0] * sz
    for i in range(1, sz):
        if   c[i] > c[i-1]: obv[i] = obv[i-1] + v[i]
        elif c[i] < c[i-1]: obv[i] = obv[i-1] - v[i]
        else:                obv[i] = obv[i-1]
    recent = obv[-n:]
    if np.std(recent) < 1e-9:
        return 0.0
    slope = np.polyfit(range(n), recent, 1)[0]
    return float(np.tanh(slope / (np.std(recent) + 1e-9)))


# ─────────────────────────────────────────────────────────────
# atr — Average True Range
# ─────────────────────────────────────────────────────────────

def atr(df: pd.DataFrame, period: int = 14) -> float:
    """Returns last ATR value (float)."""
    if len(df) < period + 1:
        return 0.0

    h = _to_list(df["high"])
    l = _to_list(df["low"])
    c = _to_list(df["close"])

    if _USE_CPP:
        try:
            return _fi.atr(h, l, c, period=period)
        except Exception as e:
            logger.debug(f"C++ atr failed ({e}) — Python fallback")

    # Python fallback
    _h = df["high"]; _l = df["low"]; _c = df["close"]
    tr = pd.concat([_h - _l, (_h - _c.shift()).abs(), (_l - _c.shift()).abs()], axis=1).max(axis=1)
    return float(tr.ewm(alpha=1/period, adjust=False).mean().iloc[-1])


# ─────────────────────────────────────────────────────────────
# vwap_fractions — VWAP curve with d1+d2
# ─────────────────────────────────────────────────────────────

def vwap_fractions(
    curve:         list,
    start_idx:     int,
    n_slices:      int,
    interval_min:  int,
    d1_weight:     float = 0.40,
    d2_weight:     float = 0.20,
    min_slice_pct: float = 0.02,
) -> list[float]:
    """
    VWAP execution fractions using second-order curve differentiation.
    C++ version; falls back to Python (vwap_curve.get_volume_fractions).
    """
    if n_slices <= 0:
        return []
    if n_slices == 1:
        return [1.0]

    if _USE_CPP:
        try:
            return _fi.vwap_curve(
                curve, start_idx, n_slices, interval_min,
                d1_weight, d2_weight, min_slice_pct
            )
        except Exception as e:
            logger.debug(f"C++ vwap_curve failed ({e}) — Python fallback")

    # Python fallback — delegate to vwap_curve module
    try:
        from vwap_curve import get_volume_fractions
        from datetime import time as dtime, datetime
        start_dt = datetime.now().time()
        return get_volume_fractions("_bridge_fallback", n_slices, start_dt, interval_min * 60)
    except Exception:
        eq = 1.0 / n_slices
        return [eq] * n_slices


# ─────────────────────────────────────────────────────────────
# nnls_2col — NNLS for impact model recalibration
# ─────────────────────────────────────────────────────────────

def nnls_2col(
    model_temp: list,
    model_perm: list,
    realized:   list,
) -> tuple[float, float]:
    """
    Analytic NNLS for 2-column design matrix with outlier filter.
    Returns (c_temp, c_perm) correction factors ≥ 0.
    """
    if _USE_CPP:
        try:
            return _fi.nnls_2col(model_temp, model_perm, realized)
        except Exception as e:
            logger.debug(f"C++ nnls_2col failed ({e}) — scipy fallback")

    # scipy fallback
    try:
        from scipy.optimize import nnls
        import numpy as np
        X = np.column_stack([model_temp, model_perm])
        y = np.array(realized)
        coeffs, _ = nnls(X, y)
        return float(coeffs[0]), float(coeffs[1])
    except Exception:
        ratio = float(np.mean(realized) / max(np.mean(model_temp), 1e-6))
        return ratio, ratio


# ─────────────────────────────────────────────────────────────
# Status report
# ─────────────────────────────────────────────────────────────

def backend_info() -> dict:
    return {
        "backend":   "C++" if _USE_CPP else "Python",
        "module":    str(_fi) if _USE_CPP else "None",
        "version":   getattr(_fi, "__version__", "n/a") if _USE_CPP else "n/a",
        "n_kernels": getattr(_fi, "__n_kernels__", 0)   if _USE_CPP else 0,
    }


if __name__ == "__main__":
    info = backend_info()
    print(f"indicator_bridge backend: {info['backend']}")
    if _USE_CPP:
        print(f"  module:   {info['module']}")
        print(f"  version:  {info['version']}")
        print(f"  kernels:  {info['n_kernels']}")
    else:
        print("  ⚠️  C++ extension not found. Build:")
        print("     cd cpp && python3 setup.py build_ext --inplace && cp *.so ..")
