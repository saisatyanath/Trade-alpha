"""
ml_features.py — NIFTY EDGE v33: Feature Engineering Pipeline

Produces a fixed-width, normalisation-ready feature vector from
a raw OHLCV DataFrame. Used identically at training time and
inference time so there is zero train/serve skew.

Feature groups (54 total):
  [A] Price ratios          — scale-invariant return/position features
  [B] Momentum              — RSI, StochRSI, ROC, Williams %R
  [C] Trend                 — EMA structure, ADX/DI, MACD
  [D] Volatility            — ATR percentile, BB width, realised vol
  [E] Volume                — OBV slope, vol ratio, MFI
  [F] Market microstructure — candle body/shadow ratios, gap
  [G] Cross-timeframe       — 15min vs 5min regime alignment flag
  [H] Calendar              — day-of-week, hour, month (sin/cos encoded)

All features are:
  - computed from the last N bars of a DataFrame
  - returned as a dict (training) or np.ndarray (inference)
  - NaN-safe: missing values filled with 0 (neutral) or column mean

Target variable (for training):
  5-day forward log return (continuous regression, not classification)
  target = log(close[t+5] / close[t])

IMPORTANT: feature names must remain stable across versions.
  If you add features, append to the end of FEATURE_NAMES only.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
GUARDRAIL v33 — NO END-TO-END POLICY LEARNING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

The ML pipeline in this system follows a FIXED, NON-LEARNED ARCHITECTURE:

  market data → ML features → ML prediction (return forecast)
                                     ↓
                              rules / filters          ← human-defined
                                     ↓
                              MVO portfolio optimizer  ← mathematical
                                     ↓
                              execution engine         ← rule-based

This is NOT reinforcement learning.  The following are PROHIBITED:

  ✗  No action space — the model predicts returns, not actions (buy/sell/size)
  ✗  No reward signal — model is trained on forward log-returns, not P&L/Sharpe
  ✗  No policy gradient — no backprop through execution or portfolio decisions
  ✗  No Q-values / V-functions / advantage estimates in any feature or target
  ✗  No self-play or environment simulation to generate training labels
  ✗  No execution outcome (fill quality, slippage, realized P&L) as a feature

Permitted ML inputs (OHLCV-derived only):
  ✓  Price ratios, momentum indicators, trend signals, volatility measures
  ✓  Volume indicators (OBV slope, MFI, vol ratio)
  ✓  Candle structure features (body/shadow ratios, gap — daily bar only)
  ✓  HMM regime probabilities (bull/bear/range from price/vol data)
  ✓  Calendar features (day-of-week, hour, month — encoded as sin/cos)

Forbidden ML inputs:
  ✗  Order book imbalance or any LOB-derived feature (microstructure alpha)
  ✗  Execution slippage or fill quality (market impact feedback)
  ✗  Own-trade price disturbance (circular signal contamination)
  ✗  Post-trade realized P&L as a training label or reward

The feature check at the start of extract_features() enforces a subset of
these constraints at runtime.  The full set is a design contract.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── v30: C++ indicator kernels via bridge ─────────────────────
# Falls back to pure-Python automatically if .so not present.
try:
    from indicator_bridge import (
        adx_di   as _cpp_adx_di,
        rsi      as _cpp_rsi,
        ema      as _cpp_ema,
        stoch_rsi as _cpp_stoch_rsi,
        obv_slope as _cpp_obv_slope,
        atr       as _cpp_atr,
        backend_info as _cpp_backend_info,
    )
    _BRIDGE_OK = True
    _binfo = _cpp_backend_info()
    logger.info(f"ml_features: using {_binfo['backend']} indicator backend ({_binfo['n_kernels']} kernels)")
except ImportError:
    _BRIDGE_OK = False
    logger.info("ml_features: indicator_bridge not found — using built-in Python implementations")

# ── Canonical feature order ────────────────────────────────────────────────
# DO NOT reorder — model weights are tied to these positions.
FEATURE_NAMES = [
    # [A] Price ratios (8)
    "ret_1",        # 1-bar log return
    "ret_3",        # 3-bar log return
    "ret_5",        # 5-bar log return
    "ret_10",       # 10-bar log return
    "ret_20",       # 20-bar log return
    "dist_ema20",   # (close - EMA20) / close
    "dist_ema50",   # (close - EMA50) / close
    "dist_ema9",    # (close - EMA9) / close

    # [B] Momentum (8)
    "rsi_14",       # RSI(14) / 100
    "rsi_7",        # RSI(7) / 100  — faster oscillator
    "stoch_k",      # StochRSI %K / 100
    "stoch_d",      # StochRSI %D / 100
    "roc_5",        # Rate of Change 5 bars
    "roc_10",       # Rate of Change 10 bars
    "willr_14",     # Williams %R (-100..0) → normalised 0..1
    "cci_20",       # CCI(20) clamped / 200

    # [C] Trend (8)
    "macd_norm",    # MACD / close  (scale-invariant)
    "macd_hist_norm", # MACD histogram / close
    "ema_cross_norm", # (EMA9 - EMA21) / close
    "adx",          # ADX / 100
    "di_pos",       # DI+ / 100
    "di_neg",       # DI- / 100
    "above_ema50",  # 1/0 flag
    "above_ema200", # 1/0 flag (200-day EMA — strong trend context)

    # [D] Volatility (7)
    "atr_pct",      # ATR / close
    "atr_rank",     # ATR percentile rank in 60-bar window (0..1)
    "bb_width",     # (upper - lower) / middle
    "pct_b",        # Bollinger %B (0..1)
    "realvol_5",    # realised vol: std of 5-bar returns
    "realvol_20",   # realised vol: std of 20-bar returns
    "vol_of_vol",   # std of rolling 5-bar realised vol (vol clustering)

    # [E] Volume (6)
    "vol_ratio_5",  # current vol / 5-bar avg vol
    "vol_ratio_20", # current vol / 20-bar avg vol
    "obv_slope",    # OBV linear slope over 10 bars (normalised)
    "mfi_14",       # Money Flow Index / 100
    "vol_price_corr", # correlation of vol and |returns| over 20 bars
    "up_vol_ratio", # vol on up bars / total vol in last 10 bars

    # [F] Microstructure (8)
    "body_ratio",   # |close-open| / (high-low+ε)
    "upper_wick",   # (high - max(open,close)) / (high-low+ε)
    "lower_wick",   # (min(open,close) - low) / (high-low+ε)
    "gap_open",     # (open - prev_close) / prev_close
    "is_bull_candle", # 1 if close > open
    "high_low_pct", # (high - low) / close
    "close_position", # (close - low) / (high - low + ε)
    "consecutive_bull", # count of consecutive bullish candles (capped at 5)

    # [G] Regime flags (5)
    "regime_bull",  # 1 if current regime is bull
    "regime_bear",  # 1 if current regime is bear
    "regime_range", # 1 if current regime is range
    "hmm_bull_prob", # HMM P(bull)
    "hmm_bear_prob", # HMM P(bear)

    # [H] Calendar (4)
    "dow_sin",      # day-of-week sin encoding
    "dow_cos",      # day-of-week cos encoding
    "hour_sin",     # hour sin encoding (0 at open, π at midday)
    "month_sin",    # month sin encoding
]

N_FEATURES = len(FEATURE_NAMES)   # 54


# ─────────────────────────────────────────────────────────────
# Helper: safe last value
# ─────────────────────────────────────────────────────────────

def _last(series: pd.Series, default: float = 0.0) -> float:
    try:
        v = series.iloc[-1]
        return float(v) if not (np.isnan(v) or np.isinf(v)) else default
    except Exception:
        return default


# ─────────────────────────────────────────────────────────────
# Individual Feature Computers
# ─────────────────────────────────────────────────────────────

def _log_returns(close: pd.Series, n: int) -> float:
    if len(close) < n + 1:
        return 0.0
    try:
        return float(np.log(close.iloc[-1] / close.iloc[-(n + 1)]))
    except Exception:
        return 0.0


def _rsi(close: pd.Series, period: int = 14) -> float:
    if _BRIDGE_OK:
        try:
            return _cpp_rsi(close, period=period)
        except Exception:
            pass
    if len(close) < period + 1:
        return 0.5
    delta = close.diff()
    gain  = delta.clip(lower=0).ewm(com=period - 1, min_periods=period).mean()
    loss  = (-delta).clip(lower=0).ewm(com=period - 1, min_periods=period).mean()
    rs    = gain / loss.replace(0, np.nan)
    rsi   = 100 - 100 / (1 + rs)
    return _last(rsi / 100, 0.5)


def _stoch_rsi(close: pd.Series) -> tuple[float, float]:
    """Returns (k/100, d/100)."""
    if _BRIDGE_OK:
        try:
            return _cpp_stoch_rsi(close)
        except Exception:
            pass
    if len(close) < 40:
        return 0.5, 0.5
    delta  = close.diff()
    gain   = delta.clip(lower=0).ewm(com=13, min_periods=14).mean()
    loss   = (-delta).clip(lower=0).ewm(com=13, min_periods=14).mean()
    rs     = gain / loss.replace(0, np.nan)
    rsi    = 100 - 100 / (1 + rs)
    rmin   = rsi.rolling(14).min()
    rmax   = rsi.rolling(14).max()
    raw_k  = (rsi - rmin) / (rmax - rmin + 1e-9) * 100
    k      = raw_k.rolling(3).mean()
    d      = k.rolling(3).mean()
    return _last(k / 100, 0.5), _last(d / 100, 0.5)


def _ema(close: pd.Series, span: int) -> float:
    if _BRIDGE_OK:
        try:
            return _cpp_ema(close, span=span)
        except Exception:
            pass
    if len(close) < span:
        return _last(close)
    return _last(close.ewm(span=span, adjust=False).mean())


def _macd(close: pd.Series) -> tuple[float, float]:
    if len(close) < 35:
        return 0.0, 0.0
    fast  = close.ewm(span=12, adjust=False).mean()
    slow  = close.ewm(span=26, adjust=False).mean()
    line  = fast - slow
    sig   = line.ewm(span=9, adjust=False).mean()
    hist  = line - sig
    ltp   = _last(close, 1)
    return _last(line / ltp, 0.0), _last(hist / ltp, 0.0)


def _adx_di(df: pd.DataFrame, period: int = 14) -> tuple[float, float, float]:
    """Returns (adx/100, di+/100, di-/100). Uses C++ kernel when available."""
    if _BRIDGE_OK:
        try:
            return _cpp_adx_di(df, period=period)
        except Exception:
            pass
    # ── Pure-Python fallback ──────────────────────────────────
    if len(df) < period * 2 + 1:
        return 0.2, 0.2, 0.2
    try:
        h = df["high"].values.astype(float)
        l = df["low"].values.astype(float)
        c = df["close"].values.astype(float)
        n = len(h)
        tr = np.zeros(n); dp = np.zeros(n); dm = np.zeros(n)
        for i in range(1, n):
            tr[i] = max(h[i] - l[i], abs(h[i] - c[i-1]), abs(l[i] - c[i-1]))
            up = h[i] - h[i-1]; dn = l[i-1] - l[i]
            dp[i] = up if up > dn and up > 0 else 0.0
            dm[i] = dn if dn > up and dn > 0 else 0.0
        def rma(a):
            r = np.zeros(n)
            r[period] = a[1:period+1].sum()
            for i in range(period+1, n):
                r[i] = r[i-1] - r[i-1]/period + a[i]
            return r
        tr_s = rma(tr); dp_s = rma(dp); dm_s = rma(dm)
        with np.errstate(divide='ignore', invalid='ignore'):
            dip = np.where(tr_s > 0, 100 * dp_s / tr_s, 0.0)
            dim = np.where(tr_s > 0, 100 * dm_s / tr_s, 0.0)
            dx  = np.where((dip + dim) > 0, 100 * np.abs(dip - dim) / (dip + dim), 0.0)
        adx = rma(dx)
        return (
            min(float(adx[-1]) / 100, 1.0),
            min(float(dip[-1]) / 100, 1.0),
            min(float(dim[-1]) / 100, 1.0),
        )
    except Exception:
        return 0.2, 0.2, 0.2


def _atr(df: pd.DataFrame, period: int = 14) -> float:
    if _BRIDGE_OK:
        try:
            return _cpp_atr(df, period=period)
        except Exception:
            pass
    if len(df) < period + 1:
        return 0.0
    h = df["high"]; l = df["low"]; c = df["close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return _last(tr.ewm(alpha=1/period, adjust=False).mean(), 0.0)


def _bb(close: pd.Series, period: int = 20) -> tuple[float, float, float]:
    """Returns (bb_width, pct_b, realvol_20)."""
    if len(close) < period:
        return 0.0, 0.5, 0.0
    mid  = close.rolling(period).mean()
    std  = close.rolling(period).std(ddof=1)
    upper = mid + 2 * std
    lower = mid - 2 * std
    m  = _last(mid, _last(close))
    u  = _last(upper, m)
    lo = _last(lower, m)
    ltp = _last(close, 1)
    width = (u - lo) / (m + 1e-9)
    pct_b = (ltp - lo) / (u - lo + 1e-9)
    rv20  = _last(close.pct_change().rolling(period).std() * np.sqrt(252), 0.0)
    return width, float(np.clip(pct_b, 0, 1)), rv20


def _williams_r(df: pd.DataFrame, period: int = 14) -> float:
    if len(df) < period:
        return 0.5
    h  = df["high"].rolling(period).max()
    l  = df["low"].rolling(period).min()
    c  = df["close"]
    wr = (h - c) / (h - l + 1e-9) * (-100)
    return float(np.clip(_last(wr, -50) / -100, 0, 1))   # 0=oversold, 1=overbought


def _cci(df: pd.DataFrame, period: int = 20) -> float:
    if len(df) < period:
        return 0.0
    tp  = (df["high"] + df["low"] + df["close"]) / 3
    sma = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    cci = (tp - sma) / (0.015 * mad + 1e-9)
    return float(np.clip(_last(cci, 0) / 200, -1, 1))


def _mfi(df: pd.DataFrame, period: int = 14) -> float:
    if len(df) < period + 1:
        return 0.5
    tp  = (df["high"] + df["low"] + df["close"]) / 3
    mf  = tp * df["volume"]
    pos = mf.where(tp > tp.shift(), 0.0).rolling(period).sum()
    neg = mf.where(tp < tp.shift(), 0.0).rolling(period).sum()
    mfr = pos / (neg + 1e-9)
    mfi = 100 - 100 / (1 + mfr)
    return _last(mfi / 100, 0.5)


def _obv_slope(df: pd.DataFrame, n: int = 10) -> float:
    if _BRIDGE_OK:
        try:
            return _cpp_obv_slope(df, n=n)
        except Exception:
            pass
    if len(df) < n + 2:
        return 0.0
    c  = df["close"].values.astype(float)
    v  = df["volume"].values.astype(float)
    obv = np.zeros(len(c))
    for i in range(1, len(c)):
        obv[i] = obv[i-1] + (v[i] if c[i] > c[i-1] else -v[i] if c[i] < c[i-1] else 0)
    recent = obv[-n:]
    if np.std(recent) < 1e-9:
        return 0.0
    slope = np.polyfit(range(n), recent, 1)[0]
    return float(np.tanh(slope / (np.std(recent) + 1e-9)))


def _microstructure(df: pd.DataFrame) -> dict:
    if len(df) < 2:
        return dict(body_ratio=0.5, upper_wick=0.25, lower_wick=0.25,
                    gap_open=0.0, is_bull=1.0, hl_pct=0.02,
                    close_pos=0.5, consec_bull=0.0)
    row  = df.iloc[-1]
    prev = df.iloc[-2]
    rng  = row["high"] - row["low"] + 1e-9
    body = abs(row["close"] - row["open"])
    upper_wick = (row["high"] - max(row["open"], row["close"])) / rng
    lower_wick = (min(row["open"], row["close"]) - row["low"]) / rng
    body_ratio = body / rng
    gap_open   = (row["open"] - prev["close"]) / (prev["close"] + 1e-9)
    is_bull    = 1.0 if row["close"] > row["open"] else 0.0
    hl_pct     = rng / (row["close"] + 1e-9)
    close_pos  = (row["close"] - row["low"]) / rng

    # Count consecutive bullish candles (capped at 5)
    tail = df.tail(6)
    count = 0
    for _, r in tail.iloc[::-1].iterrows():
        if r["close"] > r["open"]:
            count += 1
        else:
            break
    return dict(
        body_ratio=float(np.clip(body_ratio, 0, 1)),
        upper_wick=float(np.clip(upper_wick, 0, 1)),
        lower_wick=float(np.clip(lower_wick, 0, 1)),
        gap_open=float(np.clip(gap_open, -0.1, 0.1)),
        is_bull=is_bull,
        hl_pct=float(np.clip(hl_pct, 0, 0.2)),
        close_pos=float(np.clip(close_pos, 0, 1)),
        consec_bull=float(min(count, 5) / 5),
    )


# ─────────────────────────────────────────────────────────────
# Main Feature Extractor
# ─────────────────────────────────────────────────────────────

def extract_features(
    df:          pd.DataFrame,
    regime:      str = "range",
    hmm_probs:   Optional[dict] = None,
    timestamp:   Optional[pd.Timestamp] = None,
) -> np.ndarray:
    """
    Extract all features for the LAST row in `df`.

    Args:
        df         : OHLCV DataFrame, at least 60 bars, sorted ascending
        regime     : "bull" | "bear" | "range"
        hmm_probs  : {"bull": p, "bear": p, "range": p} from HMM detector
        timestamp  : override timestamp (uses df.iloc[-1]["date"] if None)

    Returns:
        np.ndarray of shape (N_FEATURES,)  — NaN-free, all finite floats
    """
    # ── v20: Data leakage guard (Issue #7 fix) ──────────────────────────
    # ALL features must be computed from df.iloc[:-0] (the LAST closed bar).
    # extract_features() is called with df up to and including bar i (df.iloc[:i+1])
    # from build_training_dataset, so the last row IS the current bar.
    # Forward returns are labelled separately with shift(-h) on the FULL df,
    # ensuring no look-ahead: features at bar i cannot see close at bar i+h.
    #
    # Runtime check: if df has a "future" column, refuse to compute features.
    _forbidden_cols = {"fwd_5", "fwd_10", "fwd_20", "forward_return", "label"}
    _leaked = _forbidden_cols.intersection(df.columns)
    if _leaked:
        import warnings
        warnings.warn(
            f"extract_features: detected potential leakage columns {_leaked}. "
            "Drop forward-return columns BEFORE calling extract_features().",
            RuntimeWarning, stacklevel=2,
        )
        return np.zeros(N_FEATURES, dtype=np.float32)

    # ── v33 Guardrail 1: No execution data as ML features ───────────────
    # Policy learning firewall: execution outcomes must never be features.
    # If any caller injects fill/slippage/impact data into the DataFrame,
    # refuse immediately rather than silently producing a contaminated vector.
    _execution_cols = {
        "slippage", "fill_price", "realized_impact", "impact_bps",
        "execution_cost", "fill_quality", "own_trade", "market_impact",
        "book_imbalance", "lob_pressure", "depth_signal",
    }
    _exec_found = _execution_cols.intersection(df.columns)
    if _exec_found:
        import warnings
        warnings.warn(
            f"extract_features [v33 GUARDRAIL]: execution/LOB columns detected "
            f"{_exec_found}. These violate the no-policy-learning and no-microstructure "
            "alpha constraints.  Features NOT computed — returning zero vector.",
            RuntimeWarning, stacklevel=2,
        )
        return np.zeros(N_FEATURES, dtype=np.float32)

    if df is None or len(df) < 5:
        return np.zeros(N_FEATURES, dtype=np.float32)

    close = df["close"]
    ltp   = _last(close, 1.0)
    if ltp <= 0:
        return np.zeros(N_FEATURES, dtype=np.float32)

    # [A] Price ratios
    ema9_val  = _ema(close, 9)
    ema20_val = _ema(close, 20)
    ema50_val = _ema(close, 50)
    ema200_val = _ema(close, 200)

    ret_1  = _log_returns(close, 1)
    ret_3  = _log_returns(close, 3)
    ret_5  = _log_returns(close, 5)
    ret_10 = _log_returns(close, 10)
    ret_20 = _log_returns(close, 20)
    dist_ema9  = (ltp - ema9_val)  / ltp
    dist_ema20 = (ltp - ema20_val) / ltp
    dist_ema50 = (ltp - ema50_val) / ltp

    # [B] Momentum
    rsi14   = _rsi(close, 14)
    rsi7    = _rsi(close, 7)
    stk, std = _stoch_rsi(close)
    roc5    = float(np.clip(_log_returns(close, 5), -0.3, 0.3))
    roc10   = float(np.clip(_log_returns(close, 10), -0.3, 0.3))
    willr   = _williams_r(df, 14)
    cci20   = _cci(df, 20)

    # [C] Trend
    macd_norm, macd_hist_norm = _macd(close)
    ema_cross_norm = (ema9_val - _ema(close, 21)) / ltp
    adx_v, dip_v, dim_v = _adx_di(df, 14)
    above50  = 1.0 if ltp > ema50_val  else 0.0
    above200 = 1.0 if ltp > ema200_val else 0.0

    # [D] Volatility
    atr_v = _atr(df, 14)
    atr_pct  = atr_v / ltp if ltp > 0 else 0.0
    # ATR rank over 60-bar window
    if len(df) >= 65:
        h = df["high"]; l = df["low"]; c = df["close"]
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        atr_series = tr.ewm(alpha=1/14, adjust=False).mean()
        hist_atr   = atr_series.values[-60:]
        atr_rank   = float(np.sum(hist_atr <= atr_series.values[-1]) / len(hist_atr))
    else:
        atr_rank = 0.5
    bb_width, pct_b, rv20 = _bb(close, 20)
    rv5 = _last(close.pct_change().rolling(5).std() * np.sqrt(252), 0.0)
    if len(close) >= 25:
        rv_rolling = close.pct_change().rolling(5).std()
        vov = _last(rv_rolling.rolling(20).std(), 0.0)
    else:
        vov = 0.0

    # [E] Volume
    vol = df["volume"].astype(float)
    vol_avg5  = _last(vol.rolling(5).mean(), 1.0)
    vol_avg20 = _last(vol.rolling(20).mean(), 1.0)
    vol_curr  = _last(vol, 1.0)
    vol_r5  = float(np.clip(vol_curr / (vol_avg5 + 1), 0, 10))
    vol_r20 = float(np.clip(vol_curr / (vol_avg20 + 1), 0, 10))
    obv_sl  = _obv_slope(df, 10)
    mfi14   = _mfi(df, 14)
    # vol-price correlation
    if len(df) >= 22:
        rets  = close.pct_change().abs().values[-20:]
        vols  = vol.values[-20:]
        if np.std(vols) > 0:
            vpc = float(np.corrcoef(rets, vols)[0, 1])
        else:
            vpc = 0.0
    else:
        vpc = 0.0
    # up-volume ratio
    if len(df) >= 11:
        tail10 = df.tail(10)
        up_vol   = tail10["volume"][tail10["close"] > tail10["open"]].sum()
        tot_vol  = tail10["volume"].sum()
        upvr     = float(up_vol / (tot_vol + 1))
    else:
        upvr = 0.5

    # [F] Microstructure
    ms = _microstructure(df)

    # [G] Regime flags
    reg_bull  = 1.0 if regime == "bull"  else 0.0
    reg_bear  = 1.0 if regime == "bear"  else 0.0
    reg_range = 1.0 if regime == "range" else 0.0
    hmm = hmm_probs or {}
    hmm_bull = float(hmm.get("bull", 1/3))
    hmm_bear = float(hmm.get("bear", 1/3))

    # [H] Calendar
    ts = timestamp
    if ts is None:
        try:
            ts = pd.Timestamp(df.iloc[-1]["date"])
        except Exception:
            ts = pd.Timestamp.now()
    dow  = ts.dayofweek   # 0=Mon, 4=Fri
    hour = ts.hour
    mon  = ts.month
    dow_sin  = float(np.sin(2 * np.pi * dow  / 5))
    dow_cos  = float(np.cos(2 * np.pi * dow  / 5))
    hour_sin = float(np.sin(2 * np.pi * (hour - 9) / 6.5))   # 9:00–15:30 range
    mon_sin  = float(np.sin(2 * np.pi * (mon - 1) / 12))

    # ── Assemble in FEATURE_NAMES order ─────────────────────
    vec = np.array([
        # [A]
        ret_1, ret_3, ret_5, ret_10, ret_20,
        dist_ema20, dist_ema50, dist_ema9,
        # [B]
        rsi14, rsi7, stk, std,
        roc5, roc10, willr, cci20,
        # [C]
        macd_norm, macd_hist_norm, ema_cross_norm,
        adx_v, dip_v, dim_v, above50, above200,
        # [D]
        atr_pct, atr_rank, bb_width, pct_b,
        rv5, rv20, vov,
        # [E]
        vol_r5, vol_r20, obv_sl, mfi14, vpc, upvr,
        # [F]
        ms["body_ratio"], ms["upper_wick"], ms["lower_wick"],
        ms["gap_open"], ms["is_bull"], ms["hl_pct"],
        ms["close_pos"], ms["consec_bull"],
        # [G]
        reg_bull, reg_bear, reg_range, hmm_bull, hmm_bear,
        # [H]
        dow_sin, dow_cos, hour_sin, mon_sin,
    ], dtype=np.float32)

    # Safety: replace any NaN/Inf with 0
    vec = np.where(np.isfinite(vec), vec, 0.0).astype(np.float32)

    assert len(vec) == N_FEATURES, f"Feature count mismatch: {len(vec)} != {N_FEATURES}"
    return vec


# ─────────────────────────────────────────────────────────────
# Label Generator (for training only)
# ─────────────────────────────────────────────────────────────

def compute_forward_returns(df: pd.DataFrame, horizons: list[int] = None) -> pd.DataFrame:
    """
    Compute forward log returns for training labels.

    horizons: list of bar-ahead windows (default: [5, 10, 20])
    Returns: DataFrame with columns fwd_5, fwd_10, fwd_20

    For 5-min bars: fwd_5 = 25-minute forward return
    For daily bars: fwd_5 = 5-day forward return

    Target for training: fwd_5 (primary), fwd_10 and fwd_20 as auxiliary.
    """
    if horizons is None:
        horizons = [5, 10, 20]
    result = pd.DataFrame(index=df.index)
    for h in horizons:
        fwd_log = np.log(df["close"].shift(-h) / df["close"])
        result[f"fwd_{h}"] = fwd_log
    return result


def build_training_dataset(
    df:         pd.DataFrame,
    regime:     str = "range",
    hmm_probs:  Optional[dict] = None,
    min_bars:   int = 210,
    horizon:    int = 5,
) -> tuple[np.ndarray, np.ndarray, pd.Index]:
    """
    Slide a window over `df` and extract features + labels for every valid bar.

    Args:
        df        : full historical OHLCV DataFrame
        regime    : fixed regime label (simplification for offline training)
        hmm_probs : fixed HMM probs (use None for offline training)
        min_bars  : warmup bars before first sample (needs 200-EMA history)
        horizon   : forward return horizon in bars

    Returns:
        X     : (n_samples, N_FEATURES)
        y     : (n_samples,)  log forward returns
        index : pd.DatetimeIndex of each sample timestamp
    """
    xs, ys, idx = [], [], []
    labels = compute_forward_returns(df, [horizon])
    fwd_col = f"fwd_{horizon}"

    for i in range(min_bars, len(df) - horizon):
        # v20: explicitly drop forward-return columns from the feature slice
        # to guarantee no data leakage even if df was accidentally merged with labels
        _fwd_cols = [c for c in df.columns if c.startswith('fwd_')]
        slice_ = df.iloc[:i + 1].drop(columns=_fwd_cols, errors='ignore')
        label  = labels[fwd_col].iloc[i]
        if np.isnan(label):
            continue
        feat = extract_features(slice_, regime=regime, hmm_probs=hmm_probs)
        xs.append(feat)
        ys.append(float(label))
        try:
            idx.append(pd.Timestamp(df.iloc[i]["date"]))
        except Exception:
            idx.append(pd.Timestamp.now())

    if not xs:
        return np.empty((0, N_FEATURES)), np.empty(0), pd.DatetimeIndex([])

    X = np.vstack(xs).astype(np.float32)
    y = np.array(ys, dtype=np.float32)
    return X, y, pd.DatetimeIndex(idx)
