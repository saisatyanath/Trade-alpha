"""
advanced_indicators.py — v10 Intelligence Layer

New indicators for the v10 spec:
  1. StochRSI  — momentum oscillator more sensitive than plain RSI
  2. OBV Divergence — volume trend vs price trend (bullish/bearish divergence)
  3. Candle Patterns — hammer, shooting star, engulfing, doji, morning/evening star

Also contains:
  4. Fixed compute_adx() — v9 had a bug where dm_pos/dm_neg zeroing was applied
     AFTER the ewm, producing incorrect DI values. Fixed to use Wilder's method.
"""

import logging
from typing import Optional
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# 1. StochRSI
# ─────────────────────────────────────────────────────────────

def compute_stoch_rsi(closes: pd.Series,
                       rsi_period: int = 14,
                       stoch_period: int = 14,
                       smooth_k: int = 3,
                       smooth_d: int = 3) -> dict:
    """
    StochRSI = (RSI - min(RSI, n)) / (max(RSI, n) - min(RSI, n))
    Normalises RSI into a 0-100 band for sharper entry timing.

    Returns:
      stoch_k : %K (smoothed), or None
      stoch_d : %D (signal line = MA of %K), or None
      signal  : "oversold" | "overbought" | "neutral"

    Oversold:  %K < 20 (stronger buy confirmation with RSI)
    Overbought: %K > 80 (stronger sell confirmation with RSI)
    """
    if len(closes) < rsi_period + stoch_period + smooth_k + smooth_d:
        return {"stoch_k": None, "stoch_d": None, "signal": "neutral"}

    # Step 1: compute RSI series
    delta  = closes.diff()
    gain   = delta.clip(lower=0)
    loss   = (-delta).clip(lower=0)
    avg_g  = gain.ewm(com=rsi_period - 1, min_periods=rsi_period).mean()
    avg_l  = loss.ewm(com=rsi_period - 1, min_periods=rsi_period).mean()
    rs     = avg_g / avg_l.replace(0, np.nan)
    rsi    = 100 - (100 / (1 + rs))

    # Step 2: Stochastic of RSI
    rsi_min = rsi.rolling(stoch_period).min()
    rsi_max = rsi.rolling(stoch_period).max()
    stoch_raw = (rsi - rsi_min) / (rsi_max - rsi_min + 1e-9) * 100

    # Step 3: Smooth %K and %D
    k = stoch_raw.rolling(smooth_k).mean()
    d = k.rolling(smooth_d).mean()

    k_val = k.iloc[-1]
    d_val = d.iloc[-1]

    if np.isnan(k_val) or np.isnan(d_val):
        return {"stoch_k": None, "stoch_d": None, "signal": "neutral"}

    k_val = round(float(k_val), 2)
    d_val = round(float(d_val), 2)

    if k_val < 20:
        signal = "oversold"
    elif k_val > 80:
        signal = "overbought"
    else:
        signal = "neutral"

    return {"stoch_k": k_val, "stoch_d": d_val, "signal": signal}


# ─────────────────────────────────────────────────────────────
# 2. OBV Divergence
# ─────────────────────────────────────────────────────────────

def compute_obv_divergence(df: pd.DataFrame, lookback: int = 10) -> Optional[str]:
    """
    On-Balance Volume divergence detector.

    OBV = cumulative sum of volume, signed by price direction.
    Divergence:
      Price makes lower low but OBV makes higher low → bullish divergence
      Price makes higher high but OBV makes lower high → bearish divergence

    Returns:
      "bullish"  — price falling but volume accumulating (likely reversal up)
      "bearish"  — price rising but volume distributing (likely reversal down)
      None       — no clear divergence

    Uses last `lookback` bars for comparison.
    """
    if len(df) < lookback + 2:
        return None

    closes  = df["close"].values
    volumes = df["volume"].values

    # Compute OBV
    obv = np.zeros(len(closes))
    for i in range(1, len(closes)):
        if closes[i] > closes[i - 1]:
            obv[i] = obv[i - 1] + volumes[i]
        elif closes[i] < closes[i - 1]:
            obv[i] = obv[i - 1] - volumes[i]
        else:
            obv[i] = obv[i - 1]

    # Compare last `lookback` bars vs prior `lookback` bars
    recent_close = closes[-lookback:]
    prior_close  = closes[-lookback * 2:-lookback]
    recent_obv   = obv[-lookback:]
    prior_obv    = obv[-lookback * 2:-lookback]

    if len(prior_close) < lookback:
        return None

    price_slope_recent = np.polyfit(range(lookback), recent_close, 1)[0]
    price_slope_prior  = np.polyfit(range(lookback), prior_close,  1)[0]
    obv_slope_recent   = np.polyfit(range(lookback), recent_obv,   1)[0]
    obv_slope_prior    = np.polyfit(range(lookback), prior_obv,    1)[0]

    # Bullish: price trending down but OBV trending up
    if price_slope_recent < 0 and obv_slope_recent > 0:
        logger.debug("OBV divergence: BULLISH (price down, volume accumulating)")
        return "bullish"

    # Bearish: price trending up but OBV trending down
    if price_slope_recent > 0 and obv_slope_recent < 0:
        logger.debug("OBV divergence: BEARISH (price up, volume distributing)")
        return "bearish"

    return None


# ─────────────────────────────────────────────────────────────
# 3. Candle Patterns
# ─────────────────────────────────────────────────────────────

def detect_candle_pattern(df: pd.DataFrame) -> Optional[str]:
    """
    Detect the most recent significant candle pattern.
    Uses last 1–3 candles.

    Patterns detected:
      Bullish:  hammer, inverted_hammer, bullish_engulfing, morning_star, doji_bull
      Bearish:  shooting_star, bearish_engulfing, evening_star, doji_bear, hanging_man

    Returns the pattern name string, or None if no pattern detected.
    Priority: multi-candle patterns > single-candle patterns.
    """
    if len(df) < 3:
        return None

    c1 = df.iloc[-3]   # 3 candles ago
    c2 = df.iloc[-2]   # 2 candles ago  (yesterday / prior bar)
    c3 = df.iloc[-1]   # latest candle

    def _body(c):   return c["close"] - c["open"]
    def _range(c):  return c["high"] - c["low"]
    def _upper(c):  return c["high"] - max(c["open"], c["close"])
    def _lower(c):  return min(c["open"], c["close"]) - c["low"]

    # ── 3-candle patterns ─────────────────────────────────────

    # Morning Star (bullish reversal)
    if (
        _body(c1) < -_range(c1) * 0.5     # c1: big bearish candle
        and abs(_body(c2)) < _range(c2) * 0.2   # c2: small body (indecision)
        and _body(c3) > _range(c3) * 0.5   # c3: big bullish candle
        and c3["close"] > (c1["open"] + c1["close"]) / 2  # c3 closes above midpoint of c1
    ):
        return "morning_star"

    # Evening Star (bearish reversal)
    if (
        _body(c1) > _range(c1) * 0.5      # c1: big bullish candle
        and abs(_body(c2)) < _range(c2) * 0.2   # c2: small body
        and _body(c3) < -_range(c3) * 0.5  # c3: big bearish candle
        and c3["close"] < (c1["open"] + c1["close"]) / 2
    ):
        return "evening_star"

    # ── 2-candle patterns ─────────────────────────────────────

    # Bullish Engulfing
    if (
        _body(c2) < -_range(c2) * 0.4    # c2: bearish
        and _body(c3) > 0                  # c3: bullish
        and c3["open"] <= c2["close"]      # c3 opens below c2 close
        and c3["close"] >= c2["open"]      # c3 closes above c2 open
    ):
        return "bullish_engulfing"

    # Bearish Engulfing
    if (
        _body(c2) > _range(c2) * 0.4     # c2: bullish
        and _body(c3) < 0                  # c3: bearish
        and c3["open"] >= c2["close"]      # c3 opens above c2 close
        and c3["close"] <= c2["open"]      # c3 closes below c2 open
    ):
        return "bearish_engulfing"

    # ── 1-candle patterns (latest bar only) ───────────────────
    rng  = _range(c3)
    body = _body(c3)
    upr  = _upper(c3)
    lwr  = _lower(c3)

    if rng < 1e-6:
        return None

    body_pct  = abs(body) / rng
    upper_pct = upr / rng
    lower_pct = lwr / rng

    # Doji — tiny body, long wicks
    if body_pct < 0.1 and upper_pct > 0.3 and lower_pct > 0.3:
        # Contextual: after downtrend → doji_bull, after uptrend → doji_bear
        if c2["close"] < c2["open"]:
            return "doji_bull"
        else:
            return "doji_bear"

    # Hammer (bullish reversal after downtrend)
    if (
        lower_pct >= 0.6          # long lower shadow
        and body_pct >= 0.1       # real body exists
        and upper_pct < 0.1       # tiny upper shadow
        and c2["close"] < c2["open"]   # after bearish candle
    ):
        return "hammer"

    # Hanging Man (bearish at top)
    if (
        lower_pct >= 0.6
        and body_pct >= 0.1
        and upper_pct < 0.1
        and c2["close"] > c2["open"]   # after bullish candle
    ):
        return "hanging_man"

    # Shooting Star (bearish after uptrend)
    if (
        upper_pct >= 0.6
        and body_pct >= 0.1
        and lower_pct < 0.1
        and c2["close"] > c2["open"]
    ):
        return "shooting_star"

    # Inverted Hammer (bullish after downtrend)
    if (
        upper_pct >= 0.6
        and body_pct >= 0.1
        and lower_pct < 0.1
        and c2["close"] < c2["open"]
    ):
        return "inverted_hammer"

    return None


def candle_pattern_bias(pattern: Optional[str]) -> float:
    """
    Map a candle pattern to a score contribution (+ve = bullish, -ve = bearish).
    Returns 0.0 if pattern is None or unknown.
    Used to add a small signal boost in quant_score().
    """
    bullish = {
        "morning_star":       1.5,
        "bullish_engulfing":  1.2,
        "hammer":             0.8,
        "inverted_hammer":    0.6,
        "doji_bull":          0.4,
    }
    bearish = {
        "evening_star":       -1.5,
        "bearish_engulfing":  -1.2,
        "shooting_star":      -0.8,
        "hanging_man":        -0.7,
        "doji_bear":          -0.4,
    }
    if pattern in bullish:
        return bullish[pattern]
    if pattern in bearish:
        return bearish[pattern]
    return 0.0


# ─────────────────────────────────────────────────────────────
# 4. Fixed ADX — Wilder's method
# ─────────────────────────────────────────────────────────────

def compute_adx_fixed(df: pd.DataFrame, period: int = 14) -> Optional[float]:
    """
    Correct Wilder's ADX implementation.

    v9 bug: dm_pos/dm_neg zeroing was applied AFTER the ewm smoothing,
    which zeroes out some values that should contribute to the average.
    Fix: zero dm_pos/dm_neg BEFORE smoothing, as per Wilder's original method.

    Also uses Wilder's RMA smoothing (not EWM with com=period-1):
      Wilder RMA(x, n) = x.ewm(alpha=1/n, adjust=False).mean()
    which is the correct formulation for all DI and ADX calculations.

    Returns ADX value (0–100) or None if insufficient data.
    """
    if df is None or len(df) < period * 2 + 1:
        return None

    high  = df["high"].values.astype(float)
    low   = df["low"].values.astype(float)
    close = df["close"].values.astype(float)

    n = len(high)

    # True Range
    tr  = np.zeros(n)
    dm_pos = np.zeros(n)
    dm_neg = np.zeros(n)

    for i in range(1, n):
        hl  = high[i] - low[i]
        hpc = abs(high[i] - close[i - 1])
        lpc = abs(low[i]  - close[i - 1])
        tr[i] = max(hl, hpc, lpc)

        # Directional Movement — FIX: zero before smoothing
        up   = high[i] - high[i - 1]
        down = low[i - 1] - low[i]

        if up > down and up > 0:
            dm_pos[i] = up
        else:
            dm_pos[i] = 0.0

        if down > up and down > 0:
            dm_neg[i] = down
        else:
            dm_neg[i] = 0.0

    # Wilder's RMA smoothing (alpha = 1/period)
    def _wilder_rma(arr, n):
        result = np.zeros(len(arr))
        result[n] = arr[1:n + 1].sum()   # seed with first full window sum
        for i in range(n + 1, len(arr)):
            result[i] = result[i - 1] - (result[i - 1] / n) + arr[i]
        return result

    tr_smooth  = _wilder_rma(tr,     period)
    dmp_smooth = _wilder_rma(dm_pos, period)
    dmn_smooth = _wilder_rma(dm_neg, period)

    # DI+ and DI-
    with np.errstate(divide="ignore", invalid="ignore"):
        di_pos = np.where(tr_smooth > 0, 100 * dmp_smooth / tr_smooth, 0.0)
        di_neg = np.where(tr_smooth > 0, 100 * dmn_smooth / tr_smooth, 0.0)
        dx     = np.where(
            (di_pos + di_neg) > 0,
            100 * np.abs(di_pos - di_neg) / (di_pos + di_neg),
            0.0,
        )

    # ADX = Wilder RMA of DX
    adx = _wilder_rma(dx, period)
    val = adx[-1]
    return round(float(val), 2) if not np.isnan(val) and val > 0 else None


# ─────────────────────────────────────────────────────────────
# 5. Candle timer — fixed closed-candle detection
# ─────────────────────────────────────────────────────────────

def is_candle_closed_v10(interval: str = "5minute") -> bool:
    """
    Fixed version of is_candle_closed() from v9 data_engine.

    v9 bug for 30min:
      `closed = now.minute >= 1 or now.minute >= 31` — the 'or' is always True
      since minute >= 1 covers almost the entire hour. Should be 'and' / modulo.

    All intervals now use a consistent modulo approach:
      A candle for interval N minutes is "closed" if we are at least 1 minute
      PAST a candle boundary (i.e. the boundary just closed).

    For daily: closed after 15:30 IST.
    """
    from datetime import datetime
    now = datetime.now()

    if interval == "day":
        h, m = now.hour, now.minute
        return (h > 15) or (h == 15 and m >= 30)

    interval_map = {
        "5minute":  5,
        "15minute": 15,
        "30minute": 30,
        "60minute": 60,
    }
    mins = interval_map.get(interval)
    if mins is None:
        logger.warning(f"is_candle_closed_v10: unknown interval '{interval}' — assuming closed")
        return True

    # We are "in" a new candle if minute % mins >= 1
    # (at least 1 minute past the boundary = previous candle is fully closed)
    return now.minute % mins >= 1


# ─────────────────────────────────────────────────────────────
# Combined enrichment — called from data_engine / main
# ─────────────────────────────────────────────────────────────

def enrich_indicators(df: pd.DataFrame, base_indicators: dict) -> dict:
    """
    Add v10 advanced indicators to the base indicator dict.
    Safe to call even if df is short — returns None values for missing indicators.

    Modifies base_indicators in-place AND returns it.
    """
    closes = df["close"] if df is not None and "close" in df.columns else None

    # StochRSI
    if closes is not None and len(closes) >= 40:
        sr = compute_stoch_rsi(closes)
        base_indicators["stoch_rsi_k"]  = sr["stoch_k"]
        base_indicators["stoch_rsi_d"]  = sr["stoch_d"]
        base_indicators["stoch_signal"] = sr["signal"]
    else:
        base_indicators["stoch_rsi_k"]  = None
        base_indicators["stoch_rsi_d"]  = None
        base_indicators["stoch_signal"] = "neutral"

    # OBV divergence
    if df is not None and len(df) >= 22:
        base_indicators["obv_divergence"] = compute_obv_divergence(df)
    else:
        base_indicators["obv_divergence"] = None

    # Candle pattern
    if df is not None and len(df) >= 3:
        base_indicators["candle_pattern"] = detect_candle_pattern(df)
    else:
        base_indicators["candle_pattern"] = None

    # Fixed ADX (replaces v9 version)
    if df is not None and len(df) >= 30:
        base_indicators["adx"] = compute_adx_fixed(df)

    return base_indicators
