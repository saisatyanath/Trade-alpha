"""
vwap_curve.py — NIFTY EDGE v29: Predictive Intraday Volume Curve with Second-Order Liquidity Modeling

Why predictive vs reactive VWAP
────────────────────────────────
The v24 TWAP engine was *reactive*: it capped each slice at 10% of the
*previous minute's* actual volume.  This works when liquidity is stable
but fails on two common cases:

  1. Opening and closing auctions — volume spikes 3-5× at 9:15 and 15:20.
     A reactive cap based on the prior minute (low) causes the system to
     *miss* executing during the most liquid windows.

  2. Midday illiquidity — volume collapses between 12:00–13:00 (the NSE
     "lunch valley").  A reactive cap based on the prior minute (high)
     causes the system to *over-execute* into a thin book.

This module implements a *predictive* volume curve:

  expected_volume(t) ∝ historical_fraction_of_daily_volume_at_time_t

Slice size is then set proportionally:

  slice_qty(t) = total_qty × volume_fraction(t) × participation_cap

This is the correct institutional approach: VWAP execution schedules are
always built against a *predicted* intraday volume profile, not a lagged
one.

NSE U-Curve
───────────
NSE equity markets exhibit a well-documented intraday volume distribution:

  9:15 – 9:30   High   (opening auction + first-minute rush, ~8% of daily vol)
  9:30 – 10:00  Elevated (momentum continuation, ~12% of daily vol)
  10:00–12:00   Declining taper (~20% of daily vol over 2h)
  12:00–13:30   Low    (lunch valley, ~8% of daily vol over 1.5h)
  13:30–14:30   Recovery (~12% of daily vol)
  14:30–15:20   Rising (closing build-up, ~25% of daily vol over 50 min)
  15:20–15:30   High   (closing auction, ~15% of daily vol)

Default baseline is a parametric fit to this shape.

When historical 5-minute OHLCV is available (Kite, up to 60 days), the
symbol-specific curve is estimated empirically and blended with the
baseline.  This handles stocks that deviate from the market pattern
(e.g. stocks with heavy institutional participation often have a
flatter midday profile).

Public API
──────────
  get_volume_fractions(symbol, n_slices, start_time, interval_sec)
    → list of n_slices weights that sum to 1.0
    → slice_qty[i] = round(total_qty × weight[i])

  get_vwap_slice_schedule(symbol, total_qty, n_slices, start_time, interval_sec)
    → list of {"slice_num", "qty", "weight", "expected_volume_pct"}

  get_participation_cap(symbol, t)
    → max qty for a single slice at time t (shares)
    → applies VWAP_PARTICIPATION_RATE × expected_volume_at_t

Config keys
───────────
  VWAP_PARTICIPATION_RATE    = 0.15   max fraction of expected volume per slice
  VWAP_CURVE_BLEND_WEIGHT    = 0.40   weight on symbol-specific vs baseline curve
  VWAP_CURVE_LOOKBACK_DAYS   = 20     days of 5-min history for symbol curve
  VWAP_MIN_SLICE_PCT         = 0.02   floor: each slice ≥ 2% of total_qty
  VWAP_DERIV_WEIGHT          = 0.40   weight of 1st-order slope on slice sizing
  VWAP_ACCEL_WEIGHT          = 0.20   v29: weight of 2nd-order acceleration signal
  VWAP_BOOK_DEPTH_ALPHA      = 0.50   v29: sensitivity of participation cap to book depth

Second-Order Liquidity Modeling (v29)
───────────────────────────────────────
v26 added the first derivative (slope) of the volume curve to differentiate
slices within flat regions.  The slope answers: "is volume rising or falling?"
v29 adds the SECOND DERIVATIVE (acceleration) to answer: "how quickly is the
slope itself changing?"

  weight_i = base_i × (1 + deriv_weight × d1_norm_i + accel_weight × d2_norm_i)

  d1 (slope):       first-order forward difference  → captures trend direction
  d2 (acceleration):second-order central difference → captures curve curvature

  Key improvements from curvature signal:
    • Near inflection points (9:30, 13:30, 14:45): d1 ≈ 0 but d2 is large.
      Without d2, slices at inflection are treated identically.
      With d2: positive curvature (concave up) → volume about to rise → back-load;
               negative curvature (concave dn) → volume about to fall → front-load.
    • Opening surge exit (9:25–9:35): d1 negative (falling), d2 positive (slowing).
      Combined signal: fall is decelerating → moderate front-load, not aggressive.
    • Closing ramp entry (14:30–14:45): d1 small positive, d2 positive (accelerating).
      Combined: accelerating rise → strong back-load.

Order-Book Depth Participation Cap (v29)
─────────────────────────────────────────
v25–v28 participation cap = PARTICIPATION_RATE × expected_vol_shares (volume-only).
This ignores order-book depth: a stock with 50,000 shares of ADV but only
200 shares on the bid has a very different real capacity than ADV implies.

v29: get_vwap_slice_schedule() accepts optional book_depth_shares per slice.
When provided:
  depth_ratio = slice_qty / book_depth_shares
  If depth_ratio > VWAP_BOOK_DEPTH_THRESHOLD (default 0.20 = 20% of visible book):
    participation cap scales down by:  cap × (1 − ALPHA × (depth_ratio − threshold))
    where ALPHA = VWAP_BOOK_DEPTH_ALPHA (default 0.50)

This prevents large slices from consuming a significant fraction of the
visible order book, which would cause adverse price movement beyond what
the AC impact model captures."""

import logging
import math
from datetime import datetime, time as dtime
from typing import Optional

import numpy as np

import config

logger = logging.getLogger(__name__)

# ── Config ───────────────────────────────────────────────────
_PARTICIPATION        = getattr(config, "VWAP_PARTICIPATION_RATE",     0.15)
_BLEND_WEIGHT         = getattr(config, "VWAP_CURVE_BLEND_WEIGHT",     0.40)
_LOOKBACK_DAYS        = getattr(config, "VWAP_CURVE_LOOKBACK_DAYS",    20)
_MIN_SLICE_PCT        = getattr(config, "VWAP_MIN_SLICE_PCT",          0.02)
# v29 — second-order and book-depth params
_BOOK_DEPTH_THRESHOLD = getattr(config, "VWAP_BOOK_DEPTH_THRESHOLD",   0.20)  # 20% of visible book
_BOOK_DEPTH_ALPHA     = getattr(config, "VWAP_BOOK_DEPTH_ALPHA",       0.50)  # cap sensitivity

# NSE trading window
_NSE_OPEN  = dtime(9, 15)
_NSE_CLOSE = dtime(15, 30)
_NSE_MINUTES = 375   # 9:15 to 15:30

# In-memory cache: symbol → (curve_array, date_str)
_curve_cache: dict[str, tuple[np.ndarray, str]] = {}


# ─────────────────────────────────────────────────────────────
# Baseline NSE U-Curve (parametric)
# ─────────────────────────────────────────────────────────────

def _build_baseline_curve(n_points: int = _NSE_MINUTES) -> np.ndarray:
    """
    Build the canonical NSE intraday volume distribution over n_points
    equally-spaced minutes from 9:15 to 15:30.

    Shape: high at open, valley at midday, high at close (U-shape with
    a pronounced opening spike and closing surge).

    Uses a superposition of:
      1. Exponential decay from open   (captures morning activity)
      2. Exponential rise to close     (captures afternoon surge)
      3. Gaussian spike at open        (opening auction rush)
      4. Gaussian spike at close       (closing auction)
      5. Flat baseline                 (minimum liquidity throughout day)
    """
    t = np.linspace(0, 1, n_points)   # 0 = open, 1 = close

    # Component 1: morning decay (fast — most activity in first 30 min)
    morning_decay = np.exp(-8 * t)

    # Component 2: afternoon rise (slow ramp from midday)
    afternoon_rise = np.exp(5 * (t - 1)) * (t > 0.5)

    # Component 3: opening spike (σ = 5 min / 375 min window)
    t_open  = 0.0
    sigma_open = 5 / _NSE_MINUTES
    open_spike = np.exp(-0.5 * ((t - t_open) / sigma_open) ** 2)

    # Component 4: closing auction spike (15:20–15:30 = last ~2.7% of day)
    t_close = 0.973
    sigma_close = 0.013
    close_spike = 1.5 * np.exp(-0.5 * ((t - t_close) / sigma_close) ** 2)

    # Component 5: flat baseline (ensures every minute has ≥ some volume)
    flat = np.ones(n_points) * 0.3

    curve = morning_decay + afternoon_rise + open_spike + close_spike + flat

    # Normalise to sum to 1 (probability distribution over the day)
    curve = np.clip(curve, 0, None)
    total = curve.sum()
    if total > 0:
        curve /= total
    else:
        curve = np.ones(n_points) / n_points

    return curve


# Pre-computed once at module load
_BASELINE_CURVE: np.ndarray = _build_baseline_curve()


# ─────────────────────────────────────────────────────────────
# Symbol-specific curve from historical 5-min data
# ─────────────────────────────────────────────────────────────

def _fetch_symbol_curve(symbol: str, lookback_days: int = _LOOKBACK_DAYS) -> Optional[np.ndarray]:
    """
    Estimate the symbol's intraday volume distribution from historical
    5-minute bars over the last `lookback_days` days.

    Returns a 75-point array (one point per 5-min bar, 9:15–15:30)
    normalised to sum to 1.  Returns None on data failure.
    """
    try:
        from data_engine import get_historical
        df = get_historical(symbol, days=lookback_days, interval="5minute")
        if df is None or len(df) < 75:
            return None

        import pandas as pd
        df = df.copy()

        # Normalise each day's volume to sum to 1 → get avg intraday shape
        if "date" not in df.columns:
            return None

        df["date_only"] = pd.to_datetime(df["date"]).dt.date
        df["time_only"] = pd.to_datetime(df["date"]).dt.time

        # Filter to NSE trading hours
        df = df[
            (pd.to_datetime(df["date"]).dt.time >= _NSE_OPEN) &
            (pd.to_datetime(df["date"]).dt.time <= _NSE_CLOSE)
        ]

        # Group by time slot, average volume across all days
        df["time_slot"] = (
            (pd.to_datetime(df["date"]).dt.hour * 60 +
             pd.to_datetime(df["date"]).dt.minute - 9 * 60 - 15) // 5
        )
        df = df[df["time_slot"] >= 0]

        slot_vol = df.groupby("time_slot")["volume"].mean()

        # Build 75-point array (0–74 → 9:15, 9:20, ..., 15:25)
        curve = np.zeros(75)
        for slot, vol in slot_vol.items():
            if 0 <= slot < 75:
                curve[int(slot)] = float(vol)

        total = curve.sum()
        if total <= 0:
            return None
        curve /= total
        return curve

    except Exception as e:
        logger.debug(f"VWAPCurve: symbol curve fetch failed for {symbol}: {e}")
        return None


def _get_symbol_curve(symbol: str) -> np.ndarray:
    """
    Return the blended intraday volume curve for a symbol.
    Uses per-session cache; falls back to baseline on failure.

    Blend: (1 - BLEND_WEIGHT) × baseline + BLEND_WEIGHT × symbol_specific
    """
    today = datetime.now().strftime("%Y-%m-%d")
    cached = _curve_cache.get(symbol)
    if cached and cached[1] == today:
        return cached[0]

    symbol_curve_75 = _fetch_symbol_curve(symbol)

    if symbol_curve_75 is not None:
        # Interpolate 75-point symbol curve to match baseline's 375 points
        from numpy import interp
        x_orig = np.linspace(0, 1, len(symbol_curve_75))
        x_new  = np.linspace(0, 1, _NSE_MINUTES)
        interp_curve = interp(x_new, x_orig, symbol_curve_75)
        interp_curve = np.clip(interp_curve, 0, None)
        s = interp_curve.sum()
        if s > 0:
            interp_curve /= s

        blended = (1.0 - _BLEND_WEIGHT) * _BASELINE_CURVE + _BLEND_WEIGHT * interp_curve
        blended = np.clip(blended, 0, None)
        blended /= blended.sum()

        logger.debug(f"VWAPCurve [{symbol}]: blended curve ({_BLEND_WEIGHT:.0%} symbol-specific)")
    else:
        blended = _BASELINE_CURVE.copy()
        logger.debug(f"VWAPCurve [{symbol}]: using baseline curve (no symbol data)")

    _curve_cache[symbol] = (blended, today)
    return blended


# ─────────────────────────────────────────────────────────────
# Core: map time → minute index in NSE session
# ─────────────────────────────────────────────────────────────

def _time_to_minute_index(t: dtime) -> int:
    """Convert a wall-clock time to 0-based minute index in NSE session."""
    minutes_since_open = (t.hour * 60 + t.minute) - (9 * 60 + 15)
    return int(np.clip(minutes_since_open, 0, _NSE_MINUTES - 1))


def _current_minute_index() -> int:
    return _time_to_minute_index(datetime.now().time())


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def get_volume_fractions(
    symbol:       str,
    n_slices:     int,
    start_time:   Optional[dtime] = None,
    interval_sec: int = 60,
) -> list[float]:
    """
    Compute slice weight fractions based on the predicted volume curve.

    v29: combines curve LEVEL + first derivative (slope) + second derivative
    (acceleration) for within-window differentiation.

        weight_i = base_i × (1 + d1_weight × d1_norm_i + d2_weight × d2_norm_i)

    d1 (slope):        forward-difference of curve values at slice centre
                       → positive = rising liquidity  (back-load)
                       → negative = falling liquidity (front-load)

    d2 (acceleration): central-difference of curve slope at slice centre
                       → positive curvature = concave-up  (inflection, vol about to rise)
                       → negative curvature = concave-dn  (peak, vol about to fall)

    Compared to v26 (d1 only):
      • Inflection-point slices (9:30, 13:30, 14:45) now differentiated
      • Opening surge exit: d1<0 but d2>0 → moderate front-load (not aggressive)
      • Closing ramp entry: d1 small+, d2>0 → strong back-load signal

    Config:
      VWAP_DERIV_WEIGHT  (default 0.40) — weight on d1 slope signal
      VWAP_ACCEL_WEIGHT  (default 0.20) — weight on d2 curvature signal

    Returns list of n_slices floats summing to 1.0.
    """
    if n_slices <= 0:
        return []
    if n_slices == 1:
        return [1.0]

    curve        = _get_symbol_curve(symbol)
    start        = start_time or datetime.now().time()
    start_idx    = _time_to_minute_index(start)
    interval_min = max(1, interval_sec // 60)
    d1_weight    = getattr(config, "VWAP_DERIV_WEIGHT",  0.40)
    d2_weight    = getattr(config, "VWAP_ACCEL_WEIGHT",  0.20)

    base_weights = []
    d1_vals      = []
    d2_vals      = []

    for i in range(n_slices):
        minute_idx = min(start_idx + i * interval_min, _NSE_MINUTES - 1)
        lo = minute_idx
        hi = min(minute_idx + interval_min, _NSE_MINUTES)
        base_weights.append(float(curve[lo:hi].sum()))

        centre = min(minute_idx + interval_min // 2, _NSE_MINUTES - 2)

        # First derivative: forward difference at slice centre
        d1 = float(curve[centre + 1] - curve[centre])
        d1_vals.append(d1)

        # Second derivative: central difference of first differences
        # d2[i] = curve[c+1] - 2*curve[c] + curve[c-1]  (discrete Laplacian)
        c_lo = max(centre - 1, 0)
        c_hi = min(centre + 1, _NSE_MINUTES - 1)
        d2 = float(curve[c_hi] - 2 * curve[centre] + curve[c_lo])
        d2_vals.append(d2)

    # Normalise d1 and d2 independently to [-1, +1] within the window
    def _norm(arr: list) -> np.ndarray:
        a = np.array(arr)
        peak = float(np.max(np.abs(a)))
        if peak < 1e-12:
            return np.zeros_like(a)
        return a / peak

    d1_norm = _norm(d1_vals)
    d2_norm = _norm(d2_vals)

    base_arr = np.array([max(w, 1e-9) for w in base_weights])
    combined = base_arr * (1.0 + d1_weight * d1_norm + d2_weight * d2_norm)
    combined = np.clip(combined, 1e-9, None)

    fractions = list(combined / combined.sum())

    # Apply minimum slice floor
    floored = [max(f, _MIN_SLICE_PCT) for f in fractions]
    total2  = sum(floored)
    fractions = [f / total2 for f in floored]

    return fractions


def get_vwap_slice_schedule(
    symbol:            str,
    total_qty:         int,
    n_slices:          int,
    start_time:        Optional[dtime] = None,
    interval_sec:      int = 60,
    adv_shares:        float = 0.0,
    book_depth_shares: Optional[list[float]] = None,
) -> list[dict]:
    """
    Build a VWAP slice schedule: each slice sized proportionally to
    expected market volume at that time of day.

    v29: adds order-book depth participation cap.

    Args:
      symbol            : NSE symbol
      total_qty         : total shares to execute
      n_slices          : number of slices
      start_time        : execution start time (defaults to now)
      interval_sec      : seconds between slices
      adv_shares        : average daily volume in shares (for volume participation cap).
                          Pass 0 to skip volume-based cap.
      book_depth_shares : v29 — list of visible order-book depth (shares) at each slice.
                          Length must equal n_slices.  Pass None to skip depth cap.
                          Typically: sum of best 3–5 bid levels for BUY orders.
                          When provided, the participation cap is further reduced if
                          the slice would consume > VWAP_BOOK_DEPTH_THRESHOLD of the
                          visible book depth.

    Returns list of dicts:
      slice_num          : 1-indexed slice number
      qty                : shares for this slice
      weight             : fraction of total_qty
      expected_vol_pct   : % of daily volume expected at this time slot
      wait_sec           : seconds to wait before this slice (0 for first)
      vol_cap_applied    : bool — volume participation cap was binding
      depth_cap_applied  : bool — v29 book-depth cap was binding
      book_depth_shares  : visible depth at this slice (if provided)
    """
    fractions    = get_volume_fractions(symbol, n_slices, start_time, interval_sec)
    curve        = _get_symbol_curve(symbol)
    start        = start_time or datetime.now().time()
    start_idx    = _time_to_minute_index(start)
    interval_min = max(1, interval_sec // 60)

    # Validate book depth input
    depth_list = None
    if book_depth_shares is not None:
        if len(book_depth_shares) == n_slices:
            depth_list = [max(0.0, float(d)) for d in book_depth_shares]
        else:
            logger.warning(
                f"VWAPCurve [{symbol}]: book_depth_shares length {len(book_depth_shares)} "
                f"≠ n_slices {n_slices} — depth cap disabled"
            )

    schedule  = []
    remaining = total_qty

    for i, frac in enumerate(fractions):
        ideal_qty       = total_qty * frac
        vol_cap_applied   = False
        depth_cap_applied = False

        minute_idx = min(start_idx + i * interval_min, _NSE_MINUTES - 1)
        lo = minute_idx
        hi = min(minute_idx + interval_min, _NSE_MINUTES)
        expected_vol_fraction = float(curve[lo:hi].sum())
        ev_pct = expected_vol_fraction * 100.0

        # ── Volume participation cap ──────────────────────────
        if adv_shares > 0:
            expected_vol_shares = expected_vol_fraction * adv_shares
            vol_cap             = _PARTICIPATION * expected_vol_shares
            if ideal_qty > vol_cap:
                ideal_qty       = vol_cap
                vol_cap_applied = True

        # ── v29: Book-depth participation cap ─────────────────
        # Reduce cap further if slice would consume > THRESHOLD of visible book.
        # depth_adj_cap = vol_cap × max(0, 1 − ALPHA × (depth_ratio − threshold))
        slice_depth = depth_list[i] if depth_list else 0.0
        if slice_depth > 0 and ideal_qty > 0:
            depth_ratio = ideal_qty / slice_depth
            threshold   = _BOOK_DEPTH_THRESHOLD
            if depth_ratio > threshold:
                alpha         = _BOOK_DEPTH_ALPHA
                depth_scale   = max(0.05, 1.0 - alpha * (depth_ratio - threshold))
                depth_capped  = ideal_qty * depth_scale
                if depth_capped < ideal_qty:
                    ideal_qty         = depth_capped
                    depth_cap_applied = True

        # Last slice absorbs rounding residual
        if i == n_slices - 1:
            qty = remaining
        else:
            qty = min(max(1, round(ideal_qty)), remaining)

        remaining -= qty
        if remaining < 0:
            qty      += remaining
            remaining = 0

        schedule.append({
            "slice_num":         i + 1,
            "qty":               max(0, qty),
            "weight":            round(frac, 4),
            "expected_vol_pct":  round(ev_pct, 3),
            "wait_sec":          i * interval_sec,
            "vol_cap_applied":   vol_cap_applied,
            "depth_cap_applied": depth_cap_applied,
            "book_depth_shares": round(slice_depth, 0) if slice_depth > 0 else None,
        })

    # Safety: ensure totals match
    total_scheduled = sum(s["qty"] for s in schedule)
    if total_scheduled != total_qty and schedule:
        diff = total_qty - total_scheduled
        schedule[-1]["qty"] = max(0, schedule[-1]["qty"] + diff)

    n_vol_capped   = sum(1 for s in schedule if s["vol_cap_applied"])
    n_depth_capped = sum(1 for s in schedule if s["depth_cap_applied"])
    logger.debug(
        f"VWAPCurve [{symbol}]: {n_slices}-slice schedule "
        f"qtys={[s['qty'] for s in schedule]} "
        f"vol_capped={n_vol_capped} depth_capped={n_depth_capped}"
    )
    return schedule


def get_expected_volume_at(symbol: str, t: Optional[dtime] = None) -> float:
    """
    Return the expected fraction of daily volume in the next minute at time t.
    Useful for real-time participation decisions.
    """
    t = t or datetime.now().time()
    curve = _get_symbol_curve(symbol)
    idx = _time_to_minute_index(t)
    return float(curve[idx])


def print_volume_curve(symbol: str):
    """Print the intraday volume curve for a symbol (30-min buckets)."""
    curve = _get_symbol_curve(symbol)
    print(f"\n─── Intraday Volume Curve: {symbol} ─────────────────────────")
    # Aggregate to 30-min buckets
    bucket_min = 30
    n_buckets  = _NSE_MINUTES // bucket_min
    for b in range(n_buckets):
        lo  = b * bucket_min
        hi  = min(lo + bucket_min, _NSE_MINUTES)
        vol = float(curve[lo:hi].sum()) * 100
        h   = (9 * 60 + 15 + b * bucket_min) // 60
        m   = (9 * 60 + 15 + b * bucket_min) % 60
        bar = "█" * int(vol * 2)
        print(f"  {h:02d}:{m:02d}  {vol:5.1f}%  {bar}")
    print("────────────────────────────────────────────────────────────\n")
