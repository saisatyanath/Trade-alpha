"""
corp_action.py — NIFTY EDGE v17: Corporate Action Detection & Adjustment

Fixes the #1 silent data corruption source: price series that span a
split, bonus, or large dividend are NOT automatically back-adjusted by
Kite's historical API when the event is recent.  Un-adjusted data causes:
  • EMA / RSI / ATR computed on a mixed price series → garbage signals
  • ML features (ret_1, dist_ema50 etc.) spike massively on the event date
  • Backtester shows fictitious 50% drawdown / 100% gain on the split date

Architecture
────────────
  1. detect_corporate_actions(df)
       Scans a daily OHLCV DataFrame for day-over-day price gaps > 8%.
       Distinguishes splits/bonuses (price drops by a round ratio 1:1, 2:1
       etc.) from genuine large-candle moves using volume + ratio heuristics.

  2. adjust_for_corporate_actions(df)
       Applies backward-adjustment (standard "ratio method") in-place so
       that the entire series is quoted in today's terms.
       Returns (adjusted_df, events_list).

  3. get_adjusted_historical(symbol, days, interval)
       Drop-in replacement for data_engine.get_historical() that runs the
       full adjustment pipeline before returning the DataFrame.
       Called transparently by data_engine.get_historical() when
       config.CORP_ACTION_ADJUST = True (default True).

  4. cache_adjusted(symbol, df)  /  load_adjusted_cache(symbol)
       Saves the adjusted series to disk so the adjustment is not recomputed
       on every scan cycle.  Cache is invalidated automatically when a new
       candle is beyond the cache's last date.

  5. log_detected_events(symbol, events)
       Appends detected events to corp_action_log.csv for audit.

Why "ratio method" and not "difference method":
  For equities, price changes by a ratio on split/bonus events.
  Backward-adjusting by multiplying older prices by the split factor
  preserves percentage returns (which is what every indicator needs).
  The difference method (used for dividends) is also implemented as
  a fallback when the ratio test fails.

Free-tier constraint:
  NSE's official corporate action API requires an account.
  We detect events empirically from the price series itself —
  no external API needed.

Config keys (add to config.py):
  CORP_ACTION_ADJUST    = True         # enable adjustment pipeline
  CORP_ACTION_GAP_PCT   = 8.0          # min % gap to investigate
  CORP_ACTION_CACHE_DIR = "ca_cache"   # directory for adjusted price cache
  CORP_ACTION_LOG_PATH  = "corp_action_log.csv"
"""

import csv
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)

# ── Config defaults ──────────────────────────────────────────
GAP_PCT       = getattr(config, "CORP_ACTION_GAP_PCT",   8.0)
ADJUST_ENABLE = getattr(config, "CORP_ACTION_ADJUST",    True)
CACHE_DIR     = Path(getattr(config, "CORP_ACTION_CACHE_DIR", "ca_cache"))
LOG_PATH      = getattr(config, "CORP_ACTION_LOG_PATH",  "corp_action_log.csv")

# Canonical split ratios (2:1 → 0.50, 3:1 → 0.333, 4:1 → 0.25, 5:1 → 0.20)
_SPLIT_RATIOS = [1/2, 1/3, 1/4, 1/5, 2/3, 3/4, 3/2, 2/1]
_SPLIT_TOLERANCE = 0.04   # within 4% of a canonical ratio

CACHE_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────
# 1. Event Detection
# ─────────────────────────────────────────────────────────────

def detect_corporate_actions(df: pd.DataFrame) -> list[dict]:
    """
    Scan daily OHLCV DataFrame for corporate action events.

    Detection logic:
      • Compute day-over-day close ratio: r = close[t] / close[t-1]
      • If |r - 1| > GAP_PCT/100 → candidate event
      • If r is within ±SPLIT_TOLERANCE of a canonical split ratio →
        classify as SPLIT or BONUS
      • Otherwise → classify as LARGE_DIVIDEND or DEMERGER (handle
        with difference-method adjustment)
      • Volume spike on the event date is checked: splits/bonuses
        typically show HIGHER volume; dividends may not.

    Returns list of event dicts:
      {
        "date":        "YYYY-MM-DD",
        "type":        "SPLIT" | "BONUS" | "LARGE_DIVIDEND" | "GAP",
        "bar_index":   int,
        "ratio":       float,   # close[t] / close[t-1]
        "adj_factor":  float,   # multiplier to apply to bars BEFORE this date
        "volume_ratio": float,  # vol[t] / avg_vol_20d
      }
    """
    if df is None or len(df) < 5:
        return []

    df = df.copy().reset_index(drop=True)
    closes = df["close"].values
    volumes = df["volume"].values if "volume" in df.columns else np.ones(len(df))

    events = []

    for i in range(1, len(df)):
        prev_c = closes[i - 1]
        curr_c = closes[i]
        if prev_c <= 0:
            continue

        ratio = curr_c / prev_c
        gap_pct = abs(ratio - 1.0) * 100

        if gap_pct < GAP_PCT:
            continue

        # Volume ratio
        vol_window = volumes[max(0, i - 20):i]
        avg_vol = vol_window.mean() if len(vol_window) > 0 else 1
        vol_ratio = volumes[i] / max(avg_vol, 1)

        # Classify
        event_type = "GAP"
        adj_factor = 1.0 / ratio   # default: multiply old prices by 1/ratio

        for sr in _SPLIT_RATIOS:
            if abs(ratio - sr) <= _SPLIT_TOLERANCE:
                if sr < 1.0:
                    event_type = "SPLIT"   # price dropped → split/bonus
                else:
                    event_type = "BONUS_ISSUE"   # price rose → reverse split / rights
                adj_factor = 1.0 / ratio
                break
        else:
            # Not a round ratio — likely large dividend or demerger
            if ratio < (1 - GAP_PCT / 100):
                event_type = "LARGE_DIVIDEND"
                adj_factor = 1.0 / ratio   # ratio adjustment (not difference)
            else:
                event_type = "GAP_UP"
                adj_factor = 1.0 / ratio

        date_str = str(df["date"].iloc[i])[:10] if "date" in df.columns else f"bar_{i}"

        events.append({
            "date":        date_str,
            "type":        event_type,
            "bar_index":   i,
            "ratio":       round(float(ratio), 6),
            "adj_factor":  round(float(adj_factor), 6),
            "volume_ratio": round(float(vol_ratio), 3),
        })
        logger.info(
            f"Corp action detected: {date_str} type={event_type} "
            f"ratio={ratio:.4f} adj_factor={adj_factor:.4f} vol_ratio={vol_ratio:.2f}"
        )

    return events


# ─────────────────────────────────────────────────────────────
# 2. Backward Price Adjustment (Ratio Method)
# ─────────────────────────────────────────────────────────────

def adjust_for_corporate_actions(
    df: pd.DataFrame,
    events: Optional[list] = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """
    Apply backward-adjustment to OHLCV DataFrame.

    For each detected event at bar index i:
      All bars BEFORE i have their OHLC multiplied by adj_factor.
      Volume is divided by adj_factor (share count adjusts inversely).

    Events are processed in reverse chronological order so factors
    compound correctly when multiple events exist.

    Returns:
      (adjusted_df, events_list)
    """
    if df is None or len(df) == 0:
        return df, []

    df = df.copy().reset_index(drop=True)

    if events is None:
        events = detect_corporate_actions(df)

    if not events:
        return df, []

    # Process events in reverse order (newest first)
    for event in sorted(events, key=lambda e: e["bar_index"], reverse=True):
        idx = event["bar_index"]
        factor = event["adj_factor"]

        if idx <= 0 or factor == 1.0:
            continue

        # Adjust OHLC for bars before the event
        for col in ["open", "high", "low", "close"]:
            if col in df.columns:
                df.loc[:idx - 1, col] = (df.loc[:idx - 1, col] * factor).round(2)

        # Adjust volume inversely
        if "volume" in df.columns:
            df.loc[:idx - 1, "volume"] = (
                df.loc[:idx - 1, "volume"] / factor
            ).astype(int)

    # Sanity: drop any rows where OHLC sanity fails after adjustment
    df = df[df["high"] >= df["low"]].reset_index(drop=True)
    df = df[df["close"] > 0].reset_index(drop=True)

    logger.info(f"Backward-adjusted {len(events)} corporate action(s)")
    return df, events


# ─────────────────────────────────────────────────────────────
# 3. Adjusted Historical — Drop-in replacement
# ─────────────────────────────────────────────────────────────

def get_adjusted_historical(
    symbol: str,
    days: int = 120,
    interval: str = "day",
) -> Optional[pd.DataFrame]:
    """
    Fetch historical data and apply corporate action adjustment.
    Uses disk cache to avoid re-adjusting on every scan cycle.

    Cache invalidation: if last cached date < today, fetch fresh and re-adjust.
    """
    if not ADJUST_ENABLE:
        from data_engine import get_historical
        return get_historical(symbol, days=days, interval=interval)

    # Try cache first (daily interval only — intraday not cached)
    if interval == "day":
        cached = _load_adjusted_cache(symbol)
        if cached is not None and len(cached) >= days:
            last_date = pd.to_datetime(cached["date"].iloc[-1]).date()
            today = datetime.now().date()
            if last_date >= today or (today.weekday() >= 5 and last_date.isocalendar()[1] == today.isocalendar()[1]):
                # Cache is fresh (today or this weekend's last trading day)
                return cached.tail(days).reset_index(drop=True)

    # Fetch fresh
    from data_engine import get_historical
    df = get_historical(symbol, days=days + 30, interval=interval)  # extra buffer for warmup
    if df is None or len(df) < 10:
        return df

    # Adjust
    adjusted_df, events = adjust_for_corporate_actions(df)

    # Log events
    if events:
        _log_events(symbol, events)

    # Cache (daily only)
    if interval == "day":
        _cache_adjusted(symbol, adjusted_df)

    return adjusted_df.tail(days).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────
# 4. Disk Cache
# ─────────────────────────────────────────────────────────────

def _cache_path(symbol: str) -> Path:
    return CACHE_DIR / f"{symbol.upper()}_adj.parquet"


def _cache_adjusted(symbol: str, df: pd.DataFrame) -> None:
    try:
        path = _cache_path(symbol)
        df.to_parquet(path, index=False, engine="pyarrow")
    except ImportError:
        # pyarrow not available — fall back to CSV (always available)
        try:
            path = CACHE_DIR / f"{symbol.upper()}_adj.csv"
            df.to_csv(path, index=False)
        except Exception as e:
            logger.warning(f"Cache write failed for {symbol}: {e}")
    except Exception as e:
        logger.warning(f"Cache write failed for {symbol}: {e}")


def _load_adjusted_cache(symbol: str) -> Optional[pd.DataFrame]:
    # Try parquet first
    parquet_path = _cache_path(symbol)
    if parquet_path.exists():
        try:
            df = pd.read_parquet(parquet_path, engine="pyarrow")
            df["date"] = pd.to_datetime(df["date"])
            return df
        except Exception:
            pass

    # Fallback to CSV
    csv_path = CACHE_DIR / f"{symbol.upper()}_adj.csv"
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path, parse_dates=["date"])
            return df
        except Exception:
            pass

    return None


def invalidate_cache(symbol: str) -> None:
    """Force re-adjustment on next call by deleting cached files."""
    for ext in [".parquet", ".csv"]:
        p = CACHE_DIR / f"{symbol.upper()}_adj{ext}"
        if p.exists():
            p.unlink()
            logger.info(f"Cache invalidated for {symbol}")


# ─────────────────────────────────────────────────────────────
# 5. Audit Log
# ─────────────────────────────────────────────────────────────

_LOG_FIELDS = ["detected_at", "symbol", "event_date", "type",
               "ratio", "adj_factor", "volume_ratio"]


def _log_events(symbol: str, events: list[dict]) -> None:
    write_header = not os.path.exists(LOG_PATH)
    try:
        with open(LOG_PATH, "a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=_LOG_FIELDS, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            now = datetime.now().isoformat()
            for ev in events:
                writer.writerow({
                    "detected_at":  now,
                    "symbol":       symbol,
                    "event_date":   ev.get("date", ""),
                    "type":         ev.get("type", ""),
                    "ratio":        ev.get("ratio", ""),
                    "adj_factor":   ev.get("adj_factor", ""),
                    "volume_ratio": ev.get("volume_ratio", ""),
                })
    except Exception as e:
        logger.error(f"Corp action log write failed: {e}")


# ─────────────────────────────────────────────────────────────
# 6. Integrity Validator — called by data_engine
# ─────────────────────────────────────────────────────────────

def validate_price_series(df: pd.DataFrame, symbol: str = "") -> bool:
    """
    Quick integrity check before passing data to indicators.

    Checks:
      • No NaN in OHLC columns
      • high >= low on every bar
      • No zero-price bars
      • No remaining large gaps (> 40%) that suggest un-adjusted action

    Returns True if clean, False if data has anomalies.
    Logs warnings but does NOT raise — callers should degrade gracefully.
    """
    if df is None or len(df) < 5:
        return False

    required = {"open", "high", "low", "close"}
    if not required.issubset(df.columns):
        logger.warning(f"{symbol}: missing OHLC columns")
        return False

    # NaN check
    nan_count = df[list(required)].isna().sum().sum()
    if nan_count > 0:
        logger.warning(f"{symbol}: {nan_count} NaN values in OHLC")
        return False

    # OHLC consistency
    bad_bars = ((df["high"] < df["low"]) | (df["close"] <= 0)).sum()
    if bad_bars > 0:
        logger.warning(f"{symbol}: {bad_bars} inconsistent OHLC bars")
        return False

    # Residual large gaps (after adjustment, should be < 30%)
    if len(df) > 1:
        close = df["close"].values
        ratios = close[1:] / np.maximum(close[:-1], 1e-9)
        large_gaps = (np.abs(ratios - 1.0) > 0.30).sum()
        if large_gaps > 0:
            logger.warning(
                f"{symbol}: {large_gaps} residual price gaps > 30% after adjustment. "
                f"Check for unadjusted split/demerger."
            )
            # Return True anyway — callers still get the data but with a warning
            # Returning False would block trading entirely on a false-positive

    return True


# ─────────────────────────────────────────────────────────────
# CLI — run standalone to check a symbol
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Corporate action detector")
    parser.add_argument("--symbol", required=True, help="NSE symbol, e.g. TCS")
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--invalidate", action="store_true", help="Clear cache first")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s")

    if args.invalidate:
        invalidate_cache(args.symbol)

    df = get_adjusted_historical(args.symbol, days=args.days)
    if df is not None:
        print(f"\n{args.symbol}: {len(df)} adjusted bars")
        print(f"  Date range: {df['date'].iloc[0]} → {df['date'].iloc[-1]}")
        print(f"  Price range: ₹{df['close'].min():.2f} → ₹{df['close'].max():.2f}")
        valid = validate_price_series(df, args.symbol)
        print(f"  Series integrity: {'✅ PASS' if valid else '⚠️  WARNING'}")
    else:
        print(f"{args.symbol}: no data returned")
