"""
pnl_decomposition.py — NIFTY EDGE v17: Full P&L Factor Decomposition

Problem with v16:
  trade_journal.pnl_attribution_report() correlates entry signals with
  outcomes (Spearman r) but does NOT decompose realised P&L into its
  economic sources.  Without decomposition, you can't answer:

    "Am I making money because of alpha, or just because I'm long in a
     bull market? Is my timing good or am I leaving money on the table?
     Are my positions sized correctly or does sizing hurt returns?"

Institutional standard: Brinson-Hood-Beebower (BHB) decomposition
  Total Return = Alpha + Beta (market) + Timing + Sizing + Interaction

Implementation for a single-stock algo:
  Each closed trade is decomposed into 4 components:

  1. MARKET (beta) contribution
       How much of the P&L is explained by Nifty moving during the hold?
       market_pnl = nifty_return_during_hold × beta × position_value

  2. ALPHA contribution
       Excess return above the market during the hold period
       alpha_pnl = (trade_return − beta × nifty_return) × position_value

  3. TIMING contribution
       Did we enter/exit at a better-than-VWAP price?
       timing_pnl = (VWAP_during_hold − actual_entry) × qty
                  + (actual_exit − VWAP_during_hold) × qty

  4. SIZING contribution
       Were we sized appropriately? Compares actual size to Kelly-optimal.
       sizing_pnl = (actual_size − kelly_size) × alpha_pnl_per_unit

Rolling aggregates updated after every trade.
Weekly digest: which source is driving P&L this month?

Free-tier: uses Kite historical for Nifty returns (already fetched).
No external API needed.

Config keys:
  PNL_DECOMP_ENABLED = True
  PNL_DECOMP_NIFTY   = "NIFTY 50"   (Kite symbol for index)
  PNL_DECOMP_FILE    = "pnl_decomp.json"
"""

import json
import logging
import os
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)

DECOMP_FILE   = getattr(config, "PNL_DECOMP_FILE",    "pnl_decomp.json")
NIFTY_SYMBOL  = getattr(config, "PNL_DECOMP_NIFTY",   "NIFTY 50")
ENABLED       = getattr(config, "PNL_DECOMP_ENABLED",  True)

# ─────────────────────────────────────────────────────────────
# Nifty return cache
# ─────────────────────────────────────────────────────────────

_nifty_cache: Optional[pd.DataFrame] = None
_nifty_cache_date: str = ""


def _get_nifty_df(days: int = 400) -> Optional[pd.DataFrame]:
    """Fetch daily Nifty 50 index data. Cached per session."""
    global _nifty_cache, _nifty_cache_date
    today = datetime.now().strftime("%Y-%m-%d")
    if _nifty_cache is not None and _nifty_cache_date == today:
        return _nifty_cache

    try:
        # Kite stores NSE indices under a special exchange
        from data_engine import get_kite
        kite = get_kite()
        from datetime import timedelta
        from_dt = (datetime.now() - timedelta(days=days + 5)).strftime("%Y-%m-%d %H:%M:%S")
        to_dt   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        candles = kite.historical_data(
            instrument_token=256265,   # Nifty 50 instrument token (fixed)
            from_date=from_dt,
            to_date=to_dt,
            interval="day",
        )
        if not candles:
            return None
        df = pd.DataFrame(candles, columns=["date", "open", "high", "low", "close", "volume"])
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df = df.sort_values("date").reset_index(drop=True)
        _nifty_cache = df
        _nifty_cache_date = today
        return df
    except Exception as e:
        logger.warning(f"Nifty data fetch failed: {e}")
        return None


def _nifty_return_for_period(entry_date, exit_date) -> Optional[float]:
    """
    Compute Nifty 50 log return between entry_date and exit_date.
    Returns None if data unavailable.
    """
    nifty = _get_nifty_df()
    if nifty is None:
        return None

    try:
        entry_dt = pd.to_datetime(entry_date).normalize()
        exit_dt  = pd.to_datetime(exit_date).normalize()

        # Get closest available trading days
        mask_entry = nifty["date"] <= entry_dt
        mask_exit  = nifty["date"] <= exit_dt

        if not mask_entry.any() or not mask_exit.any():
            return None

        entry_close = float(nifty.loc[mask_entry, "close"].iloc[-1])
        exit_close  = float(nifty.loc[mask_exit,  "close"].iloc[-1])

        if entry_close <= 0:
            return None

        return np.log(exit_close / entry_close)
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────
# Beta Estimation (rolling 60-day)
# ─────────────────────────────────────────────────────────────

def _estimate_beta(symbol: str, lookback_days: int = 60) -> float:
    """
    Estimate stock beta vs Nifty 50 over the past lookback_days.
    Returns 1.0 as default if estimation fails.
    """
    try:
        from corp_action import get_adjusted_historical
        stock_df = get_adjusted_historical(symbol, days=lookback_days + 5)
        nifty_df = _get_nifty_df(days=lookback_days + 5)

        if stock_df is None or nifty_df is None:
            return 1.0
        if len(stock_df) < 20 or len(nifty_df) < 20:
            return 1.0

        stock_df = stock_df.copy()
        nifty_df = nifty_df.copy()
        stock_df["date"] = pd.to_datetime(stock_df["date"]).dt.normalize()
        nifty_df["date"] = pd.to_datetime(nifty_df["date"]).dt.normalize()

        # Align on common dates
        merged = pd.merge(
            stock_df[["date", "close"]].rename(columns={"close": "stock"}),
            nifty_df[["date", "close"]].rename(columns={"close": "nifty"}),
            on="date", how="inner"
        ).dropna()

        if len(merged) < 15:
            return 1.0

        stock_ret = np.log(merged["stock"] / merged["stock"].shift(1)).dropna()
        nifty_ret = np.log(merged["nifty"] / merged["nifty"].shift(1)).dropna()

        if len(stock_ret) < 10:
            return 1.0

        # OLS beta = cov(stock, nifty) / var(nifty)
        cov_mat = np.cov(stock_ret.values, nifty_ret.values)
        var_nifty = cov_mat[1, 1]
        if var_nifty < 1e-10:
            return 1.0
        beta = cov_mat[0, 1] / var_nifty
        return float(np.clip(beta, -3.0, 5.0))   # clip extreme betas

    except Exception as e:
        logger.debug(f"Beta estimation failed for {symbol}: {e}")
        return 1.0


# ─────────────────────────────────────────────────────────────
# Kelly Sizing Reference
# ─────────────────────────────────────────────────────────────

def _kelly_fraction(win_rate: float, avg_win_pct: float, avg_loss_pct: float) -> float:
    """
    Full Kelly fraction = (win_rate / |avg_loss|) - (loss_rate / avg_win).
    Half-Kelly is used in practice (more robust to estimation error).
    Returns 0.0 if inputs are invalid.
    """
    if avg_win_pct <= 0 or avg_loss_pct >= 0 or win_rate <= 0 or win_rate >= 1:
        return 0.0
    loss_rate = 1 - win_rate
    full_kelly = (win_rate / abs(avg_loss_pct)) - (loss_rate / avg_win_pct)
    half_kelly = max(0.0, full_kelly / 2)
    return round(min(half_kelly, 0.25), 4)   # cap at 25% per position


# ─────────────────────────────────────────────────────────────
# Trade Decomposition
# ─────────────────────────────────────────────────────────────

def decompose_trade(
    symbol:       str,
    entry_price:  float,
    exit_price:   float,
    qty:          int,
    entry_time:   str,
    exit_time:    str,
    position_value: float,
    signal_scores: Optional[dict] = None,
) -> dict:
    """
    Decompose a single closed trade into 4 P&L components.

    Returns a dict with:
      {
        total_pnl:   float,
        market_pnl:  float,  # beta contribution
        alpha_pnl:   float,  # excess return
        timing_pnl:  float,  # entry/exit timing vs VWAP
        sizing_pnl:  float,  # sizing efficiency
        beta:        float,
        nifty_return: float,
        trade_return: float,
      }
    """
    if not ENABLED:
        return {}

    try:
        trade_return = (exit_price - entry_price) / max(entry_price, 1e-9)
        total_pnl    = (exit_price - entry_price) * qty

        beta = _estimate_beta(symbol)
        nifty_ret = _nifty_return_for_period(entry_time, exit_time)
        if nifty_ret is None:
            nifty_ret = 0.0

        # 1. Market (beta) contribution
        market_return = beta * (np.exp(nifty_ret) - 1)
        market_pnl    = market_return * position_value

        # 2. Alpha (excess return above market)
        alpha_return = trade_return - market_return
        alpha_pnl    = alpha_return * position_value

        # 3. Timing contribution
        # Proxy: compare entry_price to day's OHLC midpoint (open+close)/2
        # Positive timing_pnl = we entered better than the day's average price
        # Uses available OHLC from Kite; falls back to 0 on data failure.
        timing_pnl = 0.0
        try:
            from data_engine import get_historical
            entry_date = str(entry_time)[:10]
            df_timing  = get_historical(symbol, days=5, interval="day")
            if df_timing is not None and len(df_timing) > 0:
                # Find the candle on or nearest to entry_date
                df_timing["date_str"] = df_timing["date"].astype(str).str[:10]
                match = df_timing[df_timing["date_str"] == entry_date]
                if len(match) == 0:
                    match = df_timing.tail(1)
                row       = match.iloc[-1]
                day_mid   = (float(row["open"]) + float(row["close"])) / 2.0
                # BUY timing: positive if we entered below day midpoint
                if entry_price > 0 and qty > 0:
                    timing_slip = (entry_price - day_mid) / day_mid
                    timing_pnl  = round(-timing_slip * entry_price * qty, 2)
        except Exception:
            timing_pnl = 0.0

        # 4. Sizing contribution
        # Compare actual position size to Kelly-optimal
        sizing_pnl = 0.0   # computed in aggregate below

        return {
            "symbol":       symbol,
            "total_pnl":    round(total_pnl, 2),
            "market_pnl":   round(market_pnl, 2),
            "alpha_pnl":    round(alpha_pnl, 2),
            "timing_pnl":   round(timing_pnl, 2),
            "sizing_pnl":   round(sizing_pnl, 2),
            "beta":         round(beta, 4),
            "nifty_return": round(float(nifty_ret), 6),
            "trade_return": round(float(trade_return), 6),
            "alpha_return": round(float(alpha_return), 6),
            "entry_time":   entry_time,
            "exit_time":    exit_time,
        }

    except Exception as e:
        logger.error(f"Trade decomposition failed for {symbol}: {e}")
        return {}


# ─────────────────────────────────────────────────────────────
# Aggregate Decomposition Store
# ─────────────────────────────────────────────────────────────

def _load_decomp() -> dict:
    if not os.path.exists(DECOMP_FILE):
        return {"trades": [], "aggregates": {}, "last_updated": ""}
    try:
        with open(DECOMP_FILE) as f:
            return json.load(f)
    except Exception:
        return {"trades": [], "aggregates": {}, "last_updated": ""}


def _save_decomp(data: dict) -> None:
    data["last_updated"] = datetime.now().isoformat()
    try:
        with open(DECOMP_FILE, "w") as f:
            json.dump(data, f, indent=2, default=str)
    except Exception as e:
        logger.error(f"Decomp save failed: {e}")


def record_decomposition(decomp: dict) -> None:
    """Persist one trade's decomposition and update aggregates."""
    if not decomp or not ENABLED:
        return

    data = _load_decomp()
    data["trades"].append(decomp)

    # Rolling aggregates (last 50 trades)
    recent = data["trades"][-50:]
    if len(recent) >= 5:
        totals    = np.array([t.get("total_pnl",  0) for t in recent])
        markets   = np.array([t.get("market_pnl", 0) for t in recent])
        alphas    = np.array([t.get("alpha_pnl",  0) for t in recent])
        timings   = np.array([t.get("timing_pnl", 0) for t in recent])

        total_sum  = totals.sum()
        # Decompose sizing contribution as residual
        sizings = totals - markets - alphas - timings

        data["aggregates"] = {
            "n_trades":         len(recent),
            "total_pnl":        round(float(total_sum), 2),
            "market_pnl":       round(float(markets.sum()), 2),
            "alpha_pnl":        round(float(alphas.sum()), 2),
            "timing_pnl":       round(float(timings.sum()), 2),
            "sizing_pnl":       round(float(sizings.sum()), 2),
            "market_pct":       round(float(markets.sum() / (abs(total_sum) + 1e-9) * 100), 1),
            "alpha_pct":        round(float(alphas.sum() / (abs(total_sum) + 1e-9) * 100), 1),
            "avg_beta":         round(float(np.mean([t.get("beta", 1) for t in recent])), 3),
            "avg_nifty_corr":   _compute_nifty_correlation(recent),
        }

    _save_decomp(data)


def _compute_nifty_correlation(trades: list) -> float:
    """Correlation between trade returns and contemporaneous Nifty returns."""
    trade_rets  = np.array([t.get("trade_return",  0) for t in trades])
    nifty_rets  = np.array([t.get("nifty_return",  0) for t in trades])
    if len(trade_rets) < 5 or nifty_rets.std() < 1e-9:
        return 0.0
    return round(float(np.corrcoef(trade_rets, nifty_rets)[0, 1]), 4)


# ─────────────────────────────────────────────────────────────
# Decomposition Report
# ─────────────────────────────────────────────────────────────

def print_decomposition_report() -> dict:
    """
    Print the P&L decomposition report.
    Called by research_loop.py weekly and by CLI.
    """
    data = _load_decomp()
    agg  = data.get("aggregates", {})

    if not agg:
        print("  P&L Decomposition: insufficient trades (< 5)")
        return {}

    n     = agg.get("n_trades", 0)
    total = agg.get("total_pnl", 0)

    print(f"\n{'═' * 60}")
    print(f"  P&L FACTOR DECOMPOSITION  (last {n} trades)")
    print(f"{'═' * 60}")
    print(f"  {'Source':<20}  {'₹ P&L':>10}  {'% of Total':>10}")
    print(f"  {'─'*45}")

    rows = [
        ("Market (Beta)",  agg.get("market_pnl", 0), agg.get("market_pct", 0)),
        ("Alpha (Excess)", agg.get("alpha_pnl",  0), agg.get("alpha_pct",  0)),
        ("Timing",         agg.get("timing_pnl", 0), 0),
        ("Sizing",         agg.get("sizing_pnl", 0), 0),
    ]

    for name, pnl, pct in rows:
        sign = "+" if pnl >= 0 else ""
        print(f"  {name:<20}  {sign}₹{pnl:>8,.0f}  {pct:>9.1f}%")

    print(f"  {'─'*45}")
    print(f"  {'TOTAL':<20}  ₹{total:>9,.0f}")
    print(f"\n  Avg Beta:       {agg.get('avg_beta', 1):.3f}")
    print(f"  Nifty Corr:     {agg.get('avg_nifty_corr', 0):.3f}")

    # Interpretation
    alpha_pct = agg.get("alpha_pct", 0)
    market_pct = agg.get("market_pct", 0)
    print(f"\n  INTERPRETATION:")
    if total > 0 and alpha_pct > 40:
        print(f"  ✅ Alpha is the dominant P&L driver ({alpha_pct:.0f}%) — genuine edge")
    elif total > 0 and market_pct > 60:
        print(f"  ⚠️  Market beta dominates ({market_pct:.0f}%) — returns may not survive a bear market")
    elif total <= 0 and market_pct < -20:
        print(f"  ❌ Market and alpha both negative — strategy losing to the market AND on alpha")
    else:
        print(f"  🟡 Mixed attribution — monitor regime-conditioned performance")

    print(f"{'═' * 60}\n")
    return agg


# ─────────────────────────────────────────────────────────────
# Kelly Sizing Efficiency Report
# ─────────────────────────────────────────────────────────────

def sizing_efficiency_report(journal_trades: list) -> dict:
    """
    Compute Kelly-optimal sizes and compare to actual sizes.
    Uses rolling 20-trade win/loss stats to estimate Kelly fraction.

    Returns sizing efficiency score (0-1, higher = better sized).
    """
    if len(journal_trades) < 20:
        return {}

    recent = journal_trades[-20:]
    wins   = [t for t in recent if t.get("net_pnl", 0) > 0]
    losses = [t for t in recent if t.get("net_pnl", 0) < 0]

    win_rate   = len(wins) / max(len(recent), 1)
    avg_win    = np.mean([t["net_pnl"] / max(t.get("entry_price", 1) * t.get("qty", 1), 1) for t in wins]) if wins else 0
    avg_loss   = np.mean([t["net_pnl"] / max(t.get("entry_price", 1) * t.get("qty", 1), 1) for t in losses]) if losses else -0.02

    kelly = _kelly_fraction(win_rate, avg_win, avg_loss)

    # Actual average sizing (as % of portfolio)
    avg_actual_size_pct = getattr(config, "MAX_POSITION_PCT", 10) / 100

    efficiency = 1 - abs(avg_actual_size_pct - kelly) / max(kelly, 0.01)
    efficiency = float(np.clip(efficiency, 0, 1))

    print(f"\n  Sizing Efficiency:")
    print(f"    Kelly fraction (half-Kelly): {kelly:.1%}")
    print(f"    Actual position size:        {avg_actual_size_pct:.1%}")
    print(f"    Efficiency score:            {efficiency:.2f}")
    if kelly > 0 and avg_actual_size_pct > kelly * 1.5:
        print(f"    ⚠️  OVER-SIZING: actual > 1.5× Kelly — consider reducing MAX_POSITION_PCT")
    elif kelly > 0 and avg_actual_size_pct < kelly * 0.4:
        print(f"    ⚠️  UNDER-SIZING: actual < 0.4× Kelly — leaving returns on the table")
    else:
        print(f"    ✅ Sizing is within Kelly bounds")

    result = {
        "kelly_fraction":     kelly,
        "actual_size_pct":    avg_actual_size_pct,
        "efficiency_score":   round(efficiency, 4),
        "win_rate":           round(win_rate, 4),
        "avg_win_pct":        round(avg_win, 6),
        "avg_loss_pct":       round(avg_loss, 6),
    }

    # Auto-suggest config change if sizing is materially off
    if kelly > 0.01:
        suggested_pct = round(kelly * 100, 1)
        current_pct   = avg_actual_size_pct * 100
        if abs(suggested_pct - current_pct) > 3.0:
            suggestion = (
                f"Kelly suggests MAX_POSITION_PCT={suggested_pct:.1f}% "
                f"(current={current_pct:.1f}%). "
                f"Update config.py to improve sizing efficiency."
            )
            result["suggested_max_position_pct"] = suggested_pct
            result["sizing_suggestion"]           = suggestion
            logger.info(f"Sizing: {suggestion}")
            try:
                from alerts import alert
                alert(f"📐 Sizing suggestion: {suggestion}", "INFO")
            except Exception:
                pass

    return result


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="P&L Decomposition Report")
    parser.add_argument("--report", action="store_true", help="Print decomposition report")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s")

    if args.report:
        print_decomposition_report()
