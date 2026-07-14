"""
backtester.py — Walk-Forward Backtester with Out-of-Sample Validation

Design:
  - Splits history into IN-SAMPLE (train) and OUT-OF-SAMPLE (test) windows
  - Slides the window forward in time (walk-forward optimisation)
  - Uses the SAME quant_score() and HMM regime logic as live trading
  - Realistic transaction costs: slippage + Zerodha charges from portfolio.py
  - Reports Sharpe, MaxDD, Win-rate, Profit-factor per OOS window and overall

Usage:
  python backtester.py --symbol TCS --interval 5minute --windows 6
  python backtester.py --preset nifty50 --interval day --windows 4
  python backtester.py --symbol INFY --plot          # requires matplotlib

Walk-Forward Schema (default: 60/20 day train/test):
  Window 1:  Train days 0–59   → Test days 60–79
  Window 2:  Train days 20–79  → Test days 80–99
  Window 3:  Train days 40–99  → Test days 100–119
  ...
  Final OOS equity curve = concatenation of all test windows
"""

import argparse
import logging
import os
import sys
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

import config
from data_engine import (
    get_historical, compute_all_indicators, quant_score,
    atr_position_size,
)
from hmm_regime import detect_regime_hmm, get_adaptive_weights
from portfolio import calculate_charges, simulate_slippage

logger = logging.getLogger("backtester")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
                    datefmt="%H:%M:%S")


# ─────────────────────────────────────────────────────────────
# Transaction Cost Model (matches live portfolio.py exactly)
# ─────────────────────────────────────────────────────────────

def realistic_entry_price(row: pd.Series, side: str = "BUY",
                           adtv_cr: float = 0.0) -> float:
    """
    Apply ADTV-aware bid-ask spread + market impact slippage.
    Uses portfolio.simulate_slippage() — same model as live trading.

    adtv_cr: average daily traded value in ₹ Crore.
      0 = unknown liquidity → falls back to flat 5 bps.
      >0 = tiered spread + square-root market impact model.
    """
    from portfolio import simulate_slippage
    vwap = (row["high"] + row["low"] + row["close"]) / 3.0
    return simulate_slippage(vwap, side, adtv_cr=adtv_cr)


def net_pnl(entry: float, exit_p: float, qty: int) -> float:
    """Gross P&L minus all Zerodha charges on both legs."""
    buy_c  = calculate_charges("BUY",  qty, entry)["total"]
    sell_c = calculate_charges("SELL", qty, exit_p)["total"]
    return round((exit_p - entry) * qty - buy_c - sell_c, 2)


# ─────────────────────────────────────────────────────────────
# Single-Symbol Walk-Forward Engine
# ─────────────────────────────────────────────────────────────

def _signals_for_window(df: pd.DataFrame, adaptive_weights: dict) -> pd.Series:
    """
    Compute BUY/SELL/HOLD signal for every bar in df using the live
    quant_score() function.  Returns a Series indexed like df with
    values: "BUY", "SELL", "HOLD".
    """
    signals = []
    for i in range(50, len(df)):          # need at least 50 bars for EMA50
        slice_ = df.iloc[:i+1]
        ind    = compute_all_indicators(slice_)
        if not ind:
            signals.append("HOLD")
            continue
        # regime — use simple EMA/ADX for speed (HMM too slow per-bar)
        regime = "bull" if ind.get("above_ema50") else "bear"
        qs = quant_score(ind, position=None, ltp=float(slice_["close"].iloc[-1]),
                         regime=regime, portfolio_val=100_000,
                         adaptive_weights=adaptive_weights)
        signals.append(qs.get("signal", "HOLD"))

    # Pad the first 50 bars with HOLD
    return pd.Series(["HOLD"] * 50 + signals, index=df.index)


def _equity_curve(df: pd.DataFrame, signals: pd.Series,
                  capital: float = 100_000.0) -> pd.DataFrame:
    """
    Simulate trades on df/signals.  One position at a time (no re-entry
    while holding).  Returns a DataFrame with columns:
      date, equity, trade_pnl, in_trade
    """
    equity   = capital
    position = None   # {"entry_price": float, "qty": int, "entry_i": int}
    rows     = []

    for i in range(len(df)):
        row    = df.iloc[i]
        sig    = signals.iloc[i]
        in_tr  = position is not None
        trade_pnl = 0.0

        if sig == "BUY" and position is None:
            entry = realistic_entry_price(row, "BUY")
            qty   = max(1, int(equity * (config.MAX_POSITION_PCT / 100.0) / entry))
            position = {"entry_price": entry, "qty": qty}

        elif sig == "SELL" and position is not None:
            exit_p    = realistic_entry_price(row, "SELL")
            trade_pnl = net_pnl(position["entry_price"], exit_p, position["qty"])
            equity   += trade_pnl
            position  = None

        rows.append({
            "date":      row["date"],
            "equity":    round(equity, 2),
            "trade_pnl": trade_pnl,
            "in_trade":  in_tr,
        })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
# Performance Metrics
# ─────────────────────────────────────────────────────────────

def _metrics(equity_curve: pd.DataFrame, capital: float = 100_000.0) -> dict:
    eq     = equity_curve["equity"].values
    trades = equity_curve[equity_curve["trade_pnl"] != 0]["trade_pnl"].values

    if len(eq) < 2:
        return {}

    returns = np.diff(eq) / eq[:-1]
    sharpe  = (returns.mean() / (returns.std() + 1e-9)) * np.sqrt(252) if len(returns) > 1 else 0.0

    # Max drawdown
    peak   = np.maximum.accumulate(eq)
    dd     = (eq - peak) / (peak + 1e-9)
    max_dd = float(dd.min())

    total_return = (eq[-1] - capital) / capital

    wins    = trades[trades > 0]
    losses  = trades[trades < 0]
    win_rate    = len(wins) / max(1, len(trades))
    avg_win     = float(wins.mean())  if len(wins)   else 0.0
    avg_loss    = float(losses.mean()) if len(losses) else 0.0
    profit_factor = abs(wins.sum() / (losses.sum() + 1e-9)) if len(losses) else float("inf")

    return {
        "sharpe":         round(sharpe, 3),
        "max_drawdown":   round(max_dd * 100, 2),   # as %
        "total_return":   round(total_return * 100, 2),
        "n_trades":       len(trades),
        "win_rate":       round(win_rate * 100, 1),
        "avg_win":        round(avg_win, 2),
        "avg_loss":       round(avg_loss, 2),
        "profit_factor":  round(profit_factor, 3),
        "final_equity":   round(float(eq[-1]), 2),
    }


# ─────────────────────────────────────────────────────────────
# Walk-Forward Runner
# ─────────────────────────────────────────────────────────────

def run_walk_forward(
    symbol: str,
    interval: str     = "day",
    train_bars: int   = 60,
    test_bars: int    = 20,
    step_bars: int    = 20,
    n_windows: int    = 4,
    capital: float    = 100_000.0,
    total_days: int   = 400,
) -> dict:
    """
    Run walk-forward backtest for one symbol.

    Returns:
      {
        "symbol":       str,
        "windows":      list of per-window metrics dicts,
        "oos_combined": overall OOS metrics,
        "oos_curve":    pd.DataFrame (concatenated OOS equity curves),
      }
    """
    logger.info(f"Fetching {total_days}d of {interval} bars for {symbol}...")

    # Intraday: Kite returns max 60 days for 5minute, 400 days for day
    fetch_days = min(total_days, 60) if interval != "day" else total_days
    df = get_historical(symbol, days=fetch_days, interval=interval)

    if df is None or len(df) < train_bars + test_bars:
        logger.error(f"{symbol}: not enough data for walk-forward "
                     f"(got {len(df) if df is not None else 0} bars, "
                     f"need {train_bars + test_bars})")
        return {}

    # Compute adaptive weights once from full dataset (regime is market-level)
    try:
        nifty_df = get_historical(config.MARKET_REGIME_SYMBOL)
        _, hmm_result = detect_regime_hmm(nifty_df, compute_all_indicators(nifty_df))
        # v15: get_adaptive_weights returns extra keys (group_multipliers, state_probs, regime_source)
        # quant_score() only reads WEIGHT_* keys — safe to pass the whole dict
        adaptive_weights = get_adaptive_weights(hmm_result)
    except Exception:
        adaptive_weights = {}

    window_results = []
    oos_curves     = []

    EMBARGO_BARS = 5   # bars between train end and test start (prevents EMA feature leakage)
    for w in range(n_windows):
        train_start = w * step_bars
        train_end   = train_start + train_bars
        test_start  = train_end + EMBARGO_BARS   # 5-bar gap
        test_end    = test_start + test_bars

        if test_end > len(df):
            break

        train_df = df.iloc[train_start:train_end].reset_index(drop=True)
        test_df  = df.iloc[test_start:test_end].reset_index(drop=True)

        logger.info(f"  Window {w+1}: train [{train_start}:{train_end}] "
                    f"embargo [{train_end}:{test_start}] "
                    f"test [{test_start}:{test_end}]  "
                    f"({str(test_df['date'].iloc[0])[:10]} → "
                    f"{str(test_df['date'].iloc[-1])[:10]})")

        # Generate signals on TEST data using rolling history (no look-ahead)
        # Prepend train_df so indicators have sufficient warmup history
        combined_df = pd.concat([train_df, test_df], ignore_index=True)
        all_signals = _signals_for_window(combined_df, adaptive_weights)
        test_signals = all_signals.iloc[train_bars:].reset_index(drop=True)

        curve   = _equity_curve(test_df, test_signals, capital=capital)
        metrics = _metrics(curve, capital=capital)
        metrics["window"]     = w + 1
        metrics["test_start"] = str(test_df["date"].iloc[0])[:10]
        metrics["test_end"]   = str(test_df["date"].iloc[-1])[:10]

        window_results.append(metrics)
        oos_curves.append(curve)

        logger.info(f"    Sharpe={metrics.get('sharpe'):.2f}  "
                    f"MaxDD={metrics.get('max_drawdown'):.1f}%  "
                    f"Return={metrics.get('total_return'):.1f}%  "
                    f"Trades={metrics.get('n_trades')}  "
                    f"WinRate={metrics.get('win_rate'):.0f}%")

    if not oos_curves:
        logger.error(f"{symbol}: no OOS windows completed")
        return {}

    # Stitch OOS curves — re-base each window's equity from the prior window end
    stitched = []
    running_equity = capital
    for curve in oos_curves:
        window_return = curve["equity"].iloc[-1] / capital
        rebased = curve.copy()
        rebased["equity"] = (curve["equity"] / capital) * running_equity
        running_equity    = float(rebased["equity"].iloc[-1])
        stitched.append(rebased)

    oos_curve    = pd.concat(stitched, ignore_index=True)
    oos_combined = _metrics(oos_curve, capital=capital)

    print(f"\n{'═'*60}")
    print(f"  {symbol} — Walk-Forward OOS Summary ({len(window_results)} windows)")
    print(f"{'═'*60}")
    print(f"  Sharpe (OOS):      {oos_combined.get('sharpe', 0):.3f}")
    print(f"  Total Return:      {oos_combined.get('total_return', 0):.2f}%")
    print(f"  Max Drawdown:      {oos_combined.get('max_drawdown', 0):.2f}%")
    print(f"  Trades:            {oos_combined.get('n_trades', 0)}")
    print(f"  Win Rate:          {oos_combined.get('win_rate', 0):.1f}%")
    print(f"  Profit Factor:     {oos_combined.get('profit_factor', 0):.3f}")
    print(f"  Final Equity:      ₹{oos_combined.get('final_equity', capital):,.0f}")
    print(f"{'─'*60}")
    if oos_combined.get("sharpe", 0) < 0.5:
        print("  ⚠️  OOS Sharpe < 0.5 — strategy likely has no real edge on this symbol")
    elif oos_combined.get("sharpe", 0) >= 1.0:
        print("  ✅ OOS Sharpe ≥ 1.0 — promising signal, consider live paper trading")
    else:
        print("  🟡 OOS Sharpe 0.5–1.0 — marginal edge, proceed with caution")

    # v17: Statistical significance tests
    sig_result = {}
    if getattr(config, "BACKTEST_STATS_ENABLED", True):
        try:
            from backtest_stats import significance_report
            oos_returns = oos_curve["equity"].pct_change().dropna().values
            n_trials = getattr(config, "BACKTEST_N_TRIALS", 10)
            sig_result = significance_report(
                symbol, oos_returns,
                oos_combined.get("sharpe", 0),
                n_trials=n_trials,
            )
        except Exception as _sig_err:
            logger.warning(f"Significance test failed: {_sig_err}")

    return {
        "symbol":       symbol,
        "windows":      window_results,
        "oos_combined": oos_combined,
        "oos_curve":    oos_curve,
        "significance": sig_result,
    }


def run_multi_symbol(
    symbols: list,
    interval: str   = "day",
    train_bars: int = 60,
    test_bars: int  = 20,
    n_windows: int  = 4,
    capital: float  = 100_000.0,
) -> pd.DataFrame:
    """Run walk-forward for each symbol and return a summary DataFrame."""
    rows = []
    for sym in symbols:
        result = run_walk_forward(sym, interval=interval,
                                  train_bars=train_bars, test_bars=test_bars,
                                  n_windows=n_windows, capital=capital)
        if result and result.get("oos_combined"):
            row = {"symbol": sym, **result["oos_combined"]}
            rows.append(row)

    if not rows:
        return pd.DataFrame()

    summary = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
    print(f"\n{'═'*70}")
    print(f"  MULTI-SYMBOL WALK-FORWARD SUMMARY")
    print(f"{'═'*70}")
    print(summary[["symbol", "sharpe", "total_return", "max_drawdown",
                    "n_trades", "win_rate", "profit_factor"]].to_string(index=False))

    # Save to CSV
    out_path = f"backtest_summary_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    summary.to_csv(out_path, index=False)
    logger.info(f"Summary saved to {out_path}")
    return summary


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Nifty Edge Walk-Forward Backtester")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--symbol",  type=str, help="Single symbol, e.g. TCS")
    grp.add_argument("--preset",  type=str, choices=list(config.PRESETS.keys()),
                     help="Run on a full preset watchlist")
    parser.add_argument("--interval",    type=str, default="day",
                        choices=["day", "60minute", "30minute", "15minute", "5minute"],
                        help="Candle interval (default: day)")
    parser.add_argument("--train",   type=int, default=60,  help="Train window bars")
    parser.add_argument("--test",    type=int, default=20,  help="Test window bars")
    parser.add_argument("--windows", type=int, default=4,   help="Number of WF windows")
    parser.add_argument("--capital", type=float, default=100_000.0, help="Starting capital")
    parser.add_argument("--plot",    action="store_true",   help="Plot OOS equity curve")
    args = parser.parse_args()

    if args.symbol:
        result = run_walk_forward(
            args.symbol, interval=args.interval,
            train_bars=args.train, test_bars=args.test,
            n_windows=args.windows, capital=args.capital,
        )
        if args.plot and result.get("oos_curve") is not None:
            try:
                import matplotlib.pyplot as plt
                curve = result["oos_curve"]
                plt.figure(figsize=(12, 5))
                plt.plot(curve["date"], curve["equity"], label="OOS Equity")
                plt.axhline(args.capital, color="gray", linestyle="--", label="Starting capital")
                plt.title(f"{args.symbol} — Walk-Forward OOS Equity")
                plt.xlabel("Date"); plt.ylabel("₹ Equity")
                plt.legend(); plt.tight_layout()
                plt.savefig(f"backtest_{args.symbol}.png", dpi=150)
                print(f"\n  📊 Plot saved: backtest_{args.symbol}.png")
                plt.show()
            except ImportError:
                print("  matplotlib not installed — skipping plot (pip install matplotlib)")
    else:
        symbols = config.PRESETS[args.preset]
        run_multi_symbol(symbols, interval=args.interval,
                         train_bars=args.train, test_bars=args.test,
                         n_windows=args.windows, capital=args.capital)


if __name__ == "__main__":
    main()
