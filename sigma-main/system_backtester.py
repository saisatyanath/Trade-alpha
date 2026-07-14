"""
system_backtester.py — NIFTY EDGE v28: True Replay-Based System Backtester

v27 limitation
──────────────
v27 reconstructed signals from bar data using simplified indicator logic.
It did NOT replay what the live arbiter actually decided — the full AI
consensus, ML quantile predictions, HMM state, IC-weighted factor scores,
and exact feature vectors were absent.

v28: TWO-MODE architecture
───────────────────────────
MODE 1 — REPLAY (preferred, requires live event logs from main.py v28+)
  Reads SIGNAL events logged by main.py v28 (arbiter_input source).
  Reconstructs the exact AnalysisResult the live arbiter saw, then runs
  the full arbiter pipeline: all 16 gates, Kelly sizing, TWAP fill
  simulation, complete NSE cost model.

MODE 2 — SYNTHETIC (fallback, no live logs needed)
  Uses data_engine.compute_all_indicators() — the same function as live —
  not a simplified copy. Walk-forward windows.

Auto-detection: selects replay if event log files exist, synthetic otherwise.

Usage
─────
  python system_backtester.py --mode replay --start 2025-01-01 --end 2025-03-31
  python system_backtester.py --mode synthetic --preset nifty50 --windows 8
  python system_backtester.py --preset nifty50 --windows 6 --save
"""

import argparse
import json
import logging
import os
from collections import defaultdict
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import config

logger = logging.getLogger("system_backtester")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

OUTPUT_DIR = Path(getattr(config, "SYSBT_OUTPUT_DIR", "system_backtest_results"))
OUTPUT_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────
# NSE Transaction Cost Model — Complete (8 components)
# ─────────────────────────────────────────────────────────────

NSE_COSTS = {
    "brokerage_rate":    0.0003,
    "brokerage_cap":     20.0,
    "stt_sell_rate":     0.001,
    "exchange_txn_rate": 0.0000345,
    "sebi_fee_per_cr":   10.0,
    "stamp_duty_buy":    0.00015,
    "gst_rate":          0.18,
    "ipft_per_cr":       1.0,
}


def compute_transaction_costs(side: str, qty: int, price: float, impact_bps: float = 0.0) -> dict:
    t            = qty * price
    brokerage    = min(t * NSE_COSTS["brokerage_rate"], NSE_COSTS["brokerage_cap"])
    exchange_txn = t * NSE_COSTS["exchange_txn_rate"]
    gst          = (brokerage + exchange_txn) * NSE_COSTS["gst_rate"]
    sebi         = (t / 1e7) * NSE_COSTS["sebi_fee_per_cr"]
    ipft         = (t / 1e7) * NSE_COSTS["ipft_per_cr"]
    stt          = t * NSE_COSTS["stt_sell_rate"]  if side == "SELL" else 0.0
    stamp        = t * NSE_COSTS["stamp_duty_buy"] if side == "BUY"  else 0.0
    impact_cost  = t * impact_bps / 10_000.0
    total        = brokerage + exchange_txn + gst + sebi + ipft + stt + stamp + impact_cost
    return {
        "brokerage":    round(brokerage, 2),    "exchange_txn": round(exchange_txn, 2),
        "gst":          round(gst, 2),          "sebi":         round(sebi, 4),
        "ipft":         round(ipft, 4),         "stt":          round(stt, 2),
        "stamp":        round(stamp, 2),        "impact":       round(impact_cost, 2),
        "total":        round(total, 2),
        "total_bps":    round(total / t * 10_000, 2) if t > 0 else 0.0,
    }


def simulate_twap_fill(symbol: str, side: str, qty: int, signal_price: float,
                       adv_shares: float, daily_vol: float) -> dict:
    try:
        from market_impact import get_impact_cost
        impact_bps = get_impact_cost(qty, signal_price, adv_shares, daily_vol)
    except Exception:
        participation = qty / max(adv_shares, 1)
        impact_bps = 0.142 * daily_vol * (participation ** 0.5) * 10_000
    spread_bps = NSE_COSTS["exchange_txn_rate"] * 10_000 * 2
    if side == "BUY":
        fill_price = signal_price * (1 + (impact_bps + spread_bps) / 10_000)
    else:
        fill_price = signal_price * (1 - (impact_bps + spread_bps) / 10_000)
    return {
        "avg_fill_price": round(fill_price, 2),
        "impact_bps":     round(impact_bps, 2),
        "slippage_bps":   round(abs(fill_price - signal_price) / signal_price * 10_000, 2),
    }


# ─────────────────────────────────────────────────────────────
# Sim Portfolio
# ─────────────────────────────────────────────────────────────

class SimPortfolio:
    def __init__(self, initial_cash: float):
        self.cash = initial_cash
        self.positions: dict = {}
        self.closed_trades: list = []
        self.cost_log: list = []

    @property
    def total_value(self) -> float:
        return self.cash + sum(p["qty"] * p.get("ltp", p["avg_price"]) for p in self.positions.values())

    def update_price(self, symbol: str, ltp: float):
        if symbol in self.positions:
            self.positions[symbol]["ltp"] = ltp

    def open(self, symbol: str, qty: int, fill_price: float, costs: dict, date_s: str) -> bool:
        if qty * fill_price + costs["total"] > self.cash:
            return False
        self.cash -= qty * fill_price + costs["total"]
        self.positions[symbol] = {"qty": qty, "avg_price": fill_price,
                                  "ltp": fill_price, "entry_date": date_s,
                                  "cost_basis": costs["total"]}
        self.cost_log.append({"side": "BUY", "symbol": symbol, **costs})
        return True

    def close(self, symbol: str, fill_price: float, costs: dict,
              reason: str, date_s: str) -> Optional[dict]:
        if symbol not in self.positions:
            return None
        pos = self.positions.pop(symbol)
        self.cash += pos["qty"] * fill_price - costs["total"]
        cost_total = pos["qty"] * pos["avg_price"] + pos["cost_basis"] + costs["total"]
        pnl = pos["qty"] * fill_price - cost_total
        trade = {"symbol": symbol, "qty": pos["qty"],
                 "entry_price": pos["avg_price"], "exit_price": fill_price,
                 "entry_date": pos["entry_date"], "exit_date": date_s,
                 "pnl_net": round(pnl, 2), "exit_reason": reason,
                 "costs_buy": pos["cost_basis"], "costs_sell": costs["total"],
                 "total_costs": round(pos["cost_basis"] + costs["total"], 2)}
        self.closed_trades.append(trade)
        self.cost_log.append({"side": "SELL", "symbol": symbol, **costs})
        return trade


# ─────────────────────────────────────────────────────────────
# Mock portfolio shim for arbiter gate checks
# ─────────────────────────────────────────────────────────────

class _MockPortfolio:
    """Thin shim so arbiter.execute() can run gate checks without live Kite calls."""
    def __init__(self, sim: SimPortfolio):
        self.positions   = sim.positions
        self.cash        = sim.cash
        self.total_value = sim.total_value

    def buy(self, *a, **kw):
        return {"ok": True, "trade": {"price": kw.get("ltp", 0), "qty": 1}}

    def sell(self, *a, **kw):
        return {"ok": True}


# ─────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────

def _kelly_fraction(ai_confidence: float, regime: str,
                    ml_pred_return: float = 0.0, ml_interval_width: float = 1.0) -> float:
    try:
        regime_mult = {"bull": 0.90, "range": 0.70, "bear": 0.30}.get(regime, 0.70)
        kelly_raw   = max(0, ai_confidence - 0.5) * 2
        f = kelly_raw * getattr(config, "KELLY_FRACTION", 0.25) * regime_mult
        return max(getattr(config, "MIN_KELLY_PCT", 0.01),
                   min(f, getattr(config, "MAX_KELLY_PCT", 0.15)))
    except Exception:
        return 0.05


def _exit_check(pos: dict, ltp: float) -> Optional[str]:
    move = (ltp - pos["avg_price"]) / pos["avg_price"] * 100
    if move <= -getattr(config, "STOP_LOSS_PCT", 2.0):
        return "STOP_LOSS"
    if move >= getattr(config, "TAKE_PROFIT_PCT", 5.0):
        return "TAKE_PROFIT"
    return None


# ─────────────────────────────────────────────────────────────
# MODE 1 — REPLAY
# ─────────────────────────────────────────────────────────────

def _build_ar_from_event(event: dict):
    """Reconstruct AnalysisResult from logged SIGNAL event (arbiter_input source)."""
    try:
        from arbiter import AnalysisResult
        d   = event.get("data", {})
        sym = event.get("sym", d.get("symbol", ""))
        return AnalysisResult(
            symbol            = sym,
            ltp               = float(d.get("ltp", 0)),
            change_pct        = float(d.get("change_pct", 0)),
            quant_signal      = d.get("signal", "HOLD"),
            quant_score       = float(d.get("score", 0)),
            quant_confidence  = float(d.get("quant_confidence", 0)),
            regime            = d.get("regime", "range"),
            ai_decision       = d.get("ai_decision", "HOLD"),
            ai_confidence     = float(d.get("confidence", 0)),
            ai_risk           = d.get("ai_risk", "HIGH"),
            ai_votes          = d.get("ai_votes", []),
            ml_pred_return    = float(d.get("ml_pred_return", 0)),
            ml_q10            = float(d.get("ml_q10", 0)),
            ml_q90            = float(d.get("ml_q90", 0)),
            ml_interval_width = float(d.get("ml_interval_width", 1.0)),
            stoch_rsi_k       = d.get("stoch_rsi_k"),
            obv_divergence    = d.get("obv_divergence"),
            candle_pattern    = d.get("candle_pattern"),
            sector            = d.get("sector", "OTHER"),
            ws_age_sec        = float(d.get("ws_age_sec", 0)),
            candle_closed     = bool(d.get("candle_closed", True)),
            ic_score          = float(d.get("ic_score", 0)),
        )
    except Exception as e:
        logger.debug(f"AR reconstruction failed: {e}")
        return None


def run_replay(start_date: date, end_date: date, initial_cash: float) -> tuple:
    from event_log import replay_range

    portfolio    = SimPortfolio(initial_cash)
    all_trades:  list = []
    cost_summary = defaultdict(float)
    n_signals = n_replayed = 0

    daily_signals: dict = defaultdict(list)
    for event in replay_range(start_date, end_date):
        if (event.get("type") == "SIGNAL"
                and event.get("data", {}).get("source") == "arbiter_input"):
            daily_signals[event.get("ts", "")[:10]].append(event)
            n_signals += 1

    if not daily_signals:
        m = {"error": "no_replay_signals", "n_signals": 0,
             "hint": "Run main.py v28+ to generate event logs first."}
        return m, [], {}

    current = start_date
    while current <= end_date:
        date_str       = current.isoformat()
        current_prices: dict = {}
        sector_counts:  dict = {}

        for event in daily_signals.get(date_str, []):
            ar = _build_ar_from_event(event)
            if ar is None:
                continue
            n_replayed += 1
            ltp = ar.ltp
            sym = ar.symbol
            portfolio.update_price(sym, ltp)
            current_prices[sym] = ltp

            # Exit check
            if sym in portfolio.positions:
                reason = _exit_check(portfolio.positions[sym], ltp)
                if reason:
                    fill  = simulate_twap_fill(sym, "SELL", portfolio.positions[sym]["qty"], ltp, 500_000, 0.015)
                    costs = compute_transaction_costs("SELL", portfolio.positions[sym]["qty"],
                                                     fill["avg_fill_price"], fill["impact_bps"])
                    t = portfolio.close(sym, fill["avg_fill_price"], costs, reason, date_str)
                    if t:
                        t["mode"] = "replay"; all_trades.append(t)
                    continue

            if sym in portfolio.positions:
                continue

            # Full arbiter gate check (read-only — side effects intercepted by MockPortfolio)
            try:
                var_breach = False
                try:
                    from risk_engine import compute_portfolio_var
                    vr = compute_portfolio_var(portfolio.positions, current_prices)
                    var_breach = bool((vr or {}).get("var_breach", False))
                except Exception:
                    pass
                from arbiter import execute as arbiter_execute
                decision = arbiter_execute(
                    analysis=ar, portfolio=_MockPortfolio(portfolio),
                    current_prices=current_prices, var_breach=var_breach,
                    sector_counts=sector_counts,
                )
            except Exception as e:
                logger.debug(f"arbiter replay [{sym}]: {e}")
                continue

            if decision.action != "BUY":
                continue

            f   = _kelly_fraction(ar.ai_confidence, ar.regime, ar.ml_pred_return, ar.ml_interval_width)
            qty = max(1, int(portfolio.total_value * f / ltp))
            try:
                from data_engine import get_historical
                hist = get_historical(sym, days=30)
                adv  = float(hist["volume"].mean()) if hist is not None else 500_000
                vol  = float(hist["close"].pct_change().std()) if hist is not None else 0.015
            except Exception:
                adv, vol = 500_000, 0.015

            fill  = simulate_twap_fill(sym, "BUY", qty, ltp, adv, vol)
            costs = compute_transaction_costs("BUY", qty, fill["avg_fill_price"], fill["impact_bps"])
            if portfolio.open(sym, qty, fill["avg_fill_price"], costs, date_str):
                sector_counts[ar.sector] = sector_counts.get(ar.sector, 0) + 1

        current += timedelta(days=1)

    # EOD flat remaining
    for sym, pos in list(portfolio.positions.items()):
        ltp   = pos.get("ltp", pos["avg_price"])
        fill  = simulate_twap_fill(sym, "SELL", pos["qty"], ltp, 500_000, 0.015)
        costs = compute_transaction_costs("SELL", pos["qty"], fill["avg_fill_price"], fill["impact_bps"])
        t = portfolio.close(sym, fill["avg_fill_price"], costs, "PERIOD_END", end_date.isoformat())
        if t:
            t["mode"] = "replay"; all_trades.append(t)

    for c in portfolio.cost_log:
        for k in ["brokerage","exchange_txn","gst","sebi","stt","stamp","impact","ipft"]:
            cost_summary[k] += c.get(k, 0.0)

    metrics = _compute_metrics(all_trades, cost_summary)
    metrics.update({"mode": "replay", "n_signals": n_signals, "n_replayed": n_replayed,
                    "coverage_pct": round(n_replayed / n_signals * 100, 1) if n_signals else 0})
    return metrics, all_trades, dict(cost_summary)


# ─────────────────────────────────────────────────────────────
# MODE 2 — SYNTHETIC
# ─────────────────────────────────────────────────────────────

def _fetch_bars(symbol: str, days: int) -> Optional[pd.DataFrame]:
    try:
        from data_engine import get_historical
        df = get_historical(symbol, days=days + 10)
        if df is None or len(df) < 20:
            return None
        if "date" in df.columns:
            df = df.set_index("date")
        df.index = pd.to_datetime(df.index)
        return df.sort_index()
    except Exception as e:
        logger.warning(f"fetch_bars {symbol}: {e}"); return None


def _build_synthetic_signal(df: pd.DataFrame, idx: int) -> dict:
    """Uses data_engine.compute_all_indicators() — same code path as live."""
    if idx < 20:
        return {"quant_signal": "HOLD", "ai_decision": "HOLD",
                "ai_confidence": 0.0, "ltp": float(df["close"].iloc[idx])}
    try:
        from data_engine import compute_all_indicators, quant_score
        window = df.iloc[max(0, idx - 120): idx + 1].copy()
        window = compute_all_indicators(window)
        if window is None or len(window) == 0:
            raise ValueError("empty")
        row    = window.iloc[-1]
        score, reason = quant_score(row)
        signal = ("BUY"  if score >= getattr(config, "SCORE_BUY_THRESHOLD",  2) else
                  "SELL" if score <= getattr(config, "SCORE_SELL_THRESHOLD", -2) else "HOLD")
        close  = float(df["close"].iloc[idx])
        prev   = float(df["close"].iloc[max(0, idx - 1)])
        return {"quant_signal": signal, "ai_decision": signal,
                "ai_confidence": min(0.55 + abs(score) * 0.05, 0.90) if signal != "HOLD" else 0.40,
                "change_pct": (close / prev - 1) * 100 if prev else 0.0,
                "ltp": close, "quant_score": score, "regime": "range"}
    except Exception as e:
        logger.debug(f"synthetic signal: {e}")
        close = float(df["close"].iloc[idx])
        return {"quant_signal": "HOLD", "ai_decision": "HOLD",
                "ai_confidence": 0.0, "ltp": close, "change_pct": 0.0}


def run_synthetic(symbols: list, windows: int, train_days: int,
                  test_days: int, initial_cash: float) -> tuple:
    logger.info(f"Synthetic walk-forward: {len(symbols)} symbols, {windows} windows")
    all_trades:  list = []
    cost_summary = defaultdict(float)

    for symbol in symbols:
        df = _fetch_bars(symbol, days=windows * test_days + train_days + 20)
        if df is None or len(df) < 40:
            continue
        adv = float(df["volume"].mean()) if "volume" in df else 500_000
        vol = float(df["close"].pct_change().std()) if "close" in df else 0.015

        for w in range(windows):
            n    = len(df)
            te   = n - (windows - w - 1) * test_days
            ts_  = max(0, te - test_days)
            tr_s = max(0, ts_ - train_days)
            if ts_ <= tr_s + 10:
                continue

            test_df   = df.iloc[ts_:te]
            portfolio = SimPortfolio(initial_cash)

            for i in range(1, len(test_df)):
                row    = test_df.iloc[i]
                date_s = str(test_df.index[i])[:10]
                ltp    = float(row["close"])
                portfolio.update_price(symbol, ltp)

                if symbol in portfolio.positions:
                    reason = _exit_check(portfolio.positions[symbol], ltp)
                    if reason:
                        fill  = simulate_twap_fill(symbol, "SELL",
                                    portfolio.positions[symbol]["qty"], ltp, adv, vol)
                        costs = compute_transaction_costs("SELL",
                                    portfolio.positions[symbol]["qty"],
                                    fill["avg_fill_price"], fill["impact_bps"])
                        t = portfolio.close(symbol, fill["avg_fill_price"], costs, reason, date_s)
                        if t:
                            t.update({"window": w+1, "mode": "synthetic"}); all_trades.append(t)
                        continue

                if symbol in portfolio.positions:
                    continue

                combined_idx = min(tr_s + (ts_ - tr_s) + i, len(df) - 1)
                sig = _build_synthetic_signal(df, combined_idx)

                if sig["quant_signal"] != "BUY":
                    continue
                if sig.get("ai_confidence", 0) < getattr(config, "MIN_CONFIDENCE", 0.55):
                    continue

                f   = _kelly_fraction(sig["ai_confidence"], sig.get("regime", "range"))
                qty = max(1, int(portfolio.total_value * f / ltp))

                fill  = simulate_twap_fill(symbol, "BUY", qty, ltp, adv, vol)
                costs = compute_transaction_costs("BUY", qty, fill["avg_fill_price"], fill["impact_bps"])
                portfolio.open(symbol, qty, fill["avg_fill_price"], costs, date_s)

            for sym, pos in list(portfolio.positions.items()):
                ltp2  = pos.get("ltp", pos["avg_price"])
                fill  = simulate_twap_fill(sym, "SELL", pos["qty"], ltp2, adv, vol)
                costs = compute_transaction_costs("SELL", pos["qty"],
                            fill["avg_fill_price"], fill["impact_bps"])
                t = portfolio.close(sym, fill["avg_fill_price"], costs, "EOD_FLAT",
                                    str(test_df.index[-1])[:10])
                if t:
                    t.update({"window": w+1, "mode": "synthetic"}); all_trades.append(t)

            for c in portfolio.cost_log:
                for k in ["brokerage","exchange_txn","gst","sebi","stt","stamp","impact","ipft"]:
                    cost_summary[k] += c.get(k, 0.0)

    metrics = _compute_metrics(all_trades, cost_summary)
    metrics["mode"] = "synthetic"
    return metrics, all_trades, dict(cost_summary)


# ─────────────────────────────────────────────────────────────
# Metrics + Save
# ─────────────────────────────────────────────────────────────

def _compute_metrics(trades: list, cost_summary: dict) -> dict:
    if not trades:
        return {"error": "no_trades", "n_trades": 0}
    pnls    = [t["pnl_net"] for t in trades]
    costs   = sum(t.get("total_costs", 0) for t in trades)
    wins    = [p for p in pnls if p > 0]
    loss    = [p for p in pnls if p <= 0]
    cum     = np.cumsum(pnls)
    max_dd  = float(np.min(cum - np.maximum.accumulate(cum)))
    sharpe  = (float(np.mean(pnls) / np.std(pnls)) * np.sqrt(252 / max(1, len(pnls) / 252))
               if np.std(pnls) > 0 else 0.0)
    turn    = sum(t["qty"] * (t["entry_price"] + t["exit_price"]) for t in trades)
    return {
        "n_trades":      len(trades),
        "net_pnl":       round(sum(pnls), 2),
        "total_costs":   round(costs, 2),
        "win_rate":      round(len(wins) / len(pnls), 3),
        "avg_win":       round(float(np.mean(wins)), 2) if wins else 0,
        "avg_loss":      round(float(np.mean(loss)), 2) if loss else 0,
        "profit_factor": round(sum(wins) / -sum(loss), 2) if loss and sum(loss) != 0 else 0,
        "max_drawdown":  round(max_dd, 2),
        "sharpe_ratio":  round(sharpe, 2),
        "avg_cost_bps":  round(costs / turn * 10_000, 2) if turn > 0 else 0,
        "cost_breakdown": {k: round(v, 2) for k, v in cost_summary.items()},
    }


def _save(metrics: dict, trades: list, costs: dict):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if trades:
        pd.DataFrame(trades).to_csv(OUTPUT_DIR / f"trades_{ts}.csv", index=False)
    with open(OUTPUT_DIR / f"metrics_summary_{ts}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    if costs:
        pd.DataFrame([costs]).to_csv(OUTPUT_DIR / f"cost_breakdown_{ts}.csv", index=False)
    logger.info(f"Results saved → {OUTPUT_DIR}/")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="NIFTY EDGE v28 — System Backtester")
    parser.add_argument("--mode",        choices=["replay","synthetic","auto"], default="auto")
    parser.add_argument("--start",       default=None)
    parser.add_argument("--end",         default=None)
    parser.add_argument("--symbol",      default=None)
    parser.add_argument("--preset",      default=None)
    parser.add_argument("--windows",     type=int,   default=getattr(config,"SYSBT_DEFAULT_WINDOWS",6))
    parser.add_argument("--train-days",  type=int,   default=getattr(config,"SYSBT_TRAIN_DAYS",60))
    parser.add_argument("--test-days",   type=int,   default=getattr(config,"SYSBT_TEST_DAYS",20))
    parser.add_argument("--cash",        type=float, default=getattr(config,"DEMO_CASH",100_000))
    parser.add_argument("--save",        action="store_true")
    parser.add_argument("--full-report", action="store_true")
    args = parser.parse_args()

    symbols = ([args.symbol.upper()] if args.symbol else
               config.PRESETS.get(args.preset, []) if args.preset and hasattr(config,"PRESETS") else
               getattr(config,"UNIVERSE",["RELIANCE","TCS","INFY","HDFCBANK","ICICIBANK"]))

    mode = args.mode
    if mode == "auto":
        log_dir  = Path("logs")
        has_logs = log_dir.exists() and any(log_dir.glob("events_*.ndjson*"))
        mode     = "replay" if has_logs else "synthetic"
        logger.info(f"Auto → '{mode}' (event logs {'found' if has_logs else 'not found'})")

    if mode == "replay":
        start = date.fromisoformat(args.start) if args.start else date.today() - timedelta(days=90)
        end   = date.fromisoformat(args.end)   if args.end   else date.today()
        result = run_replay(start, end, args.cash)
        if isinstance(result, tuple):
            metrics, trades, costs = result
        else:
            metrics, trades, costs = result, [], {}
    else:
        metrics, trades, costs = run_synthetic(
            symbols, args.windows, args.train_days, args.test_days, args.cash)

    print("\n" + "="*60)
    print(f"  NIFTY EDGE v28 — BACKTEST [{metrics.get('mode','').upper()}]")
    print("="*60)
    for k, v in metrics.items():
        if k != "cost_breakdown":
            print(f"  {k:<24} {v}")
    print("\n  Cost Breakdown (₹):")
    for k, v in metrics.get("cost_breakdown", {}).items():
        print(f"    {k:<18} {v:>10.2f}")
    print("="*60)

    if args.full_report and trades:
        print("\nFull Trade List:")
        print(pd.DataFrame(trades).to_string(index=False))

    if args.save:
        _save(metrics, trades, costs)


if __name__ == "__main__":
    main()
