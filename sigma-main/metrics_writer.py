"""
metrics_writer.py — NIFTY EDGE v15: Prometheus Metrics Bridge

Design principle: ZERO performance impact on the trading bot.
  • Called once per scan cycle, AFTER all trading decisions are made.
  • Single atomic file write (os.replace) — no network, no locks, no threads.
  • If this fails for any reason, the exception is caught and logged;
    the trading loop NEVER halts because of metrics.

The companion metrics_exporter.py runs as a separate process and reads
this file on every Prometheus scrape (~15s interval). No shared memory.

Snapshot file: metrics_snapshot.json (written atomically via .tmp)
"""

import json
import logging
import os
import time
from datetime import datetime, date
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

SNAPSHOT_FILE = Path(__file__).parent / "metrics_snapshot.json"
_scan_start_time: float = 0.0


def mark_scan_start():
    """Call at the very beginning of scan_symbols(). Records wall-clock start."""
    global _scan_start_time
    _scan_start_time = time.perf_counter()


def write_scan_metrics(
    results:          list,
    portfolio,
    regime:           str,
    hmm_result:       Optional[dict],
    var_result:       Optional[dict],
    current_prices:   dict,
    kill_switch:      bool,
    symbols_scanned:  int,
    kelly_fraction:   float = 0.0,
    corr_gate_blocks: int   = 0,
    live_sharpe:      float = 0.0,
    live_sortino:     float = 0.0,
    max_drawdown_pct: float = 0.0,
    macro_regime:     str   = "unknown",
    macro_size_mult:  float = 1.0,
    exec_quality:     Optional[dict] = None,   # v23: execution latency SLA
) -> None:
    """
    Write one metrics snapshot after the scan completes.

    All parameters are already computed by the scan loop — we just
    collect and serialise them. No new computation happens here.
    Total overhead: one JSON serialise + one file rename ≈ 0.1–0.5 ms.
    """
    try:
        elapsed = time.perf_counter() - _scan_start_time if _scan_start_time else 0.0

        # ── Portfolio metrics ──────────────────────────────────
        invested = sum(
            p.get("avg_price", 0) * p.get("qty", 0)
            for p in portfolio.positions.values()
        )
        sells = [t for t in portfolio.trades if t.get("action") == "SELL"]
        net_pnl = sum(float(t.get("net_pnl", 0) or 0) for t in sells)
        wins = [t for t in sells if float(t.get("net_pnl", 0) or 0) > 0]
        win_rate = len(wins) / max(1, len(sells))

        # ── Signal metrics across all scanned symbols ──────────
        buy_signals  = sum(1 for r in results if r.get("quant_signal") == "BUY")
        sell_signals = sum(1 for r in results if r.get("quant_signal") == "SELL")
        hold_signals = sum(1 for r in results if r.get("quant_signal") == "HOLD")
        avg_ml_conf  = (
            sum(r.get("ml_confidence", 0) for r in results) / len(results)
            if results else 0.0
        )
        avg_ic_score = (
            sum(abs(r.get("ic_score", 0)) for r in results) / len(results)
            if results else 0.0
        )
        avg_quant_score = (
            sum(abs(r.get("quant_score", 0)) for r in results) / len(results)
            if results else 0.0
        )

        # ── HMM state probabilities ────────────────────────────
        hmm_probs = {"bull": 0.34, "range": 0.33, "bear": 0.33}
        hmm_reliable = False
        if hmm_result:
            hmm_probs = hmm_result.get("state_probs", hmm_probs)
            hmm_reliable = hmm_result.get("meta", {}).get("reliable", False)

        # ── VaR ───────────────────────────────────────────────
        var_pct = 0.0
        cvar_pct = 0.0
        if var_result:
            pv = portfolio.cash + invested
            var_pct  = var_result.get("historical_var", 0) / max(pv, 1) * 100
            cvar_pct = var_result.get("cvar", 0) / max(pv, 1) * 100

        # ── Per-symbol alpha scores (top 20 for label cardinality) ─
        per_symbol = []
        for r in sorted(results, key=lambda x: -abs(x.get("quant_score", 0)))[:20]:
            per_symbol.append({
                "symbol":       r["symbol"],
                "quant_score":  round(r.get("quant_score", 0), 4),
                "ml_conf":      round(r.get("ml_confidence", 0), 4),
                "ic_score":     round(r.get("ic_score", 0), 4),
                "signal":       r.get("quant_signal", "HOLD"),
            })

        snapshot = {
            "ts":              datetime.now().isoformat(),
            "scan_ts_unix":    time.time(),
            # Timing
            "scan_duration_sec":  round(elapsed, 3),
            "symbols_scanned":    symbols_scanned,
            # Portfolio
            "cash":               round(portfolio.cash, 2),
            "invested":           round(invested, 2),
            "total_equity":       round(portfolio.cash + invested, 2),
            "open_positions":     len(portfolio.positions),
            "net_pnl":            round(net_pnl, 2),
            "win_rate":           round(win_rate, 4),
            "trade_count":        len(sells),
            # Signals
            "signals_buy":        buy_signals,
            "signals_sell":       sell_signals,
            "signals_hold":       hold_signals,
            "avg_ml_confidence":  round(avg_ml_conf, 4),
            "avg_ic_score":       round(avg_ic_score, 4),
            "avg_quant_score":    round(avg_quant_score, 4),
            # Regime
            "regime":             regime,
            "hmm_p_bull":         round(hmm_probs.get("bull", 0), 4),
            "hmm_p_range":        round(hmm_probs.get("range", 0), 4),
            "hmm_p_bear":         round(hmm_probs.get("bear", 0), 4),
            "hmm_reliable":       int(hmm_reliable),
            # Risk
            "var_pct":            round(var_pct, 4),
            "cvar_pct":           round(cvar_pct, 4),
            "kill_switch":        int(kill_switch),
            # v19 additions: Kelly, correlation gate, live performance, macro
            "kelly_fraction":     round(kelly_fraction, 4),
            "corr_gate_blocks":   int(corr_gate_blocks),
            "live_sharpe":        round(live_sharpe, 4),
            "live_sortino":       round(live_sortino, 4),
            "max_drawdown_pct":   round(max_drawdown_pct, 4),
            "macro_regime":       macro_regime,
            "macro_size_mult":    round(macro_size_mult, 4),
            # v23: execution latency SLA (P50/P99 order-to-fill)
            "exec_p50_latency_ms":  round(float((exec_quality or {}).get("p50_latency_ms", 0.0)), 1),
            "exec_p99_latency_ms":  round(float((exec_quality or {}).get("p99_latency_ms", 0.0)), 1),
            "exec_sla_breach_pct":  round(float((exec_quality or {}).get("sla_breach_pct",  0.0)), 1),
            "exec_latency_sla_ms":  float((exec_quality or {}).get("latency_sla_ms", 500.0)),
            "exec_n_timed_fills":   int((exec_quality or {}).get("n_timed_fills", 0)),
            # Per-symbol
            "per_symbol":         per_symbol,
        }

        # Atomic write: write to .tmp then rename
        tmp = str(SNAPSHOT_FILE) + ".tmp"
        with open(tmp, "w") as f:
            json.dump(snapshot, f, separators=(",", ":"))
        os.replace(tmp, SNAPSHOT_FILE)

        logger.debug(f"Metrics snapshot written in {elapsed:.3f}s — "
                     f"{symbols_scanned} symbols, "
                     f"B/S/H={buy_signals}/{sell_signals}/{hold_signals}")

    except Exception as e:
        # NEVER raise — metrics must never break the trading loop
        logger.warning(f"metrics_writer: write failed (non-fatal): {e}")
