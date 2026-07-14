"""
trade_journal.py — NIFTY EDGE v12: Persistent Trade Analytics Engine

Tracks every trade with full context (signals, regime, confluence score)
and computes rolling performance metrics the bot can use to self-tune:

  - Per-symbol win rates → avoid repeatedly losing symbols
  - Per-regime performance → detect if bull/bear/range filters are working
  - Signal attribution → which confluence components predicted winners
  - Rolling Sharpe / Sortino / Calmar (30-trade window)
  - Auto-blacklist: symbols with >3 consecutive losses in last 20 trades

All data is persisted to trade_journal.json and trades_audit.csv.
Can be printed with: python trade_journal.py --report
"""

import csv
import hashlib
import json
import logging
import os
from datetime import datetime, date
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

JOURNAL_FILE   = "trade_journal.json"
AUDIT_CSV_FILE = "trades_audit.csv"
_AUDIT_FIELDS  = [
    "id", "timestamp", "symbol", "side", "entry_price", "exit_price",
    "qty", "net_pnl", "regime", "signal_source", "prev_hash", "row_hash",
]


def _last_audit_hash() -> str:
    """Return SHA-256 hash of the last row in the audit CSV, or GENESIS if empty."""
    if not os.path.exists(AUDIT_CSV_FILE):
        return "GENESIS"
    try:
        with open(AUDIT_CSV_FILE, newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return "GENESIS"
        return rows[-1].get("row_hash", "GENESIS")
    except Exception:
        return "GENESIS"


def _append_audit_row(record: dict) -> str:
    """
    Append one row to the tamper-evident audit CSV.
    Each row includes:
      prev_hash : SHA-256 of the previous row (or GENESIS)
      row_hash  : SHA-256 of this row's canonical content + prev_hash

    Tampering with any historical row breaks all subsequent hashes.
    Returns the row_hash written.
    """
    prev_hash = _last_audit_hash()
    row = {
        "id":            record.get("id", ""),
        "timestamp":     record.get("timestamp", datetime.now().isoformat()),
        "symbol":        record.get("symbol", ""),
        "side":          "SELL",   # journal records closed trades (exit side)
        "entry_price":   record.get("entry_price", ""),
        "exit_price":    record.get("exit_price", ""),
        "qty":           record.get("qty", ""),
        "net_pnl":       record.get("net_pnl", ""),
        "regime":        record.get("regime", ""),
        "signal_source": record.get("signal_source", ""),
        "prev_hash":     prev_hash,
    }
    canonical = "|".join(str(row[k]) for k in _AUDIT_FIELDS if k != "row_hash")
    row_hash  = hashlib.sha256(canonical.encode()).hexdigest()
    row["row_hash"] = row_hash

    file_exists = os.path.exists(AUDIT_CSV_FILE)
    with open(AUDIT_CSV_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_AUDIT_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    return row_hash


def verify_audit_chain() -> dict:
    """
    Walk the entire audit CSV and verify hash chain integrity.
    Returns {"ok": bool, "broken_at_row": int|None, "total_rows": int}.
    """
    if not os.path.exists(AUDIT_CSV_FILE):
        return {"ok": True, "broken_at_row": None, "total_rows": 0}
    try:
        with open(AUDIT_CSV_FILE, newline="") as f:
            rows = list(csv.DictReader(f))
    except Exception as e:
        return {"ok": False, "broken_at_row": None, "total_rows": 0, "error": str(e)}

    prev_hash = "GENESIS"
    for i, row in enumerate(rows):
        canonical = "|".join(str(row.get(k, "")) for k in _AUDIT_FIELDS if k != "row_hash")
        expected  = hashlib.sha256(canonical.encode()).hexdigest()
        if row.get("row_hash") != expected:
            return {"ok": False, "broken_at_row": i + 1, "total_rows": len(rows)}
        if row.get("prev_hash") != prev_hash:
            return {"ok": False, "broken_at_row": i + 1, "total_rows": len(rows)}
        prev_hash = row["row_hash"]
    return {"ok": True, "broken_at_row": None, "total_rows": len(rows)}


# ─────────────────────────────────────────────────────────────
# Journal Schema
# ─────────────────────────────────────────────────────────────

def _empty_journal() -> dict:
    return {
        "trades":          [],          # list of trade records
        "blacklist":       {},          # symbol → blacklisted_until (ISO date)
        "symbol_stats":    {},          # symbol → {wins, losses, total_pnl}
        "regime_stats":    {},          # regime → {wins, losses}
        "signal_stats":    {},          # signal_source → {wins, losses}
        "last_updated":    "",
    }


def _load() -> dict:
    if not os.path.exists(JOURNAL_FILE):
        return _empty_journal()
    try:
        with open(JOURNAL_FILE) as f:
            data = json.load(f)
        # Ensure keys exist (backwards compat)
        for k, v in _empty_journal().items():
            data.setdefault(k, v)
        return data
    except Exception as e:
        logger.error(f"Journal load error: {e}")
        return _empty_journal()


def _save(journal: dict):
    journal["last_updated"] = datetime.now().isoformat()
    try:
        with open(JOURNAL_FILE, "w") as f:
            json.dump(journal, f, indent=2, default=str)
    except Exception as e:
        logger.error(f"Journal save error: {e}")


# ─────────────────────────────────────────────────────────────
# Record a closed trade
# ─────────────────────────────────────────────────────────────

def record_closed_trade(
    symbol:           str,
    entry_price:      float,
    exit_price:       float,
    qty:              int,
    net_pnl:          float,
    regime:           str,
    signal_source:    str,
    confluence_score: Optional[float] = None,
    confluence_band:  Optional[str]   = None,
    hold_bars:        int = 0,
) -> None:
    """
    Called by portfolio.sell() (via hook in v12) after every closed trade.
    Enriches the trade record with context then updates running stats.
    """
    journal = _load()
    won = net_pnl > 0

    record = {
        "id":               len(journal["trades"]) + 1,
        "timestamp":        datetime.now().isoformat(),
        "symbol":           symbol,
        "entry_price":      entry_price,
        "exit_price":       exit_price,
        "qty":              qty,
        "net_pnl":          round(net_pnl, 2),
        "pnl_pct":          round((exit_price - entry_price) / entry_price * 100, 3),
        "won":              won,
        "regime":           regime,
        "signal_source":    signal_source,
        "confluence_score": confluence_score,
        "confluence_band":  confluence_band,
        "hold_bars":        hold_bars,
    }

    journal["trades"].append(record)

    # ── Symbol stats ────────────────────────────────────────
    ss = journal["symbol_stats"].setdefault(symbol, {"wins": 0, "losses": 0, "total_pnl": 0.0, "streak": 0})
    ss["total_pnl"] = round(ss["total_pnl"] + net_pnl, 2)
    if won:
        ss["wins"]   += 1
        ss["streak"]  = max(0, ss.get("streak", 0)) + 1
    else:
        ss["losses"] += 1
        ss["streak"]  = min(0, ss.get("streak", 0)) - 1

    # ── Regime stats ─────────────────────────────────────────
    rs = journal["regime_stats"].setdefault(regime, {"wins": 0, "losses": 0, "total_pnl": 0.0})
    rs["total_pnl"] = round(rs["total_pnl"] + net_pnl, 2)
    rs["wins" if won else "losses"] += 1

    # ── Signal source stats ──────────────────────────────────
    gs = journal["signal_stats"].setdefault(signal_source, {"wins": 0, "losses": 0, "total_pnl": 0.0})
    gs["total_pnl"] = round(gs["total_pnl"] + net_pnl, 2)
    gs["wins" if won else "losses"] += 1

    # ── Auto-blacklist: ≥3 consecutive losses ────────────────
    streak = ss.get("streak", 0)
    if streak <= -3:
        until = date.today().isoformat()
        journal["blacklist"][symbol] = until
        logger.warning(f"🚫 AUTO-BLACKLIST: {symbol} has {abs(streak)} consecutive losses → blacklisted today")
        try:
            from alerts import alert
            alert(f"🚫 Auto-blacklist: {symbol} ({abs(streak)} consecutive losses). Skipping today.", "WARN")
        except Exception:
            pass
    elif symbol in journal["blacklist"] and won:
        # Clear blacklist on a win
        del journal["blacklist"][symbol]
        logger.info(f"✅ Blacklist cleared for {symbol} after winning trade")

    _save(journal)
    # v27: append to tamper-evident hash-chained audit CSV
    _append_audit_row(record)
    logger.info(f"Journal: {'+' if won else '-'} {symbol} P&L=₹{net_pnl:+,.0f} regime={regime} "
                f"streak={ss['streak']} conf={confluence_score}")


# ─────────────────────────────────────────────────────────────
# Blacklist Check
# ─────────────────────────────────────────────────────────────

def is_blacklisted(symbol: str) -> bool:
    """Returns True if symbol is currently blacklisted (today)."""
    journal = _load()
    until = journal["blacklist"].get(symbol)
    if not until:
        return False
    # Blacklist is day-scoped: clears automatically next trading day
    if until == date.today().isoformat():
        return True
    # Expired — clean up
    del journal["blacklist"][symbol]
    _save(journal)
    return False


# ─────────────────────────────────────────────────────────────
# Rolling Performance Metrics
# ─────────────────────────────────────────────────────────────

def compute_rolling_metrics(n: int = 30) -> dict:
    """
    Compute rolling performance metrics over last `n` closed trades.

    Returns:
      win_rate        : %
      avg_win         : ₹
      avg_loss        : ₹
      profit_factor   : gross wins / gross losses
      sharpe          : annualised Sharpe (daily returns proxy)
      sortino         : annualised Sortino
      max_drawdown    : % of peak equity
      expectancy      : avg P&L per trade (₹)
      best_regime     : regime with highest win rate
      worst_symbol    : symbol with most losses
    """
    journal = _load()
    trades  = [t for t in journal["trades"] if "net_pnl" in t][-n:]

    result = {
        "n_trades":       len(trades),
        "win_rate":       0.0,
        "avg_win":        0.0,
        "avg_loss":       0.0,
        "profit_factor":  0.0,
        "sharpe":         0.0,
        "sortino":        0.0,
        "max_drawdown":   0.0,
        "expectancy":     0.0,
        "best_regime":    None,
        "worst_symbol":   None,
    }

    if len(trades) < 3:
        return result

    pnls  = np.array([t["net_pnl"] for t in trades])
    wins  = pnls[pnls > 0]
    losses = pnls[pnls < 0]

    result["win_rate"]      = round(len(wins) / len(pnls) * 100, 1)
    result["avg_win"]       = round(float(np.mean(wins)),  2) if len(wins)   else 0.0
    result["avg_loss"]      = round(float(np.mean(losses)), 2) if len(losses) else 0.0
    result["expectancy"]    = round(float(np.mean(pnls)), 2)
    result["profit_factor"] = round(
        abs(float(np.sum(wins))) / max(abs(float(np.sum(losses))), 1), 3
    )

    # Sharpe (assume 1 trade/day proxy)
    if np.std(pnls, ddof=1) > 0:
        result["sharpe"]  = round(float(np.mean(pnls) / np.std(pnls, ddof=1) * np.sqrt(252)), 3)

    # Sortino (downside deviation only)
    downside = np.std(losses, ddof=1) if len(losses) > 1 else 1
    if downside > 0:
        result["sortino"] = round(float(np.mean(pnls) / downside * np.sqrt(252)), 3)

    # Max drawdown on cumulative P&L curve
    cum = np.cumsum(pnls)
    peak = np.maximum.accumulate(cum)
    dd   = (cum - peak) / (peak + 1e-9)
    result["max_drawdown"] = round(float(-np.min(dd) * 100), 2)

    # Best regime by win rate
    rs = journal["regime_stats"]
    best_wr, best_reg = 0.0, None
    for reg, stats in rs.items():
        total = stats["wins"] + stats["losses"]
        if total >= 3:
            wr = stats["wins"] / total
            if wr > best_wr:
                best_wr, best_reg = wr, reg
    result["best_regime"] = best_reg

    # Worst symbol by consecutive losses
    ss = journal["symbol_stats"]
    worst_sym, worst_streak = None, 0
    for sym, stats in ss.items():
        streak = stats.get("streak", 0)
        if streak < worst_streak:
            worst_streak, worst_sym = streak, sym
    result["worst_symbol"] = worst_sym

    return result


# ─────────────────────────────────────────────────────────────
# Print Performance Report
# ─────────────────────────────────────────────────────────────

def print_performance_report(n: int = 30):
    """Print a formatted performance report to stdout."""
    metrics = compute_rolling_metrics(n)
    journal = _load()

    print(f"\n{'═'*60}")
    print(f"  📊 NIFTY EDGE v12 — Performance Report (last {n} trades)")
    print(f"{'═'*60}")
    print(f"  Trades:          {metrics['n_trades']}")
    print(f"  Win Rate:        {metrics['win_rate']:.1f}%")
    print(f"  Avg Win:         ₹{metrics['avg_win']:>+9,.0f}")
    print(f"  Avg Loss:        ₹{metrics['avg_loss']:>+9,.0f}")
    print(f"  Profit Factor:   {metrics['profit_factor']:.2f}")
    print(f"  Expectancy:      ₹{metrics['expectancy']:>+9,.0f} per trade")
    print(f"  Sharpe:          {metrics['sharpe']:.3f}")
    print(f"  Sortino:         {metrics['sortino']:.3f}")
    print(f"  Max Drawdown:    {metrics['max_drawdown']:.2f}%")

    if metrics["best_regime"]:
        print(f"\n  ✅ Best regime:  {metrics['best_regime'].upper()}")
    if metrics["worst_symbol"]:
        print(f"  ⚠️  Worst symbol: {metrics['worst_symbol']}")

    # Blacklist
    bl = journal.get("blacklist", {})
    if bl:
        print(f"\n  🚫 Blacklisted:  {', '.join(bl.keys())}")

    # Regime breakdown
    rs = journal.get("regime_stats", {})
    if rs:
        print(f"\n  Regime breakdown:")
        for reg, stats in sorted(rs.items()):
            total = stats["wins"] + stats["losses"]
            if total > 0:
                wr = stats["wins"] / total * 100
                print(f"    {reg:<8} → {wr:.0f}% wr ({stats['wins']}W/{stats['losses']}L) "
                      f"P&L=₹{stats['total_pnl']:+,.0f}")

    print(f"{'═'*60}\n")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="NIFTY EDGE v12 Trade Journal")
    parser.add_argument("--report", action="store_true", help="Print performance report")
    parser.add_argument("--n",      type=int, default=30, help="Rolling window (trades)")
    parser.add_argument("--clear-blacklist", action="store_true", help="Clear all blacklisted symbols")
    args = parser.parse_args()

    if args.report:
        print_performance_report(n=args.n)
    elif args.clear_blacklist:
        j = _load()
        cleared = list(j["blacklist"].keys())
        j["blacklist"] = {}
        _save(j)
        print(f"Cleared blacklist: {cleared}")
    else:
        parser.print_help()


# ─────────────────────────────────────────────────────────────
# Fix 4: PnL Attribution Report
# ─────────────────────────────────────────────────────────────

def pnl_attribution_report(top_n: int = 15) -> dict:
    """
    Correlate signal scores at entry time with trade outcomes.

    For each closed trade that has signal_scores recorded:
      - quant_score at entry vs net_pnl
      - ml_confidence at entry vs net_pnl
      - ic_score at entry vs net_pnl

    Returns Spearman rank correlation for each score type.
    Prints a human-readable summary.

    If < 10 trades with attribution data, returns empty dict.
    """
    import json, os
    import numpy as np
    from scipy.stats import spearmanr

    try:
        journal_path = os.path.join(os.path.dirname(__file__), "trade_journal.json")
        with open(journal_path) as f:
            data = json.load(f)
    except Exception:
        data = {}

    trades = [
        t for t in data.get("trades", [])
        if t.get("action") == "SELL" and t.get("signal_scores") and t.get("net_pnl") is not None
    ]

    if len(trades) < 10:
        print(f"  Attribution: only {len(trades)} trades with signal data (need ≥10)")
        return {}

    net_pnls     = np.array([float(t["net_pnl"]) for t in trades])
    quant_scores = np.array([float(t["signal_scores"].get("quant_score", 0)) for t in trades])
    ml_confs     = np.array([float(t["signal_scores"].get("ml_confidence", 0)) for t in trades])
    ic_scores    = np.array([float(t["signal_scores"].get("ic_score", 0)) for t in trades])

    def safe_spearman(x, y):
        try:
            r, p = spearmanr(x, y)
            return round(float(r), 4), round(float(p), 4)
        except Exception:
            return 0.0, 1.0

    r_quant, p_quant = safe_spearman(quant_scores, net_pnls)
    r_ml,    p_ml    = safe_spearman(ml_confs,     net_pnls)
    r_ic,    p_ic    = safe_spearman(ic_scores,     net_pnls)

    # Bucket analysis: top-tercile signals vs bottom-tercile
    def tercile_pnl(scores, pnls):
        if len(scores) < 6:
            return 0.0, 0.0
        thresh_hi = np.percentile(scores, 67)
        thresh_lo = np.percentile(scores, 33)
        hi_pnl = pnls[scores >= thresh_hi].mean() if (scores >= thresh_hi).sum() else 0.0
        lo_pnl = pnls[scores <= thresh_lo].mean() if (scores <= thresh_lo).sum() else 0.0
        return round(float(hi_pnl), 2), round(float(lo_pnl), 2)

    q_hi, q_lo = tercile_pnl(quant_scores, net_pnls)
    m_hi, m_lo = tercile_pnl(ml_confs,     net_pnls)
    i_hi, i_lo = tercile_pnl(ic_scores,    net_pnls)

    result = {
        "n_trades":      len(trades),
        "quant_score":   {"spearman_r": r_quant, "p_value": p_quant, "hi_pnl": q_hi, "lo_pnl": q_lo},
        "ml_confidence": {"spearman_r": r_ml,    "p_value": p_ml,    "hi_pnl": m_hi, "lo_pnl": m_lo},
        "ic_score":      {"spearman_r": r_ic,     "p_value": p_ic,    "hi_pnl": i_hi, "lo_pnl": i_lo},
    }

    print(f"\n{'═'*62}")
    print(f"  P&L Attribution Report — {len(trades)} trades with signal data")
    print(f"{'═'*62}")
    print(f"  {'Signal':<16}  {'Spearman r':>11}  {'p-value':>8}  {'Top-¹⁄₃ P&L':>12}  {'Bot-¹⁄₃ P&L':>12}")
    print(f"  {'-'*60}")
    for name, d in [("Quant Score", result["quant_score"]),
                    ("ML Confidence", result["ml_confidence"]),
                    ("IC Score", result["ic_score"])]:
        r_str   = f"{d['spearman_r']:+.3f}"
        sig_str = "✅" if d["p_value"] < 0.05 else ("⚠️" if d["p_value"] < 0.10 else "❌")
        print(f"  {name:<16}  {r_str:>11}  {d['p_value']:>8.3f}  "
              f"₹{d['hi_pnl']:>10,.0f}  ₹{d['lo_pnl']:>10,.0f}  {sig_str}")
    print(f"  Note: Spearman r > 0 = signal predicts profits. p < 0.05 = statistically significant.")
    print(f"{'═'*62}\n")

    return result
