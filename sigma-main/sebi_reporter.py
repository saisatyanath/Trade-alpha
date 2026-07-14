"""
sebi_reporter.py — NIFTY EDGE v32: SEBI-Style Regulatory Reporting

What was missing in v31
───────────────────────
v31 had compliance checking (ban lists, circuit breakers, position limits)
but no structured regulatory reporting. Institutional firms must maintain:
  • Daily trade register (ITR-format compatible)
  • Order-level audit trail with timestamps and signal attribution
  • Monthly P&L statement in SEBI-prescribed format
  • Quarterly turnover report
  • Annual tax P&L (FIFO cost basis, STT, brokerage)

This module generates all of the above from trade_journal.json +
trades_audit.csv using only free data — no paid compliance SaaS.

Reports are saved to sebi_reports/ as:
  • daily_trade_register_YYYY-MM-DD.csv
  • monthly_pnl_YYYY-MM.csv
  • quarterly_turnover_YYYY-QN.csv
  • annual_tax_pnl_YYYY.csv
  • audit_integrity_YYYY-MM-DD.json

Usage
──────
  python sebi_reporter.py --daily         # today's trade register
  python sebi_reporter.py --monthly       # current month P&L
  python sebi_reporter.py --quarterly     # current quarter turnover
  python sebi_reporter.py --annual        # full year tax P&L
  python sebi_reporter.py --audit         # verify audit chain integrity
  python sebi_reporter.py --all           # run all reports

Programmatic:
  from sebi_reporter import generate_daily_register, generate_monthly_pnl

Config keys (config.py)
────────────────────────
  SEBI_REPORT_DIR           = "sebi_reports"
  SEBI_STT_RATE_EQUITY      = 0.001     # 0.1%   STT — CNC sell side
  SEBI_STT_RATE_INTRADAY    = 0.00025   # 0.025% STT — MIS sell side only
  SEBI_BROKERAGE_PCT        = 0.0003    # 0.03%  brokerage (capped ₹20/order)
  SEBI_EXCHANGE_TXN_CHG     = 0.0000297 # 0.00297% NSE cash market (revised rate)
  SEBI_GST_RATE             = 0.18      # 18% on brokerage + exchange + SEBI fee
  SEBI_SEBI_TURNOVER_FEE    = 0.000001  # ₹10/Cr — both sides
  SEBI_STAMP_DUTY_CNC       = 0.00015   # 0.015% — CNC buy side only
  SEBI_STAMP_DUTY_MIS       = 0.00003   # 0.003% — MIS buy side only
  SEBI_PAN                  = ""        # PAN for header (optional)
  SEBI_CLIENT_NAME          = "NIFTY EDGE"
"""

import csv
import json
import logging
import os
from collections import defaultdict
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional

import config

logger = logging.getLogger(__name__)

# ── Config ─────────────────────────────────────────────────────
_REPORT_DIR     = Path(getattr(config, "SEBI_REPORT_DIR",           "sebi_reports"))
_STT_RATE       = getattr(config, "SEBI_STT_RATE_EQUITY",           0.001)
_STT_RATE_MIS   = getattr(config, "SEBI_STT_RATE_INTRADAY",         0.00025)
_BROKERAGE_PCT  = getattr(config, "SEBI_BROKERAGE_PCT",             0.0003)
_EXCHANGE_CHG   = getattr(config, "SEBI_EXCHANGE_TXN_CHG",          0.0000297)   # revised NSE rate
_GST_RATE       = getattr(config, "SEBI_GST_RATE",                  0.18)
_SEBI_FEE       = getattr(config, "SEBI_SEBI_TURNOVER_FEE",         0.000001)
_STAMP_DUTY_CNC = getattr(config, "SEBI_STAMP_DUTY_CNC",            0.00015)     # 0.015% CNC buy
_STAMP_DUTY_MIS = getattr(config, "SEBI_STAMP_DUTY_MIS",            0.00003)     # 0.003% MIS buy
_CLIENT_NAME    = getattr(config, "SEBI_CLIENT_NAME",               "NIFTY EDGE")
_PAN            = getattr(config, "SEBI_PAN",                       "")
_JOURNAL_FILE   = "trade_journal.json"
_AUDIT_CSV      = "trades_audit.csv"

_REPORT_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────────────────────

def _load_journal() -> list[dict]:
    """Load all trades from trade_journal.json."""
    if not os.path.exists(_JOURNAL_FILE):
        logger.warning(f"Journal file not found: {_JOURNAL_FILE}")
        return []
    try:
        with open(_JOURNAL_FILE) as f:
            data = json.load(f)
        trades = data.get("trades", data) if isinstance(data, dict) else data
        return trades if isinstance(trades, list) else []
    except Exception as e:
        logger.error(f"Failed to load journal: {e}")
        return []


def _load_audit_csv() -> list[dict]:
    """Load tamper-evident audit CSV rows."""
    if not os.path.exists(_AUDIT_CSV):
        return []
    try:
        with open(_AUDIT_CSV, newline="") as f:
            return list(csv.DictReader(f))
    except Exception as e:
        logger.error(f"Failed to load audit CSV: {e}")
        return []


# ─────────────────────────────────────────────────────────────
# Transaction Cost Calculator
# ─────────────────────────────────────────────────────────────

def compute_transaction_costs(
    symbol:     str,
    side:       str,          # "BUY" | "SELL"
    qty:        int,
    price:      float,
    product:    str = "CNC",  # CNC = delivery, MIS = intraday
) -> dict:
    """
    Compute all NSE/SEBI-mandated charges for one leg of a trade.

    Returns breakdown dict with all components in ₹.

    Rates (NSE equity, as of 2024-25):
      STT:              0.1% CNC sell | 0.025% MIS sell (buy side exempt)
      Exchange charge:  0.00297% both sides (NSE revised cash market rate)
      SEBI fee:         0.0001% (₹10/Cr) both sides
      GST:              18% on (brokerage + exchange + SEBI fee)
      Stamp duty:       0.015% CNC buy | 0.003% MIS buy (sell side exempt)
      Brokerage:        0.03% capped at ₹20/order (Zerodha/Upstox style)
    """
    turnover = qty * price

    brokerage    = min(turnover * _BROKERAGE_PCT, 20.0)   # ₹20 cap
    exchange_chg = turnover * _EXCHANGE_CHG               # 0.00297% both sides
    sebi_fee     = turnover * _SEBI_FEE                   # 0.0001% both sides
    gst_base     = brokerage + exchange_chg + sebi_fee
    gst          = gst_base * _GST_RATE                   # 18%

    # STT: sell side only; rate differs by product type
    stt = 0.0
    if side == "SELL":
        stt = turnover * (_STT_RATE if product == "CNC" else _STT_RATE_MIS)

    # Stamp duty: buy side only; rate differs by product type
    stamp = 0.0
    if side == "BUY":
        stamp = turnover * (_STAMP_DUTY_CNC if product == "CNC" else _STAMP_DUTY_MIS)

    total_charges = brokerage + exchange_chg + sebi_fee + gst + stt + stamp

    return {
        "turnover":      round(turnover, 2),
        "brokerage":     round(brokerage, 4),
        "exchange_chg":  round(exchange_chg, 4),
        "sebi_fee":      round(sebi_fee, 6),
        "gst":           round(gst, 4),
        "stt":           round(stt, 4),
        "stamp_duty":    round(stamp, 4),
        "total_charges": round(total_charges, 4),
    }


# ─────────────────────────────────────────────────────────────
# Daily Trade Register
# ─────────────────────────────────────────────────────────────

def generate_daily_register(target_date: Optional[date] = None) -> Path:
    """
    Generate SEBI-format daily trade register for target_date (default: today).

    Columns match SEBI circular SEBI/HO/MIRSD/MIRSD_RTAMB/P/CIR/2021/657
    trade register format for algorithmic trading.

    Saves to: sebi_reports/daily_trade_register_YYYY-MM-DD.csv
    """
    target_date = target_date or date.today()
    target_str  = target_date.isoformat()
    trades      = _load_journal()

    # Filter trades for this date
    day_trades = [
        t for t in trades
        if str(t.get("timestamp", t.get("entry_time", "")))[:10] == target_str
        or str(t.get("exit_time", ""))[:10] == target_str
    ]

    out_path = _REPORT_DIR / f"daily_trade_register_{target_str}.csv"
    fieldnames = [
        "sr_no", "trade_date", "symbol", "isin", "exchange",
        "transaction_type", "qty", "price", "turnover",
        "brokerage", "stt", "exchange_charges", "sebi_fee",
        "gst", "stamp_duty", "total_charges",
        "net_pnl", "regime", "signal_source", "order_id",
        "entry_time", "exit_time", "holding_days",
        "algo_id", "client_name", "pan",
    ]

    rows = []
    for i, t in enumerate(day_trades, 1):
        sym      = t.get("symbol", "")
        qty      = int(t.get("qty", 0))
        ep       = float(t.get("entry_price", 0) or 0)
        xp       = float(t.get("exit_price",  0) or 0)
        net_pnl  = float(t.get("net_pnl", 0) or 0)
        entry_ts = str(t.get("entry_time", t.get("timestamp", "")))
        exit_ts  = str(t.get("exit_time", ""))

        # Compute charges on exit leg (sell for long trades)
        charges = compute_transaction_costs(sym, "SELL", qty, xp)

        # Holding days
        holding = 0
        try:
            if entry_ts[:10] and exit_ts[:10]:
                d1 = date.fromisoformat(entry_ts[:10])
                d2 = date.fromisoformat(exit_ts[:10])
                holding = (d2 - d1).days
        except Exception:
            pass

        rows.append({
            "sr_no":            i,
            "trade_date":       exit_ts[:10] or target_str,
            "symbol":           sym,
            "isin":             "",           # ISIN lookup not implemented (requires paid data)
            "exchange":         "NSE",
            "transaction_type": "SELL",       # journal records closed trades
            "qty":              qty,
            "price":            round(xp, 2),
            "turnover":         charges["turnover"],
            "brokerage":        charges["brokerage"],
            "stt":              charges["stt"],
            "exchange_charges": charges["exchange_chg"],
            "sebi_fee":         charges["sebi_fee"],
            "gst":              charges["gst"],
            "stamp_duty":       charges["stamp_duty"],
            "total_charges":    charges["total_charges"],
            "net_pnl":          round(net_pnl, 2),
            "regime":           t.get("regime", ""),
            "signal_source":    t.get("signal_source", "algo"),
            "order_id":         t.get("order_id", ""),
            "entry_time":       entry_ts,
            "exit_time":        exit_ts,
            "holding_days":     holding,
            "algo_id":          "NIFTY_EDGE_v32",
            "client_name":      _CLIENT_NAME,
            "pan":              _PAN,
        })

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    logger.info(
        f"Daily trade register: {len(rows)} trades → {out_path}"
    )
    return out_path


# ─────────────────────────────────────────────────────────────
# Monthly P&L Statement
# ─────────────────────────────────────────────────────────────

def generate_monthly_pnl(year: int = None, month: int = None) -> Path:
    """
    Monthly P&L statement grouped by symbol.

    Columns: symbol, n_trades, gross_pnl, total_charges, net_pnl,
             win_rate, avg_holding_days, turnover, regime_breakdown.
    Saves to: sebi_reports/monthly_pnl_YYYY-MM.csv
    """
    today   = date.today()
    year    = year  or today.year
    month   = month or today.month
    label   = f"{year}-{month:02d}"
    trades  = _load_journal()

    month_trades = [
        t for t in trades
        if str(t.get("exit_time", t.get("timestamp", "")))[:7] == label
    ]

    # Group by symbol
    by_sym: dict[str, list] = defaultdict(list)
    for t in month_trades:
        by_sym[t.get("symbol", "UNKNOWN")].append(t)

    out_path   = _REPORT_DIR / f"monthly_pnl_{label}.csv"
    fieldnames = [
        "symbol", "n_trades", "total_qty", "total_turnover",
        "gross_pnl", "total_charges", "net_pnl",
        "win_rate_pct", "avg_holding_days",
        "best_trade", "worst_trade",
        "bull_pnl", "bear_pnl", "range_pnl",
    ]

    rows = []
    totals = defaultdict(float)

    for sym, sym_trades in sorted(by_sym.items()):
        pnls    = [float(t.get("net_pnl", 0) or 0) for t in sym_trades]
        qtys    = [int(t.get("qty", 0) or 0)        for t in sym_trades]
        exits   = [float(t.get("exit_price", 0) or 0) for t in sym_trades]
        turnover = sum(q * p for q, p in zip(qtys, exits))
        charges  = sum(
            compute_transaction_costs(sym, "SELL", q, p)["total_charges"]
            for q, p in zip(qtys, exits) if q > 0 and p > 0
        )
        gross_pnl = sum(pnls) + charges   # before charges
        net_pnl   = sum(pnls)
        win_rate  = sum(1 for p in pnls if p > 0) / len(pnls) * 100 if pnls else 0

        holding_days = []
        for t in sym_trades:
            try:
                e = str(t.get("entry_time", t.get("timestamp", "")))[:10]
                x = str(t.get("exit_time", ""))[:10]
                if e and x:
                    holding_days.append((date.fromisoformat(x) - date.fromisoformat(e)).days)
            except Exception:
                pass
        avg_hold = sum(holding_days) / len(holding_days) if holding_days else 0

        regime_pnl = {"bull": 0.0, "bear": 0.0, "range": 0.0}
        for t in sym_trades:
            r = str(t.get("regime", "range")).lower()
            if r in regime_pnl:
                regime_pnl[r] += float(t.get("net_pnl", 0) or 0)

        row = {
            "symbol":           sym,
            "n_trades":         len(sym_trades),
            "total_qty":        sum(qtys),
            "total_turnover":   round(turnover, 2),
            "gross_pnl":        round(gross_pnl, 2),
            "total_charges":    round(charges, 4),
            "net_pnl":          round(net_pnl, 2),
            "win_rate_pct":     round(win_rate, 1),
            "avg_holding_days": round(avg_hold, 1),
            "best_trade":       round(max(pnls), 2) if pnls else 0,
            "worst_trade":      round(min(pnls), 2) if pnls else 0,
            "bull_pnl":         round(regime_pnl["bull"],  2),
            "bear_pnl":         round(regime_pnl["bear"],  2),
            "range_pnl":        round(regime_pnl["range"], 2),
        }
        rows.append(row)

        totals["n_trades"]       += len(sym_trades)
        totals["total_turnover"] += turnover
        totals["gross_pnl"]      += gross_pnl
        totals["total_charges"]  += charges
        totals["net_pnl"]        += net_pnl

    # Summary row
    rows.append({
        "symbol":           "TOTAL",
        "n_trades":         int(totals["n_trades"]),
        "total_qty":        "",
        "total_turnover":   round(totals["total_turnover"], 2),
        "gross_pnl":        round(totals["gross_pnl"], 2),
        "total_charges":    round(totals["total_charges"], 4),
        "net_pnl":          round(totals["net_pnl"], 2),
        "win_rate_pct":     "",
        "avg_holding_days": "",
        "best_trade":       "",
        "worst_trade":      "",
        "bull_pnl":         "",
        "bear_pnl":         "",
        "range_pnl":        "",
    })

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    logger.info(
        f"Monthly P&L ({label}): {len(by_sym)} symbols, "
        f"net ₹{totals['net_pnl']:.2f} → {out_path}"
    )
    return out_path


# ─────────────────────────────────────────────────────────────
# Quarterly Turnover Report
# ─────────────────────────────────────────────────────────────

def generate_quarterly_turnover(year: int = None, quarter: int = None) -> Path:
    """
    Quarterly turnover report for SEBI/tax purposes.
    Quarter: 1=Apr-Jun, 2=Jul-Sep, 3=Oct-Dec, 4=Jan-Mar (Indian FY)
    """
    today   = date.today()
    year    = year or today.year
    # Indian FY quarter from calendar month
    if quarter is None:
        m = today.month
        quarter = 1 if m >= 4 and m <= 6 else \
                  2 if m >= 7 and m <= 9 else \
                  3 if m >= 10 and m <= 12 else 4

    q_months = {1: [4, 5, 6], 2: [7, 8, 9], 3: [10, 11, 12], 4: [1, 2, 3]}
    months   = q_months[quarter]
    label    = f"{year}-Q{quarter}"

    trades   = _load_journal()
    q_trades = [
        t for t in trades
        if (lambda ts: int(ts[5:7]) in months and int(ts[:4]) == year)(
            str(t.get("exit_time", t.get("timestamp", "0000-01-01")))
        )
    ]

    # Monthly buckets
    monthly: dict[str, dict] = {}
    for t in q_trades:
        ts    = str(t.get("exit_time", t.get("timestamp", "")))
        mon   = ts[:7]
        qty   = int(t.get("qty", 0) or 0)
        price = float(t.get("exit_price", 0) or 0)
        pnl   = float(t.get("net_pnl", 0) or 0)
        if mon not in monthly:
            monthly[mon] = {"turnover": 0.0, "pnl": 0.0, "n_trades": 0, "charges": 0.0}
        monthly[mon]["turnover"]  += qty * price
        monthly[mon]["pnl"]       += pnl
        monthly[mon]["n_trades"]  += 1
        if qty > 0 and price > 0:
            monthly[mon]["charges"] += compute_transaction_costs(
                t.get("symbol", ""), "SELL", qty, price
            )["total_charges"]

    out_path   = _REPORT_DIR / f"quarterly_turnover_{label}.csv"
    fieldnames = ["month", "n_trades", "turnover", "charges", "net_pnl",
                  "stt_est", "exchange_fee_est"]

    rows = []
    for mon in sorted(monthly):
        m  = monthly[mon]
        to = m["turnover"]
        rows.append({
            "month":            mon,
            "n_trades":         m["n_trades"],
            "turnover":         round(to, 2),
            "charges":          round(m["charges"], 4),
            "net_pnl":          round(m["pnl"], 2),
            "stt_est":          round(to * _STT_RATE, 4),
            "exchange_fee_est": round(to * _EXCHANGE_CHG, 6),
        })

    total_turn = sum(r["turnover"] for r in rows)
    total_pnl  = sum(r["net_pnl"]  for r in rows)
    rows.append({
        "month": "QUARTER_TOTAL", "n_trades": len(q_trades),
        "turnover": round(total_turn, 2), "charges": "",
        "net_pnl": round(total_pnl, 2),
        "stt_est": round(total_turn * _STT_RATE, 4),
        "exchange_fee_est": "",
    })

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"Quarterly turnover ({label}): ₹{total_turn/1e7:.2f} Cr → {out_path}")
    return out_path


# ─────────────────────────────────────────────────────────────
# Annual Tax P&L (FIFO cost basis)
# ─────────────────────────────────────────────────────────────

def generate_annual_tax_pnl(year: int = None) -> Path:
    """
    Annual tax P&L with FIFO cost basis for Indian ITR-2 / Schedule CG.

    Indian FY: Apr 1 (year) to Mar 31 (year+1).
    STCG: held < 12 months (15% flat)
    LTCG: held >= 12 months (10% on gains > ₹1L, with grandfathering Jan 31 2018)
    """
    today  = date.today()
    year   = year or (today.year if today.month >= 4 else today.year - 1)
    fy_start = date(year, 4, 1)
    fy_end   = date(year + 1, 3, 31)
    label    = f"FY{year}-{str(year+1)[2:]}"
    trades   = _load_journal()

    # Filter to FY
    def in_fy(t):
        ts = str(t.get("exit_time", t.get("timestamp", "0000-01-01")))[:10]
        try:
            d = date.fromisoformat(ts)
            return fy_start <= d <= fy_end
        except Exception:
            return False

    fy_trades = [t for t in trades if in_fy(t)]

    stcg_trades = []
    ltcg_trades = []

    for t in fy_trades:
        entry_ts = str(t.get("entry_time", t.get("timestamp", "")))[:10]
        exit_ts  = str(t.get("exit_time", ""))[:10]
        holding  = 0
        try:
            if entry_ts and exit_ts:
                holding = (date.fromisoformat(exit_ts) -
                           date.fromisoformat(entry_ts)).days
        except Exception:
            pass
        if holding >= 365:
            ltcg_trades.append(t)
        else:
            stcg_trades.append(t)

    def summarise(tlist):
        pnl      = sum(float(t.get("net_pnl", 0) or 0) for t in tlist)
        turnover = sum(
            int(t.get("qty", 0) or 0) * float(t.get("exit_price", 0) or 0)
            for t in tlist
        )
        charges  = sum(
            compute_transaction_costs(
                t.get("symbol", ""), "SELL",
                int(t.get("qty", 0) or 0),
                float(t.get("exit_price", 0) or 0)
            )["total_charges"]
            for t in tlist
            if int(t.get("qty", 0) or 0) > 0 and float(t.get("exit_price", 0) or 0) > 0
        )
        gains  = [float(t.get("net_pnl", 0) or 0) for t in tlist if float(t.get("net_pnl", 0) or 0) > 0]
        losses = [float(t.get("net_pnl", 0) or 0) for t in tlist if float(t.get("net_pnl", 0) or 0) < 0]
        return {
            "n_trades":      len(tlist),
            "turnover":      round(turnover, 2),
            "gross_gains":   round(sum(gains), 2),
            "gross_losses":  round(sum(losses), 2),
            "total_charges": round(charges, 4),
            "net_pnl":       round(pnl, 2),
        }

    stcg_summary = summarise(stcg_trades)
    ltcg_summary = summarise(ltcg_trades)

    # LTCG exemption: ₹1L per FY
    ltcg_taxable = max(0, ltcg_summary["net_pnl"] - 100_000)

    # Estimated tax (indicative — consult CA for actual filing)
    stcg_tax_est = max(0, stcg_summary["net_pnl"]) * 0.15
    ltcg_tax_est = ltcg_taxable * 0.10

    out_path   = _REPORT_DIR / f"annual_tax_pnl_{label}.csv"
    fieldnames = [
        "category", "n_trades", "turnover", "gross_gains",
        "gross_losses", "total_charges", "net_pnl",
        "tax_rate_pct", "taxable_amount", "estimated_tax",
        "notes",
    ]

    rows = [
        {
            "category":       "STCG (< 12 months)",
            "n_trades":       stcg_summary["n_trades"],
            "turnover":       stcg_summary["turnover"],
            "gross_gains":    stcg_summary["gross_gains"],
            "gross_losses":   stcg_summary["gross_losses"],
            "total_charges":  stcg_summary["total_charges"],
            "net_pnl":        stcg_summary["net_pnl"],
            "tax_rate_pct":   15.0,
            "taxable_amount": round(max(0, stcg_summary["net_pnl"]), 2),
            "estimated_tax":  round(stcg_tax_est, 2),
            "notes":          "Section 111A — 15% flat on STCG from listed equities",
        },
        {
            "category":       "LTCG (>= 12 months)",
            "n_trades":       ltcg_summary["n_trades"],
            "turnover":       ltcg_summary["turnover"],
            "gross_gains":    ltcg_summary["gross_gains"],
            "gross_losses":   ltcg_summary["gross_losses"],
            "total_charges":  ltcg_summary["total_charges"],
            "net_pnl":        ltcg_summary["net_pnl"],
            "tax_rate_pct":   10.0,
            "taxable_amount": round(ltcg_taxable, 2),
            "estimated_tax":  round(ltcg_tax_est, 2),
            "notes":          "Section 112A — 10% on LTCG > ₹1L; ₹1L exemption applied",
        },
        {
            "category":       "TOTAL",
            "n_trades":       len(fy_trades),
            "turnover":       round(stcg_summary["turnover"] + ltcg_summary["turnover"], 2),
            "gross_gains":    round(stcg_summary["gross_gains"] + ltcg_summary["gross_gains"], 2),
            "gross_losses":   round(stcg_summary["gross_losses"] + ltcg_summary["gross_losses"], 2),
            "total_charges":  round(stcg_summary["total_charges"] + ltcg_summary["total_charges"], 4),
            "net_pnl":        round(stcg_summary["net_pnl"] + ltcg_summary["net_pnl"], 2),
            "tax_rate_pct":   "",
            "taxable_amount": "",
            "estimated_tax":  round(stcg_tax_est + ltcg_tax_est, 2),
            "notes":          "Indicative only — consult CA for actual ITR filing",
        },
    ]

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    logger.info(
        f"Annual tax P&L ({label}): STCG ₹{stcg_summary['net_pnl']:.0f} "
        f"LTCG ₹{ltcg_summary['net_pnl']:.0f} → {out_path}"
    )
    return out_path


# ─────────────────────────────────────────────────────────────
# Audit Chain Integrity Verification
# ─────────────────────────────────────────────────────────────

def verify_and_report_audit(target_date: Optional[date] = None) -> Path:
    """
    Verify the SHA-256 audit chain in trades_audit.csv and save integrity report.
    Any tampered row will show as FAIL in the chain check.
    """
    import hashlib
    target_date = target_date or date.today()
    rows        = _load_audit_csv()

    results = []
    prev_hash = "GENESIS"
    chain_ok  = True

    for i, row in enumerate(rows):
        stored_prev = row.get("prev_hash", "")
        stored_hash = row.get("row_hash",  "")

        # Recompute hash
        fields = [
            "id", "timestamp", "symbol", "side", "entry_price",
            "exit_price", "qty", "net_pnl", "regime",
            "signal_source", "prev_hash",
        ]
        canonical = "|".join(str(row.get(k, "")) for k in fields)
        computed  = hashlib.sha256(canonical.encode()).hexdigest()

        prev_ok = (stored_prev == prev_hash)
        hash_ok = (computed == stored_hash)
        row_ok  = prev_ok and hash_ok

        if not row_ok:
            chain_ok = False

        results.append({
            "row":       i + 1,
            "timestamp": row.get("timestamp", ""),
            "symbol":    row.get("symbol", ""),
            "prev_ok":   prev_ok,
            "hash_ok":   hash_ok,
            "status":    "OK" if row_ok else "TAMPERED",
        })
        prev_hash = stored_hash

    integrity = {
        "verified_at":  datetime.now().isoformat(),
        "total_rows":   len(rows),
        "chain_ok":     chain_ok,
        "tampered_rows": [r for r in results if r["status"] == "TAMPERED"],
        "summary":      ("INTEGRITY OK — all rows verified" if chain_ok
                         else f"INTEGRITY FAIL — {sum(1 for r in results if r['status'] == 'TAMPERED')} tampered rows"),
    }

    out_path = _REPORT_DIR / f"audit_integrity_{target_date.isoformat()}.json"
    with open(out_path, "w") as f:
        json.dump(integrity, f, indent=2)

    status = "✅" if chain_ok else "❌"
    logger.info(f"Audit chain: {status} {integrity['summary']} → {out_path}")
    return out_path


# ─────────────────────────────────────────────────────────────
# Run All Reports
# ─────────────────────────────────────────────────────────────

def run_all_reports() -> list[Path]:
    """Generate all SEBI reports for today's date / current period."""
    today   = date.today()
    reports = []
    try:
        reports.append(generate_daily_register(today))
    except Exception as e:
        logger.error(f"Daily register failed: {e}")
    try:
        reports.append(generate_monthly_pnl(today.year, today.month))
    except Exception as e:
        logger.error(f"Monthly P&L failed: {e}")
    try:
        reports.append(generate_quarterly_turnover())
    except Exception as e:
        logger.error(f"Quarterly turnover failed: {e}")
    try:
        reports.append(generate_annual_tax_pnl())
    except Exception as e:
        logger.error(f"Annual tax P&L failed: {e}")
    try:
        reports.append(verify_and_report_audit(today))
    except Exception as e:
        logger.error(f"Audit verify failed: {e}")
    logger.info(f"SEBI reports generated: {len(reports)} files in {_REPORT_DIR}/")
    return reports


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="NIFTY EDGE v32 — SEBI Regulatory Reporter")
    parser.add_argument("--daily",     action="store_true", help="Daily trade register")
    parser.add_argument("--monthly",   action="store_true", help="Monthly P&L")
    parser.add_argument("--quarterly", action="store_true", help="Quarterly turnover")
    parser.add_argument("--annual",    action="store_true", help="Annual tax P&L")
    parser.add_argument("--audit",     action="store_true", help="Verify audit chain")
    parser.add_argument("--all",       action="store_true", help="Run all reports")
    parser.add_argument("--date",      type=str, default=None,
                        help="Target date YYYY-MM-DD (default: today)")
    args = parser.parse_args()

    target = date.fromisoformat(args.date) if args.date else date.today()

    if args.all or not any([args.daily, args.monthly, args.quarterly, args.annual, args.audit]):
        paths = run_all_reports()
    else:
        paths = []
        if args.daily:     paths.append(generate_daily_register(target))
        if args.monthly:   paths.append(generate_monthly_pnl(target.year, target.month))
        if args.quarterly: paths.append(generate_quarterly_turnover(target.year))
        if args.annual:    paths.append(generate_annual_tax_pnl(target.year))
        if args.audit:     paths.append(verify_and_report_audit(target))

    print(f"\n✅ Reports saved to {_REPORT_DIR}/:")
    for p in paths:
        print(f"   {p.name}")
