"""
pretrade_model.py — NIFTY EDGE v17: Pre-Trade Execution Cost Model

Implementation: Almgren-Chriss (2001) Optimal Execution
Reference: Almgren & Chriss, "Optimal Execution of Portfolio Transactions",
           Journal of Risk, Vol. 3, No. 2, 2001.

NSE empirical calibration from:
  Krishnamurti et al. (2010) "Market Impact on NSE" — IIMB Working Paper.
  η = 0.142  (temporary impact coefficient, normalised for NSE mid-cap)
  γ = 0.314  (permanent impact coefficient)

What this module does:
  Before any BUY order is placed, the arbiter calls pretrade_summary() which:

  1. Estimates market impact in basis points (bps):
       Temporary impact: η × σ × sqrt(v / V)
       Permanent impact: γ × σ × (v / V)
       where v = trade size (shares), V = 30-day avg daily volume,
       σ = daily vol of stock (annualised), σ_daily = σ / sqrt(252)

  2. Computes the Almgren-Chriss TWAP slice schedule:
       Given a target execution period T (minutes) and n slices,
       the optimal strategy is a geometric-decay schedule — early
       slices are larger (front-load to reduce permanent impact exposure),
       later slices are smaller (reduces timing risk).

       Uniform TWAP: each slice = total_qty / n
       A-C optimal:  n_k = total_qty × w_k where w_k ∝ exp(-λ × k)
       λ (decay) = solved from risk-aversion parameter.

  3. Position sizing gate:
       If estimated impact (bps) > SLIPPAGE_BUDGET_BPS:
         → Reduce qty proportionally so impact ≤ budget
         → If even 1 share exceeds 2× budget, hard-block the trade

  4. Participation rate cap:
       Trade is capped at MAX_PARTICIPATION_RATE × avg_daily_volume
       NSE standard: 10–20% participation rate to avoid moving the market.

Config keys (add to config.py or use defaults):
  AC_SLIPPAGE_BUDGET_BPS   = 20.0   # max acceptable impact in bps
  AC_TEMP_IMPACT_ETA       = 0.142  # η — temporary impact coefficient (NSE-calibrated)
  AC_PERM_IMPACT_GAMMA     = 0.314  # γ — permanent impact coefficient (NSE-calibrated)
  AC_MAX_PARTICIPATION     = 0.20   # max 20% of avg daily volume per trade
  AC_TWAP_SLICES           = 5      # number of TWAP slices
  AC_TWAP_WINDOW_MIN       = 30     # execution window in minutes
  AC_RISK_AVERSION         = 1e-6   # κ — risk aversion for A-C schedule

Integration in arbiter.py execute() after G11:
  from pretrade_model import pretrade_check, pretrade_summary
  ac = pretrade_check(sym, qty, ltp, avg_vol, daily_vol)
  if ac["hard_block"]:
      return _skip("G12_EXECUTION_IMPACT", ac["reason"])
  qty = ac["adjusted_qty"]
"""

import logging
import math
from typing import Optional

import numpy as np

import config

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Config defaults (all overridable via config.py)
# ─────────────────────────────────────────────────────────────

def _cfg(key: str, default):
    return getattr(config, key, default)


# NSE-calibrated A-C coefficients (Krishnamurti 2010)
ETA_DEFAULT          = 0.142    # temporary impact
GAMMA_DEFAULT        = 0.314    # permanent impact


# ─────────────────────────────────────────────────────────────
# Market Impact Model (Almgren-Chriss)
# ─────────────────────────────────────────────────────────────

def estimate_impact_bps(
    qty:           int,
    price:         float,
    avg_daily_vol: float,        # shares/day, 30-day average
    daily_vol_pct: float,        # daily vol as decimal, e.g. 0.015 = 1.5%
    eta:           float = ETA_DEFAULT,
    gamma:         float = GAMMA_DEFAULT,
) -> dict:
    """
    Almgren-Chriss market impact estimate.

    Temporary impact (reverts after trade): η × σ_daily × sqrt(v/V)
      — Models the liquidity premium for immediacy.
      — Increases as sqrt of participation rate.

    Permanent impact (price shift that persists): γ × σ_daily × (v/V)
      — Models the information leakage component.
      — Linear in participation rate.

    Total impact = temporary + permanent (in bps).

    Args:
        qty           : shares to buy
        price         : current LTP (₹)
        avg_daily_vol : 30-day average daily volume (shares)
        daily_vol_pct : daily price volatility (fraction), e.g. 0.015
        eta           : temporary impact coefficient (NSE default 0.142)
        gamma         : permanent impact coefficient (NSE default 0.314)

    Returns dict with temp_bps, perm_bps, total_bps, participation_rate.
    """
    if avg_daily_vol <= 0 or qty <= 0:
        return {
            "temp_bps": 0.0, "perm_bps": 0.0, "total_bps": 0.0,
            "participation_rate": 0.0, "trade_value_inr": 0.0,
        }

    sigma   = max(daily_vol_pct, 0.005)   # floor at 50bps to avoid near-zero edge cases
    part    = qty / avg_daily_vol          # participation rate (fraction of daily vol)

    temp_impact   = eta   * sigma * math.sqrt(part)   # as fraction of price
    perm_impact   = gamma * sigma * part               # as fraction of price

    temp_bps = temp_impact * 10_000
    perm_bps = perm_impact * 10_000
    total_bps = temp_bps + perm_bps

    trade_value = qty * price

    return {
        "temp_bps":           round(temp_bps,  2),
        "perm_bps":           round(perm_bps,  2),
        "total_bps":          round(total_bps, 2),
        "participation_rate": round(part, 4),
        "trade_value_inr":    round(trade_value, 2),
        "sigma_daily_pct":    round(sigma * 100, 3),
    }


# ─────────────────────────────────────────────────────────────
# Optimal TWAP Schedule (Almgren-Chriss geometric decay)
# ─────────────────────────────────────────────────────────────

def ac_twap_schedule(
    total_qty:    int,
    n_slices:     int  = None,
    risk_aversion: float = None,
) -> list[dict]:
    """
    Compute the Almgren-Chriss optimal execution schedule.

    The A-C solution for continuous-time optimal liquidation gives a
    closed-form trajectory.  For discrete TWAP, we approximate this
    as a geometric decay across n slices:

      w_k = C × exp(-λ × k)  for k = 1, 2, ..., n
      where C is a normalisation constant so that sum(w_k) = total_qty
      and λ is derived from the risk-aversion parameter κ.

    Front-loaded schedule: earlier slices are larger (protects against
    adverse price moves while remaining inventory is large).
    This is optimal when permanent impact dominates timing risk.

    Returns list of {slice_num, qty, pct_of_total} dicts.
    """
    n       = n_slices     or _cfg("AC_TWAP_SLICES",      5)
    kappa   = risk_aversion or _cfg("AC_RISK_AVERSION",  1e-6)
    window  = _cfg("AC_TWAP_WINDOW_MIN", 30)

    if n <= 1 or total_qty <= 0:
        return [{"slice_num": 1, "qty": total_qty, "pct_of_total": 1.0,
                 "wait_min": 0}]

    # λ: controls how aggressively front-loaded the schedule is.
    # At kappa→0, λ→0 (uniform TWAP). At kappa→∞, λ→∞ (all-at-once).
    # Practical range: λ ≈ 0.1–0.5 for NSE mid-caps.
    lam = max(0.05, min(0.5, math.log(1 + kappa * 1e8)))  # heuristic mapping

    raw_weights = np.array([math.exp(-lam * k) for k in range(n)])
    weights     = raw_weights / raw_weights.sum()
    qtys        = np.round(weights * total_qty).astype(int)

    # Fix rounding so total is exact
    diff = total_qty - int(qtys.sum())
    qtys[0] += diff   # add/subtract to first slice

    slice_interval = window / n

    schedule = []
    for i, q in enumerate(qtys):
        schedule.append({
            "slice_num":    i + 1,
            "qty":          int(q),
            "pct_of_total": round(float(weights[i]) * 100, 1),
            "wait_min":     round(i * slice_interval, 1),   # offset from start
        })
    return schedule


# ─────────────────────────────────────────────────────────────
# Volume-weighted Participation Cap
# ─────────────────────────────────────────────────────────────

def _max_qty_by_participation(avg_daily_vol: float) -> int:
    """
    Cap trade size at MAX_PARTICIPATION_RATE of average daily volume.
    NSE convention: 10–20% participation avoids meaningful price impact
    for liquid large-caps; use 10% for mid-caps.
    """
    max_part = _cfg("AC_MAX_PARTICIPATION", 0.20)
    return max(1, int(avg_daily_vol * max_part))


# ─────────────────────────────────────────────────────────────
# Fetch avg daily volume from Kite historical
# ─────────────────────────────────────────────────────────────

def _get_avg_daily_vol(symbol: str, days: int = 30) -> float:
    """
    Fetch 30-day average daily volume from Kite historical data.
    Returns 0 on failure (caller handles gracefully).
    """
    try:
        from data_engine import get_historical
        df = get_historical(symbol, days=days + 5)
        if df is None or len(df) < 5:
            return 0.0
        return float(df["volume"].tail(days).mean())
    except Exception as e:
        logger.debug(f"AC: could not fetch avg vol for {symbol}: {e}")
        return 0.0


def _get_daily_vol(symbol: str, days: int = 30) -> float:
    """
    Compute realised daily volatility (std of log returns over last N days).
    Returns 0.015 (1.5%) as a safe default on failure.
    """
    try:
        from data_engine import get_historical
        df = get_historical(symbol, days=days + 5)
        if df is None or len(df) < 10:
            return 0.015
        closes    = df["close"].values.astype(float)
        log_ret   = np.log(closes[1:] / closes[:-1])
        return float(np.std(log_ret[-days:], ddof=1))
    except Exception as e:
        logger.debug(f"AC: could not compute vol for {symbol}: {e}")
        return 0.015


# ─────────────────────────────────────────────────────────────
# Main Gate Function — called by arbiter.py
# ─────────────────────────────────────────────────────────────

def pretrade_check(
    symbol:        str,
    qty:           int,
    price:         float,
    avg_daily_vol: float = 0.0,   # pass 0 to auto-fetch
    daily_vol:     float = 0.0,   # pass 0 to auto-compute
) -> dict:
    """
    Run pre-trade impact check for a proposed BUY order.

    Returns a dict:
      adjusted_qty : int  — qty to use (may be reduced)
      hard_block   : bool — True = do NOT trade even at 1 share
      impact       : dict — full impact breakdown (temp, perm, total bps)
      schedule     : list — A-C TWAP slice schedule
      reason       : str  — human-readable explanation
      slippage_bps : float — estimated total impact in bps

    Algorithm:
      1. Estimate impact at proposed qty
      2. If impact ≤ budget → accept as-is
      3. If impact > budget → solve for max_qty where impact = budget
         (binary search, O(log N) iterations)
      4. If even 1 share has impact > 2× budget → hard_block = True
      5. Apply participation rate cap (never exceed MAX_PARTICIPATION × ADV)
      6. Compute A-C TWAP schedule for the final qty
    """
    budget_bps  = _cfg("AC_SLIPPAGE_BUDGET_BPS", 20.0)

    # v24/v25: use live-calibrated coefficients from market_impact.py if available.
    # market_impact.py runs an online NNLS recalibration after every fill,
    # adjusting η and γ to match realised vs modelled slippage.
    # pretrade_model previously read static 2010 paper values from config
    # (η=0.142, γ=0.314) — this bridges the two modules so pretrade cost
    # estimates reflect what the system actually experiences in the market.
    try:
        from market_impact import get_calibrated_eta, get_calibrated_gamma
        eta   = get_calibrated_eta()
        gamma = get_calibrated_gamma()
    except Exception:
        # Fallback to config values if market_impact not yet calibrated
        eta   = _cfg("AC_TEMP_IMPACT_ETA",   ETA_DEFAULT)
        gamma = _cfg("AC_PERM_IMPACT_GAMMA", GAMMA_DEFAULT)

    # Auto-fetch volume / vol if not provided
    adv   = avg_daily_vol if avg_daily_vol > 0 else _get_avg_daily_vol(symbol)
    sigma = daily_vol      if daily_vol      > 0 else _get_daily_vol(symbol)

    # Participation rate cap
    part_cap_qty = _max_qty_by_participation(adv) if adv > 0 else qty
    working_qty  = min(qty, part_cap_qty)

    # ── Impact at working_qty ──────────────────────────────────
    impact = estimate_impact_bps(working_qty, price, adv, sigma, eta, gamma)
    total_bps = impact["total_bps"]

    # ── Single-share impact check (hard block guard) ───────────
    impact_1 = estimate_impact_bps(1, price, adv, sigma, eta, gamma)
    hard_block_threshold = budget_bps * 2.0

    if impact_1["total_bps"] > hard_block_threshold:
        # Extremely illiquid — even 1 share exceeds 2× budget
        reason = (
            f"A-C hard block: 1-share impact={impact_1['total_bps']:.1f}bps "
            f"> 2× budget={hard_block_threshold:.1f}bps. "
            f"Stock too illiquid at current volumes (ADV={adv:,.0f} shares)."
        )
        logger.warning(f"PRETRADE hard_block [{symbol}]: {reason}")
        return {
            "adjusted_qty": 0,
            "hard_block":   True,
            "impact":       impact_1,
            "schedule":     [],
            "reason":       reason,
            "slippage_bps": impact_1["total_bps"],
            "adv":          adv,
            "sigma_pct":    round(sigma * 100, 3),
        }

    # ── Impact within budget → accept ─────────────────────────
    if total_bps <= budget_bps:
        schedule = ac_twap_schedule(working_qty)
        reason   = (
            f"Impact {total_bps:.1f}bps ≤ budget {budget_bps:.1f}bps. "
            f"Participation={impact['participation_rate']:.1%}. "
            f"TWAP: {len(schedule)} slices over {_cfg('AC_TWAP_WINDOW_MIN', 30)} min."
        )
        logger.info(f"PRETRADE OK [{symbol}] qty={working_qty}: {reason}")
        return {
            "adjusted_qty": working_qty,
            "hard_block":   False,
            "impact":       impact,
            "schedule":     schedule,
            "reason":       reason,
            "slippage_bps": total_bps,
            "adv":          adv,
            "sigma_pct":    round(sigma * 100, 3),
        }

    # ── Impact over budget → binary search for max safe qty ───
    # We solve for qty* such that impact(qty*) = budget_bps.
    # Since impact ∝ sqrt(v/V) + (v/V), it's monotone in v,
    # so binary search converges in ~20 iterations.
    lo, hi = 1, working_qty
    for _ in range(25):
        mid = (lo + hi) // 2
        if mid <= 0:
            break
        imp_mid = estimate_impact_bps(mid, price, adv, sigma, eta, gamma)
        if imp_mid["total_bps"] <= budget_bps:
            lo = mid
        else:
            hi = mid - 1
        if lo >= hi:
            break

    adjusted = max(1, lo)
    impact_adj = estimate_impact_bps(adjusted, price, adv, sigma, eta, gamma)
    schedule   = ac_twap_schedule(adjusted)

    reason = (
        f"Impact {total_bps:.1f}bps > budget {budget_bps:.1f}bps. "
        f"Qty reduced {working_qty}→{adjusted} "
        f"(impact now {impact_adj['total_bps']:.1f}bps). "
        f"Participation={impact_adj['participation_rate']:.1%}. "
        f"TWAP: {len(schedule)} slices over {_cfg('AC_TWAP_WINDOW_MIN', 30)} min."
    )
    logger.info(f"PRETRADE REDUCED [{symbol}] {working_qty}→{adjusted}: {reason}")

    return {
        "adjusted_qty": adjusted,
        "hard_block":   False,
        "impact":       impact_adj,
        "schedule":     schedule,
        "reason":       reason,
        "slippage_bps": impact_adj["total_bps"],
        "original_qty": qty,
        "adv":          adv,
        "sigma_pct":    round(sigma * 100, 3),
    }


# ─────────────────────────────────────────────────────────────
# Human-readable summary (for logging / dashboard)
# ─────────────────────────────────────────────────────────────

def pretrade_summary(symbol: str, qty: int, price: float) -> dict:
    """
    Convenience wrapper: run pretrade_check and log a formatted summary.
    Returns the pretrade_check result dict.
    """
    result = pretrade_check(symbol, qty, price)
    imp    = result["impact"]

    lines = [
        f"─── Pre-Trade Model: {symbol} ───",
        f"  Proposed qty    : {qty}",
        f"  Adjusted qty    : {result['adjusted_qty']}",
        f"  Hard block      : {result['hard_block']}",
        f"  Temp impact     : {imp.get('temp_bps', 0):.1f} bps",
        f"  Perm impact     : {imp.get('perm_bps', 0):.1f} bps",
        f"  Total impact    : {imp.get('total_bps', 0):.1f} bps",
        f"  Participation   : {imp.get('participation_rate', 0):.1%}",
        f"  ADV (30d)       : {result['adv']:,.0f} shares",
        f"  σ daily         : {result['sigma_pct']:.2f}%",
    ]

    if result.get("schedule"):
        lines.append("  A-C TWAP Schedule:")
        for s in result["schedule"]:
            lines.append(
                f"    Slice {s['slice_num']} (+{s['wait_min']:.0f}min): "
                f"{s['qty']} shares ({s['pct_of_total']:.1f}%)"
            )

    lines.append(f"  Reason: {result['reason']}")
    logger.info("\n".join(lines))
    return result
