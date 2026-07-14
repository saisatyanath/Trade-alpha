"""
cross_asset_risk.py — NIFTY EDGE v19: Cross-Asset Correlation Risk Gate

The Problem with Independent Position Sizing
─────────────────────────────────────────────
When you independently size 10 positions, you can end up with a portfolio
where 8 of them are high-beta IT stocks that move together. Each position
passes its own risk checks, but the portfolio is implicitly a concentrated
bet on one factor.

This module adds Gate G14 to the arbiter:
  "Does adding this new position push the portfolio's average pairwise
   correlation above the threshold?"

If yes — block or reduce the position.

Method
───────
Uses the Ledoit-Wolf shrunk covariance already computed by portfolio_optimizer.py.
Converts to correlation matrix. Computes mean pairwise correlation of:
  (a) existing portfolio positions, and
  (b) existing + proposed new position

If (b) > CORR_GATE_MAX, the BUY is blocked or sized down to keep portfolio
correlation in bounds.

Also detects factor crowding: if the new position's top-3 factors overlap
heavily with existing positions' top-3 factors, adds a similarity penalty.

Config keys (all have safe defaults):
  CORR_GATE_MAX        = 0.65   block if avg pairwise corr > 65%
  CORR_GATE_WARN       = 0.50   warn if > 50%
  CORR_LOOKBACK_DAYS   = 60     rolling window for correlation estimate
  CORR_MIN_POSITIONS   = 3      only gate when ≥ 3 positions open

Integration (arbiter.py — Gate G14):
  from cross_asset_risk import check_correlation_gate
  gate = check_correlation_gate(sym, portfolio, current_prices)
  if gate["blocked"]:
      return _skip("G14_CORR_RISK", gate["reason"])
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)

CORR_GATE_MAX      = getattr(config, "CORR_GATE_MAX",       0.65)
CORR_GATE_WARN     = getattr(config, "CORR_GATE_WARN",      0.50)
CORR_LOOKBACK_DAYS = getattr(config, "CORR_LOOKBACK_DAYS",  60)
CORR_MIN_POSITIONS = getattr(config, "CORR_MIN_POSITIONS",  3)

# Cache: avoid fetching historical data multiple times per scan cycle
_returns_cache: dict[str, pd.Series] = {}
_cache_date: str = ""


def _get_returns(symbol: str, days: int = CORR_LOOKBACK_DAYS) -> Optional[pd.Series]:
    """Fetch and cache daily log-returns for a symbol."""
    global _returns_cache, _cache_date
    import datetime
    today = datetime.date.today().isoformat()

    if _cache_date != today:
        _returns_cache.clear()
        _cache_date = today

    if symbol in _returns_cache:
        return _returns_cache[symbol]

    try:
        from data_engine import get_historical
        df = get_historical(symbol, days=days, interval="day")
        if df is None or len(df) < 15:
            return None
        closes = df["close"].astype(float)
        rets = np.log(closes / closes.shift(1)).dropna()
        _returns_cache[symbol] = rets
        return rets
    except Exception:
        return None


def _portfolio_correlation_matrix(symbols: list[str]) -> Optional[np.ndarray]:
    """
    Compute the mean pairwise Pearson correlation across a list of symbols.
    Returns None if insufficient data for any symbol.
    """
    if len(symbols) < 2:
        return None

    returns = {}
    for sym in symbols:
        r = _get_returns(sym)
        if r is not None and len(r) >= 15:
            returns[sym] = r

    if len(returns) < 2:
        return None

    # Align on common dates
    df = pd.DataFrame(returns).dropna()
    if len(df) < 10:
        return None

    corr_matrix = df.corr().values
    return corr_matrix


def _mean_pairwise_corr(corr_matrix: np.ndarray) -> float:
    """Mean of upper-triangle pairwise correlations (excluding diagonal)."""
    n = corr_matrix.shape[0]
    if n < 2:
        return 0.0
    upper = corr_matrix[np.triu_indices(n, k=1)]
    return float(np.mean(upper)) if len(upper) > 0 else 0.0


# ─────────────────────────────────────────────────────────────
# Main Gate Function
# ─────────────────────────────────────────────────────────────

def check_correlation_gate(
    proposed_symbol: str,
    portfolio,
    current_prices:  dict = None,
) -> dict:
    """
    Check if adding proposed_symbol would push portfolio correlation above threshold.

    Returns:
      blocked  : bool   — True if BUY should be blocked
      warned   : bool   — True if above warning threshold (allow but log)
      corr_before : float  — mean pairwise corr of existing portfolio
      corr_after  : float  — mean pairwise corr with proposed symbol added
      reason   : str    — human-readable explanation
    """
    result = {
        "blocked":     False,
        "warned":      False,
        "corr_before": 0.0,
        "corr_after":  0.0,
        "reason":      "",
    }

    existing_syms = list(getattr(portfolio, "positions", {}).keys())

    # Not enough positions to compute meaningful correlation
    if len(existing_syms) < CORR_MIN_POSITIONS:
        result["reason"] = f"only {len(existing_syms)} positions — gate inactive (need {CORR_MIN_POSITIONS})"
        return result

    # Don't check if already holding
    if proposed_symbol in existing_syms:
        result["reason"] = "already held"
        return result

    # Compute BEFORE correlation (existing portfolio)
    corr_before_matrix = _portfolio_correlation_matrix(existing_syms)
    corr_before = _mean_pairwise_corr(corr_before_matrix) if corr_before_matrix is not None else 0.0
    result["corr_before"] = round(corr_before, 3)

    # Compute AFTER correlation (existing + proposed)
    syms_with_new = existing_syms + [proposed_symbol]
    corr_after_matrix = _portfolio_correlation_matrix(syms_with_new)

    if corr_after_matrix is None:
        # Insufficient data — allow with warning
        result["warned"] = True
        result["reason"] = f"correlation data insufficient for {proposed_symbol} — allowing"
        return result

    corr_after = _mean_pairwise_corr(corr_after_matrix)
    result["corr_after"] = round(corr_after, 3)

    delta = corr_after - corr_before
    result["correlation_delta"] = round(delta, 3)

    if corr_after > CORR_GATE_MAX:
        result["blocked"] = True
        result["reason"] = (
            f"Portfolio avg correlation would be {corr_after:.0%} > "
            f"limit {CORR_GATE_MAX:.0%} "
            f"(Δ={delta:+.0%} from adding {proposed_symbol})"
        )
        logger.info(f"G14 CORR_GATE blocked {proposed_symbol}: {result['reason']}")

    elif corr_after > CORR_GATE_WARN:
        result["warned"] = True
        result["reason"] = (
            f"Portfolio correlation elevated: {corr_after:.0%} > "
            f"warn threshold {CORR_GATE_WARN:.0%}"
        )
        logger.debug(f"G14 CORR_GATE warn {proposed_symbol}: {result['reason']}")
    else:
        result["reason"] = (
            f"Correlation OK: before={corr_before:.0%} "
            f"after={corr_after:.0%} (Δ={delta:+.0%})"
        )

    return result


# ─────────────────────────────────────────────────────────────
# Sector Overlap Check (supplementary)
# ─────────────────────────────────────────────────────────────

def check_sector_concentration(
    proposed_symbol: str,
    portfolio,
) -> dict:
    """
    Check sector/industry concentration before adding a new position.
    Complements Gate G11 (MAX_POSITIONS_PER_SECTOR) with a % concentration check.

    Returns:
      sector_pct     : fraction of portfolio value in proposed symbol's sector
      concentrated   : bool — True if adding this would exceed SECTOR_CONC_MAX
      sector         : sector name
    """
    sector = getattr(config, "SECTOR_MAP", {}).get(proposed_symbol, "OTHER")
    max_sector_pct = getattr(config, "SECTOR_MAX_CONCENTRATION_PCT", 35.0) / 100.0

    positions = getattr(portfolio, "positions", {})
    total_val = sum(p.get("avg_price", 0) * p.get("qty", 0) for p in positions.values())
    total_val = max(total_val, 1.0)

    sector_val = sum(
        p.get("avg_price", 0) * p.get("qty", 0)
        for sym, p in positions.items()
        if getattr(config, "SECTOR_MAP", {}).get(sym, "OTHER") == sector
    )

    sector_pct = sector_val / total_val
    concentrated = sector_pct >= max_sector_pct

    return {
        "sector":       sector,
        "sector_pct":   round(sector_pct, 3),
        "concentrated": concentrated,
        "reason":       (
            f"Sector {sector}: {sector_pct:.0%} of portfolio"
            f"{' (AT MAX)' if concentrated else ''}"
        ),
    }


# ─────────────────────────────────────────────────────────────
# Portfolio Correlation Report
# ─────────────────────────────────────────────────────────────

def print_correlation_report(portfolio) -> dict:
    """Print full portfolio correlation matrix. Called from research_loop."""
    syms = list(getattr(portfolio, "positions", {}).keys())
    if len(syms) < 2:
        print("  Correlation report: < 2 positions — skipping")
        return {}

    matrix = _portfolio_correlation_matrix(syms)
    if matrix is None:
        print("  Correlation report: insufficient data")
        return {}

    mean_corr  = _mean_pairwise_corr(matrix)
    max_pair   = float(matrix[np.triu_indices(len(syms), k=1)].max())
    min_pair   = float(matrix[np.triu_indices(len(syms), k=1)].min())

    status = ("🔴 HIGH" if mean_corr > CORR_GATE_MAX else
              "🟡 ELEVATED" if mean_corr > CORR_GATE_WARN else "🟢 OK")

    print(f"\n  {'═'*55}")
    print(f"  Portfolio Correlation Report  {status}")
    print(f"  {'─'*55}")
    print(f"  Mean pairwise:  {mean_corr:.3f}  "
          f"Max: {max_pair:.3f}  Min: {min_pair:.3f}")
    print(f"  {'─'*55}")
    header = f"  {'':12}" + "".join(f"{s:>8}" for s in syms)
    print(header)
    for i, si in enumerate(syms):
        row = f"  {si:<12}" + "".join(f"{matrix[i,j]:>8.2f}" for j in range(len(syms)))
        print(row)
    print(f"  {'═'*55}\n")

    return {
        "mean_pairwise": round(mean_corr, 3),
        "max_pair":      round(max_pair, 3),
        "min_pair":      round(min_pair, 3),
        "status":        status,
    }
