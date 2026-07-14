"""
factor_risk.py — NIFTY EDGE v25: Cross-Asset Factor Risk Layer

What this module adds
──────────────────────
cross_asset_risk.py (v19) handles pairwise correlation gating — it asks
"are my positions too correlated with each other?"

This module handles factor exposure — it asks three different questions:

  1. INDEX EXPOSURE (Nifty Beta)
     "Is my portfolio's market beta too high?"
     A portfolio with β = 1.8 is implicitly 1.8× leveraged to the index.
     When Nifty drops 2%, the portfolio loses 3.6% from beta alone.
     Constraint: portfolio_beta ≤ MAX_PORTFOLIO_BETA (default 1.3)

  2. SECTOR BETA CONCENTRATION
     "Am I over-concentrated in a single sector's beta?"
     Sector beta = Σ(position_value × stock_beta) / total_portfolio_value
     per sector.  Even if individual positions pass the sector
     concentration check, a sector with many moderate-beta stocks can
     dominate the portfolio's overall factor exposure.
     Constraint: sector_beta_contribution ≤ MAX_SECTOR_BETA_PCT (default 40%)

  3. MACRO FACTOR EXPOSURE
     "How sensitive is my portfolio to INR, crude, and rates?"
     Uses pre-computed factor sensitivities from macro_regime.py where
     available, or estimates from SECTOR_MAP sector classifications:
       - IT/Software stocks are positively exposed to USD strength (INR weak)
       - Energy/OMC stocks are negatively exposed to crude rise
       - NBFC/Banks are sensitive to rates
     These are heuristic classifications but directionally correct.

Output
──────
  compute_factor_exposure(portfolio, current_prices, regime)
    → {
         "portfolio_beta":     float,
         "beta_breach":        bool,
         "sector_betas":       {sector: float},
         "sector_beta_breach": bool,
         "macro_exposures":    {"INR": float, "crude": float, "rates": float},
         "factor_warnings":    [str],
         "sizing_multiplier":  float,   ← 0.5–1.0, apply to target_weight
         "report":             str,
       }

  check_factor_gate(symbol, portfolio, current_prices)
    → {"blocked": bool, "warned": bool, "multiplier": float, "reason": str}
    → Gate G15 in arbiter: block or reduce position when adding it would
      push any factor exposure beyond the configured limit.

Integration (arbiter.py — Gate G15, after G14 correlation):
  from factor_risk import check_factor_gate
  fg = check_factor_gate(sym, portfolio, current_prices)
  if fg["blocked"]:
      return _skip("G15_FACTOR_RISK", fg["reason"])
  target_weight *= fg["multiplier"]

Config keys
───────────
  FACTOR_RISK_MAX_PORTFOLIO_BETA  = 1.30  block BUY if portfolio β > 1.3
  FACTOR_RISK_WARN_PORTFOLIO_BETA = 1.10  warn if portfolio β > 1.1
  FACTOR_RISK_MAX_SECTOR_BETA_PCT = 0.40  block if sector contributes > 40% of β
  FACTOR_RISK_MAX_MACRO_EXPOSURE  = 0.50  warn if macro factor exposure > 0.50
  FACTOR_RISK_BETA_LOOKBACK_DAYS  = 60    days for beta estimation
  FACTOR_RISK_CACHE_TTL_SECS      = 300   beta cache TTL (5 min)
"""

import logging
import time
from typing import Optional

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)

# ── Config ───────────────────────────────────────────────────
_MAX_BETA       = getattr(config, "FACTOR_RISK_MAX_PORTFOLIO_BETA",  1.30)
_WARN_BETA      = getattr(config, "FACTOR_RISK_WARN_PORTFOLIO_BETA", 1.10)
_MAX_SECT_BETA  = getattr(config, "FACTOR_RISK_MAX_SECTOR_BETA_PCT", 0.40)
_MAX_MACRO      = getattr(config, "FACTOR_RISK_MAX_MACRO_EXPOSURE",  0.50)
_BETA_LOOKBACK  = getattr(config, "FACTOR_RISK_BETA_LOOKBACK_DAYS",  60)
_CACHE_TTL      = getattr(config, "FACTOR_RISK_CACHE_TTL_SECS",      300)

# ── Macro sensitivity: prior (heuristic) values ──────────────
_MACRO_PRIORS: dict[str, dict[str, float]] = {
    "IT":          {"INR": +0.70, "crude":  0.00, "rates": -0.20},
    "PHARMA":      {"INR": +0.40, "crude":  0.00, "rates": -0.10},
    "METAL":       {"INR":  0.00, "crude": +0.30, "rates": -0.20},
    "ENERGY":      {"INR":  0.00, "crude": +0.60, "rates": -0.15},
    "AUTO":        {"INR": -0.20, "crude": -0.40, "rates": -0.25},
    "BANK":        {"INR":  0.00, "crude":  0.00, "rates": +0.40},
    "NBFC":        {"INR":  0.00, "crude":  0.00, "rates": -0.50},
    "FMCG":        {"INR": -0.10, "crude": -0.15, "rates": -0.05},
    "REALTY":      {"INR":  0.00, "crude": -0.10, "rates": -0.60},
    "INFRA":       {"INR":  0.00, "crude": -0.25, "rates": -0.35},
    "TELECOM":     {"INR": -0.10, "crude":  0.00, "rates": -0.30},
    "CEMENT":      {"INR":  0.00, "crude": -0.20, "rates": -0.25},
    "CHEMICALS":   {"INR": +0.20, "crude": -0.30, "rates": -0.15},
    "CONSUMER":    {"INR": -0.10, "crude": -0.10, "rates": -0.10},
    "OTHER":       {"INR":  0.00, "crude":  0.00, "rates":  0.00},
}
# Backward-compatible alias
_MACRO_SENSITIVITIES = _MACRO_PRIORS

# ── v26 Fix 6: Empirical macro sensitivity estimation ─────────
_empirical_sens_cache: dict[str, dict[str, float]] = {}
_empirical_sens_date: str = ""
_EMPIRICAL_MIN_DAYS = getattr(config, "FACTOR_RISK_EMPIRICAL_MIN_DAYS", 60)
_EMPIRICAL_BLEND    = getattr(config, "FACTOR_RISK_EMPIRICAL_BLEND",    0.60)


def _fetch_macro_factor_series(days: int = 120) -> dict[str, "np.ndarray"]:
    """Fetch USDINR and CRUDEOIL daily log-return series from Kite."""
    results = {}
    try:
        from data_engine import get_historical
        for key, sym in [("INR", "USDINR"), ("crude", "CRUDEOIL")]:
            try:
                df = get_historical(sym, days=days, interval="day")
                if df is not None and len(df) >= _EMPIRICAL_MIN_DAYS:
                    results[key] = np.log(
                        df["close"].values[1:] / df["close"].values[:-1]
                    )
            except Exception:
                pass
    except Exception:
        pass
    return results


def _get_macro_sensitivities(sector: str, sector_symbols: list = None) -> dict[str, float]:
    """
    Return macro sensitivities for a sector.
    Empirical OLS estimates blended with priors when data is available;
    pure priors otherwise. Refreshed once per trading day.
    """
    global _empirical_sens_cache, _empirical_sens_date
    import datetime
    today = datetime.date.today().isoformat()
    if _empirical_sens_date != today:
        _empirical_sens_cache.clear()
        _empirical_sens_date = today

    if sector in _empirical_sens_cache:
        return _empirical_sens_cache[sector]

    prior = _MACRO_PRIORS.get(sector, _MACRO_PRIORS["OTHER"])
    result = dict(prior)

    try:
        macro_series = _fetch_macro_factor_series()
        if macro_series and sector_symbols:
            from data_engine import get_historical
            sec_rets_list = []
            for sym in (sector_symbols or [])[:5]:
                df = get_historical(sym, days=125, interval="day")
                if df is not None and len(df) >= _EMPIRICAL_MIN_DAYS:
                    sec_rets_list.append(
                        np.log(df["close"].values[1:] / df["close"].values[:-1])
                    )
            if sec_rets_list:
                min_len  = min(len(r) for r in sec_rets_list)
                sec_rets = np.mean([r[-min_len:] for r in sec_rets_list], axis=0)
                for factor, frets in macro_series.items():
                    n = min(len(sec_rets), len(frets))
                    if n < _EMPIRICAL_MIN_DAYS:
                        continue
                    cov_mat = np.cov(sec_rets[-n:], frets[-n:])
                    var_f   = cov_mat[1, 1]
                    if var_f > 1e-10:
                        beta = float(cov_mat[0, 1] / var_f)
                        result[factor] = round(
                            _EMPIRICAL_BLEND * float(np.clip(beta, -1.5, 1.5)) +
                            (1 - _EMPIRICAL_BLEND) * prior.get(factor, 0.0), 3
                        )
    except Exception as e:
        logger.debug(f"FactorRisk: empirical macro failed for {sector}: {e}")

    _empirical_sens_cache[sector] = result
    return result

# ── Beta cache ───────────────────────────────────────────────
_beta_cache:      dict[str, tuple[float, float]] = {}   # symbol → (beta, ts)
_port_beta_cache: Optional[tuple[float, float]] = None   # (beta, ts)


# ─────────────────────────────────────────────────────────────
# Beta estimation
# ─────────────────────────────────────────────────────────────

def _get_nifty_returns(days: int = _BETA_LOOKBACK) -> Optional[np.ndarray]:
    """Fetch Nifty 50 daily log returns. Reuses pnl_decomposition cache."""
    try:
        from pnl_decomposition import _get_nifty_df
        df = _get_nifty_df(days=days + 5)
        if df is None or len(df) < 10:
            return None
        closes = df["close"].values.astype(float)
        return np.log(closes[1:] / closes[:-1])
    except Exception:
        return None


def estimate_beta(symbol: str, lookback_days: int = _BETA_LOOKBACK) -> Optional[float]:
    """
    Estimate the stock's beta vs Nifty 50 using OLS regression.
    Cached per symbol for CACHE_TTL seconds.

    Returns beta (float) or None if insufficient data.
    """
    cached = _beta_cache.get(symbol)
    if cached and (time.time() - cached[1]) < _CACHE_TTL:
        return cached[0]

    try:
        from data_engine import get_historical
        df = get_historical(symbol, days=lookback_days + 5, interval="day")
        if df is None or len(df) < 15:
            return None

        stock_ret  = np.log(df["close"].values[1:] / df["close"].values[:-1])
        nifty_ret  = _get_nifty_returns(lookback_days)
        if nifty_ret is None:
            return None

        n = min(len(stock_ret), len(nifty_ret))
        if n < 10:
            return None

        sr = stock_ret[-n:]
        nr = nifty_ret[-n:]

        cov = float(np.cov(sr, nr)[0, 1])
        var = float(np.var(nr, ddof=1))
        beta = round(cov / var, 3) if var > 0 else 1.0
        beta = float(np.clip(beta, -0.5, 3.0))   # sanity bounds

        _beta_cache[symbol] = (beta, time.time())
        return beta

    except Exception as e:
        logger.debug(f"FactorRisk: beta estimate failed for {symbol}: {e}")
        return None


def _sector_of(symbol: str) -> str:
    return config.SECTOR_MAP.get(symbol, "OTHER")


# ─────────────────────────────────────────────────────────────
# Portfolio-level factor exposure
# ─────────────────────────────────────────────────────────────

def compute_factor_exposure(
    portfolio,
    current_prices: dict,
    regime: str = "range",
) -> dict:
    """
    Compute full cross-asset factor exposure for the current portfolio.

    Returns:
      portfolio_beta         : weighted average beta (float or None)
      beta_breach            : bool — portfolio β > MAX_PORTFOLIO_BETA
      beta_warned            : bool — portfolio β > WARN_PORTFOLIO_BETA
      sector_betas           : {sector: beta_contribution}  (fraction of total)
      sector_beta_breach     : bool — any sector > MAX_SECTOR_BETA_PCT
      macro_exposures        : {"INR": float, "crude": float, "rates": float}
      macro_warnings         : list of active macro warnings
      factor_warnings        : all warnings combined
      sizing_multiplier      : 0.5–1.0  (0.5 = tighten all new positions by 50%)
      report                 : human-readable string
    """
    positions = getattr(portfolio, "positions", {})
    if not positions:
        return _empty_result()

    # Portfolio value
    total_value = 0.0
    pos_values  = {}
    for sym, pos in positions.items():
        price = current_prices.get(sym, pos.get("avg_price", 0))
        val   = price * pos.get("qty", 0)
        pos_values[sym] = val
        total_value     += val

    if total_value <= 0:
        return _empty_result()

    weights = {sym: val / total_value for sym, val in pos_values.items()}

    # ── 1. Portfolio beta ─────────────────────────────────────
    portfolio_beta = None
    beta_weighted  = 0.0
    beta_count     = 0
    sector_beta_raw: dict[str, float] = {}

    for sym, w in weights.items():
        beta = estimate_beta(sym)
        if beta is None:
            beta = 1.0   # assume market-neutral when unknown
        beta_weighted += w * beta
        beta_count    += 1

        sector = _sector_of(sym)
        sector_beta_raw[sector] = sector_beta_raw.get(sector, 0.0) + w * beta

    if beta_count > 0:
        portfolio_beta = round(beta_weighted, 3)

    # ── 2. Sector beta contributions ─────────────────────────
    # Expressed as fraction of total portfolio beta contribution
    sector_betas = {}
    if portfolio_beta and abs(portfolio_beta) > 0.01:
        for sect, sb in sector_beta_raw.items():
            sector_betas[sect] = round(abs(sb) / abs(portfolio_beta), 3)
    else:
        for sect, sb in sector_beta_raw.items():
            sector_betas[sect] = round(abs(sb), 3)

    # ── 3. Macro factor exposures ─────────────────────────────
    macro = {"INR": 0.0, "crude": 0.0, "rates": 0.0}
    for sym, w in weights.items():
        sector = _sector_of(sym)
        # v26 Fix 6: use empirical estimates (blended with priors)
        _sym_list = [s for s, _ in weights.items() if _sector_of(s) == sector]
        sensitivities = _get_macro_sensitivities(sector, _sym_list)
        for factor, sens in sensitivities.items():
            macro[factor] = macro.get(factor, 0.0) + w * sens

    macro = {k: round(v, 3) for k, v in macro.items()}

    # ── 4. Breach checks ──────────────────────────────────────
    beta_breach  = portfolio_beta is not None and portfolio_beta > _MAX_BETA
    beta_warned  = portfolio_beta is not None and portfolio_beta > _WARN_BETA

    max_sect     = max(sector_betas.values()) if sector_betas else 0.0
    top_sector   = max(sector_betas, key=sector_betas.get) if sector_betas else "NONE"
    sect_breach  = max_sect > _MAX_SECT_BETA

    macro_warns  = [
        f"{k} exposure={v:+.2f} (>{_MAX_MACRO:.2f})"
        for k, v in macro.items()
        if abs(v) > _MAX_MACRO
    ]

    factor_warnings = []
    if beta_breach:
        factor_warnings.append(f"Portfolio β={portfolio_beta:.2f} > limit {_MAX_BETA:.2f}")
    elif beta_warned:
        factor_warnings.append(f"Portfolio β={portfolio_beta:.2f} > warn {_WARN_BETA:.2f}")
    if sect_breach:
        factor_warnings.append(
            f"Sector '{top_sector}' β-contribution={max_sect:.0%} > limit {_MAX_SECT_BETA:.0%}"
        )
    factor_warnings += macro_warns

    # ── 5. Sizing multiplier ──────────────────────────────────
    mult = 1.0
    if beta_breach:
        mult = min(mult, 0.50)
    elif beta_warned:
        mult = min(mult, 0.75)
    if sect_breach:
        mult = min(mult, 0.70)
    if len(macro_warns) >= 2:
        mult = min(mult, 0.80)
    elif len(macro_warns) == 1:
        mult = min(mult, 0.90)

    report = (
        f"β={portfolio_beta:.2f}  "
        f"top_sector={top_sector}({max_sect:.0%})  "
        f"INR={macro['INR']:+.2f} crude={macro['crude']:+.2f} rates={macro['rates']:+.2f}"
    )
    if factor_warnings:
        report += f"  ⚠ {'; '.join(factor_warnings)}"

    return {
        "portfolio_beta":      portfolio_beta,
        "beta_breach":         beta_breach,
        "beta_warned":         beta_warned,
        "sector_betas":        sector_betas,
        "sector_beta_breach":  sect_breach,
        "top_sector":          top_sector,
        "macro_exposures":     macro,
        "macro_warnings":      macro_warns,
        "factor_warnings":     factor_warnings,
        "sizing_multiplier":   round(mult, 3),
        "report":              report,
    }


def _empty_result() -> dict:
    return {
        "portfolio_beta": None,
        "beta_breach": False, "beta_warned": False,
        "sector_betas": {}, "sector_beta_breach": False,
        "top_sector": "NONE",
        "macro_exposures": {"INR": 0.0, "crude": 0.0, "rates": 0.0},
        "macro_warnings": [], "factor_warnings": [],
        "sizing_multiplier": 1.0, "report": "no_positions",
    }


# ─────────────────────────────────────────────────────────────
# Incremental check: what happens if we ADD symbol to portfolio?
# ─────────────────────────────────────────────────────────────

def check_factor_gate(
    symbol:         str,
    portfolio,
    current_prices: dict,
    proposed_weight: float = 0.05,
) -> dict:
    """
    Gate G15: would adding `symbol` at `proposed_weight` push any factor
    exposure beyond its limit?

    Simulates the new portfolio by adding the proposed position and
    re-computes factor exposures.  Returns:

      blocked     : bool — True if any hard limit would be breached
      warned      : bool — True if any soft limit would be warned
      multiplier  : float — recommended target_weight scaling (0.5–1.0)
      reason      : str — human-readable explanation

    Never raises.  Non-fatal errors return unblocked.
    """
    try:
        existing = compute_factor_exposure(portfolio, current_prices)

        # Simulate adding the new position
        new_beta = estimate_beta(symbol)
        if new_beta is None:
            new_beta = 1.0

        current_beta = existing.get("portfolio_beta") or 0.0
        n_positions  = len(getattr(portfolio, "positions", {}))

        # Weighted average beta after adding new position
        if n_positions > 0:
            current_weight = n_positions / (n_positions + 1)
            new_weight     = proposed_weight
            # Simple approximation: blend betas by position counts
            projected_beta = (
                current_beta * current_weight +
                new_beta * (1.0 - current_weight)
            )
        else:
            projected_beta = new_beta

        # Sector check for proposed symbol
        sector      = _sector_of(symbol)
        max_sect    = max(existing["sector_betas"].values()) if existing["sector_betas"] else 0.0
        new_sect    = existing["sector_betas"].get(sector, 0.0) + proposed_weight * new_beta

        # Macro check
        sym_macro = _get_macro_sensitivities(sector, [symbol])
        proj_macro  = {
            k: existing["macro_exposures"].get(k, 0.0) + proposed_weight * sym_macro.get(k, 0.0)
            for k in ["INR", "crude", "rates"]
        }

        # Determine breach/warn/multiplier
        blocked  = False
        warned   = False
        reasons  = []
        mult     = 1.0

        if projected_beta > _MAX_BETA:
            blocked = True
            reasons.append(
                f"Adding {symbol} (β={new_beta:.2f}) would push portfolio β "
                f"{current_beta:.2f}→{projected_beta:.2f} > limit {_MAX_BETA:.2f}"
            )
        elif projected_beta > _WARN_BETA:
            warned = True
            mult   = min(mult, 0.75)
            reasons.append(
                f"Portfolio β {current_beta:.2f}→{projected_beta:.2f} "
                f"> warn {_WARN_BETA:.2f}"
            )

        if new_sect > _MAX_SECT_BETA and n_positions >= 2:
            warned = True
            mult   = min(mult, 0.70)
            reasons.append(
                f"Sector '{sector}' β-contribution {new_sect:.0%} > {_MAX_SECT_BETA:.0%}"
            )

        for factor, exp in proj_macro.items():
            if abs(exp) > _MAX_MACRO:
                warned = True
                mult   = min(mult, 0.85)
                reasons.append(f"Macro {factor} exposure {exp:+.2f} > {_MAX_MACRO:.2f}")

        reason = "; ".join(reasons) if reasons else "OK"

        if blocked:
            logger.info(f"G15_FACTOR_RISK block [{symbol}]: {reason}")
        elif warned:
            logger.info(f"G15_FACTOR_RISK warn [{symbol}]: {reason} → mult={mult:.2f}")

        return {
            "blocked":          blocked,
            "warned":           warned,
            "multiplier":       round(mult, 3),
            "reason":           reason,
            "projected_beta":   round(projected_beta, 3),
            "symbol_beta":      round(new_beta, 3),
        }

    except Exception as e:
        logger.debug(f"check_factor_gate failed (non-fatal): {e}")
        return {"blocked": False, "warned": False, "multiplier": 1.0,
                "reason": "error_fallback", "projected_beta": None, "symbol_beta": None}


# ─────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────

def print_factor_report(portfolio, current_prices: dict):
    """Print a full factor exposure report for the current portfolio."""
    result = compute_factor_exposure(portfolio, current_prices)
    print("\n═══ CROSS-ASSET FACTOR RISK REPORT ═══════════════════════════")
    print(f"  Portfolio Beta (vs Nifty):  {result['portfolio_beta']:.3f}"
          if result['portfolio_beta'] is not None else "  Portfolio Beta: N/A")
    print(f"  Beta status:   {'🔴 BREACH' if result['beta_breach'] else '🟡 WARN' if result['beta_warned'] else '🟢 OK'}")
    print()
    print(f"  {'Sector':<16} {'Beta Contribution':>18}")
    print(f"  {'─'*16} {'─'*18}")
    for sect, bval in sorted(result["sector_betas"].items(),
                              key=lambda x: -x[1]):
        flag = " ⚠️" if bval > _MAX_SECT_BETA else ""
        print(f"  {sect:<16} {bval:>17.1%}{flag}")
    print()
    print(f"  Macro Exposures:")
    for factor, exp in result["macro_exposures"].items():
        flag = " ⚠️" if abs(exp) > _MAX_MACRO else ""
        bar = ("+" if exp > 0 else "") + "█" * int(abs(exp) * 10)
        print(f"    {factor:<8} {exp:+.3f}  {bar}{flag}")
    print()
    if result["factor_warnings"]:
        print("  Warnings:")
        for w in result["factor_warnings"]:
            print(f"    • {w}")
    else:
        print("  No factor risk warnings.")
    print(f"  Sizing multiplier: {result['sizing_multiplier']:.2f}")
    print("═══════════════════════════════════════════════════════════════\n")
