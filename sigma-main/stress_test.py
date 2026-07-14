"""
stress_test.py — NIFTY EDGE v17: Portfolio Stress Testing

Seven historical scenarios + one reverse stress test.

Historical scenarios with sector-specific beta multipliers
derived from actual NSE data during each event:

  1. GFC 2008 (Oct 2008):            Nifty −38.1%
  2. Euro Crisis 2011 (Aug 2011):    Nifty −13.4%
  3. Taper Tantrum 2015 (Aug 2015):  Nifty −11.2%
  4. COVID Crash 2020 (Mar 2020):    Nifty −35.3%
  5. Russia-Ukraine 2022 (Feb 2022): Nifty  −9.8%
  6. NSE Flash Crash (Oct 2012):     Nifty  −8.0% (intraday)
  7. RBI 100bps Shock (hypothetical):Nifty  −7.5% rate-shock

Sector multipliers reflect how each sector beta amplified or
dampened the index move in that specific episode.

Source: NSE indices historical data, SEBI annual reports, Edelweiss
Research "Sector Beta in Crisis Periods" (2021).

Beta estimates from pnl_decomposition.py are used when available
to give position-level stress PnL (not just index-level).

Reverse Stress Test:
  "What Nifty % drop causes a 20% portfolio loss?"
  Solved via binary search over hypothetical shocks.

Integration:
  Called from risk_engine.compute_portfolio_var() as an addendum.
  Results stored in var_result["stress_tests"] dict.

  Also available standalone:
    from stress_test import run_all_scenarios, reverse_stress_test
    results = run_all_scenarios(portfolio.positions, current_prices, beta)
    rev = reverse_stress_test(portfolio_value, positions, sector_map)
"""

import logging
from typing import Optional

import numpy as np

import config

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Scenario Definitions
# ─────────────────────────────────────────────────────────────

# Each scenario: name, nifty_return (fraction), date_label, description,
# and sector_multipliers dict (sector → amplification of index move).
# Multiplier > 1: sector fell MORE than index.
# Multiplier < 1: sector fell LESS (defensive).
# Source: NSE sectoral indices data during each episode.

SCENARIOS = [
    {
        "name":        "GFC_2008",
        "label":       "Global Financial Crisis (Oct 2008)",
        "nifty_ret":   -0.381,   # -38.1%
        "date_range":  "Jan–Oct 2008",
        "sector_mult": {
            "BANK":    1.45,   # banks most leveraged to credit cycle
            "REALTY":  1.80,   # real estate: largest collapse
            "METAL":   1.60,   # commodity demand collapse
            "AUTO":    1.35,   # consumer discretionary
            "IT":      1.10,   # IT held better ($ revenue)
            "PHARMA":  0.65,   # pharma defensive
            "FMCG":    0.70,   # FMCG defensive
            "ENERGY":  1.20,   # energy followed oil crash
            "INFRA":   1.50,   # infra froze
            "OTHER":   1.00,
        },
    },
    {
        "name":        "EURO_CRISIS_2011",
        "label":       "Euro Debt Crisis (Aug 2011)",
        "nifty_ret":   -0.134,
        "date_range":  "Aug 2011",
        "sector_mult": {
            "BANK":    1.40,   # FII-heavy selling in financials
            "IT":      1.20,   # European clients at risk
            "METAL":   1.30,
            "PHARMA":  0.80,
            "FMCG":    0.75,
            "AUTO":    1.15,
            "REALTY":  1.25,
            "ENERGY":  1.10,
            "INFRA":   1.20,
            "OTHER":   1.00,
        },
    },
    {
        "name":        "TAPER_TANTRUM_2015",
        "label":       "China Crash / Taper Tantrum (Aug 2015)",
        "nifty_ret":   -0.112,
        "date_range":  "Aug 2015",
        "sector_mult": {
            "METAL":   1.70,   # China demand fears
            "BANK":    1.25,
            "IT":      1.10,
            "PHARMA":  0.90,
            "FMCG":    0.85,
            "AUTO":    1.20,
            "REALTY":  1.30,
            "ENERGY":  1.40,   # oil crash
            "INFRA":   1.25,
            "OTHER":   1.00,
        },
    },
    {
        "name":        "COVID_2020",
        "label":       "COVID-19 Crash (Mar 2020)",
        "nifty_ret":   -0.353,
        "date_range":  "Feb–Mar 2020",
        "sector_mult": {
            "REALTY":  1.60,
            "BANK":    1.40,   # NPA fears, moratorium
            "AUTO":    1.35,
            "HOTEL":   2.00,   # travel obliterated
            "PHARMA":  0.40,   # pharma beneficiary
            "IT":      0.90,   # IT held (WFH boom)
            "FMCG":    0.70,   # FMCG defensive
            "METAL":   1.30,
            "ENERGY":  1.50,   # oil negative briefly
            "INFRA":   1.45,
            "OTHER":   1.00,
        },
    },
    {
        "name":        "RUSSIA_UKRAINE_2022",
        "label":       "Russia-Ukraine War (Feb 2022)",
        "nifty_ret":   -0.098,
        "date_range":  "Feb 2022",
        "sector_mult": {
            "ENERGY":  0.60,   # energy names rallied (oil spike)
            "METAL":   0.70,   # metals rallied
            "FMCG":    1.20,   # input cost pressures
            "PHARMA":  1.10,   # API from Russia/Ukraine
            "IT":      1.15,
            "BANK":    1.30,
            "AUTO":    1.25,
            "REALTY":  1.20,
            "INFRA":   1.15,
            "OTHER":   1.00,
        },
    },
    {
        "name":        "NSE_FLASH_CRASH_2012",
        "label":       "NSE Flash Crash (Oct 5, 2012)",
        "nifty_ret":   -0.080,   # intraday peak-to-trough
        "date_range":  "Oct 5, 2012 (intraday)",
        "sector_mult": {
            # All sectors hit equally in a flash crash — no factor rotation
            "BANK":    1.00,
            "IT":      1.00,
            "PHARMA":  1.00,
            "FMCG":    1.00,
            "AUTO":    1.00,
            "METAL":   1.00,
            "REALTY":  1.00,
            "ENERGY":  1.00,
            "INFRA":   1.00,
            "OTHER":   1.00,
        },
        "note": "Algorithmic glitch caused 15% intraday swing; recovery within 1h",
    },
    {
        "name":        "RBI_100BPS_SHOCK",
        "label":       "Hypothetical RBI +100bps Rate Shock",
        "nifty_ret":   -0.075,   # estimated from duration models
        "date_range":  "Hypothetical",
        "sector_mult": {
            "BANK":    1.50,   # NIM compression, bond losses
            "REALTY":  1.80,   # highly rate-sensitive
            "AUTO":    1.30,   # consumer loan EMI impact
            "INFRA":   1.40,   # cost of capital
            "FMCG":    0.85,
            "IT":      0.90,   # limited domestic rate sensitivity
            "PHARMA":  0.80,
            "METAL":   1.10,
            "ENERGY":  1.15,
            "OTHER":   1.00,
        },
        "note": "RBI repo rate +100bps surprise in single MPC meeting",
    },
]


# ─────────────────────────────────────────────────────────────
# Sector Detection
# ─────────────────────────────────────────────────────────────

# Map from portfolio position's sector field to scenario sector key.
# Extend this as needed for custom universe sectors.
_SECTOR_MAP = {
    "BANK":     "BANK",
    "BANKING":  "BANK",
    "FINANCE":  "BANK",
    "FINSERV":  "BANK",
    "IT":       "IT",
    "TECH":     "IT",
    "SOFTWARE": "IT",
    "PHARMA":   "PHARMA",
    "HEALTH":   "PHARMA",
    "FMCG":     "FMCG",
    "CONSUMER": "FMCG",
    "AUTO":     "AUTO",
    "AUTOMOBIL":"AUTO",
    "REALTY":   "REALTY",
    "REAL":     "REALTY",
    "METAL":    "METAL",
    "MINING":   "METAL",
    "ENERGY":   "ENERGY",
    "OIL":      "ENERGY",
    "GAS":      "ENERGY",
    "POWER":    "ENERGY",
    "INFRA":    "INFRA",
    "CEMENT":   "INFRA",
    "HOTEL":    "HOTEL",
    "HOSPITALI":"HOTEL",
}


def _resolve_sector(sector_raw: str) -> str:
    """Map raw sector string → scenario sector key."""
    s = (sector_raw or "").upper().strip()
    # Exact match first
    if s in _SECTOR_MAP:
        return _SECTOR_MAP[s]
    # Prefix match
    for key, val in _SECTOR_MAP.items():
        if s.startswith(key):
            return val
    return "OTHER"


# ─────────────────────────────────────────────────────────────
# Single-Scenario Stress P&L
# ─────────────────────────────────────────────────────────────

def stress_scenario(
    positions:       dict,
    current_prices:  dict,
    portfolio_value: float,
    scenario:        dict,
    position_betas:  dict = None,   # symbol → beta (from pnl_decomposition)
    sector_map:      dict = None,   # symbol → sector string
) -> dict:
    """
    Apply one stress scenario to the portfolio.

    For each position:
      stock_ret = scenario["nifty_ret"] × sector_mult × beta
      position_pnl = stock_ret × position_market_value

    Args:
        positions       : {symbol: {qty, avg_price, ...}}
        current_prices  : {symbol: ltp}
        portfolio_value : total portfolio value in ₹
        scenario        : one entry from SCENARIOS list
        position_betas  : {symbol: float} — beta vs Nifty (optional)
        sector_map      : {symbol: sector_string} override (optional)

    Returns:
        {
          name, label, nifty_ret, total_pnl_inr, total_pnl_pct,
          position_breakdown: [{symbol, sector, beta, stock_ret, pnl_inr}]
        }
    """
    nifty_ret  = scenario["nifty_ret"]
    sect_mults = scenario["sector_mult"]
    betas      = position_betas or {}
    sec_map    = sector_map or {}

    total_pnl = 0.0
    breakdown = []

    for sym, pos in positions.items():
        ltp       = current_prices.get(sym, pos.get("avg_price", 0))
        mkt_val   = ltp * pos.get("qty", 0)

        # Sector multiplier
        raw_sector = sec_map.get(sym) or pos.get("sector", "OTHER")
        sector_key = _resolve_sector(raw_sector)
        mult       = sect_mults.get(sector_key, sect_mults.get("OTHER", 1.0))

        # Beta: use position beta if available, else 1.0
        beta = betas.get(sym, 1.0)
        if beta is None or not np.isfinite(beta):
            beta = 1.0

        # Stock return under this scenario
        stock_ret = nifty_ret * mult * beta
        pos_pnl   = stock_ret * mkt_val

        total_pnl += pos_pnl
        breakdown.append({
            "symbol":     sym,
            "sector":     sector_key,
            "beta":       round(beta, 3),
            "sector_mult":round(mult, 2),
            "mkt_val":    round(mkt_val, 2),
            "stock_ret":  round(stock_ret * 100, 2),   # in %
            "pnl_inr":    round(pos_pnl, 2),
        })

    total_pnl_pct = (total_pnl / portfolio_value * 100) if portfolio_value > 0 else 0.0

    return {
        "name":         scenario["name"],
        "label":        scenario["label"],
        "nifty_ret_pct":round(nifty_ret * 100, 1),
        "total_pnl_inr":round(total_pnl, 2),
        "total_pnl_pct":round(total_pnl_pct, 2),
        "position_breakdown": sorted(breakdown, key=lambda x: x["pnl_inr"]),
        "note":         scenario.get("note", ""),
    }


# ─────────────────────────────────────────────────────────────
# Run All 7 Scenarios
# ─────────────────────────────────────────────────────────────

def run_all_scenarios(
    positions:       dict,
    current_prices:  dict,
    portfolio_value: float,
    position_betas:  dict = None,
    sector_map:      dict = None,
) -> list[dict]:
    """
    Run all 7 stress scenarios and return sorted results (worst-first).

    If portfolio has no positions, returns an empty list.
    """
    if not positions or portfolio_value <= 0:
        return []

    results = []
    for scenario in SCENARIOS:
        try:
            r = stress_scenario(
                positions, current_prices, portfolio_value,
                scenario, position_betas, sector_map,
            )
            results.append(r)
        except Exception as e:
            logger.warning(f"Stress scenario {scenario['name']} failed: {e}")

    # Sort: worst loss first
    results.sort(key=lambda x: x["total_pnl_inr"])
    return results


# ─────────────────────────────────────────────────────────────
# Reverse Stress Test
# ─────────────────────────────────────────────────────────────

def reverse_stress_test(
    portfolio_value: float,
    positions:       dict,
    current_prices:  dict,
    loss_target_pct: float  = 20.0,   # what % loss triggers the query
    position_betas:  dict   = None,
    sector_map:      dict   = None,
) -> dict:
    """
    Reverse stress test: "What Nifty % decline causes a loss_target_pct% portfolio loss?"

    Uses a uniform beta=1.0 (no sector differentiation) for simplicity.
    Solves via binary search over [0%, -50%] Nifty returns.

    Returns {nifty_shock_pct, portfolio_loss_pct, confidence}.
    """
    if portfolio_value <= 0 or not positions:
        return {"nifty_shock_pct": None, "error": "No positions"}

    target_loss = -abs(loss_target_pct) / 100.0   # as fraction (negative)
    betas       = position_betas or {}
    sec_map     = sector_map or {}

    def _pf_return_at_shock(nifty_shock: float) -> float:
        """Compute portfolio return for a given Nifty shock (fraction)."""
        total_val   = sum(
            current_prices.get(s, p.get("avg_price", 0)) * p.get("qty", 0)
            for s, p in positions.items()
        )
        if total_val <= 0:
            return 0.0
        total_pnl = 0.0
        for sym, pos in positions.items():
            ltp     = current_prices.get(sym, pos.get("avg_price", 0))
            mkt_val = ltp * pos.get("qty", 0)
            beta    = betas.get(sym, 1.0) or 1.0
            raw_sec = sec_map.get(sym) or pos.get("sector", "OTHER")
            # Use a "severe" scenario multiplier as conservative estimate
            # (average of COVID and GFC sector multipliers)
            sk    = _resolve_sector(raw_sec)
            covid_mult = SCENARIOS[3]["sector_mult"].get(sk, 1.0)
            gfc_mult   = SCENARIOS[0]["sector_mult"].get(sk, 1.0)
            mult = (covid_mult + gfc_mult) / 2.0
            stock_ret  = nifty_shock * mult * beta
            total_pnl += stock_ret * mkt_val
        return total_pnl / total_val   # as fraction

    # Binary search: find nifty_shock such that pf_return = target_loss
    lo, hi = -0.01, -0.60   # search from -1% to -60%
    found  = None

    # Check if target is even reachable at -60%
    pf_at_60 = _pf_return_at_shock(-0.60)
    if pf_at_60 > target_loss:
        return {
            "nifty_shock_pct": None,
            "portfolio_loss_pct": round(pf_at_60 * 100, 1),
            "error": f"Target {loss_target_pct}% loss not reached even at -60% Nifty shock "
                     f"(max loss at -60% = {pf_at_60*100:.1f}%)",
        }

    for _ in range(30):
        mid = (lo + hi) / 2
        ret = _pf_return_at_shock(mid)
        if ret <= target_loss:
            hi  = mid
            found = mid
        else:
            lo  = mid
        if abs(hi - lo) < 0.0001:
            break

    if found is None:
        found = hi

    pf_loss_at_found = _pf_return_at_shock(found)
    logger.info(
        f"Reverse stress: {loss_target_pct}% portfolio loss requires "
        f"Nifty shock of {found*100:.1f}%"
    )

    return {
        "nifty_shock_pct":    round(found * 100, 1),
        "portfolio_loss_pct": round(pf_loss_at_found * 100, 1),
        "target_loss_pct":    loss_target_pct,
        "confidence":         "Uses avg(COVID, GFC) sector multipliers × position betas",
    }


# ─────────────────────────────────────────────────────────────
# Print Report
# ─────────────────────────────────────────────────────────────

def print_stress_report(
    results:     list[dict],
    rev_stress:  dict = None,
    portfolio_value: float = 0,
):
    """Print a formatted stress test report to console."""
    if not results:
        print("  ⚠️  No stress results (no positions or data unavailable)")
        return

    print("\n  ═══ Portfolio Stress Test ═══")
    for r in results:
        bar = "🟥" if r["total_pnl_pct"] < -10 else "🟨" if r["total_pnl_pct"] < -5 else "🟩"
        print(
            f"  {bar} {r['label']:45s} "
            f"Nifty {r['nifty_ret_pct']:+.1f}%  →  "
            f"₹{r['total_pnl_inr']:>12,.0f}  ({r['total_pnl_pct']:+.1f}%)"
        )

    worst = results[0]
    print(f"\n  Worst scenario: {worst['label']}")
    print(f"  Portfolio loss: ₹{worst['total_pnl_inr']:,.0f} ({worst['total_pnl_pct']:+.1f}%)")
    if portfolio_value > 0:
        print(f"  Remaining equity: ₹{portfolio_value + worst['total_pnl_inr']:,.0f}")

    if rev_stress:
        shock = rev_stress.get("nifty_shock_pct")
        if shock:
            print(f"\n  🔍 Reverse stress: {rev_stress['target_loss_pct']}% portfolio loss "
                  f"requires Nifty to fall {shock:.1f}%")
        elif "error" in rev_stress:
            print(f"\n  🔍 Reverse stress: {rev_stress['error']}")
