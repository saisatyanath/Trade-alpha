"""
capacity_engine.py — NIFTY EDGE v32: Rigorous Capacity Decay Modeling

What was missing in v31 (v24 engine)
──────────────────────────────────────
The v24 engine computed a static break-even point per symbol using a
single-period impact model with a fixed alpha assumption (50 bps).
Problems it missed:
  1. Alpha decays temporally as signal crowds — not just with size.
  2. No regime-conditioning: bear market ADV is 35% lower → tighter capacity.
  3. No autocorrelation in volume: i.i.d. MC underestimates liquidity drought risk.
  4. No signal crowding correction: OI growth proxy for crowded trades.
  5. No per-symbol alpha calibration: realised alpha from journal vs assumed 50 bps.
  6. No capacity curve / optimal AUM: institutional shops find dSharpe/dAUM = 0.

v32 additions
──────────────
  A. Regime-conditioned ADV  (bull +20%, bear -35%, range -10%)
  B. Temporal alpha decay    (half-life = TEMPORAL_DECAY_MONTHS)
  C. Signal crowding discount (NSE OI proxy — free data)
  D. Per-symbol realised alpha (from trade_journal.json)
  E. Capacity curve          (Sharpe vs AUM sweep)
  F. Optimal AUM             (golden-section search: dSharpe/dAUM = 0)
  G. AR(1) ADV Monte Carlo   (correlated volume, replaces i.i.d.)
  H. Full report             (sebi_reports/capacity_YYYY-MM-DD.json)

All data sources are free (NSE public APIs + local trade journal).
"""

import json
import logging
import math
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import numpy as np

import config

logger = logging.getLogger(__name__)

# ── Config ──────────────────────────────────────────────────
_ALPHA_BPS         = getattr(config, "CAPACITY_ALPHA_BPS",             50.0)
_TURNOVER_DAYS     = getattr(config, "CAPACITY_TURNOVER_DAYS",         5)
_CONFIDENCE        = getattr(config, "CAPACITY_CONFIDENCE",            0.90)
_MC_SIMS           = getattr(config, "CAPACITY_MONTE_CARLO_SIMS",      2000)
_ALPHA_DECAY_EXP   = getattr(config, "CAPACITY_ALPHA_DECAY_EXP",       0.5)
_TEMPORAL_DECAY_MO = getattr(config, "CAPACITY_TEMPORAL_DECAY_MONTHS", 12.0)
_CROWDING_DISC     = getattr(config, "CAPACITY_CROWDING_DISCOUNT",     0.15)
_ADV_MULT_BULL     = getattr(config, "CAPACITY_REGIME_ADV_BULL",       1.20)
_ADV_MULT_BEAR     = getattr(config, "CAPACITY_REGIME_ADV_BEAR",       0.65)
_ADV_MULT_RANGE    = getattr(config, "CAPACITY_REGIME_ADV_RANGE",      0.90)
_REPORT_DIR        = Path(getattr(config, "CAPACITY_REPORT_DIR",       "sebi_reports"))
_ETA_DEFAULT       = 0.142
_GAMMA_DEFAULT     = 0.314
_REPORT_DIR.mkdir(exist_ok=True)


# ── Coefficients ─────────────────────────────────────────────

def _get_live_coefficients() -> tuple:
    try:
        from market_impact import get_calibrated_eta, get_calibrated_gamma
        return get_calibrated_eta(), get_calibrated_gamma()
    except Exception:
        return _ETA_DEFAULT, _GAMMA_DEFAULT


# ── A: Regime-conditioned ADV ─────────────────────────────────

def _regime_adv(raw_adv: float, regime: str) -> float:
    mult = {"bull": _ADV_MULT_BULL, "bear": _ADV_MULT_BEAR, "range": _ADV_MULT_RANGE}
    return raw_adv * mult.get(str(regime).lower(), 1.0)


def _get_current_regime() -> str:
    try:
        with open("regime_state.json") as f:
            return str(json.load(f).get("regime", "range")).lower()
    except Exception:
        return "range"


# ── B: Temporal alpha decay ───────────────────────────────────

def _temporal_alpha_decay(alpha_bps: float, months_deployed: float) -> float:
    """Half-life model: alpha(t) = alpha_0 * 2^(-t / half_life)"""
    if months_deployed <= 0 or _TEMPORAL_DECAY_MO <= 0:
        return alpha_bps
    return alpha_bps * (2.0 ** (-months_deployed / _TEMPORAL_DECAY_MO))


# ── C: Signal crowding discount ───────────────────────────────

def _crowding_discount(symbol: str) -> float:
    """Proxy: high OI growth + low price move = crowded. Uses free NSE OI data."""
    try:
        from fii_dii import get_stock_fno_oi_trend
        oi = get_stock_fno_oi_trend(symbol, days=30)
        if oi is None:
            return _CROWDING_DISC
        oi_growth  = oi.get("oi_growth_pct", 0.0)
        price_move = abs(oi.get("price_chg_pct", 0.0))
        if oi_growth > 50 and price_move < 5:
            return min(0.40, _CROWDING_DISC * 2)
        elif oi_growth > 25:
            return _CROWDING_DISC
        return _CROWDING_DISC * 0.5
    except Exception:
        return _CROWDING_DISC


# ── D: Per-symbol realised alpha ──────────────────────────────

_alpha_cache: dict = {}

def _get_realised_alpha_bps(symbol: str, default: float) -> float:
    global _alpha_cache
    if not _alpha_cache:
        try:
            with open("trade_journal.json") as f:
                data = json.load(f)
            trades = data.get("trades", data) if isinstance(data, dict) else data
            sym_pnls: dict = defaultdict(list)
            for t in trades:
                sym = t.get("symbol", "")
                qty = int(t.get("qty", 0) or 0)
                ep  = float(t.get("entry_price", 0) or 0)
                pnl = float(t.get("net_pnl", 0) or 0)
                if sym and qty > 0 and ep > 0:
                    sym_pnls[sym].append(pnl / (qty * ep) * 10_000)
            for sym, vals in sym_pnls.items():
                if len(vals) >= 5:
                    _alpha_cache[sym] = float(np.median(vals))
        except Exception:
            pass
    return _alpha_cache.get(symbol, default)


# ── Core break-even solver (power-law alpha decay) ────────────

def _symbol_break_even_inr(adv_inr, sigma, alpha_bps, eta, gamma) -> float:
    if adv_inr <= 0 or sigma <= 0 or alpha_bps <= 0:
        return 0.0
    def net_alpha(q):
        r = min(q / adv_inr, 0.999)
        impact = (eta * sigma * math.sqrt(r) + gamma * sigma * r) * 10_000
        return alpha_bps * (1.0 - r) ** _ALPHA_DECAY_EXP - impact
    if net_alpha(adv_inr * 0.001) <= 0:
        return adv_inr * 0.001
    lo, hi = 0.0, adv_inr * 0.99
    for _ in range(60):
        mid = (lo + hi) / 2.0
        (lo if net_alpha(mid) > 0 else hi).__class__  # dummy
        if net_alpha(mid) > 0:
            lo = mid
        else:
            hi = mid
    return round(lo, 0)


# ── E & F: Capacity curve + optimal AUM ──────────────────────

def _fit_capacity_curve(symbol_caps, adv_arr, sigma_arr, alpha_bps, eta, gamma) -> dict:
    n = len(symbol_caps)
    if n == 0:
        return {"optimal_aum_cr": 0.0, "peak_sharpe": 0.0, "capacity_curve": [], "knee_aum_cr": 0.0}
    total     = sum(symbol_caps)
    weights   = np.array(symbol_caps) / max(total, 1.0)
    port_vol  = float(np.mean(sigma_arr)) * math.sqrt(252)

    def sharpe_at(aum):
        alpha_net = 0.0
        for i in range(n):
            q = aum * weights[i]
            if adv_arr[i] <= 0:
                continue
            r = min(q / adv_arr[i], 0.999)
            impact = (eta * sigma_arr[i] * math.sqrt(r) +
                      gamma * sigma_arr[i] * r) * 10_000
            a = alpha_bps * (1.0 - r) ** _ALPHA_DECAY_EXP - impact
            alpha_net += max(0.0, a) * weights[i]
        return alpha_net / (port_vol * 10_000) if port_vol > 0 else 0.0

    pts   = np.linspace(total * 0.005, total * 2.5, 30)
    curve = [(round(a / 1e7, 2), round(sharpe_at(a), 4)) for a in pts]

    # Golden-section search
    phi_gs = (math.sqrt(5) - 1) / 2
    lo2, hi2 = total * 0.005, total * 2.5
    for _ in range(50):
        c = hi2 - phi_gs * (hi2 - lo2)
        d = lo2 + phi_gs * (hi2 - lo2)
        if sharpe_at(c) < sharpe_at(d):
            lo2 = c
        else:
            hi2 = d
    opt_aum  = (lo2 + hi2) / 2
    peak_sh  = sharpe_at(opt_aum)
    knee     = next((a * 1e7 for a, sh in curve if sh >= 0.80 * peak_sh), opt_aum)

    return {
        "optimal_aum_cr": round(opt_aum / 1e7, 2),
        "peak_sharpe":    round(peak_sh, 4),
        "capacity_curve": curve,
        "knee_aum_cr":    round(knee / 1e7, 2),
    }


# ── G: AR(1) correlated volume MC ────────────────────────────

def _ar1_volume_scenarios(adv_arr, n_sims, rng, phi=0.60, sigma_e=0.25):
    """
    Simulate n_sims ADV scenarios with AR(1) common volume factor.
    v31 used i.i.d. perturbations — this correctly models liquidity clustering.
    """
    eps        = rng.normal(0, sigma_e, n_sims)
    vol_factor = np.ones(n_sims)
    for t in range(1, n_sims):
        vol_factor[t] = phi * vol_factor[t-1] + eps[t]
    vol_factor = np.exp(vol_factor - vol_factor.mean())
    idio       = rng.uniform(0.85, 1.15, (n_sims, len(adv_arr)))
    return adv_arr[np.newaxis, :] * vol_factor[:, np.newaxis] * idio


# ── Public API ────────────────────────────────────────────────

def analyse_symbol_capacity(symbol, adv_inr, sigma, alpha_bps=_ALPHA_BPS,
                             eta=None, gamma=None) -> dict:
    eta_v = eta or _get_live_coefficients()[0]
    gam_v = gamma or _get_live_coefficients()[1]
    q     = _symbol_break_even_inr(adv_inr, sigma, alpha_bps, eta_v, gam_v)
    return {
        "symbol": symbol, "adv_inr": round(adv_inr, 0),
        "break_even_inr": round(q, 0),
        "participation": round(q / adv_inr, 4) if adv_inr > 0 else 0.0,
        "sigma": round(sigma, 4), "alpha_bps": round(alpha_bps, 1),
        "eta": round(eta_v, 4), "gamma": round(gam_v, 4),
    }


def compute_portfolio_capacity(
    symbols:            list,
    current_aum:        float = 0.0,
    alpha_bps:          float = _ALPHA_BPS,
    turnover_days:      int   = _TURNOVER_DAYS,
    months_deployed:    float = 0.0,
    use_realised_alpha: bool  = True,
) -> dict:
    """Full v32 capacity analysis with all 7 enhancements. Returns report dict."""
    try:
        from data_engine import get_historical
    except ImportError:
        get_historical = None

    eta, gamma = _get_live_coefficients()
    regime     = _get_current_regime()
    rng        = np.random.default_rng(42)

    alpha_decayed = _temporal_alpha_decay(alpha_bps, months_deployed)
    if months_deployed > 0:
        logger.info(f"Temporal decay: {alpha_bps:.1f} → {alpha_decayed:.1f} bps "
                    f"({months_deployed:.1f} months)")

    by_symbol:  dict  = {}
    sym_caps:   list  = []
    adv_list:   list  = []
    sigma_list: list  = []

    for sym in symbols:
        try:
            adv_raw, sigma = 0.0, 0.015
            if get_historical is not None:
                df = get_historical(sym, days=40)
                if df is not None and len(df) >= 5:
                    r       = df.tail(30)
                    adv_raw = float((r["close"] * r["volume"]).mean())
                    lr      = np.log(r["close"].values[1:] / r["close"].values[:-1])
                    if len(lr) >= 5:
                        sigma = max(float(np.std(lr, ddof=1)), 0.005)
            if adv_raw <= 0:
                continue

            adv_reg    = _regime_adv(adv_raw, regime)              # A
            crowd      = _crowding_discount(sym)                    # C
            sym_alpha  = (_get_realised_alpha_bps(sym, alpha_decayed)
                          if use_realised_alpha else alpha_decayed) # D
            alpha_final = sym_alpha * (1.0 - crowd)
            q_star      = _symbol_break_even_inr(adv_reg, sigma, alpha_final, eta, gamma)

            by_symbol[sym] = {
                "symbol":          sym,
                "adv_raw_inr":     round(adv_raw, 0),
                "adv_regime_inr":  round(adv_reg, 0),
                "regime":          regime,
                "break_even_inr":  round(q_star, 0),
                "participation":   round(q_star / adv_reg, 4) if adv_reg > 0 else 0.0,
                "sigma":           round(sigma, 4),
                "alpha_raw_bps":   round(alpha_bps, 1),
                "alpha_final_bps": round(alpha_final, 1),
                "temporal_decay":  round(alpha_decayed / max(alpha_bps, 1e-9), 4),
                "crowding_disc":   round(crowd, 4),
                "eta": round(eta, 4), "gamma": round(gamma, 4),
            }
            sym_caps.append(q_star)
            adv_list.append(adv_reg)
            sigma_list.append(sigma)
        except Exception as e:
            logger.debug(f"Capacity error {sym}: {e}")

    if not sym_caps:
        return {"capacity_inr": 0.0, "capacity_cr": 0.0, "ci_lower_cr": 0.0,
                "ci_upper_cr": 0.0, "p5_cr": 0.0, "p95_cr": 0.0,
                "utilisation": 0.0, "by_symbol": {}, "n_symbols": 0,
                "regime": regime, "binding_constraint": "no_data",
                "summary": "Insufficient data"}

    total_cap = float(sum(sym_caps))
    adv_arr   = np.array(adv_list)
    sig_arr   = np.array(sigma_list)

    # G: AR(1) Monte Carlo
    adv_scen   = _ar1_volume_scenarios(adv_arr, _MC_SIMS, rng)
    sig_scen   = sig_arr[np.newaxis, :] * rng.uniform(0.80, 1.20, (_MC_SIMS, len(sig_arr)))
    alpha_scen = alpha_decayed * rng.uniform(0.75, 1.25, _MC_SIMS)
    mc_caps = np.array([
        sum(_symbol_break_even_inr(adv_scen[k, i], sig_scen[k, i], alpha_scen[k], eta, gamma)
            for i in range(len(sym_caps)))
        for k in range(_MC_SIMS)
    ])
    lo_pct   = (1.0 - _CONFIDENCE) / 2.0 * 100
    ci_lower = float(np.percentile(mc_caps, lo_pct))
    ci_upper = float(np.percentile(mc_caps, 100 - lo_pct))

    # E+F: Capacity curve
    curve_r  = _fit_capacity_curve(sym_caps, adv_arr, sig_arr, alpha_decayed, eta, gamma)
    binding  = min(by_symbol, key=lambda s: by_symbol[s]["break_even_inr"])
    util     = min(current_aum / max(total_cap, 1.0), 1.0)

    def cr(v): return round(v / 1e7, 2)

    summary = (
        f"Capacity: ₹{cr(total_cap):.1f} Cr (CI: ₹{cr(ci_lower):.1f}–{cr(ci_upper):.1f}) | "
        f"Regime: {regime} | Optimal: ₹{curve_r['optimal_aum_cr']:.1f} Cr | "
        f"Binding: {binding} | Util: {util:.0%}"
    )
    logger.info(summary)

    result = {
        "generated_at": datetime.now().isoformat(),
        "capacity_inr": round(total_cap, 0), "capacity_cr": cr(total_cap),
        "ci_lower_cr": cr(ci_lower), "ci_upper_cr": cr(ci_upper),
        "p5_cr": cr(ci_lower), "p95_cr": cr(ci_upper),
        "utilisation": round(util, 4), "by_symbol": by_symbol,
        "n_symbols": len(by_symbol), "regime": regime,
        "binding_constraint": binding,
        "alpha_bps_raw": round(alpha_bps, 1),
        "alpha_bps_decayed": round(alpha_decayed, 1),
        "months_deployed": months_deployed,
        "optimal_aum_cr": curve_r["optimal_aum_cr"],
        "knee_aum_cr": curve_r["knee_aum_cr"],
        "peak_sharpe_est": curve_r["peak_sharpe"],
        "capacity_curve": curve_r["capacity_curve"],
        "turnover_days": turnover_days, "eta": round(eta, 4),
        "gamma": round(gamma, 4), "summary": summary,
    }
    try:
        out = _REPORT_DIR / f"capacity_{date.today().isoformat()}.json"
        with open(out, "w") as f:
            json.dump(result, f, indent=2, default=str)
    except Exception:
        pass
    return result


def print_capacity_report(result: dict) -> None:
    print(f"\n{'='*65}")
    print(f"  PORTFOLIO CAPACITY (v32 — full decay model)")
    print(f"{'='*65}")
    print(f"  Point capacity  : Rs.{result.get('capacity_cr', 0):.1f} Cr")
    print(f"  90% CI (AR-MC)  : Rs.{result.get('ci_lower_cr', 0):.1f} – Rs.{result.get('ci_upper_cr', 0):.1f} Cr")
    print(f"  Optimal AUM     : Rs.{result.get('optimal_aum_cr', 0):.1f} Cr  "
          f"(peak Sharpe ~{result.get('peak_sharpe_est', 0):.2f})")
    print(f"  Knee AUM        : Rs.{result.get('knee_aum_cr', 0):.1f} Cr  (80% peak Sharpe)")
    print(f"  Utilisation     : {result.get('utilisation', 0):.0%}")
    print(f"  Regime          : {result.get('regime', '?').upper()}")
    print(f"  Alpha decayed   : {result.get('alpha_bps_raw', 0):.0f} -> "
          f"{result.get('alpha_bps_decayed', 0):.0f} bps  "
          f"({result.get('months_deployed', 0):.0f} months)")
    print(f"  Binding symbol  : {result.get('binding_constraint', '?')}")
    print()
    hdr = f"  {'Symbol':<16} {'ADV-Raw':>8} {'ADV-Reg':>8} {'Cap(L)':>8} {'Part%':>6} {'aFinal':>7} {'crowd':>6}"
    print(hdr)
    print(f"  {'-'*70}")
    for sym, sc in sorted(result.get("by_symbol", {}).items(),
                          key=lambda kv: kv[1]["break_even_inr"]):
        print(f"  {sym:<16} "
              f"{sc['adv_raw_inr']/1e5:>8.1f} "
              f"{sc['adv_regime_inr']/1e5:>8.1f} "
              f"{sc['break_even_inr']/1e5:>8.1f} "
              f"{sc['participation']:>5.1%} "
              f"{sc['alpha_final_bps']:>7.1f} "
              f"{sc['crowding_disc']:>6.0%}")
    print(f"{'='*65}\n")
