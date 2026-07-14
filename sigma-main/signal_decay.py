"""
signal_decay.py — NIFTY EDGE v30: Signal Decay Analysis & Cost-Adjusted IC

Addresses the research infrastructure gap:
  1. Signal decay curves — how fast does alpha decay to zero?
  2. OOS Sharpe by regime — is the model better in bull/bear/range?
  3. Cost-adjusted IC — what is IC AFTER transaction costs?
  4. Trade-level IC attribution — which signals actually earned money?

These metrics tell you whether your alpha is 1-day, 3-day, or 20-day,
which drives optimal holding period and rebalancing frequency.

Usage (in research_loop.py):
    from signal_decay import (
        compute_decay_curve, compute_oos_sharpe_by_regime,
        compute_cost_adjusted_ic, print_signal_health_report
    )

    # 1. Decay curve
    decay = compute_decay_curve(dfs, horizons=[1, 3, 5, 10, 20])
    # decay["rsi_14"]["half_life_bars"] — e.g. 4 bars = signal decays in ~4 days

    # 2. OOS Sharpe by regime
    sharpes = compute_oos_sharpe_by_regime(predictions, actuals, regimes)
    # sharpes["bull"]["sharpe"] = 1.2, sharpes["bear"]["sharpe"] = 0.3 etc.

    # 3. Cost-adjusted IC
    ic_adj = compute_cost_adjusted_ic(ic_series, impact_bps_series)
    # ic_adj["ic_gross"], ic_adj["ic_net"], ic_adj["cost_drag_pct"]

    # 4. Full health report
    print_signal_health_report(dfs, regime_history)
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config
from ml_features import extract_features, FEATURE_NAMES, N_FEATURES

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────
_IMPACT_BPS_ESTIMATE = getattr(config, "SIGNAL_DECAY_IMPACT_BPS", 15.0)  # round-trip cost estimate


# ─────────────────────────────────────────────────────────────
# 1. Signal Decay Curve
# ─────────────────────────────────────────────────────────────

def compute_decay_curve(
    dfs:          dict[str, pd.DataFrame],
    feature_names: Optional[list[str]] = None,
    horizons:     list[int] = None,
    min_stocks:   int = 10,
    regime:       str = "range",
) -> dict:
    """
    Compute the IC decay curve for each feature across multiple horizons.
    This tells you HOW FAST each signal decays — critical for setting
    holding period and rebalancing frequency.

    Method:
      For each horizon h ∈ {1, 3, 5, 10, 20} bars:
        Compute cross-sectional Spearman IC between each feature and
        the h-bar forward return, across all stocks × all dates.
      Plot IC vs horizon → decay curve.

    The half-life is the horizon at which IC drops to 50% of its peak.
    A feature with half-life of 2 bars = intraday alpha (not useful for daily).
    A feature with half-life of 15 bars = medium-term alpha (weekly holding).

    Args:
        dfs           : {symbol: OHLCV DataFrame}
        feature_names : subset of FEATURE_NAMES to analyse (None = top 20 by |IC|)
        horizons      : forward return horizons to test (default [1, 3, 5, 10, 20])
        min_stocks    : minimum cross-section size for IC to be meaningful
        regime        : "bull" | "bear" | "range"

    Returns:
        {
            feature_name: {
                "ic_by_horizon":  {h: ic_value},  — IC at each horizon
                "peak_ic":        float,
                "peak_horizon":   int,             — horizon of max |IC|
                "half_life_bars": float | None,    — bars to 50% IC decay
                "is_decaying":    bool,            — True = useful alpha
                "optimal_hold":   int,             — suggested holding period
            }
        }
    """
    if horizons is None:
        horizons = [1, 3, 5, 10, 20]
    if feature_names is None:
        feature_names = FEATURE_NAMES[:20]  # first 20 features

    # Build cross-section for each date
    # Use the last 80 trading dates with enough history
    all_dates = sorted(set(
        str(d)[:10]
        for df in dfs.values()
        for d in df["date"].tolist()
    ))
    max_h = max(horizons)
    eval_dates = all_dates[-(80 + max_h):-max_h] if len(all_dates) > 80 + max_h else all_dates[:-max_h]

    logger.info(f"Signal decay: {len(eval_dates)} dates × {len(dfs)} stocks × {len(horizons)} horizons")

    # Precompute features and forward returns at each date
    # {date: {symbol: {"features": np.ndarray, "fwd_h": {h: float}}}}
    data_by_date: dict = {}

    for sym, df in dfs.items():
        df_sorted = df.sort_values("date").reset_index(drop=True)
        dates_arr = df_sorted["date"].astype(str).str[:10].values

        for t_str in eval_dates:
            idx_list = np.where(dates_arr == t_str)[0]
            if len(idx_list) == 0:
                continue
            t_idx = int(idx_list[0])

            slice_ = df_sorted.iloc[:t_idx + 1]
            if len(slice_) < 60:
                continue

            feats = extract_features(slice_, regime=regime)
            if not np.any(feats):
                continue

            fwd_rets = {}
            for h in horizons:
                if t_idx + h >= len(df_sorted):
                    continue
                c_now = float(df_sorted["close"].iloc[t_idx])
                c_fwd = float(df_sorted["close"].iloc[t_idx + h])
                if c_now > 0:
                    fwd_rets[h] = float(np.log(c_fwd / c_now))

            if not fwd_rets:
                continue

            if t_str not in data_by_date:
                data_by_date[t_str] = {}
            data_by_date[t_str][sym] = {"features": feats, "fwd": fwd_rets}

    # Compute IC at each horizon for each feature
    ic_matrix: dict = {f: {h: [] for h in horizons} for f in feature_names}

    for t_str, stock_data in data_by_date.items():
        stocks = list(stock_data.keys())
        if len(stocks) < min_stocks:
            continue

        feat_matrix = np.array([stock_data[s]["features"] for s in stocks])

        for h in horizons:
            fwd = np.array([stock_data[s]["fwd"].get(h, np.nan) for s in stocks])
            valid = np.isfinite(fwd)
            if valid.sum() < min_stocks:
                continue

            fwd_v = fwd[valid]
            feat_v = feat_matrix[valid]

            for fi, fname in enumerate(feature_names):
                if fi >= feat_v.shape[1]:
                    continue
                f_vals = feat_v[:, fi]
                if np.std(f_vals) < 1e-9:
                    continue
                try:
                    rho, _ = spearmanr(f_vals, fwd_v)
                    if np.isfinite(rho):
                        ic_matrix[fname][h].append(float(rho))
                except Exception:
                    continue

    # Summarise decay curves
    results = {}
    for fname in feature_names:
        ic_by_h = {}
        for h in horizons:
            ics = ic_matrix[fname][h]
            ic_by_h[h] = float(np.mean(ics)) if len(ics) >= 5 else np.nan

        valid_ics = {h: ic for h, ic in ic_by_h.items() if np.isfinite(ic)}
        if not valid_ics:
            results[fname] = {
                "ic_by_horizon": ic_by_h,
                "peak_ic": 0.0, "peak_horizon": 5,
                "half_life_bars": None, "is_decaying": False, "optimal_hold": 5,
            }
            continue

        abs_ics = {h: abs(ic) for h, ic in valid_ics.items()}
        peak_h  = max(abs_ics, key=abs_ics.get)
        peak_ic = valid_ics[peak_h]

        # Half-life: horizon where |IC| drops to 50% of peak
        half_life = None
        sorted_horizons = sorted(valid_ics.keys())
        for hi, h in enumerate(sorted_horizons):
            if h <= peak_h:
                continue
            if abs(valid_ics[h]) <= 0.5 * abs(peak_ic):
                # Linear interpolation for more precise estimate
                if hi > 0:
                    h_prev = sorted_horizons[hi - 1]
                    ic_prev = abs(valid_ics[h_prev])
                    ic_curr = abs(valid_ics[h])
                    ic_half = 0.5 * abs(peak_ic)
                    if ic_prev > ic_curr:
                        frac = (ic_prev - ic_half) / (ic_prev - ic_curr)
                        half_life = h_prev + frac * (h - h_prev)
                    else:
                        half_life = float(h)
                else:
                    half_life = float(h)
                break

        optimal_hold = int(round(half_life)) if half_life else peak_h
        is_decaying  = abs(peak_ic) > 0.02   # IC > 2% = meaningful

        results[fname] = {
            "ic_by_horizon":  {h: round(ic, 5) for h, ic in ic_by_h.items() if np.isfinite(ic)},
            "peak_ic":        round(peak_ic, 5),
            "peak_horizon":   peak_h,
            "half_life_bars": round(half_life, 1) if half_life else None,
            "is_decaying":    is_decaying,
            "optimal_hold":   optimal_hold,
        }

    return results


# ─────────────────────────────────────────────────────────────
# 2. OOS Sharpe by Regime
# ─────────────────────────────────────────────────────────────

def compute_oos_sharpe_by_regime(
    predictions: list[float],
    actuals:     list[float],
    regimes:     list[str],
    transaction_cost_bps: float = _IMPACT_BPS_ESTIMATE,
) -> dict:
    """
    Compute OOS Sharpe ratio stratified by regime.
    This reveals whether the model's alpha is concentrated in specific regimes
    (e.g. model works in bull but is random in bear).

    Args:
        predictions  : list of ML predicted 5-day returns (at signal time)
        actuals      : list of realised 5-day returns
        regimes      : list of regime labels ("bull"/"bear"/"range") at signal time
        transaction_cost_bps: estimated round-trip cost in basis points

    Returns:
        {
            "overall": {"sharpe": float, "n": int, "dir_acc": float, "ic": float},
            "bull":    {"sharpe": float, ...},
            "bear":    {"sharpe": float, ...},
            "range":   {"sharpe": float, ...},
        }
    """
    if len(predictions) < 10:
        return {"error": "insufficient data"}

    preds   = np.array(predictions)
    acts    = np.array(actuals)
    regs    = np.array(regimes)
    tc      = transaction_cost_bps / 10_000

    def _regime_stats(mask: np.ndarray) -> dict:
        if mask.sum() < 5:
            return {"sharpe": 0.0, "n": int(mask.sum()), "dir_acc": 0.5, "ic": 0.0}

        p = preds[mask]
        a = acts[mask]

        # Strategy: go long if pred > 0, short if pred < 0
        # (simplified — in practice long-only, but this tests signal quality)
        signal   = np.sign(p)
        strat_ret = signal * a - np.abs(signal) * tc   # long/short after TC

        mean_ret = float(np.mean(strat_ret))
        std_ret  = float(np.std(strat_ret, ddof=1))
        sharpe   = (mean_ret * 252 / 5) / (std_ret * np.sqrt(252 / 5) + 1e-9)

        dir_acc  = float(np.mean(np.sign(p) == np.sign(a)))
        try:
            ic, _ = spearmanr(p, a)
            ic    = float(ic) if np.isfinite(ic) else 0.0
        except Exception:
            ic = 0.0

        return {
            "sharpe":     round(sharpe, 3),
            "n":          int(mask.sum()),
            "dir_acc":    round(dir_acc, 4),
            "ic":         round(ic, 4),
            "mean_ret":   round(float(mean_ret), 6),
            "vol":        round(float(std_ret), 6),
        }

    results = {
        "overall": _regime_stats(np.ones(len(preds), dtype=bool)),
        "bull":    _regime_stats(regs == "bull"),
        "bear":    _regime_stats(regs == "bear"),
        "range":   _regime_stats(regs == "range"),
    }

    # Regime concentration analysis
    for regime_name, stats in results.items():
        if regime_name == "overall" or stats["n"] < 5:
            continue
        overall_sharpe = results["overall"]["sharpe"]
        regime_sharpe  = stats["sharpe"]
        # Flag if regime Sharpe differs significantly from overall
        if abs(regime_sharpe - overall_sharpe) > 0.5:
            stats["regime_divergent"] = True
            logger.info(
                f"Signal regime divergence: {regime_name} "
                f"Sharpe={regime_sharpe:.2f} vs overall={overall_sharpe:.2f}"
            )

    return results


# ─────────────────────────────────────────────────────────────
# 3. Cost-Adjusted IC
# ─────────────────────────────────────────────────────────────

def compute_cost_adjusted_ic(
    predictions:       list[float],
    actuals:           list[float],
    impact_bps_series: Optional[list[float]] = None,
    default_cost_bps:  float = _IMPACT_BPS_ESTIMATE,
) -> dict:
    """
    Compute IC before and after transaction costs.

    Gross IC: Spearman correlation of signal × actual return
    Net IC:   Spearman correlation of signal × (actual − TC)

    Why net IC matters: a signal with gross IC = 0.05 but average
    impact of 20bps per trade may net IC ≈ 0.01 — barely better than
    noise. This reveals whether the signal is capacity-limited.

    Args:
        predictions       : ML predicted returns
        actuals           : realised returns (same period)
        impact_bps_series : actual measured impact per trade (from market_impact.py)
                            If None, uses default_cost_bps estimate
        default_cost_bps  : round-trip cost estimate in bps

    Returns:
        {
            "ic_gross":         float — Spearman IC (no TC)
            "ic_net":           float — Spearman IC after TC
            "cost_drag_pct":    float — % of gross IC consumed by costs
            "breakeven_ic":     float — min gross IC needed to be profitable
            "is_viable":        bool  — net IC > 0.02 (rule of thumb)
            "avg_impact_bps":   float
            "n_trades":         int
        }
    """
    if len(predictions) < 10:
        return {"error": "insufficient data"}

    preds = np.array(predictions)
    acts  = np.array(actuals)

    if impact_bps_series is not None and len(impact_bps_series) == len(preds):
        costs = np.array(impact_bps_series) / 10_000
    else:
        costs = np.full(len(preds), default_cost_bps / 10_000)

    # Net returns = gross return − TC (cost always subtracted regardless of direction)
    net_acts = acts - costs

    try:
        ic_gross, _ = spearmanr(preds, acts)
        ic_net,   _ = spearmanr(preds, net_acts)
        ic_gross = float(ic_gross) if np.isfinite(ic_gross) else 0.0
        ic_net   = float(ic_net)   if np.isfinite(ic_net)   else 0.0
    except Exception:
        return {"error": "correlation failed"}

    avg_cost     = float(np.mean(costs)) * 10_000   # back to bps
    drag_pct     = (1.0 - ic_net / max(abs(ic_gross), 1e-9)) * 100 if ic_gross != 0 else 0.0
    breakeven_ic = float(avg_cost / 10_000 / max(np.std(acts), 1e-9))
    is_viable    = ic_net > 0.02

    return {
        "ic_gross":       round(ic_gross, 5),
        "ic_net":         round(ic_net, 5),
        "cost_drag_pct":  round(drag_pct, 2),
        "breakeven_ic":   round(breakeven_ic, 5),
        "is_viable":      is_viable,
        "avg_impact_bps": round(avg_cost, 2),
        "n_trades":       len(preds),
    }


# ─────────────────────────────────────────────────────────────
# 4. Full Signal Health Report
# ─────────────────────────────────────────────────────────────

def print_signal_health_report(
    decay_results:  dict,
    regime_sharpes: Optional[dict] = None,
    cost_adj_ic:    Optional[dict] = None,
):
    """
    Print a formatted signal health report.

    Args:
        decay_results  : from compute_decay_curve()
        regime_sharpes : from compute_oos_sharpe_by_regime()
        cost_adj_ic    : from compute_cost_adjusted_ic()
    """
    print("\n" + "═" * 65)
    print("  SIGNAL HEALTH REPORT — NIFTY EDGE v30")
    print("═" * 65)

    if decay_results:
        print("\n  ┌── SIGNAL DECAY CURVES ────────────────────────────────┐")
        print(f"  │ {'Feature':<22}  {'PeakIC':>7}  {'H*':>4}  {'t½':>6}  {'Optimal':>7} │")
        print(f"  │ {'-'*52} │")
        for fname, d in sorted(decay_results.items(), key=lambda x: -abs(x[1].get("peak_ic", 0))):
            hl   = f"{d['half_life_bars']:.1f}" if d.get("half_life_bars") else "  >"
            flag = "✓" if d.get("is_decaying") else "—"
            print(
                f"  │ {fname:<22}  {d['peak_ic']:>+7.4f}  {d['peak_horizon']:>4}  "
                f"{hl:>6}  {d['optimal_hold']:>5}d {flag} │"
            )
        print("  └───────────────────────────────────────────────────────┘")
        print("  Note: H* = peak IC horizon, t½ = half-life in bars")

    if regime_sharpes:
        print("\n  ┌── OOS SHARPE BY REGIME ───────────────────────────────┐")
        print(f"  │ {'Regime':<10}  {'Sharpe':>7}  {'DirAcc':>7}  {'IC':>7}  {'N':>5} │")
        print(f"  │ {'-'*46} │")
        for rname in ["overall", "bull", "range", "bear"]:
            if rname not in regime_sharpes:
                continue
            s = regime_sharpes[rname]
            flag = "⚠️" if s.get("regime_divergent") else ""
            print(
                f"  │ {rname:<10}  {s.get('sharpe', 0):>+7.2f}  "
                f"{s.get('dir_acc', 0):>7.1%}  {s.get('ic', 0):>+7.4f}  "
                f"{s.get('n', 0):>5} {flag:} │"
            )
        print("  └───────────────────────────────────────────────────────┘")

    if cost_adj_ic:
        print("\n  ┌── COST-ADJUSTED IC ───────────────────────────────────┐")
        if "error" in cost_adj_ic:
            print(f"  │  Error: {cost_adj_ic['error']:<48} │")
        else:
            viable = "✓ VIABLE" if cost_adj_ic["is_viable"] else "✗ MARGINAL"
            print(f"  │  Gross IC:       {cost_adj_ic['ic_gross']:>+8.5f}                        │")
            print(f"  │  Net IC (after TC): {cost_adj_ic['ic_net']:>+8.5f}                     │")
            print(f"  │  Cost drag:      {cost_adj_ic['cost_drag_pct']:>6.1f}%                          │")
            print(f"  │  Avg impact:     {cost_adj_ic['avg_impact_bps']:>6.1f} bps                       │")
            print(f"  │  Breakeven IC:   {cost_adj_ic['breakeven_ic']:>+8.5f}                     │")
            print(f"  │  Status:         {viable:<40} │")
        print("  └───────────────────────────────────────────────────────┘")

    print("\n" + "═" * 65 + "\n")
