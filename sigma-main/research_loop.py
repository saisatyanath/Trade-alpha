"""
research_loop.py — NIFTY EDGE v15: Systematic Research Feedback Pipeline

Fixes addressed:
  • No factor weight learning pipeline → IC-IR regression + auto-weight updates
  • No regime detection in weighting → regime-conditioned factor weights
  • No capacity analysis → liquidity/impact model per symbol
  • No formal research feedback loop → this file IS the feedback loop

The Research Loop runs weekly (Sunday evening) and does:
  1. Fetch fresh return data for full universe
  2. Reconstruct feature snapshots from historical data
  3. Compute cross-sectional IC per factor per regime
  4. Estimate alpha decay (half-lives)
  5. Update IC-IR weights in alpha_state.json
  6. Validate ML model OOS accuracy (auto-retrain trigger)
  7. Check capacity utilisation per symbol
  8. Generate a research digest (saved to research_reports/)
  9. Alert via Telegram if any factor has inverted (ICIR < -0.2)

Usage:
  python research_loop.py               # full weekly research cycle
  python research_loop.py --factors     # factor IC report only
  python research_loop.py --capacity    # liquidity/capacity report
  python research_loop.py --retrain     # force ML retrain if OOS degrades
  python research_loop.py --digest      # generate weekly research digest
"""

import argparse
import json
import logging
import os
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("research_loop")

import config
from ml_features import extract_features, build_training_dataset, FEATURE_NAMES, N_FEATURES
from ml_model import train as ml_train, model_exists, train_panel, panel_model_exists
from trade_journal import pnl_attribution_report
from pnl_decomposition import print_decomposition_report, sizing_efficiency_report
from alpha_research import (
    update_factor_ics, print_alpha_report, compute_factor_weights,
    estimate_alpha_decay, FACTOR_NAMES, FACTORS, IC_ROLLING_WINDOW
)
from portfolio_optimizer import estimate_covariance
from universe_manager import (
    UNIVERSE_TIERS, LIVE_SCAN_UNIVERSE, RESEARCH_UNIVERSE,
    get_universe_at, get_live_universe, compute_adtv,
    refresh_adtv_cache, validate_cross_section,
    MIN_ADTV_CR_MID as MIN_ADTV_CR,
    fetch_nifty500_constituents,
)

REPORTS_DIR = Path("research_reports")
REPORTS_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────
# Step 1: Fetch Historical Data for Full Universe
# ─────────────────────────────────────────────────────────────

def fetch_universe_data(
    tier:     str = RESEARCH_UNIVERSE,
    interval: str = "day",
    days:     int = 400,
) -> dict[str, pd.DataFrame]:
    """
    Fetch OHLCV for all symbols in the tier.
    Uses async batch fetcher (v17) when ASYNC_FETCH_ENABLED=True,
    otherwise falls back to throttled sequential fetch.
    """
    symbols = UNIVERSE_TIERS.get(tier, [])
    logger.info(f"Fetching {len(symbols)} symbols × {days} days ({interval}) ...")

    # v17: async fetcher — concurrent requests with rate limiting
    if getattr(config, "ASYNC_FETCH_ENABLED", True):
        try:
            from async_fetcher import fetch_historical_batch
            dfs = fetch_historical_batch(symbols, days=days, interval=interval)
            logger.info(f"Async fetch complete: {len(dfs)}/{len(symbols)} symbols")
            return dfs
        except Exception as _ae:
            logger.warning(f"Async fetch failed ({_ae}), falling back to sequential")

    # Fallback: sequential with throttle
    from data_engine import get_historical
    import time as _time
    dfs = {}
    for i, sym in enumerate(symbols):
        try:
            df = get_historical(sym, days=days, interval=interval)
            if df is not None and len(df) >= 60:
                dfs[sym] = df
                if (i + 1) % 50 == 0:
                    logger.info(f"  {i+1}/{len(symbols)} fetched ...")
            _time.sleep(0.35)
        except Exception as e:
            logger.debug(f"  {sym}: fetch failed — {e}")
    logger.info(f"Sequential fetch: {len(dfs)}/{len(symbols)} symbols")
    return dfs


# ─────────────────────────────────────────────────────────────
# Step 2: Cross-Sectional IC Computation (Historical Replay)
# ─────────────────────────────────────────────────────────────

def compute_historical_ics(
    dfs:     dict[str, pd.DataFrame],
    regime:  str = "range",
    horizon: int = 5,
    n_dates: int = 60,
) -> pd.DataFrame:
    """
    Compute cross-sectional IC for each factor for the last `n_dates` trading days.

    For each date t in the last n_dates:
      1. For each symbol, extract features at bar t (using data only up to t)
      2. Compute 5-day forward return from t+1 to t+horizon
      3. Cross-sectional Spearman IC between factor values and fwd returns

    Returns a DataFrame of shape (n_dates, n_factors) with IC time series.
    """
    from alpha_research import compute_cross_sectional_ic

    # Find common date range
    all_dates = []
    for df in dfs.values():
        all_dates.extend(df["date"].tolist())
    all_dates = sorted(set(str(d)[:10] for d in all_dates))

    if len(all_dates) < horizon + 20:
        logger.warning("Not enough date range for IC computation")
        return pd.DataFrame()

    # Use the last n_dates bars (excluding the last `horizon` which have no fwd return yet)
    eval_dates = all_dates[-(n_dates + horizon):-horizon]
    symbols    = list(dfs.keys())

    validate_cross_section(symbols, context="IC computation:")

    ic_records = []
    logger.info(f"Computing IC across {len(eval_dates)} dates × {len(symbols)} symbols × {len(FACTOR_NAMES)} factors")

    for t_str in eval_dates:
        factor_vals  = []   # (n_stocks, n_factors)
        fwd_rets     = []   # (n_stocks,)
        valid_syms   = []

        for sym, df in dfs.items():
            df_sorted = df.sort_values("date").reset_index(drop=True)
            # Find bar index for this date
            dates_str = df_sorted["date"].astype(str).str[:10]
            idx_list  = dates_str[dates_str == t_str].index.tolist()
            if not idx_list:
                continue
            t_idx = idx_list[0]

            # Forward return: close[t+horizon] / close[t] - 1
            if t_idx + horizon >= len(df_sorted):
                continue
            c_now  = float(df_sorted["close"].iloc[t_idx])
            c_fwd  = float(df_sorted["close"].iloc[t_idx + horizon])
            if c_now <= 0:
                continue
            fwd_r  = np.log(c_fwd / c_now)

            # Features at t (using data[0:t+1])
            slice_ = df_sorted.iloc[:t_idx + 1]
            if len(slice_) < 60:
                continue
            feats = extract_features(slice_, regime=regime)

            factor_vals.append(feats)
            fwd_rets.append(fwd_r)
            valid_syms.append(sym)

        if len(valid_syms) < 5:
            continue

        factor_matrix = np.vstack(factor_vals)
        fwd_returns   = np.array(fwd_rets)

        # Extract only FACTOR_NAMES columns (subset of all features)
        f_idx = {name: FEATURE_NAMES.index(name) for name in FACTOR_NAMES
                 if name in FEATURE_NAMES}
        fac_sub = np.zeros((len(valid_syms), len(FACTOR_NAMES)))
        for j, fname in enumerate(FACTOR_NAMES):
            fi = f_idx.get(fname)
            if fi is not None:
                fac_sub[:, j] = factor_matrix[:, fi]

        ic_dict = compute_cross_sectional_ic(fac_sub, fwd_returns, FACTOR_NAMES)
        ic_dict["date"]   = t_str
        ic_dict["n_stocks"] = len(valid_syms)
        ic_dict["regime"] = regime
        ic_records.append(ic_dict)

    if not ic_records:
        return pd.DataFrame()

    ic_df = pd.DataFrame(ic_records).set_index("date")
    logger.info(f"IC computed: {len(ic_df)} dates  mean_IC(rsi_14)={ic_df.get('rsi_14', pd.Series([0])).mean():.4f}")
    return ic_df


# ─────────────────────────────────────────────────────────────
# Step 3: Batch IC Update (feed into alpha_state)
# ─────────────────────────────────────────────────────────────

def batch_update_alpha_state(ic_df: pd.DataFrame, regime: str = "range"):
    """
    Bulk-update alpha_state.json from a historical IC DataFrame.
    This is the efficient offline path vs the online update per scan cycle.
    """
    from alpha_research import _load_state, _save_state

    if ic_df is None or ic_df.empty:
        logger.warning("Empty IC DataFrame — skipping alpha state update")
        return

    state   = _load_state()
    ic_hist = state.setdefault("ic_history", {})

    n_new = 0
    for t_str, row in ic_df.iterrows():
        for fname in FACTOR_NAMES:
            if fname not in row.index:
                continue
            ic_val = row[fname]
            if not np.isfinite(ic_val):
                continue
            hist = ic_hist.setdefault(fname, [])
            # Avoid duplicate dates
            existing_dates = {h["date"] for h in hist}
            if t_str not in existing_dates:
                hist.append({"date": str(t_str), "ic": round(float(ic_val), 6), "regime": regime})
                n_new += 1
        # Keep 252 observations max per factor
    for fname in FACTOR_NAMES:
        if fname in ic_hist and len(ic_hist[fname]) > 252:
            ic_hist[fname] = sorted(ic_hist[fname], key=lambda x: x["date"])[-252:]

    logger.info(f"Alpha state: {n_new} new IC observations added")

    # Recompute weights (no hmm_state_probs here — offline batch run has no live HMM).
    # The live scan in main.py applies the HMM prior on top of these stored weights
    # each scan cycle via get_ic_weighted_score(hmm_state_probs=...).
    from alpha_research import compute_factor_weights
    weights = state.setdefault("weights", {})
    weights["overall"] = compute_factor_weights(state, regime=None)
    for r in ("bull", "bear", "range"):
        weights[r] = compute_factor_weights(state, regime=r)

    _save_state(state)
    logger.info("Alpha weights recomputed from updated IC history")


# ─────────────────────────────────────────────────────────────
# Step 4: Alpha Decay Report
# ─────────────────────────────────────────────────────────────

def alpha_decay_report(ic_df: pd.DataFrame) -> dict:
    """Compute half-life for each factor from the IC time series."""
    results = {}
    for fname in FACTOR_NAMES:
        if fname not in ic_df.columns:
            results[fname] = None
            continue
        ics = ic_df[fname].dropna().tolist()
        if len(ics) < 10:
            results[fname] = None
            continue
        decay = estimate_alpha_decay(ics)
        results[fname] = decay
    return results


# ─────────────────────────────────────────────────────────────
# Step 5: ML Model OOS Validation + Auto-Retrain Trigger
# ─────────────────────────────────────────────────────────────

def run_walk_forward_validation(
    dfs,
    n_folds=5,
    oos_frac=0.20,
    regimes=None,
):
    """
    v32: Fully automated walk-forward validation with regime-stratified OOS.

    For each fold k = 1..n_folds (expanding window):
      Train : bars[0 : split_k]    OOS : bars[split_k : split_k+oos_len]
    OOS metrics split by HMM regime label (bull/bear/range) stored in df["regime"].
    Triggers ML retrain if wf_dir_acc < 0.52 or ic_sharpe < 0.20.
    Report saved to research_reports/walk_forward_<date>.json.
    """
    from ml_model import predict as ml_predict, _load_models, train as ml_train
    try:
        from scipy.stats import spearmanr as _spearmanr
    except ImportError:
        _spearmanr = None

    if regimes is None:
        regimes = ["bull", "bear", "range"]

    report = {
        "generated_at":      datetime.now().isoformat(),
        "n_folds":           n_folds,
        "oos_frac":          oos_frac,
        "symbols_evaluated": 0,
        "symbols_retrained": 0,
        "panel_wf_dir_acc":  {},
        "regime_dir_acc":    {r: [] for r in regimes},
        "per_symbol":        {},
    }
    per_fold_accs = {k: [] for k in range(n_folds)}

    for sym, df in dfs.items():
        try:
            X, y, idx = build_training_dataset(df, horizon=5)
            if len(X) < 150:
                continue
            n         = len(X)
            oos_len   = max(20, int(n * oos_frac / n_folds))
            min_train = max(60, n - n_folds * oos_len)
            fold_results   = []
            r_preds        = {r: [] for r in regimes}
            r_actuals      = {r: [] for r in regimes}

            for fold in range(n_folds):
                train_end = min_train + fold * oos_len
                oos_start = train_end
                oos_end   = min(oos_start + oos_len, n)
                if oos_end <= oos_start or train_end < 60:
                    continue
                X_tr, y_tr   = X[:train_end],    y[:train_end]
                X_oos, y_oos = X[oos_start:oos_end], y[oos_start:oos_end]
                try:
                    ml_train(sym, X_tr, y_tr, n_rounds=400, verbose=False)
                except Exception as te:
                    logger.debug(f"WF fold {fold} train fail {sym}: {te}")
                    continue
                if not _load_models(sym):
                    continue
                fold_preds = []
                for i in range(len(X_oos)):
                    try:
                        fold_preds.append(ml_predict(sym, X_oos[i])["pred_return"])
                    except Exception:
                        fold_preds.append(0.0)
                fp_arr  = np.array(fold_preds)
                dir_acc = float(np.mean(np.sign(y_oos) == np.sign(fp_arr)))
                ic_val  = 0.0
                if _spearmanr is not None and len(fp_arr) > 5:
                    try:
                        ic_r, _ = _spearmanr(fp_arr, y_oos)
                        ic_val  = float(ic_r) if not np.isnan(ic_r) else 0.0
                    except Exception:
                        pass
                fold_results.append({
                    "fold": fold, "train_bars": int(train_end),
                    "oos_bars": int(oos_end - oos_start),
                    "dir_acc": round(dir_acc, 4), "ic": round(ic_val, 4),
                })
                per_fold_accs[fold].append(dir_acc)
                if "regime" in df.columns:
                    df_oos_slice = df.iloc[oos_start:oos_end]
                    for i, rl in enumerate(df_oos_slice["regime"].fillna("range").values):
                        rk = str(rl).lower()
                        if rk in regimes and i < len(fold_preds):
                            r_preds[rk].append(fold_preds[i])
                            r_actuals[rk].append(float(y_oos[i]))

            if not fold_results:
                continue

            wf_dir_acc = float(np.mean([f["dir_acc"] for f in fold_results]))
            wf_ic      = float(np.mean([f["ic"]      for f in fold_results]))
            worst_fold = min(f["dir_acc"] for f in fold_results)
            ics        = [f["ic"] for f in fold_results]
            ic_sharpe  = float(np.mean(ics)) / (float(np.std(ics)) + 1e-9) * np.sqrt(len(ics))

            r_dir_acc = {}
            for r in regimes:
                rp = np.array(r_preds[r])
                ra = np.array(r_actuals[r])
                if len(rp) >= 10:
                    racc = float(np.mean(np.sign(ra) == np.sign(rp)))
                    r_dir_acc[r] = round(racc, 4)
                    report["regime_dir_acc"][r].append(racc)

            needs_retrain = (wf_dir_acc < 0.52 or worst_fold < 0.48 or ic_sharpe < 0.20)
            report["per_symbol"][sym] = {
                "wf_dir_acc":         round(wf_dir_acc, 4),
                "wf_ic":              round(wf_ic, 4),
                "ic_sharpe":          round(ic_sharpe, 4),
                "worst_fold_dir_acc": round(worst_fold, 4),
                "regime_dir_acc":     r_dir_acc,
                "fold_results":       fold_results,
                "needs_retrain":      needs_retrain,
            }
            report["symbols_evaluated"] += 1

            if needs_retrain:
                try:
                    ml_train(sym, X, y, n_rounds=800, verbose=False)
                    report["per_symbol"][sym]["retrained"] = True
                    report["symbols_retrained"] += 1
                    logger.info(f"WF retrain {sym}: dir_acc={wf_dir_acc:.1%} ic_sharpe={ic_sharpe:.2f}")
                except Exception as rte:
                    logger.warning(f"WF retrain failed {sym}: {rte}")
        except Exception as e:
            logger.error(f"Walk-forward error {sym}: {e}")

    for fold, accs in per_fold_accs.items():
        report["panel_wf_dir_acc"][fold] = round(float(np.mean(accs)) if accs else 0.0, 4)
    for r in regimes:
        vals = report["regime_dir_acc"][r]
        report["regime_dir_acc"][r] = {
            "mean": round(float(np.mean(vals)), 4) if vals else 0.0,
            "std":  round(float(np.std(vals)),  4) if vals else 0.0,
            "n":    len(vals),
        }
    try:
        out_path = REPORTS_DIR / f"walk_forward_{date.today().isoformat()}.json"
        with open(out_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        logger.info(f"Walk-forward report: {out_path}")
    except Exception as we:
        logger.debug(f"Could not save WF report: {we}")
    logger.info(
        f"Walk-forward complete: {report['symbols_evaluated']} evaluated, "
        f"{report['symbols_retrained']} retrained. "
        f"Panel fold acc: {report['panel_wf_dir_acc']}"
    )
    return report


def validate_and_retrain_models(
    dfs,
    force_retrain=False,
    oos_sharpe_threshold=0.30,
    min_dir_acc_threshold=0.52,
):
    """
    v32: Delegates to run_walk_forward_validation (regime-stratified WF OOS),
    then runs a fast concept-drift scan for symbols with insufficient WF history.
    """
    import json as _json
    wf_report = run_walk_forward_validation(
        dfs,
        n_folds  = getattr(config, "WF_N_FOLDS",  5),
        oos_frac = getattr(config, "WF_OOS_FRAC",  0.20),
    )
    results = {}
    for sym, sr in wf_report["per_symbol"].items():
        results[sym] = {
            "retrained":   sr.get("retrained", False),
            "reason":      "walk_forward",
            "oos_dir_acc": sr["wf_dir_acc"],
            "ic_sharpe":   sr["ic_sharpe"],
            "regime_acc":  sr["regime_dir_acc"],
        }
    # Fast drift scan for symbols not covered by WF (too few bars)
    for sym, df in dfs.items():
        if sym in results:
            continue
        try:
            from ml_model import predict as ml_predict, _load_models
            X, y, _ = build_training_dataset(df, horizon=5)
            if len(X) < 120 or not _load_models(sym):
                continue
            n_oos = min(40, len(X) // 5)
            X_oos, y_oos = X[-n_oos:], y[-n_oos:]
            preds   = [ml_predict(sym, X_oos[i])["pred_return"] for i in range(len(X_oos))]
            dir_acc = float(np.mean(np.sign(y_oos) == np.sign(np.array(preds))))
            drift_ok = True
            try:
                from concept_drift import get_monitor
                dm = get_monitor(sym)
                for r in y_oos:
                    dm.record_outcome(float(r))
                drift_ok = not dm.check()
            except Exception:
                pass
            needs = dir_acc < min_dir_acc_threshold or not drift_ok or force_retrain
            if needs:
                ml_train(sym, X, y, n_rounds=800, verbose=False)
            results[sym] = {"retrained": needs, "reason": "drift_scan", "oos_dir_acc": round(dir_acc, 4)}
        except Exception as e:
            logger.error(f"Drift scan error {sym}: {e}")
    n_retrained = sum(1 for v in results.values() if v.get("retrained"))
    logger.info(f"Model validation: {n_retrained}/{len(results)} retrained")
    return results


# Step 6: Capacity Analysis
# ─────────────────────────────────────────────────────────────

def capacity_analysis(
    dfs:            dict[str, pd.DataFrame],
    portfolio_size: float = 1_000_000,   # ₹10L paper portfolio
    impact_model:   str   = "linear",    # "linear" | "sqrt"
) -> dict:
    """
    Estimate capacity constraints per symbol.

    Market Impact Model:
      Linear:  impact_bps = (order_value / ADTV) × impact_factor × 100
      Sqrt:    impact_bps = sqrt(order_value / ADTV) × impact_factor × 100

    Capacity ceiling = max order size where impact < MAX_IMPACT_BPS.

    MAX_POSITION_PCT of portfolio should not exceed capacity ceiling.

    Returns {symbol: {adtv_cr, adtv_pct_of_portfolio, capacity_cr, impact_bps}}
    """
    MAX_IMPACT_BPS    = 10.0   # accept max 10 bps slippage from impact
    IMPACT_FACTOR     = 0.5    # empirical: 50% of volume fraction as impact
    results = {}

    for sym, df in dfs.items():
        adtv = compute_adtv(df)
        if adtv <= 0:
            continue

        adtv_inr = adtv * 1e7   # convert Cr to ₹

        # Our max position in this symbol
        max_pos_inr = portfolio_size * config.MAX_POSITION_PCT / 100.0

        # Impact estimate for max_pos
        vol_frac = max_pos_inr / adtv_inr
        if impact_model == "sqrt":
            impact_bps = np.sqrt(vol_frac) * IMPACT_FACTOR * 10_000
        else:  # linear
            impact_bps = vol_frac * IMPACT_FACTOR * 10_000

        # Capacity ceiling (where impact = MAX_IMPACT_BPS)
        if impact_model == "sqrt":
            capacity_frac = (MAX_IMPACT_BPS / (IMPACT_FACTOR * 10_000)) ** 2
        else:
            capacity_frac = MAX_IMPACT_BPS / (IMPACT_FACTOR * 10_000)

        capacity_inr = adtv_inr * capacity_frac
        capacity_cr  = capacity_inr / 1e7

        constrained = max_pos_inr > capacity_inr

        results[sym] = {
            "adtv_cr":              round(adtv, 2),
            "adtv_pct_portfolio":   round(max_pos_inr / adtv_inr * 100, 2),
            "capacity_cr":          round(capacity_cr, 2),
            "impact_bps_at_max":    round(float(impact_bps), 2),
            "constrained":          constrained,
            "max_safe_position_cr": round(min(capacity_inr, max_pos_inr) / 1e7, 2),
        }

    n_constrained = sum(1 for v in results.values() if v["constrained"])
    if n_constrained > 0:
        constrained_syms = [s for s, v in results.items() if v["constrained"]]
        logger.warning(f"Capacity constraint: {n_constrained} symbols may cause impact > {MAX_IMPACT_BPS}bps: {constrained_syms[:5]}")

    return results


# ─────────────────────────────────────────────────────────────
# Step 7: Factor Inversion Alert
# ─────────────────────────────────────────────────────────────

def check_factor_inversions(
    ic_df: pd.DataFrame,
    lookback: int = 20,
) -> list[str]:
    """
    Detect factors whose IC has inverted (ICIR < -0.2 over last lookback obs).
    These factors are working BACKWARDS from their theoretical direction.
    They should be zero-weighted until the inversion resolves.
    Sends a Telegram alert for each inverted factor.
    """
    inverted = []
    for fname in FACTOR_NAMES:
        if fname not in ic_df.columns:
            continue
        recent_ics = ic_df[fname].dropna().values[-lookback:]
        if len(recent_ics) < 10:
            continue
        mean_ic = float(np.mean(recent_ics))
        std_ic  = float(np.std(recent_ics, ddof=1))
        icir    = mean_ic / (std_ic + 1e-9)

        # Inversion: ICIR strongly negative opposite to expected sign
        expected_sign = FACTORS[fname]["sign"]
        if icir * expected_sign < -0.2:
            label = FACTORS[fname]["label"]
            inverted.append(fname)
            logger.warning(f"⚠️ FACTOR INVERSION: {label} ICIR={icir:.3f} (expected sign={expected_sign:+d})")
            try:
                from alerts import alert
                alert(
                    f"⚠️ Factor Inversion Detected\n"
                    f"Factor: {label} ({fname})\n"
                    f"ICIR: {icir:.3f} (expected sign {'+' if expected_sign > 0 else '-'})\n"
                    f"This factor is currently working BACKWARDS. Weight set to floor.",
                    level="WARN"
                )
            except Exception:
                pass

    return inverted


# ─────────────────────────────────────────────────────────────
# Step 8: Research Digest Generation
# ─────────────────────────────────────────────────────────────

def generate_research_digest(
    ic_df:           pd.DataFrame,
    decay_report:    dict,
    model_results:   dict,
    capacity_report: dict,
    regime:          str = "range",
) -> str:
    """
    Generate a weekly research digest saved to research_reports/.
    Returns the file path.
    """
    today     = date.today().isoformat()
    filename  = REPORTS_DIR / f"research_digest_{today}.txt"

    # IC summary
    ic_summary = {}
    for fname in FACTOR_NAMES[:15]:
        if fname not in ic_df.columns:
            continue
        ics      = ic_df[fname].dropna().values
        mean_ic  = float(np.mean(ics)) if len(ics) else 0.0
        std_ic   = float(np.std(ics)) if len(ics) else 0.0
        icir     = mean_ic / (std_ic + 1e-9)
        hl       = decay_report.get(fname, {}).get("half_life", "?") if decay_report.get(fname) else "?"
        ic_summary[fname] = {"mean_ic": round(mean_ic,4), "icir": round(icir,3), "half_life": hl}

    # Model summary
    retrained  = sum(1 for v in model_results.values() if v.get("retrained"))
    degraded   = [s for s, v in model_results.items()
                  if v.get("reason") == "degraded"]
    avg_dir_acc = np.mean([v["oos_dir_acc"] for v in model_results.values()
                           if v.get("oos_dir_acc") is not None]) if model_results else 0.0

    # Capacity summary
    constrained = [s for s, v in capacity_report.items() if v.get("constrained")]
    avg_adtv    = np.mean([v["adtv_cr"] for v in capacity_report.values()]) if capacity_report else 0.0

    lines = [
        f"NIFTY EDGE v15 — Research Digest",
        f"Date: {today}  Regime: {regime.upper()}",
        f"{'='*60}",
        f"",
        f"FACTOR IC SUMMARY (top 15 by |ICIR|):",
        f"  {'Factor':<22}  {'Mean IC':>8}  {'ICIR':>7}  {'Half-Life':>10}",
        f"  {'-'*50}",
    ]
    for fname, stats in sorted(ic_summary.items(), key=lambda x: -abs(x[1]["icir"])):
        label = FACTORS.get(fname, {}).get("label", fname)
        lines.append(
            f"  {label:<22}  {stats['mean_ic']:>+8.4f}  {stats['icir']:>7.3f}  "
            f"{stats['half_life']:>10}"
        )

    lines += [
        f"",
        f"ML MODEL HEALTH:",
        f"  Symbols validated:  {len(model_results)}",
        f"  Retrained:          {retrained}",
        f"  Degraded (dir<52%): {degraded or 'none'}",
        f"  Avg OOS dir acc:    {avg_dir_acc:.1%}",
        f"",
        f"CAPACITY ANALYSIS:",
        f"  Symbols analysed:   {len(capacity_report)}",
        f"  Impact-constrained: {constrained or 'none'}",
        f"  Average ADTV:       ₹{avg_adtv:.1f}Cr",
        f"",
        f"UNIVERSE:",
        f"  Research universe:  {len(UNIVERSE_TIERS.get(RESEARCH_UNIVERSE, []))} symbols",
        f"  Live scan universe: {len(UNIVERSE_TIERS.get(LIVE_SCAN_UNIVERSE, []))} symbols",
        f"",
        f"{'='*60}",
    ]

    content = "\n".join(lines)
    with open(filename, "w") as f:
        f.write(content)

    logger.info(f"Research digest saved: {filename}")
    return str(filename)


# ─────────────────────────────────────────────────────────────
# Main Research Loop
# ─────────────────────────────────────────────────────────────

def run_research_cycle(
    tier:         str  = RESEARCH_UNIVERSE,
    interval:     str  = "day",
    force_retrain: bool = False,
    n_ic_dates:   int  = 60,
    regime:       str  = "range",
) -> str:
    """Full weekly research cycle. Returns path to digest file."""
    logger.info(f"\n{'='*60}")
    logger.info(f"RESEARCH CYCLE START — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    logger.info(f"Universe: {tier}  Interval: {interval}  Regime: {regime}")
    logger.info(f"{'='*60}")

    # 0. Refresh Nifty 500 constituent list from NSE (weekly cadence matches this loop)
    logger.info("Step 0: Refreshing Nifty 500 constituent list from NSE ...")
    try:
        fresh_syms = fetch_nifty500_constituents()
        logger.info(f"  NSE500 refreshed: {len(fresh_syms)} symbols")
    except Exception as e:
        logger.warning(f"  NSE500 refresh failed ({e}) — using cached/static list")

    # 1. Fetch data (batched with throttle for 500-stock universe)
    dfs = fetch_universe_data(tier=tier, interval=interval, days=400)
    if not dfs:
        logger.error("No data fetched — aborting research cycle")
        return ""

    # 1b. Detect market regime via HMM (used for regime-conditioned IC reporting)
    hmm_state_probs_weekly: Optional[dict] = None
    try:
        from data_engine import get_historical, compute_all_indicators
        from hmm_regime import detect_regime_hmm
        nifty_df = get_historical(config.MARKET_REGIME_SYMBOL)
        if nifty_df is not None and len(nifty_df) >= 60:
            nifty_ind = compute_all_indicators(nifty_df)
            regime, hmm_result = detect_regime_hmm(nifty_df, nifty_ind)
            if hmm_result:
                hmm_state_probs_weekly = hmm_result.get("state_probs")
                p = hmm_state_probs_weekly
                logger.info(
                    f"  Weekly HMM regime: {regime.upper()} "
                    f"(bull={p['bull']:.0%} range={p['range']:.0%} bear={p['bear']:.0%})"
                )
    except Exception as e:
        logger.warning(f"  HMM regime detection failed in research cycle: {e}")

    # 2. ADTV cache refresh
    refresh_adtv_cache(list(dfs.keys()), dfs)

    # 3. Cross-sectional IC computation
    logger.info(f"\nStep 3: Computing cross-sectional IC ({n_ic_dates} dates) ...")
    ic_df = compute_historical_ics(dfs, regime=regime, n_dates=n_ic_dates)

    # 4. Update alpha state
    if not ic_df.empty:
        logger.info(f"\nStep 4: Updating alpha state ...")
        batch_update_alpha_state(ic_df, regime=regime)
        print_alpha_report(top_n=10, hmm_state_probs=hmm_state_probs_weekly)

    # 5. Alpha decay analysis
    decay_report = alpha_decay_report(ic_df) if not ic_df.empty else {}

    # 6. Factor inversion check
    if not ic_df.empty:
        inverted = check_factor_inversions(ic_df)
        if inverted:
            logger.warning(f"Inverted factors: {inverted}")

    # 7. ML model validation + retrain
    logger.info(f"\nStep 7: ML model validation ...")
    model_results = validate_and_retrain_models(dfs, force_retrain=force_retrain)

    # 7b. Backtest statistical significance (v17: DSR + permutation test)
    if getattr(config, "BACKTEST_STATS_ENABLED", True):
        logger.info("\nStep 7b: Backtest significance tests ...")
        try:
            from backtest_stats import run_significance_report
            _sig = run_significance_report(
                n_trials   = getattr(config, "BACKTEST_N_TRIALS", 10),
                bootstrap_n= getattr(config, "BACKTEST_BOOTSTRAP_N", 1000),
                perm_n     = getattr(config, "BACKTEST_PERM_N", 500),
            )
            if _sig:
                logger.info(
                    f"  DSR={_sig.get('dsr',0):.3f}  "
                    f"p_value={_sig.get('perm_p_value',1):.3f}  "
                    f"CI=[{_sig.get('sharpe_ci_low',0):.2f},{_sig.get('sharpe_ci_high',0):.2f}]"
                )
        except Exception as _bse:
            logger.debug(f"Backtest stats failed (non-fatal): {_bse}")

    # 7c. Cross-sectional panel model training (Fix 3)
    # Train ONE LightGBM on the full 500-stock panel instead of 500 tiny models.
    # Requires ≥1000 total samples across all symbols (met easily with N500 × 200 bars).
    if force_retrain or not panel_model_exists():
        logger.info(f"\nStep 7b: Training cross-sectional panel model ({len(dfs)} symbols) ...")
        try:
            from ml_features import build_training_dataset
            from ml_model import train_panel
            import numpy as _np

            sym_list = sorted(dfs.keys())
            sym_idx  = {s: i for i, s in enumerate(sym_list)}
            all_X, all_y, all_ids = [], [], []

            for sym in sym_list:
                df_sym = dfs[sym]
                try:
                    X_s, y_s, _ = build_training_dataset(df_sym, regime=regime)
                    if len(X_s) < 30:
                        continue
                    all_X.append(X_s)
                    all_y.append(y_s)
                    all_ids.append(_np.full(len(X_s), sym_idx[sym], dtype=_np.int32))
                except Exception as _e:
                    logger.debug(f"  Panel: skipping {sym} — {_e}")

            if all_X:
                panel_X   = _np.vstack(all_X)
                panel_y   = _np.concatenate(all_y)
                panel_ids = _np.concatenate(all_ids)

                # CRITICAL: sort by timestamp index so time-series train/val
                # split is chronological across all symbols, not random.
                # Each row's position in panel_X corresponds to its symbol's
                # chronological order, so we interleave by symbol position.
                # Simple approach: shuffle with a time-based index sort.
                # Since build_training_dataset returns rows oldest-first per symbol,
                # round-robin interleaving preserves rough chronological order.
                # For a rigorous sort, we'd need timestamps — use positional sort
                # as a conservative approximation (same result for equal-length symbols).
                n_per_sym = [len(X) for X in all_X]
                # Build time-index: for each row, assign its bar position within symbol
                bar_pos = _np.concatenate([_np.arange(n) for n in n_per_sym])
                sort_idx = _np.argsort(bar_pos, kind="stable")   # stable = preserve symbol order for same bar
                panel_X   = panel_X[sort_idx]
                panel_y   = panel_y[sort_idx]
                panel_ids = panel_ids[sort_idx]

                pm = train_panel(panel_X, panel_y, panel_ids,
                                 n_symbols=len(sym_list),
                                 sym_idx=sym_idx,   # stable symbol→int mapping saved to meta
                                 verbose=True)
                logger.info(
                    f"  Panel model: {pm['n_train']} train rows  "
                    f"DirAcc={pm['dir_accuracy']:.1%}  MAE={pm['mae']:.5f}"
                )
            else:
                logger.warning("  Panel model skipped — no symbol data available")
        except Exception as _pe:
            logger.warning(f"  Panel model training failed (non-fatal): {_pe}")

    # 8. Capacity analysis
    logger.info(f"\nStep 8: Capacity analysis ...")
    capacity_report = capacity_analysis(dfs)

    # 8a. Portfolio stress test (v17)
    if portfolio_value > 0 and len(dfs) > 0:
        logger.info("\nStep 8a: Portfolio stress test ...")
        try:
            from stress_test import run_all_scenarios, print_stress_report
            import portfolio as _pf_module
            _port = _pf_module.Portfolio()
            _port.load()
            _stress = run_all_scenarios(_port.positions, current_prices={})
            if _stress:
                worst = min(_stress.values(), key=lambda x: x.get("portfolio_pnl_pct", 0))
                logger.info(
                    f"  Worst scenario: {worst.get('scenario','?')} "
                    f"→ P&L {worst.get('portfolio_pnl_pct',0):.1f}%"
                )
        except Exception as _ste:
            logger.debug(f"Stress test failed (non-fatal): {_ste}")

    # 8b-pre. Portfolio correlation report (v19)
    try:
        from cross_asset_risk import print_correlation_report
        import portfolio as _pf_mod
        _pf = _pf_mod.Portfolio(); _pf.load()
        if len(_pf.positions) >= 2:
            print_correlation_report(_pf)
    except Exception as _cre:
        logger.debug(f"Correlation report failed (non-fatal): {_cre}")

    # 8b. P&L Attribution Report (Fix 4)
    logger.info("\nStep 8b: P&L signal attribution ...")
    try:
        attr_result = pnl_attribution_report()
        if attr_result:
            logger.info(
                f"  Attribution: quant_r={attr_result['quant_score']['spearman_r']:.3f}  "
                f"ml_r={attr_result['ml_confidence']['spearman_r']:.3f}  "
                f"ic_r={attr_result['ic_score']['spearman_r']:.3f}"
            )
    except Exception as _ae:
        logger.debug(f"Attribution report failed (non-fatal): {_ae}")

    # 9. Research digest
    logger.info(f"\nStep 9: Generating research digest ...")
    digest_path = generate_research_digest(
        ic_df, decay_report, model_results, capacity_report, regime=regime
    )

    logger.info(f"\n{'='*60}")
    logger.info(f"RESEARCH CYCLE COMPLETE — digest: {digest_path}")
    logger.info(f"{'='*60}\n")

    return digest_path


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="NIFTY EDGE v13 Research Loop")
    parser.add_argument("--tier",     type=str, default=RESEARCH_UNIVERSE,
                        choices=list(UNIVERSE_TIERS.keys()), help="Universe tier")
    parser.add_argument("--interval", type=str, default="day",
                        choices=["5minute", "15minute", "day"])
    parser.add_argument("--factors",  action="store_true", help="Factor IC report only")
    parser.add_argument("--capacity", action="store_true", help="Capacity analysis only")
    parser.add_argument("--retrain",  action="store_true", help="Force retrain all models")
    parser.add_argument("--digest",   action="store_true", help="Run full cycle + digest")
    parser.add_argument("--regime",   type=str, default="range",
                        choices=["bull", "bear", "range"])
    parser.add_argument("--n-dates",  type=int, default=60,
                        help="Number of historical dates for IC computation")
    args = parser.parse_args()

    if args.factors:
        print_alpha_report(top_n=20)
        return

    if args.capacity:
        dfs = fetch_universe_data(tier=args.tier, interval=args.interval, days=100)
        report = capacity_analysis(dfs)
        print(f"\n{'═'*55}")
        print(f"  Capacity Analysis — {len(report)} symbols")
        print(f"{'═'*55}")
        print(f"  {'Symbol':<12}  {'ADTV Cr':>8}  {'ADTV%':>7}  {'Cap Cr':>8}  {'Impact':>8}  {'Status'}")
        print(f"  {'-'*55}")
        for sym, v in sorted(report.items(), key=lambda x: -x[1]["adtv_cr"])[:30]:
            status = "⚠️ CONSTRAINED" if v["constrained"] else "✅ OK"
            print(f"  {sym:<12}  {v['adtv_cr']:>8.1f}  {v['adtv_pct_portfolio']:>6.1f}%  "
                  f"{v['capacity_cr']:>8.1f}  {v['impact_bps_at_max']:>6.1f}bps  {status}")
        return

    # Full research cycle
    run_research_cycle(
        tier=args.tier,
        interval=args.interval,
        force_retrain=args.retrain,
        n_ic_dates=args.n_dates,
        regime=args.regime,
    )


if __name__ == "__main__":
    main()
