"""
alpha_research.py — NIFTY EDGE v13: Factor Alpha Research Engine

Fixes addressed:
  • Static hand-tuned factor weights → IC-weighted factor scoring
  • No IC tracking → rolling IC / ICIR per factor, per regime
  • No alpha decay measurement → half-life estimation via AC(1) of IC series
  • No factor performance monitoring → full factor report with decay-adjusted weights
  • No regime-conditioned factor weighting → separate IC estimates per regime

Information Coefficient (IC):
  IC(t) = Spearman rank correlation between factor value at t and
          forward return over horizon H bars.

  IC > 0.05 is considered meaningful for daily data.
  ICIR = IC_mean / IC_std — consistency measure (target > 0.3).

Alpha Decay:
  Modelled as: IC(lag) ≈ IC(0) × λ^lag
  Half-life = ln(0.5) / ln(λ)  where λ = AC(1) of IC time series.
  Factors with half-life < 3 days are noisy; > 15 days are slow/stale.

Factor Weight Learning:
  w_i = max(0, ICIR_i × decay_factor_i)
  Then normalise so Σw = 1.
  This replaces config.WEIGHT_* constants with data-driven estimates.
  Regime-conditioned: separate w_bull, w_bear, w_range per factor.

Persistence:
  IC history and factor weights saved to alpha_state.json.
  Updated after every scan cycle (online learning).

Usage:
  from alpha_research import (
      update_factor_ics, get_ic_weighted_factor_scores,
      get_regime_weights, print_alpha_report
  )
"""

import json
import logging
import os
from datetime import datetime, date
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

logger = logging.getLogger(__name__)

ALPHA_STATE_FILE = "alpha_state.json"
IC_ROLLING_WINDOW = 60      # bars of IC history for rolling ICIR
IC_MIN_OBSERVATIONS = 20    # min IC observations before trusting weights
DECAY_REGULARISE = 0.01     # floor weight so no factor goes fully to zero
HORIZON = 5                 # forward return horizon (bars) — must match ML model


# ──────────────────────────────────────────────────────────────
# Factor Definitions
# Each factor maps a feature name (from ml_features.FEATURE_NAMES)
# to a human label and expected sign (+1 = higher = more bullish).
# ──────────────────────────────────────────────────────────────

FACTORS = {
    # ── Momentum (F1) ─────────────────────────────────────────
    # Works well in Bull/trending markets. Degrades and reverses in Bear.
    # HMM Bear regime → suppress these factors.
    "rsi_14":          {"label": "RSI(14)",         "sign": -1, "group": "momentum"},
    "rsi_7":           {"label": "RSI(7)",           "sign": -1, "group": "momentum"},
    "stoch_k":         {"label": "StochRSI %K",      "sign": -1, "group": "momentum"},
    "macd_hist_norm":  {"label": "MACD Histogram",   "sign": +1, "group": "momentum"},
    "roc_5":           {"label": "ROC(5)",            "sign": +1, "group": "momentum"},
    "roc_10":          {"label": "ROC(10)",           "sign": +1, "group": "momentum"},
    "cci_20":          {"label": "CCI(20)",           "sign": +1, "group": "momentum"},

    # ── Trend (F2) ────────────────────────────────────────────
    # Confirm macro direction. High value in Bull and Bear (directional).
    # Suppress in Range (choppy EMA crossovers = noise).
    "dist_ema50":      {"label": "Dist EMA50",        "sign": +1, "group": "trend"},
    "dist_ema9":       {"label": "Dist EMA9",         "sign": +1, "group": "trend"},
    "ema_cross_norm":  {"label": "EMA Cross",         "sign": +1, "group": "trend"},
    "adx":             {"label": "ADX",               "sign": +1, "group": "trend"},
    "above_ema50":     {"label": "Above EMA50",       "sign": +1, "group": "trend"},
    "above_ema200":    {"label": "Above EMA200",      "sign": +1, "group": "trend"},

    # ── Quality / Mean-Reversion (F6) ─────────────────────────
    # Measures oversold extremes and defensive vol characteristics.
    # HMM Bear regime → BOOST these. Stocks that hold up at extremes
    # are the ones worth buying; high vol = forced selling = opportunity.
    "atr_rank":        {"label": "ATR Rank",          "sign": -1, "group": "quality"},
    "pct_b":           {"label": "BB %B",             "sign": -1, "group": "quality"},
    "realvol_5":       {"label": "Realised Vol 5d",   "sign": -1, "group": "quality"},

    # ── Volume (F3) ──────────────────────────────────────────
    # Capitulation volume in Bear = reversal. Accumulation volume in Bull = continuation.
    # Relevant across all regimes but interpretation shifts.
    "obv_slope":       {"label": "OBV Slope",         "sign": +1, "group": "volume"},
    "mfi_14":          {"label": "MFI(14)",           "sign": +1, "group": "volume"},
    "vol_ratio_5":     {"label": "Vol Ratio 5d",      "sign": +1, "group": "volume"},
    "up_vol_ratio":    {"label": "Up-Vol Ratio",      "sign": +1, "group": "volume"},

    # ── Microstructure (F4) ───────────────────────────────────
    # Candle patterns + close-position reveal intrabar conviction.
    # More informative in Bear (hammer = genuine buying at lows).
    "body_ratio":      {"label": "Candle Body Ratio", "sign": +1, "group": "micro"},
    "lower_wick":      {"label": "Lower Wick",        "sign": +1, "group": "micro"},
    "close_position":  {"label": "Close Position",    "sign": +1, "group": "micro"},
}

FACTOR_NAMES = list(FACTORS.keys())

# Factor groups — used by HMM regime prior to apply group-level multipliers.
# Keys must match the "group" values in FACTORS above.
FACTOR_GROUPS: dict[str, list[str]] = {
    g: [f for f, v in FACTORS.items() if v["group"] == g]
    for g in ("momentum", "trend", "quality", "volume", "micro")
}


# ──────────────────────────────────────────────────────────────
# Persistence
# ──────────────────────────────────────────────────────────────

def _empty_state() -> dict:
    return {
        "ic_history":    {},    # factor → list of {date, ic, regime}
        "weights":       {},    # factor → {overall, bull, bear, range}
        "factor_stats":  {},    # factor → {mean_ic, icir, half_life, n_obs}
        "last_updated":  "",
        "last_regime":   "range",
    }


def _load_state() -> dict:
    if not os.path.exists(ALPHA_STATE_FILE):
        return _empty_state()
    try:
        with open(ALPHA_STATE_FILE) as f:
            s = json.load(f)
        for k, v in _empty_state().items():
            s.setdefault(k, v)
        return s
    except Exception as e:
        logger.warning(f"alpha_state load error: {e}")
        return _empty_state()


def _save_state(state: dict):
    state["last_updated"] = datetime.now().isoformat()
    try:
        with open(ALPHA_STATE_FILE, "w") as f:
            json.dump(state, f, indent=2, default=str)
    except Exception as e:
        logger.error(f"alpha_state save error: {e}")


# ──────────────────────────────────────────────────────────────
# IC Computation (cross-sectional)
# ──────────────────────────────────────────────────────────────

def compute_cross_sectional_ic(
    factor_matrix: np.ndarray,    # shape (n_stocks, n_factors)
    forward_returns: np.ndarray,  # shape (n_stocks,)
    factor_names: list[str],
) -> dict[str, float]:
    """
    Compute cross-sectional Spearman IC for each factor.

    IC = Spearman(factor_values_across_stocks, forward_returns_across_stocks)

    Requires at least 5 stocks for a valid IC observation.
    With ~20 stocks (Nifty50 subset) this is noisy but directionally valid.

    Returns: {factor_name: ic_value}  — NaN if insufficient data.
    """
    n = len(forward_returns)
    if n < 5:
        return {f: float("nan") for f in factor_names}

    ic_values = {}
    for i, fname in enumerate(factor_names):
        fvals = factor_matrix[:, i]
        # Remove rows where either is NaN
        mask = np.isfinite(fvals) & np.isfinite(forward_returns)
        if mask.sum() < 5:
            ic_values[fname] = float("nan")
            continue
        try:
            corr, _ = spearmanr(fvals[mask], forward_returns[mask])
            ic_values[fname] = float(corr) if np.isfinite(corr) else 0.0
        except Exception:
            ic_values[fname] = 0.0
    return ic_values


def compute_time_series_ic(
    factor_series: pd.Series,
    fwd_return_series: pd.Series,
    min_obs: int = IC_MIN_OBSERVATIONS,
) -> float:
    """
    Time-series IC for a single factor on a single stock.
    Useful when cross-sectional universe is too small (<10 stocks).

    IC = Spearman(factor[t], fwd_return[t]) over the last min_obs bars.
    """
    aligned = pd.DataFrame({"f": factor_series, "r": fwd_return_series}).dropna()
    if len(aligned) < min_obs:
        return float("nan")
    try:
        corr, _ = spearmanr(aligned["f"], aligned["r"])
        return float(corr) if np.isfinite(corr) else 0.0
    except Exception:
        return 0.0


# ──────────────────────────────────────────────────────────────
# Alpha Decay (half-life of IC autocorrelation)
# ──────────────────────────────────────────────────────────────

def estimate_alpha_decay(ic_series: list[float]) -> dict:
    """
    Estimate alpha decay from a time series of IC values.

    Method: AR(1) on the IC series.  λ = AC(1).
    Half-life = ln(0.5) / ln(|λ|)  if |λ| < 1, else ∞.

    Returns:
      lambda_   : AR(1) coefficient
      half_life : in observations (bars)
      quality   : "fast" (<3 bars) | "normal" (3-20) | "slow" (>20)
    """
    ic = np.array([x for x in ic_series if np.isfinite(x)])
    if len(ic) < 10:
        return {"lambda_": 0.0, "half_life": 5.0, "quality": "unknown"}

    # AC(1): correlation between ic[t] and ic[t-1]
    ac1 = float(np.corrcoef(ic[:-1], ic[1:])[0, 1]) if len(ic) > 2 else 0.0
    ac1 = float(np.clip(ac1, -0.999, 0.999))

    if abs(ac1) < 0.01:
        half_life = 1.0   # essentially random
    elif abs(ac1) >= 1.0:
        half_life = 999.0
    else:
        half_life = abs(np.log(0.5) / np.log(abs(ac1) + 1e-9))

    quality = "fast" if half_life < 3 else ("slow" if half_life > 20 else "normal")

    return {
        "lambda_":   round(ac1, 4),
        "half_life": round(half_life, 2),
        "quality":   quality,
    }


# ──────────────────────────────────────────────────────────────
# ICIR-Based Weight Learning
# ──────────────────────────────────────────────────────────────

def compute_factor_weights(
    state: dict,
    regime: Optional[str] = None,
    window: int = IC_ROLLING_WINDOW,
    hmm_state_probs: Optional[dict] = None,
) -> dict[str, float]:
    """
    Compute IC-IR based factor weights, blended with an HMM regime prior.

    Pipeline:
      1. Compute raw ICIR-based weight per factor (data-driven, unchanged).
      2. Apply HMM regime prior multiplier per factor group.
         The prior uses SOFT state probabilities (not the hard locked label)
         so the system starts dialling momentum down at P(bear)=40%,
         not only after 3 locked scans — eliminating the regime lag.
      3. Blend: final_w = icir_w × hmm_prior × decay_mult.
      4. Normalise to sum = 1.

    HMM group multipliers (bear example, P_bear=0.7):
      momentum : 1 - 0.7 × 0.7 = 0.51  (momentum heavily suppressed)
      quality  : 1 + 0.7 × 0.8 = 1.56  (quality/mean-reversion boosted)
      trend    : 1 + 0.7 × 0.3 = 1.21  (trend still useful, directionally)
      volume   : 1 + 0.7 × 0.4 = 1.28  (capitulation volume = signal)
      micro    : 1 + 0.7 × 0.2 = 1.14  (hammer candles meaningful at lows)

    hmm_state_probs: {"bull": float, "range": float, "bear": float}
      Pass from hmm_result["state_probs"].  If None, no regime prior applied.

    regime: None = overall weights; "bull"/"bear"/"range" = regime-specific.
    """
    # ── Step 1: ICIR-based weights ────────────────────────────
    weights = {}
    ic_hist = state.get("ic_history", {})

    for fname in FACTOR_NAMES:
        hist = ic_hist.get(fname, [])

        if regime:
            ics = [h["ic"] for h in hist if h.get("regime") == regime and np.isfinite(h["ic"])]
        else:
            ics = [h["ic"] for h in hist if np.isfinite(h["ic"])]

        ics = ics[-window:]

        if len(ics) < IC_MIN_OBSERVATIONS:
            weights[fname] = DECAY_REGULARISE
            continue

        ic_arr  = np.array(ics)
        ic_mean = float(np.mean(ic_arr))
        ic_std  = float(np.std(ic_arr, ddof=1))
        icir    = ic_mean / (ic_std + 1e-9)

        decay_info = estimate_alpha_decay(ics)
        hl = decay_info["half_life"]
        decay_mult = (0.3 if hl <= 2 else 0.7 if hl <= 5 else 1.0 if hl <= 20 else 0.8)

        raw_weight = max(0.0, icir * decay_mult)

        expected_sign = FACTORS[fname]["sign"]
        if ic_mean * expected_sign < 0:
            raw_weight *= 0.5

        weights[fname] = raw_weight + DECAY_REGULARISE

    # ── Step 2: HMM regime prior multiplier ──────────────────
    # Uses SOFT probabilities — no lag from the hysteresis lock.
    if hmm_state_probs:
        p_bull  = float(hmm_state_probs.get("bull",  0.34))
        p_bear  = float(hmm_state_probs.get("bear",  0.33))
        p_range = float(hmm_state_probs.get("range", 0.33))

        # Group multipliers: how each factor group should scale
        # given the current probability-weighted regime mixture.
        #
        # Sign convention: bear penalises momentum, rewards quality.
        # Bull rewards momentum and trend, is neutral on quality.
        # Range rewards volume breakouts, penalises trend.
        #
        # Each coefficient is the signed sensitivity to that regime prob.
        # multiplier = 1 + Σ(regime_prob × sensitivity)
        GROUP_SENSITIVITY = {
            "momentum": {"bull":  0.50, "range":  0.10, "bear": -0.70},
            "trend":    {"bull":  0.40, "range": -0.30, "bear":  0.25},
            "quality":  {"bull": -0.20, "range":  0.10, "bear":  0.80},
            "volume":   {"bull":  0.10, "range":  0.45, "bear":  0.40},
            "micro":    {"bull":  0.10, "range":  0.20, "bear":  0.25},
        }

        for fname in FACTOR_NAMES:
            group = FACTORS[fname].get("group", "momentum")
            sens  = GROUP_SENSITIVITY.get(group, {})
            prior_mult = (
                1.0
                + p_bull  * sens.get("bull",  0.0)
                + p_range * sens.get("range", 0.0)
                + p_bear  * sens.get("bear",  0.0)
            )
            # Floor at 0.1 — no factor completely zeroed by regime alone
            prior_mult = max(0.10, prior_mult)
            weights[fname] = weights[fname] * prior_mult

    # ── Step 3: Normalise ────────────────────────────────────
    total = sum(weights.values())
    if total > 0:
        weights = {k: round(v / total, 6) for k, v in weights.items()}
    else:
        equal = 1.0 / len(FACTOR_NAMES)
        weights = {k: equal for k in FACTOR_NAMES}

    # ── Step 4: Factor Group Exposure Cap ────────────────────
    # Cap total weight per group at GROUP_WEIGHT_CAP to prevent
    # over-concentration when one factor group dominates IC scores.
    # Default 40% per group — e.g. momentum factors cannot exceed 40% total.
    GROUP_CAP = getattr(config, "FACTOR_GROUP_WEIGHT_CAP", 0.40)
    group_totals: dict[str, float] = {}
    for fname, w in weights.items():
        grp = FACTORS.get(fname, {}).get("group", "other")
        group_totals[grp] = group_totals.get(grp, 0.0) + w

    for grp, gtotal in group_totals.items():
        if gtotal > GROUP_CAP:
            scale = GROUP_CAP / gtotal
            for fname in list(weights.keys()):
                if FACTORS.get(fname, {}).get("group") == grp:
                    weights[fname] = round(weights[fname] * scale, 6)

    # Re-normalise after group caps
    total2 = sum(weights.values())
    if total2 > 0:
        weights = {k: round(v / total2, 6) for k, v in weights.items()}

    return weights


# ──────────────────────────────────────────────────────────────
# Online IC Update (called after each scan cycle realises returns)
# ──────────────────────────────────────────────────────────────

def update_factor_ics(
    factor_snapshots: dict[str, dict],       # {symbol: {feature_name: value}}
    realised_returns: dict[str, float],      # {symbol: fwd_return}
    regime: str = "range",
    today: Optional[str] = None,
    hmm_state_probs: Optional[dict] = None, # {"bull": p, "range": p, "bear": p}
) -> dict[str, float]:
    """
    Record one IC observation per factor using the given cross-sectional data.

    factor_snapshots: feature vectors captured at signal time (from extract_features)
    realised_returns: actual H-bar forward returns realised since signal
    regime: market regime at signal time

    Returns: {factor_name: ic_value} for this observation.
    """
    today = today or date.today().isoformat()
    state = _load_state()

    syms = [s for s in factor_snapshots if s in realised_returns]
    if len(syms) < 5:
        logger.debug(f"IC update skipped: only {len(syms)} stocks with returns")
        return {}

    from ml_features import FEATURE_NAMES
    fwd = np.array([realised_returns[s] for s in syms])

    # Build factor matrix
    factor_idx = {fname: FEATURE_NAMES.index(fname) for fname in FACTOR_NAMES if fname in FEATURE_NAMES}
    factor_matrix = np.zeros((len(syms), len(FACTOR_NAMES)))

    for i, sym in enumerate(syms):
        vec = factor_snapshots.get(sym, {})
        for j, fname in enumerate(FACTOR_NAMES):
            fidx = factor_idx.get(fname)
            if fidx is not None and isinstance(vec, (list, np.ndarray)):
                factor_matrix[i, j] = vec[fidx]
            elif isinstance(vec, dict):
                factor_matrix[i, j] = vec.get(fname, 0.0)

    # Cross-sectional IC per factor
    ic_values = compute_cross_sectional_ic(factor_matrix, fwd, FACTOR_NAMES)

    # Append to history
    ic_hist = state.setdefault("ic_history", {})
    for fname, ic in ic_values.items():
        if not np.isfinite(ic):
            continue
        hist = ic_hist.setdefault(fname, [])
        hist.append({"date": today, "ic": round(ic, 6), "regime": regime})
        # Keep only last 252 observations (1 year of daily data)
        if len(hist) > 252:
            ic_hist[fname] = hist[-252:]

    # Recompute factor stats and weights
    factor_stats = {}
    for fname in FACTOR_NAMES:
        ics_all   = [h["ic"] for h in ic_hist.get(fname, []) if np.isfinite(h["ic"])]
        ics_regime = [h["ic"] for h in ic_hist.get(fname, [])
                      if h.get("regime") == regime and np.isfinite(h["ic"])]

        if len(ics_all) >= IC_MIN_OBSERVATIONS:
            ic_arr  = np.array(ics_all[-IC_ROLLING_WINDOW:])
            ic_mean = float(np.mean(ic_arr))
            ic_std  = float(np.std(ic_arr, ddof=1))
            icir    = round(ic_mean / (ic_std + 1e-9), 4)
            decay   = estimate_alpha_decay(ics_all[-60:])
        else:
            ic_mean = icir = 0.0
            decay   = {"lambda_": 0.0, "half_life": 5.0, "quality": "unknown"}

        factor_stats[fname] = {
            "mean_ic":   round(ic_mean, 5),
            "icir":      icir,
            "n_obs":     len(ics_all),
            "n_regime":  len(ics_regime),
            "half_life": decay["half_life"],
            "decay_quality": decay["quality"],
        }

    state["factor_stats"] = factor_stats
    state["last_regime"]  = regime

    # Update weights (overall + per-regime), blended with HMM prior if available
    weights = state.setdefault("weights", {})
    weights["overall"] = compute_factor_weights(state, regime=None,
                                                hmm_state_probs=hmm_state_probs)
    for r in ("bull", "bear", "range"):
        weights[r] = compute_factor_weights(state, regime=r,
                                             hmm_state_probs=hmm_state_probs)

    _save_state(state)
    logger.info(
        f"IC updated: {len(ic_values)} factors × {len(syms)} stocks  regime={regime}  "
        f"top_ic={sorted(ic_values.items(), key=lambda x: -abs(x[1]))[:3]}"
    )
    return ic_values


# ──────────────────────────────────────────────────────────────
# Get IC-Weighted Factor Score (replaces hand-tuned quant_score)
# ──────────────────────────────────────────────────────────────

def get_ic_weighted_score(
    features: np.ndarray,        # from ml_features.extract_features()
    feature_names: list[str],    # ml_features.FEATURE_NAMES
    regime: str = "range",
    hmm_state_probs: Optional[dict] = None,   # live HMM soft probs
) -> dict:
    """
    Compute a weighted factor score using IC-IR learned weights,
    further modulated by the live HMM regime prior.

    When hmm_state_probs is supplied, weights are recomputed on the fly
    with the HMM prior blended in — using SOFT probabilities, not the
    hard locked label.  This eliminates the regime-lag that occurs when
    the hysteresis lock delays the hard label flip by 3+ scans.

    Example: if P(bear)=0.60, momentum factors are down-weighted by ~42%
    and quality/mean-reversion factors are up-weighted by ~48% IMMEDIATELY,
    rather than waiting for the hard lock to flip after 3 consecutive scans.

    Returns:
      score        : float, signed (positive = bullish, negative = bearish)
      signal       : "BUY" | "SELL" | "HOLD"
      confidence   : 0..1
      weights_used : dict {factor: weight}
      ic_quality   : "data-driven" | "prior" | "sparse"
      regime_prior : "hmm_soft" | "regime_label" | "none"
    """
    state   = _load_state()

    # Recompute weights with HMM prior applied on the fly if probs are given
    if hmm_state_probs:
        weights = compute_factor_weights(state, regime=regime,
                                         hmm_state_probs=hmm_state_probs)
        regime_prior_label = "hmm_soft"
    else:
        weights = (state.get("weights", {}).get(regime) or
                   state.get("weights", {}).get("overall") or {})
        regime_prior_label = "regime_label" if weights else "none"

    if not weights:
        weights = {k: 1.0 / len(FACTOR_NAMES) for k in FACTOR_NAMES}
        ic_quality = "prior"
    else:
        n_obs_list = [state.get("factor_stats", {}).get(f, {}).get("n_obs", 0)
                      for f in FACTOR_NAMES]
        ic_quality = "data-driven" if np.mean(n_obs_list) >= IC_MIN_OBSERVATIONS else "sparse"

    # Build factor → value mapping
    f_idx = {name: i for i, name in enumerate(feature_names)}
    score = 0.0

    for fname, w in weights.items():
        if fname not in FACTOR_NAMES:
            continue
        fidx = f_idx.get(fname)
        if fidx is None or fidx >= len(features):
            continue
        fval = float(features[fidx])
        expected_sign = FACTORS[fname]["sign"]
        # Sign-correct: positive contribution = factor aligned with bullish
        score += w * fval * expected_sign

    # Normalise score to [-1, 1] using tanh
    norm_score = float(np.tanh(score * 3))

    # Signal threshold — slightly asymmetric to prefer precision over recall
    if norm_score > 0.20:
        signal = "BUY"
    elif norm_score < -0.20:
        signal = "SELL"
    else:
        signal = "HOLD"

    # Confidence: |norm_score| mapped to [0, 1]
    confidence = min(abs(norm_score) / 0.5, 1.0)

    return {
        "score":        round(score, 6),
        "norm_score":   round(norm_score, 4),
        "signal":       signal,
        "confidence":   round(confidence, 3),
        "ic_quality":   ic_quality,
        "regime_prior": regime_prior_label,
        "weights_used": {k: round(v, 4) for k, v in weights.items()},
    }


# ──────────────────────────────────────────────────────────────
# Get Current Factor Weights (for a given regime)
# ──────────────────────────────────────────────────────────────

def get_regime_weights(regime: str = "range") -> dict[str, float]:
    """Return IC-IR learned weights for current regime. Used by ml_model."""
    state = _load_state()
    return state.get("weights", {}).get(regime, {})


# ──────────────────────────────────────────────────────────────
# Alpha Report
# ──────────────────────────────────────────────────────────────

def print_alpha_report(top_n: int = 15,
                        hmm_state_probs: Optional[dict] = None):
    """
    Print factor alpha quality report.

    If hmm_state_probs is supplied, also shows what the live HMM regime
    prior is doing to each factor group — making it easy to verify that
    the soft-probability blending is working correctly.
    """
    state   = _load_state()
    stats   = state.get("factor_stats", {})
    weights = state.get("weights", {}).get("overall", {})

    print(f"\n{'═'*76}")
    print(f"  Factor Alpha Report — last updated {state.get('last_updated','?')[:19]}")
    print(f"  Universe: {state.get('last_regime','?').upper()} regime  |  "
          f"IC window: {IC_ROLLING_WINDOW} obs  |  N500 cross-section")
    print(f"{'═'*76}")

    # ── HMM group multiplier summary (v15) ───────────────────────────────────
    if hmm_state_probs:
        p_bull  = hmm_state_probs.get("bull",  0.34)
        p_range = hmm_state_probs.get("range", 0.33)
        p_bear  = hmm_state_probs.get("bear",  0.33)
        print(f"  HMM soft probs: 🟢bull={p_bull:.0%}  🟡range={p_range:.0%}  🔴bear={p_bear:.0%}")
        print(f"  Factor-group multipliers from live HMM prior:")
        GROUP_SENS = {
            "momentum": {"bull":  0.50, "range":  0.10, "bear": -0.70},
            "trend":    {"bull":  0.40, "range": -0.30, "bear":  0.25},
            "quality":  {"bull": -0.20, "range":  0.10, "bear":  0.80},
            "volume":   {"bull":  0.10, "range":  0.45, "bear":  0.40},
            "micro":    {"bull":  0.10, "range":  0.20, "bear":  0.25},
        }
        for grp, sens in GROUP_SENS.items():
            mult = max(0.10,
                       1.0 + p_bull*sens["bull"] + p_range*sens["range"] + p_bear*sens["bear"])
            bar  = "█" * int(mult * 5)
            direction = "↑" if mult > 1.05 else ("↓" if mult < 0.95 else "→")
            print(f"    {direction} {grp:<10}  ×{mult:.3f}  {bar}")
        print()

    print(f"  {'Factor':<22}  {'Grp':>5}  {'Mean IC':>8}  {'ICIR':>7}  "
          f"{'Half-Life':>10}  {'Quality':>8}  {'Weight':>8}  {'N':>5}")
    print(f"  {'-'*75}")

    # Sort by ICIR magnitude
    sorted_factors = sorted(
        [(f, stats.get(f, {})) for f in FACTOR_NAMES],
        key=lambda x: -abs(x[1].get("icir", 0))
    )[:top_n]

    for fname, fstat in sorted_factors:
        w       = weights.get(fname, 0)
        mean_ic = fstat.get("mean_ic", 0)
        icir    = fstat.get("icir", 0)
        hl      = fstat.get("half_life", 0)
        qual    = fstat.get("decay_quality", "?")
        n       = fstat.get("n_obs", 0)
        label   = FACTORS.get(fname, {}).get("label", fname)
        grp     = FACTORS.get(fname, {}).get("group", "?")[:5]

        status = "✅" if abs(icir) > 0.3 else ("⚠️" if abs(icir) > 0.1 else "❌")
        print(f"  {status} {label:<20}  {grp:>5}  {mean_ic:>+8.4f}  {icir:>7.3f}  "
              f"{hl:>9.1f}d  {qual:>8}  {w:>8.4f}  {n:>5}")

    # Regime comparison
    reg_weights = state.get("weights", {})
    if any(reg_weights.get(r) for r in ("bull", "bear", "range")):
        print(f"\n  Regime-conditioned weights — top 5 per regime (IC×HMM-prior blend):")
        for regime in ("bull", "range", "bear"):
            rw = reg_weights.get(regime, {})
            if not rw:
                continue
            top = sorted(rw.items(), key=lambda x: -x[1])[:5]
            top_str = "  ".join(
                f"{FACTORS.get(f,{}).get('label',f)[:12]}={v:.3f}" for f, v in top
            )
            icon = {"bull": "🟢", "range": "🟡", "bear": "🔴"}.get(regime, "")
            print(f"    {icon} {regime.upper():<6}: {top_str}")

    print(f"{'═'*76}\n")


# ──────────────────────────────────────────────────────────────
# Pending Feature Snapshot Store (for IC update at realisation)
# ──────────────────────────────────────────────────────────────

_pending_snapshots: dict[str, dict] = {}   # sym → {features, signal_date, regime}


def record_signal_snapshot(
    symbol:   str,
    features: np.ndarray,
    regime:   str,
    signal_date: Optional[str] = None,
):
    """
    Store the feature vector at signal time so we can compute IC when
    the forward return is realised HORIZON bars later.
    Called from main.py when a BUY/SELL signal fires.
    """
    _pending_snapshots[symbol] = {
        "features":    features.tolist(),
        "regime":      regime,
        "signal_date": signal_date or date.today().isoformat(),
    }


def flush_realised_ics(current_prices: dict, portfolio,
                        hmm_state_probs: Optional[dict] = None):
    """
    For each pending snapshot older than HORIZON days, compute the
    realised return and trigger an IC update.
    Called once per scan cycle from main.py.

    hmm_state_probs: live soft HMM state probabilities — forwarded into
      update_factor_ics so weight recomputation uses the regime prior,
      eliminating the lag from the hysteresis lock.
    """
    today  = date.today().isoformat()
    to_flush = {}
    keep = {}

    for sym, snap in _pending_snapshots.items():
        sd = snap.get("signal_date", today)
        try:
            signal_dt = datetime.strptime(sd, "%Y-%m-%d").date()
            age_days  = (date.today() - signal_dt).days
        except Exception:
            age_days  = 0

        if age_days >= HORIZON:
            to_flush[sym] = snap
        else:
            keep[sym] = snap

    _pending_snapshots.clear()
    _pending_snapshots.update(keep)

    if not to_flush:
        return

    # Compute realised returns for flushed snapshots
    realised = {}
    for sym, snap in to_flush.items():
        pos = portfolio.positions.get(sym)
        if pos:
            entry = pos.get("avg_price", 0)
            ltp   = current_prices.get(sym, entry)
            if entry > 0:
                realised[sym] = float(np.log(ltp / entry))

    if len(realised) >= 5:
        factor_snaps = {sym: np.array(to_flush[sym]["features"]) for sym in realised}
        regime = list(to_flush.values())[0].get("regime", "range")
        update_factor_ics(factor_snaps, realised, regime=regime, today=today,
                          hmm_state_probs=hmm_state_probs)
        logger.info(
            f"IC flush: {len(realised)} symbols → IC updated "
            f"(hmm_prior={'yes' if hmm_state_probs else 'no'})"
        )


# ──────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="NIFTY EDGE v13 Alpha Research")
    parser.add_argument("--report",   action="store_true", help="Print factor alpha report")
    parser.add_argument("--reset",    action="store_true", help="Reset alpha state (wipe IC history)")
    parser.add_argument("--top-n",    type=int, default=15, help="Top N factors in report")
    args = parser.parse_args()

    if args.reset:
        import shutil
        if os.path.exists(ALPHA_STATE_FILE):
            shutil.copy(ALPHA_STATE_FILE, ALPHA_STATE_FILE + ".bak")
            os.remove(ALPHA_STATE_FILE)
            print(f"Alpha state reset. Backup at {ALPHA_STATE_FILE}.bak")
        else:
            print("No alpha state file found.")
    elif args.report:
        print_alpha_report(top_n=args.top_n)
    else:
        parser.print_help()
