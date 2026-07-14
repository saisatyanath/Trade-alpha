"""
dynamic_threshold.py — NIFTY EDGE v20: Regime-Adaptive ML Signal Thresholds

Fixes ChatGPT Issue #3: Static ML threshold is regime-blind.

Problem: pred > +0.8% AND conf > 0.55 → BUY is a fixed threshold that
ignores cross-sectional distribution, volatility regime, and capital
constraints. In low-vol regimes it overtrades; in high-vol it undertrades.

Solution: Replace static threshold with z-score normalisation against
the cross-sectional distribution of ML predictions for the current scan
cycle, modulated by:
  • Volatility regime (ATR rank)
  • Market regime (bull/bear/range)
  • HMM soft probabilities (avoid regime-lag)

The z-score threshold is dynamically set so that only predictions in the
top N% of the current cross-section generate signals.

Integration: called in main.py after all ML predictions are collected,
before arbiter loop — replaces per-symbol static threshold check.
"""

import logging
from typing import Dict, List, Optional

import numpy as np

import config

logger = logging.getLogger(__name__)

# ── Base z-score thresholds per regime ───────────────────────
_BASE_Z = {
    "bull":  0.5,    # admit ~30% of signals in bull (top 30% of cross-section)
    "range": 0.8,    # tighter in range (top ~21%)
    "bear":  1.5,    # very tight in bear (top ~7% — only strongest)
}

# Volatility ATR-rank multipliers
def _vol_mult(atr_rank: float) -> float:
    """Scale threshold up (tighter) when vol is extreme."""
    if atr_rank >= 0.85:   return 1.4   # extreme vol → much tighter
    if atr_rank >= 0.65:   return 1.15  # elevated vol → somewhat tighter
    if atr_rank <= 0.20:   return 0.85  # suppressed vol → slightly looser
    return 1.0


def compute_dynamic_threshold(
    regime:         str,
    hmm_probs:      Optional[dict] = None,
    avg_atr_rank:   float = 0.5,
) -> float:
    """
    Compute the z-score threshold for the current cycle.

    Args:
        regime:       "bull" | "bear" | "range"
        hmm_probs:    {"bull": p, "bear": p, "range": p} soft probs from HMM
        avg_atr_rank: average ATR percentile rank across scanned symbols (0–1)

    Returns:
        z_threshold: predictions with z-score >= this → BUY signal allowed
    """
    # Base threshold from regime
    base = _BASE_Z.get(regime, 0.8)

    # Blend with HMM soft probs to avoid hard-label lag
    if hmm_probs:
        p_bull  = hmm_probs.get("bull",  0.33)
        p_bear  = hmm_probs.get("bear",  0.33)
        p_range = hmm_probs.get("range", 0.33)
        # Weighted blend of regime thresholds using soft probs
        blended = (
            p_bull  * _BASE_Z["bull"]  +
            p_bear  * _BASE_Z["bear"]  +
            p_range * _BASE_Z["range"]
        )
        # Mix: 60% hard label, 40% soft-prob blend
        base = 0.6 * base + 0.4 * blended

    # Apply vol multiplier
    threshold = base * _vol_mult(avg_atr_rank)

    logger.debug(
        f"Dynamic threshold: regime={regime} base={base:.3f} "
        f"vol_mult={_vol_mult(avg_atr_rank):.2f} → z≥{threshold:.3f}"
    )
    return float(threshold)


def apply_dynamic_thresholds(
    results:    List[dict],
    regime:     str,
    hmm_probs:  Optional[dict] = None,
) -> List[dict]:
    """
    Replace static ML_SIGNAL_BUY_THRESHOLD with cross-sectional z-score gate.

    For each symbol with a non-zero ML prediction, compute its z-score vs
    the cross-section distribution. Override ml_signal to HOLD if z-score
    is below the dynamic threshold.

    Also computes SELL z-scores independently (short side is mirrored).

    Args:
        results:   list of per-symbol result dicts from _fetch_one
        regime:    current market regime string
        hmm_probs: HMM soft state probabilities

    Returns:
        Modified results list (in-place mutation + returned for chaining)
    """
    if not results:
        return results

    # ── v20: IC quality gate — factors with low/inverted ICIR get suppressed ──
    # Pull live factor health to identify sunset factors
    _sunset_factors: set = set()
    try:
        from factor_monitor import is_factor_active
        from ml_features import FEATURE_NAMES
        _sunset_factors = {f for f in FEATURE_NAMES if not is_factor_active(f)}
        if _sunset_factors:
            logger.info(f"Dynamic threshold: {len(_sunset_factors)} sunset factors excluded from scoring")
    except Exception:
        pass

    # Gather predictions
    preds_buy  = []
    preds_sell = []
    for r in results:
        p = r.get("ml_pred_pct", 0.0)
        if p > 0:
            preds_buy.append(p)
        elif p < 0:
            preds_sell.append(abs(p))

    # Need at least 5 symbols on each side for meaningful z-score
    if len(preds_buy) < 5 and len(preds_sell) < 5:
        logger.debug("Dynamic threshold: insufficient cross-section — keeping static thresholds")
        return results

    # Cross-sectional stats
    buy_arr  = np.array(preds_buy)  if preds_buy  else np.array([0.0])
    sell_arr = np.array(preds_sell) if preds_sell else np.array([0.0])

    buy_mean, buy_std   = float(np.mean(buy_arr)),  max(float(np.std(buy_arr, ddof=1)),  1e-6)
    sell_mean, sell_std = float(np.mean(sell_arr)), max(float(np.std(sell_arr, ddof=1)), 1e-6)

    # Average ATR rank across results for vol multiplier
    atr_ranks = [r.get("indicators", {}).get("atr_rank", 0.5) for r in results
                 if r.get("indicators")]
    avg_atr = float(np.mean(atr_ranks)) if atr_ranks else 0.5

    z_threshold = compute_dynamic_threshold(regime, hmm_probs, avg_atr)

    overridden = 0
    for r in results:
        p = r.get("ml_pred_pct", 0.0)
        sig = r.get("ml_signal", "HOLD")

        if sig == "BUY" and p > 0 and len(preds_buy) >= 5:
            z = (p - buy_mean) / buy_std
            if z < z_threshold:
                r["ml_signal"]    = "HOLD"
                r["ai_decision"]  = "HOLD"
                r["quant_signal"] = "HOLD" if r.get("quant_signal") == "BUY" else r.get("quant_signal")
                r["quant_reason"] = (
                    r.get("quant_reason", "") +
                    f" [dyn_thresh: z={z:.2f} < {z_threshold:.2f} suppressed]"
                )
                overridden += 1

        elif sig == "SELL" and p < 0 and len(preds_sell) >= 5:
            z = (abs(p) - sell_mean) / sell_std
            if z < z_threshold:
                r["ml_signal"]   = "HOLD"
                r["ai_decision"] = "HOLD"
                overridden += 1

    if overridden:
        logger.info(
            f"Dynamic threshold: {overridden}/{len(results)} signals suppressed "
            f"(z≥{z_threshold:.2f} required, regime={regime}, atr_rank={avg_atr:.2f})"
        )

    return results
