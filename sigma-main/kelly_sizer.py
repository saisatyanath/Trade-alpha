"""
kelly_sizer.py — NIFTY EDGE v29: Fractional Kelly Position Sizing with Drawdown-Targeted Scaling

Replaces the fixed MAX_POSITION_PCT heuristic with mathematically grounded sizing.

The Problem with Fixed Sizing
──────────────────────────────
MAX_POSITION_PCT = 10% is completely arbitrary. A high-conviction trade with
predicted return 2% and vol 1% should be sized very differently from a marginal
trade with predicted return 0.3% and vol 2%. Fixed sizing either under-bets
strong signals or over-bets weak ones.

The Kelly Criterion
────────────────────
For continuous returns: f* = μ / σ²
  f*  : fraction of portfolio to bet
  μ   : expected return (ML pred_return or IC-weighted score)
  σ²  : variance of returns (historical for this symbol)

Full Kelly is too aggressive (ruin probability non-zero). Fractional Kelly
(typically f*/4) is the standard institutional practice:
  • Full Kelly:     maximises expected log-wealth theoretically
  • Half Kelly:     same growth rate, ~half the drawdown
  • Quarter Kelly:  safe for live trading, still beats equal-weight

Regime Conditioning
────────────────────
Kelly fraction is multiplied by a regime multiplier:
  BULL  × 0.90  (slightly conservative — momentum can reverse)
  RANGE × 0.70  (ranging market — lower conviction)
  BEAR  × 0.30  (bear market — capital preservation priority)
  MACRO × 0.50–1.10  (macro overlay composite from macro_regime.py)

Drawdown-Targeted Kelly Scaling (v29)
──────────────────────────────────────
The dynamic risk multiplier in v28 conditions on regime state, macro overlay,
and confidence — but has no awareness of the portfolio's current equity curve.
A strategy can be in a bull regime with high confidence and still be in a 10%
drawdown from peak, warranting reduced risk.

v29 adds explicit drawdown-targeted Kelly scaling:

  Peak equity is tracked in a rolling state file (peak_equity).
  Current drawdown fraction:  dd = (peak - current) / peak

  Drawdown schedule (configurable via config.py):
    dd < DD_WARN  (default 3%):  no adjustment         → scale = 1.0
    dd < DD_HALF  (default 8%):  linear taper          → scale ∈ [0.5, 1.0)
    dd < DD_STOP  (default 15%): aggressive reduction   → scale ∈ [0.25, 0.5)
    dd ≥ DD_STOP:                floor (capital pres.)  → scale = DD_MIN_SCALE (0.15)

  The drawdown scale is applied AFTER regime/macro multipliers and BEFORE
  CVaR / ADV caps — so the caps remain hard limits regardless.

  Auto-recovery: scale linearly recovers back to 1.0 as equity approaches
  the prior peak (scale = 1 − dd/DD_WARN when recovering through the warn band).

Config keys:
  KELLY_DD_WARN       = 0.03   # 3% drawdown → begin tapering
  KELLY_DD_HALF       = 0.08   # 8%  → 50% of normal sizing
  KELLY_DD_STOP       = 0.15   # 15% → floor sizing
  KELLY_DD_MIN_SCALE  = 0.15   # floor multiplier at/beyond DD_STOP
──────────────────────────
Final size is capped so that this position's marginal CVaR contribution does not
exceed CVaR_BUDGET_PCT of total portfolio CVaR. This prevents a single large-cap
position from dominating tail risk even when Kelly is high.

Output
───────
kelly_position_size() returns:
  recommended_pct  : fraction of portfolio (0..MAX_KELLY_PCT)
  kelly_raw        : uncapped fractional Kelly
  regime_mult      : regime multiplier applied
  cvar_capped      : bool — was the size CVaR-capped?
  reason           : human-readable sizing rationale

Integration (arbiter.py — replaces G11 target_weight):
  from kelly_sizer import kelly_position_size
  ks = kelly_position_size(sym, analysis, portfolio, regime, hmm_result, macro_overlay)
  target_weight = ks["recommended_pct"]
"""

import logging
import math
from typing import Optional

import numpy as np

import config

logger = logging.getLogger(__name__)

# ── v26 Fix 2: Adaptive interval norm (rolling median of observed widths) ──
# v25 used a fixed KELLY_INTERVAL_NORM_WIDTH = 0.04.  This is an arbitrary
# constant that controls what "average uncertainty" looks like.  When the
# ML model improves (tighter intervals) or market volatility rises (wider
# intervals), the fixed norm mis-calibrates the multiplier: it either
# systematically over- or under-sizes all positions.
#
# Fix: maintain a rolling buffer of recent interval_width observations.
# The adaptive norm = rolling median of the last N widths.
# This ensures the multiplier is always centred around 1.0 on average,
# regardless of the model's current calibration state.
from collections import deque as _deque
_interval_width_history: _deque = _deque(maxlen=200)  # last 200 signals

def _get_adaptive_interval_norm() -> float:
    """Return rolling median of recent interval widths, or config fallback."""
    if len(_interval_width_history) >= 10:
        return float(np.median(list(_interval_width_history)))
    return getattr(config, "KELLY_INTERVAL_NORM_WIDTH", 0.04)

# ── Config keys (all have safe defaults) ─────────────────────
KELLY_FRACTION          = getattr(config, "KELLY_FRACTION",       0.25)   # quarter Kelly
MAX_KELLY_PCT           = getattr(config, "MAX_KELLY_PCT",         0.15)   # 15% hard cap
MIN_KELLY_PCT           = getattr(config, "MIN_KELLY_PCT",         0.01)   # 1% floor
CVAR_BUDGET_PCT         = getattr(config, "KELLY_CVAR_BUDGET_PCT", 0.20)   # max 20% portfolio CVaR
KELLY_LOOKBACK_DAYS     = getattr(config, "KELLY_LOOKBACK_DAYS",   60)     # vol estimation window

# Regime multipliers
REGIME_MULTIPLIERS = {
    "bull":  getattr(config, "KELLY_MULT_BULL",  0.90),
    "range": getattr(config, "KELLY_MULT_RANGE", 0.70),
    "bear":  getattr(config, "KELLY_MULT_BEAR",  0.30),
}

# ── v29: Drawdown-targeted Kelly scaling ─────────────────────
_DD_WARN      = getattr(config, "KELLY_DD_WARN",      0.03)   # 3%  → begin taper
_DD_HALF      = getattr(config, "KELLY_DD_HALF",      0.08)   # 8%  → 50% sizing
_DD_STOP      = getattr(config, "KELLY_DD_STOP",      0.15)   # 15% → floor
_DD_MIN_SCALE = getattr(config, "KELLY_DD_MIN_SCALE", 0.15)   # floor multiplier

# Peak-equity state (in-process; also persisted to kelly_dd_state.json)
import json as _json
import os as _os
from pathlib import Path as _Path

_DD_STATE_PATH = _Path(_os.path.dirname(__file__)) / "kelly_dd_state.json"
_peak_equity: float = 0.0   # highest portfolio value seen this session


def _load_peak_equity():
    global _peak_equity
    try:
        if _DD_STATE_PATH.exists():
            d = _json.loads(_DD_STATE_PATH.read_text())
            _peak_equity = float(d.get("peak_equity", 0.0))
    except Exception:
        pass


def _save_peak_equity():
    try:
        _DD_STATE_PATH.write_text(_json.dumps({
            "peak_equity": _peak_equity,
            "updated_at":  __import__("datetime").datetime.now().isoformat(),
        }, indent=2))
    except Exception:
        pass


_load_peak_equity()


def update_peak_equity(current_equity: float):
    """Call this each bar/session with the current portfolio NAV.
    Maintains the rolling peak used by drawdown_scale()."""
    global _peak_equity
    if current_equity > _peak_equity:
        _peak_equity = current_equity
        _save_peak_equity()


def drawdown_scale(current_equity: float) -> tuple[float, float, str]:
    """Compute Kelly drawdown scaling factor.

    Returns (scale, drawdown_fraction, label) where:
      scale             : float in [DD_MIN_SCALE, 1.0] — multiply Kelly by this
      drawdown_fraction : current dd from peak (0.0 = at peak, 0.15 = 15% below)
      label             : human-readable tier

    The scale follows a piecewise linear schedule:
      dd ∈ [0,        DD_WARN)  → 1.0
      dd ∈ [DD_WARN,  DD_HALF)  → linear 1.0 → 0.5
      dd ∈ [DD_HALF,  DD_STOP)  → linear 0.5 → DD_MIN_SCALE
      dd ≥ DD_STOP              → DD_MIN_SCALE (floor)
    """
    global _peak_equity
    update_peak_equity(current_equity)

    if _peak_equity <= 0:
        return 1.0, 0.0, "no_peak"

    dd = max(0.0, (_peak_equity - current_equity) / _peak_equity)

    if dd < _DD_WARN:
        scale = 1.0
        label = "healthy"
    elif dd < _DD_HALF:
        # Linear taper 1.0 → 0.5 over [DD_WARN, DD_HALF]
        t     = (dd - _DD_WARN) / (_DD_HALF - _DD_WARN)
        scale = 1.0 - 0.5 * t
        label = "warn"
    elif dd < _DD_STOP:
        # Linear taper 0.5 → DD_MIN_SCALE over [DD_HALF, DD_STOP]
        t     = (dd - _DD_HALF) / (_DD_STOP - _DD_HALF)
        scale = 0.5 - (0.5 - _DD_MIN_SCALE) * t
        label = "reduce"
    else:
        scale = _DD_MIN_SCALE
        label = "floor"

    return float(np.clip(scale, _DD_MIN_SCALE, 1.0)), round(dd, 4), label


# ─────────────────────────────────────────────────────────────
# Volatility Estimation
# ─────────────────────────────────────────────────────────────

def _estimate_vol(symbol: str, lookback: int = KELLY_LOOKBACK_DAYS) -> float:
    """
    Estimate annualised daily return volatility for a symbol.
    Uses historical data from data_engine; falls back to 2% daily vol assumption.
    """
    try:
        from data_engine import get_historical
        df = get_historical(symbol, days=lookback, interval="day")
        if df is None or len(df) < 10:
            return 0.02   # 2% daily vol fallback
        closes = df["close"].values.astype(float)
        log_rets = np.diff(np.log(closes))
        vol = float(np.std(log_rets, ddof=1))
        return max(vol, 0.005)   # floor at 0.5% to avoid division by near-zero
    except Exception:
        return 0.02


# ─────────────────────────────────────────────────────────────
# Macro Overlay Multiplier
# ─────────────────────────────────────────────────────────────

def _macro_multiplier(macro_overlay: Optional[dict] = None) -> float:
    """
    Convert macro composite score to a Kelly multiplier.
    macro_overlay["position_size_multiplier"] is already computed by macro_regime.py.
    Clamp to [0.3, 1.1] so macro never more than 10% above base or 70% below.
    """
    if not macro_overlay:
        return 1.0
    raw = float(macro_overlay.get("position_size_multiplier", 1.0))
    return float(np.clip(raw, 0.30, 1.10))


# ─────────────────────────────────────────────────────────────
# CVaR Contribution Cap
# ─────────────────────────────────────────────────────────────

def _cvar_cap(
    symbol:          str,
    proposed_pct:    float,
    portfolio_value: float,
    current_positions: dict,
) -> tuple[float, bool]:
    """
    Cap proposed size so its marginal CVaR contribution ≤ CVAR_BUDGET_PCT.

    Uses a simplified parametric CVaR:
      CVaR_i = position_value × vol_i × z_99  (99% 1-day)

    If total portfolio CVaR would exceed 5% of portfolio value after this
    position, reduce the proposed_pct proportionally.

    Returns (capped_pct, was_capped).
    """
    z_99 = 2.326   # 99% z-score
    try:
        pos_value = proposed_pct * portfolio_value

        # New position CVaR
        vol_i  = _estimate_vol(symbol)
        cvar_i = pos_value * vol_i * z_99

        # Existing portfolio CVaR (sum of individual CVaRs — conservative, ignores diversification)
        total_cvar = cvar_i
        for sym, pos in current_positions.items():
            pv     = pos.get("avg_price", 0) * pos.get("qty", 0)
            vol_j  = _estimate_vol(sym, lookback=20)   # short lookback for existing positions
            total_cvar += pv * vol_j * z_99

        cvar_budget = portfolio_value * CVAR_BUDGET_PCT

        if total_cvar > cvar_budget and cvar_i > 0:
            # Scale down proportionally
            scale = max(0.0, (cvar_budget - (total_cvar - cvar_i)) / cvar_i)
            capped = max(MIN_KELLY_PCT, proposed_pct * scale)
            return capped, True

        return proposed_pct, False

    except Exception:
        return proposed_pct, False


# ─────────────────────────────────────────────────────────────
# ADV Capacity Constraint
# ─────────────────────────────────────────────────────────────

# Max fraction of 30-day average daily turnover we are willing to represent.
# At 20% participation the square-root impact model gives roughly
# sqrt(0.20) × η × σ ≈ 6–12 bps for NSE large-caps — acceptable.
# For mid-caps use a tighter cap; override via config.KELLY_MAX_ADV_PARTICIPATION.
_MAX_ADV_PARTICIPATION = getattr(config, "KELLY_MAX_ADV_PARTICIPATION", 0.20)


def _adv_capacity_cap(
    symbol:          str,
    proposed_pct:    float,
    portfolio_value: float,
) -> tuple[float, bool, float]:
    """
    Cap proposed position size so it does not exceed MAX_ADV_PARTICIPATION
    of the symbol's 30-day average daily turnover (ADT in ₹).

    This closes the gap flagged in the institutional review: the system
    had no concept of at what AUM the alpha degrades.

    Steps:
      1. Fetch 30-day avg daily volume (shares) from data_engine.
      2. Convert to ADT (₹) using current LTP.
      3. Max position ₹ = _MAX_ADV_PARTICIPATION × ADT.
      4. Convert to portfolio fraction.
      5. Return min(proposed_pct, capacity_pct), was_capped, adv_cap_pct.

    Returns (capped_pct, was_capped, adv_cap_pct).
    adv_cap_pct = 1.0 means no data available — no cap applied.
    """
    try:
        from data_engine import get_historical
        df = get_historical(symbol, days=35, interval="day")
        if df is None or len(df) < 10:
            return proposed_pct, False, 1.0

        # 30-day avg daily volume (shares)
        avg_vol = float(df["volume"].tail(30).mean())
        if avg_vol <= 0:
            return proposed_pct, False, 1.0

        # Use last close as price proxy (avoids a live quote call)
        ltp = float(df["close"].iloc[-1])
        if ltp <= 0:
            return proposed_pct, False, 1.0

        # Average daily turnover in ₹
        adt_inr = avg_vol * ltp

        # Max safe position ₹
        max_pos_inr = _MAX_ADV_PARTICIPATION * adt_inr

        # Convert to portfolio fraction
        adv_cap_pct = max_pos_inr / max(portfolio_value, 1.0)
        adv_cap_pct = float(np.clip(adv_cap_pct, MIN_KELLY_PCT, MAX_KELLY_PCT))

        if proposed_pct > adv_cap_pct:
            logger.debug(
                f"Kelly ADV cap [{symbol}]: {proposed_pct:.2%} → {adv_cap_pct:.2%} "
                f"(ADT=₹{adt_inr/1e5:.1f}L, max={_MAX_ADV_PARTICIPATION:.0%} of ADT)"
            )
            return adv_cap_pct, True, adv_cap_pct
        return proposed_pct, False, adv_cap_pct

    except Exception as e:
        logger.debug(f"ADV cap skipped for {symbol} (non-fatal): {e}")
        return proposed_pct, False, 1.0




def kelly_position_size(
    symbol:        str,
    analysis,                          # AnalysisResult from arbiter
    portfolio,                         # Portfolio object
    regime:        str = "range",
    hmm_result:    Optional[dict] = None,
    macro_overlay: Optional[dict] = None,
    min_pct:       float = MIN_KELLY_PCT,
    max_pct:       float = MAX_KELLY_PCT,
) -> dict:
    """
    Compute fractional Kelly position size for a BUY signal.

    Steps:
      1. Estimate μ from ML prediction (pred_return) or quant_score proxy
      2. Estimate σ² from historical daily volatility
      3. Compute full Kelly: f* = μ / σ²
      4. Apply fraction (quarter Kelly): f = KELLY_FRACTION × f*
      5. Apply regime multiplier (bull/range/bear × macro composite)
      6. Apply CVaR tail-risk budget cap
      7. Clamp to [MIN_KELLY_PCT, MAX_KELLY_PCT]

    Returns dict with:
      recommended_pct   : final position size as fraction of portfolio
      kelly_raw         : uncapped Kelly fraction
      kelly_fractional  : after applying KELLY_FRACTION
      regime_mult       : combined regime × macro multiplier
      cvar_capped       : bool
      confidence_mult   : ML confidence adjustment
      reason            : human-readable summary
    """
    try:
        # ── Step 1: Expected return (μ) ──────────────────────
        # Primary: ML 5-day predicted return (if available and positive)
        # Fallback: IC-weighted quant_score normalised to return space
        ml_pred = float(getattr(analysis, "ml_pred_return",
                                getattr(analysis, "ml_pred_pct", 0.0)) or 0.0)
        if abs(ml_pred) > 1.0:
            ml_pred /= 100.0   # convert pct to decimal if needed

        quant_s = float(getattr(analysis, "quant_score", 0.0) or 0.0)
        # Quant score is dimensionless; approximate μ as score × 0.002 (2bps per unit)
        quant_mu = quant_s * 0.002

        # Use ML if available and positive, else quant proxy
        if ml_pred > 0.0001:
            mu = ml_pred
            mu_source = "ml_pred"
        elif quant_mu > 0.0001:
            mu = quant_mu
            mu_source = "quant_proxy"
        else:
            # No positive expected return — size at floor
            return {
                "recommended_pct": min_pct,
                "kelly_raw":       0.0,
                "kelly_fractional":0.0,
                "regime_mult":     1.0,
                "cvar_capped":     False,
                "confidence_mult": 0.0,
                "reason":          f"μ={ml_pred:.4f} ≤ 0 — min size",
            }

        # ── Step 2: Variance (σ²) ────────────────────────────
        sigma    = _estimate_vol(symbol)
        sigma_sq = sigma ** 2

        # ── Step 3: Full Kelly ───────────────────────────────
        kelly_full = mu / sigma_sq if sigma_sq > 0 else 0.0

        # ── Step 4: Fractional Kelly ─────────────────────────
        kelly_frac = KELLY_FRACTION * kelly_full

        # ── Step 5: Uncertainty-weighted signal sizing (v24) ─────────────
        # v23 used only ai_confidence (a coarse 0–1 scalar).
        # v24 uses the ML quantile interval (Q10–Q90) as the primary
        # uncertainty signal — this is the correct institutional measure:
        #
        #   weight ∝ (expected_return / risk) × (1 / interval_width)
        #
        # A tight Q10–Q90 band → high conviction → scale UP Kelly.
        # A wide band (uncertain model) → scale DOWN regardless of point estimate.
        #
        # We blend both signals:
        #   uncertainty_mult = α × interval_mult + (1-α) × conf_mult
        # where α = KELLY_UNCERTAINTY_WEIGHT (default 0.6)
        # giving the interval 60% of the weighting and raw confidence 40%.

        # --- Raw confidence component (unchanged from v23) ---
        conf = float(getattr(analysis, "ai_confidence",
                             getattr(analysis, "ml_confidence", 0.5)) or 0.5)
        conf_mult = 0.4 + 0.6 * conf   # linear: conf=1.0→1.0×, conf=0.5→0.6×

        # --- Q10/Q90 interval component (new v24) ---
        q10 = float(getattr(analysis, "ml_q10", 0.0) or 0.0)
        q90 = float(getattr(analysis, "ml_q90", 0.0) or 0.0)
        interval_width = abs(q90 - q10)

        # Normalise: typical NSE interval_width ≈ 0.04 (4%) → mult = 1.0
        # Tighter (0.02) → 1.33×; Wider (0.08) → 0.67×
        # v26: adaptive interval norm — rolling median of recent widths
        if interval_width > 0.001:
            _interval_width_history.append(interval_width)
            _INTERVAL_NORM = _get_adaptive_interval_norm()
            interval_mult  = float(np.clip(_INTERVAL_NORM / interval_width, 0.3, 2.0))
            interval_source = "q10_q90_adaptive"
        else:
            # Fallback when quantile models not yet trained
            interval_mult = conf_mult
            interval_source = "fallback_conf"

        # --- Blend ---
        _uw = getattr(config, "KELLY_UNCERTAINTY_WEIGHT", 0.6)  # weight on interval signal
        combined_uncertainty = _uw * interval_mult + (1.0 - _uw) * conf_mult
        combined_uncertainty = float(np.clip(combined_uncertainty, 0.2, 1.5))

        kelly_conf = kelly_frac * combined_uncertainty
        # Preserve conf_mult for backward-compat reporting
        conf_mult  = combined_uncertainty

        # ── Step 6: Regime multiplier ─────────────────────────
        regime_base = REGIME_MULTIPLIERS.get(regime, 0.70)

        # HMM soft probability blend (avoids lock-lag — same approach as adaptive weights)
        if hmm_result:
            p = hmm_result.get("state_probs", {})
            p_bull  = float(p.get("bull",  0.34))
            p_range = float(p.get("range", 0.33))
            p_bear  = float(p.get("bear",  0.33))
            regime_base = (
                p_bull  * REGIME_MULTIPLIERS["bull"] +
                p_range * REGIME_MULTIPLIERS["range"] +
                p_bear  * REGIME_MULTIPLIERS["bear"]
            )

        macro_mult   = _macro_multiplier(macro_overlay)
        combined_mult = regime_base * macro_mult

        kelly_regime = kelly_conf * combined_mult

        # ── Step 6b (v29): Drawdown-targeted Kelly scaling ───
        # Compute current portfolio equity for drawdown tracking
        portfolio_value = getattr(portfolio, "cash", 100_000)
        for pos in getattr(portfolio, "positions", {}).values():
            portfolio_value += pos.get("avg_price", 0) * pos.get("qty", 0)

        dd_scale, dd_frac, dd_label = drawdown_scale(portfolio_value)
        kelly_regime_dd = kelly_regime * dd_scale

        if dd_scale < 1.0:
            logger.info(
                f"Kelly [{symbol}]: drawdown={dd_frac:.1%} "
                f"tier={dd_label} scale=×{dd_scale:.2f} "
                f"({kelly_regime:.4f}→{kelly_regime_dd:.4f})"
            )

        # ── Step 7: CVaR tail-risk budget cap ────────────────
        kelly_pre_cvar = float(np.clip(kelly_regime_dd, 0.0, max_pct * 2))
        kelly_cvar, cvar_capped = _cvar_cap(
            symbol, kelly_pre_cvar, portfolio_value,
            getattr(portfolio, "positions", {})
        )

        # ── Step 8a: ADV capacity constraint ─────────────────
        # Prevent position from exceeding MAX_ADV_PARTICIPATION of daily turnover.
        # This closes the capacity-model gap: the system now knows when a
        # position size would move the market at a given AUM level.
        kelly_adv, adv_capped, adv_cap_pct = _adv_capacity_cap(
            symbol, kelly_cvar, portfolio_value
        )

        # ── Step 9: Final clamp ───────────────────────────────
        final = float(np.clip(kelly_adv, min_pct, max_pct))

        reason = (
            f"μ={mu:.4f}({mu_source}) σ={sigma:.3f} "
            f"Kelly={kelly_full:.3f} "
            f"×{KELLY_FRACTION}={kelly_frac:.3f} "
            f"×unc({interval_source} iw={interval_width:.3f})={combined_uncertainty:.3f} "
            f"×regime{combined_mult:.2f}={kelly_regime:.3f} "
            f"×dd({dd_label} dd={dd_frac:.1%})={dd_scale:.2f}→{kelly_regime_dd:.3f}"
            f"{' CVaR-capped' if cvar_capped else ''}"
            f"{' ADV-capped' if adv_capped else ''} "
            f"→ {final:.2%}"
        )

        logger.debug(f"Kelly [{symbol}]: {reason}")

        return {
            "recommended_pct":    round(final, 4),
            "kelly_raw":          round(kelly_full, 4),
            "kelly_fractional":   round(kelly_frac, 4),
            "regime_mult":        round(combined_mult, 3),
            "cvar_capped":        cvar_capped,
            "adv_capped":         adv_capped,
            "adv_cap_pct":        round(adv_cap_pct, 4),
            "confidence_mult":    round(conf_mult, 3),
            "interval_width":     round(interval_width, 4),
            "interval_mult":      round(interval_mult if interval_source == "q10_q90" else 0.0, 3),
            "uncertainty_source": interval_source,
            "dd_scale":           round(dd_scale, 3),
            "dd_fraction":        round(dd_frac, 4),
            "dd_tier":            dd_label,
            "peak_equity":        round(_peak_equity, 2),
            "reason":             reason,
        }

    except Exception as e:
        logger.warning(f"Kelly sizing failed for {symbol} (non-fatal): {e}")
        return {
            "recommended_pct": float(np.clip(
                getattr(config, "MAX_POSITION_PCT", 10) / 100, min_pct, max_pct
            )),
            "kelly_raw":       0.0,
            "kelly_fractional":0.0,
            "regime_mult":     1.0,
            "cvar_capped":     False,
            "adv_capped":      False,
            "adv_cap_pct":     1.0,
            "confidence_mult": 0.5,
            "reason":          f"fallback (error: {e})",
        }


# ─────────────────────────────────────────────────────────────
# Report
# ─────────────────────────────────────────────────────────────

def print_kelly_report(result: dict, symbol: str = ""):
    """Print a human-readable Kelly sizing summary."""
    print(f"\n  Kelly Sizing [{symbol}]")
    print(f"  {'─'*50}")
    print(f"  Raw Kelly:        {result['kelly_raw']:.4f} ({result['kelly_raw']*100:.1f}%)")
    print(f"  Fractional (×{KELLY_FRACTION}): {result['kelly_fractional']:.4f}")
    print(f"  Regime mult:      ×{result['regime_mult']:.3f}")
    print(f"  Conf mult:        ×{result['confidence_mult']:.3f}")
    dd_pct = result.get('dd_fraction', 0.0) * 100
    dd_tier = result.get('dd_tier', 'n/a')
    dd_scale = result.get('dd_scale', 1.0)
    print(f"  Drawdown scale:   ×{dd_scale:.2f}  (dd={dd_pct:.1f}% tier={dd_tier})")
    print(f"  CVaR capped:      {'yes' if result['cvar_capped'] else 'no'}")
    adv_cap = result.get('adv_cap_pct', 1.0)
    adv_str = f"yes (cap={adv_cap:.2%})" if result.get('adv_capped') else 'no'
    print(f"  ADV capped:       {adv_str}")
    print(f"  ► Final size:     {result['recommended_pct']:.2%} of portfolio")
    print(f"  Reason: {result['reason'][:100]}")
