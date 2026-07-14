"""
mvo_optimizer.py — NIFTY EDGE v30: Portfolio-Aware MVO Weight Engine

Replaces per-symbol Kelly sizing with a portfolio-level mean-variance
optimiser that is covariance-aware.

Problem with per-symbol Kelly:
  Kelly(HDFC Bank) and Kelly(ICICI Bank) are computed independently.
  Both might be 8% of portfolio. But they're 0.85 correlated.
  The combined position has far less diversification than two independent
  8% bets — you're effectively taking a 16% correlated banking bet.

  Per-symbol Kelly has zero awareness of this. MVO solves it.

Portfolio Construction:
  Maximize: w'μ − (γ/2) w'Σw − λ_tc × ‖w − w_prev‖₁
  Subject to:
    Σw_i = 1  (fully invested)
    0 ≤ w_i ≤ MAX_WEIGHT  (position cap, default 15%)
    w_i = 0 for SELL signals  (direction constraint from arbiter)

  μ  : expected return per stock (ML pred_return × confidence)
  Σ  : Ledoit-Wolf shrunk covariance (60-day daily returns)
  γ  : risk aversion (default 2.0)
  λ_tc: turnover penalty (default 0.005 — 50bps TC per full rebalance)
  w_prev: current portfolio weights (from portfolio.py)

This module DOES NOT replace the arbiter's BUY/SELL decision.
It answers: "given the arbiter's approved BUY candidates, how much
should we allocate to each one?" — a sizing question, not a signal question.

Integration:
  Called from arbiter.py at the end of a scan cycle, after all gate
  checks have passed. Returns target weights that the arbiter then
  executes toward via TWAP.

  from mvo_optimizer import compute_mvo_weights
  weights = compute_mvo_weights(
      candidates=approved_symbols,
      mu_dict={"RELIANCE": 0.012, "TCS": 0.008},
      returns_df=historical_returns,
      current_weights={"RELIANCE": 0.05},
  )
  # weights = {"RELIANCE": 0.092, "TCS": 0.071, ...}

Fallback:
  If optimisation fails for any reason (numerical, scipy unavailable,
  etc.), falls back to equal-weight among approved candidates capped at
  MAX_WEIGHT. Never blocks a trade.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────
_RISK_AVERSION    = getattr(config, "MVO_RISK_AVERSION",       2.0)
_TURNOVER_LAMBDA  = getattr(config, "MVO_TURNOVER_LAMBDA",     0.005)
_MAX_WEIGHT       = getattr(config, "MVO_MAX_WEIGHT",          0.08)   # v32: tighter cap
_MIN_WEIGHT       = getattr(config, "MVO_MIN_WEIGHT",          0.003)
_COV_LOOKBACK     = getattr(config, "MVO_COV_LOOKBACK_DAYS",   60)
_SHRINKAGE_ALPHA  = getattr(config, "MVO_LW_SHRINKAGE",        None)
_MAX_SYMBOLS      = getattr(config, "MVO_MAX_SYMBOLS",         150)    # v32: raised from 25
_FALLBACK_EQUAL   = getattr(config, "MVO_FALLBACK_EQUAL",      True)
_SECTOR_CAP       = getattr(config, "MVO_SECTOR_CAP",          0.35)   # v32: sector concentration cap
_BETA_CAP         = getattr(config, "MVO_MARKET_BETA_CAP",     1.15)   # v32: market beta cap


# ─────────────────────────────────────────────────────────────
# Covariance Estimation (Ledoit-Wolf shrinkage)
# ─────────────────────────────────────────────────────────────

def estimate_lw_covariance(returns_df: pd.DataFrame) -> np.ndarray:
    """
    Estimate the covariance matrix using Ledoit-Wolf shrinkage.

    LW shrinkage: Σ_lw = (1 - α) × Σ_sample + α × μ_var × I
    where α is the Oracle Approximating Shrinkage (OAS) coefficient.

    Fallback: plain sample covariance if sklearn unavailable.

    Args:
        returns_df: DataFrame of daily returns, shape (n_days, n_symbols)

    Returns:
        np.ndarray of shape (n_symbols, n_symbols)
    """
    n_obs, n_assets = returns_df.shape

    try:
        from sklearn.covariance import LedoitWolf
        lw = LedoitWolf()
        lw.fit(returns_df.values)
        cov = lw.covariance_
        logger.debug(f"LW covariance: shrinkage={lw.shrinkage_:.4f} shape={cov.shape}")
        return cov
    except ImportError:
        pass
    except Exception as e:
        logger.debug(f"LW covariance failed ({e}) — using sample")

    # Fallback: sample covariance with diagonal regularisation
    cov = returns_df.cov().values
    # Add small ridge to ensure positive definiteness
    cov += np.eye(n_assets) * 1e-6
    return cov


# ─────────────────────────────────────────────────────────────
# Expected Return Vector (μ)
# ─────────────────────────────────────────────────────────────

def build_mu_vector(
    symbols:   list[str],
    mu_dict:   dict[str, float],
    shrink:    float = 0.5,
) -> np.ndarray:
    """
    Build the expected return vector μ for the optimiser.

    Args:
        symbols  : ordered list of symbols
        mu_dict  : {symbol: expected_5d_return} from ML model (pred_return × confidence)
        shrink   : shrinkage toward the cross-sectional mean (0=no shrink, 1=full shrink)
                   Shrinking μ toward the mean reduces estimation error.
                   Default 0.5 = James-Stein style shrinkage.

    Returns:
        np.ndarray of shape (n,) — annualised daily return estimates
    """
    raw = np.array([mu_dict.get(s, 0.0) for s in symbols], dtype=float)

    # James-Stein shrinkage toward cross-sectional mean
    mu_bar = float(np.mean(raw))
    mu     = (1 - shrink) * raw + shrink * mu_bar

    # Scale from 5-day return to daily (divide by 5 for per-bar consistency)
    return mu / 5.0


# ─────────────────────────────────────────────────────────────
# Core Optimiser
# ─────────────────────────────────────────────────────────────

def _mvo_slsqp(
    mu:          np.ndarray,
    cov:         np.ndarray,
    w_prev:      np.ndarray,
    gamma:       float,
    lambda_tc:   float,
    max_w:       float,
    min_w:       float,
) -> np.ndarray:
    """
    Solve the MVO problem via SLSQP.

    Objective: max w'μ − (γ/2) w'Σw − λ_tc × ‖w − w_prev‖₁
    (SLSQP minimises, so we negate)

    The L1 turnover term is approximated by splitting into positive
    and negative parts: w = w_prev + u − v  where u,v ≥ 0.
    """
    from scipy.optimize import minimize

    n = len(mu)

    def objective(w):
        ret_term  = -np.dot(w, mu)
        risk_term =  (gamma / 2) * float(w @ cov @ w)
        tc_term   =  lambda_tc * np.sum(np.abs(w - w_prev))
        return ret_term + risk_term + tc_term

    def objective_grad(w):
        ret_grad  = -mu
        risk_grad =  gamma * (cov @ w)
        tc_grad   =  lambda_tc * np.sign(w - w_prev)
        return ret_grad + risk_grad + tc_grad

    # Constraints: weights sum to 1
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    # v32: Sector concentration cap (no single sector > SECTOR_CAP)
    if _sector_map:
        sectors = sorted(set(_sector_map.values()))
        for sec in sectors:
            idx = np.array([i for i, s in enumerate(candidates)
                            if _sector_map.get(s) == sec], dtype=int)
            if len(idx) == 0:
                continue
            def _sector_con(w, idx=idx):
                return _SECTOR_CAP - float(w[idx].sum())
            constraints.append({"type": "ineq", "fun": _sector_con})

    # v32: Market beta cap (portfolio beta ≤ BETA_CAP)
    if _beta_vec is not None and len(_beta_vec) == n:
        def _beta_con(w, bv=_beta_vec):
            return _BETA_CAP - float(np.dot(w, bv))
        constraints.append({"type": "ineq", "fun": _beta_con})

    # Bounds: [min_w, max_w] per asset
    bounds = [(min_w, max_w)] * n

    # Warm start at current weights (if valid), else equal weight
    w0 = w_prev.copy()
    w0_sum = w0.sum()
    if w0_sum <= 0 or not np.all(np.isfinite(w0)):
        w0 = np.ones(n) / n
    else:
        w0 = w0 / w0_sum

    result = minimize(
        objective,
        w0,
        jac=objective_grad,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 1000, "disp": False},
    )

    if result.success or result.status in (0, 1):
        w = np.clip(result.x, 0, max_w)
        w_sum = w.sum()
        if w_sum > 1e-6:
            return w / w_sum

    # Fallback: equal weight
    return np.ones(n) / n


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def compute_mvo_weights(
    candidates:      list[str],
    mu_dict:         dict[str, float],
    returns_df:      Optional[pd.DataFrame] = None,
    current_weights: Optional[dict[str, float]] = None,
    gamma:           Optional[float] = None,
    lambda_tc:       Optional[float] = None,
    max_weight:      Optional[float] = None,
) -> dict[str, float]:
    """
    Compute MVO target weights for approved BUY candidates.

    Args:
        candidates      : list of approved symbols (from arbiter gates)
        mu_dict         : {symbol: expected_5d_return} from ML model
        returns_df      : DataFrame of daily returns, columns=symbols.
                          If None: falls back to equal-weight.
        current_weights : {symbol: current_weight} for turnover penalty.
                          If None: treated as zero (full rebalance cost).
        gamma           : risk aversion override (uses config default if None)
        lambda_tc       : turnover penalty override
        max_weight      : per-position cap override

    Returns:
        {symbol: target_weight}  — weights sum to 1.0 (approximately)
        Equal-weight fallback if optimisation fails.

    Notes:
        - Symbols not in returns_df are excluded from optimisation
          but may be added at min_weight if their μ > 0.
        - Returns dict with only BUY candidates. Cash = 1 - sum(weights).
    """
    _gamma     = gamma      if gamma      is not None else _RISK_AVERSION
    _lambda_tc = lambda_tc  if lambda_tc  is not None else _TURNOVER_LAMBDA
    _max_w     = max_weight if max_weight is not None else _MAX_WEIGHT
    _min_w     = _MIN_WEIGHT

    if not candidates:
        return {}

    # Limit to MAX_SYMBOLS by signal strength
    if len(candidates) > _MAX_SYMBOLS:
        sorted_cands = sorted(candidates, key=lambda s: mu_dict.get(s, 0), reverse=True)
        candidates   = sorted_cands[:_MAX_SYMBOLS]
        logger.debug(f"MVO: trimmed to top {_MAX_SYMBOLS} candidates by μ")

    n = len(candidates)

    # ── Sector concentration map (v32) ───────────────────────
    # Maps symbol → sector index for linear sector-cap constraints.
    # Built from universe_manager's sector metadata if available.
    _sector_map: dict[str, str] = {}
    try:
        from universe_manager import get_symbol_sector
        for s in candidates:
            _sector_map[s] = get_symbol_sector(s) or "UNKNOWN"
    except Exception:
        pass  # sector constraints skipped if metadata unavailable

    # ── Market beta vector (v32) ──────────────────────────────
    # Per-symbol beta to Nifty 50 estimated from last 60d returns.
    _beta_vec: Optional[np.ndarray] = None
    try:
        if returns_df is not None and "NIFTY50" in returns_df.columns:
            mkt = returns_df["NIFTY50"].values
            betas = []
            for s in candidates:
                if s in returns_df.columns:
                    y   = returns_df[s].values
                    cov = np.cov(y, mkt)
                    b   = cov[0, 1] / (cov[1, 1] + 1e-12)
                    betas.append(max(0.0, b))
                else:
                    betas.append(1.0)
            _beta_vec = np.array(betas)
    except Exception:
        pass

    n = len(candidates)

    # ── Equal-weight fallback ─────────────────────────────────
    def equal_weight() -> dict[str, float]:
        w = min(1.0 / n, _max_w)
        return {s: round(w, 4) for s in candidates}

    # ── Build covariance matrix ───────────────────────────────
    cov = None
    if returns_df is not None and not returns_df.empty:
        # Keep only candidates that appear in returns_df
        avail = [s for s in candidates if s in returns_df.columns]
        missing = [s for s in candidates if s not in returns_df.columns]
        if missing:
            logger.debug(f"MVO: {len(missing)} symbols missing from returns_df — at min_weight")

        if len(avail) >= 2:
            ret_sub = returns_df[avail].tail(_COV_LOOKBACK).dropna(how="all")
            if len(ret_sub) >= 10:
                try:
                    cov_sub  = estimate_lw_covariance(ret_sub)
                    # Expand to full candidate set: missing symbols get diagonal only
                    n_avail  = len(avail)
                    n_full   = n
                    avail_idx = {s: i for i, s in enumerate(avail)}
                    cand_idx  = {s: i for i, s in enumerate(candidates)}

                    cov_full = np.eye(n_full) * float(np.mean(np.diag(cov_sub)))
                    for si in avail:
                        for sj in avail:
                            ii = cand_idx[si]
                            ij = cand_idx[sj]
                            ai = avail_idx[si]
                            aj = avail_idx[sj]
                            cov_full[ii, ij] = cov_sub[ai, aj]

                    cov = cov_full
                except Exception as e:
                    logger.debug(f"MVO covariance build failed: {e}")

    if cov is None:
        if _FALLBACK_EQUAL:
            logger.debug("MVO: no covariance — equal weight fallback")
            return equal_weight()
        # Use diagonal (independence assumption)
        cov = np.eye(n) * (0.015 ** 2)   # assume 1.5% daily vol

    # ── Build μ vector ────────────────────────────────────────
    mu = build_mu_vector(candidates, mu_dict)

    # ── Current weights vector ────────────────────────────────
    w_prev = np.array(
        [current_weights.get(s, 0.0) if current_weights else 0.0 for s in candidates],
        dtype=float,
    )

    # ── Run optimiser ─────────────────────────────────────────
    try:
        from scipy.optimize import minimize as _check_scipy
        w_opt = _mvo_slsqp(mu, cov, w_prev, _gamma, _lambda_tc, _max_w, _min_w)
    except ImportError:
        logger.debug("MVO: scipy unavailable — equal weight fallback")
        return equal_weight()
    except Exception as e:
        logger.warning(f"MVO optimisation failed ({e}) — equal weight fallback")
        return equal_weight()

    # ── Format output ─────────────────────────────────────────
    result = {}
    for i, sym in enumerate(candidates):
        w = float(w_opt[i])
        if w >= _min_w:
            result[sym] = round(w, 4)

    if not result:
        return equal_weight()

    # Renormalise (should already sum to 1 but defend against numerical drift)
    total = sum(result.values())
    if total > 1e-6:
        result = {s: round(w / total, 4) for s, w in result.items()}

    logger.info(
        f"MVO: {len(result)}/{n} candidates allocated  "
        f"γ={_gamma} λ={_lambda_tc} max_w={_max_w:.0%}  "
        f"weights={sorted(result.items(), key=lambda x: -x[1])[:5]}"
    )
    return result


def compute_portfolio_risk(
    weights:    dict[str, float],
    returns_df: pd.DataFrame,
) -> dict:
    """
    Compute ex-ante portfolio risk metrics given target weights.

    Returns:
        {
            "portfolio_vol_daily":  float   — daily vol (std of returns)
            "portfolio_vol_annual": float   — annualised vol (×√252)
            "expected_sharpe":      float   — μ / σ (annualised, no rf)
            "max_weight":           float
            "min_weight":           float
            "n_positions":          int
            "effective_n":          float   — 1 / HHI (diversification)
        }
    """
    symbols = [s for s in weights if s in returns_df.columns]
    if len(symbols) < 2:
        return {"error": "insufficient data"}

    w = np.array([weights[s] for s in symbols])
    rets = returns_df[symbols].tail(_COV_LOOKBACK).dropna(how="all")
    if len(rets) < 5:
        return {"error": "insufficient returns"}

    cov    = estimate_lw_covariance(rets)
    port_var = float(w @ cov @ w)
    port_vol = float(np.sqrt(port_var))
    mu_daily = float(rets.mean().values @ w)

    sharpe = (mu_daily * 252) / (port_vol * np.sqrt(252) + 1e-9)

    hhi    = float(np.sum(w ** 2))
    eff_n  = 1.0 / hhi if hhi > 0 else 0.0

    return {
        "portfolio_vol_daily":  round(port_vol, 5),
        "portfolio_vol_annual": round(port_vol * np.sqrt(252), 4),
        "expected_sharpe":      round(sharpe, 3),
        "max_weight":           round(float(np.max(w)), 4),
        "min_weight":           round(float(np.min(w)), 4),
        "n_positions":          len(symbols),
        "effective_n":          round(eff_n, 2),
    }
