"""
portfolio_optimizer.py — NIFTY EDGE v13: Institutional-Grade Portfolio Construction

Fixes addressed:
  • Sample covariance → Ledoit-Wolf shrinkage (Oracle approximating shrinkage)
  • Uncalibrated μ → IC-weighted factor score as expected return proxy
  • No return forecasting model → ML pred_return blended with IC-score
  • Optimizer instability → regularised Σ + ridge on μ + weight clipping
  • No turnover control → λ_turnover penalty in objective
  • No transaction-cost-aware rebalancing → cost-adjusted MVO
  • No alpha half-life modeling → decay-weighted signal combination

Portfolio Construction Model:
  Maximize: w'μ − (γ/2) w'Σw − λ_tc × ‖w − w₀‖₁
  Subject to: Σw_i = 1, 0 ≤ w_i ≤ MAX_WEIGHT_PCT

  μ   : blended expected return per stock (ML pred + IC score)
  Σ   : Ledoit-Wolf shrunk covariance matrix
  γ   : risk aversion (default 2.0 — balanced return/risk)
  λ_tc: turnover penalty (default 0.01 — ~1% TC per full portfolio turn)
  w₀  : current weights (before rebalance)

Implementation uses scipy.optimize.minimize (SLSQP) — no cvxpy dependency.
Falls back to 1/N equal weights on numerical failure.

This module does NOT replace the arbiter or existing single-stock BUY/SELL logic.
It is called once per scan cycle to compute TARGET WEIGHTS that guide position sizing.
The arbiter still makes individual entry/exit decisions; this controls HOW MUCH.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

import config

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Correlation Clustering (Fix 4)
# ─────────────────────────────────────────────────────────────

def cluster_by_correlation(
    returns_df,
    cov_matrix:  "np.ndarray",
    symbols:     list,
    n_clusters:  int = 5,
    max_cluster_weight: float = 0.35,
) -> dict:
    """
    Use hierarchical clustering on the correlation matrix to group correlated assets.
    Apply a capital concentration cap per cluster so correlated bets can't dominate.

    Returns:
        {
          "labels":              {symbol: cluster_id},
          "cluster_weights":     {cluster_id: max_allowed_weight},
          "n_clusters":          int,
          "method":              "hierarchical" | "fallback_sector",
        }
    """
    try:
        from scipy.cluster.hierarchy import linkage, fcluster
        from scipy.spatial.distance import squareform

        n = len(symbols)
        if n < 3:
            return {"labels": {s: 0 for s in symbols},
                    "cluster_weights": {0: 1.0},
                    "n_clusters": 1, "method": "too_few_symbols"}

        # Correlation matrix from covariance
        std    = np.sqrt(np.diag(cov_matrix))
        std[std == 0] = 1e-9
        corr   = cov_matrix / np.outer(std, std)
        np.clip(corr, -1.0, 1.0, out=corr)

        # Distance = 1 - |correlation| (high corr → low distance)
        dist   = np.clip(1.0 - np.abs(corr), 0.0, 1.0)
        np.fill_diagonal(dist, 0.0)
        condensed = squareform(dist, checks=False)

        # Ward linkage minimises within-cluster variance
        Z      = linkage(condensed, method="ward")
        k      = min(n_clusters, n)
        labels_arr = fcluster(Z, k, criterion="maxclust")

        labels = {sym: int(labels_arr[i]) for i, sym in enumerate(symbols)}
        unique_clusters = set(labels.values())

        # Each cluster gets equal weight budget = max_cluster_weight
        cluster_weights = {cid: max_cluster_weight for cid in unique_clusters}

        logger.info(
            f"Correlation clustering: {n} symbols → {len(unique_clusters)} clusters "
            f"(max {max_cluster_weight:.0%}/cluster)"
        )
        return {
            "labels":          labels,
            "cluster_weights": cluster_weights,
            "n_clusters":      len(unique_clusters),
            "method":          "hierarchical",
        }

    except ImportError:
        logger.warning("scipy not available — falling back to sector-based clustering")
        # Fallback: use SECTOR_MAP as proxy for correlation clusters
        sector_map = getattr(config, "SECTOR_MAP", {})
        labels     = {s: hash(sector_map.get(s, "OTHER")) % 20 for s in symbols}
        unique     = set(labels.values())
        return {
            "labels":          labels,
            "cluster_weights": {cid: max_cluster_weight for cid in unique},
            "n_clusters":      len(unique),
            "method":          "fallback_sector",
        }
    except Exception as e:
        logger.warning(f"cluster_by_correlation failed: {e}")
        return {"labels": {s: 0 for s in symbols},
                "cluster_weights": {0: 1.0},
                "n_clusters": 1, "method": "error_fallback"}


def apply_cluster_weight_caps(
    weights:      "np.ndarray",
    symbols:      list,
    cluster_info: dict,
) -> "np.ndarray":
    """
    Scale down weights so no correlation cluster exceeds its budget.
    Iterates until all cluster constraints are satisfied (max 10 passes).
    """
    w = weights.copy()
    labels         = cluster_info.get("labels", {})
    cluster_caps   = cluster_info.get("cluster_weights", {})

    for _ in range(10):   # iterative scaling — converges in < 5 passes
        changed = False
        for cid, cap in cluster_caps.items():
            members = [i for i, s in enumerate(symbols) if labels.get(s) == cid]
            if not members:
                continue
            cluster_total = float(np.sum(w[members]))
            if cluster_total > cap:
                scale = cap / cluster_total
                w[members] *= scale
                changed = True
        if not changed:
            break

    return w

# ── Optimiser configuration ─────────────────────────────────
RISK_AVERSION        = 2.0    # γ — higher = more conservative
TURNOVER_PENALTY     = 0.005  # λ_tc — turnover cost per unit of |Δw|
MAX_WEIGHT_PCT       = 0.15   # max single position as fraction of portfolio
MIN_WEIGHT_PCT       = 0.01   # minimum non-trivial weight
SHRINKAGE_METHOD     = "ledoit_wolf"   # "ledoit_wolf" | "oracle_approximating" | "none"
MU_BLEND_ML          = 0.60   # weight given to ML pred in μ blend
MU_BLEND_IC          = 0.40   # weight given to IC score in μ blend
MU_RIDGE             = 0.01   # ridge regularisation on μ (prevents corner solutions)
LIQUIDITY_CLIP_VOL   = 0.40   # clip position if stock's realvol > this (illiquid/volatile)
MIN_RETURN_THRESHOLD = 0.003  # minimum expected return to include in long portfolio


# ─────────────────────────────────────────────────────────────
# Covariance Estimation (Ledoit-Wolf Shrinkage)
# ─────────────────────────────────────────────────────────────

def estimate_covariance(
    returns_df: pd.DataFrame,
    method: str = SHRINKAGE_METHOD,
) -> tuple[np.ndarray, dict]:
    """
    Estimate the covariance matrix using shrinkage.

    Ledoit-Wolf (2004): optimal linear shrinkage between sample Σ and
    scaled identity matrix F = μ * I.  Minimises expected MSE of the
    Frobenius norm ||Σ_hat - Σ_true||² under a broad set of distributions.

    Oracle Approximating Shrinkage (Chen et al.): uses Stein's unbiased
    risk estimator (SURE) to pick the optimal nonlinear shrinkage target.
    Better when n_obs/n_stocks ratio is low (which is our case — ~252/20).

    Returns: (cov_matrix, metadata_dict)
    """
    if returns_df is None or returns_df.empty:
        n = 1
        return np.eye(n), {"method": "identity", "condition_number": 1.0}

    X = returns_df.dropna(how="all").fillna(0).values
    n_obs, n_stocks = X.shape

    meta = {"n_obs": n_obs, "n_stocks": n_stocks}

    if n_obs < 20 or n_stocks < 2:
        # Fallback: diagonal (variance only, no cross-covariance)
        var = np.var(X, axis=0, ddof=1)
        cov = np.diag(var)
        meta.update({"method": "diagonal_fallback", "condition_number": 1.0})
        return cov, meta

    if method == "ledoit_wolf":
        try:
            from sklearn.covariance import LedoitWolf
            lw  = LedoitWolf(assume_centered=False)
            lw.fit(X)
            cov = lw.covariance_
            rho = lw.shrinkage_
            meta.update({
                "method":            "ledoit_wolf",
                "shrinkage_coeff":   round(float(rho), 4),
                "condition_number":  round(float(np.linalg.cond(cov)), 2),
            })
            logger.debug(f"LW shrinkage: ρ={rho:.3f}  cond={meta['condition_number']:.1f}")
        except Exception as e:
            logger.warning(f"LedoitWolf failed: {e} — using sample covariance")
            cov = np.cov(X, rowvar=False, ddof=1)
            meta["method"] = "sample_fallback"

    elif method == "oracle_approximating":
        try:
            from sklearn.covariance import OAS
            oas = OAS(assume_centered=False)
            oas.fit(X)
            cov = oas.covariance_
            rho = oas.shrinkage_
            meta.update({
                "method":           "oracle_approximating_shrinkage",
                "shrinkage_coeff":  round(float(rho), 4),
                "condition_number": round(float(np.linalg.cond(cov)), 2),
            })
        except Exception as e:
            logger.warning(f"OAS failed: {e}")
            cov = np.cov(X, rowvar=False, ddof=1)
            meta["method"] = "sample_fallback"

    else:
        cov = np.cov(X, rowvar=False, ddof=1)
        meta["method"] = "sample"
        meta["condition_number"] = round(float(np.linalg.cond(cov)), 2)

    # Numerical safety: ensure positive definite
    cov = _ensure_pd(cov)

    return cov.astype(np.float64), meta


def _ensure_pd(cov: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Ensure covariance matrix is positive definite.
    If eigenvalues are negative (ill-conditioned), apply minimum eigenvalue shift.
    """
    eigvals = np.linalg.eigvalsh(cov)
    min_eig = float(eigvals.min())
    if min_eig < eps:
        shift = abs(min_eig) + eps
        cov   = cov + shift * np.eye(cov.shape[0])
        logger.debug(f"Covariance PD fix: shifted by {shift:.2e}")
    return cov


# ─────────────────────────────────────────────────────────────
# Expected Return Vector (μ)
# ─────────────────────────────────────────────────────────────

def build_expected_returns(
    symbols:       list[str],
    ml_preds:      dict[str, float],   # {sym: pred_5d_log_return}
    ic_scores:     dict[str, float],   # {sym: ic_weighted_norm_score}
    historical_rets: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    """
    Blend ML prediction and IC-weighted factor score into μ.

    μ_i = ML_BLEND × ml_pred_i + IC_BLEND × ic_score_i + ridge_prior

    Both inputs are z-score normalised before blending so they are
    on the same scale regardless of their raw units.

    ridge_prior: small pull toward 0 to prevent extreme corner solutions.

    Returns: np.ndarray of shape (n_stocks,)
    """
    n = len(symbols)
    mu = np.zeros(n)

    # Gather raw values
    ml_raw = np.array([ml_preds.get(s, 0.0)  for s in symbols], dtype=float)
    ic_raw = np.array([ic_scores.get(s, 0.0) for s in symbols], dtype=float)

    # Z-score normalise each source (cross-sectional)
    def _zscore(x: np.ndarray) -> np.ndarray:
        std = np.std(x, ddof=1)
        if std < 1e-9:
            return np.zeros_like(x)
        return (x - np.mean(x)) / std

    ml_z = _zscore(ml_raw)
    ic_z = _zscore(ic_raw)

    # Blend
    mu = MU_BLEND_ML * ml_z + MU_BLEND_IC * ic_z

    # Ridge regularisation: pull toward zero
    mu = mu * (1 - MU_RIDGE)

    logger.debug(
        f"μ built: {n} stocks  "
        f"ml_range=[{ml_raw.min():.3f},{ml_raw.max():.3f}]  "
        f"ic_range=[{ic_raw.min():.3f},{ic_raw.max():.3f}]  "
        f"mu_range=[{mu.min():.3f},{mu.max():.3f}]"
    )
    return mu.astype(np.float64)


# ─────────────────────────────────────────────────────────────
# Alpha Half-Life Decay Weighting
# ─────────────────────────────────────────────────────────────

def decay_weight_signal(
    raw_signal: float,
    half_life_bars: float,
    bars_since_signal: int,
) -> float:
    """
    Apply exponential decay to a signal that was generated `bars_since_signal` bars ago.
    Used when we need to carry a signal forward across multiple scan cycles.

    decay_factor = 0.5^(t / half_life)
    """
    if half_life_bars <= 0:
        return 0.0
    decay = 0.5 ** (bars_since_signal / half_life_bars)
    return float(raw_signal * decay)


# ─────────────────────────────────────────────────────────────
# Mean-Variance Optimizer with Turnover Control
# ─────────────────────────────────────────────────────────────

def optimize_portfolio(
    symbols:        list[str],
    mu:             np.ndarray,           # expected returns (n,)
    cov:            np.ndarray,           # covariance matrix (n, n)
    current_weights: Optional[np.ndarray] = None,  # current portfolio weights
    risk_aversion:  float = RISK_AVERSION,
    turnover_penalty: float = TURNOVER_PENALTY,
    max_weight:     float = MAX_WEIGHT_PCT,
    long_only:      bool = True,
) -> dict:
    """
    Solve the mean-variance problem with L1 turnover penalty.

    Objective (maximise):
      f(w) = w'μ − (γ/2) w'Σw − λ × ‖w − w₀‖₁

    Constraints:
      Σw = 1 (fully invested)
      w_i ≥ 0 (long only)
      w_i ≤ max_weight (concentration limit)

    Returns:
      weights      : {symbol: weight}  — target allocations
      metrics      : expected_return, portfolio_variance, sharpe_est, turnover
      solver_status: "optimal" | "fallback_equal" | "fallback_by_signal"
    """
    n = len(symbols)
    w0 = current_weights if current_weights is not None else np.ones(n) / n

    # Only include stocks with positive expected return (long-only screen)
    investable = mu > MIN_RETURN_THRESHOLD
    if investable.sum() < 2:
        # No stocks pass the threshold — equal weight among top half
        logger.info("No stocks above μ threshold — equal-weight top half by signal")
        top_half = np.argsort(mu)[-max(2, n//2):]
        w_out = np.zeros(n)
        w_out[top_half] = 1.0 / len(top_half)
        return _format_result(symbols, w_out, mu, cov, w0, "fallback_by_signal")

    # Objective: negative (because scipy minimises)
    def objective(w):
        port_ret = w @ mu
        port_var = w @ cov @ w
        turnover = np.sum(np.abs(w - w0))
        return -(port_ret - (risk_aversion / 2.0) * port_var - turnover_penalty * turnover)

    def objective_grad(w):
        d_ret     =  mu
        d_var     =  risk_aversion * (cov @ w)
        d_turn    =  turnover_penalty * np.sign(w - w0)
        return -(d_ret - d_var - d_turn)

    # Constraints and bounds
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, max_weight) if long_only else (-max_weight, max_weight)
              for _ in range(n)]

    # Initial guess: proportional to signal for investable stocks
    w_init = np.where(investable, np.maximum(mu, 0.0), 0.0)
    w_sum  = w_init.sum()
    w_init = w_init / w_sum if w_sum > 1e-9 else np.ones(n) / n
    w_init = np.clip(w_init, 0.0, max_weight)
    w_init /= w_init.sum()

    try:
        result = minimize(
            objective,
            x0          = w_init,
            jac         = objective_grad,
            method      = "SLSQP",
            bounds      = bounds,
            constraints = constraints,
            options     = {"ftol": 1e-9, "maxiter": 500, "disp": False},
        )

        if not result.success and result.fun > 1e6:
            raise ValueError(f"SLSQP failed: {result.message}")

        w_opt = np.clip(result.x, 0.0, max_weight)
        w_opt = w_opt / w_opt.sum()   # renormalise after clip

        # Zero out very small weights (trading cost not worth it)
        w_opt = np.where(w_opt >= MIN_WEIGHT_PCT, w_opt, 0.0)
        if w_opt.sum() > 1e-9:
            w_opt /= w_opt.sum()
        else:
            w_opt = np.ones(n) / n

        status = "optimal"

    except Exception as e:
        logger.warning(f"MVO optimisation failed: {e} — falling back to equal weights")
        w_opt  = np.ones(n) / n
        status = "fallback_equal"

    return _format_result(symbols, w_opt, mu, cov, w0, status)


def _format_result(symbols, w, mu, cov, w0, status) -> dict:
    n = len(symbols)
    port_ret = float(w @ mu)
    port_var = float(w @ cov @ w)
    port_vol = float(np.sqrt(max(port_var, 0)))
    sharpe   = port_ret / port_vol if port_vol > 1e-9 else 0.0
    turnover = float(np.sum(np.abs(w - w0)))

    weights_dict = {symbols[i]: round(float(w[i]), 6) for i in range(n) if w[i] > 1e-6}

    return {
        "weights":          weights_dict,
        "portfolio_return": round(port_ret, 6),
        "portfolio_vol":    round(port_vol, 6),
        "sharpe_est":       round(sharpe, 4),
        "turnover":         round(turnover, 4),
        "solver_status":    status,
        "n_positions":      int(np.sum(w > MIN_WEIGHT_PCT)),
    }


# ─────────────────────────────────────────────────────────────
# Main Entry: Full Portfolio Construction
# ─────────────────────────────────────────────────────────────

def build_target_portfolio(
    symbols:          list[str],
    ml_predictions:   dict[str, float],   # {sym: 5d log return}
    ic_scores:        dict[str, float],   # {sym: IC-weighted norm score}
    returns_df:       Optional[pd.DataFrame],
    current_portfolio: dict,              # portfolio.positions
    portfolio_value:  float,
) -> dict:
    """
    Full portfolio construction pipeline:
      1. Estimate Ledoit-Wolf shrunk covariance
      2. Build blended μ (ML + IC)
      3. Optimise MVO with turnover penalty
      4. Return target weights + position sizes

    This is called ONCE per scan cycle from main.py.
    The arbiter still handles individual entry/exit gates.
    Here we compute HOW MUCH to allocate to each name that passes the gates.

    Returns:
      target_weights  : {symbol: fraction_of_portfolio}
      target_qty      : {symbol: share_count}
      cov_meta        : covariance estimation metadata
      optimizer_result: full dict from optimize_portfolio()
      rebalance_needed: list of (symbol, action, delta_weight)
    """
    n = len(symbols)
    if n == 0:
        return {"target_weights": {}, "target_qty": {}, "rebalance_needed": []}

    # ── Step 1: Covariance ───────────────────────────────────
    if returns_df is not None and len(returns_df) >= 30:
        # Filter to only our symbols
        avail_syms = [s for s in symbols if s in returns_df.columns]
        sub_returns = returns_df[avail_syms].dropna(how="all").fillna(0)
        cov, cov_meta = estimate_covariance(sub_returns, method=SHRINKAGE_METHOD)
        # Reorder cov to match full symbols list
        sym_to_idx = {s: i for i, s in enumerate(avail_syms)}
        full_cov = np.eye(n) * float(np.diag(cov).mean()) if len(cov) > 0 else np.eye(n)
        for i, si in enumerate(symbols):
            for j, sj in enumerate(symbols):
                ii = sym_to_idx.get(si)
                jj = sym_to_idx.get(sj)
                if ii is not None and jj is not None and ii < len(cov) and jj < len(cov):
                    full_cov[i, j] = cov[ii, jj]
        cov = full_cov
    else:
        # Fallback: diagonal with 2% daily vol assumption
        cov = np.eye(n) * (0.02 ** 2)
        cov_meta = {"method": "prior_diagonal"}

    # ── Step 2: Expected returns ─────────────────────────────
    mu = build_expected_returns(symbols, ml_predictions, ic_scores)

    # ── Step 3: Current weights ──────────────────────────────
    current_values = {}
    for sym in symbols:
        pos = current_portfolio.get(sym)
        if pos:
            current_values[sym] = pos["avg_price"] * pos["qty"]
        else:
            current_values[sym] = 0.0
    total_val = sum(current_values.values())
    if total_val > 0:
        w0 = np.array([current_values[s] / total_val for s in symbols])
    else:
        w0 = np.zeros(n)

    # ── Step 4: Optimise ─────────────────────────────────────
    result = optimize_portfolio(
        symbols         = symbols,
        mu              = mu,
        cov             = cov,
        current_weights = w0,
        risk_aversion   = RISK_AVERSION,
        turnover_penalty= TURNOVER_PENALTY,
        max_weight      = MAX_WEIGHT_PCT,
    )

    target_weights_raw = result["weights"]

    # ── Step 4b: Apply correlation cluster caps (Fix 4) ─────
    # Group correlated assets; cap each cluster at max_cluster_weight
    # so correlated bets (e.g. 5 IT stocks) can't crowd out the portfolio.
    cluster_info = {}
    try:
        cluster_info = cluster_by_correlation(
            returns_df  = sub_returns if "sub_returns" in dir() else None,
            cov_matrix  = cov,
            symbols     = symbols,
            n_clusters  = min(max(3, n // 5), 8),
            max_cluster_weight = getattr(config, "MAX_CLUSTER_WEIGHT_PCT", 0.35),
        )
        weights_arr = np.array([target_weights_raw.get(s, 0.0) for s in symbols])
        weights_arr = apply_cluster_weight_caps(weights_arr, symbols, cluster_info)
        # Re-normalise after capping
        total_w = weights_arr.sum()
        if total_w > 1e-9:
            weights_arr /= total_w
        target_weights = {symbols[i]: float(weights_arr[i]) for i in range(n)}
        logger.debug(
            f"Cluster caps applied: {cluster_info['n_clusters']} clusters "
            f"(method={cluster_info['method']})"
        )
    except Exception as _ce:
        logger.warning(f"Cluster cap failed (non-fatal): {_ce}")
        target_weights = target_weights_raw

    # ── Step 5: Convert weights → share counts ───────────────
    target_qty = {}
    for sym, w in target_weights.items():
        target_value = portfolio_value * w
        # Use current price from ml_predictions (not raw price, but we need ltp separately)
        # Caller should pass prices separately — here we just store the target fraction
        target_qty[sym] = round(target_value, 2)   # in ₹ value; convert to shares in main

    # ── Step 6: Rebalance diff ───────────────────────────────
    rebalance_needed = []
    all_syms = set(list(target_weights.keys()) + [s for s in symbols if s in current_portfolio])
    for sym in all_syms:
        tgt = target_weights.get(sym, 0.0)
        cur = current_values.get(sym, 0.0) / max(total_val, 1.0)
        delta = tgt - cur
        if abs(delta) > 0.02:   # only flag if drift > 2%
            action = "BUY" if delta > 0 else "REDUCE"
            rebalance_needed.append({
                "symbol":        sym,
                "action":        action,
                "current_weight": round(cur, 4),
                "target_weight":  round(tgt, 4),
                "delta":         round(delta, 4),
            })

    rebalance_needed.sort(key=lambda x: -abs(x["delta"]))

    logger.info(
        f"Portfolio optimised: {result['n_positions']} positions  "
        f"E[r]={result['portfolio_return']:.4f}  "
        f"vol={result['portfolio_vol']:.4f}  "
        f"Sharpe={result['sharpe_est']:.3f}  "
        f"turnover={result['turnover']:.3f}  "
        f"solver={result['solver_status']}  "
        f"cov={cov_meta.get('method','?')}"
    )

    return {
        "target_weights":   target_weights,
        "target_qty":       target_qty,
        "cov_meta":         cov_meta,
        "optimizer_result": result,
        "rebalance_needed": rebalance_needed,
        "mu":               {symbols[i]: round(float(mu[i]), 5) for i in range(n)},
    }


# ─────────────────────────────────────────────────────────────
# Rebalance Report
# ─────────────────────────────────────────────────────────────

def print_rebalance_report(opt_result: dict):
    """Print the target portfolio and rebalance diff."""
    tgt = opt_result.get("target_weights", {})
    reb = opt_result.get("rebalance_needed", [])
    res = opt_result.get("optimizer_result", {})
    cov = opt_result.get("cov_meta", {})

    print(f"\n{'═'*60}")
    print(f"  Portfolio Optimiser (MVO + Ledoit-Wolf)")
    print(f"{'═'*60}")
    print(f"  Solver:   {res.get('solver_status','?')}  |  "
          f"Cov: {cov.get('method','?')} (ρ={cov.get('shrinkage_coeff','N/A')})")
    print(f"  E[r]:     {res.get('portfolio_return',0):.4f}  |  "
          f"Vol: {res.get('portfolio_vol',0):.4f}  |  "
          f"Sharpe: {res.get('sharpe_est',0):.3f}  |  "
          f"Turnover: {res.get('turnover',0):.3f}")
    print(f"\n  Target Weights ({res.get('n_positions',0)} positions):")
    for sym, w in sorted(tgt.items(), key=lambda x: -x[1]):
        bar = "█" * int(w * 100 / 2)
        print(f"    {sym:<12} {w:>6.2%}  {bar}")
    if reb:
        print(f"\n  Rebalance needed (Δ > 2%):")
        for r in reb[:8]:
            arrow = "↑" if r["action"] == "BUY" else "↓"
            print(f"    {arrow} {r['symbol']:<12}  {r['current_weight']:.2%} → {r['target_weight']:.2%}  "
                  f"(Δ {r['delta']:+.2%})")
    print(f"{'═'*60}\n")
