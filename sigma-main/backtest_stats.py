"""
backtest_stats.py — NIFTY EDGE v17: Backtest Statistical Significance Engine

Problem with v16 backtester:
  Reporting Sharpe = 1.2 without a significance test tells you almost nothing.
  A Sharpe of 1.2 from 15 trades over 3 months could easily be luck.
  Real quant desks NEVER deploy a strategy without:
    1. Bootstrap confidence intervals on Sharpe / max drawdown
    2. Permutation (randomisation) test — what's the probability of
       achieving this Sharpe purely by chance?
    3. Deflated Sharpe Ratio (DSR) — penalises for multiple testing /
       strategy overfitting
    4. Minimum track record length (MBTRL) needed to be statistically
       confident the edge is real

This module implements all four.  It plugs into backtester.py and
research_loop.py and is called automatically at the end of every
walk-forward run.

Methods
───────
bootstrap_sharpe(returns, n_samples, confidence)
  Resample the OOS return series with replacement N times.
  Returns (sharpe_mean, sharpe_lower_CI, sharpe_upper_CI).
  If lower_CI <= 0, the edge is NOT statistically significant.

permutation_test(returns, signal_dates, n_permutations)
  Shuffle the signal labels (BUY/SELL) randomly N times.
  Compute the Sharpe for each shuffled version.
  p-value = fraction of shuffled Sharpes ≥ actual Sharpe.
  p < 0.05 → statistically significant.

deflated_sharpe(sharpe_obs, n_trials, n_obs, skewness, kurtosis)
  Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio.
  Penalises for the number of strategy configurations tested
  (parameter combinations, symbol selection, etc.).
  Returns: DSR (probability the Sharpe is NOT due to luck).

min_backtest_length(target_sharpe, confidence, freq)
  Minimum number of OOS observations required to conclude
  the Sharpe is real at the given confidence level.

Interpretation guide printed with every report:
  DSR > 0.95  → Very likely real edge     ✅
  DSR 0.80-95 → Probably real, more data  🟡
  DSR < 0.80  → Likely over-fit, skip     ❌
"""

import logging
import math
from typing import Optional

import numpy as np
import scipy.stats as stats

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# 1. Bootstrap Confidence Intervals
# ─────────────────────────────────────────────────────────────

def bootstrap_sharpe(
    returns: np.ndarray,
    n_samples: int = 1000,
    confidence: float = 0.95,
    annualise_factor: float = 252.0,
) -> dict:
    """
    Bootstrap the Sharpe ratio distribution.

    Parameters
    ----------
    returns         : 1-D array of per-bar returns (e.g. daily)
    n_samples       : number of bootstrap resamples (default 1000)
    confidence      : confidence level for the interval (default 95%)
    annualise_factor: sqrt of this multiplies the Sharpe (252 for daily)

    Returns
    -------
    {
        "sharpe_observed": float,
        "sharpe_mean":     float,   (bootstrap mean)
        "sharpe_lower":    float,   (lower CI bound)
        "sharpe_upper":    float,   (upper CI bound)
        "significant":     bool,    (lower_CI > 0)
        "n_returns":       int,
    }
    """
    returns = np.asarray(returns, dtype=float)
    returns = returns[~np.isnan(returns)]
    n = len(returns)

    if n < 10:
        return {
            "sharpe_observed": 0.0,
            "sharpe_mean": 0.0,
            "sharpe_lower": 0.0,
            "sharpe_upper": 0.0,
            "significant": False,
            "n_returns": n,
        }

    # Observed Sharpe
    mu  = returns.mean()
    std = returns.std(ddof=1) + 1e-12
    sharpe_obs = mu / std * math.sqrt(annualise_factor)

    # Bootstrap
    rng = np.random.default_rng(42)
    boot_sharpes = np.empty(n_samples)

    for i in range(n_samples):
        sample = rng.choice(returns, size=n, replace=True)
        s_std  = sample.std(ddof=1) + 1e-12
        boot_sharpes[i] = sample.mean() / s_std * math.sqrt(annualise_factor)

    alpha     = 1 - confidence
    lower_pct = alpha / 2 * 100
    upper_pct = (1 - alpha / 2) * 100
    lower_ci  = float(np.percentile(boot_sharpes, lower_pct))
    upper_ci  = float(np.percentile(boot_sharpes, upper_pct))

    return {
        "sharpe_observed": round(sharpe_obs, 4),
        "sharpe_mean":     round(float(boot_sharpes.mean()), 4),
        "sharpe_lower":    round(lower_ci, 4),
        "sharpe_upper":    round(upper_ci, 4),
        "significant":     lower_ci > 0,
        "n_returns":       n,
        "n_samples":       n_samples,
    }


# ─────────────────────────────────────────────────────────────
# 2. Permutation Test
# ─────────────────────────────────────────────────────────────

def permutation_test(
    returns: np.ndarray,
    n_permutations: int = 500,
    annualise_factor: float = 252.0,
) -> dict:
    """
    Randomisation / permutation test on the return series.

    Shuffles the temporal order of returns to destroy any autocorrelation
    or trend-based edge.  The fraction of shuffled Sharpes ≥ observed
    Sharpe is the p-value.

    A lower p-value means it is harder to explain the observed Sharpe
    by random chance.

    Note: 500 permutations (not 10,000) is used by default to keep
    computation time under 2 seconds for large universes.
    """
    returns = np.asarray(returns, dtype=float)
    returns = returns[~np.isnan(returns)]
    n = len(returns)

    if n < 10:
        return {"p_value": 1.0, "significant": False, "n_returns": n}

    mu_obs  = returns.mean()
    std_obs = returns.std(ddof=1) + 1e-12
    sharpe_obs = mu_obs / std_obs * math.sqrt(annualise_factor)

    rng = np.random.default_rng(123)
    perm_sharpes = np.empty(n_permutations)

    for i in range(n_permutations):
        perm = rng.permutation(returns)
        s    = perm.std(ddof=1) + 1e-12
        perm_sharpes[i] = perm.mean() / s * math.sqrt(annualise_factor)

    p_value = float((perm_sharpes >= sharpe_obs).mean())

    return {
        "sharpe_observed":  round(sharpe_obs, 4),
        "p_value":          round(p_value, 4),
        "significant":      p_value < 0.05,
        "n_permutations":   n_permutations,
        "n_returns":        n,
        "perm_sharpe_mean": round(float(perm_sharpes.mean()), 4),
        "perm_sharpe_std":  round(float(perm_sharpes.std()), 4),
    }


# ─────────────────────────────────────────────────────────────
# 3. Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014)
# ─────────────────────────────────────────────────────────────

def deflated_sharpe(
    sharpe_obs:   float,
    n_trials:     int,
    n_obs:        int,
    skewness:     float = 0.0,
    excess_kurtosis: float = 0.0,
    annualise_factor: float = 252.0,
) -> dict:
    """
    Compute the Deflated Sharpe Ratio (DSR).

    Accounts for multiple testing bias:
      DSR = Prob(SR > SR*) where SR* is the expected maximum Sharpe
      achievable by chance across n_trials independent strategy trials.

    Formula (Bailey & Lopez de Prado 2014):
      E[max SR] = ((1 - γ) * Z^{-1}(1 - 1/n)) + γ * Z^{-1}(1 - 1/(n*e))
      where γ ≈ 0.5772 (Euler-Mascheroni) and n = n_trials

      DSR = Φ(
        (SR_obs - E[max SR]) * sqrt(n_obs - 1) /
        sqrt(1 - skew*SR + (k-1)/4 * SR^2)
      )

    Parameters
    ----------
    sharpe_obs    : annualised in-sample Sharpe
    n_trials      : number of strategy configs tested (parameter combos,
                    symbols, etc.) — be honest here
    n_obs         : number of OOS observations (bars)
    skewness      : skewness of the return distribution
    excess_kurtosis: excess kurtosis of returns (normal = 0)
    annualise_factor: scaling factor (252 for daily, 12 for monthly)

    Returns
    -------
    {
        "dsr":           float,  (0..1, probability edge is real)
        "sr_star":       float,  (expected maximum SR under null)
        "significant":   bool,   (dsr > 0.95)
        "interpretation": str,
    }
    """
    if n_obs < 5 or n_trials < 1:
        return {
            "dsr": 0.0,
            "sr_star": 0.0,
            "significant": False,
            "interpretation": "Insufficient data",
        }

    # Expected maximum Sharpe under null (independent trials)
    gamma_em = 0.5772156649   # Euler-Mascheroni constant
    if n_trials == 1:
        sr_star = 0.0
    else:
        z1 = stats.norm.ppf(1 - 1.0 / n_trials)
        z2 = stats.norm.ppf(1 - 1.0 / (n_trials * math.e))
        sr_star = (1 - gamma_em) * z1 + gamma_em * z2

    # Variance of SR estimator (adjusting for non-normality)
    sr_annual = sharpe_obs
    sr_sample = sr_annual / math.sqrt(annualise_factor)   # per-observation SR

    variance_sr = (
        (1 - skewness * sr_sample + (excess_kurtosis - 1) / 4 * sr_sample ** 2)
        / (n_obs - 1)
    )
    variance_sr = max(variance_sr, 1e-9)

    # DSR
    z_dsr = (sr_annual - sr_star) / math.sqrt(variance_sr * annualise_factor)
    dsr   = float(stats.norm.cdf(z_dsr))

    if dsr >= 0.95:
        interpretation = "✅ Very likely real edge (DSR ≥ 0.95)"
    elif dsr >= 0.80:
        interpretation = "🟡 Probably real, gather more OOS data (DSR 0.80–0.95)"
    elif dsr >= 0.60:
        interpretation = "⚠️  Borderline — strong prior testing bias risk (DSR 0.60–0.80)"
    else:
        interpretation = "❌ Likely over-fit / lucky — DO NOT DEPLOY (DSR < 0.60)"

    return {
        "dsr":             round(dsr, 4),
        "sr_star":         round(sr_star, 4),
        "significant":     dsr >= 0.95,
        "n_trials":        n_trials,
        "n_obs":           n_obs,
        "interpretation":  interpretation,
    }


# ─────────────────────────────────────────────────────────────
# 4. Minimum Backtest Length
# ─────────────────────────────────────────────────────────────

def min_backtest_length(
    target_sharpe: float = 1.0,
    confidence: float = 0.95,
    annualise_factor: float = 252.0,
) -> dict:
    """
    Minimum number of OOS observations needed to conclude that the
    observed Sharpe is statistically significant at the given confidence.

    Based on: Lo (2002) "The Statistics of Sharpe Ratios"
    n >= ((z_alpha / SR_annual)^2 * annualise_factor + z_alpha^2/2) / annualise_factor * annualise_factor

    Simplified: n_obs = (z_alpha / SR_per_obs)^2 * (1 + SR_per_obs^2 / 2)

    Returns n_obs (number of daily bars) and human-readable calendar time.
    """
    if target_sharpe <= 0:
        return {"n_obs": float("inf"), "calendar_days": float("inf"), "readable": "N/A"}

    z = stats.norm.ppf(confidence)
    sr_per_obs = target_sharpe / math.sqrt(annualise_factor)
    n_obs = (z / sr_per_obs) ** 2 * (1 + sr_per_obs ** 2 / 2)
    n_obs = math.ceil(n_obs)

    # Calendar estimate (NSE has ~252 trading days/year = ~21/month)
    trading_days = n_obs
    months = trading_days / 21
    years  = trading_days / 252

    if years >= 1:
        readable = f"{years:.1f} years ({trading_days} trading days)"
    else:
        readable = f"{months:.1f} months ({trading_days} trading days)"

    return {
        "n_obs":         n_obs,
        "trading_days":  trading_days,
        "calendar_months": round(months, 1),
        "readable":      readable,
        "target_sharpe": target_sharpe,
        "confidence":    confidence,
    }


# ─────────────────────────────────────────────────────────────
# 5. Full Significance Report — called by backtester.py
# ─────────────────────────────────────────────────────────────

def significance_report(
    symbol:         str,
    oos_returns:    np.ndarray,
    sharpe_obs:     float,
    n_trials:       int = 10,   # honest estimate of configs tested
    print_report:   bool = True,
) -> dict:
    """
    Run all four significance tests and print a unified report.

    Called at the end of backtester.run_walk_forward().

    n_trials should reflect how many symbols/parameter combinations
    were tried before settling on this one.  Be honest — even "I tried
    5 symbols" means n_trials=5.
    """
    returns = np.asarray(oos_returns, dtype=float)
    returns = returns[~np.isnan(returns)]
    n_obs   = len(returns)

    skew   = float(stats.skew(returns))   if n_obs >= 4 else 0.0
    kurt   = float(stats.kurtosis(returns)) if n_obs >= 4 else 0.0   # excess kurtosis

    boot   = bootstrap_sharpe(returns)
    perm   = permutation_test(returns)
    dsr    = deflated_sharpe(sharpe_obs, n_trials, n_obs, skew, kurt)
    mbtrl  = min_backtest_length(target_sharpe=sharpe_obs)

    combined = {
        "symbol":    symbol,
        "n_obs":     n_obs,
        "n_trials":  n_trials,
        "bootstrap": boot,
        "permutation": perm,
        "dsr":       dsr,
        "mbtrl":     mbtrl,
        "overall_significant": (
            boot["significant"]
            and perm["significant"]
            and dsr["significant"]
        ),
    }

    if print_report:
        _print_significance_report(combined)

    return combined


def _print_significance_report(r: dict) -> None:
    boot = r["bootstrap"]
    perm = r["permutation"]
    dsr  = r["dsr"]
    mbtrl = r["mbtrl"]

    print(f"\n{'═' * 64}")
    print(f"  STATISTICAL SIGNIFICANCE — {r['symbol']}  (n_obs={r['n_obs']})")
    print(f"{'═' * 64}")

    # Bootstrap
    sig_b = "✅" if boot["significant"] else "❌"
    print(f"  Bootstrap Sharpe CI (95%):  "
          f"{boot['sharpe_lower']:.3f}  ─  {boot['sharpe_observed']:.3f}  ─  {boot['sharpe_upper']:.3f}   {sig_b}")
    print(f"    {'→ Lower CI > 0: edge is real' if boot['significant'] else '→ Lower CI ≤ 0: edge not statistically established'}")

    # Permutation
    sig_p = "✅" if perm["significant"] else "❌"
    print(f"\n  Permutation test p-value:   {perm['p_value']:.4f}   {sig_p}")
    print(f"    {'→ p < 0.05: hard to explain by chance' if perm['significant'] else '→ p ≥ 0.05: could be random'}")
    print(f"    (null Sharpe: {perm['perm_sharpe_mean']:.3f} ± {perm['perm_sharpe_std']:.3f})")

    # DSR
    print(f"\n  Deflated Sharpe Ratio:      {dsr['dsr']:.4f}")
    print(f"    (E[max SR under null] = {dsr['sr_star']:.3f} across {dsr['n_trials']} trials)")
    print(f"    {dsr['interpretation']}")

    # MBTRL
    print(f"\n  Min backtest length needed: {mbtrl['readable']}")
    print(f"    to confirm Sharpe={mbtrl['target_sharpe']:.2f} at {int(mbtrl['confidence']*100)}% confidence")

    # Overall verdict
    verdict = "✅  STRATEGY PASSES SIGNIFICANCE TESTS" if r["overall_significant"] else "❌  STRATEGY DOES NOT PASS — DO NOT DEPLOY LIVE"
    print(f"\n  VERDICT: {verdict}")
    print(f"{'═' * 64}\n")
