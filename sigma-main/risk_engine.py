"""
risk_engine.py — Portfolio-level Value at Risk (VaR)

Replaces the per-trade stop-loss (STOP_LOSS_PCT) with a proper
statistical measure of total portfolio risk.

What VaR means:
  "95% VaR = ₹12,000" means:
  There is only a 5% chance the portfolio loses MORE than ₹12,000
  in a single day, based on historical return patterns.

Three VaR methods implemented:
  1. Historical    — replay actual past P&L, take the 5th percentile
  2. Parametric    — assume normal distribution of returns
  3. Monte Carlo   — simulate 10,000 random portfolio paths

All three are computed; the most CONSERVATIVE (worst) is used.

Additional risk metrics:
  - CVaR (Conditional VaR / Expected Shortfall): avg loss BEYOND VaR
  - Max Drawdown: worst peak-to-trough loss in history
  - Portfolio Beta: sensitivity to Nifty 50 moves
  - Correlation matrix: which positions move together (concentration risk)
  - Sharpe Ratio: return per unit of risk

VaR Breach Actions:
  If VaR_daily > VAR_LIMIT_PCT of portfolio value:
    → Block all new BUY orders (no adding risk)
    → Alert via Telegram
    → Log warning in scan output

Config params (add to config.py):
  VAR_CONFIDENCE     = 0.95    # 95% confidence level
  VAR_LIMIT_PCT      = 5.0     # block buys if 1-day VaR > 5% of portfolio
  VAR_LOOKBACK_DAYS  = 252     # 1 year of history for historical VaR
  MONTE_CARLO_SIMS   = 10000   # simulations for MC VaR
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Data Collection — fetch return history for all positions
# ─────────────────────────────────────────────────────────────

def _fetch_returns(symbols: list[str], days: int) -> Optional[pd.DataFrame]:
    """
    Fetch daily close prices for all symbols and compute log returns.
    Returns a DataFrame of shape (days, n_symbols) with log returns.
    Returns None if data unavailable for any symbol.
    """
    from data_engine import get_historical

    prices = {}
    for sym in symbols:
        df = get_historical(sym, days=days + 10)   # buffer for weekends
        if df is None or len(df) < 20:
            logger.warning(f"VaR: insufficient history for {sym} — using available data")
            if df is not None and len(df) >= 5:
                prices[sym] = df.set_index("date")["close"]
        else:
            prices[sym] = df.set_index("date")["close"]

    if not prices:
        return None

    price_df  = pd.DataFrame(prices).dropna(how="all").ffill()
    return_df = np.log(price_df / price_df.shift(1)).dropna()
    return return_df


def _portfolio_weights(positions: dict, prices: dict) -> tuple[list[str], np.ndarray]:
    """
    Compute portfolio weights (fraction of total value per position).
    Returns (symbols_list, weights_array).
    """
    values = {}
    for sym, pos in positions.items():
        ltp = prices.get(sym, pos["avg_price"])
        values[sym] = ltp * pos["qty"]

    total = sum(values.values())
    if total <= 0:
        syms = list(positions.keys())
        return syms, np.ones(len(syms)) / len(syms)

    syms    = list(values.keys())
    weights = np.array([values[s] / total for s in syms])
    return syms, weights


# ─────────────────────────────────────────────────────────────
# VaR Methods
# ─────────────────────────────────────────────────────────────

def _historical_var(port_returns: np.ndarray, confidence: float) -> float:
    """
    Historical simulation VaR.
    Sort actual portfolio P&L history; take the (1-confidence) percentile.
    """
    sorted_r = np.sort(port_returns)
    idx      = int((1 - confidence) * len(sorted_r))
    return float(-sorted_r[idx])   # return as positive loss


def _parametric_var(port_returns: np.ndarray, confidence: float) -> float:
    """
    Parametric (Gaussian) VaR.
    Assumes returns are normally distributed.
    VaR = μ − z * σ  where z is the confidence z-score.
    """
    from scipy.stats import norm
    mu    = np.mean(port_returns)
    sigma = np.std(port_returns, ddof=1)
    z     = norm.ppf(confidence)
    return float(-(mu - z * sigma))


def _monte_carlo_var(port_returns: np.ndarray, confidence: float,
                      n_sims: int) -> float:
    """
    Monte Carlo VaR.
    Fit mean + covariance from historical returns; simulate n_sims paths.
    """
    mu    = np.mean(port_returns)
    sigma = np.std(port_returns, ddof=1)
    rng   = np.random.default_rng(seed=42)
    sims  = rng.normal(mu, sigma, n_sims)
    return float(-np.percentile(sims, (1 - confidence) * 100))


def _cvar(port_returns: np.ndarray, confidence: float) -> float:
    """
    Conditional VaR (Expected Shortfall).
    Average loss in the worst (1-confidence) scenarios.
    More conservative than VaR — tells you AVERAGE loss in bad scenarios.
    """
    var_threshold = np.percentile(port_returns, (1 - confidence) * 100)
    tail_losses   = port_returns[port_returns <= var_threshold]
    if len(tail_losses) == 0:
        return 0.0
    return float(-np.mean(tail_losses))


def _max_drawdown(port_returns: np.ndarray) -> float:
    """Max peak-to-trough loss over the return history."""
    cumulative = np.cumprod(1 + port_returns)
    running_max = np.maximum.accumulate(cumulative)
    drawdowns   = (cumulative - running_max) / running_max
    return float(-np.min(drawdowns))


def _sharpe_ratio(port_returns: np.ndarray,
                   risk_free_annual: float = 0.065) -> float:
    """
    Annualised Sharpe ratio.
    risk_free_annual: RBI repo rate proxy (~6.5% as of 2025)
    """
    rf_daily = risk_free_annual / 252
    excess   = port_returns - rf_daily
    if np.std(excess, ddof=1) == 0:
        return 0.0
    return float(np.mean(excess) / np.std(excess, ddof=1) * np.sqrt(252))


# ─────────────────────────────────────────────────────────────
# Correlation / Concentration Risk
# ─────────────────────────────────────────────────────────────

def _correlation_risk(returns_df: pd.DataFrame,
                       symbols: list[str]) -> dict:
    """
    Compute correlation matrix for portfolio positions.
    Flags highly correlated pairs (>0.8) as concentration risk.
    """
    sub     = returns_df[symbols].dropna()
    if len(sub) < 10 or len(symbols) < 2:
        return {"matrix": {}, "high_corr_pairs": []}

    corr    = sub.corr()
    pairs   = []
    for i in range(len(symbols)):
        for j in range(i + 1, len(symbols)):
            c = corr.iloc[i, j]
            if abs(c) >= 0.80:
                pairs.append({
                    "pair":        f"{symbols[i]}-{symbols[j]}",
                    "correlation": round(c, 3),
                    "risk":        "HIGH" if abs(c) >= 0.90 else "MEDIUM",
                })

    return {
        "matrix":          {s: {t: round(corr.loc[s, t], 3)
                                for t in symbols} for s in symbols},
        "high_corr_pairs": pairs,
    }


def _portfolio_beta(port_returns: np.ndarray,
                     nifty_df: Optional[pd.DataFrame]) -> Optional[float]:
    """
    Beta of portfolio vs Nifty 50.
    Beta > 1 = more volatile than market; Beta < 1 = defensive.
    """
    if nifty_df is None or len(nifty_df) < 20:
        return None
    nifty_ret = np.log(nifty_df["close"] / nifty_df["close"].shift(1)).dropna().values
    n = min(len(port_returns), len(nifty_ret))
    if n < 10:
        return None
    pr = port_returns[-n:]
    nr = nifty_ret[-n:]
    cov  = np.cov(pr, nr)[0, 1]
    var  = np.var(nr, ddof=1)
    return round(cov / var, 3) if var > 0 else None


# ─────────────────────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────────────────────

def compute_portfolio_var(
    positions: dict,
    current_prices: dict,
    portfolio_value: float,
    nifty_df: Optional[pd.DataFrame] = None,
) -> dict:
    """
    Compute full portfolio risk metrics.

    Args:
        positions       : portfolio.positions dict {symbol: {qty, avg_price, ...}}
        current_prices  : {symbol: ltp}
        portfolio_value : total portfolio value in ₹ (cash + invested)
        nifty_df        : optional Nifty OHLCV DataFrame for Beta

    Returns dict with:
        var_1d_inr      : 1-day 95% VaR in ₹ (worst of 3 methods)
        var_1d_pct      : VaR as % of portfolio
        cvar_1d_inr     : Conditional VaR in ₹
        max_drawdown    : max historical drawdown (0-1 fraction)
        sharpe_ratio    : annualised Sharpe
        beta            : portfolio beta vs Nifty (or None)
        breach          : True if VaR exceeds VAR_LIMIT_PCT
        breach_msg      : human-readable breach explanation
        correlation     : correlation matrix + high-corr pairs
        methods         : VaR from each of the 3 methods (for transparency)
    """
    # Guard: no positions
    if not positions:
        return _empty_var_result()

    symbols = list(positions.keys())
    days    = getattr(config, "VAR_LOOKBACK_DAYS", 252)
    conf    = getattr(config, "VAR_CONFIDENCE",    0.95)
    n_sims  = getattr(config, "MONTE_CARLO_SIMS",  10_000)

    # ── Fetch return history ─────────────────────────────────
    returns_df = _fetch_returns(symbols, days)
    if returns_df is None or returns_df.empty:
        logger.warning("VaR: could not fetch return history — risk metrics unavailable")
        return _empty_var_result(reason="Insufficient return history")

    # ── Portfolio weights ────────────────────────────────────
    valid_syms, weights = _portfolio_weights(positions, current_prices)

    # Filter returns_df to only valid symbols (some may have been dropped)
    avail = [s for s in valid_syms if s in returns_df.columns]
    if not avail:
        return _empty_var_result(reason="No valid return series")

    weights_avail = np.array([weights[valid_syms.index(s)] for s in avail])
    weights_avail = weights_avail / weights_avail.sum()   # renormalise

    # ── Portfolio daily returns (weighted sum) ───────────────
    sub_returns = returns_df[avail].dropna()
    if len(sub_returns) < 20:
        return _empty_var_result(reason="Too few return observations")

    port_returns = sub_returns.values @ weights_avail   # shape: (T,)

    # ── Three VaR methods ────────────────────────────────────
    # v13: Use Ledoit-Wolf shrunk covariance for parametric + MC methods
    try:
        from portfolio_optimizer import estimate_covariance as lw_cov
        cov_matrix, cov_meta = lw_cov(sub_returns)
        # Shrunk portfolio variance (more stable than raw sample cov)
        port_var_shrunk = float(weights_avail @ cov_matrix @ weights_avail)
        logger.debug(f"LW covariance used for VaR: method={cov_meta.get('method','?')} "
                     f"shrinkage={cov_meta.get('shrinkage_coeff','N/A')}")
    except Exception as lw_err:
        logger.debug(f"LW cov unavailable: {lw_err}")
        port_var_shrunk = float(np.var(port_returns, ddof=1))
    try:
        hist_var = _historical_var(port_returns, conf)
        # v13: parametric VaR uses Ledoit-Wolf portfolio variance
        from scipy.stats import norm as _norm
        mu_p    = float(np.mean(port_returns))
        sigma_p = float(np.sqrt(port_var_shrunk))
        para_var = float(-(mu_p - _norm.ppf(conf) * sigma_p))
    except Exception as e:
        logger.error(f"VaR calculation error: {e}")
        return _empty_var_result(reason=str(e))

    try:
        mc_var = _monte_carlo_var(port_returns, conf, n_sims)
    except Exception as e:
        logger.warning(f"Monte Carlo VaR failed: {e}")
        mc_var = max(hist_var, para_var)

    # Use the most conservative (highest) estimate
    var_1d_pct = max(hist_var, para_var, mc_var)
    var_1d_inr = round(portfolio_value * var_1d_pct, 2)

    # ── Additional metrics ───────────────────────────────────
    cvar_pct  = _cvar(port_returns, conf)
    cvar_inr  = round(portfolio_value * cvar_pct, 2)
    max_dd    = _max_drawdown(port_returns)
    sharpe    = _sharpe_ratio(port_returns)
    beta      = _portfolio_beta(port_returns, nifty_df)
    corr_data = _correlation_risk(returns_df, avail)

    # ── Breach check ─────────────────────────────────────────
    var_limit    = getattr(config, "VAR_LIMIT_PCT", 5.0) / 100.0
    breach       = var_1d_pct > var_limit
    breach_msg   = ""
    if breach:
        breach_msg = (
            f"⚠️ VaR BREACH: 1-day {conf:.0%} VaR = ₹{var_1d_inr:,.0f} "
            f"({var_1d_pct:.2%} of portfolio) exceeds limit of {var_limit:.2%}. "
            f"No new BUY orders until risk reduces."
        )
        logger.warning(breach_msg)
        try:
            from alerts import alert_error
            alert_error(breach_msg)
        except Exception:
            pass

    result = {
        "var_1d_inr":    var_1d_inr,
        "var_1d_pct":    round(var_1d_pct * 100, 3),
        "cvar_1d_inr":   cvar_inr,
        "cvar_1d_pct":   round(cvar_pct * 100, 3),
        "max_drawdown":  round(max_dd * 100, 3),
        "sharpe_ratio":  round(sharpe, 3),
        "beta":          beta,
        "confidence":    conf,
        "portfolio_value": portfolio_value,
        "n_positions":   len(avail),
        "lookback_days": len(sub_returns),
        "breach":        breach,
        "breach_msg":    breach_msg,
        "correlation":   corr_data,
        "methods": {
            "historical":   round(hist_var * 100, 3),
            "parametric":   round(para_var * 100, 3),
            "monte_carlo":  round(mc_var  * 100, 3),
        },
    }

    # ── Stress Tests (v17) ────────────────────────────────────
    try:
        from stress_test import run_all_scenarios, reverse_stress_test

        # Build position betas from decomposition (best-effort)
        position_betas = {}
        try:
            from pnl_decomposition import _get_nifty_df as _nifty_getter
            nifty_df_stress = _nifty_getter(days=252)
            if nifty_df_stress is not None:
                nifty_ret_stress = np.log(
                    nifty_df_stress["close"] / nifty_df_stress["close"].shift(1)
                ).dropna().values
                for sym in avail:
                    if sym in returns_df.columns:
                        sr = returns_df[sym].dropna().values
                        n  = min(len(sr), len(nifty_ret_stress))
                        if n >= 20:
                            cov_sn = np.cov(sr[-n:], nifty_ret_stress[-n:])[0, 1]
                            var_n  = np.var(nifty_ret_stress[-n:], ddof=1)
                            if var_n > 0:
                                position_betas[sym] = round(cov_sn / var_n, 3)
        except Exception as _beta_err:
            logger.debug(f"Stress beta calc failed (non-fatal): {_beta_err}")

        # Sector map from positions
        sector_map = {
            sym: positions[sym].get("sector", "OTHER")
            for sym in positions
        }

        stress_results  = run_all_scenarios(
            positions, current_prices, portfolio_value,
            position_betas=position_betas,
            sector_map=sector_map,
        )
        rev_stress      = reverse_stress_test(
            portfolio_value, positions, current_prices,
            loss_target_pct=20.0,
            position_betas=position_betas,
            sector_map=sector_map,
        )
        result["stress_tests"]        = stress_results
        result["reverse_stress_test"] = rev_stress

        if stress_results:
            worst = stress_results[0]
            logger.info(
                f"Stress tests: worst scenario={worst['name']} "
                f"loss=₹{worst['total_pnl_inr']:,.0f} ({worst['total_pnl_pct']:+.1f}%)"
            )
    except Exception as _stress_err:
        logger.warning(f"Stress tests failed (non-fatal): {_stress_err}")
        result["stress_tests"]        = []
        result["reverse_stress_test"] = {}

    logger.info(
        f"VaR computed: 1d-VaR=₹{var_1d_inr:,.0f} ({var_1d_pct:.2%}) "
        f"CVaR=₹{cvar_inr:,.0f} Sharpe={sharpe:.2f} Beta={beta} "
        f"MaxDD={max_dd:.2%} {'🚨 BREACH' if breach else '✅ OK'}"
    )
    return result


def _empty_var_result(reason: str = "") -> dict:
    return {
        "var_1d_inr":    0.0,
        "var_1d_pct":    0.0,
        "cvar_1d_inr":   0.0,
        "cvar_1d_pct":   0.0,
        "max_drawdown":  0.0,
        "sharpe_ratio":  0.0,
        "beta":          None,
        "confidence":    getattr(config, "VAR_CONFIDENCE", 0.95),
        "portfolio_value": 0.0,
        "n_positions":   0,
        "lookback_days": 0,
        "breach":        False,
        "breach_msg":    reason,
        "correlation":   {"matrix": {}, "high_corr_pairs": []},
        "methods":       {"historical": 0.0, "parametric": 0.0, "monte_carlo": 0.0},
    }


# ─────────────────────────────────────────────────────────────
# Pretty Printer
# ─────────────────────────────────────────────────────────────

def print_var_report(var_result: dict):
    """Print a formatted VaR risk report to console."""
    if not var_result or var_result["var_1d_inr"] == 0:
        print("  ⚠️  VaR unavailable — insufficient position history")
        return

    conf    = var_result["confidence"]
    breach  = var_result["breach"]
    corr    = var_result.get("correlation", {})

    print(f"\n  {'🚨' if breach else '✅'} Portfolio Risk (VaR @ {conf:.0%} confidence)")
    print(f"  1-day VaR:      ₹{var_result['var_1d_inr']:>10,.0f}  ({var_result['var_1d_pct']:.2f}% of portfolio)")
    print(f"  1-day CVaR:     ₹{var_result['cvar_1d_inr']:>10,.0f}  ({var_result['cvar_1d_pct']:.2f}%  — avg loss in worst scenarios)")
    print(f"  Max Drawdown:   {var_result['max_drawdown']:>9.2f}%  (worst peak-to-trough)")
    print(f"  Sharpe Ratio:   {var_result['sharpe_ratio']:>10.3f}  (annualised, rf=6.5%)")
    if var_result["beta"] is not None:
        beta_lbl = "aggressive" if var_result["beta"] > 1.2 else "defensive" if var_result["beta"] < 0.8 else "neutral"
        print(f"  Beta vs Nifty:  {var_result['beta']:>10.3f}  ({beta_lbl})")
    print(f"  VaR Methods:    hist={var_result['methods']['historical']:.2f}%  "
          f"param={var_result['methods']['parametric']:.2f}%  "
          f"MC={var_result['methods']['monte_carlo']:.2f}%")

    pairs = corr.get("high_corr_pairs", [])
    if pairs:
        print(f"\n  ⚠️  High correlation pairs (concentration risk):")
        for p in pairs:
            print(f"     {p['pair']}: {p['correlation']:+.2f} [{p['risk']}]")

    if breach:
        print(f"\n  🚨 {var_result['breach_msg']}")


# ─────────────────────────────────────────────────────────────
# Fix 4: Max Daily Loss (MDL) Kill Switch
# ─────────────────────────────────────────────────────────────
#
# If total P&L (realised + unrealised) drops below -MDL_PCT% of capital,
# the kill switch:
#   1. Cancels all pending GTT orders
#   2. Market-sells all open positions
#   3. Writes a kill_switch_<date>.lock file to block trading for 24 hours
#
# Config: MDL_PCT (default 2.0) in config.py

import os as _os
from datetime import date as _date, datetime as _datetime

_KILL_LOCK_DIR = _os.path.join(_os.path.dirname(__file__), "locks")
_os.makedirs(_KILL_LOCK_DIR, exist_ok=True)

# Session-start equity — set once at bot startup via record_session_start_equity()
# and used as the MDL reference instead of static DEMO_CASH.
_SESSION_START_EQUITY: float = 0.0
_SESSION_DATE: str = ""


def record_session_start_equity(portfolio, prices: dict = None) -> float:
    """
    Call once at bot startup (after reconcile_positions) to snapshot
    today's starting equity.  This is the MTM reference for MDL checks.

    Args:
        portfolio : Portfolio object
        prices    : current LTP dict (pass {} if quotes not yet loaded)

    Returns the recorded equity value.
    """
    global _SESSION_START_EQUITY, _SESSION_DATE
    prices = prices or {}
    invested = sum(p["avg_price"] * p["qty"] for p in portfolio.positions.values())
    equity = round(portfolio.cash + invested + portfolio.unrealised_pnl(prices), 2)
    _SESSION_START_EQUITY = equity
    _SESSION_DATE = _date.today().isoformat()
    logger.info(f"📊 Session start equity recorded: ₹{equity:,.2f} ({_SESSION_DATE})")
    return equity


def get_session_start_equity(portfolio) -> float:
    """
    Return the session-start equity.  If record_session_start_equity()
    was never called (e.g. unit tests), fall back to DEMO_CASH.
    """
    if _SESSION_START_EQUITY > 0 and _SESSION_DATE == _date.today().isoformat():
        return _SESSION_START_EQUITY
    # Fallback: use config capital
    return float(getattr(config, "DEMO_CASH", 100_000))


def is_kill_switch_active() -> bool:
    """Returns True if the kill switch lock file exists for today."""
    lock_path = _os.path.join(_KILL_LOCK_DIR, f"kill_switch_{_date.today().isoformat()}.lock")
    return _os.path.exists(lock_path)


def _activate_kill_switch(reason: str):
    """Write kill switch lock file for today."""
    lock_path = _os.path.join(_KILL_LOCK_DIR, f"kill_switch_{_date.today().isoformat()}.lock")
    try:
        with open(lock_path, "w") as f:
            f.write(f"activated={_datetime.now().isoformat()}\nreason={reason}\n")
        logger.critical(f"🔴 KILL SWITCH ACTIVATED: {reason}. Lock written: {lock_path}")
    except Exception as e:
        logger.error(f"Failed to write kill switch lock: {e}")


def check_max_daily_loss(
    portfolio,
    current_prices: dict,
) -> bool:
    """
    Check if today's MTM (Mark-to-Market) has breached the Max Daily Loss threshold.

    MTM = current_equity − session_start_equity
    where session_start_equity is set by record_session_start_equity() at bot startup.

    This is the correct measure for live accounts: it reflects actual intraday
    loss relative to where you started the day, not a static DEMO_CASH constant.

    Args:
        portfolio      : Portfolio object with .cash, .positions, .trades
        current_prices : {symbol: ltp}

    Returns True if MDL was breached and kill switch was triggered.
    If already triggered today, returns True immediately without re-triggering.
    """
    # Already triggered today — stay locked
    if is_kill_switch_active():
        logger.warning("🔴 Kill switch active for today — all trading blocked.")
        return True

    mdl_pct = getattr(config, "MDL_PCT", 2.0) / 100.0
    if mdl_pct <= 0:
        return False

    try:
        # Session-start equity: set at startup via record_session_start_equity()
        session_start = get_session_start_equity(portfolio)

        # Current equity: cash + positions at LTP
        current_equity = portfolio.equity(current_prices)

        # True MTM = how much equity has moved since session open
        mtm = current_equity - session_start
        mdl_threshold = -mdl_pct * session_start

        logger.info(
            f"MTM check: session_start=₹{session_start:,.0f}  "
            f"current=₹{current_equity:,.0f}  "
            f"mtm=₹{mtm:+,.0f}  "
            f"threshold=₹{mdl_threshold:,.0f}"
        )

        if mtm <= mdl_threshold:
            reason = (
                f"MTM ₹{mtm:+,.0f} breached MDL "
                f"threshold ₹{mdl_threshold:,.0f} ({mdl_pct:.1%} of session start ₹{session_start:,.0f})"
            )
            logger.critical(f"🚨 MDL BREACH: {reason}")

            # Step 1: Cancel all GTT orders
            _cancel_all_gtts()

            # Step 2: Market-sell all open positions
            _emergency_sell_all(portfolio, current_prices)

            # Step 3: Clear in-memory partial exits + trailing stops so they
            #         can't fire duplicate sells after the kill switch fires.
            #         (v11 fix — these dicts persist across the kill-switch boundary)
            try:
                from arbiter import clear_all_pending_orders
                clear_all_pending_orders()
            except Exception as _clr_err:
                logger.error(f"MDL: could not clear arbiter state: {_clr_err}")

            # Step 4: Activate kill switch lock for today
            _activate_kill_switch(reason)

            # Step 5: Alert
            try:
                from alerts import alert_error
                alert_error(
                    f"🚨 MTM KILL SWITCH TRIGGERED\n"
                    f"Session start: ₹{session_start:,.0f}\n"
                    f"Current equity: ₹{current_equity:,.0f}\n"
                    f"MTM: ₹{mtm:+,.0f} (threshold ₹{mdl_threshold:,.0f})\n"
                    f"All GTTs cancelled. All positions sold.\n"
                    f"Trading locked for today. Restart tomorrow."
                )
            except Exception:
                pass

            return True

    except Exception as e:
        logger.error(f"MDL check failed: {e}")

    return False


def _cancel_all_gtts():
    """Cancel all pending GTT orders on Kite."""
    try:
        from data_engine import get_kite
        kite = get_kite()
        gtts = kite.get_gtts()
        cancelled = 0
        for gtt in gtts:
            try:
                kite.delete_gtt(gtt["id"])
                cancelled += 1
                logger.info(f"MDL: Cancelled GTT id={gtt['id']}")
            except Exception as e:
                logger.warning(f"MDL: Could not cancel GTT {gtt['id']}: {e}")
        logger.info(f"MDL: Cancelled {cancelled} GTT order(s)")
    except Exception as e:
        logger.error(f"MDL: GTT cancellation failed: {e}")


def _emergency_sell_all(portfolio, current_prices: dict):
    """Market-sell all open positions immediately.
    If a MARKET order is rejected (e.g. lower-circuit halt), retries once
    as a LIMIT order at the lower-circuit price, then fires an alert."""
    if not portfolio.positions:
        logger.info("MDL: No open positions to sell.")
        return

    try:
        from data_engine import get_kite
        from alerts import alert as send_alert
        kite = get_kite()
        for sym, pos in list(portfolio.positions.items()):
            try:
                ltp = current_prices.get(sym, pos["avg_price"])
                if not getattr(config, "PAPER_TRADING", True):
                    # Live mode: attempt MARKET sell first
                    placed = False
                    try:
                        oid = kite.place_order(
                            variety=kite.VARIETY_REGULAR,
                            exchange=config.EXCHANGE,
                            tradingsymbol=sym,
                            transaction_type=kite.TRANSACTION_TYPE_SELL,
                            quantity=pos["qty"],
                            product=config.PRODUCT,
                            order_type=kite.ORDER_TYPE_MARKET,
                            tag="MDL_KILL_SWITCH",
                        )
                        logger.critical(f"MDL: MARKET SELL {sym} ×{pos['qty']} placed → order {oid}")
                        placed = True
                    except Exception as market_err:
                        logger.error(f"MDL: MARKET SELL failed for {sym}: {market_err} — trying circuit-limit fallback")

                    if not placed:
                        # Circuit-limit fallback: lower circuit = LTP × (1 - 0.20)
                        # NSE hard lower circuit is 20% below prev close for most stocks.
                        circuit_price = round(ltp * 0.80, 2)
                        try:
                            oid = kite.place_order(
                                variety=kite.VARIETY_REGULAR,
                                exchange=config.EXCHANGE,
                                tradingsymbol=sym,
                                transaction_type=kite.TRANSACTION_TYPE_SELL,
                                quantity=pos["qty"],
                                product=config.PRODUCT,
                                order_type=kite.ORDER_TYPE_LIMIT,
                                price=circuit_price,
                                tag="MDL_CIRCUIT_FALLBACK",
                            )
                            logger.critical(
                                f"MDL: CIRCUIT-LIMIT SELL {sym} ×{pos['qty']} "
                                f"@ ₹{circuit_price} placed → order {oid}"
                            )
                            placed = True
                        except Exception as limit_err:
                            logger.critical(f"MDL: CIRCUIT-LIMIT SELL also failed for {sym}: {limit_err}")

                    if not placed:
                        # Both attempts failed — alert operator; position remains open
                        msg = (
                            f"🚨 KILL SWITCH: UNABLE TO EXIT {sym} ×{pos['qty']}. "
                            f"MARKET and CIRCUIT-LIMIT orders both rejected. "
                            f"Manual intervention required immediately."
                        )
                        logger.critical(msg)
                        try:
                            send_alert(msg)
                        except Exception:
                            pass
                else:
                    # Paper mode: simulate sell at current LTP
                    portfolio.sell(sym, ltp, signal_source="MDL_KILL_SWITCH")
                    logger.critical(f"MDL: Paper SELL {sym} ×{pos['qty']} @ ₹{ltp:.2f}")
            except Exception as e:
                logger.error(f"MDL: Emergency sell failed for {sym}: {e}")
    except Exception as e:
        logger.error(f"MDL: Emergency sell-all failed: {e}")


# ─────────────────────────────────────────────────────────────
# v24: Dynamic Risk Constraints
# ─────────────────────────────────────────────────────────────
#
# Static risk limits (fixed VaR cap, fixed Kelly fraction) are the right
# baseline but they ignore the current state of the market and portfolio.
# Institutional systems tighten exposure dynamically based on:
#   1. Realised drawdown today (intraday equity loss)
#   2. VaR regime (how stressed the portfolio is right now)
#   3. Consecutive losses (cool-off after loss streak)
#   4. Market volatility regime (BULL/RANGE/BEAR)
#
# Output: a DynamicRiskMultiplier (0.0–1.0) that scales:
#   - Kelly fraction           → smaller positions under stress
#   - VaR limit                → tighter portfolio-level cap
#   - Max concurrent positions → fewer bets in bear markets
#
# All calculations are non-blocking and never raise.
# ─────────────────────────────────────────────────────────────

def get_dynamic_risk_multiplier(
    portfolio,
    current_prices: dict,
    regime:         str  = "range",
    var_result:     dict = None,
    loss_streak:    int  = 0,
) -> dict:
    """
    Compute a dynamic risk multiplier (0.0–1.0) for the current state.

    The multiplier is the PRODUCT of four independent sub-multipliers:
      1. drawdown_mult  : scales with intraday equity loss
      2. var_mult       : scales with how close VaR is to the limit
      3. streak_mult    : scales with consecutive losing trades
      4. regime_mult    : scales with market regime (bull/range/bear)

    Each sub-multiplier is in [0.20, 1.00].
    Product is clamped to [DYNAMIC_RISK_FLOOR, 1.00].

    Returns dict:
      multiplier       : final combined multiplier (apply to Kelly fraction)
      drawdown_mult    : drawdown component
      var_mult         : VaR stress component
      streak_mult      : loss-streak component
      regime_mult      : regime component
      adjusted_kelly   : KELLY_FRACTION × multiplier (ready to use)
      tightened        : bool — True if any component < 0.95
      reason           : human-readable description
    """
    try:
        reasons = []

        # ── 1. Drawdown multiplier ────────────────────────────
        # Tighten as intraday loss grows toward MDL threshold
        # At 0% loss → 1.00×; at MDL threshold → 0.20×
        drawdown_mult = 1.0
        try:
            session_start  = get_session_start_equity(portfolio)
            current_equity = portfolio.equity(current_prices)
            mdl_pct        = getattr(config, "MDL_PCT", 2.0) / 100.0

            if session_start > 0 and mdl_pct > 0:
                loss_frac = max(0.0, (session_start - current_equity) / session_start)
                # Linear scale: 0% loss → 1.0×; at MDL → 0.20×
                drawdown_mult = float(np.clip(
                    1.0 - (loss_frac / mdl_pct) * 0.80,
                    0.20, 1.0
                ))
                if drawdown_mult < 0.95:
                    pct_used = loss_frac / mdl_pct * 100
                    reasons.append(f"drawdown={loss_frac:.1%}({pct_used:.0f}% of MDL)")
        except Exception:
            drawdown_mult = 1.0

        # ── 2. VaR stress multiplier ──────────────────────────
        # Tighten as portfolio VaR approaches the configured limit
        var_mult = 1.0
        if var_result and isinstance(var_result, dict):
            try:
                var_pct   = float(var_result.get("var_pct", 0.0))
                var_limit = getattr(config, "VAR_LIMIT_PCT", 5.0)
                if var_limit > 0 and var_pct > 0:
                    stress_ratio = var_pct / var_limit   # 0 = no stress, 1 = at limit
                    var_mult = float(np.clip(
                        1.0 - max(0.0, stress_ratio - 0.5) * 1.6,
                        0.30, 1.0
                    ))
                    if var_mult < 0.95:
                        reasons.append(f"VaR={var_pct:.2f}% ({stress_ratio:.0%} of limit)")
            except Exception:
                var_mult = 1.0

        # ── 3. Loss-streak multiplier ─────────────────────────
        # Reduce risk after consecutive losses (anti-tilt)
        # 0 losses → 1.0×; 3 losses → 0.7×; 5+ losses → 0.40×
        streak_mult = 1.0
        if loss_streak > 0:
            streak_mult = float(np.clip(
                1.0 - loss_streak * 0.12,
                0.40, 1.0
            ))
            if streak_mult < 0.95:
                reasons.append(f"loss_streak={loss_streak}")

        # ── 4. Regime multiplier ──────────────────────────────
        # Conservative in bear, neutral in range, slightly full in bull
        _REGIME_RISK_MAP = {
            "bull":  getattr(config, "DYNAMIC_RISK_BULL_MULT",  0.95),
            "range": getattr(config, "DYNAMIC_RISK_RANGE_MULT", 0.80),
            "bear":  getattr(config, "DYNAMIC_RISK_BEAR_MULT",  0.50),
        }
        regime_mult = _REGIME_RISK_MAP.get(regime.lower(), 0.80)
        if regime_mult < 0.90:
            reasons.append(f"regime={regime}")

        # ── Combine ───────────────────────────────────────────
        raw_mult = drawdown_mult * var_mult * streak_mult * regime_mult
        floor    = getattr(config, "DYNAMIC_RISK_FLOOR", 0.15)
        final    = float(np.clip(raw_mult, floor, 1.0))

        base_kelly     = getattr(config, "KELLY_FRACTION", 0.25)
        adjusted_kelly = round(base_kelly * final, 4)
        tightened      = final < 0.95

        if tightened:
            logger.info(
                f"DynamicRisk: multiplier={final:.2f} "
                f"(dd={drawdown_mult:.2f} var={var_mult:.2f} "
                f"streak={streak_mult:.2f} regime={regime_mult:.2f}) "
                f"→ Kelly {base_kelly:.2f}→{adjusted_kelly:.4f}  "
                f"[{'; '.join(reasons)}]"
            )

        return {
            "multiplier":      round(final, 4),
            "drawdown_mult":   round(drawdown_mult, 4),
            "var_mult":        round(var_mult, 4),
            "streak_mult":     round(streak_mult, 4),
            "regime_mult":     round(regime_mult, 4),
            "adjusted_kelly":  adjusted_kelly,
            "tightened":       tightened,
            "reason":          "; ".join(reasons) if reasons else "nominal",
        }

    except Exception as e:
        logger.warning(f"DynamicRisk: calculation failed (non-fatal): {e}")
        return {
            "multiplier":      1.0,
            "drawdown_mult":   1.0,
            "var_mult":        1.0,
            "streak_mult":     1.0,
            "regime_mult":     1.0,
            "adjusted_kelly":  getattr(config, "KELLY_FRACTION", 0.25),
            "tightened":       False,
            "reason":          "error_fallback",
        }
