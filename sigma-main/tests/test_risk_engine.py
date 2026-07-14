"""
tests/test_risk_engine.py — NIFTY EDGE v19
VaR methods, CVaR, kill switch, session equity, max daily loss.

Run: pytest tests/test_risk_engine.py -v
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


# ──────────────────────────────────────────────────────────────
# VaR methods — sanity checks on known distributions
# ──────────────────────────────────────────────────────────────

def test_historical_var_positive():
    from risk_engine import _historical_var
    rng = np.random.default_rng(42)
    returns = rng.normal(0, 0.01, 500)
    var = _historical_var(returns, confidence=0.95)
    assert var > 0


def test_parametric_var_positive():
    from risk_engine import _parametric_var
    rng = np.random.default_rng(42)
    returns = rng.normal(0, 0.01, 500)
    var = _parametric_var(returns, confidence=0.95)
    assert var > 0


def test_monte_carlo_var_positive():
    from risk_engine import _monte_carlo_var
    rng = np.random.default_rng(42)
    returns = rng.normal(0, 0.01, 500)
    var = _monte_carlo_var(returns, confidence=0.95, n_sims=5000)
    assert var > 0


def test_cvar_geq_var():
    from risk_engine import _historical_var, _cvar
    rng = np.random.default_rng(42)
    returns = rng.normal(0, 0.02, 1000)
    var  = _historical_var(returns, confidence=0.95)
    cvar = _cvar(returns, confidence=0.95)
    assert cvar >= var, "CVaR must be >= VaR (expected loss beyond VaR)"


def test_var_scales_with_volatility():
    from risk_engine import _parametric_var
    rng = np.random.default_rng(0)
    low_vol  = rng.normal(0, 0.005, 500)
    high_vol = rng.normal(0, 0.05,  500)
    var_low  = _parametric_var(low_vol,  0.95)
    var_high = _parametric_var(high_vol, 0.95)
    assert var_high > var_low


def test_three_var_methods_roughly_agree():
    """Historical, parametric, and MC VaR should be in the same ballpark."""
    from risk_engine import _historical_var, _parametric_var, _monte_carlo_var
    rng = np.random.default_rng(7)
    returns = rng.normal(0, 0.015, 1000)
    h = _historical_var(returns, 0.95)
    p = _parametric_var(returns, 0.95)
    m = _monte_carlo_var(returns, 0.95, n_sims=10_000)
    # All three should be within 50% of each other for a Gaussian distribution
    assert max(h, p, m) / min(h, p, m) < 1.50


# ──────────────────────────────────────────────────────────────
# Portfolio weights
# ──────────────────────────────────────────────────────────────

def test_portfolio_weights_sum_to_one():
    from risk_engine import _portfolio_weights
    positions = {
        "TCS":      {"qty": 10, "avg_price": 3500.0},
        "INFY":     {"qty": 20, "avg_price": 1500.0},
        "HDFCBANK": {"qty": 5,  "avg_price": 1700.0},
    }
    prices = {"TCS": 3600.0, "INFY": 1550.0, "HDFCBANK": 1750.0}
    syms, weights = _portfolio_weights(positions, prices)
    assert abs(weights.sum() - 1.0) < 1e-9
    assert len(syms) == len(weights)


def test_portfolio_weights_empty_positions():
    from risk_engine import _portfolio_weights
    syms, weights = _portfolio_weights({}, {})
    assert len(syms) == 0


def test_portfolio_weights_single_position():
    from risk_engine import _portfolio_weights
    positions = {"TCS": {"qty": 10, "avg_price": 3500.0}}
    prices    = {"TCS": 3600.0}
    syms, weights = _portfolio_weights(positions, prices)
    assert len(syms) == 1
    assert weights[0] == pytest.approx(1.0)


# ──────────────────────────────────────────────────────────────
# Kill switch
# ──────────────────────────────────────────────────────────────

def test_kill_switch_activates_and_is_detected(tmp_path):
    import datetime
    orig = os.getcwd()
    os.chdir(tmp_path)
    import risk_engine
    orig_dir = risk_engine._KILL_LOCK_DIR
    risk_engine._KILL_LOCK_DIR = str(tmp_path)
    try:
        risk_engine._activate_kill_switch("test")
        assert risk_engine.is_kill_switch_active()
    finally:
        risk_engine._KILL_LOCK_DIR = orig_dir
        os.chdir(orig)


def test_kill_switch_resets_next_day(tmp_path):
    import datetime
    orig = os.getcwd()
    os.chdir(tmp_path)
    import risk_engine
    orig_dir = risk_engine._KILL_LOCK_DIR
    risk_engine._KILL_LOCK_DIR = str(tmp_path)
    try:
        yesterday = (datetime.date.today() - datetime.timedelta(days=1)).isoformat()
        lock_path = os.path.join(str(tmp_path), f"kill_switch_{yesterday}.lock")
        with open(lock_path, "w") as fh:
            fh.write("activated=yesterday\n")
        assert not risk_engine.is_kill_switch_active()
    finally:
        risk_engine._KILL_LOCK_DIR = orig_dir
        os.chdir(orig)


# ──────────────────────────────────────────────────────────────
# Session equity recording
# ──────────────────────────────────────────────────────────────

def test_record_session_start_equity(tmp_path):
    orig = os.getcwd()
    os.chdir(tmp_path)
    try:
        from risk_engine import record_session_start_equity, get_session_start_equity

        class _FakePortfolio:
            cash = 200_000
            positions = {"TCS": {"avg_price": 3500.0, "qty": 10}}
            def unrealised_pnl(self, prices): return 0.0

        p = _FakePortfolio()
        equity = record_session_start_equity(p, {})
        assert equity == pytest.approx(235_000.0, rel=1e-3)
        assert get_session_start_equity(p) == pytest.approx(235_000.0, rel=1e-3)
    finally:
        os.chdir(orig)


# ──────────────────────────────────────────────────────────────
# Max daily loss threshold
# ──────────────────────────────────────────────────────────────

def test_max_daily_loss_not_triggered_on_small_loss(tmp_path):
    orig = os.getcwd()
    os.chdir(tmp_path)
    import risk_engine
    orig_dir = risk_engine._KILL_LOCK_DIR
    risk_engine._KILL_LOCK_DIR = str(tmp_path)
    try:
        from risk_engine import record_session_start_equity, check_max_daily_loss

        class _FakePortfolio:
            cash = 95_000
            positions = {}
            trades = []
            def sell(self, *a, **kw): return {"ok": True, "trade": {}}
            def summary(self): return {"cash": self.cash, "equity": self.cash, "total_pnl": -5000}
            def unrealised_pnl(self, prices): return 0.0

        p = _FakePortfolio()
        record_session_start_equity(p, {})
        triggered = check_max_daily_loss(p, {})
        assert not triggered
    finally:
        risk_engine._KILL_LOCK_DIR = orig_dir
        os.chdir(orig)


def test_max_daily_loss_triggers_on_large_loss(tmp_path):
    """A 10%+ loss on a ₹1L portfolio must trigger the kill switch."""
    orig = os.getcwd()
    os.chdir(tmp_path)
    import risk_engine
    orig_dir = risk_engine._KILL_LOCK_DIR
    risk_engine._KILL_LOCK_DIR = str(tmp_path)
    try:
        from risk_engine import record_session_start_equity, check_max_daily_loss
        import config

        class _FakePortfolio:
            # Start equity 100k, now only 85k → -15% loss
            cash = 85_000
            positions = {}
            trades = []
            def sell(self, *a, **kw): return {"ok": True, "trade": {}}
            def summary(self): return {"cash": 85_000, "equity": 85_000, "total_pnl": -15_000}
            def unrealised_pnl(self, prices): return 0.0

        p = _FakePortfolio()
        # Inject 100k start equity
        risk_engine._session_start_equity = 100_000.0

        # Only trigger if MAX_DAILY_LOSS_PCT is defined and the loss exceeds it
        max_loss_pct = getattr(config, "MAX_DAILY_LOSS_PCT", 5.0)
        if max_loss_pct <= 15.0:
            triggered = check_max_daily_loss(p, {})
            assert triggered, f"Expected kill switch at -15% with MAX_DAILY_LOSS_PCT={max_loss_pct}%"
    finally:
        risk_engine._KILL_LOCK_DIR = orig_dir
        os.chdir(orig)


# ──────────────────────────────────────────────────────────────
# pandas ffill / bfill deprecation guard
# ──────────────────────────────────────────────────────────────

def test_no_fillna_method_deprecation_warning():
    import warnings
    import pandas as pd
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        prices = pd.DataFrame({
            "TCS":  [3400, 3420, None, 3460, 3480],
            "INFY": [1480, None, 1500, 1510, 1520],
        })
        result = prices.dropna(how="all").ffill()
        assert result.isna().sum().sum() == 0
