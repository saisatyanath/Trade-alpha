"""
tests/test_cross_asset_risk.py — NIFTY EDGE v19
Comprehensive tests for cross_asset_risk.py (new in v19).

Run: pytest tests/test_cross_asset_risk.py -v
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────

def _make_portfolio(positions=None):
    from portfolio import Portfolio
    p = Portfolio.__new__(Portfolio)
    p.cash = 500_000
    p.positions = positions or {}
    p.trades = []
    return p


def _synthetic_returns(n_symbols: int, n_days: int, corr: float = 0.5, seed: int = 42) -> dict:
    """
    Generate synthetic daily return Series for n_symbols with a given
    average pairwise correlation. Used to mock _get_returns().
    """
    rng = np.random.default_rng(seed)
    # Common factor + idiosyncratic noise to achieve target correlation
    factor = rng.normal(0, 0.01, n_days)
    symbols = [f"SYM{i}" for i in range(n_symbols)]
    result = {}
    for sym in symbols:
        idio = rng.normal(0, 0.01 * np.sqrt(1 - corr), n_days)
        rets = np.sqrt(corr) * factor + idio
        result[sym] = pd.Series(rets)
    return result


# ──────────────────────────────────────────────────────────────
# _mean_pairwise_corr utility
# ──────────────────────────────────────────────────────────────

def test_mean_pairwise_corr_identity_matrix():
    from cross_asset_risk import _mean_pairwise_corr
    identity = np.eye(4)
    # Upper triangle of identity has all zeros
    assert _mean_pairwise_corr(identity) == pytest.approx(0.0)


def test_mean_pairwise_corr_uniform_matrix():
    from cross_asset_risk import _mean_pairwise_corr
    n = 5
    m = np.full((n, n), 0.60)
    np.fill_diagonal(m, 1.0)
    assert _mean_pairwise_corr(m) == pytest.approx(0.60, abs=1e-6)


def test_mean_pairwise_corr_single_symbol():
    from cross_asset_risk import _mean_pairwise_corr
    m = np.array([[1.0]])
    assert _mean_pairwise_corr(m) == pytest.approx(0.0)


# ──────────────────────────────────────────────────────────────
# Gate inactive below CORR_MIN_POSITIONS
# ──────────────────────────────────────────────────────────────

def test_gate_inactive_with_zero_positions():
    from cross_asset_risk import check_correlation_gate
    portfolio = _make_portfolio()
    result = check_correlation_gate("TCS", portfolio)
    assert not result["blocked"]
    assert not result["warned"]


def test_gate_inactive_with_two_positions():
    from cross_asset_risk import check_correlation_gate
    portfolio = _make_portfolio({
        "TCS":  {"qty": 5, "avg_price": 3500.0},
        "INFY": {"qty": 10, "avg_price": 1500.0},
    })
    result = check_correlation_gate("HDFCBANK", portfolio)
    assert not result["blocked"]


def test_gate_active_with_three_positions(monkeypatch):
    from cross_asset_risk import check_correlation_gate
    portfolio = _make_portfolio({
        "TCS":      {"qty": 5,  "avg_price": 3500.0},
        "INFY":     {"qty": 10, "avg_price": 1500.0},
        "HDFCBANK": {"qty": 3,  "avg_price": 1700.0},
    })

    # Stub out returns to avoid live data fetch
    def _mock_corr(symbols):
        n = len(symbols)
        m = np.full((n, n), 0.30)
        np.fill_diagonal(m, 1.0)
        return m

    monkeypatch.setattr("cross_asset_risk._portfolio_correlation_matrix", _mock_corr)
    result = check_correlation_gate("WIPRO", portfolio)
    # Low correlation — should not block
    assert not result["blocked"]
    assert result["corr_after"] == pytest.approx(0.30, abs=0.05)


# ──────────────────────────────────────────────────────────────
# Blocking and warning behaviour
# ──────────────────────────────────────────────────────────────

def test_gate_blocks_above_max_threshold(monkeypatch):
    from cross_asset_risk import check_correlation_gate
    import config

    portfolio = _make_portfolio({
        "TCS":   {"qty": 5,  "avg_price": 3500.0},
        "INFY":  {"qty": 10, "avg_price": 1500.0},
        "WIPRO": {"qty": 8,  "avg_price": 500.0},
    })

    def _high_corr(symbols):
        n = len(symbols)
        m = np.full((n, n), config.CORR_GATE_MAX + 0.05)
        np.fill_diagonal(m, 1.0)
        return m

    monkeypatch.setattr("cross_asset_risk._portfolio_correlation_matrix", _high_corr)
    result = check_correlation_gate("HCLTECH", portfolio)
    assert result["blocked"]
    assert result["corr_after"] > config.CORR_GATE_MAX


def test_gate_warns_between_thresholds(monkeypatch):
    from cross_asset_risk import check_correlation_gate
    import config

    portfolio = _make_portfolio({
        "TCS":  {"qty": 5,  "avg_price": 3500.0},
        "INFY": {"qty": 10, "avg_price": 1500.0},
        "SBIN": {"qty": 8,  "avg_price": 600.0},
    })

    warn_level = (config.CORR_GATE_WARN + config.CORR_GATE_MAX) / 2

    def _mid_corr(symbols):
        n = len(symbols)
        m = np.full((n, n), warn_level)
        np.fill_diagonal(m, 1.0)
        return m

    monkeypatch.setattr("cross_asset_risk._portfolio_correlation_matrix", _mid_corr)
    result = check_correlation_gate("AXISBANK", portfolio)
    assert not result["blocked"]
    assert result["warned"]


def test_gate_allows_low_correlation(monkeypatch):
    from cross_asset_risk import check_correlation_gate

    portfolio = _make_portfolio({
        "TCS":      {"qty": 5,  "avg_price": 3500.0},
        "COALINDIA":{"qty": 10, "avg_price": 400.0},
        "SUNPHARMA":{"qty": 8,  "avg_price": 1200.0},
    })

    def _low_corr(symbols):
        n = len(symbols)
        m = np.full((n, n), 0.20)
        np.fill_diagonal(m, 1.0)
        return m

    monkeypatch.setattr("cross_asset_risk._portfolio_correlation_matrix", _low_corr)
    result = check_correlation_gate("DRREDDY", portfolio)
    assert not result["blocked"]
    assert not result["warned"]


# ──────────────────────────────────────────────────────────────
# Already-held symbol skipped
# ──────────────────────────────────────────────────────────────

def test_already_held_symbol_skipped():
    from cross_asset_risk import check_correlation_gate
    portfolio = _make_portfolio({
        "TCS":      {"qty": 5, "avg_price": 3500.0},
        "INFY":     {"qty": 10, "avg_price": 1500.0},
        "HDFCBANK": {"qty": 3,  "avg_price": 1700.0},
    })
    result = check_correlation_gate("TCS", portfolio)
    assert not result["blocked"]
    assert "already" in result["reason"].lower()


# ──────────────────────────────────────────────────────────────
# Sector concentration check
# ──────────────────────────────────────────────────────────────

def test_sector_concentration_below_max():
    from cross_asset_risk import check_sector_concentration
    import config

    # Patch SECTOR_MAP so we control sectors
    original_map = getattr(config, "SECTOR_MAP", {})
    config.SECTOR_MAP = {
        "TCS": "IT", "INFY": "IT", "WIPRO": "IT",
        "HCLTECH": "IT",
    }
    try:
        portfolio = _make_portfolio({
            "TCS":  {"qty": 2, "avg_price": 3500.0},   # ₹7k
            "INFY": {"qty": 2, "avg_price": 1500.0},   # ₹3k  → IT = 50% of portfolio
        })
        result = check_sector_concentration("WIPRO", portfolio)
        assert "IT" in result["sector"]
        assert "sector_pct" in result
    finally:
        config.SECTOR_MAP = original_map


def test_sector_concentration_concentrated_flag():
    from cross_asset_risk import check_sector_concentration
    import config

    original_map = getattr(config, "SECTOR_MAP", {})
    config.SECTOR_MAP = {"TCS": "IT", "INFY": "IT", "HCLTECH": "IT", "WIPRO": "IT"}
    original_max = getattr(config, "SECTOR_MAX_CONCENTRATION_PCT", 35.0)
    config.SECTOR_MAX_CONCENTRATION_PCT = 30.0   # tight cap for this test

    try:
        portfolio = _make_portfolio({
            "TCS":  {"qty": 10, "avg_price": 3500.0},   # ₹35k IT
            "INFY": {"qty": 10, "avg_price": 1500.0},   # ₹15k IT → IT = 100% (tiny portfolio)
        })
        result = check_sector_concentration("HCLTECH", portfolio)
        # 100% in IT > 30% cap → concentrated
        assert result["concentrated"]
    finally:
        config.SECTOR_MAP = original_map
        config.SECTOR_MAX_CONCENTRATION_PCT = original_max


# ──────────────────────────────────────────────────────────────
# Correlation delta reported correctly
# ──────────────────────────────────────────────────────────────

def test_correlation_delta_positive_when_adding_correlated_stock(monkeypatch):
    """Adding a correlated stock must increase portfolio avg correlation."""
    from cross_asset_risk import check_correlation_gate

    portfolio = _make_portfolio({
        "TCS":      {"qty": 5,  "avg_price": 3500.0},
        "INFY":     {"qty": 10, "avg_price": 1500.0},
        "HDFCBANK": {"qty": 3,  "avg_price": 1700.0},
    })

    call_count = {"n": 0}

    def _increasing_corr(symbols):
        call_count["n"] += 1
        n = len(symbols)
        # First call (existing 3): 0.30; second call (4 with new): 0.50
        level = 0.30 if n == 3 else 0.50
        m = np.full((n, n), level)
        np.fill_diagonal(m, 1.0)
        return m

    monkeypatch.setattr("cross_asset_risk._portfolio_correlation_matrix", _increasing_corr)
    result = check_correlation_gate("WIPRO", portfolio)
    assert result["correlation_delta"] > 0


# ──────────────────────────────────────────────────────────────
# print_correlation_report — smoke test
# ──────────────────────────────────────────────────────────────

def test_print_correlation_report_does_not_raise(monkeypatch, capsys):
    from cross_asset_risk import print_correlation_report

    portfolio = _make_portfolio({
        "TCS":      {"qty": 5,  "avg_price": 3500.0},
        "INFY":     {"qty": 10, "avg_price": 1500.0},
        "HDFCBANK": {"qty": 3,  "avg_price": 1700.0},
    })

    def _mock_corr(symbols):
        n = len(symbols)
        m = np.full((n, n), 0.35)
        np.fill_diagonal(m, 1.0)
        return m

    monkeypatch.setattr("cross_asset_risk._portfolio_correlation_matrix", _mock_corr)
    report = print_correlation_report(portfolio)
    out = capsys.readouterr().out

    assert "mean_pairwise" in report
    assert report["mean_pairwise"] == pytest.approx(0.35, abs=0.01)
    assert len(out) > 0   # something was printed
