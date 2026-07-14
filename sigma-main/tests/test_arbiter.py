"""
tests/test_arbiter.py — NIFTY EDGE v19
Gate logic, Kelly sizing, correlation gate, cooldown, sector cap.

Changes vs v18:
  • Removed: _ARBITER_STATE_FILE / _load_arbiter_state / _save_arbiter_state
    (state persistence moved to thread_safe_state.py — tested separately)
  • Updated: signal_scores stored via portfolio.set_signal_scores (renamed)
  • Added: G13 Kelly sizing tests
  • Added: G14 correlation gate tests

Run: pytest tests/test_arbiter.py -v
"""

import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


# ──────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────

def _make_analysis(**kwargs):
    from arbiter import AnalysisResult
    defaults = dict(
        symbol="TCS",
        ltp=3500.0,
        change_pct=2.5,
        quant_signal="BUY",
        quant_score=3.0,
        quant_confidence=0.7,
        quant_reason="test",
        regime="bull",
        hmm_available=False,
        hmm_probs={},
        ai_decision="BUY",
        ai_confidence=0.72,
        ai_confidence_raw=0.72,
        ai_risk="LOW",
        ai_votes=["BUY", "BUY"],
        ai_plain="test plain",
        ai_reason="test reason",
        held=False,
        entry_price=None,
        suggested_qty=10,
        sector="IT",
        candle_closed=True,
        ws_age_sec=0.5,
        features=[0.0],
        ic_score=0.6,
    )
    defaults.update(kwargs)
    return AnalysisResult(**defaults)


def _make_portfolio(cash=100_000):
    from portfolio import Portfolio
    p = Portfolio.__new__(Portfolio)
    p.cash = cash
    p.positions = {}
    p.trades = []
    return p


# ──────────────────────────────────────────────────────────────
# G1 — Kill switch blocks all trades
# ──────────────────────────────────────────────────────────────

def test_g1_kill_switch_blocks_buy():
    from arbiter import execute
    ar = _make_analysis()
    portfolio = _make_portfolio()
    with patch("risk_engine.is_kill_switch_active", return_value=True):
        d = execute(ar, portfolio, {"TCS": 3500.0})
    assert d.action == "SKIP"
    assert d.gate_failed == "G1_KILL_SWITCH"


# ──────────────────────────────────────────────────────────────
# G4 — Candle not closed blocks BUY
# ──────────────────────────────────────────────────────────────

def test_g4_open_candle_blocks_buy():
    from arbiter import execute
    ar = _make_analysis(candle_closed=False)
    portfolio = _make_portfolio()
    with patch("risk_engine.is_kill_switch_active", return_value=False):
        d = execute(ar, portfolio, {"TCS": 3500.0})
    assert d.action == "SKIP"
    assert d.gate_failed == "G4_CANDLE_OPEN"


# ──────────────────────────────────────────────────────────────
# G5 — Disagreeing signals block trade
# ──────────────────────────────────────────────────────────────

def test_g5_signal_disagree_skips():
    from arbiter import execute
    ar = _make_analysis(quant_signal="SELL", ai_decision="BUY")
    portfolio = _make_portfolio()
    with patch("risk_engine.is_kill_switch_active", return_value=False):
        d = execute(ar, portfolio, {"TCS": 3500.0})
    assert d.action == "SKIP"
    assert d.gate_failed == "G5_SIGNAL_DISAGREE"


# ──────────────────────────────────────────────────────────────
# G6 — Bear regime suppresses BUY
# ──────────────────────────────────────────────────────────────

def test_g6_bear_regime_suppresses_buy():
    from arbiter import execute
    ar = _make_analysis(regime="bear")
    portfolio = _make_portfolio()
    with patch("risk_engine.is_kill_switch_active", return_value=False):
        d = execute(ar, portfolio, {"TCS": 3500.0})
    assert d.action == "SKIP"
    assert d.gate_failed == "G6_BEAR_REGIME"


# ──────────────────────────────────────────────────────────────
# G7 — Low confidence blocks trade
# ──────────────────────────────────────────────────────────────

def test_g7_low_confidence_skips():
    from arbiter import execute
    import config
    ar = _make_analysis(ai_confidence=config.MIN_CONFIDENCE - 0.01)
    portfolio = _make_portfolio()
    with patch("risk_engine.is_kill_switch_active", return_value=False):
        d = execute(ar, portfolio, {"TCS": 3500.0})
    assert d.action == "SKIP"
    assert d.gate_failed == "G7_LOW_CONFIDENCE"


# ──────────────────────────────────────────────────────────────
# G8 — Loss cooldown: 3 losses → 60-min block
# ──────────────────────────────────────────────────────────────

def test_g8_loss_cooldown_after_three_losses():
    from arbiter import _loss_tracker, execute
    _loss_tracker._losses = []
    _loss_tracker._cooldown_until = 0.0
    _loss_tracker._session_date = ""

    _loss_tracker.record_loss()
    _loss_tracker.record_loss()
    _loss_tracker.record_loss()

    assert _loss_tracker.in_cooldown()

    ar = _make_analysis()
    portfolio = _make_portfolio()
    with patch("risk_engine.is_kill_switch_active", return_value=False):
        d = execute(ar, portfolio, {"TCS": 3500.0})
    assert d.action == "SKIP"
    assert d.gate_failed == "G8_COOLDOWN"

    # cleanup
    _loss_tracker._losses = []
    _loss_tracker._cooldown_until = 0.0


def test_g8_win_does_not_trigger_cooldown():
    from arbiter import _loss_tracker
    _loss_tracker._losses = []
    _loss_tracker._cooldown_until = 0.0
    _loss_tracker._session_date = ""

    _loss_tracker.record_loss()
    _loss_tracker.record_loss()
    _loss_tracker.record_win()   # win resets loss streak
    _loss_tracker.record_loss()  # only 1 loss after win

    assert not _loss_tracker.in_cooldown()
    _loss_tracker._losses = []
    _loss_tracker._cooldown_until = 0.0


# ──────────────────────────────────────────────────────────────
# G10 — VaR breach blocks BUY
# ──────────────────────────────────────────────────────────────

def test_g10_var_breach_blocks_buy():
    from arbiter import execute
    ar = _make_analysis()
    portfolio = _make_portfolio()
    with patch("risk_engine.is_kill_switch_active", return_value=False):
        d = execute(ar, portfolio, {"TCS": 3500.0}, var_breach=True)
    assert d.action == "SKIP"
    assert d.gate_failed == "G10_VAR_BREACH"


# ──────────────────────────────────────────────────────────────
# G11 — Sector cap blocks BUY
# ──────────────────────────────────────────────────────────────

def test_g11_sector_cap_blocks_buy():
    from arbiter import execute
    import config
    ar = _make_analysis(sector="IT")
    portfolio = _make_portfolio()
    sector_counts = {"IT": config.MAX_POSITIONS_PER_SECTOR}
    with patch("risk_engine.is_kill_switch_active", return_value=False):
        d = execute(ar, portfolio, {"TCS": 3500.0}, sector_counts=sector_counts)
    assert d.action == "SKIP"
    assert d.gate_failed == "G11_SECTOR_CAP"


# ──────────────────────────────────────────────────────────────
# G13 — Kelly sizing (v19)
# ──────────────────────────────────────────────────────────────

def test_kelly_returns_positive_fraction_for_good_signal():
    from kelly_sizer import kelly_position_size
    from arbiter import AnalysisResult

    ar = _make_analysis()
    # Give analysis ML attributes Kelly uses
    ar.ml_pred_return = 0.015
    ar.ai_confidence = 0.75
    portfolio = _make_portfolio(cash=500_000)

    result = kelly_position_size(
        symbol="TCS",
        analysis=ar,
        portfolio=portfolio,
        regime="bull",
    )
    assert result["recommended_pct"] > 0
    assert result["recommended_pct"] <= 0.15     # hard cap from config
    assert result["kelly_raw"] > 0


def test_kelly_respects_hard_cap():
    from kelly_sizer import kelly_position_size, MAX_KELLY_PCT

    ar = _make_analysis()
    ar.ml_pred_return = 0.10   # unrealistically high — would push Kelly sky-high
    ar.ai_confidence = 1.0
    portfolio = _make_portfolio(cash=1_000_000)

    result = kelly_position_size(
        symbol="TCS",
        analysis=ar,
        portfolio=portfolio,
        regime="bull",
    )
    assert result["recommended_pct"] <= MAX_KELLY_PCT


def test_kelly_bear_regime_lower_than_bull():
    from kelly_sizer import kelly_position_size

    ar = _make_analysis()
    ar.ml_pred_return = 0.015
    ar.ai_confidence = 0.75
    portfolio = _make_portfolio(cash=500_000)

    bull_result = kelly_position_size("TCS", ar, portfolio, regime="bull")
    bear_result = kelly_position_size("TCS", ar, portfolio, regime="bear")
    assert bear_result["recommended_pct"] < bull_result["recommended_pct"]


def test_kelly_zero_or_negative_mu_returns_min():
    from kelly_sizer import kelly_position_size, MIN_KELLY_PCT

    ar = _make_analysis()
    ar.ml_pred_return = -0.005   # negative expected return
    ar.quant_score = -1.0
    portfolio = _make_portfolio(cash=500_000)

    result = kelly_position_size("TCS", ar, portfolio, regime="bull")
    assert result["recommended_pct"] == pytest.approx(MIN_KELLY_PCT, rel=1e-2)


def test_kelly_fallback_on_exception():
    """Kelly must never raise — always falls back to MAX_POSITION_PCT."""
    from kelly_sizer import kelly_position_size
    import config

    ar = _make_analysis()
    # Pass a broken portfolio that will trigger an exception inside Kelly
    result = kelly_position_size(
        symbol="TCS",
        analysis=ar,
        portfolio=None,   # deliberately invalid
        regime="bull",
    )
    expected = getattr(config, "MAX_POSITION_PCT", 10) / 100.0
    assert result["recommended_pct"] == pytest.approx(expected, rel=0.01)


# ──────────────────────────────────────────────────────────────
# G14 — Correlation gate (v19)
# ──────────────────────────────────────────────────────────────

def test_g14_gate_inactive_below_min_positions():
    """Gate should be inactive when portfolio has < CORR_MIN_POSITIONS."""
    from cross_asset_risk import check_correlation_gate
    import config

    portfolio = _make_portfolio()
    # Add 2 positions (below CORR_MIN_POSITIONS=3)
    portfolio.positions = {
        "TCS":  {"qty": 5, "avg_price": 3500.0},
        "INFY": {"qty": 10, "avg_price": 1500.0},
    }
    result = check_correlation_gate("HDFCBANK", portfolio)
    assert not result["blocked"]
    assert "inactive" in result["reason"].lower() or "only" in result["reason"].lower()


def test_g14_does_not_block_already_held():
    """Gate skips symbols already in portfolio."""
    from cross_asset_risk import check_correlation_gate

    portfolio = _make_portfolio()
    portfolio.positions = {
        "TCS":      {"qty": 5,  "avg_price": 3500.0},
        "INFY":     {"qty": 10, "avg_price": 1500.0},
        "HDFCBANK": {"qty": 3,  "avg_price": 1700.0},
    }
    result = check_correlation_gate("HDFCBANK", portfolio)
    assert not result["blocked"]


def test_g14_blocked_when_correlation_exceeds_max(monkeypatch):
    """Simulate high correlation to verify blocking behaviour."""
    from cross_asset_risk import check_correlation_gate
    import config

    portfolio = _make_portfolio()
    portfolio.positions = {
        "TCS":      {"qty": 5,  "avg_price": 3500.0},
        "INFY":     {"qty": 10, "avg_price": 1500.0},
        "WIPRO":    {"qty": 8,  "avg_price": 500.0},
    }

    # Mock the correlation matrix to return a value above the gate threshold
    def _high_corr(symbols):
        import numpy as np
        n = len(symbols)
        m = np.full((n, n), 0.80)
        np.fill_diagonal(m, 1.0)
        return m

    monkeypatch.setattr(
        "cross_asset_risk._portfolio_correlation_matrix", _high_corr
    )
    result = check_correlation_gate("HCLTECH", portfolio)
    assert result["blocked"]
    assert "G14" not in result["reason"] or result["corr_after"] > config.CORR_GATE_MAX


def test_g14_warns_but_allows_between_thresholds(monkeypatch):
    """Correlation between WARN and MAX should warn, not block."""
    from cross_asset_risk import check_correlation_gate
    import config

    portfolio = _make_portfolio()
    portfolio.positions = {
        "TCS":  {"qty": 5,  "avg_price": 3500.0},
        "INFY": {"qty": 10, "avg_price": 1500.0},
        "SBIN": {"qty": 8,  "avg_price": 600.0},
    }

    warn_level = (config.CORR_GATE_WARN + config.CORR_GATE_MAX) / 2

    def _mid_corr(symbols):
        import numpy as np
        n = len(symbols)
        m = np.full((n, n), warn_level)
        np.fill_diagonal(m, 1.0)
        return m

    monkeypatch.setattr(
        "cross_asset_risk._portfolio_correlation_matrix", _mid_corr
    )
    result = check_correlation_gate("AXISBANK", portfolio)
    assert not result["blocked"]
    assert result["warned"]


# ──────────────────────────────────────────────────────────────
# State persistence — moved to thread_safe_state (v19)
# ──────────────────────────────────────────────────────────────

def test_partial_exit_registered(tmp_path):
    from arbiter import register_partial_exit, safe_pending_exits
    safe_pending_exits.clear()
    register_partial_exit("INFY", 20, 1500.0)
    assert "INFY" in safe_pending_exits
    assert safe_pending_exits["INFY"].target_price == pytest.approx(1545.0, rel=1e-3)
    safe_pending_exits.clear()


def test_trailing_stop_registered():
    from arbiter import register_trailing_stop, safe_trailing_stops
    safe_trailing_stops.clear()
    register_trailing_stop("WIPRO", 50, 400.0, trail_pct=1.5)
    assert "WIPRO" in safe_trailing_stops
    expected_stop = round(400.0 * (1 - 1.5 / 100), 2)
    assert safe_trailing_stops["WIPRO"].current_stop == pytest.approx(expected_stop)
    safe_trailing_stops.clear()


def test_state_persists_via_thread_safe_state(tmp_path):
    """v19: persistence is in thread_safe_state.save/load_arbiter_state."""
    from arbiter import register_partial_exit, register_trailing_stop, safe_pending_exits, safe_trailing_stops
    from thread_safe_state import save_arbiter_state, load_arbiter_state

    orig = os.getcwd()
    os.chdir(tmp_path)
    try:
        safe_pending_exits.clear()
        safe_trailing_stops.clear()

        register_partial_exit("RELIANCE", 10, 2800.0)
        register_trailing_stop("RELIANCE", 10, 2800.0, trail_pct=1.5)

        save_arbiter_state()

        safe_pending_exits.clear()
        safe_trailing_stops.clear()
        assert "RELIANCE" not in safe_pending_exits

        load_arbiter_state()
        assert "RELIANCE" in safe_pending_exits
        assert "RELIANCE" in safe_trailing_stops
    finally:
        os.chdir(orig)
        safe_pending_exits.clear()
        safe_trailing_stops.clear()


def test_clear_all_pending_orders_wipes_both_dicts():
    from arbiter import (
        register_partial_exit, register_trailing_stop,
        clear_all_pending_orders, safe_pending_exits, safe_trailing_stops,
    )
    register_partial_exit("HDFCBANK", 10, 1600.0)
    register_trailing_stop("HDFCBANK", 10, 1600.0)
    clear_all_pending_orders()
    assert len(safe_pending_exits) == 0
    assert len(safe_trailing_stops) == 0


# ──────────────────────────────────────────────────────────────
# SELL on non-held symbol returns SKIP NOT_HELD
# ──────────────────────────────────────────────────────────────

def test_sell_not_held_returns_skip():
    from arbiter import execute
    ar = _make_analysis(quant_signal="SELL", ai_decision="SELL", held=False)
    portfolio = _make_portfolio()
    with patch("risk_engine.is_kill_switch_active", return_value=False):
        d = execute(ar, portfolio, {"TCS": 3500.0})
    assert d.action == "SKIP"
    assert d.gate_failed == "NOT_HELD"
