"""
tests/test_kelly_sizer.py — NIFTY EDGE v19
Comprehensive tests for kelly_sizer.py (new in v19).

Run: pytest tests/test_kelly_sizer.py -v
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────

def _make_analysis(**kwargs):
    from arbiter import AnalysisResult
    defaults = dict(
        symbol="TCS", ltp=3500.0, change_pct=2.5,
        quant_signal="BUY", quant_score=3.0, quant_confidence=0.7,
        quant_reason="test", regime="bull",
        hmm_available=False, hmm_probs={},
        ai_decision="BUY", ai_confidence=0.72,
        ai_confidence_raw=0.72, ai_risk="LOW",
        ai_votes=["BUY", "BUY"], ai_plain="test", ai_reason="test",
        held=False, entry_price=None, suggested_qty=10,
        sector="IT", candle_closed=True, ws_age_sec=0.5,
        features=[0.0], ic_score=0.6,
    )
    defaults.update(kwargs)
    return AnalysisResult(**defaults)


def _make_portfolio(cash=500_000, positions=None):
    from portfolio import Portfolio
    p = Portfolio.__new__(Portfolio)
    p.cash = cash
    p.positions = positions or {}
    p.trades = []
    return p


# ──────────────────────────────────────────────────────────────
# Core Kelly math
# ──────────────────────────────────────────────────────────────

def test_kelly_positive_expected_return_gives_positive_fraction():
    from kelly_sizer import kelly_position_size
    ar = _make_analysis()
    ar.ml_pred_return = 0.012   # +1.2% expected
    ar.ai_confidence  = 0.75
    portfolio = _make_portfolio()

    result = kelly_position_size("TCS", ar, portfolio, regime="bull")
    assert result["recommended_pct"] > 0
    assert result["kelly_raw"] > 0


def test_kelly_negative_expected_return_gives_min_size():
    from kelly_sizer import kelly_position_size, MIN_KELLY_PCT
    ar = _make_analysis()
    ar.ml_pred_return = -0.01
    ar.quant_score    = -2.0
    portfolio = _make_portfolio()

    result = kelly_position_size("TCS", ar, portfolio, regime="bull")
    assert result["recommended_pct"] == pytest.approx(MIN_KELLY_PCT, rel=0.05)


def test_kelly_zero_expected_return_gives_min_size():
    from kelly_sizer import kelly_position_size, MIN_KELLY_PCT
    ar = _make_analysis()
    ar.ml_pred_return = 0.0
    ar.quant_score    = 0.0
    portfolio = _make_portfolio()

    result = kelly_position_size("TCS", ar, portfolio, regime="bull")
    assert result["recommended_pct"] == pytest.approx(MIN_KELLY_PCT, rel=0.05)


def test_kelly_fraction_applied():
    """quarter-Kelly must be less than raw Kelly."""
    from kelly_sizer import kelly_position_size
    ar = _make_analysis()
    ar.ml_pred_return = 0.015
    ar.ai_confidence  = 0.80
    portfolio = _make_portfolio()

    result = kelly_position_size("TCS", ar, portfolio, regime="bull")
    assert result["kelly_fractional"] < result["kelly_raw"]
    assert result["kelly_fractional"] == pytest.approx(
        result["kelly_raw"] * 0.25, rel=0.01
    )


# ──────────────────────────────────────────────────────────────
# Regime conditioning
# ──────────────────────────────────────────────────────────────

def test_bear_regime_lower_than_bull():
    from kelly_sizer import kelly_position_size
    ar = _make_analysis()
    ar.ml_pred_return = 0.015
    ar.ai_confidence  = 0.75
    portfolio = _make_portfolio()

    bull = kelly_position_size("TCS", ar, portfolio, regime="bull")["recommended_pct"]
    bear = kelly_position_size("TCS", ar, portfolio, regime="bear")["recommended_pct"]
    assert bear < bull


def test_range_regime_between_bull_and_bear():
    from kelly_sizer import kelly_position_size
    ar = _make_analysis()
    ar.ml_pred_return = 0.015
    ar.ai_confidence  = 0.75
    portfolio = _make_portfolio()

    bull  = kelly_position_size("TCS", ar, portfolio, regime="bull")["recommended_pct"]
    range_ = kelly_position_size("TCS", ar, portfolio, regime="range")["recommended_pct"]
    bear  = kelly_position_size("TCS", ar, portfolio, regime="bear")["recommended_pct"]
    assert bear <= range_ <= bull


def test_hmm_soft_probs_blend_regime():
    """HMM state_probs blend should produce intermediate size."""
    from kelly_sizer import kelly_position_size, REGIME_MULTIPLIERS
    ar = _make_analysis()
    ar.ml_pred_return = 0.015
    ar.ai_confidence  = 0.75
    portfolio = _make_portfolio()

    # Ambiguous market: 50% bull, 50% bear
    hmm = {"state_probs": {"bull": 0.5, "range": 0.0, "bear": 0.5}}
    result = kelly_position_size("TCS", ar, portfolio, regime="bull", hmm_result=hmm)

    # regime_mult should be blended, not pure bull
    expected_mult = 0.5 * REGIME_MULTIPLIERS["bull"] + 0.5 * REGIME_MULTIPLIERS["bear"]
    assert result["regime_mult"] == pytest.approx(expected_mult, rel=0.05)


# ──────────────────────────────────────────────────────────────
# Hard cap enforcement
# ──────────────────────────────────────────────────────────────

def test_hard_cap_never_exceeded():
    from kelly_sizer import kelly_position_size, MAX_KELLY_PCT
    ar = _make_analysis()
    ar.ml_pred_return = 0.20   # absurdly high to force cap
    ar.ai_confidence  = 1.0
    portfolio = _make_portfolio(cash=1_000_000)

    result = kelly_position_size("TCS", ar, portfolio, regime="bull")
    assert result["recommended_pct"] <= MAX_KELLY_PCT + 1e-6


def test_custom_max_pct_respected():
    from kelly_sizer import kelly_position_size
    ar = _make_analysis()
    ar.ml_pred_return = 0.10
    ar.ai_confidence  = 1.0
    portfolio = _make_portfolio()

    result = kelly_position_size("TCS", ar, portfolio, regime="bull", max_pct=0.05)
    assert result["recommended_pct"] <= 0.05 + 1e-6


def test_min_pct_floor_enforced():
    from kelly_sizer import kelly_position_size
    ar = _make_analysis()
    ar.ml_pred_return = 0.0
    ar.quant_score    = 0.0
    portfolio = _make_portfolio()

    result = kelly_position_size("TCS", ar, portfolio, regime="bear", min_pct=0.02)
    assert result["recommended_pct"] >= 0.02 - 1e-6


# ──────────────────────────────────────────────────────────────
# Macro overlay conditioning
# ──────────────────────────────────────────────────────────────

def test_macro_panic_mode_reduces_size():
    from kelly_sizer import kelly_position_size
    ar = _make_analysis()
    ar.ml_pred_return = 0.015
    ar.ai_confidence  = 0.75
    portfolio = _make_portfolio()

    normal_macro = {"position_size_multiplier": 1.0}
    panic_macro  = {"position_size_multiplier": 0.30}   # PANIC mode

    normal = kelly_position_size("TCS", ar, portfolio, regime="bull", macro_overlay=normal_macro)
    panic  = kelly_position_size("TCS", ar, portfolio, regime="bull", macro_overlay=panic_macro)
    assert panic["recommended_pct"] < normal["recommended_pct"]


def test_macro_bull_slightly_boosts_size():
    from kelly_sizer import kelly_position_size
    ar = _make_analysis()
    ar.ml_pred_return = 0.015
    ar.ai_confidence  = 0.75
    portfolio = _make_portfolio()

    neutral = kelly_position_size("TCS", ar, portfolio, regime="bull",
                                  macro_overlay={"position_size_multiplier": 1.0})
    bullish = kelly_position_size("TCS", ar, portfolio, regime="bull",
                                  macro_overlay={"position_size_multiplier": 1.10})
    assert bullish["recommended_pct"] >= neutral["recommended_pct"]


# ──────────────────────────────────────────────────────────────
# CVaR cap
# ──────────────────────────────────────────────────────────────

def test_cvar_cap_fires_on_large_existing_positions():
    """CVaR cap should reduce size when portfolio already has big positions."""
    from kelly_sizer import kelly_position_size
    ar = _make_analysis()
    ar.ml_pred_return = 0.015
    ar.ai_confidence  = 0.75

    # Small portfolio NAV with large existing position = high CVaR utilisation
    small_portfolio = _make_portfolio(
        cash=20_000,
        positions={"INFY": {"avg_price": 1500.0, "qty": 50}},  # ₹75k in one stock
    )
    big_portfolio = _make_portfolio(cash=1_000_000)

    small_result = kelly_position_size("TCS", ar, small_portfolio, regime="bull")
    big_result   = kelly_position_size("TCS", ar, big_portfolio, regime="bull")

    # Small portfolio should have lower or equal allocation
    assert small_result["recommended_pct"] <= big_result["recommended_pct"] + 0.01


# ──────────────────────────────────────────────────────────────
# Confidence scaling
# ──────────────────────────────────────────────────────────────

def test_high_confidence_larger_than_low_confidence():
    from kelly_sizer import kelly_position_size
    ar_high = _make_analysis()
    ar_high.ml_pred_return = 0.015
    ar_high.ai_confidence  = 0.90

    ar_low = _make_analysis()
    ar_low.ml_pred_return = 0.015
    ar_low.ai_confidence  = 0.55

    portfolio = _make_portfolio()

    high = kelly_position_size("TCS", ar_high, portfolio, regime="bull")
    low  = kelly_position_size("TCS", ar_low,  portfolio, regime="bull")
    assert high["recommended_pct"] >= low["recommended_pct"]


# ──────────────────────────────────────────────────────────────
# Fallback safety — never raises
# ──────────────────────────────────────────────────────────────

def test_kelly_never_raises_on_none_portfolio():
    from kelly_sizer import kelly_position_size
    import config
    ar = _make_analysis()
    ar.ml_pred_return = 0.015

    # Should not raise — fallback to MAX_POSITION_PCT
    result = kelly_position_size("TCS", ar, None, regime="bull")
    expected = getattr(config, "MAX_POSITION_PCT", 10) / 100.0
    assert result["recommended_pct"] == pytest.approx(expected, rel=0.01)


def test_kelly_never_raises_on_zero_ltp():
    from kelly_sizer import kelly_position_size
    ar = _make_analysis(ltp=0.0)
    ar.ml_pred_return = 0.015
    portfolio = _make_portfolio()

    result = kelly_position_size("TCS", ar, portfolio, regime="bull")
    assert isinstance(result, dict)
    assert "recommended_pct" in result


def test_kelly_reason_string_always_present():
    from kelly_sizer import kelly_position_size
    ar = _make_analysis()
    ar.ml_pred_return = 0.015
    ar.ai_confidence  = 0.72
    portfolio = _make_portfolio()

    result = kelly_position_size("TCS", ar, portfolio, regime="bull")
    assert isinstance(result["reason"], str)
    assert len(result["reason"]) > 0


# ──────────────────────────────────────────────────────────────
# print_kelly_report — smoke test
# ──────────────────────────────────────────────────────────────

def test_print_kelly_report_does_not_raise(capsys):
    from kelly_sizer import kelly_position_size, print_kelly_report
    ar = _make_analysis()
    ar.ml_pred_return = 0.015
    ar.ai_confidence  = 0.75
    portfolio = _make_portfolio()

    result = kelly_position_size("TCS", ar, portfolio, regime="bull")
    print_kelly_report(result, symbol="TCS")   # must not raise
    out = capsys.readouterr().out
    assert "TCS" in out or "Kelly" in out
