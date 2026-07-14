"""
tests/test_portfolio.py — NIFTY EDGE v19
Buy/sell mechanics, P&L, charges, state persistence, signal scores.

Changes vs v18:
  • update_position_signal_scores() renamed to set_signal_scores()

Run: pytest tests/test_portfolio.py -v
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────

def _fresh_portfolio(tmp_path, cash=500_000):
    """Return a Portfolio rooted in tmp_path so file I/O is isolated."""
    orig = os.getcwd()
    os.chdir(tmp_path)
    from portfolio import Portfolio
    p = Portfolio()
    p.cash = cash
    p._save()
    return p, orig


# ──────────────────────────────────────────────────────────────
# BUY mechanics
# ──────────────────────────────────────────────────────────────

def test_buy_reduces_cash_and_opens_position(tmp_path):
    p, orig = _fresh_portfolio(tmp_path)
    try:
        result = p.buy("TCS", 3500.0, signal_source="test")
        assert result["ok"]
        assert "TCS" in p.positions
        assert p.cash < 500_000
        trade = result["trade"]
        assert trade["qty"] > 0
        assert trade["price"] > 0
    finally:
        os.chdir(orig)


def test_buy_insufficient_cash_fails(tmp_path):
    p, orig = _fresh_portfolio(tmp_path, cash=100)
    try:
        result = p.buy("RELIANCE", 2500.0, signal_source="test")
        assert not result["ok"]
        assert "cash" in result["reason"].lower() or "insufficient" in result["reason"].lower()
    finally:
        os.chdir(orig)


def test_buy_duplicate_symbol_fails(tmp_path):
    p, orig = _fresh_portfolio(tmp_path)
    try:
        p.buy("TCS", 3500.0, signal_source="test")
        result = p.buy("TCS", 3500.0, signal_source="test")
        assert not result["ok"]
    finally:
        os.chdir(orig)


# ──────────────────────────────────────────────────────────────
# SELL mechanics
# ──────────────────────────────────────────────────────────────

def test_sell_closes_position_and_records_pnl(tmp_path):
    p, orig = _fresh_portfolio(tmp_path)
    try:
        p.buy("TCS", 3500.0, signal_source="test")
        cash_after_buy = p.cash
        result = p.sell("TCS", 3600.0, signal_source="test")
        assert result["ok"]
        assert "TCS" not in p.positions
        assert p.cash > cash_after_buy
        trade = result["trade"]
        assert trade["gross_pnl"] > 0
        assert trade["net_pnl"] is not None
    finally:
        os.chdir(orig)


def test_sell_at_loss_records_negative_pnl(tmp_path):
    p, orig = _fresh_portfolio(tmp_path)
    try:
        p.buy("INFY", 1500.0, signal_source="test")
        result = p.sell("INFY", 1400.0, signal_source="test")
        assert result["ok"]
        assert result["trade"]["gross_pnl"] < 0
    finally:
        os.chdir(orig)


def test_sell_not_held_fails(tmp_path):
    p, orig = _fresh_portfolio(tmp_path)
    try:
        result = p.sell("WIPRO", 400.0, signal_source="test")
        assert not result["ok"]
    finally:
        os.chdir(orig)


# ──────────────────────────────────────────────────────────────
# Charges — net_pnl must be less than gross_pnl on winning trade
# ──────────────────────────────────────────────────────────────

def test_charges_reduce_net_pnl(tmp_path):
    p, orig = _fresh_portfolio(tmp_path)
    try:
        p.buy("HDFCBANK", 1600.0, signal_source="test")
        result = p.sell("HDFCBANK", 1700.0, signal_source="test")
        trade = result["trade"]
        assert trade["net_pnl"] < trade["gross_pnl"]
        assert trade["total_charges"] > 0
    finally:
        os.chdir(orig)


# ──────────────────────────────────────────────────────────────
# State persistence — portfolio survives reload
# ──────────────────────────────────────────────────────────────

def test_state_persists_across_reload(tmp_path):
    p, orig = _fresh_portfolio(tmp_path)
    try:
        p.buy("AXISBANK", 950.0, signal_source="test")
        cash_before = p.cash
        qty = p.positions["AXISBANK"]["qty"]

        from portfolio import Portfolio
        p2 = Portfolio()
        assert "AXISBANK" in p2.positions
        assert p2.positions["AXISBANK"]["qty"] == qty
        assert abs(p2.cash - cash_before) < 0.01
    finally:
        os.chdir(orig)


def test_atomic_write_no_corruption(tmp_path):
    p, orig = _fresh_portfolio(tmp_path)
    try:
        for price in [1000.0, 1100.0]:
            p.buy("KOTAKBANK", price, signal_source="test")
            p.sell("KOTAKBANK", price + 50, signal_source="test")
        with open("portfolio_state.json") as fh:
            state = json.load(fh)
        assert "cash" in state
        assert "positions" in state
    finally:
        os.chdir(orig)


# ──────────────────────────────────────────────────────────────
# Signal scores — v19 uses set_signal_scores (renamed from v18)
# ──────────────────────────────────────────────────────────────

def test_set_signal_scores_persists_to_position(tmp_path):
    """set_signal_scores() stores scores on the position dict and saves."""
    p, orig = _fresh_portfolio(tmp_path)
    try:
        p.buy("SBIN", 600.0, signal_source="test")
        scores = {
            "quant_score": 2.5,
            "ml_confidence": 0.71,
            "ic_score": 0.55,
            "regime": "bull",
            "hmm_probs": {},
        }
        p.set_signal_scores("SBIN", scores)
        assert p.positions["SBIN"]["signal_scores"]["quant_score"] == pytest.approx(2.5)
        assert p.positions["SBIN"]["signal_scores"]["ml_confidence"] == pytest.approx(0.71)
    finally:
        os.chdir(orig)


def test_signal_scores_carried_to_sell_trade(tmp_path):
    """Scores attached at BUY must appear in the SELL trade record."""
    p, orig = _fresh_portfolio(tmp_path)
    try:
        p.buy("SBIN", 600.0, signal_source="test")
        scores = {
            "quant_score": 2.5,
            "ml_confidence": 0.71,
            "ic_score": 0.55,
            "regime": "bull",
            "hmm_probs": {},
        }
        # v19 API — renamed from update_position_signal_scores
        p.set_signal_scores("SBIN", scores)
        result = p.sell("SBIN", 650.0, signal_source="test")
        assert result["trade"]["signal_scores"]["quant_score"] == pytest.approx(2.5)
        assert result["trade"]["signal_scores"]["ml_confidence"] == pytest.approx(0.71)
    finally:
        os.chdir(orig)


def test_set_signal_scores_on_missing_symbol_is_silent(tmp_path):
    """Calling set_signal_scores on non-held symbol must not raise."""
    p, orig = _fresh_portfolio(tmp_path)
    try:
        p.set_signal_scores("UNKNOWN", {"quant_score": 1.0})   # should not raise
    finally:
        os.chdir(orig)


# ──────────────────────────────────────────────────────────────
# Win rate and summary metrics
# ──────────────────────────────────────────────────────────────

def test_win_rate_and_summary(tmp_path):
    p, orig = _fresh_portfolio(tmp_path)
    try:
        for buy_p, sell_p in [(1000, 1100), (2000, 2200), (500, 450)]:
            p.buy("TEST", float(buy_p), signal_source="test")
            p.sell("TEST", float(sell_p), signal_source="test")
        s = p.summary()
        assert s["total_trades"] == 3
        assert abs(s["win_rate"] - 66.67) < 1.0
    finally:
        os.chdir(orig)


# ──────────────────────────────────────────────────────────────
# Unrealised P&L
# ──────────────────────────────────────────────────────────────

def test_unrealised_pnl(tmp_path):
    p, orig = _fresh_portfolio(tmp_path)
    try:
        p.buy("MARUTI", 10000.0, signal_source="test")
        qty = p.positions["MARUTI"]["qty"]
        upnl = p.unrealised_pnl({"MARUTI": 10500.0})
        assert upnl == pytest.approx(qty * 500.0, rel=1e-3)
    finally:
        os.chdir(orig)
