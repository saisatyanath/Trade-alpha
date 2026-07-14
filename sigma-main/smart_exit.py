"""
smart_exit.py — NIFTY EDGE v12: Dynamic Exit Management

Replaces the static STOP_LOSS_PCT / TAKE_PROFIT_PCT with a context-aware
exit system that adapts to market conditions.

Exit strategies implemented:
  1. ATR-scaled stops    — stop distance = 1.5× ATR (not fixed %)
  2. Chandelier exit     — trailing stop based on highest high since entry
  3. EMA recrossing      — exit when EMA9 crosses back below EMA21
  4. Time-based exit     — force exit if position > MAX_HOLD_BARS without profit
  5. Profit target tiers:
       Tier 1: +2 ATR → sell 40% (lock-in)
       Tier 2: +4 ATR → sell 40% (more lock-in)
       Tier 3: +6 ATR → sell remainder
  6. Regime exit         — force sell if market flips to BEAR and holding a long

All exits are evaluated every scan cycle in check_smart_exits().
The arbiter calls this instead of check_partial_exits + check_trailing_stops.
"""

import logging
from typing import Optional
from datetime import datetime

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)

# ── v12: per-position smart exit state (in-memory, reloaded if needed) ────
_exit_states: dict[str, dict] = {}   # symbol → ExitState


# ─────────────────────────────────────────────────────────────
# Exit State Registration
# ─────────────────────────────────────────────────────────────

def register_smart_exit(
    symbol:      str,
    entry_price: float,
    qty:         int,
    atr:         Optional[float],
    entry_bar:   int = 0,
) -> dict:
    """
    Register a new position for smart exit tracking.
    Called immediately after a BUY fill.

    ATR-scaled initial stop:
      stop = entry − 1.5 × ATR  (BUY)
    ATR targets:
      tier1 = entry + 2 × ATR
      tier2 = entry + 4 × ATR
      tier3 = entry + 6 × ATR
    """
    fallback_atr = entry_price * 0.015   # 1.5% fallback if ATR unavailable
    effective_atr = atr or fallback_atr

    stop      = round(entry_price - 1.5 * effective_atr, 2)
    tier1     = round(entry_price + 2.0 * effective_atr, 2)
    tier2     = round(entry_price + 4.0 * effective_atr, 2)
    tier3     = round(entry_price + 6.0 * effective_atr, 2)

    state = {
        "symbol":           symbol,
        "entry_price":      entry_price,
        "qty_remaining":    qty,
        "qty_original":     qty,
        "atr":              round(effective_atr, 4),
        "stop":             stop,
        "initial_stop":     stop,
        "chandelier_high":  entry_price,
        "tier1":            tier1,
        "tier2":            tier2,
        "tier3":            tier3,
        "tier1_done":       False,
        "tier2_done":       False,
        "entry_bar":        entry_bar,
        "bar_count":        0,
        "registered_at":    datetime.now().isoformat(),
    }

    _exit_states[symbol] = state
    logger.info(
        f"SmartExit registered: {symbol} entry=₹{entry_price:.2f} "
        f"ATR={effective_atr:.2f} stop=₹{stop:.2f} "
        f"t1=₹{tier1:.2f} t2=₹{tier2:.2f} t3=₹{tier3:.2f}"
    )
    return state


def deregister_smart_exit(symbol: str):
    """Remove exit state when position is fully closed."""
    _exit_states.pop(symbol, None)
    logger.debug(f"SmartExit deregistered: {symbol}")


def get_exit_state(symbol: str) -> Optional[dict]:
    return _exit_states.get(symbol)


def load_exit_states_from_positions(positions: dict):
    """
    Bootstrap exit states from portfolio positions on bot restart.
    Uses a conservative fallback ATR (1.5% of entry price).
    Call once after portfolio.load() at startup.
    """
    for sym, pos in positions.items():
        if sym not in _exit_states:
            register_smart_exit(
                symbol=sym,
                entry_price=pos["avg_price"],
                qty=pos["qty"],
                atr=None,   # fallback ATR will be used
            )
    logger.info(f"SmartExit: bootstrapped {len(positions)} position(s) from portfolio state")


# ─────────────────────────────────────────────────────────────
# Chandelier Exit Update
# ─────────────────────────────────────────────────────────────

def _update_chandelier(state: dict, current_high: float, current_price: float):
    """
    Chandelier Exit: trailing stop = highest_high_since_entry − 3 × ATR
    Updates state in-place.
    """
    atr = state["atr"]
    if current_high > state["chandelier_high"]:
        state["chandelier_high"] = current_high

    chandelier_stop = round(state["chandelier_high"] - 3.0 * atr, 2)

    # Stop only moves up (never down)
    if chandelier_stop > state["stop"]:
        old_stop = state["stop"]
        state["stop"] = chandelier_stop
        logger.debug(f"Chandelier raised stop: {state['symbol']} ₹{old_stop:.2f} → ₹{chandelier_stop:.2f}")


# ─────────────────────────────────────────────────────────────
# EMA Recrossing Check
# ─────────────────────────────────────────────────────────────

def _check_ema_recross(df: Optional[pd.DataFrame]) -> bool:
    """
    Returns True if EMA9 has crossed BELOW EMA21 in the last 2 bars.
    Signals trend exhaustion — exit the long.
    """
    if df is None or len(df) < 25:
        return False

    close    = df["close"]
    ema9     = close.ewm(span=9,  adjust=False).mean()
    ema21    = close.ewm(span=21, adjust=False).mean()

    cross_down = (ema9.iloc[-2] >= ema21.iloc[-2]) and (ema9.iloc[-1] < ema21.iloc[-1])
    return bool(cross_down)


# ─────────────────────────────────────────────────────────────
# Main: Check All Smart Exits for One Symbol
# ─────────────────────────────────────────────────────────────

def check_smart_exits(
    symbol:        str,
    current_price: float,
    current_high:  float,
    df:            Optional[pd.DataFrame],
    regime:        str,
    portfolio,
) -> list[dict]:
    """
    Evaluate all exit conditions for `symbol`.
    Returns a list of exit actions to execute (may be empty, partial, or full).

    Each action dict:
      qty     : shares to sell
      reason  : human-readable exit reason
      type    : "STOP" | "TIER1" | "TIER2" | "TIER3" | "EMA_CROSS" |
                "TIME_EXIT" | "REGIME_FLIP"
      urgent  : True = must execute regardless of candle state
    """
    actions = []
    state   = _exit_states.get(symbol)
    pos     = portfolio.positions.get(symbol)

    if not state or not pos:
        return actions

    qty_remaining = pos["qty"]
    if qty_remaining <= 0:
        deregister_smart_exit(symbol)
        return actions

    # Sync qty in case partial sells happened outside smart_exit
    state["qty_remaining"] = qty_remaining
    state["bar_count"]    += 1

    # Update chandelier trailing stop
    _update_chandelier(state, current_high, current_price)

    # ── 1. Stop Loss (ATR-scaled / Chandelier) ───────────────
    if current_price <= state["stop"]:
        actions.append({
            "qty":    qty_remaining,
            "reason": f"ATR stop hit @ ₹{state['stop']:.2f} (entry=₹{state['entry_price']:.2f}, ATR={state['atr']:.2f})",
            "type":   "STOP",
            "urgent": True,
        })
        logger.info(f"SmartExit STOP: {symbol} price=₹{current_price:.2f} ≤ stop=₹{state['stop']:.2f}")
        return actions   # stop fires → full exit, no need to check others

    # ── 2. Tier 1: +2 ATR → sell 40% ────────────────────────
    if not state["tier1_done"] and current_price >= state["tier1"]:
        sell_qty = max(1, round(state["qty_original"] * 0.40))
        sell_qty = min(sell_qty, qty_remaining)
        state["tier1_done"] = True
        actions.append({
            "qty":    sell_qty,
            "reason": f"Tier1 profit target ₹{state['tier1']:.2f} (+2 ATR)",
            "type":   "TIER1",
            "urgent": False,
        })
        logger.info(f"SmartExit TIER1: {symbol} ×{sell_qty} @ ₹{current_price:.2f}")

    # ── 3. Tier 2: +4 ATR → sell another 40% ────────────────
    if not state["tier2_done"] and state["tier1_done"] and current_price >= state["tier2"]:
        remaining_after_t1 = qty_remaining - sum(a["qty"] for a in actions)
        sell_qty = max(1, round(state["qty_original"] * 0.40))
        sell_qty = min(sell_qty, remaining_after_t1)
        if sell_qty > 0:
            state["tier2_done"] = True
            actions.append({
                "qty":    sell_qty,
                "reason": f"Tier2 profit target ₹{state['tier2']:.2f} (+4 ATR)",
                "type":   "TIER2",
                "urgent": False,
            })
            logger.info(f"SmartExit TIER2: {symbol} ×{sell_qty} @ ₹{current_price:.2f}")

    # ── 4. Tier 3: +6 ATR → sell remainder ──────────────────
    if state["tier1_done"] and state["tier2_done"] and current_price >= state["tier3"]:
        remaining = qty_remaining - sum(a["qty"] for a in actions)
        if remaining > 0:
            actions.append({
                "qty":    remaining,
                "reason": f"Tier3 full exit ₹{state['tier3']:.2f} (+6 ATR)",
                "type":   "TIER3",
                "urgent": False,
            })
            logger.info(f"SmartExit TIER3: {symbol} ×{remaining} @ ₹{current_price:.2f}")

    # ── 5. EMA Recross Exit ───────────────────────────────────
    if not actions and _check_ema_recross(df):
        remaining = qty_remaining
        actions.append({
            "qty":    remaining,
            "reason": "EMA9 crossed below EMA21 — trend reversal",
            "type":   "EMA_CROSS",
            "urgent": False,
        })
        logger.info(f"SmartExit EMA_CROSS: {symbol} ×{remaining}")

    # ── 6. Time-based exit (stale position) ──────────────────
    max_hold = getattr(config, "MAX_HOLD_BARS", 48)   # default 48 bars @ 5min = 4 hours
    entry_pnl_pct = (current_price - state["entry_price"]) / state["entry_price"] * 100
    if not actions and state["bar_count"] >= max_hold and entry_pnl_pct < 0.5:
        remaining = qty_remaining
        actions.append({
            "qty":    remaining,
            "reason": f"Time exit: {state['bar_count']} bars held, P&L only {entry_pnl_pct:+.2f}%",
            "type":   "TIME_EXIT",
            "urgent": False,
        })
        logger.info(f"SmartExit TIME_EXIT: {symbol} held {state['bar_count']} bars, P&L={entry_pnl_pct:+.2f}%")

    # ── 7. Regime flip: bear market → exit longs ─────────────
    if not actions and regime == "bear":
        entry_pnl_pct = (current_price - state["entry_price"]) / state["entry_price"] * 100
        if entry_pnl_pct < 1.0:   # only exit if not materially profitable
            remaining = qty_remaining
            actions.append({
                "qty":    remaining,
                "reason": f"Regime flip to BEAR — exit long (P&L {entry_pnl_pct:+.2f}%)",
                "type":   "REGIME_FLIP",
                "urgent": True,
            })
            logger.info(f"SmartExit REGIME_FLIP: {symbol} bear market, P&L={entry_pnl_pct:+.2f}%")

    return actions


# ─────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────

def smart_exits_summary() -> list[dict]:
    """Return a summary of all active exit states for display."""
    summaries = []
    for sym, state in _exit_states.items():
        summaries.append({
            "symbol":    sym,
            "stop":      state["stop"],
            "tier1":     state["tier1"],
            "tier2":     state["tier2"],
            "tier3":     state["tier3"],
            "t1_done":   state["tier1_done"],
            "t2_done":   state["tier2_done"],
            "bars_held": state["bar_count"],
            "atr":       state["atr"],
        })
    return summaries
