"""
arbiter.py — NIFTY EDGE v11: The Single Decision Gate

Architecture: P1 (WebSocket) → P2 (Analysis/HMM) → P3 (Execution)
                                         ↓
                                   ARBITER (this file)

The Arbiter is the ONLY place a trade decision is made.
No module outside arbiter.py may call portfolio.buy() or portfolio.sell() directly.

from thread_safe_state import safe_pending_exits, safe_trailing_stops
from alpha_research import record_signal_snapshot
from kelly_sizer import kelly_position_size
from cross_asset_risk import check_correlation_gate
Rule set (applied in strict order — first failing rule = SKIP):
  1. Kill switch active           → SKIP
  2. Market hours guard (09:15–09:30 no entry; after 15:15 no entry)
  3. WS idle > 2s                 → REST fallback only (no new BUY)
  4. Candle not closed            → SKIP
  5. Quant ≠ AI direction         → SKIP
  6. Regime = BEAR + action = BUY → SKIP
  7. AI confidence < MIN_CONFIDENCE → SKIP
  8. 3 losses within 1 session   → 60 min cooldown
  9. Tick size filter (move < 2% or > 3%) → SKIP new BUY
 10. VaR breach                   → SKIP BUY
 11. Sector cap                   → SKIP BUY

Execution (passes all gates):
  - BUY:  50% partial exit pre-wired at +3% (take_profit_half)
          Trailing stop-loss set immediately after fill
  - SELL: Full position exit

Strict Pydantic schemas enforce data contracts between processes.
"""

import logging
import time
from datetime import datetime, date
import numpy as np
from typing import Optional, Literal

try:
    from pydantic import BaseModel, Field, field_validator
except ImportError:
    from pydantic_shim import BaseModel, Field, field_validator  # graceful fallback

import config

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Pydantic Schemas — strict data contracts between P1/P2/P3
# ─────────────────────────────────────────────────────────────

class TickData(BaseModel):
    """P1 → P2: Live tick from WebSocket or REST fallback."""
    symbol:       str
    ltp:          float = Field(..., gt=0)
    open:         float = Field(0.0, ge=0)
    high:         float = Field(0.0, ge=0)
    low:          float = Field(0.0, ge=0)
    prev_close:   float = Field(0.0, ge=0)
    volume:       int   = Field(0, ge=0)
    change_pct:   float = 0.0
    timestamp:    str   = ""
    ws_age_sec:   float = 0.0          # seconds since last WS tick (0 = live)

    @field_validator("symbol")
    def upper_symbol(cls, v):
        return v.upper().strip()


class AnalysisResult(BaseModel):
    """P2 → Arbiter: Full analysis for one symbol."""
    symbol:           str
    ltp:              float = Field(..., gt=0)
    change_pct:       float = 0.0

    # Quant
    quant_signal:     Literal["BUY", "SELL", "HOLD"] = "HOLD"
    quant_score:      float  = 0.0
    quant_confidence: float  = Field(0.0, ge=0.0, le=1.0)
    quant_reason:     str    = ""

    # HMM Regime (sole regime source in v10)
    regime:           Literal["bull", "bear", "range"] = "range"
    hmm_available:    bool   = False
    hmm_probs:        dict   = Field(default_factory=dict)

    # AI (Gemini 3-vote)
    ai_decision:      Literal["BUY", "SELL", "HOLD", "SKIP"] = "SKIP"
    ai_confidence:    float  = Field(0.0, ge=0.0, le=1.0)
    ai_confidence_raw: float = 0.0
    ai_risk:          Literal["LOW", "MEDIUM", "HIGH"] = "HIGH"
    ai_votes:         list   = Field(default_factory=list)
    ai_plain:         str    = ""
    ai_reason:        str    = ""

    # Extra signals (v10 new)
    stoch_rsi_k:      Optional[float] = None   # StochRSI %K
    stoch_rsi_d:      Optional[float] = None   # StochRSI %D
    obv_divergence:   Optional[str]   = None   # "bullish" | "bearish" | None
    candle_pattern:   Optional[str]   = None   # e.g. "hammer", "engulfing_bull"

    # Context
    held:             bool  = False
    entry_price:      Optional[float] = None
    suggested_qty:    Optional[int]   = None
    sector:           str  = "OTHER"
    candle_closed:    bool = True
    ws_age_sec:       float = 0.0
    # Fix 4: feature vector stored at signal time for PnL attribution
    features:         list  = Field(default_factory=list)
    ic_score:         float = 0.0   # IC-weighted score at signal time

    # v24: ML quantile interval for uncertainty-weighted sizing
    ml_pred_return:   float = 0.0   # ML 5-day predicted log return
    ml_q10:           float = 0.0   # Q10 quantile forecast
    ml_q90:           float = 0.0   # Q90 quantile forecast
    ml_interval_width: float = 1.0  # Q90 - Q10 (wide = uncertain)


class ArbiterDecision(BaseModel):
    """Arbiter output — the ONE final decision per symbol."""
    symbol:       str
    action:       Literal["BUY", "SELL", "SKIP"] = "SKIP"
    qty:          int   = 0
    ltp:          float = 0.0
    reason:       str   = ""
    gate_failed:  Optional[str] = None   # which gate blocked this
    regime:       str   = "range"
    confidence:   float = 0.0
    timestamp:    str   = Field(default_factory=lambda: datetime.now().isoformat())


class PartialExitOrder(BaseModel):
    """Internal record of a pending 50% exit at +3%."""
    symbol:       str
    half_qty:     int
    target_price: float    # entry × 1.03
    entry_price:  float
    placed_at:    str = Field(default_factory=lambda: datetime.now().isoformat())
    triggered:    bool = False


class TrailingStop(BaseModel):
    """Per-position trailing stop state."""
    # v35 fix: required fields (no default) must precede optional fields (Pydantic v2)
    symbol:         str
    entry_price:    float
    current_stop:   float
    peak_price:     float
    qty:            int
    trail_pct:      float = 1.5          # trail at 1.5% below running peak
    active:         bool  = True


# ─────────────────────────────────────────────────────────────
# Cooldown / Loss Tracker
# ─────────────────────────────────────────────────────────────

class _LossTracker:
    """Tracks consecutive losses this session; enforces 60-min cooldown after 3."""

    def __init__(self):
        self._losses: list[float] = []    # epoch timestamps of losses
        self._cooldown_until: float = 0.0
        self._session_date: str = ""

    def _reset_if_new_day(self):
        today = date.today().isoformat()
        if self._session_date != today:
            self._losses = []
            self._cooldown_until = 0.0
            self._session_date = today

    def record_loss(self):
        self._reset_if_new_day()
        self._losses.append(time.time())
        logger.warning(f"Loss recorded. Total losses this session: {len(self._losses)}")
        if len(self._losses) >= 3:
            self._cooldown_until = time.time() + 3600   # 60 minutes
            logger.warning("🔴 3 losses hit — 60-minute cooldown activated")

    def record_win(self):
        self._reset_if_new_day()
        # A win doesn't reset the loss counter (losses must be sequential)

    def in_cooldown(self) -> bool:
        self._reset_if_new_day()
        if time.time() < self._cooldown_until:
            remaining = int(self._cooldown_until - time.time())
            logger.info(f"Cooldown active: {remaining}s remaining")
            return True
        return False

    def loss_count(self) -> int:
        self._reset_if_new_day()
        return len(self._losses)


_loss_tracker = _LossTracker()

# ─────────────────────────────────────────────────────────────
# Partial Exit + Trailing Stop State
# ─────────────────────────────────────────────────────────────

_pending_half_exits: dict[str, PartialExitOrder] = {}   # symbol → order
_trailing_stops:     dict[str, TrailingStop]      = {}   # symbol → stop

# ─────────────────────────────────────────────────────────────
# Helper: WS freshness
# ─────────────────────────────────────────────────────────────

def _ws_fresh(analysis: AnalysisResult) -> bool:
    """True if WebSocket tick is ≤ 2 seconds old."""
    return analysis.ws_age_sec <= 2.0


# ─────────────────────────────────────────────────────────────
# Helper: tick size filter
# ─────────────────────────────────────────────────────────────

def _tick_move_ok(analysis: AnalysisResult) -> bool:
    """
    Only enter new BUY if today's % move is between 2% and 3%.
    Filters out stocks that have already moved too much (chasing)
    or haven't moved at all (no momentum).
    """
    move = abs(analysis.change_pct)
    return 2.0 <= move <= 3.0


# ─────────────────────────────────────────────────────────────
# Helper: quant ↔ AI direction agreement
# ─────────────────────────────────────────────────────────────

def _signals_agree(analysis: AnalysisResult) -> bool:
    """
    Quant and AI must agree on direction:
      quant=BUY  + ai=BUY  → agree ✅
      quant=SELL + ai=SELL → agree ✅
      everything else      → disagree ❌
    HOLD / SKIP on either side = disagree (no action).
    """
    q = analysis.quant_signal
    a = analysis.ai_decision
    if q == "BUY"  and a == "BUY":  return True
    if q == "SELL" and a == "SELL": return True
    return False


# ─────────────────────────────────────────────────────────────
# Market Hours Guards
# ─────────────────────────────────────────────────────────────

def _market_hours_ok_for_buy() -> tuple[bool, str]:
    """
    No new entries:
      09:15–09:30 — opening noise window
      after 15:15 — too close to close; intraday positions may expire
    """
    now = datetime.now()
    h, m = now.hour, now.minute

    # Opening noise window
    if h == 9 and m < 30:
        return False, f"Opening noise guard (09:15–09:30) — {h:02d}:{m:02d}"

    # Late session cutoff
    if h > 15 or (h == 15 and m >= 15):
        return False, f"After 15:15 — no new entry at {h:02d}:{m:02d}"

    return True, ""


# ─────────────────────────────────────────────────────────────
# 30-second Reconcile
# ─────────────────────────────────────────────────────────────

_last_reconcile: float = 0.0
_RECONCILE_INTERVAL = 30.0

def maybe_reconcile(portfolio, current_prices: dict) -> bool:
    """
    Called every scan cycle. If ≥ 30s have passed, reconcile positions.
    On mismatch (bot holds position not in Zerodha or vice versa) → liquidate + lock.
    Returns True if a reconcile mismatch was detected and handled.
    """
    global _last_reconcile
    if time.time() - _last_reconcile < _RECONCILE_INTERVAL:
        return False
    _last_reconcile = time.time()

    if config.PAPER_TRADING:
        return False

    try:
        from data_engine import get_kite
        kite     = get_kite()
        holdings = kite.holdings()
        zerodha_syms = {h["tradingsymbol"] for h in holdings if h.get("quantity", 0) > 0}
        bot_syms     = set(portfolio.positions.keys())

        mismatch_syms = bot_syms.symmetric_difference(zerodha_syms)
        if not mismatch_syms:
            return False

        logger.critical(
            f"🔴 RECONCILE MISMATCH: bot={sorted(bot_syms)} "
            f"zerodha={sorted(zerodha_syms)} "
            f"diff={sorted(mismatch_syms)}"
        )

        # Emergency: liquidate all bot positions and lock
        from risk_engine import _emergency_sell_all, _activate_kill_switch
        _emergency_sell_all(portfolio, current_prices)
        _activate_kill_switch(f"Reconcile mismatch: {mismatch_syms}")
        try:
            from alerts import alert_error
            alert_error(
                f"🔴 RECONCILE MISMATCH DETECTED\n"
                f"Bot positions: {sorted(bot_syms)}\n"
                f"Zerodha positions: {sorted(zerodha_syms)}\n"
                f"All positions liquidated. Trading locked."
            )
        except Exception:
            pass
        return True

    except Exception as e:
        logger.error(f"Reconcile check failed: {e}")
        return False


# ─────────────────────────────────────────────────────────────
# Partial Exit: set 50% sell at +3%
# ─────────────────────────────────────────────────────────────

def register_partial_exit(symbol: str, qty: int, entry_price: float):
    """
    After a BUY fills, register a pending 50% exit at entry × 1.03.
    Checked every scan cycle by check_partial_exits().
    """
    half_qty = max(1, qty // 2)
    target   = round(entry_price * 1.03, 2)
    safe_pending_exits[symbol] = PartialExitOrder(
        symbol=symbol, half_qty=half_qty,
        target_price=target, entry_price=entry_price,
    )
    logger.info(f"Partial exit registered: {symbol} sell {half_qty} @ ₹{target} (+3%)")


def check_partial_exits(portfolio, current_prices: dict) -> list[str]:
    """
    Called every scan cycle. Triggers 50% exits when price hits +3%.
    Returns list of symbols where partial exit fired.
    """
    triggered = []
    for sym, order in list(safe_pending_exits.items()):
        if order.triggered:
            continue
        ltp = current_prices.get(sym)
        if ltp is None:
            continue
        if ltp >= order.target_price and sym in portfolio.positions:
            pos = portfolio.positions[sym]
            if pos["qty"] <= order.half_qty:
                # Position was already reduced externally; skip
                del safe_pending_exits[sym]
                continue
            # Partial sell: reduce position by half_qty
            result = _partial_sell(portfolio, sym, order.half_qty, ltp)
            if result["ok"]:
                order.triggered = True
                triggered.append(sym)
                logger.info(
                    f"✅ Partial exit: {sym} sold {order.half_qty} @ ₹{ltp:.2f} "
                    f"(target was ₹{order.target_price:.2f})"
                )
                # Update trailing stop for remaining position
                if sym in safe_trailing_stops:
                    remaining_qty = portfolio.positions.get(sym, {}).get("qty", 0)
                    safe_trailing_stops[sym].qty = remaining_qty
    return triggered


def _partial_sell(portfolio, symbol: str, qty: int, ltp: float) -> dict:
    """Sell exactly `qty` shares from an existing position (partial exit).

    v11 fixes:
    - qty <= 0 guard: never attempt a zero-share sell
    - Live mode: wait_for_fill() confirmation BEFORE mutating position state
      (eliminates zombie orders where state says 'sold' but exchange never filled)
    - Cost basis (avg_price) is preserved on the remaining shares — it reflects
      the original entry price, which is correct for P&L attribution.
    """
    if symbol not in portfolio.positions:
        return {"ok": False, "reason": "No position"}

    pos = portfolio.positions[symbol]
    if pos["qty"] < qty:
        qty = pos["qty"]   # sell what we have

    # Fix (v11): hard guard — never place a 0-qty order
    if qty <= 0:
        logger.warning(f"_partial_sell: qty=0 for {symbol} after clamp — position already flat, skipping")
        return {"ok": False, "reason": "qty=0 after clamp — position already flat"}

    if config.PAPER_TRADING:
        from portfolio import simulate_slippage, calculate_charges
        fill_price = simulate_slippage(ltp, "SELL")
        amount     = qty * fill_price
        charges    = calculate_charges("SELL", qty, fill_price)

        # v27: record SELL fill vs arrival price + latency timestamps
        try:
            from factor_monitor import record_fill_benchmark
            _fill_ts_sell = time.time()
            record_fill_benchmark(sym, "SELL", ltp, fill_price, qty,
                                  signal_source="arbiter_v27",
                                  order_ts=signal_ts, fill_ts=_fill_ts_sell)
        except Exception:
            pass

        # v24: market impact calibration on SELL fills
        try:
            from market_impact import record_fill_impact
            from pretrade_model import _get_avg_daily_vol, _get_daily_vol
            record_fill_impact(sym, qty, arrival_price=ltp, fill_price=fill_price,
                               adv=_get_avg_daily_vol(sym), sigma=_get_daily_vol(sym),
                               side="SELL")
        except Exception:
            pass

        portfolio.cash += round(amount - charges["total"], 2)
        pos["qty"]     -= qty

        if pos["qty"] == 0:
            del portfolio.positions[symbol]
        else:
            # Cost basis (avg_price) intentionally unchanged — remaining shares
            # retain original entry price for accurate P&L tracking.
            portfolio.positions[symbol] = pos

        from datetime import datetime as _dt
        gross_pnl = round((fill_price - pos["avg_price"]) * qty, 2)
        portfolio.trades.append({
            "id":          len(portfolio.trades) + 1,
            "symbol":      symbol,
            "side":        "SELL",
            "qty":         qty,
            "ltp":         round(ltp, 2),
            "price":       fill_price,
            "slippage":    round(ltp - fill_price, 4),
            "amount":      round(amount, 2),
            "entry_price": pos["avg_price"],
            "gross_pnl":   gross_pnl,
            "net_pnl":     round(gross_pnl - charges["total"], 2),
            "charges":     charges,
            "time":        _dt.now().isoformat(),
            "source":      "partial_exit_+3pct",
            "order_id":    None,
            "live":        False,
            "partial":     True,
        })
        portfolio._save()
        return {"ok": True, "fill_price": fill_price}
    else:
        # Live: fire-and-forget non-blocking order placement (v20: async execution fix).
        # Position state is mutated only when fill callback is received — no zombies,
        # no pipeline stall. Callback runs in background OrderCallbackTracker thread.
        def _on_partial_fill(fill_result, _sym=symbol, _qty=qty, _pos=pos, _port=portfolio):
            if not fill_result.get("filled"):
                logger.error(
                    f"Partial sell {_sym} not filled "                    f"({fill_result.get('status','?')}): {fill_result.get('message','')} "                    f"— position unchanged"
                )
                return
            fp = fill_result.get("fill_price", ltp)
            _pos["qty"] -= _qty
            if _pos["qty"] <= 0:
                _port.positions.pop(_sym, None)
            else:
                _port.positions[_sym] = _pos
            _port._save()
            logger.info(f"Partial sell callback: {_sym} ×{_qty} @ ₹{fp:.2f}")

        try:
            from async_execution import place_order_async
            oid = place_order_async(
                symbol      = symbol,
                side        = "SELL",
                qty         = qty,
                ltp         = ltp,
                tag         = "PARTIAL_EXIT_3PCT",
                callback    = _on_partial_fill,
                timeout_sec = 30.0,
            )
            if oid is None:
                return {"ok": False, "reason": "place_order_async returned None"}
            # Return immediately — fill handled by callback
            return {"ok": True, "fill_price": ltp, "async": True, "order_id": oid}
        except Exception as e:
            logger.error(f"Async partial sell failed [{symbol}]: {e}")
            return {"ok": False, "reason": str(e)}




# ─────────────────────────────────────────────────────────────
# Trailing Stop
# ─────────────────────────────────────────────────────────────

def register_trailing_stop(symbol: str, qty: int, entry_price: float,
                             trail_pct: float = 1.5):
    """Set a trailing stop for a new position. trail_pct = % below running peak."""
    safe_trailing_stops[symbol] = TrailingStop(
        symbol=symbol,
        entry_price=entry_price,
        current_stop=round(entry_price * (1 - trail_pct / 100), 2),
        trail_pct=trail_pct,
        peak_price=entry_price,
        qty=qty,
    )
    logger.info(
        f"Trailing stop set: {symbol} entry=₹{entry_price} "
        f"initial_stop=₹{safe_trailing_stops[symbol].current_stop} "
        f"trail={trail_pct}%"
    )


def check_trailing_stops(portfolio, current_prices: dict) -> list[str]:
    """
    Called every scan cycle. Updates trailing stops and fires sells if hit.
    Returns list of symbols where trailing stop fired.
    """
    triggered = []
    for sym, stop in list(safe_trailing_stops.items()):
        if not stop.active:
            continue
        ltp = current_prices.get(sym)
        if ltp is None or sym not in portfolio.positions:
            del safe_trailing_stops[sym]
            continue

        # Ratchet: update peak and stop if price moved up
        if ltp > stop.peak_price:
            stop.peak_price   = ltp
            stop.current_stop = round(ltp * (1 - stop.trail_pct / 100), 2)
            logger.debug(
                f"Trailing stop updated: {sym} peak=₹{ltp:.2f} "
                f"new_stop=₹{stop.current_stop:.2f}"
            )

        # Fire if price drops to stop
        if ltp <= stop.current_stop:
            logger.warning(
                f"🔻 Trailing stop fired: {sym} ltp=₹{ltp:.2f} "
                f"stop=₹{stop.current_stop:.2f} (peak was ₹{stop.peak_price:.2f})"
            )
            result = portfolio.sell(sym, ltp, signal_source="trailing_stop")
            if result["ok"]:
                pnl = result["trade"].get("net_pnl", 0)
                if pnl < 0:
                    _loss_tracker.record_loss()
                else:
                    _loss_tracker.record_win()
                stop.active = False
                triggered.append(sym)
                # Remove partial exit order if any
                safe_pending_exits.pop(sym, None)
    return triggered


# ─────────────────────────────────────────────────────────────
# THE ARBITER — single execute() function
# ─────────────────────────────────────────────────────────────

def execute(
    analysis:       AnalysisResult,
    portfolio,
    current_prices: dict,
    var_breach:     bool = False,
    sector_counts:  dict = None,
    target_weight:  float = 0.0,   # v13: MVO target weight (fraction of portfolio)
) -> ArbiterDecision:
    """
    THE single gate. Evaluates every rule and returns one ArbiterDecision.
    Only this function may direct portfolio.buy() or portfolio.sell().

    Gates evaluated in strict order:
      G1  Kill switch
      G2  Market hours (no entry 09:15–09:30 or after 15:15)
      G3  WS idle > 2s → no new BUY (stale data)
      G4  Candle not closed
      G5  Quant ≠ AI direction
      G6  Regime = BEAR + action = BUY
      G7  AI confidence < MIN_CONFIDENCE
      G8  3 losses → 60 min cooldown
      G9  Tick filter (BUY only: move must be 2–3%)
      G10 VaR breach → no BUY
      G11 Sector cap → no BUY

    On pass:
      BUY  → portfolio.buy() + register_partial_exit() + register_trailing_stop()
      SELL → portfolio.sell() + record win/loss
    """
    sym        = analysis.symbol
    ltp        = analysis.ltp
    regime     = analysis.regime
    signal_ts  = time.time()   # v27: stamp signal arrival time for latency tracking

    sector_counts = sector_counts or {}

    def _skip(gate: str, reason: str) -> ArbiterDecision:
        logger.debug(f"ARBITER SKIP [{gate}] {sym}: {reason}")
        # v26 Fix 5: log every SKIP decision for audit trail
        try:
            from event_log import log_decision
            log_decision(sym, "SKIP", reason, gate_failed=gate,
                         qty=0, price=ltp, regime=regime,
                         confidence=analysis.ai_confidence)
        except Exception:
            pass
        return ArbiterDecision(
            symbol=sym, action="SKIP", ltp=ltp,
            gate_failed=gate, reason=reason,
            regime=regime, confidence=analysis.ai_confidence,
        )

    # Determine intended direction from agreeing signals
    # (evaluated before gates so we know which direction to check)
    if analysis.quant_signal == "BUY" and analysis.ai_decision == "BUY":
        intended = "BUY"
    elif analysis.quant_signal == "SELL" and analysis.ai_decision == "SELL":
        intended = "SELL"
    else:
        intended = None

    # ── G1: Kill switch ───────────────────────────────────────
    from risk_engine import is_kill_switch_active
    if is_kill_switch_active():
        return _skip("G1_KILL_SWITCH", "Kill switch active — all trading blocked today")

    # ── G2: Market hours ─────────────────────────────────────
    if intended == "BUY":
        ok, msg = _market_hours_ok_for_buy()
        if not ok:
            return _skip("G2_MARKET_HOURS", msg)

    # ── G3: WS freshness (BUY only) ──────────────────────────
    if intended == "BUY" and not _ws_fresh(analysis):
        return _skip(
            "G3_WS_STALE",
            f"WebSocket idle {analysis.ws_age_sec:.1f}s > 2s — REST fallback, no new BUY"
        )

    # ── G4: Candle closed ────────────────────────────────────
    if not analysis.candle_closed:
        return _skip("G4_CANDLE_OPEN", "Candle not yet closed — partial bar data")

    # ── G5: Quant ≠ AI ───────────────────────────────────────
    if not _signals_agree(analysis):
        return _skip(
            "G5_SIGNAL_DISAGREE",
            f"Quant={analysis.quant_signal} vs AI={analysis.ai_decision} — no consensus"
        )

    # ── G6: Bear regime + BUY ────────────────────────────────
    if regime == "bear" and intended == "BUY":
        return _skip("G6_BEAR_REGIME", "BEAR regime — BUY suppressed")

    # ── G7: AI confidence ────────────────────────────────────
    if analysis.ai_confidence < config.MIN_CONFIDENCE:
        return _skip(
            "G7_LOW_CONFIDENCE",
            f"AI confidence {analysis.ai_confidence:.0%} < threshold {config.MIN_CONFIDENCE:.0%}"
        )

    # ── G8: Loss cooldown ────────────────────────────────────
    if intended == "BUY" and _loss_tracker.in_cooldown():
        return _skip("G8_COOLDOWN", f"60-min cooldown active after 3 losses")

    # ── G9: Tick filter (BUY only) ───────────────────────────
    if intended == "BUY" and not _tick_move_ok(analysis):
        return _skip(
            "G9_TICK_FILTER",
            f"Move {analysis.change_pct:+.2f}% outside 2–3% entry window"
        )

    # ── G10: VaR breach ──────────────────────────────────────
    if intended == "BUY" and var_breach:
        return _skip("G10_VAR_BREACH", "Portfolio VaR breach — no new BUY until risk reduces")

    # ── G11: Sector cap ──────────────────────────────────────
    if intended == "BUY":
        sec   = analysis.sector
        count = sector_counts.get(sec, 0)
        if count >= config.MAX_POSITIONS_PER_SECTOR:
            return _skip(
                "G11_SECTOR_CAP",
                f"Sector {sec} at max {config.MAX_POSITIONS_PER_SECTOR} positions ({count} open)"
            )

    # ── G12: Macro regime overlay + pre-trade impact ──────────
    # Scale qty by macro size multiplier BEFORE impact check.
    # This gate never hard-blocks; it only scales position size down.
    # PANIC mode (VIX > 30) hard-caps size at 30%.
    _macro_mult = 1.0
    _macro_regime_label = "unknown"
    if intended == "BUY":
        try:
            from macro_regime import get_macro_overlay
            _overlay = get_macro_overlay()
            _macro_mult          = _overlay["size_multiplier"]
            _macro_regime_label  = _overlay["regime"]
            if _overlay["panic_mode"]:
                logger.warning(
                    f"G12 PANIC MODE [{sym}]: VIX={_overlay['factors'].get('vix',{}).get('raw','?'):.1f} "
                    f"— capping size at {_macro_mult:.0%}"
                )
        except Exception as _macro_err:
            logger.debug(f"G12 macro overlay failed (non-fatal): {_macro_err}")

    # ─────────────────────────────────────────────────────────
    # All gates passed — execute
    # ─────────────────────────────────────────────────────────

    if intended == "BUY":
        if analysis.held:
            return _skip("ALREADY_HELD", f"Already holding {sym}")

        # v17: Pre-trade execution cost check before BUY
        try:
            from pretrade_model import pretrade_check
            _pt = pretrade_check(sym, ltp, qty=analysis.suggested_qty or 1,
                                 expected_alpha_bps=50.0)
            if not _pt.get("viable", True):
                return _skip(
                    "G_PRETRADE_COST",
                    f"Cost {_pt.get('total_cost_bps',0):.0f}bps > "
                    f"alpha {_pt.get('expected_alpha_bps',50):.0f}bps"
                )
        except Exception:
            pass   # never block trade on pretrade model failure

        # ── G13: Kelly-optimal position sizing (v19, v24 dynamic) ──────
        # Replaces fixed target_weight with mathematically optimal fractional Kelly
        try:
            # v24: Dynamic risk multiplier — tighten Kelly under drawdown/stress/bear
            _dyn_risk = {"multiplier": 1.0, "tightened": False}
            try:
                from risk_engine import get_dynamic_risk_multiplier
                # v25 fix: pass full current_prices so portfolio.equity() can
                # mark ALL positions to market, not just the symbol being evaluated.
                # Previously {sym: ltp} caused underestimated drawdown for
                # multi-position portfolios (only one position got MTM credit).
                _streak = _loss_tracker.loss_count()   # v25 fix: was _consecutive_losses (nonexistent attr → always 0)
                _dyn_risk = get_dynamic_risk_multiplier(
                    portfolio      = portfolio,
                    current_prices = current_prices,   # full dict, not {sym: ltp}
                    regime         = regime,
                    var_result     = None,
                    loss_streak    = _streak,
                )
            except Exception:
                pass

            _ks = kelly_position_size(
                symbol        = sym,
                analysis      = analysis,
                portfolio     = portfolio,
                regime        = regime,
                hmm_result    = {"state_probs": dict(analysis.hmm_probs or {})},
                macro_overlay = _overlay if "_overlay" in locals() else None,
            )
            # Apply dynamic multiplier to the Kelly-recommended weight
            target_weight = _ks["recommended_pct"] * _dyn_risk["multiplier"]
            if _dyn_risk["tightened"]:
                logger.info(
                    f"DynamicRisk [{sym}]: Kelly {_ks['recommended_pct']:.2%}"
                    f" → {target_weight:.2%}  ({_dyn_risk['reason']})"
                )
            else:
                logger.debug(f"Kelly [{sym}]: {_ks['reason']}")
        except Exception as _ke:
            logger.debug(f"Kelly sizing failed (non-fatal): {_ke}")
            # fallback to config-based MAX_POSITION_PCT
            target_weight = getattr(config, "MAX_POSITION_PCT", 10) / 100.0

        # ── G14: Portfolio correlation cap (v19) ──────────────────────
        _corr = check_correlation_gate(sym, portfolio)
        if _corr.get("blocked"):
            return _skip("G14_CORR_RISK", _corr["reason"])
        if _corr.get("warned"):
            logger.info(f"G14 correlation warn [{sym}]: {_corr['reason']}")

        # ── G15: Cross-asset factor risk (v25) ────────────────────────
        # Checks portfolio beta, sector beta concentration, and macro
        # factor exposures (INR/crude/rates).  Never blocks on soft limits
        # — instead reduces target_weight via multiplier.
        try:
            from factor_risk import check_factor_gate
            _fg = check_factor_gate(sym, portfolio, current_prices,
                                    proposed_weight=target_weight)
            if _fg.get("blocked"):
                return _skip("G15_FACTOR_RISK", _fg["reason"])
            if _fg.get("warned"):
                target_weight *= _fg["multiplier"]
                logger.info(
                    f"G15 factor warn [{sym}]: {_fg['reason']} "
                    f"→ weight×{_fg['multiplier']:.2f}={target_weight:.2%}"
                )
        except Exception as _fg_err:
            logger.debug(f"G15 factor gate skipped (non-fatal): {_fg_err}")

        # ── G16: SEBI Compliance Gate (v27) ──────────────────
        try:
            from compliance import check_compliance
            _proposed_qty = max(1, int(portfolio.total_value * target_weight / ltp)) if ltp > 0 else 0
            _cc = check_compliance(sym, ltp, proposed_qty=_proposed_qty, side="BUY")
            if _cc.get("blocked"):
                return _skip("G16_COMPLIANCE", _cc["reason"])
            if _cc.get("warned"):
                logger.warning(f"G16 compliance warn [{sym}]: {_cc['reason']}")
        except Exception as _cc_err:
            logger.debug(f"G16 compliance gate skipped (non-fatal): {_cc_err}")

        result = portfolio.buy(sym, ltp, signal_source="arbiter_v27",
                               target_weight=target_weight)

        if not result["ok"]:
            return ArbiterDecision(
                symbol=sym, action="SKIP", ltp=ltp,
                gate_failed="BUY_FAILED", reason=result["reason"],
                regime=regime, confidence=analysis.ai_confidence,
            )

        trade     = result["trade"]
        fill_price = trade["price"]
        qty        = trade["qty"]

        # v27: record fill vs arrival price + latency timestamps
        try:
            from factor_monitor import record_fill_benchmark
            _order_ts = time.time()  # stamped just before fill (paper mode is synchronous)
            _fill_ts  = time.time()
            record_fill_benchmark(sym, "BUY", ltp, fill_price, qty,
                                  signal_source="arbiter_v27",
                                  order_ts=signal_ts, fill_ts=_fill_ts)
        except Exception:
            pass

        # v24: Feed realized fill into market impact calibration loop
        # This closes Model → Trade → Reality → Model:
        # realized slippage feeds back to recalibrate η/γ in pretrade_model
        try:
            from market_impact import record_fill_impact
            from pretrade_model import _get_avg_daily_vol, _get_daily_vol
            _adv_v   = _get_avg_daily_vol(sym)
            _sigma_v = _get_daily_vol(sym)
            record_fill_impact(sym, qty, arrival_price=ltp, fill_price=fill_price,
                               adv=_adv_v, sigma=_sigma_v, side="BUY")
        except Exception:
            pass

        # G12b: Pre-trade Almgren-Chriss impact check
        # Runs AFTER portfolio.buy() assigns qty, then validates/reduces it.
        # If hard-blocked (illiquid), sell back immediately and skip.
        try:
            from pretrade_model import pretrade_check
            _ac = pretrade_check(sym, qty, fill_price)
            if _ac["hard_block"]:
                # Undo the buy and report as SKIP
                # (paper mode: undo by re-selling; only fires if truly illiquid)
                logger.warning(
                    f"G12b PRETRADE HARD BLOCK [{sym}]: {_ac['reason']} "
                    f"— position will NOT be held"
                )
                try:
                    portfolio.sell(sym, fill_price, signal_source="pretrade_block")
                except Exception:
                    pass
                return ArbiterDecision(
                    symbol=sym, action="SKIP", ltp=fill_price,
                    gate_failed="G12b_PRETRADE_IMPACT",
                    reason=_ac["reason"],
                    regime=regime, confidence=analysis.ai_confidence,
                )
            elif _ac["adjusted_qty"] < qty:
                logger.info(
                    f"G12b PRETRADE REDUCED [{sym}]: {qty}→{_ac['adjusted_qty']} "
                    f"({_ac['slippage_bps']:.1f}bps impact)"
                )
                qty = _ac["adjusted_qty"]
                # Update trade record
                trade["qty"]    = qty
                trade["ac_bps"] = _ac["slippage_bps"]
            # Attach A-C schedule to execution layer via trade metadata
            if _ac.get("schedule"):
                trade["ac_schedule"] = _ac["schedule"]
        except Exception as _ac_err:
            logger.debug(f"Pretrade check failed (non-fatal): {_ac_err}")

        # Apply macro size multiplier from G12
        if _macro_mult < 1.0 and qty > 1:
            scaled_qty = max(1, int(qty * _macro_mult))
            if scaled_qty < qty:
                logger.info(
                    f"G12 MACRO SCALE [{sym}]: {qty}→{scaled_qty} "
                    f"(macro={_macro_regime_label} mult={_macro_mult:.2f})"
                )
                qty = scaled_qty

        # Pass A-C schedule into execution engine order record for TWAP
        try:
            from execution_engine import _active_orders
            _rec = _active_orders.get(sym)
            if _rec and trade.get("ac_schedule"):
                _rec._ac_schedule = trade["ac_schedule"]
        except Exception:
            pass

        # Wire partial exit at +3% and trailing stop
        register_partial_exit(sym, qty, fill_price)
        register_trailing_stop(sym, qty, fill_price)

        logger.info(
            f"✅ ARBITER BUY {sym} ×{qty} @ ₹{fill_price:.2f} "
            f"| regime={regime} | conf={analysis.ai_confidence:.0%} "
            f"| votes={analysis.ai_votes}"
        )

        # Fix 4: Record feature snapshot + signal scores for PnL attribution
        try:
            feat = getattr(analysis, "features", None)
            if feat is not None:
                record_signal_snapshot(
                    symbol      = sym,
                    features    = np.asarray(feat, dtype=float),
                    regime      = regime,
                    signal_date = __import__("datetime").date.today().isoformat(),
                )
            scores = {
                "quant_score":   getattr(analysis, "quant_score", 0.0),
                "ml_confidence": float(analysis.ai_confidence),
                "ic_score":      getattr(analysis, "ic_score", 0.0),
                "regime":        regime,
                "hmm_probs":     dict(analysis.hmm_probs or {}),
            }
            if trade:
                trade["signal_scores"] = scores
            # Persist to position so scores survive from BUY to SELL (Fix 2)
            portfolio.set_signal_scores(sym, scores)
        except Exception as _attr_e:
            logger.debug(f"Attribution snapshot failed (non-fatal): {_attr_e}")
        # v26 Fix 5: log BUY decision
        try:
            from event_log import log_decision
            log_decision(sym, "BUY", "all gates passed", gate_failed=None,
                         qty=qty, price=fill_price, regime=regime,
                         confidence=analysis.ai_confidence,
                         kelly_result=_ks if "_ks" in dir() else None,
                         impact_result=None)
        except Exception:
            pass
        return ArbiterDecision(
            symbol=sym, action="BUY", qty=qty, ltp=fill_price,
            reason=(
                f"Quant={analysis.quant_signal} AI={analysis.ai_decision} "
                f"conf={analysis.ai_confidence:.0%} votes={analysis.ai_votes} "
                f"regime={regime}"
            ),
            regime=regime, confidence=analysis.ai_confidence,
        )

    elif intended == "SELL":
        if not analysis.held:
            return _skip("NOT_HELD", f"No position in {sym} to sell")

        result = portfolio.sell(sym, ltp, signal_source="arbiter_v10")

        if not result["ok"]:
            return ArbiterDecision(
                symbol=sym, action="SKIP", ltp=ltp,
                gate_failed="SELL_FAILED", reason=result["reason"],
                regime=regime, confidence=analysis.ai_confidence,
            )

        trade   = result["trade"]
        net_pnl = trade.get("net_pnl", 0)

        # Record win/loss for cooldown tracker
        if net_pnl < 0:
            _loss_tracker.record_loss()
        else:
            _loss_tracker.record_win()

        # Wire to trade journal for blacklist / rolling metrics
        try:
            from trade_journal import record_closed_trade
            record_closed_trade(
                symbol       = sym,
                entry_price  = trade.get("entry_price", 0),
                exit_price   = trade["price"],
                qty          = trade["qty"],
                net_pnl      = net_pnl,
                signal_source= "arbiter_v20",
                regime       = regime,
            )
        except Exception as _jrn_e:
            logger.debug(f"Trade journal record failed (non-fatal): {_jrn_e}")

        # Clean up trailing stop and partial exit
        safe_trailing_stops.pop(sym, None)
        safe_pending_exits.pop(sym, None)

        logger.info(
            f"✅ ARBITER SELL {sym} ×{trade['qty']} @ ₹{trade['price']:.2f} "
            f"net_pnl=₹{net_pnl:+,.0f} | conf={analysis.ai_confidence:.0%}"
        )
        # v26 Fix 5: log SELL decision
        try:
            from event_log import log_decision
            log_decision(sym, "SELL",
                         f"exit signal net_pnl=₹{net_pnl:+,.0f}",
                         gate_failed=None,
                         qty=trade["qty"], price=trade["price"],
                         regime=regime, confidence=analysis.ai_confidence)
        except Exception:
            pass
        return ArbiterDecision(
            symbol=sym, action="SELL", qty=trade["qty"], ltp=trade["price"],
            reason=(
                f"Quant={analysis.quant_signal} AI={analysis.ai_decision} "
                f"conf={analysis.ai_confidence:.0%} net_pnl=₹{net_pnl:+,.0f}"
            ),
            regime=regime, confidence=analysis.ai_confidence,
        )

    # Fallback — should never reach here if logic above is correct
    return _skip("NO_ACTION", f"No actionable signal (quant={analysis.quant_signal} ai={analysis.ai_decision})")


# ─────────────────────────────────────────────────────────────
# Helpers for main.py integration
# ─────────────────────────────────────────────────────────────

def get_loss_status() -> dict:
    return {
        "loss_count":      _loss_tracker.loss_count(),
        "in_cooldown":     _loss_tracker.in_cooldown(),
        "cooldown_until":  _loss_tracker._cooldown_until,
    }


def pending_exits_summary() -> list[dict]:
    return [
        {
            "symbol":       o.symbol,
            "half_qty":     o.half_qty,
            "target_price": o.target_price,
            "triggered":    o.triggered,
        }
        for o in _pending_half_exits.values()
    ]


def trailing_stops_summary() -> list[dict]:
    return [
        {
            "symbol":        s.symbol,
            "current_stop":  s.current_stop,
            "peak_price":    s.peak_price,
            "trail_pct":     s.trail_pct,
            "qty":           s.qty,
        }
        for s in _trailing_stops.values() if s.active
    ]


def clear_all_pending_orders() -> None:
    """
    Clear all in-memory pending partial exits and trailing stops.

    Fix (v11) — called by risk_engine.check_max_daily_loss() immediately
    before the kill-switch lock file is written.  Without this, these
    dicts survive the kill-switch activation and can fire duplicate sells
    on positions that the emergency liquidation already closed.
    """
    count_exits  = len(safe_pending_exits)
    count_trails = len(safe_trailing_stops)
    safe_pending_exits.clear()
    safe_trailing_stops.clear()
    logger.warning(
        f"Kill-switch: cleared {count_exits} pending partial exits "
        f"and {count_trails} trailing stops to prevent duplicate sells."
    )
