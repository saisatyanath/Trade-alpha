"""
execution_engine.py — NIFTY EDGE v22: Institutional Execution Layer

v22 Fix #3 — Strict State Machine Transition Validation:
  OLD: OrderRecord.state mutated freely; no transition guard
  NEW: _VALID_TRANSITIONS enforced via transition() method.
       Invalid flows (FILLED→PARTIAL, REJECTED→FILLED, etc.) are blocked + logged.

Valid transitions only:
  PENDING  → OPEN | REJECTED | CANCELLED
  OPEN     → PARTIAL | COMPLETE | REJECTED | CANCELLED
  PARTIAL  → PARTIAL (more fills) | COMPLETE | CANCELLED
  COMPLETE → (terminal)
  REJECTED → (terminal)
  CANCELLED→ (terminal)

Failure modes now prevented:
  - Duplicate fills corrupting position size (COMPLETE seen twice → second blocked)
  - Stale PARTIAL overwriting a COMPLETE (COMPLETE→PARTIAL blocked)
  - Rejected orders appearing filled (REJECTED→FILLED blocked)
  - Corrupted avg_fill_price from out-of-order fill events

All other capabilities from v14 retained:
  EOD sweep, fill quality tracking, TWAP routing, pre-trade checks.
"""

import logging
import threading
import time
from datetime import datetime, date
from enum import Enum
from typing import Optional

import config

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Order State Machine — STRICTLY ENFORCED (v22)
# ─────────────────────────────────────────────────────────────

class OrderState(str, Enum):
    PENDING    = "PENDING"
    OPEN       = "OPEN"
    PARTIAL    = "PARTIAL"
    COMPLETE   = "COMPLETE"
    REJECTED   = "REJECTED"
    CANCELLED  = "CANCELLED"


# v22: explicit transition table — anything not listed is BLOCKED
_VALID_TRANSITIONS: dict[OrderState, set[OrderState]] = {
    OrderState.PENDING:   {OrderState.OPEN, OrderState.REJECTED, OrderState.CANCELLED},
    OrderState.OPEN:      {OrderState.PARTIAL, OrderState.COMPLETE,
                           OrderState.REJECTED, OrderState.CANCELLED},
    OrderState.PARTIAL:   {OrderState.PARTIAL,   # more fills arriving
                           OrderState.COMPLETE, OrderState.CANCELLED},
    OrderState.COMPLETE:  set(),   # terminal
    OrderState.REJECTED:  set(),   # terminal
    OrderState.CANCELLED: set(),   # terminal
}


def _validate_transition(current: OrderState, new_state: OrderState,
                         order_id: str, symbol: str) -> bool:
    allowed = _VALID_TRANSITIONS.get(current, set())
    if new_state not in allowed:
        logger.error(
            f"ExecEngine STATE MACHINE VIOLATION: {current}→{new_state} "
            f"blocked for order {order_id} [{symbol}]. "
            f"Allowed from {current}: {[s.value for s in allowed] or 'none (terminal)'}"
        )
        return False
    return True


class OrderRecord:
    """Tracks lifecycle of a single order with strict state machine enforcement."""
    __slots__ = [
        "symbol", "side", "qty", "signal_price", "order_id",
        "state", "filled_qty", "avg_fill_price", "slippage_bps",
        "created_at", "filled_at", "reason", "is_eod",
        "_fill_history",   # v22: list of (qty, price, ts) for audit
    ]

    def __init__(self, symbol: str, side: str, qty: int, signal_price: float):
        self.symbol         = symbol
        self.side           = side
        self.qty            = qty
        self.signal_price   = signal_price
        self.order_id       = None
        self.state          = OrderState.PENDING
        self.filled_qty     = 0
        self.avg_fill_price = 0.0
        self.slippage_bps   = 0.0
        self.created_at     = datetime.now().isoformat()
        self.filled_at      = None
        self.reason         = ""
        self.is_eod         = False
        self._fill_history  = []   # [(incremental_qty, price, iso_ts), ...]

    def transition_to(self, new_state: OrderState, order_id: str = None) -> bool:
        """
        Attempt a state transition. Returns False and logs if invalid.
        This is the ONLY way state should be mutated.
        """
        if not _validate_transition(self.state, new_state, order_id or self.order_id or "?", self.symbol):
            return False
        self.state = new_state
        if order_id:
            self.order_id = order_id
        return True

    def apply_fill(self, order_id: str, fill_price: float, incremental_qty: int) -> bool:
        """
        Apply a fill event (partial or complete). Updates filled_qty and avg_fill_price.
        Returns False if the state transition was blocked.

        Uses incremental_qty (not cumulative) so partial fills accumulate correctly.
        """
        if self.filled_qty + incremental_qty >= self.qty:
            new_state = OrderState.COMPLETE
        else:
            new_state = OrderState.PARTIAL

        if not self.transition_to(new_state, order_id):
            return False

        # VWAP accumulation for avg fill price
        prev_total = self.avg_fill_price * self.filled_qty
        self.filled_qty    += incremental_qty
        self.avg_fill_price = (prev_total + fill_price * incremental_qty) / self.filled_qty

        self._fill_history.append((incremental_qty, fill_price, datetime.now().isoformat()))

        if new_state == OrderState.COMPLETE:
            self.filled_at = datetime.now().isoformat()
            if self.signal_price > 0:
                diff = self.avg_fill_price - self.signal_price
                if self.side == "SELL":
                    diff = -diff
                self.slippage_bps = round(diff / self.signal_price * 10_000, 2)

        return True

    def to_dict(self) -> dict:
        d = {s: getattr(self, s) for s in self.__slots__ if s != "_fill_history"}
        d["fill_history"] = self._fill_history
        if hasattr(d.get("state"), "value"):
            d["state"] = d["state"].value
        return d


# ─────────────────────────────────────────────────────────────
# Active Order Registry (per-symbol, thread-safe)
# ─────────────────────────────────────────────────────────────

_active_orders: dict[str, OrderRecord] = {}
_order_history: list[dict]             = []
_registry_lock  = threading.RLock()

_fill_stats: dict = {
    "total_orders": 0, "total_slippage_bps": 0.0,
    "max_slippage_bps": 0.0, "fills_above_signal": 0,
}


def _register_order(rec: OrderRecord):
    with _registry_lock:
        _active_orders[rec.symbol] = rec


def _apply_fill(symbol: str, fill_price: float, incremental_qty: int, order_id: str) -> bool:
    """
    v22: apply_fill uses incremental_qty and delegates to OrderRecord.apply_fill()
    which enforces the state machine. Returns False if blocked.
    """
    with _registry_lock:
        rec = _active_orders.get(symbol)
        if rec is None:
            return False
        ok = rec.apply_fill(order_id, fill_price, incremental_qty)
        if ok and rec.state == OrderState.COMPLETE:
            _order_history.append(rec.to_dict())
            _fill_stats["total_orders"] += 1
            _fill_stats["total_slippage_bps"] += rec.slippage_bps
            if abs(rec.slippage_bps) > _fill_stats["max_slippage_bps"]:
                _fill_stats["max_slippage_bps"] = abs(rec.slippage_bps)
            if rec.slippage_bps > 0:
                _fill_stats["fills_above_signal"] += 1
            del _active_orders[symbol]
            logger.info(
                f"Order COMPLETE: {symbol} {rec.side} x{rec.filled_qty} "
                f"@ ₹{rec.avg_fill_price:.2f}  slip={rec.slippage_bps:+.1f}bps"
            )
        return ok


# Keep old name as alias for callers that use the old API
def _complete_order(symbol: str, fill_price: float, filled_qty: int, order_id: str):
    """Legacy alias — assumes full fill in one shot (no partials)."""
    _apply_fill(symbol, fill_price, filled_qty, order_id)


def has_open_order(symbol: str) -> bool:
    with _registry_lock:
        rec = _active_orders.get(symbol)
        return rec is not None and rec.state in (OrderState.PENDING, OrderState.OPEN,
                                                  OrderState.PARTIAL)


# ─────────────────────────────────────────────────────────────
# Pre-Trade Checks
# ─────────────────────────────────────────────────────────────

def pre_trade_checks(symbol: str, side: str, qty: int, ltp: float) -> tuple[bool, str]:
    """
    Run pre-trade safety checks before placing any order.

    Checks:
      1. No duplicate/partial order for same symbol
      2. Market hours
      3. Minimum lot size
      4. Price reasonableness
      5. Circuit filter detection
    """
    if has_open_order(symbol):
        return False, f"Duplicate order: {symbol} already has active/partial order"

    if ltp <= 0:
        return False, f"Invalid LTP {ltp} for {symbol}"

    if qty < 1:
        return False, f"Invalid qty {qty} for {symbol}"

    now = datetime.now()
    if now.weekday() >= 5:
        return False, "Market closed (weekend)"

    hour, minute = now.hour, now.minute
    if (hour < 9) or (hour == 9 and minute < 15) or (hour > 15) or (hour == 15 and minute > 30):
        return False, f"Outside market hours: {hour:02d}:{minute:02d}"

    # Circuit filter: if price moved > 19% from typical, flag it
    # (actual circuit limits are 5/10/20% depending on stock, but 19% is a safe proxy)
    if hasattr(config, "PREV_CLOSE_MAP"):
        prev_close = config.PREV_CLOSE_MAP.get(symbol, 0)
        if prev_close > 0:
            pct_move = abs(ltp - prev_close) / prev_close
            if pct_move > 0.19:
                return False, f"Possible circuit filter: {symbol} moved {pct_move*100:.1f}% from prev close"

    return True, "ok"


# ─────────────────────────────────────────────────────────────
# Place Order
# ─────────────────────────────────────────────────────────────

def place_order(
    symbol: str,
    side:   str,
    qty:    int,
    ltp:    float,
    signal_price: float = 0.0,
    tag:    str   = "",
    use_twap: bool = False,
) -> dict:
    """
    Place a single market order with pre-trade checks and state machine tracking.
    Returns result dict with ok, fill_price, filled_qty, order_id.
    """
    ok, reason = pre_trade_checks(symbol, side, qty, ltp)
    if not ok:
        logger.warning(f"Pre-trade check failed [{symbol}]: {reason}")
        return {"ok": False, "reason": reason, "fill_price": ltp, "filled_qty": 0}

    rec = OrderRecord(symbol=symbol, side=side, qty=qty,
                      signal_price=signal_price or ltp)
    _register_order(rec)
    rec.transition_to(OrderState.OPEN)

    if config.PAPER_TRADING:
        from portfolio import simulate_slippage
        fill = simulate_slippage(ltp, side)
        _apply_fill(symbol, fill, qty, f"PAPER_{symbol}_{int(time.time())}")
        return {"ok": True, "fill_price": fill, "filled_qty": qty,
                "order_id": f"PAPER_{symbol}", "method": "paper"}

    try:
        from data_engine import get_kite
        kite = get_kite()
        tx   = kite.TRANSACTION_TYPE_BUY if side == "BUY" else kite.TRANSACTION_TYPE_SELL

        oid = kite.place_order(
            variety          = kite.VARIETY_REGULAR,
            exchange         = config.EXCHANGE,
            tradingsymbol    = symbol,
            transaction_type = tx,
            quantity         = qty,
            product          = config.PRODUCT,
            order_type       = kite.ORDER_TYPE_MARKET,
            tag              = tag or f"NE_{side[:1]}",
        )
        rec.order_id = str(oid)

        from order_tracker import wait_for_fill
        result = wait_for_fill(str(oid), symbol, side)

        if result["filled"]:
            filled_qty = result.get("filled_qty", qty)
            _apply_fill(symbol, result["fill_price"], filled_qty, str(oid))
            return {"ok": True, "fill_price": result["fill_price"],
                    "filled_qty": filled_qty, "order_id": str(oid), "method": "market"}
        else:
            rec.transition_to(
                OrderState.REJECTED if result["status"] == "REJECTED" else OrderState.CANCELLED,
                str(oid)
            )
            with _registry_lock:
                _active_orders.pop(symbol, None)
            return {"ok": False, "reason": result["message"],
                    "fill_price": ltp, "filled_qty": 0}

    except Exception as e:
        logger.error(f"place_order failed [{symbol} {side}]: {e}")
        with _registry_lock:
            _active_orders.pop(symbol, None)
        return {"ok": False, "reason": str(e), "fill_price": ltp, "filled_qty": 0}


def get_fill_quality_report() -> dict:
    with _registry_lock:
        n = _fill_stats["total_orders"]
        return {
            "total_orders":       n,
            "avg_slippage_bps":   round(_fill_stats["total_slippage_bps"] / max(n, 1), 2),
            "max_slippage_bps":   _fill_stats["max_slippage_bps"],
            "pct_above_signal":   round(_fill_stats["fills_above_signal"] / max(n, 1) * 100, 1),
        }


def get_order_history(last_n: int = 50) -> list[dict]:
    with _registry_lock:
        return list(_order_history[-last_n:])


# ─────────────────────────────────────────────────────────────────────────────
# v36 BUG-FIX-1: Restore functions accidentally dropped from v35
#   • eod_position_sweep()      — imported by main.py line 90; crashed at import
#   • smart_route()             — imported by main.py line 90; crashed at import
#   • print_fill_quality_report() — imported by main.py line 90; crashed at import
# ─────────────────────────────────────────────────────────────────────────────

def eod_position_sweep(portfolio, current_prices: dict) -> list:
    """
    Force-close all open positions at end of day.

    Called from main.py's EOD block after market close.  Iterates every
    symbol in portfolio.positions and issues a SELL order at the current
    price.  Returns list of symbols successfully closed (or paper-closed).

    Parameters
    ----------
    portfolio     : Portfolio object with .positions dict
                    Each entry: {qty, avg_price, ...}
    current_prices: {symbol: ltp}  — from get_quotes_bulk() or fallback

    Returns
    -------
    list[str]  — symbols that were swept closed this EOD run
    """
    closed: list = []
    syms = list(getattr(portfolio, "positions", {}).keys())
    if not syms:
        return closed

    for sym in syms:
        pos = portfolio.positions.get(sym, {})
        qty = pos.get("qty", 0)
        if qty <= 0:
            continue

        ltp = current_prices.get(sym, pos.get("avg_price", 0.0))
        if ltp <= 0:
            logger.warning(f"eod_position_sweep: no price for {sym}, skipping")
            continue

        if has_open_order(sym):
            logger.info(f"eod_position_sweep: open order already exists for {sym}, skipping")
            continue

        try:
            result = place_order(sym, "SELL", qty, ltp, tag="EOD_SWEEP")
            if result.get("ok"):
                closed.append(sym)
                logger.info(
                    f"eod_position_sweep: closed {sym} qty={qty} "
                    f"@ {result.get('fill_price', ltp):.2f}"
                )
            else:
                logger.warning(
                    f"eod_position_sweep: failed to close {sym} — "
                    f"{result.get('reason', 'unknown')}"
                )
        except Exception as e:
            logger.error(f"eod_position_sweep: exception closing {sym}: {e}")

    return closed


def smart_route(
    symbol:       str,
    side:         str,
    qty:          int,
    ltp:          float,
    signal_price: float = 0.0,
    tag:          str   = "",
) -> dict:
    """
    Smart order routing wrapper around place_order.

    Chooses between TWAP slicing and immediate market order based on
    order size relative to ADV.  For sizes < 0.5% ADV, routes as a
    single market order.  For larger sizes, delegates to TWAP engine
    if available, falling back to a single market order.

    Parameters
    ----------
    symbol, side, qty, ltp : same as place_order
    signal_price            : arrival price for slippage attribution
    tag                     : order tag passed through to broker

    Returns
    -------
    dict with keys: ok, fill_price, filled_qty, order_id, method
    """
    import config as _cfg

    use_twap = False
    try:
        adv_threshold = getattr(_cfg, "SMART_ROUTE_TWAP_THRESHOLD_PCT", 0.5) / 100.0
        from data_engine import get_adv
        adv = get_adv(symbol)
        if adv and adv > 0:
            participation = qty / adv
            use_twap = participation > adv_threshold
    except Exception:
        pass  # ADV unavailable — fall through to market order

    if use_twap:
        try:
            from twap_engine import run_twap
            result = run_twap(symbol, side, qty, ltp, tag=tag or f"SR_{side[:1]}")
            if result.get("ok"):
                logger.info(
                    f"smart_route: TWAP routed {symbol} {side} {qty} "
                    f"@ avg {result.get('fill_price', ltp):.2f}"
                )
                return result
        except Exception as e:
            logger.warning(f"smart_route: TWAP failed for {symbol}, falling back to market: {e}")

    # Default: single market order
    return place_order(
        symbol=symbol,
        side=side,
        qty=qty,
        ltp=ltp,
        signal_price=signal_price,
        tag=tag or f"SR_{side[:1]}",
        use_twap=False,
    )


def print_fill_quality_report() -> None:
    """
    Print a human-readable fill quality summary to stdout.

    Wraps get_fill_quality_report() and formats the result as a table
    suitable for the end-of-day log or dashboard output.
    Called from main.py's EOD reporting block.
    """
    rpt = get_fill_quality_report()
    print("\n" + "─" * 48)
    print("  Fill Quality Report")
    print("─" * 48)
    print(f"  Total orders        : {rpt['total_orders']}")
    print(f"  Avg slippage (bps)  : {rpt['avg_slippage_bps']:.2f}")
    print(f"  Max slippage (bps)  : {rpt['max_slippage_bps']:.2f}")
    print(f"  % fills above signal: {rpt['pct_above_signal']:.1f}%")
    print("─" * 48 + "\n")
