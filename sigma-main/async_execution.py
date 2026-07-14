"""
async_execution.py — NIFTY EDGE v22: Non-Blocking Order Execution

v22 Fix #1 — Partial Fill Idempotency:
  OLD: _processed_fills = set of order_ids  → fires callback once on full COMPLETE
  NEW: _processed_fills = set of (order_id, cumulative_filled_qty) tuples

  Each unique (order_id, filled_qty) snapshot fires exactly once. This means:
    - Partial fill of 200 → callback fires with qty=200
    - Remaining 300 fills → callback fires again with qty=300 (incremental: 100)
    - Full COMPLETE at 500 → callback fires with final confirmation
  Position tracker sees every increment. No phantom full-fill assumption.

Architecture:
    place_order_async() → returns order_id immediately
    OrderCallbackTracker polls fills in background
    On each new fill event: callback(fill_result) called from tracker thread
    Position state updated after each confirmed partial or full fill
"""

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Set, Tuple

import config

logger = logging.getLogger(__name__)


@dataclass
class PendingOrder:
    order_id:    str
    symbol:      str
    side:        str          # "BUY" | "SELL"
    qty:         int
    placed_at:   float = field(default_factory=time.time)
    tag:         str   = ""
    callback:    Optional[Callable] = None
    timeout_sec: float = 30.0
    # v22: track last-seen filled qty to compute incremental fills
    last_reported_filled_qty: int = 0


class _OrderCallbackTracker:
    """
    Background thread that polls Kite for fill status of pending orders.

    v22 Idempotency model:
      Key = (order_id, cumulative_filled_qty)

      _processed_fill_keys: Set[Tuple[str, int]]
        Each (order_id, filled_qty) pair is processed at most once.
        This correctly handles:
          - Partial fills: each new qty snapshot fires a separate callback
          - Duplicate COMPLETE events: same qty seen twice → suppressed
          - Terminal dedup: COMPLETE fires once and order is removed from pending

      Incremental qty sent to callback:
        incremental_qty = current_filled_qty - order.last_reported_filled_qty
        This ensures position tracker accumulates correctly, never double-counts.
    """

    def __init__(self):
        self._pending: Dict[str, PendingOrder] = {}
        # v22: key = (order_id, cumulative_filled_qty) — not just order_id
        self._processed_fill_keys: Set[Tuple[str, int]] = set()
        self._lock    = threading.RLock()
        self._queue:  queue.Queue = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._running = False

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread  = threading.Thread(
            target=self._run, name="OrderCallbackTracker", daemon=True
        )
        self._thread.start()
        logger.info("OrderCallbackTracker v22 started (partial-fill-aware)")

    def stop(self):
        self._running = False

    def register(self, order: PendingOrder):
        with self._lock:
            self._pending[order.order_id] = order

    def _run(self):
        while self._running:
            try:
                with self._lock:
                    completed = []
                    for oid, order in self._pending.items():
                        result = self._check_fill(order)
                        if result is not None:
                            is_terminal = result.get("status") in ("COMPLETE", "REJECTED",
                                                                    "CANCELLED", "timeout")
                            completed.append((oid, order, result, is_terminal))

                    for oid, order, result, is_terminal in completed:
                        filled_qty = result.get("filled_qty", 0)

                        # v22: idempotency key includes cumulative filled qty
                        fill_key = (oid, filled_qty)
                        if fill_key in self._processed_fill_keys:
                            if is_terminal:
                                del self._pending[oid]
                            logger.debug(f"Duplicate fill event suppressed: {oid} qty={filled_qty}")
                            continue

                        self._processed_fill_keys.add(fill_key)
                        # Bounded rolling set (last 2000 keys)
                        if len(self._processed_fill_keys) > 2000:
                            self._processed_fill_keys = set(
                                list(self._processed_fill_keys)[-2000:]
                            )

                        # Compute incremental qty for this fill event
                        incremental_qty = filled_qty - order.last_reported_filled_qty
                        order.last_reported_filled_qty = filled_qty

                        # Enrich result with incremental qty for position tracker
                        result["incremental_qty"] = incremental_qty

                        if is_terminal:
                            del self._pending[oid]

                        if order.callback and incremental_qty > 0:
                            try:
                                order.callback(result)
                            except Exception as e:
                                logger.error(f"Order callback error [{oid}]: {e}")
                        elif order.callback and is_terminal and filled_qty == 0:
                            # Terminal with 0 fills (rejected/cancelled): still notify
                            result["incremental_qty"] = 0
                            try:
                                order.callback(result)
                            except Exception as e:
                                logger.error(f"Order terminal callback error [{oid}]: {e}")

            except Exception as e:
                logger.error(f"OrderCallbackTracker error: {e}")

            time.sleep(0.5)

    def _check_fill(self, order: PendingOrder) -> Optional[dict]:
        """
        Check fill status. Returns fill_result dict or None if still pending.
        v22: Also returns result for partial fills (OPEN with filled_qty > 0).
        """
        if time.time() - order.placed_at > order.timeout_sec:
            logger.warning(f"Order {order.order_id} [{order.symbol}] timed out after {order.timeout_sec}s")
            return {"filled": False, "status": "timeout",
                    "order_id": order.order_id, "message": "Fill timeout",
                    "filled_qty": order.last_reported_filled_qty}

        if config.PAPER_TRADING:
            return {"filled": True, "status": "COMPLETE",
                    "order_id": order.order_id, "fill_price": 0.0,
                    "filled_qty": order.qty}

        try:
            from order_tracker import check_order_status
            return check_order_status(order.order_id, order.symbol, order.side)
        except Exception as e:
            logger.debug(f"Fill check error for {order.order_id}: {e}")
            return None


# Singleton tracker
_tracker = _OrderCallbackTracker()
_tracker_started = False


def _ensure_tracker():
    global _tracker_started
    if not _tracker_started:
        _tracker.start()
        _tracker_started = True


def place_order_async(
    symbol:      str,
    side:        str,
    qty:         int,
    ltp:         float,
    tag:         str = "",
    callback:    Optional[Callable] = None,
    timeout_sec: float = 30.0,
) -> Optional[str]:
    """
    Place a market order without blocking. Returns order_id immediately.
    Fill confirmation (including partials) happens via callback in background.

    v22: callback receives result dict with:
      result["filled_qty"]      — cumulative filled qty at time of event
      result["incremental_qty"] — NEW qty filled since last callback (use this for position update)
      result["fill_price"]      — average price so far
      result["status"]          — COMPLETE | PARTIAL | REJECTED | CANCELLED | timeout
    """
    _ensure_tracker()

    if config.PAPER_TRADING:
        from portfolio import simulate_slippage
        fill_price = simulate_slippage(ltp, side)
        fill_result = {
            "filled":          True,
            "status":          "COMPLETE",
            "order_id":        f"PAPER_{symbol}_{side}_{int(time.time())}",
            "fill_price":      fill_price,
            "filled_qty":      qty,
            "incremental_qty": qty,
        }
        if callback:
            try:
                callback(fill_result)
            except Exception as e:
                logger.error(f"Async callback error (paper) [{symbol}]: {e}")
        return fill_result["order_id"]

    try:
        from data_engine import get_kite
        kite = get_kite()
        tx   = kite.TRANSACTION_TYPE_BUY if side == "BUY" else kite.TRANSACTION_TYPE_SELL
        oid  = kite.place_order(
            variety          = kite.VARIETY_REGULAR,
            exchange         = config.EXCHANGE,
            tradingsymbol    = symbol,
            transaction_type = tx,
            quantity         = qty,
            product          = config.PRODUCT,
            order_type       = kite.ORDER_TYPE_MARKET,
            tag              = tag or f"NIFTY_EDGE_{side}",
        )
        order = PendingOrder(
            order_id    = str(oid),
            symbol      = symbol,
            side        = side,
            qty         = qty,
            tag         = tag,
            callback    = callback,
            timeout_sec = timeout_sec,
        )
        _tracker.register(order)
        logger.info(f"Async {side} order placed: {symbol} ×{qty} oid={oid}")
        return str(oid)

    except Exception as e:
        logger.error(f"place_order_async failed [{symbol} {side}]: {e}")
        if callback:
            callback({"filled": False, "status": "error",
                      "order_id": None, "message": str(e),
                      "filled_qty": 0, "incremental_qty": 0})
        return None


def stop_tracker():
    """Call on bot shutdown to cleanly stop the background thread."""
    _tracker.stop()
