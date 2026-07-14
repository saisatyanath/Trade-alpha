"""
order_tracker.py — NIFTY EDGE v22: Partial-Fill-Aware Order Tracking

v22 Fix #1 — Partial Fill Idempotency:
  OLD: dedup key = order_id  (fires callback once on COMPLETE, ignores incremental fills)
  NEW: dedup key = (order_id, cumulative_filled_qty)

  This means each unique (order_id, filled_qty) pair fires exactly once.
  When Kite reports qty=200 filled, then 300 filled (two partial fills), both
  events propagate to the position tracker with the correct incremental qty,
  keeping bot state accurate under real-market partial-fill conditions.

Failure modes fixed:
  - Position size mismatch (bot thought 500 shares; only 300 filled)
  - P&L distortion from phantom full-fill assumption
  - Risk engine misfires (sizing next order against wrong current exposure)
"""

import logging
import time
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)

ORDER_TIMEOUT_SEC  = 60
POLL_INTERVAL_SEC  = 3


def wait_for_fill(order_id: str, symbol: str, side: str,
                  timeout_sec: int = ORDER_TIMEOUT_SEC) -> dict:
    """
    Poll Kite until the order is COMPLETE or REJECTED, or timeout is hit.

    Returns:
      {
        "filled":            True/False,
        "fill_price":        float or None,
        "filled_qty":        int,           ← actual filled quantity
        "status":            "COMPLETE" | "REJECTED" | "TIMEOUT" | "CANCELLED",
        "message":           str,
      }
    """
    from data_engine import get_kite
    from alerts import alert_order_unfilled, alert_circuit_breaker

    kite     = get_kite()
    start    = time.time()
    alerted  = False

    logger.info(f"Tracking order {order_id} ({side} {symbol})...")

    while True:
        elapsed = int(time.time() - start)
        try:
            orders = kite.orders()
            order  = next((o for o in orders if str(o["order_id"]) == str(order_id)), None)

            if order is None:
                logger.warning(f"Order {order_id} not found in order book")
                time.sleep(POLL_INTERVAL_SEC)
                continue

            status      = order.get("status", "").upper()
            filled_qty  = int(order.get("filled_quantity", 0))
            logger.debug(f"  [{elapsed}s] {order_id} status: {status} filled_qty={filled_qty}")

            if status == "COMPLETE":
                fill_price = float(order.get("average_price") or order.get("price") or 0)
                logger.info(f"✅ Order {order_id} FILLED @ ₹{fill_price:.2f} qty={filled_qty} ({elapsed}s)")
                return {
                    "filled":     True,
                    "fill_price": fill_price,
                    "filled_qty": filled_qty,
                    "status":     "COMPLETE",
                    "message":    f"Filled @ ₹{fill_price:.2f} qty={filled_qty} in {elapsed}s",
                }

            elif status in ("REJECTED", "CANCELLED"):
                msg = order.get("status_message", "No reason given")
                logger.error(f"❌ Order {order_id} {status}: {msg}")
                return {
                    "filled":     False,
                    "fill_price": None,
                    "filled_qty": filled_qty,
                    "status":     status,
                    "message":    msg,
                }

            if elapsed >= timeout_sec:
                if not alerted:
                    pending_qty = order.get("pending_quantity", 0)
                    if pending_qty > 0 and side == "SELL":
                        alert_circuit_breaker(symbol, "LOWER")
                    elif pending_qty > 0 and side == "BUY":
                        alert_circuit_breaker(symbol, "UPPER")
                    alert_order_unfilled(symbol, str(order_id), side, elapsed)
                    alerted = True
                return {
                    "filled":     False,
                    "fill_price": None,
                    "filled_qty": filled_qty,
                    "status":     "TIMEOUT",
                    "message":    f"Still open after {elapsed}s — check Kite manually",
                }

        except Exception as e:
            logger.warning(f"Order poll error: {e}")

        time.sleep(POLL_INTERVAL_SEC)


def check_order_status(order_id: str, symbol: str, side: str) -> dict | None:
    """
    Non-blocking single poll of an order's current status.
    Used by async_execution.OrderCallbackTracker background thread.

    v22: Returns result for BOTH terminal (COMPLETE) AND partial-fill (OPEN with
    some filled qty > 0). This allows incremental position tracking under
    partial fills instead of waiting for full COMPLETE status.

    Returns:
        dict with filled/status/fill_price/filled_qty   if terminal or has new fills
        None                                            if still pending with 0 fills
    """
    try:
        from data_engine import get_kite
        kite   = get_kite()
        orders = kite.orders()
        order  = next((o for o in orders if str(o["order_id"]) == str(order_id)), None)

        if order is None:
            logger.debug(f"check_order_status: {order_id} not found in order book")
            return None

        status     = order.get("status", "").upper()
        filled_qty = int(order.get("filled_quantity", 0))

        if status == "COMPLETE":
            fill_price = float(order.get("average_price") or order.get("price") or 0)
            return {"filled": True, "status": "COMPLETE",
                    "order_id": order_id, "fill_price": fill_price,
                    "filled_qty": filled_qty}

        if status in ("REJECTED", "CANCELLED"):
            return {"filled": False, "status": status, "order_id": order_id,
                    "fill_price": None, "filled_qty": filled_qty,
                    "message": order.get("status_message", "No reason given")}

        # v22 NEW: OPEN with partial fill already received — report it
        if status == "OPEN" and filled_qty > 0:
            fill_price = float(order.get("average_price") or 0)
            return {"filled": False, "status": "PARTIAL",
                    "order_id": order_id, "fill_price": fill_price,
                    "filled_qty": filled_qty}

        # Truly still pending: OPEN with 0 fills, AMO REQ, TRIGGER PENDING, etc.
        return None

    except Exception as e:
        logger.debug(f"check_order_status poll error [{order_id}]: {e}")
        return None


def get_actual_fill_price(order_id: str) -> Optional[float]:
    """Quick lookup of fill price for a completed order."""
    try:
        from data_engine import get_kite
        orders = get_kite().orders()
        order  = next((o for o in orders if str(o["order_id"]) == str(order_id)), None)
        if order and order.get("status", "").upper() == "COMPLETE":
            return float(order.get("average_price") or 0) or None
    except Exception as e:
        logger.warning(f"Could not get fill price for {order_id}: {e}")
    return None
