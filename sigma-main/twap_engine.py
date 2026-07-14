"""
twap_engine.py — Adaptive VWAP/TWAP Execution with File-Based Lock

Upgrades from fixed-slice TWAP to volume-adaptive execution:

  1. FILE-BASED LOCK: Before any trade, acquires locks/<TICKER>.lock to
     prevent double-entry from concurrent scan/TWAP threads.

  2. ADAPTIVE VWAP: Each slice quantity is capped at 10% of the last
     minute's traded volume. If liquidity disappears, slices shrink
     automatically — protecting against sweeping the book.

  3. IMPLEMENTATION SHORTFALL TRACKING: Records intended entry price vs
     actual TWAP fill price. Saved to logs/shortfall_<date>.csv for
     post-trade alpha audit.

  4. NSE OPENING FILTER: Execution is blocked between 9:15–9:25 AM to
     avoid volatile opening noise. Signals are calculated but orders
     wait until 9:25 AM for cleaner fills.

Configuration (config.py):
  TWAP_ENABLED            = True
  TWAP_SLICES             = 5       # max slices (adaptive may use fewer)
  TWAP_INTERVAL_SEC       = 60      # one slice per minute
  TWAP_MIN_QTY            = 10      # below this → single market order
  TWAP_LIMIT_BUFFER       = 0.002   # limit = LTP × (1 + 0.2%) for BUY
  TWAP_VWAP_VOL_CAP_PCT   = 0.10    # slice ≤ 10% of last-minute volume
  NSE_OPEN_WAIT_MINUTES   = 10      # skip 9:15–9:25 opening noise
"""

import csv
import fcntl
import logging
import os
import time
import threading
from datetime import datetime, date
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, Future   # v36 fix: was missing, caused NameError in get_twap_pool() / submit_twap()

import config

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Lock directory
# ─────────────────────────────────────────────────────────────
_LOCK_DIR = os.path.join(os.path.dirname(__file__), "locks")
os.makedirs(_LOCK_DIR, exist_ok=True)

_SHORTFALL_DIR = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(_SHORTFALL_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# File-Based Lock — prevents double-entry per ticker
# ─────────────────────────────────────────────────────────────

class TickerLock:
    """
    Exclusive file lock for a given ticker symbol.
    Ensures only one TWAP thread can execute for a given ticker at a time.

    Usage:
        with TickerLock("TCS") as locked:
            if not locked:
                logger.warning("TCS already being traded — skipping")
                return
            # ... execute trade ...
    """

    def __init__(self, symbol: str):
        self.symbol   = symbol
        self.lock_path = os.path.join(_LOCK_DIR, f"{symbol}.lock")
        self._fh       = None
        self.acquired  = False

    def __enter__(self):
        try:
            self._fh = open(self.lock_path, "w")
            # Non-blocking exclusive lock — fails immediately if held
            fcntl.flock(self._fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._fh.write(f"pid={os.getpid()} ts={datetime.now().isoformat()}")
            self._fh.flush()
            self.acquired = True
            logger.debug(f"Lock acquired: {self.symbol}")
        except (IOError, OSError):
            self.acquired = False
            logger.warning(
                f"⚠️  Lock BUSY for {self.symbol} — another thread is executing. "
                f"Skipping to prevent double-entry."
            )
        return self.acquired

    def __exit__(self, *_):
        if self._fh:
            try:
                fcntl.flock(self._fh, fcntl.LOCK_UN)
                self._fh.close()
                if os.path.exists(self.lock_path):
                    os.remove(self.lock_path)
            except Exception as e:
                logger.debug(f"Lock release error ({self.symbol}): {e}")
        logger.debug(f"Lock released: {self.symbol}")


# ─────────────────────────────────────────────────────────────
# NSE Opening Noise Filter
# ─────────────────────────────────────────────────────────────

def _is_in_opening_window() -> bool:
    """
    Returns True if current time is in the 9:15–9:25 AM opening noise window.
    The bot calculates signals but blocks execution until 9:25 AM for cleaner fills.
    """
    now = datetime.now()
    wait_minutes = getattr(config, "NSE_OPEN_WAIT_MINUTES", 10)
    open_hour, open_min = 9, 15
    cutoff_min = open_min + wait_minutes  # default 9:25
    return now.hour == open_hour and open_min <= now.minute < cutoff_min


# ─────────────────────────────────────────────────────────────
# Adaptive Volume Cap (VWAP logic)
# ─────────────────────────────────────────────────────────────

def _get_volume_cap(symbol: str) -> Optional[int]:
    """
    Fetch last-minute traded volume and return the VWAP slice cap:
    slice quantity must not exceed TWAP_VWAP_VOL_CAP_PCT (default 10%) of that volume.
    Returns None if volume data unavailable (fallback: no cap applied).
    """
    vol_cap_pct = getattr(config, "TWAP_VWAP_VOL_CAP_PCT", 0.10)
    try:
        from ticker_engine import get_last_tick
        tick = get_last_tick(symbol)
        if tick:
            vol = tick.get("volume", 0) or tick.get("last_quantity", 0)
            if vol and vol > 0:
                cap = max(1, int(vol * vol_cap_pct))
                logger.debug(f"VWAP cap for {symbol}: {cap} shares (10% of vol={vol})")
                return cap
    except Exception:
        pass

    try:
        from data_engine import get_quotes_bulk
        q = get_quotes_bulk([symbol])
        if symbol in q:
            vol = q[symbol].get("volume", 0)
            if vol and vol > 0:
                # REST volume is full-day; estimate last-minute as vol/390 trading minutes
                est_min_vol = max(10, int(vol / 390))
                cap = max(1, int(est_min_vol * vol_cap_pct))
                logger.debug(f"VWAP cap (REST fallback) for {symbol}: {cap} shares")
                return cap
    except Exception:
        pass

    return None


# ─────────────────────────────────────────────────────────────
# Implementation Shortfall Recorder
# ─────────────────────────────────────────────────────────────

def _record_shortfall(symbol: str, side: str, intended_price: float,
                       actual_price: float, qty: int):
    """
    Record Implementation Shortfall = actual fill price − intended entry price.
    Positive shortfall on BUY = slippage cost. Negative = favourable fill.
    Saved to logs/shortfall_YYYY-MM-DD.csv for post-trade alpha audit.
    """
    try:
        import csv
        from datetime import date
        shortfall_bps = 0.0
        if intended_price > 0:
            shortfall_bps = ((actual_price - intended_price) / intended_price) * 10000
            if side == "SELL":
                shortfall_bps = -shortfall_bps

        today  = date.today().isoformat()
        fpath  = os.path.join(_SHORTFALL_DIR, f"shortfall_{today}.csv")
        is_new = not os.path.exists(fpath)

        with open(fpath, "a", newline="") as f:
            w = csv.writer(f)
            if is_new:
                w.writerow(["timestamp", "symbol", "side", "qty",
                             "intended_price", "actual_price", "shortfall_bps"])
            w.writerow([
                datetime.now().strftime("%H:%M:%S"),
                symbol, side, qty,
                round(intended_price, 2),
                round(actual_price, 2),
                round(shortfall_bps, 2),
            ])
        logger.info(
            f"📊 Implementation shortfall {symbol} {side}: "
            f"intended=₹{intended_price:.2f} actual=₹{actual_price:.2f} "
            f"shortfall={shortfall_bps:+.1f}bps"
        )
    except Exception as e:
        logger.debug(f"Shortfall record error: {e}")


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _get_limit_price(symbol: str, side: str) -> float:
    """
    Get current bid (for SELL) or ask (for BUY) from WebSocket ticks.
    Falls back to LTP + buffer if WebSocket not streaming.

    BUY  → limit slightly above ask to guarantee fill
    SELL → limit slightly below bid to guarantee fill
    """
    try:
        from ticker_engine import get_last_tick
        tick = get_last_tick(symbol)
        if tick:
            if side == "BUY":
                ask = tick.get("ask", 0.0)
                ltp = tick.get("ltp", 0.0)
                price = ask if ask > 0 else ltp * (1 + config.TWAP_LIMIT_BUFFER)
            else:
                bid = tick.get("bid", 0.0)
                ltp = tick.get("ltp", 0.0)
                price = bid if bid > 0 else ltp * (1 - config.TWAP_LIMIT_BUFFER)
            return round(price, 2)
    except Exception:
        pass

    # Fall back to REST quote
    try:
        from data_engine import get_quotes_bulk
        q = get_quotes_bulk([symbol])
        if symbol in q:
            ltp = q[symbol]["ltp"]
            buf = config.TWAP_LIMIT_BUFFER
            return round(ltp * (1 + buf) if side == "BUY" else ltp * (1 - buf), 2)
    except Exception as e:
        logger.error(f"Could not get price for {symbol}: {e}")

    return 0.0


# ─────────────────────────────────────────────────────────────
# Smart Order Routing (SOR)
# ─────────────────────────────────────────────────────────────

# Config knobs (set in config.py):
#   SOR_ENABLED               = False  # master switch
#   SOR_MIN_IMPROVEMENT_PCT   = 0.0005 # 0.05% min price improvement to reroute

def _sor_best_exchange(symbol: str, side: str, fallback_price: float) -> tuple[str, float]:
    """
    Quote NSE and BSE for the current symbol and return the exchange + price
    that offers better execution for the given side.

    BUY  → lower ask price is better
    SELL → higher bid price is better

    Falls back to (config.EXCHANGE, fallback_price) on any error.

    Config:
      SOR_ENABLED             : bool  — must be True for routing to activate
      SOR_MIN_IMPROVEMENT_PCT : float — minimum relative improvement to reroute
                                        (default 0.0005 = 0.05%)
    """
    min_improvement = getattr(config, "SOR_MIN_IMPROVEMENT_PCT", 0.0005)

    try:
        from data_engine import get_kite
        kite = get_kite()

        nse_sym = f"NSE:{symbol}"
        bse_sym = f"BSE:{symbol}"

        quotes = kite.quote([nse_sym, bse_sym])

        def _get_price(q: dict) -> float:
            if side == "BUY":
                return q.get("depth", {}).get("sell", [{}])[0].get("price", 0.0) or q.get("last_price", 0.0)
            else:
                return q.get("depth", {}).get("buy", [{}])[0].get("price", 0.0) or q.get("last_price", 0.0)

        nse_q = quotes.get(nse_sym, {})
        bse_q = quotes.get(bse_sym, {})

        nse_price = _get_price(nse_q)
        bse_price = _get_price(bse_q)

        if nse_price <= 0 and bse_price <= 0:
            return config.EXCHANGE, fallback_price

        # Pick best price — for BUY lower is better, for SELL higher is better
        if side == "BUY":
            if bse_price > 0 and nse_price > 0:
                improvement = (nse_price - bse_price) / nse_price
                if improvement >= min_improvement:
                    logger.info(
                        f"SOR: routing {symbol} BUY to BSE "
                        f"(BSE ask=₹{bse_price:.2f} vs NSE ask=₹{nse_price:.2f}, "
                        f"improvement={improvement:.4%})"
                    )
                    return "BSE", round(bse_price, 2)
            best_price = bse_price if (bse_price > 0 and (nse_price <= 0 or bse_price < nse_price)) else nse_price
            best_exch  = "BSE" if best_price == bse_price else "NSE"
        else:  # SELL
            if bse_price > 0 and nse_price > 0:
                improvement = (bse_price - nse_price) / nse_price
                if improvement >= min_improvement:
                    logger.info(
                        f"SOR: routing {symbol} SELL to BSE "
                        f"(BSE bid=₹{bse_price:.2f} vs NSE bid=₹{nse_price:.2f}, "
                        f"improvement={improvement:.4%})"
                    )
                    return "BSE", round(bse_price, 2)
            best_price = bse_price if (bse_price > 0 and (nse_price <= 0 or bse_price > nse_price)) else nse_price
            best_exch  = "BSE" if best_price == bse_price else "NSE"

        if best_price > 0:
            return best_exch, round(best_price, 2)

    except Exception as e:
        logger.debug(f"SOR quote failed for {symbol}: {e} — using default exchange")

    return config.EXCHANGE, fallback_price


def _place_child_order(symbol: str, side: str, qty: int,
                        limit_price: float, slice_num: int,
                        total_slices: int) -> Optional[str]:
    """
    Place one LIMIT child order via broker_router (primary=Kite, failover=Upstox).
    Returns order_id or None on total failure.
    """
    from broker_router import OrderRequest, place_order, BrokerFailoverExhausted

    # Smart Order Routing exchange selection (unchanged)
    sor_enabled = getattr(config, "SOR_ENABLED", False)
    if sor_enabled:
        routed_exchange, routed_price = _sor_best_exchange(symbol, side, limit_price)
    else:
        routed_exchange = config.EXCHANGE
        routed_price    = limit_price

    req = OrderRequest(
        symbol     = symbol,
        side       = side,
        qty        = qty,
        price      = routed_price,
        order_type = "LIMIT",
        product    = config.PRODUCT,
        exchange   = routed_exchange,
        tag        = f"TWAP_{slice_num}of{total_slices}",
    )

    try:
        result = place_order(req)
        if result.ok:
            logger.info(
                f"TWAP slice {slice_num}/{total_slices}: {side} {symbol} "
                f"×{qty} @ ₹{routed_price} via {result.broker_used} "
                f"→ order_id={result.order_id} ({result.latency_ms:.0f}ms)"
            )
            return result.order_id
        else:
            logger.error(
                f"TWAP child order failed (slice {slice_num}): {result.reason}"
            )
            return None
    except BrokerFailoverExhausted as e:
        logger.error(f"Both brokers failed for {symbol} slice {slice_num}: {e}")
        return None
    except Exception as e:
        logger.error(f"TWAP child order unexpected error (slice {slice_num}): {e}")
        return None


# ─────────────────────────────────────────────────────────────
# TWAP Execution
# ─────────────────────────────────────────────────────────────

class TWAPResult:
    """Result of a TWAP execution — aggregated across all slices."""
    def __init__(self):
        self.filled_qty:   int   = 0
        self.total_qty:    int   = 0
        self.avg_price:    float = 0.0
        self.order_ids:    list  = []
        self.fill_prices:  list  = []
        self.slices_done:  int   = 0
        self.slices_total: int   = 0
        self.ok:           bool  = False
        self.reason:       str   = ""

    def __repr__(self):
        return (
            f"TWAPResult(ok={self.ok} filled={self.filled_qty}/{self.total_qty} "
            f"avg=₹{self.avg_price:.2f} slices={self.slices_done}/{self.slices_total})"
        )


def execute_twap(symbol: str, side: str, total_qty: int,
                  intended_price: float = 0.0,
                  on_slice_filled=None,
                  ac_schedule: list = None) -> TWAPResult:
    """
    Execute an adaptive VWAP/TWAP order with file-based lock to prevent double-entry.

    Args:
        symbol          : NSE tradingsymbol e.g. "TCS"
        side            : "BUY" or "SELL"
        total_qty       : total shares to buy/sell
        intended_price  : signal price at decision time (for shortfall tracking)
        on_slice_filled : optional callback(slice_num, fill_price, fill_qty)

    Returns TWAPResult with aggregated fill info.

    Enhancements vs v6:
      - File lock prevents concurrent TWAP threads for the same ticker
      - NSE 9:15-9:25 AM opening window blocked for cleaner fills
      - Each slice is volume-capped (≤ 10% of last-minute traded volume)
      - Implementation shortfall logged to logs/shortfall_YYYY-MM-DD.csv
    """
    result = TWAPResult()
    result.total_qty    = total_qty
    result.slices_total = config.TWAP_SLICES

    # ── Fix 1: NSE Opening Noise Filter ──────────────────────
    if _is_in_opening_window():
        wait_mins = getattr(config, "NSE_OPEN_WAIT_MINUTES", 10)
        msg = (
            f"⏸  {symbol} {side} blocked: in 9:15–9:{15+wait_mins:02d} opening window. "
            f"Execution will start at 9:{15+wait_mins:02d} for cleaner fills."
        )
        logger.info(msg)
        result.reason = msg
        result.ok     = False
        return result

    # ── Fix 1: File-Based Lock — prevent double-entry ────────
    with TickerLock(symbol) as acquired:
        if not acquired:
            result.reason = f"Lock busy — {symbol} already being traded. Skipped."
            result.ok     = False
            return result

        return _execute_twap_locked(
            symbol, side, total_qty, intended_price, on_slice_filled, result,
            ac_schedule=ac_schedule,
        )


def _execute_twap_locked(symbol: str, side: str, total_qty: int,
                           intended_price: float, on_slice_filled,
                           result: TWAPResult,
                           ac_schedule: list = None) -> TWAPResult:
    """Inner TWAP execution — called only while holding the ticker lock."""

    # Skip TWAP for tiny orders
    if total_qty < config.TWAP_MIN_QTY:
        logger.info(
            f"TWAP: qty={total_qty} < TWAP_MIN_QTY={config.TWAP_MIN_QTY} "
            f"— using single market order"
        )
        r = _single_order_fallback(symbol, side, total_qty, result)
        # Record shortfall even for single-order fallback
        if r.ok and intended_price > 0:
            _record_shortfall(symbol, side, intended_price, r.avg_price, total_qty)
        return r

    # ── v26 Fix 1: Unified A-C × VWAP hybrid schedule (single path) ──
    #
    # v25 had TWO separate paths (A-C OR VWAP), causing inconsistent
    # behaviour depending on whether pretrade_model returned a schedule.
    #
    # v26 multiplies both weight vectors element-wise, then renormalises:
    #   A-C weights  = geometric decay (front-loaded for permanent impact)
    #   VWAP weights = time-of-day liquidity (U-curve, open/close > midday)
    #   Hybrid       = A-C * VWAP / sum(A-C * VWAP)
    #
    # One code path, no fallback bifurcation.

    try:
        import math as _math
        from vwap_curve import get_volume_fractions
        from datetime import datetime as _dt

        n_slices     = config.TWAP_SLICES
        interval_sec = config.TWAP_INTERVAL_SEC
        start_time   = _dt.now().time()

        # --- A-C weights ---
        if ac_schedule and isinstance(ac_schedule, list) and len(ac_schedule) > 0:
            raw_ac   = [float(s["qty"] if isinstance(s, dict) else s) for s in ac_schedule]
            raw_ac   = [max(0.0, q) for q in raw_ac]
            n_slices = len(raw_ac)
            ac_src   = "provided"
        else:
            kappa  = getattr(config, "AC_RISK_AVERSION", 1e-6)
            lam    = max(0.05, min(0.5, _math.log(1 + kappa * 1e8)))
            raw_ac = [_math.exp(-lam * k) for k in range(n_slices)]
            ac_src = "computed"

        total_ac   = sum(raw_ac) or 1.0
        ac_weights = [w / total_ac for w in raw_ac]

        # --- VWAP weights (time-of-day liquidity) ---
        vwap_weights = get_volume_fractions(
            symbol, n_slices,
            start_time=start_time,
            interval_sec=interval_sec,
        )

        # --- Hybrid: element-wise product, renormalised ---
        hybrid_raw     = [a * v for a, v in zip(ac_weights, vwap_weights)]
        total_h        = sum(hybrid_raw) or 1.0
        hybrid_weights = [w / total_h for w in hybrid_raw]

        # Convert weights to integer quantities
        slice_qtys = []
        remaining  = total_qty
        for i, w in enumerate(hybrid_weights):
            if i == n_slices - 1:
                slice_qtys.append(max(0, remaining))
            else:
                q = max(1, round(total_qty * w))
                q = min(q, remaining)
                slice_qtys.append(q)
                remaining -= q
        slice_qtys = [q for q in slice_qtys if q > 0]

        logger.info(
            f"TWAP hybrid [{symbol}]: {slice_qtys} "
            f"(A-C {ac_src} x VWAP, interval={interval_sec}s)"
        )

    except Exception as _sched_err:
        logger.warning(f"TWAP schedule failed ({_sched_err}), using uniform")
        base_qty   = total_qty // config.TWAP_SLICES
        remainder  = total_qty % config.TWAP_SLICES
        slice_qtys = [base_qty] * config.TWAP_SLICES
        slice_qtys[-1] += remainder

    # Reactive safety overlay -- defence against sudden liquidity collapse
    vol_cap = _get_volume_cap(symbol)
    if vol_cap is not None:
        adjusted  = []
        remaining = total_qty
        for sq in slice_qtys:
            capped = min(sq, vol_cap, remaining)
            adjusted.append(max(1, capped))
            remaining -= adjusted[-1]
        while remaining > 0:
            extra = min(remaining, vol_cap or remaining)
            adjusted.append(extra)
            remaining -= extra
        new_qtys = [q for q in adjusted if q > 0]
        if new_qtys != slice_qtys:
            logger.debug(f"Reactive overlay [{symbol}]: {slice_qtys}->{new_qtys}")
        slice_qtys = new_qtys
    else:
        logger.info(
            f"TWAP hybrid START: {side} {symbol} x{total_qty} "
            f"in {len(slice_qtys)} slices x {config.TWAP_INTERVAL_SEC}s"
        )
    result.slices_total = len(slice_qtys)

    from order_tracker import wait_for_fill
    total_value = 0.0

    for i, qty in enumerate(slice_qtys, 1):
        slice_start = time.time()

        limit_price = _get_limit_price(symbol, side)
        if limit_price <= 0:
            logger.error(f"TWAP slice {i}: could not get valid price — aborting TWAP")
            result.reason = "Price fetch failed mid-TWAP"
            break

        order_id = _place_child_order(symbol, side, qty, limit_price, i, len(slice_qtys))
        if order_id is None:
            logger.error(f"TWAP slice {i}: order placement failed")
            result.reason = "Child order placement failed"
            continue

        fill = wait_for_fill(order_id, symbol, side,
                              timeout_sec=config.TWAP_INTERVAL_SEC - 5)

        if fill["filled"]:
            fp = fill["fill_price"]
            result.filled_qty  += qty
            result.order_ids.append(order_id)
            result.fill_prices.append(fp)
            result.slices_done += 1
            total_value        += fp * qty
            if on_slice_filled:
                on_slice_filled(i, fp, qty)
            logger.info(f"TWAP slice {i}/{len(slice_qtys)}: filled ×{qty} @ ₹{fp:.2f}")
        else:
            logger.warning(f"TWAP slice {i}: unfilled — {fill['message']}")

        if i < len(slice_qtys):
            elapsed = time.time() - slice_start
            wait    = max(0, config.TWAP_INTERVAL_SEC - elapsed)
            if wait > 0:
                time.sleep(wait)

    # Compute weighted average fill price
    if result.filled_qty > 0:
        result.avg_price = round(total_value / result.filled_qty, 2)
        result.ok        = (result.filled_qty == total_qty)
        if not result.ok:
            result.reason = (
                f"Partial fill: {result.filled_qty}/{total_qty} shares. "
                f"Check Kite for unfilled slices."
            )
        # ── Fix 5: Record Implementation Shortfall ───────────
        if intended_price > 0:
            _record_shortfall(symbol, side, intended_price, result.avg_price, result.filled_qty)
    else:
        result.ok     = False
        result.reason = result.reason or "No slices filled"

    logger.info(f"TWAP COMPLETE: {result}")
    return result


def _single_order_fallback(symbol: str, side: str, qty: int,
                             result: TWAPResult) -> TWAPResult:
    """Place a single market order (used for small qty or TWAP disabled)."""
    try:
        from data_engine import get_kite
        from order_tracker import wait_for_fill
        kite = get_kite()
        tx   = kite.TRANSACTION_TYPE_BUY if side == "BUY" else kite.TRANSACTION_TYPE_SELL
        oid  = kite.place_order(
            variety=kite.VARIETY_REGULAR, exchange=config.EXCHANGE,
            tradingsymbol=symbol, transaction_type=tx,
            quantity=qty, product=config.PRODUCT,
            order_type=kite.ORDER_TYPE_MARKET,
        )
        fill = wait_for_fill(str(oid), symbol, side)
        if fill["filled"]:
            result.filled_qty   = qty
            result.avg_price    = fill["fill_price"]
            result.order_ids    = [str(oid)]
            result.fill_prices  = [fill["fill_price"]]
            result.slices_done  = 1
            result.ok           = True
        else:
            result.reason = fill["message"]
    except Exception as e:
        result.reason = str(e)
    return result


# ─────────────────────────────────────────────────────────────
# Non-blocking wrapper (fire and forget in background thread)
# ─────────────────────────────────────────────────────────────

def execute_twap_async(symbol: str, side: str, total_qty: int,
                        intended_price: float = 0.0,
                        on_complete=None) -> threading.Thread:
    """
    Run TWAP in a background thread. Returns the Thread object.
    The file-based lock inside execute_twap prevents double-entry even from async calls.

    on_complete: optional callback(TWAPResult) called when all slices done.

    ── v23 CONCURRENCY WARNING ──────────────────────────────────────────────────
    DO NOT call this function from inside a ThreadPoolExecutor worker (i.e. from
    within the scan_symbols() pool).  Spawning a raw daemon thread from inside an
    executor task creates two uncoordinated thread pools with no shared lifecycle:
      • The executor pool has a bounded size and clean shutdown semantics.
      • Daemon threads spawned here are invisible to the executor, cannot be
        cancelled on shutdown, and can hold broker connections open after the
        scan loop has already moved on to the next cycle.
      • Under load (fast market, many signals) this produces non-deterministic
        interleaving between scan-cycle writes and TWAP slice placements.

    PREFERRED PATTERNS:
      1. Synchronous (within executor worker):
             result = execute_twap(symbol, side, qty, intended_price)
         The file-based TickerLock already prevents duplicate execution.

      2. Dedicated TWAP thread pool (module-level, bounded):
             _TWAP_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="twap")
             future = _TWAP_POOL.submit(execute_twap, symbol, side, qty, price)

    This function is retained for backward compatibility with external callers
    (e.g. dashboard_server.py manual order buttons) that run OUTSIDE the scan loop.
    ─────────────────────────────────────────────────────────────────────────────
    """
    def _run():
        result = execute_twap(symbol, side, total_qty, intended_price=intended_price)
        if on_complete:
            on_complete(result)

    t = threading.Thread(target=_run, name=f"TWAP-{side}-{symbol}", daemon=True)
    t.start()
    return t


# ── Module-level bounded TWAP pool for callers outside the scan loop ──────────
# Use this instead of execute_twap_async() when you need fire-and-forget
# semantics but want proper lifecycle management.
# Max 4 concurrent TWAP executions — prevents broker rate limit exhaustion.
_TWAP_POOL: "ThreadPoolExecutor | None" = None


def get_twap_pool() -> "ThreadPoolExecutor":
    """Return the shared bounded TWAP executor, creating it on first call."""
    global _TWAP_POOL
    if _TWAP_POOL is None or _TWAP_POOL._shutdown:
        _TWAP_POOL = ThreadPoolExecutor(
            max_workers=getattr(config, "TWAP_POOL_MAX_WORKERS", 4),
            thread_name_prefix="twap",
        )
    return _TWAP_POOL


def submit_twap(symbol: str, side: str, total_qty: int,
                intended_price: float = 0.0,
                on_complete=None) -> "Future":
    """
    Submit a TWAP execution to the shared bounded thread pool.
    Preferred over execute_twap_async() for all out-of-scan-loop callers.
    Returns a concurrent.futures.Future — caller can check .done() or .result().
    """
    def _run():
        result = execute_twap(symbol, side, total_qty, intended_price=intended_price)
        if on_complete:
            on_complete(result)
        return result

    return get_twap_pool().submit(_run)


# ── v36 BUG-FIX: run_twap alias ──────────────────────────────────────────────
# smart_route() in execution_engine.py imports `run_twap` from this module.
# The canonical function is execute_twap() which returns a TWAPResult dataclass.
# smart_route() expects a plain dict with keys: ok, fill_price, filled_qty, order_id.
# This adapter converts TWAPResult → dict and matches the execute_twap() signature.
def run_twap(
    symbol:    str,
    side:      str,
    total_qty: int,
    ltp:       float,
    tag:       str = "",
) -> dict:
    """
    Adapter around execute_twap() for use by execution_engine.smart_route().

    Runs a synchronous TWAP schedule and converts TWAPResult → plain dict.

    Returns
    -------
    dict with keys: ok, fill_price, filled_qty, order_id, method
    """
    result: TWAPResult = execute_twap(
        symbol=symbol,
        side=side,
        total_qty=total_qty,
        intended_price=ltp,
    )
    return {
        "ok":          result.ok,
        "fill_price":  result.avg_price,
        "filled_qty":  result.filled_qty,
        "order_id":    result.order_ids[0] if result.order_ids else "",
        "method":      "TWAP",
        "reason":      result.reason,
    }
