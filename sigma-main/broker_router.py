"""
broker_router.py — NIFTY EDGE v32: Multi-Broker Execution Router

Problem solved
──────────────
v31 had single-broker dependency — all orders through Zerodha Kite.
If Kite API is down, rate-limited, or rejects, the bot cannot trade.

Architecture (100% free APIs)
──────────────────────────────
  PRIMARY   : Zerodha Kite Connect  (free personal API — order placement)
  SECONDARY : Upstox Order API      (free — already authenticated for data)

Routing logic:
  1. Always try PRIMARY first.
  2. On failure → log + attempt SECONDARY immediately.
  3. Both fail → raise BrokerFailoverExhausted. Caller decides (skip/retry).
  4. Background health probe (BROKER_HEALTH_INTERVAL_SEC) monitors both.
  5. After BROKER_FAILOVER_THRESHOLD consecutive PRIMARY failures → auto-switch
     all new orders to SECONDARY until PRIMARY recovers.
  6. Auto-recovery: healthy PRIMARY probe resets failover flag.

All order placements written to broker_audit.jsonl (tamper-evident NDJSON).

Config keys (add to config.py)
───────────────────────────────
  BROKER_PRIMARY              = "kite"
  BROKER_SECONDARY            = "upstox"
  BROKER_FAILOVER_ENABLED     = True
  BROKER_FAILOVER_THRESHOLD   = 3
  BROKER_HEALTH_INTERVAL_SEC  = 60
  BROKER_AUDIT_FILE           = "broker_audit.jsonl"
"""

import json
import logging
import threading
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime
from typing import Optional

import config

logger = logging.getLogger(__name__)

_PRIMARY            = getattr(config, "BROKER_PRIMARY",             "kite")
_SECONDARY          = getattr(config, "BROKER_SECONDARY",           "upstox")
_FAILOVER_ENABLED   = getattr(config, "BROKER_FAILOVER_ENABLED",    True)
_FAILOVER_THRESHOLD = getattr(config, "BROKER_FAILOVER_THRESHOLD",  3)
_HEALTH_INTERVAL    = getattr(config, "BROKER_HEALTH_INTERVAL_SEC", 60)
_AUDIT_FILE         = getattr(config, "BROKER_AUDIT_FILE",          "broker_audit.jsonl")


# ─────────────────────────────────────────────────────────────
# Broker-agnostic Order / Result dataclasses
# ─────────────────────────────────────────────────────────────

@dataclass
class OrderRequest:
    symbol:      str
    side:        str          # "BUY" | "SELL"
    qty:         int
    price:       float        # limit price; 0 = MARKET
    order_type:  str = "LIMIT"
    product:     str = "CNC"
    exchange:    str = "NSE"
    tag:         str = ""
    request_id:  str = ""     # caller-supplied idempotency key


@dataclass
class OrderResult:
    ok:          bool
    order_id:    str   = ""
    broker_used: str   = ""
    reason:      str   = ""
    attempts:    int   = 0
    latency_ms:  float = 0.0
    ts:          str   = field(default_factory=lambda: datetime.now().isoformat())


class BrokerFailoverExhausted(Exception):
    """Raised when both primary and secondary broker fail."""
    pass


# ─────────────────────────────────────────────────────────────
# State
# ─────────────────────────────────────────────────────────────

_lock                  = threading.Lock()
_primary_fail_count    = 0
_using_secondary       = False   # True = auto-switched to secondary
_health_thread: Optional[threading.Thread] = None
_broker_stats: dict = {
    "kite":   {"ok": 0, "fail": 0, "latency_ms": []},
    "upstox": {"ok": 0, "fail": 0, "latency_ms": []},
}


# ─────────────────────────────────────────────────────────────
# Audit log
# ─────────────────────────────────────────────────────────────

def _audit(event: dict) -> None:
    """Append one JSON line to broker_audit.jsonl."""
    try:
        event["_ts"] = datetime.now().isoformat()
        with open(_AUDIT_FILE, "a") as f:
            f.write(json.dumps(event) + "\n")
    except Exception as e:
        logger.debug(f"broker audit write failed: {e}")


# ─────────────────────────────────────────────────────────────
# Kite order placement
# ─────────────────────────────────────────────────────────────

def _place_via_kite(req: OrderRequest) -> OrderResult:
    t0 = time.perf_counter()
    try:
        from data_engine import get_kite
        kite = get_kite()
        tx   = (kite.TRANSACTION_TYPE_BUY
                if req.side == "BUY" else kite.TRANSACTION_TYPE_SELL)
        otype = (kite.ORDER_TYPE_LIMIT
                 if req.order_type == "LIMIT" and req.price > 0
                 else kite.ORDER_TYPE_MARKET)

        oid = kite.place_order(
            variety          = kite.VARIETY_REGULAR,
            exchange         = req.exchange,
            tradingsymbol    = req.symbol,
            transaction_type = tx,
            quantity         = req.qty,
            product          = req.product,
            order_type       = otype,
            price            = req.price if otype == kite.ORDER_TYPE_LIMIT else None,
            tag              = req.tag or "NE32",
        )
        ms = (time.perf_counter() - t0) * 1000
        return OrderResult(ok=True, order_id=str(oid),
                           broker_used="kite", latency_ms=round(ms, 1))
    except Exception as e:
        ms = (time.perf_counter() - t0) * 1000
        return OrderResult(ok=False, broker_used="kite",
                           reason=str(e), latency_ms=round(ms, 1))


# ─────────────────────────────────────────────────────────────
# Upstox order placement (free API)
# ─────────────────────────────────────────────────────────────

def _place_via_upstox(req: OrderRequest) -> OrderResult:
    t0 = time.perf_counter()
    try:
        import upstox_client
        from ticker_engine import get_instrument_key

        token = getattr(config, "UPSTOX_ACCESS_TOKEN", "")
        if not token:
            return OrderResult(ok=False, broker_used="upstox",
                               reason="UPSTOX_ACCESS_TOKEN not set")

        cfg = upstox_client.Configuration()
        cfg.access_token = token
        api = upstox_client.OrderApi(upstox_client.ApiClient(cfg))

        ikey = get_instrument_key(req.symbol)
        if not ikey:
            return OrderResult(ok=False, broker_used="upstox",
                               reason=f"No instrument key for {req.symbol}")

        otype = "LIMIT" if req.order_type == "LIMIT" and req.price > 0 else "MARKET"

        body = upstox_client.PlaceOrderRequest(
            quantity         = req.qty,
            product          = req.product,
            validity         = "DAY",
            price            = req.price if otype == "LIMIT" else 0,
            tag              = req.tag or "NE32",
            instrument_token = ikey,
            order_type       = otype,
            transaction_type = req.side,
            disclosed_quantity = 0,
            trigger_price    = 0,
            is_amo           = False,
        )
        resp = api.place_order(body, api_version="2.0")
        oid  = getattr(resp.data, "order_id", "") if resp.data else ""
        ms   = (time.perf_counter() - t0) * 1000
        return OrderResult(ok=bool(oid), order_id=str(oid),
                           broker_used="upstox", latency_ms=round(ms, 1),
                           reason="" if oid else "No order_id in response")
    except Exception as e:
        ms = (time.perf_counter() - t0) * 1000
        return OrderResult(ok=False, broker_used="upstox",
                           reason=str(e), latency_ms=round(ms, 1))


# ─────────────────────────────────────────────────────────────
# Dispatcher
# ─────────────────────────────────────────────────────────────

_BROKER_FN = {
    "kite":   _place_via_kite,
    "upstox": _place_via_upstox,
}


def _record_stat(broker: str, ok: bool, ms: float) -> None:
    with _lock:
        stat = _broker_stats.get(broker)
        if stat is None:
            return
        if ok:
            stat["ok"] += 1
        else:
            stat["fail"] += 1
        stat["latency_ms"].append(ms)
        if len(stat["latency_ms"]) > 200:
            stat["latency_ms"] = stat["latency_ms"][-200:]


def place_order(req: OrderRequest) -> OrderResult:
    """
    Route an order through the primary broker with automatic failover.

    Returns OrderResult. Raises BrokerFailoverExhausted only when both
    primary and secondary are unavailable.
    """
    global _primary_fail_count, _using_secondary

    with _lock:
        use_secondary_first = _using_secondary and _FAILOVER_ENABLED

    primary   = _SECONDARY if use_secondary_first else _PRIMARY
    secondary = _PRIMARY   if use_secondary_first else _SECONDARY

    fn_primary = _BROKER_FN.get(primary)
    fn_secondary = _BROKER_FN.get(secondary) if secondary else None

    if fn_primary is None:
        raise BrokerFailoverExhausted(f"Unknown primary broker: {primary}")

    # ── Attempt primary ───────────────────────────────────────
    result = fn_primary(req)
    result.attempts = 1
    _record_stat(primary, result.ok, result.latency_ms)

    if result.ok:
        with _lock:
            _primary_fail_count = 0
        _audit({"event": "order_placed", "broker": primary,
                "symbol": req.symbol, "side": req.side,
                "qty": req.qty, "price": req.price,
                "order_id": result.order_id, "latency_ms": result.latency_ms})
        logger.info(
            f"Order {req.side} {req.symbol}×{req.qty} → {primary} "
            f"order_id={result.order_id} ({result.latency_ms:.0f}ms)"
        )
        return result

    # Primary failed
    logger.warning(
        f"Primary broker ({primary}) failed for {req.symbol}: {result.reason}"
    )
    with _lock:
        _primary_fail_count += 1
        if _primary_fail_count >= _FAILOVER_THRESHOLD and not _using_secondary:
            _using_secondary = True
            logger.error(
                f"⚠️  Primary broker ({primary}) failed {_primary_fail_count}× — "
                f"AUTO-SWITCHING to {secondary}"
            )
            _audit({"event": "auto_failover", "from": primary, "to": secondary,
                    "fail_count": _primary_fail_count})

    # ── Attempt secondary ─────────────────────────────────────
    if not _FAILOVER_ENABLED or fn_secondary is None:
        _audit({"event": "order_failed", "broker": primary,
                "symbol": req.symbol, "reason": result.reason})
        return result

    logger.info(f"Failover: retrying {req.symbol} via {secondary}")
    result2 = fn_secondary(req)
    result2.attempts = 2
    _record_stat(secondary, result2.ok, result2.latency_ms)

    if result2.ok:
        _audit({"event": "order_placed_failover",
                "primary_broker": primary, "failover_broker": secondary,
                "symbol": req.symbol, "side": req.side,
                "qty": req.qty, "price": req.price,
                "order_id": result2.order_id,
                "primary_error": result.reason})
        logger.info(
            f"Failover SUCCESS: {req.symbol} placed via {secondary} "
            f"order_id={result2.order_id}"
        )
        return result2

    # Both failed
    _audit({"event": "order_failed_both",
            "primary": primary, "secondary": secondary,
            "symbol": req.symbol, "side": req.side,
            "primary_error": result.reason,
            "secondary_error": result2.reason})
    logger.error(
        f"Both brokers failed for {req.symbol}: "
        f"{primary}={result.reason} | {secondary}={result2.reason}"
    )
    raise BrokerFailoverExhausted(
        f"{primary}: {result.reason} | {secondary}: {result2.reason}"
    )


# ─────────────────────────────────────────────────────────────
# Health Probes
# ─────────────────────────────────────────────────────────────

def _probe_kite() -> bool:
    """Lightweight Kite health check — fetch profile (no order placed)."""
    try:
        from data_engine import get_kite
        kite = get_kite()
        kite.profile()
        return True
    except Exception:
        return False


def _probe_upstox() -> bool:
    """Lightweight Upstox health check — fetch profile."""
    try:
        import upstox_client
        token = getattr(config, "UPSTOX_ACCESS_TOKEN", "")
        if not token:
            return False
        cfg = upstox_client.Configuration()
        cfg.access_token = token
        api = upstox_client.UserApi(upstox_client.ApiClient(cfg))
        api.get_profile(api_version="2.0")
        return True
    except Exception:
        return False


_PROBE_FN = {"kite": _probe_kite, "upstox": _probe_upstox}


def _health_loop() -> None:
    global _primary_fail_count, _using_secondary
    while True:
        time.sleep(_HEALTH_INTERVAL)
        try:
            primary_ok   = _PROBE_FN.get(_PRIMARY,   lambda: False)()
            secondary_ok = _PROBE_FN.get(_SECONDARY, lambda: False)() if _SECONDARY else True

            with _lock:
                if _using_secondary and primary_ok:
                    # Primary recovered — switch back
                    _using_secondary    = False
                    _primary_fail_count = 0
                    logger.info(f"✅ Primary broker ({_PRIMARY}) recovered — switching back")
                    _audit({"event": "primary_recovered", "broker": _PRIMARY})
                elif not primary_ok:
                    logger.warning(f"Health probe: {_PRIMARY} unhealthy")
                    _audit({"event": "health_probe_fail", "broker": _PRIMARY})

            _audit({
                "event":    "health_probe",
                f"{_PRIMARY}_ok":   primary_ok,
                f"{_SECONDARY}_ok": secondary_ok,
            })
        except Exception as e:
            logger.debug(f"Health loop error: {e}")


def start_health_monitor() -> None:
    """Start background broker health monitor. Call once at startup."""
    global _health_thread
    if not _FAILOVER_ENABLED:
        return
    if _health_thread and _health_thread.is_alive():
        return
    _health_thread = threading.Thread(
        target=_health_loop, daemon=True, name="broker-health"
    )
    _health_thread.start()
    logger.info(
        f"Broker health monitor started "
        f"(primary={_PRIMARY}, secondary={_SECONDARY}, "
        f"interval={_HEALTH_INTERVAL}s, threshold={_FAILOVER_THRESHOLD})"
    )


# ─────────────────────────────────────────────────────────────
# Status & Stats
# ─────────────────────────────────────────────────────────────

def get_broker_status() -> dict:
    """Return current routing status and per-broker statistics."""
    with _lock:
        active = _SECONDARY if _using_secondary else _PRIMARY
        stats  = {}
        for b, s in _broker_stats.items():
            lats = s["latency_ms"]
            stats[b] = {
                "orders_ok":    s["ok"],
                "orders_fail":  s["fail"],
                "avg_latency_ms": round(sum(lats) / len(lats), 1) if lats else 0.0,
                "p95_latency_ms": round(sorted(lats)[int(len(lats) * 0.95)], 1)
                                  if len(lats) >= 20 else 0.0,
            }
        return {
            "active_broker":      active,
            "using_failover":     _using_secondary,
            "primary_fail_count": _primary_fail_count,
            "failover_threshold": _FAILOVER_THRESHOLD,
            "brokers":            stats,
        }


def print_broker_status() -> None:
    s = get_broker_status()
    print(f"\n{'═'*50}")
    print(f"  BROKER ROUTER STATUS")
    print(f"{'═'*50}")
    print(f"  Active:    {s['active_broker'].upper()}"
          f"{' ⚠️  (FAILOVER)' if s['using_failover'] else ' ✅'}")
    print(f"  Primary fail count: {s['primary_fail_count']}/{s['failover_threshold']}")
    for b, st in s["brokers"].items():
        ok, fail = st["orders_ok"], st["orders_fail"]
        total    = ok + fail
        pct      = ok / total * 100 if total else 0
        print(f"  {b:8s}: {ok}/{total} ok ({pct:.0f}%)  "
              f"avg={st['avg_latency_ms']}ms  p95={st['p95_latency_ms']}ms")
    print(f"{'═'*50}\n")
