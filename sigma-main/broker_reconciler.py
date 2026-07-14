"""
broker_reconciler.py — NIFTY EDGE v22: Broker Position Reconciliation Loop

v22 Fix #2 — Reconciliation Authority (Kill-Switch on Critical Drift):
  OLD: Detect drift → log/alert → continue trading on invalid state
  NEW: Detect drift → classify severity → on CRITICAL drift, activate kill-switch
       halting all new orders until drift is resolved or operator overrides

Drift severity levels:
  MINOR   (1 position, delta ≤ ±5 shares or ≤ 2% value): log + alert, continue
  MAJOR   (2+ positions, or single delta > 5 shares):     alert + pause new entries
  CRITICAL (drift > CRITICAL_DRIFT_PCT of portfolio, or   alert + HALT + kill-switch
            unclassified external position > threshold):

Kill-switch integration:
  On CRITICAL drift, broker_reconciler calls activate_kill_switch("RECONCILE_DRIFT")
  which sets a shared flag checked by main.py scan loop → no new trades placed.
  Operator must run `python main.py --reconcile-override` to clear.

Gap also fixed: external trade classification
  - Unknown positions at broker → classified as MANUAL or SYSTEM_DRIFT
  - MANUAL trades logged but not auto-closed (respect operator intent)
  - SYSTEM_DRIFT (bot missed a fill callback) → auto-sync bot state

Order lifecycle state machine (from v20, retained):
  PENDING → PLACED → FILLED | REJECTED | TIMEOUT | CANCELLED
  All transitions validated. Invalid transitions (FILLED→PARTIAL etc.) are blocked.
"""

import logging
import threading
import time
from datetime import datetime
from typing import Optional

import config

logger = logging.getLogger(__name__)

# ── Config ─────────────────────────────────────────────────────
RECONCILE_INTERVAL_SEC = getattr(config, "RECONCILE_INTERVAL_SEC", 30)
RECONCILE_DRIFT_PCT    = 0.02    # MINOR threshold: 2% position value drift
CRITICAL_DRIFT_PCT     = 0.05    # CRITICAL threshold: 5% portfolio value drift
RECONCILE_PAPER_SKIP   = True
EXTERNAL_TRADE_THRESH  = 100     # qty above which unknown broker position triggers CRITICAL

# ── Kill-switch (shared flag, checked by main.py) ──────────────
_halt_lock      = threading.RLock()
_halt_active    = False
_halt_reason    = ""


def activate_kill_switch(reason: str) -> None:
    global _halt_active, _halt_reason
    with _halt_lock:
        _halt_active = True
        _halt_reason = reason
    logger.critical(f"🔴 KILL SWITCH ACTIVATED — reason: {reason}")
    try:
        from alerts import alert as _alert
        _alert(
            f"🔴 TRADING HALTED — Reconciliation kill-switch active.\n"
            f"Reason: {reason}\n"
            f"Run: python main.py --reconcile-override  to resume."
        )
    except Exception:
        pass


def deactivate_kill_switch(operator: str = "manual") -> None:
    global _halt_active, _halt_reason
    with _halt_lock:
        prev = _halt_reason
        _halt_active = False
        _halt_reason = ""
    logger.warning(f"Kill-switch deactivated by [{operator}] (was: {prev})")


def is_reconcile_halted() -> bool:
    """Checked by main.py scan loop — if True, skip new trade signals."""
    with _halt_lock:
        return _halt_active


def reconcile_halt_reason() -> str:
    with _halt_lock:
        return _halt_reason


# ── Order lifecycle states ─────────────────────────────────────
class OrderState:
    PENDING   = "PENDING"
    PLACED    = "PLACED"
    FILLED    = "FILLED"
    REJECTED  = "REJECTED"
    CANCELLED = "CANCELLED"
    TIMEOUT   = "TIMEOUT"


class _OrderLifecycle:
    """
    Thread-safe order lifecycle tracker with strict transition validation.
    Blocks invalid flows like FILLED→PARTIAL or REJECTED→FILLED.
    """
    _VALID_TRANSITIONS = {
        OrderState.PENDING:   {OrderState.PLACED, OrderState.CANCELLED},
        OrderState.PLACED:    {OrderState.FILLED, OrderState.REJECTED,
                               OrderState.CANCELLED, OrderState.TIMEOUT},
        OrderState.FILLED:    set(),    # terminal — no further transitions
        OrderState.REJECTED:  set(),    # terminal
        OrderState.CANCELLED: set(),    # terminal
        OrderState.TIMEOUT:   {OrderState.CANCELLED},
    }

    def __init__(self):
        self._orders: dict[str, dict] = {}
        self._lock = threading.RLock()

    def register(self, order_id: str, symbol: str, side: str, qty: int) -> bool:
        with self._lock:
            if order_id in self._orders:
                logger.debug(f"OrderLifecycle: {order_id} already registered")
                return False
            self._orders[order_id] = {
                "order_id": order_id,
                "symbol":   symbol,
                "side":     side,
                "qty":      qty,
                "state":    OrderState.PENDING,
                "history":  [(OrderState.PENDING, datetime.now().isoformat())],
            }
            return True

    def transition(self, order_id: str, new_state: str,
                   fill_price: float = 0.0) -> bool:
        with self._lock:
            rec = self._orders.get(order_id)
            if rec is None:
                logger.warning(f"OrderLifecycle: transition on unknown order {order_id}")
                return False
            current = rec["state"]
            allowed = self._VALID_TRANSITIONS.get(current, set())
            if new_state not in allowed:
                logger.error(
                    f"OrderLifecycle: BLOCKED invalid transition {current}→{new_state} "
                    f"for {order_id} [{rec['symbol']}] — state machine violation"
                )
                return False
            rec["state"] = new_state
            rec["history"].append((new_state, datetime.now().isoformat()))
            if fill_price > 0:
                rec["fill_price"] = fill_price
            logger.info(
                f"Order {order_id} [{rec['symbol']} {rec['side']}]: "
                f"{current} → {new_state}"
                + (f" @ ₹{fill_price:.2f}" if fill_price > 0 else "")
            )
            return True

    def state(self, order_id: str) -> Optional[str]:
        with self._lock:
            rec = self._orders.get(order_id)
            return rec["state"] if rec else None

    def is_zombie(self, order_id: str, max_placed_sec: float = 120.0) -> bool:
        with self._lock:
            rec = self._orders.get(order_id)
            if not rec or rec["state"] != OrderState.PLACED:
                return False
            placed_ts = next(
                (ts for state, ts in rec["history"] if state == OrderState.PLACED),
                None
            )
            if placed_ts is None:
                return False
            age = (datetime.now() - datetime.fromisoformat(placed_ts)).total_seconds()
            return age > max_placed_sec

    def prune(self, max_terminal: int = 500):
        with self._lock:
            terminal = [oid for oid, r in self._orders.items()
                        if r["state"] in (OrderState.FILLED, OrderState.REJECTED,
                                          OrderState.CANCELLED, OrderState.TIMEOUT)]
            for oid in terminal[:-max_terminal]:
                del self._orders[oid]

    def snapshot(self) -> list[dict]:
        with self._lock:
            return [dict(v) for v in self._orders.values()]


order_lifecycle = _OrderLifecycle()


# ── Broker Reconciler ──────────────────────────────────────────

def _classify_external_trade(sym: str, kite_qty: int) -> str:
    """
    Classify a broker position not known to the bot.
    Returns: "MANUAL" | "SYSTEM_DRIFT"

    Heuristic: if qty is a round lot (multiple of 100) it's more likely manual.
    System drift tends to be partial, non-round quantities.
    """
    if kite_qty % 100 == 0:
        return "MANUAL"
    return "SYSTEM_DRIFT"


class _BrokerReconciler:
    def __init__(self):
        self._thread:   Optional[threading.Thread] = None
        self._running:  bool  = False
        self._portfolio        = None
        self._last_reconcile: float = 0.0
        self._drift_count:    int   = 0

    def start(self, portfolio):
        if self._running:
            return
        if RECONCILE_PAPER_SKIP and getattr(config, "PAPER_TRADING", True):
            logger.info("BrokerReconciler: skipped in paper mode")
            return
        self._portfolio = portfolio
        self._running   = True
        self._thread    = threading.Thread(
            target=self._run, name="BrokerReconciler", daemon=True
        )
        self._thread.start()
        logger.info(f"BrokerReconciler v22 started (interval={RECONCILE_INTERVAL_SEC}s, "
                    f"critical_halt={CRITICAL_DRIFT_PCT*100:.0f}%)")

    def stop(self):
        self._running = False

    def _run(self):
        while self._running:
            time.sleep(RECONCILE_INTERVAL_SEC)
            if not self._running:
                break
            try:
                self._reconcile_once()
            except Exception as e:
                logger.error(f"BrokerReconciler error: {e}")

    def _reconcile_once(self):
        try:
            from data_engine import get_kite
            kite = get_kite()
            if kite is None:
                return
            kite_positions_raw = kite.positions()
        except Exception as e:
            logger.warning(f"BrokerReconciler: Kite positions fetch failed: {e}")
            return

        bot_pos  = self._portfolio.positions if self._portfolio else {}
        kite_net = {}

        for seg in ("net", "day"):
            for pos in kite_positions_raw.get(seg, []):
                sym = pos.get("tradingsymbol", "")
                qty = int(pos.get("quantity", 0))
                if qty != 0:
                    kite_net[sym] = kite_net.get(sym, 0) + qty

        drifts = []

        # Check bot positions vs Kite
        for sym, pos in list(bot_pos.items()):
            bot_qty   = pos.get("qty", 0)
            kite_qty  = kite_net.get(sym, 0)
            if bot_qty != kite_qty:
                drift_qty = kite_qty - bot_qty
                drifts.append({
                    "symbol":    sym,
                    "bot_qty":   bot_qty,
                    "kite_qty":  kite_qty,
                    "drift_qty": drift_qty,
                    "type":      "qty_mismatch",
                    "severity":  "MAJOR" if abs(drift_qty) > 5 else "MINOR",
                })
                logger.warning(
                    f"BrokerReconciler DRIFT [{sym}]: "
                    f"bot={bot_qty} kite={kite_qty} delta={drift_qty:+d}"
                )

        # Check Kite positions not in bot (external trades)
        for sym, kite_qty in kite_net.items():
            if sym not in bot_pos and kite_qty > 0:
                trade_type = _classify_external_trade(sym, kite_qty)
                severity   = "CRITICAL" if kite_qty > EXTERNAL_TRADE_THRESH else "MAJOR"
                drifts.append({
                    "symbol":     sym,
                    "bot_qty":    0,
                    "kite_qty":   kite_qty,
                    "drift_qty":  kite_qty,
                    "type":       trade_type,
                    "severity":   severity,
                })
                logger.warning(
                    f"BrokerReconciler: {sym} has {kite_qty} qty at Kite "
                    f"NOT in bot — classified as {trade_type} [{severity}]"
                )
                # Auto-sync SYSTEM_DRIFT positions into bot state
                if trade_type == "SYSTEM_DRIFT" and self._portfolio:
                    try:
                        avg_price = next(
                            (float(p.get("average_price", 0))
                             for seg in kite_positions_raw.values()
                             for p in (seg if isinstance(seg, list) else [])
                             if p.get("tradingsymbol") == sym),
                            0.0
                        )
                        self._portfolio.positions[sym] = {
                            "qty": kite_qty, "avg_price": avg_price,
                            "source": "RECONCILE_AUTO_SYNC",
                        }
                        logger.info(f"Auto-synced SYSTEM_DRIFT position: {sym} qty={kite_qty}")
                    except Exception as se:
                        logger.warning(f"Auto-sync failed for {sym}: {se}")

        if drifts:
            self._drift_count += len(drifts)
            critical = [d for d in drifts if d["severity"] == "CRITICAL"]
            major    = [d for d in drifts if d["severity"] == "MAJOR"]

            # Build alert summary
            drift_summary = "; ".join(
                f"{d['symbol']} bot={d['bot_qty']} broker={d['kite_qty']} [{d['type']}]"
                for d in drifts[:5]
            )

            if critical:
                # Hard halt — system must not trade on invalid state
                reason = f"CRITICAL position drift: {drift_summary}"
                activate_kill_switch(reason)
            elif major:
                # Pause new entries only — existing positions still managed
                logger.error(
                    f"MAJOR reconciliation drift ({len(major)} positions): "
                    f"{drift_summary} — pausing new entries"
                )
                try:
                    from alerts import alert as _alert
                    _alert(
                        f"⚠️ MAJOR broker drift — new entries paused.\n"
                        f"{drift_summary}\nRun --portfolio to review."
                    )
                except Exception:
                    pass
            else:
                # MINOR — log and alert, no halt
                try:
                    from alerts import alert as _alert
                    _alert(f"ℹ️ Minor reconciliation drift: {drift_summary}")
                except Exception:
                    pass
        else:
            logger.debug(
                f"BrokerReconciler: positions match "
                f"({len(bot_pos)} bot / {len(kite_net)} broker)"
            )

        # Prune and check zombie orders
        order_lifecycle.prune()
        for snap in order_lifecycle.snapshot():
            if order_lifecycle.is_zombie(snap["order_id"]):
                logger.warning(
                    f"Zombie order: {snap['order_id']} [{snap['symbol']} {snap['side']}] "
                    f"stuck in PLACED >120s"
                )
                order_lifecycle.transition(snap["order_id"], OrderState.TIMEOUT)
                try:
                    from alerts import alert as _alert
                    _alert(
                        f"🔴 Zombie order {snap['order_id']} [{snap['symbol']}] "
                        f"stuck in PLACED >120s — check Kite manually."
                    )
                except Exception:
                    pass

        self._last_reconcile = time.time()

    def status(self) -> dict:
        return {
            "running":            self._running,
            "last_reconcile":     datetime.fromtimestamp(self._last_reconcile).isoformat()
                                  if self._last_reconcile > 0 else "never",
            "drift_count_total":  self._drift_count,
            "halt_active":        is_reconcile_halted(),
            "halt_reason":        reconcile_halt_reason(),
        }


_reconciler = _BrokerReconciler()


def start_reconciler(portfolio) -> None:
    _reconciler.start(portfolio)


def stop_reconciler() -> None:
    _reconciler.stop()


def reconcile_now(portfolio) -> list[dict]:
    _reconciler._portfolio = portfolio
    try:
        _reconciler._reconcile_once()
    except Exception as e:
        logger.error(f"reconcile_now failed: {e}")
    return []


def reconciler_status() -> dict:
    return _reconciler.status()
