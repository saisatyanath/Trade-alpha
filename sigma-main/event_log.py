"""
event_log.py — NIFTY EDGE v24: Event Sourcing and Replay System

Why this module exists
──────────────────────
Institutional systems always maintain a complete, ordered, immutable log of
every event that produced a decision.  Without this:

  • You cannot replay a day to debug why a position was taken
  • Compliance audits have no audit trail
  • Post-mortems on losses require memory rather than data
  • Backtest-vs-live divergence is impossible to diagnose

This module implements a lightweight event sourcing store.

Event stream
────────────
Every significant event is appended to a daily NDJSON (newline-delimited JSON)
log file.  Events are:

  SNAPSHOT    — point-in-time state of portfolio + prices
  SIGNAL      — quant/ml/ai signal fired for a symbol
  DECISION    — arbiter accept/reject with full gate trace
  ORDER       — order placed with exchange
  FILL        — fill received (partial or complete)
  EXIT        — position closed (stop, target, trailing)
  RISK_BREACH — VaR / drawdown / concentration limit triggered
  DRIFT_ALERT — concept drift or feature drift detected
  REGIME      — HMM regime state change

Replay
──────
  replay_day(date)
    → iterates all events for a date in chronological order
    → useful for debugging, backtesting against live data

  replay_from_snapshot(date, target_time)
    → finds the nearest SNAPSHOT before target_time
    → re-applies all subsequent events to reconstruct state at target_time

File format: one JSON object per line (NDJSON).
File per day: event_log/YYYYMMDD.ndjson
Files are gzipped after 7 days to save disk space.

Usage
─────
  from event_log import log_event, EventType, replay_day

  # In arbiter, after a BUY:
  log_event(EventType.FILL, {"symbol": sym, "qty": qty, "price": fill_price, ...})

  # Replay yesterday:
  for event in replay_day(date(2025, 4, 21)):
      print(event)
"""

import gzip
import json
import logging
import os
import threading
from datetime import date, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Iterator, Optional

import config

logger = logging.getLogger(__name__)

# ── Storage path ─────────────────────────────────────────────
_LOG_DIR = Path(os.path.dirname(__file__)) / "event_log"
_LOG_DIR.mkdir(exist_ok=True)

# ── Compression: gzip logs older than N days ─────────────────
_COMPRESS_AFTER_DAYS = getattr(config, "EVENT_LOG_COMPRESS_DAYS", 7)

# ── Thread safety ─────────────────────────────────────────────
_write_lock = threading.Lock()


# ─────────────────────────────────────────────────────────────
# Event Types
# ─────────────────────────────────────────────────────────────

class EventType(str, Enum):
    SNAPSHOT    = "SNAPSHOT"      # portfolio + price snapshot
    SIGNAL      = "SIGNAL"        # signal generated (pre-decision)
    DECISION    = "DECISION"      # arbiter accept/reject
    ORDER       = "ORDER"         # order sent to exchange
    FILL        = "FILL"          # fill received
    EXIT        = "EXIT"          # position closed
    RISK_BREACH = "RISK_BREACH"   # VaR / drawdown / concentration
    DRIFT_ALERT = "DRIFT_ALERT"   # concept or feature drift
    REGIME      = "REGIME"        # HMM regime change
    SYSTEM      = "SYSTEM"        # startup / shutdown / error
    RECONCILE   = "RECONCILE"     # broker reconciliation result


# ─────────────────────────────────────────────────────────────
# Write path
# ─────────────────────────────────────────────────────────────

def _log_path(d: date, compressed: bool = False) -> Path:
    suffix = ".ndjson.gz" if compressed else ".ndjson"
    return _LOG_DIR / f"{d.strftime('%Y%m%d')}{suffix}"


def log_event(
    event_type:  EventType,
    payload:     dict,
    timestamp:   Optional[datetime] = None,
    symbol:      Optional[str] = None,
) -> bool:
    """
    Append one event to today's event log.

    Args:
      event_type : EventType enum value
      payload    : arbitrary dict of event-specific data
      timestamp  : defaults to now() if not provided
      symbol     : optional symbol tag for quick filtering

    Returns True on success, False on write failure (never raises).
    """
    ts = timestamp or datetime.now()
    record = {
        "ts":    ts.isoformat(),
        "type":  event_type.value,
        "sym":   symbol,
        "data":  payload,
    }
    line = json.dumps(record, default=str) + "\n"

    path = _log_path(ts.date())
    try:
        with _write_lock:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line)
        return True
    except Exception as e:
        logger.error(f"EventLog write failed: {e}")
        return False


# ─────────────────────────────────────────────────────────────
# Convenience log helpers
# ─────────────────────────────────────────────────────────────

def log_snapshot(portfolio_dict: dict, prices: dict):
    """Log a full portfolio + price snapshot."""
    log_event(EventType.SNAPSHOT, {
        "portfolio": portfolio_dict,
        "prices":    {k: round(v, 2) for k, v in (prices or {}).items()},
    })


def log_signal(symbol: str, signal: str, score: float, confidence: float,
               source: str, extra: Optional[dict] = None):
    """Log a signal generation event."""
    log_event(EventType.SIGNAL, {
        "signal":     signal,
        "score":      round(score, 4),
        "confidence": round(confidence, 4),
        "source":     source,
        **(extra or {}),
    }, symbol=symbol)


def log_decision(symbol: str, action: str, reason: str, gate_failed: Optional[str],
                 qty: int, price: float, regime: str, confidence: float,
                 kelly_result: Optional[dict] = None, impact_result: Optional[dict] = None):
    """Log an arbiter decision (BUY/SELL/SKIP)."""
    log_event(EventType.DECISION, {
        "action":       action,
        "reason":       reason,
        "gate_failed":  gate_failed,
        "qty":          qty,
        "price":        round(price, 2),
        "regime":       regime,
        "confidence":   round(confidence, 4),
        "kelly":        kelly_result,
        "impact":       impact_result,
    }, symbol=symbol)


def log_fill(symbol: str, side: str, qty: int, fill_price: float,
             order_id: str, slippage_bps: float, latency_ms: float = 0.0):
    """Log a fill confirmation."""
    log_event(EventType.FILL, {
        "side":         side,
        "qty":          qty,
        "fill_price":   round(fill_price, 2),
        "order_id":     order_id,
        "slippage_bps": round(slippage_bps, 2),
        "latency_ms":   round(latency_ms, 1),
    }, symbol=symbol)


def log_risk_breach(breach_type: str, detail: str, action_taken: str,
                    var_pct: float = 0.0, drawdown_pct: float = 0.0):
    """Log a risk limit breach."""
    log_event(EventType.RISK_BREACH, {
        "breach_type":  breach_type,
        "detail":       detail,
        "action_taken": action_taken,
        "var_pct":      round(var_pct, 4),
        "drawdown_pct": round(drawdown_pct, 4),
    })


def log_drift_alert(symbol: str, drift_type: str, severity: str, detail: str):
    """Log a concept or feature drift detection."""
    log_event(EventType.DRIFT_ALERT, {
        "drift_type": drift_type,
        "severity":   severity,
        "detail":     detail,
    }, symbol=symbol)


def log_regime_change(old_regime: str, new_regime: str, confidence: float,
                      state_probs: dict):
    """Log an HMM regime state change."""
    log_event(EventType.REGIME, {
        "old_regime":  old_regime,
        "new_regime":  new_regime,
        "confidence":  round(confidence, 4),
        "state_probs": {k: round(v, 4) for k, v in state_probs.items()},
    })


def log_system_event(message: str, level: str = "INFO", extra: Optional[dict] = None):
    """Log a system lifecycle event."""
    log_event(EventType.SYSTEM, {
        "message": message,
        "level":   level,
        **(extra or {}),
    })


# ─────────────────────────────────────────────────────────────
# Read path
# ─────────────────────────────────────────────────────────────

def _iter_log(path: Path) -> Iterator[dict]:
    """Iterate all events from a log file (plain or gzipped)."""
    if not path.exists():
        return
    try:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
    except Exception as e:
        logger.warning(f"EventLog read error ({path}): {e}")


def replay_day(d: date) -> Iterator[dict]:
    """
    Iterate all events for a given date in chronological order.

    Yields raw event dicts: {ts, type, sym, data}

    Example:
        for event in replay_day(date(2025, 4, 21)):
            if event["type"] == "FILL":
                print(event["sym"], event["data"]["fill_price"])
    """
    # Try uncompressed first, then compressed
    plain = _log_path(d, compressed=False)
    gz    = _log_path(d, compressed=True)

    if plain.exists():
        yield from _iter_log(plain)
    elif gz.exists():
        yield from _iter_log(gz)
    else:
        logger.debug(f"EventLog: no log for {d}")


def replay_range(start: date, end: date) -> Iterator[dict]:
    """
    Iterate all events from start (inclusive) to end (inclusive).
    Yields events in chronological order across days.
    """
    current = start
    while current <= end:
        yield from replay_day(current)
        current += timedelta(days=1)


def get_last_snapshot(d: date) -> Optional[dict]:
    """
    Return the most recent SNAPSHOT event for date d, or None.
    Useful as a starting point for state reconstruction.
    """
    last = None
    for event in replay_day(d):
        if event.get("type") == EventType.SNAPSHOT.value:
            last = event
    return last


def get_fills(d: date, symbol: Optional[str] = None) -> list[dict]:
    """Return all FILL events for a date, optionally filtered by symbol."""
    return [
        e for e in replay_day(d)
        if e.get("type") == EventType.FILL.value
        and (symbol is None or e.get("sym") == symbol)
    ]


def get_decisions(d: date, action: Optional[str] = None) -> list[dict]:
    """Return all DECISION events, optionally filtered by action (BUY/SELL/SKIP)."""
    return [
        e for e in replay_day(d)
        if e.get("type") == EventType.DECISION.value
        and (action is None or e.get("data", {}).get("action") == action)
    ]


# ─────────────────────────────────────────────────────────────
# Maintenance
# ─────────────────────────────────────────────────────────────

def compress_old_logs():
    """
    Gzip event log files older than COMPRESS_AFTER_DAYS.
    Safe to call at EOD or startup.  Skips already-compressed files.
    """
    cutoff = date.today() - timedelta(days=_COMPRESS_AFTER_DAYS)
    for path in sorted(_LOG_DIR.glob("*.ndjson")):
        try:
            d = date(int(path.stem[:4]), int(path.stem[4:6]), int(path.stem[6:8]))
            if d < cutoff:
                gz_path = path.with_suffix(".ndjson.gz")
                if not gz_path.exists():
                    with open(path, "rb") as f_in:
                        with gzip.open(gz_path, "wb") as f_out:
                            f_out.write(f_in.read())
                    path.unlink()
                    logger.info(f"EventLog: compressed {path.name} → {gz_path.name}")
        except Exception as e:
            logger.warning(f"EventLog: compress failed for {path}: {e}")


class EventReplayer:
    """
    Replays an event log for a given date and reconstructs portfolio state.

    Usage:
        replayer = EventReplayer(date(2025, 4, 21))
        state = replayer.reconstruct_portfolio_at("14:30:00")
        fills = replayer.get_fills(symbol="RELIANCE")
        decisions = replayer.get_decisions(action="BUY")

    The replayer loads all events for the given date once on construction,
    then provides fast in-memory access to slices of the event stream.
    """

    def __init__(self, d: date):
        self.date   = d
        self._events: list[dict] = list(replay_day(d))
        self._sorted = sorted(self._events, key=lambda e: e.get("ts", ""))

    def __len__(self) -> int:
        return len(self._events)

    def all_events(self) -> list[dict]:
        """Return all events for the day in chronological order."""
        return self._sorted

    def events_of_type(self, event_type: EventType) -> list[dict]:
        """Return all events of a specific type."""
        return [e for e in self._sorted if e.get("type") == event_type.value]

    def events_for_symbol(self, symbol: str) -> list[dict]:
        """Return all events tagged with a specific symbol."""
        return [e for e in self._sorted if e.get("sym") == symbol]

    def get_fills(self, symbol: Optional[str] = None) -> list[dict]:
        """Return all FILL events, optionally filtered by symbol."""
        return [
            e for e in self._sorted
            if e.get("type") == EventType.FILL.value
            and (symbol is None or e.get("sym") == symbol)
        ]

    def get_decisions(self, action: Optional[str] = None) -> list[dict]:
        """Return all DECISION events, optionally filtered by action."""
        return [
            e for e in self._sorted
            if e.get("type") == EventType.DECISION.value
            and (action is None or e.get("data", {}).get("action") == action)
        ]

    def get_snapshots(self) -> list[dict]:
        """Return all SNAPSHOT events in chronological order."""
        return self.events_of_type(EventType.SNAPSHOT)

    def reconstruct_portfolio_at(self, time_str: str) -> Optional[dict]:
        """
        Reconstruct portfolio state at a specific time of day.

        Finds the last SNAPSHOT event at or before `time_str` (HH:MM:SS),
        then applies all FILL events between that snapshot and `time_str`
        to produce an approximate portfolio state.

        Args:
            time_str: target time as "HH:MM:SS" or "HH:MM"

        Returns dict with keys:
            snapshot_ts    : timestamp of the base snapshot used
            cash           : portfolio cash at that point
            positions      : {symbol: {qty, avg_price}} at that point
            fills_applied  : number of fills applied after snapshot
            reconstructed_at: the requested time_str

        Returns None if no snapshot is available before the target time.
        """
        # Normalise time string
        if len(time_str) == 5:
            time_str = time_str + ":00"
        target_ts = f"{self.date.isoformat()}T{time_str}"

        # Find last snapshot at or before target
        base_snapshot = None
        for e in self._sorted:
            if e.get("ts", "") > target_ts:
                break
            if e.get("type") == EventType.SNAPSHOT.value:
                base_snapshot = e

        if base_snapshot is None:
            return None

        # Deep-copy the snapshot portfolio state
        snap_data = base_snapshot.get("data", {})
        port      = snap_data.get("portfolio", {})
        cash      = float(port.get("cash", 0.0))
        positions = {
            sym: dict(pos)
            for sym, pos in port.get("positions", {}).items()
        }

        # Apply fills between snapshot and target time
        snap_ts       = base_snapshot.get("ts", "")
        fills_applied = 0
        for e in self._sorted:
            if e.get("ts", "") <= snap_ts:
                continue
            if e.get("ts", "") > target_ts:
                break
            if e.get("type") != EventType.FILL.value:
                continue

            sym      = e.get("sym")
            d        = e.get("data", {})
            side     = d.get("side", "BUY")
            qty      = int(d.get("qty", 0))
            price    = float(d.get("fill_price", 0.0))
            value    = qty * price

            if sym and qty > 0 and price > 0:
                if side == "BUY":
                    cash -= value
                    if sym in positions:
                        old_qty   = positions[sym]["qty"]
                        old_price = positions[sym]["avg_price"]
                        new_qty   = old_qty + qty
                        positions[sym]["avg_price"] = round(
                            (old_qty * old_price + qty * price) / new_qty, 2
                        ) if new_qty > 0 else price
                        positions[sym]["qty"] = new_qty
                    else:
                        positions[sym] = {"qty": qty, "avg_price": round(price, 2)}
                elif side == "SELL":
                    cash += value
                    if sym in positions:
                        positions[sym]["qty"] -= qty
                        if positions[sym]["qty"] <= 0:
                            del positions[sym]
                fills_applied += 1

        return {
            "snapshot_ts":       snap_ts,
            "cash":              round(cash, 2),
            "positions":         positions,
            "fills_applied":     fills_applied,
            "reconstructed_at":  target_ts,
        }

    def pnl_summary(self, prices: Optional[dict] = None) -> dict:
        """
        Compute end-of-day P&L summary from fills.

        Args:
            prices: optional {symbol: closing_price} for unrealised P&L calc.

        Returns:
            total_trades   : int
            buy_trades     : int
            sell_trades    : int
            total_slippage_bps : average slippage across all fills
            decisions_by_action: {"BUY": n, "SELL": n, "SKIP": n}
        """
        fills     = self.get_fills()
        decisions = self._sorted

        slippages = [f.get("data", {}).get("slippage_bps", 0.0) for f in fills]
        avg_slip  = round(float(sum(slippages) / max(len(slippages), 1)), 2)

        dec_counts: dict[str, int] = {}
        for e in decisions:
            if e.get("type") == EventType.DECISION.value:
                action = e.get("data", {}).get("action", "SKIP")
                dec_counts[action] = dec_counts.get(action, 0) + 1

        buy_fills  = [f for f in fills if f.get("data", {}).get("side") == "BUY"]
        sell_fills = [f for f in fills if f.get("data", {}).get("side") == "SELL"]

        return {
            "date":                  self.date.isoformat(),
            "total_events":          len(self._events),
            "total_fills":           len(fills),
            "buy_fills":             len(buy_fills),
            "sell_fills":            len(sell_fills),
            "avg_slippage_bps":      avg_slip,
            "decisions_by_action":   dec_counts,
        }


def get_log_stats() -> dict:
    """Return summary statistics about the event log store."""
    plain_files = list(_LOG_DIR.glob("*.ndjson"))
    gz_files    = list(_LOG_DIR.glob("*.ndjson.gz"))
    total_bytes = sum(f.stat().st_size for f in plain_files + gz_files)
    today_path  = _log_path(date.today())
    today_events = sum(1 for _ in _iter_log(today_path)) if today_path.exists() else 0
    return {
        "log_dir":      str(_LOG_DIR),
        "plain_days":   len(plain_files),
        "gz_days":      len(gz_files),
        "total_mb":     round(total_bytes / 1e6, 2),
        "today_events": today_events,
    }
