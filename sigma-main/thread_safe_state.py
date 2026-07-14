"""
thread_safe_state.py — NIFTY EDGE v14: Thread-Safe Shared State

Problem solved:
  _pending_half_exits, _trailing_stops, _lgbm_cache, _tick_data_store
  are all plain dicts mutated from both the main thread and
  ThreadPoolExecutor workers (which run _fetch_one concurrently for
  every symbol). A race condition here causes:
    • Silent position state corruption (wrong qty after partial exit)
    • Cache reads returning partially-written model objects
    • Tick data delivering mixed old/new values under high load

Solution: typed, lock-guarded containers for every shared dict.
  - ThreadSafeDict: RLock-guarded dict with get/set/delete/items/pop/clear
  - AtomicCounter: thread-safe int (scan cycle counter, trade IDs)
  - StateStore: typed wrapper used by arbiter and ml_model

Usage:
  from thread_safe_state import (
      safe_pending_exits, safe_trailing_stops,
      safe_model_cache, safe_tick_store,
  )
"""

import threading
import logging
from typing import Any, Optional, Iterator

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Core: Re-entrant Lock-Guarded Dict
# ─────────────────────────────────────────────────────────────

class ThreadSafeDict:
    """
    Drop-in replacement for dict with full RLock protection.
    Uses RLock (re-entrant) so the same thread can lock it twice
    (e.g. check_partial_exits calls register_partial_exit internally).
    """

    def __init__(self, name: str = ""):
        self._data: dict = {}
        self._lock = threading.RLock()
        self._name = name

    # ── Core dict operations ─────────────────────────────────

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value

    def __setitem__(self, key: str, value: Any) -> None:
        self.set(key, value)

    def __getitem__(self, key: str) -> Any:
        with self._lock:
            return self._data[key]

    def __delitem__(self, key: str) -> None:
        with self._lock:
            del self._data[key]

    def __contains__(self, key: str) -> bool:
        with self._lock:
            return key in self._data

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def pop(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.pop(key, default)

    def clear(self) -> None:
        with self._lock:
            count = len(self._data)
            self._data.clear()
            if count > 0:
                logger.debug(f"ThreadSafeDict[{self._name}]: cleared {count} entries")

    def keys(self) -> list:
        with self._lock:
            return list(self._data.keys())

    def values(self) -> list:
        with self._lock:
            return list(self._data.values())

    def items(self) -> list:
        with self._lock:
            return list(self._data.items())

    def update(self, other: dict) -> None:
        with self._lock:
            self._data.update(other)

    def setdefault(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.setdefault(key, default)

    def snapshot(self) -> dict:
        """Return a shallow copy — safe to iterate outside the lock."""
        with self._lock:
            return dict(self._data)

    # ── Atomic compare-and-set (for stop-loss updates) ──────

    def compare_and_set(self, key: str, expected_field: str,
                         expected_val: Any, new_obj: Any) -> bool:
        """
        Atomically: if data[key][expected_field] == expected_val, replace data[key] = new_obj.
        Returns True if replaced. Used by trailing stop ratchet logic.
        """
        with self._lock:
            existing = self._data.get(key)
            if existing is None:
                return False
            try:
                if getattr(existing, expected_field, None) == expected_val:
                    self._data[key] = new_obj
                    return True
            except Exception:
                pass
            return False

    def __repr__(self) -> str:
        with self._lock:
            return f"ThreadSafeDict[{self._name}]({list(self._data.keys())})"


# ─────────────────────────────────────────────────────────────
# Atomic Counter (for trade IDs, scan sequence numbers)
# ─────────────────────────────────────────────────────────────

class AtomicCounter:
    """Thread-safe integer counter."""

    def __init__(self, initial: int = 0):
        self._value = initial
        self._lock  = threading.Lock()

    def increment(self) -> int:
        with self._lock:
            self._value += 1
            return self._value

    def get(self) -> int:
        with self._lock:
            return self._value

    def reset(self, value: int = 0) -> None:
        with self._lock:
            self._value = value


# ─────────────────────────────────────────────────────────────
# Singleton Shared State Instances
# ─────────────────────────────────────────────────────────────

# Arbiter: partial exits and trailing stops
safe_pending_exits  = ThreadSafeDict("pending_exits")
safe_trailing_stops = ThreadSafeDict("trailing_stops")

# ML model cache: symbol → (lgbm, xgb, q10, q90) tuple
safe_model_cache    = ThreadSafeDict("model_cache")

# Tick data store: symbol → TickData
safe_tick_store     = ThreadSafeDict("tick_store")

# Alpha research: pending IC snapshots
safe_ic_snapshots   = ThreadSafeDict("ic_snapshots")

# Trade ID counter
trade_id_counter    = AtomicCounter(0)

# Scan cycle counter
scan_cycle_counter  = AtomicCounter(0)

# ─────────────────────────────────────────────────────────────
# Persistence: trailing stops and pending exits survive restarts
# ─────────────────────────────────────────────────────────────
import json as _json
import os as _os

_STATE_FILE = _os.path.join(_os.path.dirname(__file__), "arbiter_state.json")


def save_arbiter_state() -> None:
    """Persist trailing stops and pending exits to disk (atomic write)."""
    try:
        data = {
            "trailing_stops":  safe_trailing_stops.snapshot(),
            "pending_exits":   safe_pending_exits.snapshot(),
        }
        tmp = _STATE_FILE + ".tmp"
        with open(tmp, "w") as _f:
            _json.dump(data, _f, default=str)
        _os.replace(tmp, _STATE_FILE)
    except Exception as _e:
        import logging as _lg
        _lg.getLogger(__name__).warning(f"arbiter_state save failed: {_e}")


def load_arbiter_state() -> None:
    """Reload trailing stops and pending exits from disk on startup."""
    if not _os.path.exists(_STATE_FILE):
        return
    try:
        with open(_STATE_FILE) as _f:
            data = _json.load(_f)
        ts = data.get("trailing_stops", {})
        pe = data.get("pending_exits", {})
        if ts:
            safe_trailing_stops.update(ts)
        if pe:
            safe_pending_exits.update(pe)
        import logging as _lg
        _lg.getLogger(__name__).info(
            f"Arbiter state restored: {len(ts)} trailing stops, {len(pe)} pending exits"
        )
    except Exception as _e:
        import logging as _lg
        _lg.getLogger(__name__).warning(f"arbiter_state load failed: {_e}")
