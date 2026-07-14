"""
tick_snapshot.py — NIFTY EDGE v20: Atomic Versioned Tick Snapshots

Fixes ChatGPT Issue #1: State Consistency / Race Conditions.

Problem: ML, risk engine, and arbiter previously read tick data at
different moments — price_t1 vs price_t2 — producing non-deterministic
mixed-state decisions.

Solution: Every scan cycle produces one immutable TickSnapshot with a
monotonic version integer. All engines (ML, risk, arbiter) read from the
SAME snapshot object for that cycle. No engine sees a later price update
mid-cycle.

Usage:
    # At the start of each scan cycle:
    snapshot = TickSnapshotStore.publish(quotes_dict)

    # All engines read from snapshot, not live dict:
    ltp = snapshot.get_ltp("TCS")
    all_quotes = snapshot.data   # immutable copy
"""

import threading
import time
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass(frozen=True)
class TickSnapshot:
    """
    Immutable, versioned snapshot of all tick prices for one scan cycle.
    frozen=True means all fields are read-only after construction — no
    engine can accidentally mutate another engine's view of prices.
    """
    version:   int
    timestamp: float
    data:      Dict[str, dict]   # symbol → full quote dict (frozen copy)

    def get_ltp(self, symbol: str, default: float = 0.0) -> float:
        return self.data.get(symbol, {}).get("ltp", default)

    def get_quote(self, symbol: str) -> Optional[dict]:
        return self.data.get(symbol)

    def symbols(self) -> list:
        return list(self.data.keys())

    def ltps(self) -> Dict[str, float]:
        """Return {symbol: ltp} for all symbols — convenience for risk engine."""
        return {sym: q.get("ltp", 0.0) for sym, q in self.data.items()}

    def age_sec(self) -> float:
        return time.time() - self.timestamp


class _TickSnapshotStore:
    """
    Singleton store. publish() atomically replaces the current snapshot.
    current() returns the latest published snapshot (never None after first publish).
    Thread-safe: all access goes through a single RLock.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._snapshot: Optional[TickSnapshot] = None
        self._version = 0

    def publish(self, quotes: dict) -> TickSnapshot:
        """
        Create and store a new immutable snapshot from the live quotes dict.
        Called ONCE per scan cycle, before any engine reads prices.
        Returns the new snapshot so the caller can pass it down explicitly.
        """
        with self._lock:
            self._version += 1
            snap = TickSnapshot(
                version   = self._version,
                timestamp = time.time(),
                data      = {sym: dict(q) for sym, q in quotes.items()},  # deep copy
            )
            self._snapshot = snap
            return snap

    def current(self) -> Optional[TickSnapshot]:
        """Return the most recently published snapshot."""
        with self._lock:
            return self._snapshot

    def version(self) -> int:
        with self._lock:
            return self._version


# Singleton
TickSnapshotStore = _TickSnapshotStore()
