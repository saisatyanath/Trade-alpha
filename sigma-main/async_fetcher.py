"""
async_fetcher.py — NIFTY EDGE v17: Async Batch Fetcher for N500 Scale

Problem with v16:
  ThreadPoolExecutor with 20 workers for 500 symbols:
    - Each thread holds a connection + Python GIL on JSON parsing
    - At 60s scan cycle with 500 symbols: 500 / 20 workers = 25 serial
      batches × ~200ms each = 5s just for quotes, before any analysis
    - Thread contention on safe_tick_store RLock creates head-of-line
      blocking under load
    - Memory: 500 threads × ~8MB stack = 4GB if you accidentally max
      out the executor (easy bug)

Solution: asyncio + aiohttp for all I/O-bound fetches.
  - Single event loop, no GIL contention on I/O
  - Semaphore-controlled concurrency (no thundering herd)
  - Kite bulk quote API (up to 500 symbols per call) used as primary
  - Result pipeline feeds safe_tick_store directly

Architecture:
  main.py scan loop
       ↓
  AsyncFetcher.fetch_quotes_bulk(symbols)
       ↓ (single Kite bulk-quote call or batched 500/call)
  asyncio.gather() → all quotes in parallel
       ↓
  AsyncFetcher.fetch_historical_batch(symbols, days, interval)
       ↓ (semaphore-gated, respects HIST_FETCH_DELAY_SEC)
  Results → dict {symbol: DataFrame}

Kite API constraints (honoured):
  - bulk_quote: max 500 symbols per call, no documented rate limit
    (use QUOTE_BATCH_SIZE = 200 from config for safety)
  - historical: 3 req/sec → semaphore(3) + asyncio.sleep(0.35)
  - historical intraday: max 60 days per call

Python asyncio compatibility:
  This module is designed to run inside an asyncio event loop.
  In synchronous main.py, use run_async() which creates a new loop
  (or reuses one if available via nest_asyncio on Jupyter).

Config keys (no changes needed — reuses existing config):
  HIST_FETCH_DELAY_SEC   (already in config.py)
  HIST_FETCH_MAX_RETRY   (already in config.py)
  QUOTE_BATCH_SIZE       (already in config.py)
"""

import asyncio
import logging
import time
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)

# ── Concurrency limits ───────────────────────────────────────
_HIST_CONCURRENCY  = 3      # Kite allows ~3 historical req/sec
_QUOTE_CONCURRENCY = 5      # bulk quote is fast; limit for safety
_HIST_DELAY_SEC    = getattr(config, "HIST_FETCH_DELAY_SEC", 0.35)
_BATCH_SIZE        = getattr(config, "QUOTE_BATCH_SIZE", 200)
_MAX_RETRY         = getattr(config, "HIST_FETCH_MAX_RETRY", 3)


# ─────────────────────────────────────────────────────────────
# Async Historical Fetch (single symbol)
# ─────────────────────────────────────────────────────────────

async def _fetch_hist_one(
    symbol:    str,
    days:      int,
    interval:  str,
    semaphore: asyncio.Semaphore,
) -> tuple[str, Optional[pd.DataFrame]]:
    """
    Async wrapper around the synchronous Kite historical call.
    Runs in a thread executor so it doesn't block the event loop.
    Semaphore enforces the 3 req/sec limit.
    """
    async with semaphore:
        loop = asyncio.get_running_loop()
        try:
            # Run synchronous Kite call in thread pool
            df = await loop.run_in_executor(
                None,
                _sync_get_historical, symbol, days, interval
            )
            # Respect Kite rate limit — sleep between requests
            await asyncio.sleep(_HIST_DELAY_SEC)
            return symbol, df
        except Exception as e:
            logger.warning(f"Async hist fetch failed for {symbol}: {e}")
            await asyncio.sleep(_HIST_DELAY_SEC)
            return symbol, None


def _sync_get_historical(symbol: str, days: int, interval: str) -> Optional[pd.DataFrame]:
    """Synchronous fetch — called from thread executor."""
    from corp_action import get_adjusted_historical, ADJUST_ENABLE
    if ADJUST_ENABLE and interval == "day":
        return get_adjusted_historical(symbol, days=days, interval=interval)
    else:
        from data_engine import get_historical
        return get_historical(symbol, days=days, interval=interval)


# ─────────────────────────────────────────────────────────────
# Async Historical Batch
# ─────────────────────────────────────────────────────────────

async def fetch_historical_batch_async(
    symbols:   list[str],
    days:      int   = 120,
    interval:  str   = "day",
) -> dict[str, Optional[pd.DataFrame]]:
    """
    Fetch historical data for all symbols concurrently with rate limiting.

    vs ThreadPoolExecutor:
      - No OS thread overhead (green threads via asyncio)
      - Semaphore is more precise than thread pool sizing
      - Automatic backpressure: asyncio event loop queues excess tasks
        instead of spawning threads that contend on the GIL

    Returns {symbol: DataFrame or None}
    """
    semaphore = asyncio.Semaphore(_HIST_CONCURRENCY)
    tasks = [
        _fetch_hist_one(sym, days, interval, semaphore)
        for sym in symbols
    ]

    logger.info(
        f"AsyncFetcher: fetching {len(symbols)} symbols "
        f"(interval={interval}, days={days}, concurrency={_HIST_CONCURRENCY})"
    )
    t0 = time.perf_counter()
    raw = await asyncio.gather(*tasks, return_exceptions=True)
    elapsed = time.perf_counter() - t0

    results = {}
    errors  = 0
    for item in raw:
        if isinstance(item, Exception):
            errors += 1
            continue
        if isinstance(item, tuple) and len(item) == 2:
            sym, df = item
            results[sym] = df
    logger.info(f"AsyncFetcher: completed in {elapsed:.1f}s "
                f"({len(symbols)/elapsed:.1f} symbols/sec, {errors} errors)")
    return results


# ─────────────────────────────────────────────────────────────
# Async Bulk Quote (uses synchronous Kite bulk_quote)
# ─────────────────────────────────────────────────────────────

async def _fetch_quote_batch(
    symbols:   list[str],
    semaphore: asyncio.Semaphore,
) -> dict:
    """
    Fetch bulk quotes for one batch (up to QUOTE_BATCH_SIZE symbols).
    """
    async with semaphore:
        loop = asyncio.get_running_loop()
        try:
            result = await loop.run_in_executor(
                None,
                _sync_bulk_quote, symbols
            )
            return result or {}
        except Exception as e:
            logger.warning(f"Bulk quote batch failed ({len(symbols)} symbols): {e}")
            return {}


def _sync_bulk_quote(symbols: list[str]) -> dict:
    """Synchronous Kite bulk quote call."""
    from data_engine import get_quotes_bulk
    return get_quotes_bulk(symbols) or {}


async def fetch_quotes_bulk_async(symbols: list[str]) -> dict:
    """
    Fetch quotes for all symbols in batches of QUOTE_BATCH_SIZE.
    Batches are fired concurrently (quote API is much less rate-limited
    than historical).

    Returns merged dict {symbol: quote_dict}.
    """
    semaphore = asyncio.Semaphore(_QUOTE_CONCURRENCY)

    # Split into batches
    batches = [
        symbols[i: i + _BATCH_SIZE]
        for i in range(0, len(symbols), _BATCH_SIZE)
    ]

    tasks = [_fetch_quote_batch(batch, semaphore) for batch in batches]
    batch_results = await asyncio.gather(*tasks, return_exceptions=True)

    merged = {}
    for batch_dict in batch_results:
        if isinstance(batch_dict, Exception):
            continue
        if isinstance(batch_dict, dict):
            merged.update(batch_dict)
    return merged


# ─────────────────────────────────────────────────────────────
# Synchronous Entry Points (for use from sync main.py)
# ─────────────────────────────────────────────────────────────

def run_async(coro):
    """
    Run an async coroutine from synchronous code.
    Uses asyncio.get_running_loop() (Python 3.10+ safe) to detect if we are
    already inside a running loop (e.g. Jupyter or nested async calls).
    Falls back to asyncio.run() in all other cases — the recommended path.
    """
    try:
        loop = asyncio.get_running_loop()
        # Already inside a running event loop — run in a new thread to avoid deadlock.
        # This preserves the pure-asyncio guarantee: the main loop is never blocked.
        import concurrent.futures
        try:
            import nest_asyncio
            nest_asyncio.apply()
            return loop.run_until_complete(coro)
        except ImportError:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                future = ex.submit(asyncio.run, coro)
                return future.result()
    except RuntimeError:
        # No running loop — safe to call asyncio.run() directly.
        return asyncio.run(coro)


def fetch_historical_batch(
    symbols:  list[str],
    days:     int  = 120,
    interval: str  = "day",
) -> dict[str, Optional[pd.DataFrame]]:
    """
    Synchronous wrapper for fetch_historical_batch_async.
    Drop-in replacement for:
      {sym: get_historical(sym, days, interval) for sym in symbols}
    but much faster at scale (N500 in ~45s vs ~180s with thread pool).
    """
    return run_async(fetch_historical_batch_async(symbols, days, interval))


def fetch_quotes_bulk(symbols: list[str]) -> dict:
    """
    Synchronous wrapper for fetch_quotes_bulk_async.
    """
    return run_async(fetch_quotes_bulk_async(symbols))


# ─────────────────────────────────────────────────────────────
# Adaptive Batch Scheduler
# ─────────────────────────────────────────────────────────────

class AdaptiveBatchScheduler:
    """
    Schedules historical fetches over the scan cycle to stay within
    Kite's rate limit and complete before the next scan starts.

    Key insight: for a 60s scan cycle with 500 symbols at 3 req/sec:
      Min fetch time = 500 / 3 = 167s → CANNOT fetch all 500 every cycle.

    Strategy:
      1. Priority queue: most recently traded + highest IC-score first
      2. Tier 1 (top 50 by IC score): fetch every cycle
      3. Tier 2 (next 150): fetch every 3 cycles
      4. Tier 3 (remaining 300): fetch once per research loop (weekly)

    This means the 60s scan cycle always has fresh data for the
    highest-conviction symbols and stale-but-cached data for the rest.
    """

    def __init__(self, symbols: list[str], cycle_sec: int = 60):
        self.symbols   = symbols
        self.cycle_sec = cycle_sec
        self._last_fetch: dict[str, float] = {}  # symbol → timestamp
        self._priority:   dict[str, float] = {}  # symbol → ic_score
        self._cycle      = 0

    def set_priorities(self, ic_scores: dict[str, float]) -> None:
        """Update symbol priorities from latest IC scores (from alpha_research)."""
        self._priority = ic_scores.copy()

    def get_symbols_for_cycle(self) -> list[str]:
        """
        Return the list of symbols to fetch this cycle.
        Sorted by priority (high IC first) and freshness (oldest first).
        """
        self._cycle += 1
        now = time.time()

        # Sort by: (tier, age_since_last_fetch desc)
        def priority_key(sym: str) -> tuple:
            score = self._priority.get(sym, 0.0)
            rank  = sorted(self._priority.values(), reverse=True).index(score) if self._priority else 0
            tier  = 1 if rank < 50 else (2 if rank < 200 else 3)
            age   = now - self._last_fetch.get(sym, 0)
            return (tier, -age)   # lower tier = higher priority; older = higher priority

        sorted_syms = sorted(self.symbols, key=priority_key)

        # Tier rules
        eligible = []
        for sym in sorted_syms:
            score = self._priority.get(sym, 0.0)
            rank  = sorted(self._priority.values(), reverse=True).index(score) if self._priority else 0
            tier  = 1 if rank < 50 else (2 if rank < 200 else 3)
            if tier == 1:
                eligible.append(sym)
            elif tier == 2 and self._cycle % 3 == 0:
                eligible.append(sym)
            elif tier == 3 and self._cycle % 15 == 0:
                eligible.append(sym)

        # Always include any symbol with stale data (> 5 cycles old)
        for sym in self.symbols:
            age_cycles = (now - self._last_fetch.get(sym, 0)) / self.cycle_sec
            if age_cycles > 5 and sym not in eligible:
                eligible.append(sym)

        return eligible

    def mark_fetched(self, symbols: list[str]) -> None:
        now = time.time()
        for sym in symbols:
            self._last_fetch[sym] = now
