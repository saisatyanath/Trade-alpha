"""
dual_feed.py — NIFTY EDGE v17: Dual-Feed Price Reconciliation

Problem:
  v16 trusts a single Kite WebSocket feed as ground truth.
  If the feed delivers stale, incorrect, or dropped ticks (network
  glitch, broker outage, exchange halt), the system will trade on
  wrong prices with no detection.

Solution:
  Maintain a SECONDARY price feed from NSE's public quote endpoint
  (NSE India website JSON API — completely free, no auth needed).
  Every tick/quote consumed from Kite is cross-validated against the
  secondary feed before being used for signal generation.

Architecture:
  ┌──────────────────┐    PRIMARY    ┌───────────────────┐
  │  Kite WebSocket  │ ─────────────▶│                   │
  └──────────────────┘               │  PriceReconciler  │──▶ validated quote
  ┌──────────────────┐   SECONDARY   │  (this module)    │
  │  NSE Public API  │ ─────────────▶│                   │
  └──────────────────┘               └───────────────────┘

Reconciliation rules:
  1. If secondary unavailable (rate limit, network)  → use primary, log WARN
  2. If |primary_ltp − secondary_ltp| / primary_ltp > DIVERGENCE_THRESHOLD
       → use the LOWER of the two (conservative — avoids buying on spike)
       → alert via alerts.py
       → increment divergence counter (circuit breaker: > 3 in 5min → halt)
  3. If primary is stale (ws_age_sec > STALE_THRESHOLD_SEC)
       → switch to secondary entirely for this symbol
       → log FALLBACK event
  4. On reconciliation pass → write to safe_tick_store as normal

NSE Public API (free, no auth):
  https://www.nseindia.com/api/quote-equity?symbol=<SYMBOL>
  Returns: lastPrice, open, dayHigh, dayLow, previousClose, totalTradedVolume
  Rate limit: ~1 req/sec per symbol (use sparingly, only for cross-check)

Free-tier constraint:
  NSE API is called at most once per scan cycle per symbol
  (i.e., at most every 60 seconds per symbol, not per tick).
  This stays well within the rate limit.

Config keys (add to config.py):
  DUAL_FEED_ENABLED         = True
  DUAL_FEED_DIVERGENCE_PCT  = 0.5    # 50 bps divergence triggers alert
  DUAL_FEED_STALE_SEC       = 5.0    # Kite tick age threshold
  DUAL_FEED_CIRCUIT_COUNT   = 3      # divergences before halting symbol
  DUAL_FEED_CIRCUIT_WINDOW  = 300    # seconds window for circuit count
"""

import logging
import threading
import time
from collections import defaultdict, deque
from datetime import datetime
from typing import Optional

import config

logger = logging.getLogger(__name__)

# ── Config defaults ──────────────────────────────────────────
ENABLED           = getattr(config, "DUAL_FEED_ENABLED",          True)
DIVERGENCE_PCT    = getattr(config, "DUAL_FEED_DIVERGENCE_PCT",    0.5)   # 50 bps
STALE_SEC         = getattr(config, "DUAL_FEED_STALE_SEC",         5.0)
CIRCUIT_COUNT     = getattr(config, "DUAL_FEED_CIRCUIT_COUNT",     3)
CIRCUIT_WINDOW    = getattr(config, "DUAL_FEED_CIRCUIT_WINDOW",    300)


# ─────────────────────────────────────────────────────────────
# NSE Secondary Feed — free public API
# ─────────────────────────────────────────────────────────────

_nse_session = None
_nse_session_lock = threading.Lock()


def _get_nse_session():
    """
    Returns a requests.Session pre-configured with NSE browser headers.
    NSE requires a cookie from the homepage before API calls work.
    Session is reused across calls (singleton).
    """
    global _nse_session
    with _nse_session_lock:
        if _nse_session is not None:
            return _nse_session
        try:
            import requests
            s = requests.Session()
            s.headers.update({
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                ),
                "Accept":          "application/json, text/plain, */*",
                "Accept-Language": "en-US,en;q=0.9",
                "Referer":         "https://www.nseindia.com/",
            })
            # Warm-up: fetch homepage to get cookies
            s.get("https://www.nseindia.com/", timeout=5)
            _nse_session = s
            logger.info("NSE session initialised for dual-feed")
        except Exception as e:
            logger.warning(f"NSE session init failed: {e}")
            _nse_session = None
    return _nse_session


# Per-symbol NSE price cache: {symbol: (timestamp, ltp)}
_nse_cache: dict[str, tuple[float, float]] = {}
_nse_cache_lock = threading.Lock()
_NSE_CACHE_TTL  = 55.0   # seconds — refresh at most once per scan cycle


def fetch_nse_ltp(symbol: str) -> Optional[float]:
    """
    Fetch last traded price from NSE public API.
    Returns None on any failure (network, rate limit, parse error).
    Uses per-symbol TTL cache so we don't hammer NSE.
    """
    now = time.time()

    with _nse_cache_lock:
        cached = _nse_cache.get(symbol)
        if cached and (now - cached[0]) < _NSE_CACHE_TTL:
            return cached[1]

    s = _get_nse_session()
    if s is None:
        return None

    try:
        url = f"https://www.nseindia.com/api/quote-equity?symbol={symbol.upper()}"
        resp = s.get(url, timeout=4)
        if resp.status_code == 401 or resp.status_code == 403:
            # Session expired — reset
            global _nse_session
            with _nse_session_lock:
                _nse_session = None
            return None

        if resp.status_code != 200:
            return None

        data = resp.json()
        ltp = (
            data.get("priceInfo", {}).get("lastPrice")
            or data.get("data", {}).get("lastPrice")
        )
        if ltp is None:
            return None

        ltp = float(ltp)
        with _nse_cache_lock:
            _nse_cache[symbol] = (now, ltp)
        return ltp

    except Exception as e:
        logger.debug(f"NSE LTP fetch failed for {symbol}: {e}")
        return None


# ─────────────────────────────────────────────────────────────
# Divergence Tracker (per-symbol circuit breaker)
# ─────────────────────────────────────────────────────────────

class _DivergenceTracker:
    """
    Per-symbol sliding window counter of divergence events.
    If count exceeds CIRCUIT_COUNT in CIRCUIT_WINDOW seconds → halted.
    """

    def __init__(self):
        self._events: dict[str, deque] = defaultdict(deque)   # symbol → deque of timestamps
        self._halted: dict[str, float] = {}                    # symbol → halted_until timestamp
        self._lock = threading.Lock()

    def record(self, symbol: str) -> bool:
        """Record a divergence event. Returns True if circuit now open (halted)."""
        now = time.time()
        with self._lock:
            dq = self._events[symbol]
            dq.append(now)
            # Remove old events outside the window
            while dq and (now - dq[0]) > CIRCUIT_WINDOW:
                dq.popleft()
            if len(dq) >= CIRCUIT_COUNT:
                self._halted[symbol] = now + CIRCUIT_WINDOW
                logger.critical(
                    f"DUAL FEED CIRCUIT OPEN: {symbol} had {len(dq)} divergences "
                    f"in {CIRCUIT_WINDOW}s — halting trades for {CIRCUIT_WINDOW}s"
                )
                return True
        return False

    def is_halted(self, symbol: str) -> bool:
        with self._lock:
            until = self._halted.get(symbol, 0)
            if time.time() < until:
                return True
            # Auto-reset
            if symbol in self._halted:
                del self._halted[symbol]
                logger.info(f"Dual-feed circuit reset for {symbol}")
        return False

    def clear(self, symbol: str) -> None:
        with self._lock:
            self._events.pop(symbol, None)
            self._halted.pop(symbol, None)


_tracker = _DivergenceTracker()


# ─────────────────────────────────────────────────────────────
# Core Reconciliation
# ─────────────────────────────────────────────────────────────

class ReconciliationResult:
    """Result of a single price reconciliation check."""
    __slots__ = [
        "symbol", "primary_ltp", "secondary_ltp",
        "validated_ltp", "divergence_pct",
        "status",   # "ok" | "stale_fallback" | "divergence" | "secondary_unavailable"
        "circuit_open",
    ]

    def __init__(self):
        self.symbol = ""
        self.primary_ltp = 0.0
        self.secondary_ltp = None
        self.validated_ltp = 0.0
        self.divergence_pct = 0.0
        self.status = "ok"
        self.circuit_open = False


def reconcile(
    symbol:       str,
    primary_ltp:  float,
    ws_age_sec:   float = 0.0,
) -> ReconciliationResult:
    """
    Validate primary_ltp against NSE secondary feed.

    Called once per symbol per scan cycle from main.py / arbiter.py.
    Returns a ReconciliationResult with the best validated price to use.

    If DUAL_FEED_ENABLED = False, returns primary_ltp unconditionally (fast path).
    """
    result = ReconciliationResult()
    result.symbol = symbol
    result.primary_ltp = primary_ltp
    result.validated_ltp = primary_ltp   # default: trust primary

    if not ENABLED:
        result.status = "ok"
        return result

    # Circuit breaker check
    if _tracker.is_halted(symbol):
        result.status = "circuit_open"
        result.circuit_open = True
        # Still return primary — halting symbol-level trading is arbiter's job
        return result

    # Stale primary check
    if ws_age_sec > STALE_SEC:
        logger.warning(f"{symbol}: Kite WS tick is {ws_age_sec:.1f}s stale — switching to NSE feed")
        sec_ltp = fetch_nse_ltp(symbol)
        if sec_ltp and sec_ltp > 0:
            result.secondary_ltp = sec_ltp
            result.validated_ltp = sec_ltp
            result.status = "stale_fallback"
        else:
            result.status = "stale_no_secondary"
        return result

    # Fetch secondary (cached — free)
    sec_ltp = fetch_nse_ltp(symbol)

    if sec_ltp is None or sec_ltp <= 0:
        result.status = "secondary_unavailable"
        return result

    result.secondary_ltp = sec_ltp

    # Divergence check
    div_pct = abs(primary_ltp - sec_ltp) / primary_ltp * 100
    result.divergence_pct = round(div_pct, 3)

    if div_pct > DIVERGENCE_PCT:
        # Use conservative (lower) price to avoid buying on a spike
        conservative = min(primary_ltp, sec_ltp)
        result.validated_ltp = conservative
        result.status = "divergence"

        circuit_open = _tracker.record(symbol)
        result.circuit_open = circuit_open

        logger.warning(
            f"DUAL FEED DIVERGENCE: {symbol} "
            f"Kite={primary_ltp:.2f} NSE={sec_ltp:.2f} "
            f"div={div_pct:.2f}% — using conservative={conservative:.2f}"
        )

        try:
            from alerts import alert
            alert(
                f"⚠️ Price divergence {symbol}: "
                f"Kite=₹{primary_ltp:.2f} NSE=₹{sec_ltp:.2f} "
                f"({div_pct:.2f}%) — using ₹{conservative:.2f}"
            )
        except Exception:
            pass

    else:
        result.status = "ok"
        _tracker.clear(symbol)   # clear any prior divergence streak on a clean check

    return result


# ─────────────────────────────────────────────────────────────
# Bulk Reconciliation — for scan cycle (called from main.py)
# ─────────────────────────────────────────────────────────────

def reconcile_bulk(
    quotes: dict[str, dict],
) -> dict[str, ReconciliationResult]:
    """
    Reconcile a dict of {symbol: quote_dict} where each quote has at least:
      {"ltp": float, "ws_age_sec": float}

    Returns {symbol: ReconciliationResult}.
    Called once per scan cycle from main.py before arbiter.

    Uses a thread pool for NSE fetches (NSE API is I/O bound).
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    results: dict[str, ReconciliationResult] = {}

    def _do_one(sym: str, q: dict) -> tuple[str, ReconciliationResult]:
        ltp = float(q.get("ltp") or q.get("price") or 0)
        age = float(q.get("ws_age_sec", 0))
        return sym, reconcile(sym, ltp, age)

    with ThreadPoolExecutor(max_workers=min(20, len(quotes))) as pool:
        futures = {pool.submit(_do_one, s, q): s for s, q in quotes.items()}
        for f in as_completed(futures):
            try:
                sym, res = f.result(timeout=6)
                results[sym] = res
            except Exception as e:
                sym = futures[f]
                logger.warning(f"Reconcile failed for {sym}: {e}")
                r = ReconciliationResult()
                r.symbol = sym
                r.status = "error"
                r.validated_ltp = float(quotes[sym].get("ltp", 0))
                results[sym] = r

    return results


# ─────────────────────────────────────────────────────────────
# Status Summary (for dashboard / health check)
# ─────────────────────────────────────────────────────────────

def feed_health_summary(results: dict[str, ReconciliationResult]) -> dict:
    """
    Aggregate stats from a bulk reconcile result.
    Returns a dict suitable for logging / Prometheus metrics.
    """
    total = len(results)
    ok = sum(1 for r in results.values() if r.status == "ok")
    diverged = sum(1 for r in results.values() if r.status == "divergence")
    stale = sum(1 for r in results.values() if "stale" in r.status)
    unavail = sum(1 for r in results.values() if r.status == "secondary_unavailable")
    circuit = sum(1 for r in results.values() if r.circuit_open)

    return {
        "total":     total,
        "ok":        ok,
        "diverged":  diverged,
        "stale":     stale,
        "unavailable": unavail,
        "circuit_open": circuit,
        "ok_pct":    round(ok / total * 100, 1) if total else 0,
    }
