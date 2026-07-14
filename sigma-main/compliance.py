"""
compliance.py — NIFTY EDGE v27: SEBI Regulatory Compliance Layer

Gate G16 in arbiter.py — runs before any BUY order is placed.

Checks enforced
───────────────
  1. F&O BAN LIST
     SEBI places scrips in the F&O ban period when open interest exceeds
     95% of market-wide position limits (MWPL). Trading in the banned
     scrip's F&O contracts is prohibited. This module:
       a. Fetches the daily ban list from NSE (publicly available CSV)
       b. Blocks any BUY signal for a banned scrip
       c. Allows SELL (exit) of existing positions — bans don't force exits

  2. CIRCUIT BREAKER PRE-CHECK
     NSE applies 5%, 10%, 20% price bands (circuit breakers) on individual
     scrips. Orders placed at the limit price may queue indefinitely.
     This module checks if the last traded price is within 1% of a circuit
     breaker limit and warns/blocks new BUY orders to avoid partial fills.

  3. SEBI POSITION LIMITS (simplified)
     For retail accounts:
       • Single stock: max 1% of free-float market cap OR ₹5 Cr, whichever is lower
       • This simplified implementation enforces a configurable ₹ hard cap
         per position (COMPLIANCE_MAX_POSITION_INR, default ₹25L)
       • Full MWPL enforcement requires NSE OPTT data — flagged as TODO

  4. TRADING HALT DETECTION
     If a scrip has been suspended/delisted, reject all orders.

Data sources
────────────
  F&O ban list: https://www1.nseindia.com/content/fo/fo_secban.csv
                (published daily by NSE, free, no auth required)
  Circuit breakers: derived from the price band field in the Kite quote
                    (already fetched by data_engine)

Caching
───────
  Ban list fetched once per session (at startup + daily refresh at 09:05).
  Results cached in compliance_cache.json with a TTL of 6 hours.
  If the fetch fails, the last known list is used with a staleness warning.

Config keys
───────────
  COMPLIANCE_ENABLED              = True
  COMPLIANCE_BAN_LIST_URL         = "https://www1.nseindia.com/content/fo/fo_secban.csv"
  COMPLIANCE_BAN_LIST_TTL_HOURS   = 6
  COMPLIANCE_MAX_POSITION_INR     = 2_500_000   # ₹25L per position hard cap
  COMPLIANCE_CIRCUIT_WARN_PCT     = 1.0         # warn if within 1% of circuit limit
  COMPLIANCE_CIRCUIT_BLOCK_PCT    = 0.3         # block if within 0.3% of circuit limit
  COMPLIANCE_CACHE_FILE           = "compliance_cache.json"

Integration (arbiter.py — Gate G16, after G15 factor risk):
  from compliance import check_compliance
  cc = check_compliance(sym, ltp, proposed_value_inr)
  if cc["blocked"]:
      return _skip("G16_COMPLIANCE", cc["reason"])
  if cc["warned"]:
      logger.warning(f"G16 compliance warn [{sym}]: {cc['reason']}")
"""

import json
import logging
import os
import time
from datetime import datetime, date
from pathlib import Path
from typing import Optional

import config

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────
_ENABLED         = getattr(config, "COMPLIANCE_ENABLED",            True)
_BAN_URL         = getattr(config, "COMPLIANCE_BAN_LIST_URL",
                           "https://www1.nseindia.com/content/fo/fo_secban.csv")
_BAN_TTL_HOURS   = getattr(config, "COMPLIANCE_BAN_LIST_TTL_HOURS", 6)
_MAX_POS_INR     = getattr(config, "COMPLIANCE_MAX_POSITION_INR",   2_500_000)
_CIRC_WARN_PCT   = getattr(config, "COMPLIANCE_CIRCUIT_WARN_PCT",   1.0)
_CIRC_BLOCK_PCT  = getattr(config, "COMPLIANCE_CIRCUIT_BLOCK_PCT",  0.3)
_CACHE_FILE      = getattr(config, "COMPLIANCE_CACHE_FILE",         "compliance_cache.json")

# ── In-memory cache ───────────────────────────────────────────
_ban_set:        set  = set()
_ban_fetched_at: float = 0.0
_halt_set:       set  = set()   # scrips with trading halt / suspension


# ─────────────────────────────────────────────────────────────
# F&O Ban List
# ─────────────────────────────────────────────────────────────

def _load_cache() -> dict:
    try:
        if os.path.exists(_CACHE_FILE):
            with open(_CACHE_FILE) as f:
                return json.load(f)
    except Exception:
        pass
    return {}


def _save_cache(data: dict) -> None:
    try:
        with open(_CACHE_FILE, "w") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        logger.debug(f"compliance cache save failed: {e}")


def refresh_ban_list(force: bool = False) -> bool:
    """
    Fetch the NSE F&O ban list and update the in-memory set.
    Returns True if the list was refreshed (from network or cache).
    Uses cached data if TTL has not expired.
    """
    global _ban_set, _ban_fetched_at

    now = time.time()
    ttl_seconds = _BAN_TTL_HOURS * 3600

    # Check in-memory TTL first
    if not force and _ban_fetched_at > 0 and (now - _ban_fetched_at) < ttl_seconds:
        return True

    # Try network fetch
    try:
        import urllib.request
        headers = {"User-Agent": "Mozilla/5.0"}
        req = urllib.request.Request(_BAN_URL, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")

        symbols = set()
        for line in raw.splitlines():
            line = line.strip()
            if not line or line.lower().startswith("symbol"):
                continue
            # NSE CSV: first column is the symbol
            sym = line.split(",")[0].strip().upper()
            if sym:
                symbols.add(sym)

        _ban_set = symbols
        _ban_fetched_at = now

        cache = _load_cache()
        cache["ban_list"]       = list(symbols)
        cache["ban_fetched_at"] = now
        cache["ban_date"]       = date.today().isoformat()
        _save_cache(cache)

        logger.info(f"Compliance: F&O ban list refreshed — {len(symbols)} symbols banned")
        return True

    except Exception as e:
        logger.warning(f"Compliance: F&O ban list fetch failed ({e}) — using cached list")

    # Fall back to disk cache
    cache = _load_cache()
    if "ban_list" in cache:
        _ban_set = set(cache["ban_list"])
        _ban_fetched_at = cache.get("ban_fetched_at", 0)
        staleness_h = (now - _ban_fetched_at) / 3600
        if staleness_h > 24:
            logger.warning(
                f"Compliance: ban list is {staleness_h:.1f}h stale — "
                f"F&O ban checks may be inaccurate"
            )
        return True

    logger.error("Compliance: no ban list available (no cache, no network) — ban check disabled")
    return False


def is_banned(symbol: str) -> bool:
    """Return True if the symbol is currently in the F&O ban period."""
    return symbol.upper() in _ban_set


# ─────────────────────────────────────────────────────────────
# Circuit Breaker Detection
# ─────────────────────────────────────────────────────────────

def _get_circuit_limits(symbol: str, ltp: float) -> Optional[dict]:
    """
    Fetch upper/lower circuit limits from Kite quote.

    Kite returns "upper_circuit_limit" / "lower_circuit_limit" for most NSE
    equities. These fields are absent for indices and some F&O instruments.

    Falls back to a price-band heuristic when Kite fields are unavailable:
      - Default NSE band for most stocks: ±20% of prev_close (T2T: ±5%)
      - Heuristic uses ±20% as the conservative default.
    Falls back to None only if ltp itself is unavailable.
    """
    try:
        from data_engine import get_quote
        quote = get_quote(symbol)
        if not quote:
            return None

        upper = quote.get("upper_circuit_limit")
        lower = quote.get("lower_circuit_limit")

        # Kite sometimes returns 0 instead of None for instruments without limits
        if upper and lower and float(upper) > 0 and float(lower) > 0 and float(upper) > float(lower):
            return {"upper": float(upper), "lower": float(lower), "source": "kite"}

        # Heuristic fallback: ±20% of prev_close (NSE standard band for most equities)
        prev_close = quote.get("prev_close") or ltp
        if prev_close and prev_close > 0:
            return {
                "upper":  round(prev_close * 1.20, 2),
                "lower":  round(prev_close * 0.80, 2),
                "source": "heuristic_20pct",
            }
    except Exception as _e:
        logger.debug(f"circuit limit fetch failed for {symbol}: {_e}")
    return None


def check_circuit_breaker(symbol: str, ltp: float) -> dict:
    """
    Check if ltp is within circuit breaker proximity.
    Returns {"status": "ok"|"warn"|"block", "reason": str}.
    """
    limits = _get_circuit_limits(symbol, ltp)
    if not limits:
        return {"status": "ok", "reason": "circuit limits unavailable — skipping check"}

    upper = limits["upper"]
    lower = limits["lower"]

    # Proximity to upper circuit (BUY at upper circuit = order may not fill)
    pct_to_upper = (upper - ltp) / upper * 100 if upper > 0 else 100
    # Proximity to lower circuit (relevant for SELL)
    pct_to_lower = (ltp - lower) / lower * 100 if lower > 0 else 100

    if pct_to_upper <= _CIRC_BLOCK_PCT:
        return {
            "status": "block",
            "reason": f"LTP ₹{ltp} is within {pct_to_upper:.2f}% of upper circuit ₹{upper} — BUY order unlikely to fill",
        }
    if pct_to_upper <= _CIRC_WARN_PCT:
        return {
            "status": "warn",
            "reason": f"LTP ₹{ltp} is within {pct_to_upper:.2f}% of upper circuit ₹{upper} — fill risk elevated",
        }
    if pct_to_lower <= _CIRC_BLOCK_PCT:
        return {
            "status": "block",
            "reason": f"LTP ₹{ltp} is within {pct_to_lower:.2f}% of lower circuit ₹{lower} — market in extreme sell-off",
        }

    return {"status": "ok", "reason": ""}


# ─────────────────────────────────────────────────────────────
# Position Size Limit (SEBI retail cap)
# ─────────────────────────────────────────────────────────────

def check_position_limit(symbol: str, proposed_qty: int, ltp: float) -> dict:
    """
    Check proposed position value against SEBI/config position cap.
    Returns {"ok": bool, "reason": str, "proposed_inr": float, "limit_inr": float}.
    """
    proposed_inr = proposed_qty * ltp
    if proposed_inr > _MAX_POS_INR:
        return {
            "ok":           False,
            "reason":       f"Proposed position ₹{proposed_inr:,.0f} exceeds limit ₹{_MAX_POS_INR:,.0f}",
            "proposed_inr": proposed_inr,
            "limit_inr":    _MAX_POS_INR,
        }
    return {
        "ok":           True,
        "reason":       "",
        "proposed_inr": proposed_inr,
        "limit_inr":    _MAX_POS_INR,
    }


# ─────────────────────────────────────────────────────────────
# Trading Halt / Suspension Detection
# ─────────────────────────────────────────────────────────────

def flag_halt(symbol: str, reason: str = "") -> None:
    """Mark a symbol as halted/suspended — all orders blocked until cleared."""
    _halt_set.add(symbol.upper())
    logger.warning(f"Compliance: {symbol} flagged as HALTED — {reason}")


def clear_halt(symbol: str) -> None:
    _halt_set.discard(symbol.upper())


def is_halted(symbol: str) -> bool:
    return symbol.upper() in _halt_set


# ─────────────────────────────────────────────────────────────
# Master Gate — called from arbiter.py G16
# ─────────────────────────────────────────────────────────────

def check_compliance(
    symbol:        str,
    ltp:           float,
    proposed_qty:  int   = 0,
    side:          str   = "BUY",
) -> dict:
    """
    Run all compliance checks for a proposed order.

    Returns:
        blocked  : bool   — do NOT place this order
        warned   : bool   — place with caution, log warning
        reason   : str    — human-readable explanation
        checks   : dict   — per-check results for audit trail
    """
    if not _ENABLED:
        return {"blocked": False, "warned": False, "reason": "compliance disabled", "checks": {}}

    checks: dict = {}

    # ── 1. Trading halt ──────────────────────────────────────
    if is_halted(symbol):
        return {
            "blocked": True, "warned": False,
            "reason": f"{symbol} is flagged as halted/suspended",
            "checks": {"halt": True},
        }

    # ── 2. F&O ban — blocks BUY of banned scrip ──────────────
    # Note: SELL (exit) of an existing position is still allowed.
    # NSE bans only prohibit OPENING new F&O positions; cash equity
    # positions are not directly prohibited but we block new BUY
    # as a conservative default to avoid holding into forced unwind.
    if side == "BUY":
        # Refresh ban list if stale
        refresh_ban_list()
        if is_banned(symbol):
            checks["fo_ban"] = True
            return {
                "blocked": True, "warned": False,
                "reason": f"{symbol} is in F&O ban period — new BUY blocked (SEBI MWPL exceeded)",
                "checks": checks,
            }
    checks["fo_ban"] = False

    # ── 3. Circuit breaker ───────────────────────────────────
    if side == "BUY":
        cb = check_circuit_breaker(symbol, ltp)
        checks["circuit_breaker"] = cb["status"]
        if cb["status"] == "block":
            return {
                "blocked": True, "warned": False,
                "reason": cb["reason"],
                "checks": checks,
            }
        if cb["status"] == "warn":
            # Don't block — warn and continue
            return {
                "blocked": False, "warned": True,
                "reason": cb["reason"],
                "checks": checks,
            }

    # ── 4. Position size limit ───────────────────────────────
    if side == "BUY" and proposed_qty > 0:
        pl = check_position_limit(symbol, proposed_qty, ltp)
        checks["position_limit"] = pl["ok"]
        if not pl["ok"]:
            return {
                "blocked": True, "warned": False,
                "reason": pl["reason"],
                "checks": checks,
            }

    return {"blocked": False, "warned": False, "reason": "", "checks": checks}


# ─────────────────────────────────────────────────────────────
# Startup Initialisation
# ─────────────────────────────────────────────────────────────

def initialise() -> None:
    """Call at bot startup to pre-load ban list."""
    if _ENABLED:
        refresh_ban_list(force=True)
        logger.info(f"Compliance initialised: {len(_ban_set)} symbols in F&O ban list")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="NIFTY EDGE v27 — Compliance checker")
    parser.add_argument("--ban-list",   action="store_true", help="Print current F&O ban list")
    parser.add_argument("--check",      metavar="SYMBOL",    help="Check a specific symbol")
    parser.add_argument("--verify-audit", action="store_true", help="Verify audit chain integrity")
    args = parser.parse_args()

    if args.ban_list:
        refresh_ban_list(force=True)
        print(f"\nF&O Ban List ({len(_ban_set)} symbols):")
        for s in sorted(_ban_set):
            print(f"  {s}")

    if args.check:
        refresh_ban_list(force=True)
        result = check_compliance(args.check.upper(), ltp=100.0, proposed_qty=100)
        print(f"\nCompliance check for {args.check.upper()}:")
        print(json.dumps(result, indent=2))

    if args.verify_audit:
        from trade_journal import verify_audit_chain
        result = verify_audit_chain()
        print(f"\nAudit chain verification: {result}")
