"""
fii_dii.py — NSE FII/DII Daily Activity Feed (Alternative Data)

Source: NSE India publishes daily FII/DII buy/sell data publicly at:
  https://www.nseindia.com/api/fiidiiTradeReact

What this gives you:
  - FII net buy/sell in equity (cash market) per day
  - DII net buy/sell in equity (cash market) per day
  - A rolling 5-day net flow signal

Why it matters:
  FII and DII are the two largest institutional participants in NSE.
  A sustained FII net-sell streak (e.g. -3 of last 5 days) is a reliable
  leading indicator of near-term market weakness — before it shows up in
  price or in ADX/EMA crossovers.

Signal generated:
  "bullish"  → FII net buyers 3+ of last 5 days AND 5-day net flow > 0
  "bearish"  → FII net sellers 3+ of last 5 days AND 5-day net flow < 0
  "neutral"  → otherwise

Integration with quant_score():
  The FII/DII signal is an additive regime overlay — it shifts the
  regime multiplier by ±FIIDII_SCORE_ADJUST if signal is bullish/bearish.
  It does NOT override the HMM regime; it augments it.

Usage:
  from fii_dii import get_fiidii_signal, print_fiidii_summary
  signal = get_fiidii_signal()          # "bullish" | "bearish" | "neutral"
  print_fiidii_summary()                # human-readable table

Cache:
  Data is cached to fii_dii_cache.json for 4 hours to avoid hammering NSE.
  NSE updates this once per day (after market close).
"""

import json
import logging
import os
import time
import urllib.request
from datetime import datetime, date
from typing import Optional

logger = logging.getLogger(__name__)

_CACHE_FILE    = "fii_dii_cache.json"
_CACHE_TTL_SEC = 4 * 3600   # 4 hours
_NSE_URL       = "https://www.nseindia.com/api/fiidiiTradeReact"

# NSE requires a browser-like User-Agent
_HEADERS = {
    "User-Agent":      "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept":          "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer":         "https://www.nseindia.com/",
}

_LOOKBACK_DAYS = 5   # days of FII flow used to compute signal


# ─────────────────────────────────────────────────────────────
# Cache Helpers
# ─────────────────────────────────────────────────────────────

def _load_cache() -> Optional[dict]:
    if not os.path.exists(_CACHE_FILE):
        return None
    try:
        with open(_CACHE_FILE) as f:
            data = json.load(f)
        age = time.time() - data.get("fetched_at", 0)
        if age > _CACHE_TTL_SEC:
            return None   # stale
        return data
    except Exception:
        return None


def _save_cache(payload: dict):
    try:
        payload["fetched_at"] = time.time()
        with open(_CACHE_FILE, "w") as f:
            json.dump(payload, f, indent=2)
    except Exception as e:
        logger.warning(f"FII/DII cache write failed: {e}")


# ─────────────────────────────────────────────────────────────
# Fetch from NSE
# ─────────────────────────────────────────────────────────────

def _fetch_nse() -> Optional[list]:
    """
    Fetch raw FII/DII data from NSE API.
    Returns list of daily records or None on failure.

    NSE returns ~10 recent trading days. Each record looks like:
    {
      "date": "16-Apr-2026",
      "category": "FII/FPI *",
      "buyValue": "12345.67",
      "sellValue": "9876.54",
      "netValue": "2469.13"
    }
    Records for DII have category = "DII"
    """
    try:
        req = urllib.request.Request(_NSE_URL, headers=_HEADERS)
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = json.loads(resp.read().decode())

        # NSE wraps data in a list directly
        if isinstance(raw, list):
            return raw
        # Some API versions nest under a key
        for key in ("data", "fiidii", "results"):
            if isinstance(raw, dict) and key in raw:
                return raw[key]

        logger.warning(f"FII/DII: unexpected response shape: {str(raw)[:200]}")
        return None
    except Exception as e:
        logger.warning(f"FII/DII fetch failed: {e}")
        return None


# ─────────────────────────────────────────────────────────────
# Parse & Organise
# ─────────────────────────────────────────────────────────────

def _parse_records(raw: list) -> dict:
    """
    Convert raw list into:
    {
      "fii": [{"date": "2026-04-16", "net": 2469.13}, ...],  # newest first
      "dii": [{"date": "2026-04-16", "net": 1234.56}, ...],
    }
    """
    fii_rows, dii_rows = [], []

    for rec in raw:
        cat = str(rec.get("category", "")).upper()
        try:
            net = float(str(rec.get("netValue", "0")).replace(",", ""))
        except ValueError:
            continue

        # Parse NSE date format: "16-Apr-2026" → "2026-04-16"
        raw_date = rec.get("date", "")
        try:
            dt = datetime.strptime(raw_date, "%d-%b-%Y")
            iso_date = dt.strftime("%Y-%m-%d")
        except ValueError:
            iso_date = raw_date

        entry = {"date": iso_date, "net": net}
        if "FII" in cat or "FPI" in cat:
            fii_rows.append(entry)
        elif "DII" in cat:
            dii_rows.append(entry)

    # Sort newest first
    fii_rows.sort(key=lambda x: x["date"], reverse=True)
    dii_rows.sort(key=lambda x: x["date"], reverse=True)
    return {"fii": fii_rows, "dii": dii_rows}


# ─────────────────────────────────────────────────────────────
# Signal Computation
# ─────────────────────────────────────────────────────────────

def _compute_signal(parsed: dict, lookback: int = _LOOKBACK_DAYS) -> dict:
    """
    Compute a directional signal from the last `lookback` FII days.

    Returns:
    {
      "signal":        "bullish" | "bearish" | "neutral",
      "fii_5d_net":    float,     # ₹ crore, 5-day sum
      "fii_buy_days":  int,       # days net positive in window
      "fii_sell_days": int,
      "dii_5d_net":    float,
      "latest_date":   str,
    }
    """
    fii = parsed.get("fii", [])[:lookback]
    dii = parsed.get("dii", [])[:lookback]

    if not fii:
        return {"signal": "neutral", "fii_5d_net": 0.0,
                "fii_buy_days": 0, "fii_sell_days": 0,
                "dii_5d_net": 0.0, "latest_date": ""}

    fii_nets    = [r["net"] for r in fii]
    fii_5d_net  = sum(fii_nets)
    fii_buy_days  = sum(1 for n in fii_nets if n > 0)
    fii_sell_days = sum(1 for n in fii_nets if n < 0)
    dii_5d_net  = sum(r["net"] for r in dii[:lookback]) if dii else 0.0
    latest_date = fii[0]["date"] if fii else ""

    # Signal rules
    if fii_buy_days >= 3 and fii_5d_net > 0:
        signal = "bullish"
    elif fii_sell_days >= 3 and fii_5d_net < 0:
        signal = "bearish"
    else:
        signal = "neutral"

    return {
        "signal":        signal,
        "fii_5d_net":    round(fii_5d_net, 2),
        "fii_buy_days":  fii_buy_days,
        "fii_sell_days": fii_sell_days,
        "dii_5d_net":    round(dii_5d_net, 2),
        "latest_date":   latest_date,
    }


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def get_fiidii_signal() -> dict:
    """
    Return the current FII/DII signal dict (cached for 4 hours).
    Falls back to neutral on any network or parse failure.

    Return format:
    {
      "signal":        "bullish" | "bearish" | "neutral",
      "fii_5d_net":    float,   # ₹ crore net FII flow, last 5 days
      "fii_buy_days":  int,
      "fii_sell_days": int,
      "dii_5d_net":    float,
      "latest_date":   str,     # date of most recent available data
    }
    """
    _NEUTRAL = {"signal": "neutral", "fii_5d_net": 0.0,
                "fii_buy_days": 0, "fii_sell_days": 0,
                "dii_5d_net": 0.0, "latest_date": ""}

    # Try cache first
    cached = _load_cache()
    if cached and "signal_result" in cached:
        logger.debug("FII/DII: serving from cache")
        return cached["signal_result"]

    # Fetch live
    raw = _fetch_nse()
    if raw is None:
        logger.warning("FII/DII: fetch failed — returning neutral signal")
        return _NEUTRAL

    parsed = _parse_records(raw)
    result = _compute_signal(parsed)

    _save_cache({"signal_result": result, "raw_parsed": parsed})
    logger.info(
        f"FII/DII signal: {result['signal'].upper()}  "
        f"FII 5d net=₹{result['fii_5d_net']:+,.0f}Cr  "
        f"({result['fii_buy_days']} buy / {result['fii_sell_days']} sell days)  "
        f"DII 5d=₹{result['dii_5d_net']:+,.0f}Cr  "
        f"as of {result['latest_date']}"
    )
    return result


def fiidii_regime_adjust(base_regime: str, signal: dict) -> str:
    """
    Optionally nudge the HMM regime based on FII/DII flow.

    Rules (conservative — only overrides range regime):
      range + FII bullish → bull
      range + FII bearish → bear
      bull/bear is NOT overridden (HMM/price takes precedence)

    This prevents the bot from going full-bull in a range market
    when big money is quietly selling.
    """
    fii_sig = signal.get("signal", "neutral")
    if base_regime == "range":
        if fii_sig == "bullish":
            logger.info("FII/DII: nudging range → bull (sustained FII buying)")
            return "bull"
        if fii_sig == "bearish":
            logger.info("FII/DII: nudging range → bear (sustained FII selling)")
            return "bear"
    return base_regime


def print_fiidii_summary():
    """Pretty-print the current FII/DII signal."""
    sig = get_fiidii_signal()
    icons = {"bullish": "🟢", "bearish": "🔴", "neutral": "🟡"}
    icon  = icons.get(sig["signal"], "⚪")
    print(f"\n  {icon} FII/DII Signal: {sig['signal'].upper()}")
    print(f"     FII 5-day net flow : ₹{sig['fii_5d_net']:+,.0f} Cr")
    print(f"     FII buy days       : {sig['fii_buy_days']} / 5")
    print(f"     FII sell days      : {sig['fii_sell_days']} / 5")
    print(f"     DII 5-day net flow : ₹{sig['dii_5d_net']:+,.0f} Cr")
    print(f"     Data as of         : {sig['latest_date']}")


# ─────────────────────────────────────────────────────────────
# Standalone test
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-8s: %(message)s")
    print_fiidii_summary()
