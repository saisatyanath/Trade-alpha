"""
options_alpha.py — NIFTY EDGE v30: Options-Derived Alpha Signals

Free signals from NSE public options chain API.
No paid data required — NSE publishes full options chain in real time.

Signals:
  1. Put-Call Ratio (PCR) — OI-based
       High PCR (>1.3): excess put buying → contrarian bullish (fear peak)
       Low  PCR (<0.7): excess call buying → contrarian bearish (greed peak)

  2. IV Skew — OTM put IV vs OTM call IV
       Positive skew (put IV > call IV): downside fear → defensive
       Negative skew (call IV > put IV): speculative greed → bearish contrarian

  3. Max Pain Strike
       Price gravitates toward max pain by expiry (institutional hedging).
       Distance from current price to max pain = directional bias.

  4. Options OI Change (unwinding vs accumulation)
       Rising OI + rising price = bullish confirmation
       Rising OI + falling price = bearish pressure
       Falling OI = unwinding (regime change signal)

  5. Nifty 50 index-level PCR (market sentiment)
       Used as a macro overlay input (complements macro_regime.py)

All signals are cached for CACHE_TTL_SEC (default 15 minutes intraday).
Falls back to 0.0 (neutral) on any API failure — never blocks trading.

Usage:
    from options_alpha import get_options_signals
    sig = get_options_signals("RELIANCE")
    # sig["pcr_score"]      ∈ [-1, +1]
    # sig["skew_score"]     ∈ [-1, +1]
    # sig["max_pain_score"] ∈ [-1, +1]
    # sig["oi_trend_score"] ∈ [-1, +1]
    # sig["composite"]      ∈ [-1, +1]

    # Market-level signal (Nifty index):
    mkt = get_market_sentiment()
    # mkt["nifty_pcr"]       float
    # mkt["nifty_pcr_score"] ∈ [-1, +1]
"""

import json
import logging
import time
from datetime import datetime
from typing import Optional

import numpy as np
import requests

import config

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────
_CACHE_TTL     = getattr(config, "OPTIONS_CACHE_TTL_SEC",    900)   # 15 min
_PCR_BULL_THR  = getattr(config, "OPTIONS_PCR_BULL",         1.3)   # PCR above this → bullish
_PCR_BEAR_THR  = getattr(config, "OPTIONS_PCR_BEAR",         0.7)   # PCR below this → bearish
_SKEW_THR      = getattr(config, "OPTIONS_SKEW_THRESHOLD",   0.05)  # 5% IV difference meaningful
_TIMEOUT       = getattr(config, "OPTIONS_REQUEST_TIMEOUT",  5)
_W_PCR         = getattr(config, "OPTIONS_W_PCR",            0.35)
_W_SKEW        = getattr(config, "OPTIONS_W_SKEW",           0.30)
_W_PAIN        = getattr(config, "OPTIONS_W_MAXPAIN",        0.20)
_W_OI          = getattr(config, "OPTIONS_W_OI_TREND",       0.15)

# NSE API headers (required — NSE rejects requests without Referer)
_NSE_HEADERS = {
    "User-Agent":      "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                       "AppleWebKit/537.36 (KHTML, like Gecko) "
                       "Chrome/120.0.0.0 Safari/537.36",
    "Accept":          "application/json",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer":         "https://www.nseindia.com/",
    "Connection":      "keep-alive",
}

# ── In-process cache ──────────────────────────────────────────
_cache: dict = {}   # key → {"data": ..., "ts": float}
_session: Optional[requests.Session] = None


def _get_session() -> requests.Session:
    """Reuse one session with NSE cookies to avoid repeated 401s."""
    global _session
    if _session is None:
        _session = requests.Session()
        _session.headers.update(_NSE_HEADERS)
        try:
            # NSE requires a cookie handshake before any API call
            _session.get("https://www.nseindia.com/", timeout=_TIMEOUT)
        except Exception:
            pass
    return _session


def _nse_fetch(url: str) -> Optional[dict]:
    """Fetch a JSON endpoint from NSE with caching and error handling."""
    cache_entry = _cache.get(url)
    if cache_entry and (time.time() - cache_entry["ts"]) < _CACHE_TTL:
        return cache_entry["data"]

    try:
        sess = _get_session()
        resp = sess.get(url, timeout=_TIMEOUT)
        if resp.status_code == 401:
            # Cookie expired — re-initialise session
            global _session
            _session = None
            sess = _get_session()
            resp = sess.get(url, timeout=_TIMEOUT)
        if resp.status_code != 200:
            return None
        data = resp.json()
        _cache[url] = {"data": data, "ts": time.time()}
        return data
    except Exception as e:
        logger.debug(f"NSE options fetch failed ({url}): {e}")
        return None


# ─────────────────────────────────────────────────────────────
# Options Chain Parser
# ─────────────────────────────────────────────────────────────

def _fetch_options_chain(symbol: str) -> Optional[dict]:
    """
    Fetch NSE options chain for a symbol.
    For index options (NIFTY, BANKNIFTY): uses index endpoint.
    For equity options: uses equity endpoint.

    Returns parsed chain dict or None on failure.
    """
    is_index = symbol.upper() in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY")

    if is_index:
        url = f"https://www.nseindia.com/api/option-chain-indices?symbol={symbol.upper()}"
    else:
        url = f"https://www.nseindia.com/api/option-chain-equities?symbol={symbol.upper()}"

    return _nse_fetch(url)


def _parse_chain(data: dict) -> Optional[dict]:
    """
    Extract key metrics from the raw NSE options chain response.

    Returns:
        {
            "strikes":          list of strike prices
            "spot":             float (underlying price)
            "expiries":         list of expiry strings
            "near_expiry":      str (nearest expiry)
            "calls":            {strike: {"oi": int, "iv": float, "ltp": float, "oi_chng": int}}
            "puts":             {strike: {"oi": int, "iv": float, "ltp": float, "oi_chng": int}}
            "total_call_oi":    int
            "total_put_oi":     int
            "pcr":              float (put OI / call OI)
        }
    """
    try:
        records = data.get("records", {})
        spot    = float(records.get("underlyingValue", 0) or 0)
        expiries = records.get("expiryDates", [])
        if not expiries:
            return None
        near_expiry = expiries[0]

        calls: dict = {}
        puts:  dict = {}

        for item in records.get("data", []):
            if item.get("expiryDate") != near_expiry:
                continue
            strike = float(item.get("strikePrice", 0))
            if strike <= 0:
                continue

            if "CE" in item:
                ce = item["CE"]
                calls[strike] = {
                    "oi":       int(ce.get("openInterest",        0) or 0),
                    "oi_chng":  int(ce.get("changeinOpenInterest", 0) or 0),
                    "iv":       float(ce.get("impliedVolatility",  0) or 0),
                    "ltp":      float(ce.get("lastPrice",          0) or 0),
                }
            if "PE" in item:
                pe = item["PE"]
                puts[strike] = {
                    "oi":       int(pe.get("openInterest",        0) or 0),
                    "oi_chng":  int(pe.get("changeinOpenInterest", 0) or 0),
                    "iv":       float(pe.get("impliedVolatility",  0) or 0),
                    "ltp":      float(pe.get("lastPrice",          0) or 0),
                }

        total_call_oi = sum(c["oi"] for c in calls.values())
        total_put_oi  = sum(p["oi"] for p in puts.values())
        pcr = total_put_oi / max(total_call_oi, 1)

        return {
            "strikes":        sorted(calls.keys() | puts.keys()),
            "spot":           spot,
            "expiries":       expiries,
            "near_expiry":    near_expiry,
            "calls":          calls,
            "puts":           puts,
            "total_call_oi":  total_call_oi,
            "total_put_oi":   total_put_oi,
            "pcr":            round(pcr, 4),
        }
    except Exception as e:
        logger.debug(f"Options chain parse error: {e}")
        return None


# ─────────────────────────────────────────────────────────────
# Signal 1: PCR Score
# ─────────────────────────────────────────────────────────────

def _pcr_score(pcr: float) -> float:
    """
    Convert Put-Call Ratio to a directional score in [-1, +1].

    Interpretation:
      PCR is a CONTRARIAN indicator:
        High PCR → everyone is buying puts → fear peak → contrarian BULLISH
        Low  PCR → everyone is buying calls → greed peak → contrarian BEARISH

    Thresholds (empirical for NSE):
      PCR > 1.5:  extreme fear      → +1.0
      PCR > 1.3:  elevated fear     → +0.6
      PCR 1.0–1.3: mild put skew   →  0.0 to +0.3
      PCR 0.7–1.0: mild call skew  →  0.0 to -0.3
      PCR < 0.7:  elevated greed   → -0.6
      PCR < 0.5:  extreme greed    → -1.0
    """
    if   pcr > 1.5: return  1.0
    elif pcr > 1.3: return  0.6
    elif pcr > 1.1: return  0.3
    elif pcr > 0.9: return  0.0
    elif pcr > 0.7: return -0.3
    elif pcr > 0.5: return -0.6
    else:           return -1.0


# ─────────────────────────────────────────────────────────────
# Signal 2: IV Skew Score
# ─────────────────────────────────────────────────────────────

def _skew_score(spot: float, calls: dict, puts: dict) -> float:
    """
    Compute IV skew: OTM put IV vs OTM call IV.

    Method:
      1. Find OTM put nearest to spot × 0.95 (5% OTM put)
      2. Find OTM call nearest to spot × 1.05 (5% OTM call)
      3. skew = (put_IV - call_IV) / ((put_IV + call_IV) / 2)

    Positive skew (put IV > call IV):
      → Market is paying more for downside protection → bearish fear
      → Score: NEGATIVE (defensive, size down)

    Negative skew (call IV > put IV):
      → Market chasing upside → speculative greed
      → Score: POSITIVE contrarian signal is ambiguous — mild negative

    NOTE: For an individual stock (vs index), high call IV can also
    mean takeover/event speculation — not purely bearish.
    """
    if spot <= 0 or not calls or not puts:
        return 0.0

    # Target OTM strikes
    target_put_strike  = spot * 0.95
    target_call_strike = spot * 1.05

    # Find nearest available strikes
    put_strikes  = [s for s in puts  if s < spot]
    call_strikes = [s for s in calls if s > spot]

    if not put_strikes or not call_strikes:
        return 0.0

    otm_put_strike  = min(put_strikes,  key=lambda s: abs(s - target_put_strike))
    otm_call_strike = min(call_strikes, key=lambda s: abs(s - target_call_strike))

    put_iv  = puts[otm_put_strike].get("iv",  0.0)
    call_iv = calls[otm_call_strike].get("iv", 0.0)

    if put_iv <= 0 or call_iv <= 0:
        return 0.0

    mid_iv = (put_iv + call_iv) / 2
    skew   = (put_iv - call_iv) / (mid_iv + 1e-9)

    # Positive skew = fear = size down (negative score)
    # Extreme positive skew (>0.5) → market crash fear → -1.0
    if   skew >  0.5: return -1.0
    elif skew >  0.2: return -0.5
    elif skew >  0.1: return -0.2
    elif skew > -0.1: return  0.0
    elif skew > -0.2: return  0.2
    else:             return  0.5   # call IV much higher — speculative


# ─────────────────────────────────────────────────────────────
# Signal 3: Max Pain Score
# ─────────────────────────────────────────────────────────────

def _max_pain_score(spot: float, calls: dict, puts: dict) -> float:
    """
    Compute the max pain strike — the price at which total option writer
    loss is minimised (i.e. option buyers lose most).

    Theory: institutions (option writers) have the resources to influence
    price near expiry toward max pain. This is an imperfect but documented
    tendency.

    Score:
      If spot < max_pain: price likely to rise → POSITIVE score
      If spot > max_pain: price likely to fall → NEGATIVE score
      Distance from max pain drives score magnitude.
    """
    if spot <= 0 or not calls or not puts:
        return 0.0

    strikes = sorted(set(list(calls.keys()) + list(puts.keys())))
    if len(strikes) < 3:
        return 0.0

    min_loss = float("inf")
    max_pain_strike = spot

    for candidate in strikes:
        # Total loss to call writers at this price
        call_loss = sum(
            max(0, candidate - s) * data["oi"]
            for s, data in calls.items()
        )
        # Total loss to put writers at this price
        put_loss = sum(
            max(0, s - candidate) * data["oi"]
            for s, data in puts.items()
        )
        total_loss = call_loss + put_loss
        if total_loss < min_loss:
            min_loss           = total_loss
            max_pain_strike    = candidate

    distance_pct = (max_pain_strike - spot) / spot   # positive = above spot

    # Map distance to score: 5% away → ±1.0, diminishes closer
    score = float(np.clip(distance_pct / 0.05, -1.0, 1.0))
    return round(score, 3)


# ─────────────────────────────────────────────────────────────
# Signal 4: OI Trend Score
# ─────────────────────────────────────────────────────────────

def _oi_trend_score(calls: dict, puts: dict) -> float:
    """
    Analyse OI changes to detect accumulation vs unwinding.

    Net OI Change = sum(call OI change) - sum(put OI change)

    Rising net call OI + (assumed) rising price → bullish accumulation → positive
    Rising net put OI  + (assumed) rising price → hedging → slightly negative
    Falling OI overall → unwinding → regime change warning → negative

    Since we don't have price direction context here, we use:
      net_chng > 0: calls being added more than puts → mild bullish
      net_chng < 0: puts being added more than calls → mild bearish
      Large negative total (unwinding) → strong negative
    """
    total_call_chng = sum(c.get("oi_chng", 0) for c in calls.values())
    total_put_chng  = sum(p.get("oi_chng", 0) for p in puts.values())
    total_oi        = sum(c["oi"] for c in calls.values()) + sum(p["oi"] for p in puts.values())

    if total_oi <= 0:
        return 0.0

    net_chng   = total_call_chng - total_put_chng
    total_chng = total_call_chng + total_put_chng

    # Normalise by total OI to get a meaningful ratio
    net_ratio   = net_chng   / (total_oi + 1)
    total_ratio = total_chng / (total_oi + 1)

    # Unwinding detection: total OI contracting significantly
    if total_ratio < -0.05:
        return -0.5   # regime change / unwinding

    # Net direction signal
    if   net_ratio >  0.03: return  0.6
    elif net_ratio >  0.01: return  0.3
    elif net_ratio > -0.01: return  0.0
    elif net_ratio > -0.03: return -0.3
    else:                   return -0.6


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def get_options_signals(symbol: str) -> dict:
    """
    Compute all options-derived signals for a symbol.

    Returns:
        {
            "pcr":            float  — raw put-call ratio
            "pcr_score":      float  — ∈ [-1, +1], contrarian
            "skew_score":     float  — ∈ [-1, +1], IV skew
            "max_pain":       float  — max pain strike price
            "max_pain_score": float  — ∈ [-1, +1], directional
            "oi_trend_score": float  — ∈ [-1, +1], accumulation signal
            "composite":      float  — ∈ [-1, +1], weighted composite
            "near_expiry":    str    — expiry date used
            "spot":           float  — underlying price from chain
            "data_ok":        bool   — False if API failed
        }
    """
    null_result = {
        "pcr": 1.0, "pcr_score": 0.0, "skew_score": 0.0,
        "max_pain": 0.0, "max_pain_score": 0.0, "oi_trend_score": 0.0,
        "composite": 0.0, "near_expiry": "", "spot": 0.0, "data_ok": False,
    }

    try:
        raw  = _fetch_options_chain(symbol)
        if not raw:
            return null_result

        chain = _parse_chain(raw)
        if not chain or chain["spot"] <= 0:
            return null_result

        spot    = chain["spot"]
        calls   = chain["calls"]
        puts    = chain["puts"]
        pcr     = chain["pcr"]

        pcr_score   = _pcr_score(pcr)
        skew_score  = _skew_score(spot, calls, puts)
        pain_score  = _max_pain_score(spot, calls, puts)
        oi_score    = _oi_trend_score(calls, puts)

        # Weighted composite
        w_sum     = _W_PCR + _W_SKEW + _W_PAIN + _W_OI
        composite = (
            pcr_score  * _W_PCR  +
            skew_score * _W_SKEW +
            pain_score * _W_PAIN +
            oi_score   * _W_OI
        ) / w_sum

        composite = float(np.clip(composite, -1.0, 1.0))

        logger.debug(
            f"Options [{symbol}]: PCR={pcr:.2f}({pcr_score:+.1f}) "
            f"skew={skew_score:+.1f} pain={pain_score:+.1f} "
            f"oi={oi_score:+.1f} → composite={composite:+.2f}"
        )

        return {
            "pcr":             round(pcr, 4),
            "pcr_score":       round(pcr_score, 3),
            "skew_score":      round(skew_score, 3),
            "max_pain":        chain.get("max_pain_strike", 0.0),
            "max_pain_score":  round(pain_score, 3),
            "oi_trend_score":  round(oi_score, 3),
            "composite":       round(composite, 3),
            "near_expiry":     chain["near_expiry"],
            "spot":            spot,
            "total_call_oi":   chain["total_call_oi"],
            "total_put_oi":    chain["total_put_oi"],
            "data_ok":         True,
        }

    except Exception as e:
        logger.warning(f"Options signals failed for {symbol}: {e}")
        return null_result


def get_market_sentiment() -> dict:
    """
    Fetch Nifty 50 index-level options sentiment.
    Used as a market-wide overlay (fed into macro_regime composite).

    Returns:
        {
            "nifty_pcr":       float
            "nifty_pcr_score": float  ∈ [-1, +1]
            "nifty_composite": float  ∈ [-1, +1]
            "banknifty_pcr":   float
            "data_ok":         bool
        }
    """
    try:
        nifty_sig = get_options_signals("NIFTY")
        bnk_sig   = get_options_signals("BANKNIFTY")

        nifty_pcr   = nifty_sig["pcr"]
        bnk_pcr     = bnk_sig["pcr"]
        # Weighted: Nifty 70%, BankNifty 30%
        combined_pcr = 0.70 * nifty_pcr + 0.30 * bnk_pcr
        composite    = 0.70 * nifty_sig["composite"] + 0.30 * bnk_sig["composite"]

        return {
            "nifty_pcr":         round(nifty_pcr, 4),
            "nifty_pcr_score":   nifty_sig["pcr_score"],
            "nifty_composite":   nifty_sig["composite"],
            "banknifty_pcr":     round(bnk_pcr, 4),
            "banknifty_composite": bnk_sig["composite"],
            "combined_pcr":      round(combined_pcr, 4),
            "market_composite":  round(float(np.clip(composite, -1, 1)), 3),
            "data_ok":           nifty_sig["data_ok"],
        }
    except Exception as e:
        logger.warning(f"Market sentiment fetch failed: {e}")
        return {
            "nifty_pcr": 1.0, "nifty_pcr_score": 0.0,
            "nifty_composite": 0.0, "banknifty_pcr": 1.0,
            "banknifty_composite": 0.0, "combined_pcr": 1.0,
            "market_composite": 0.0, "data_ok": False,
        }


def print_options_report(symbol: str):
    """Print a formatted options signal report."""
    sig = get_options_signals(symbol)
    print(f"\n─── Options Signals [{symbol}] ──────────────────────────")
    if not sig["data_ok"]:
        print("  ⚠️  Data unavailable — all signals neutral")
        return
    print(f"  Spot:          ₹{sig['spot']:,.2f}")
    print(f"  Near Expiry:   {sig['near_expiry']}")
    print(f"  PCR:           {sig['pcr']:.3f}  → score {sig['pcr_score']:+.2f}")
    print(f"  IV Skew:       score {sig['skew_score']:+.2f}")
    print(f"  Max Pain:      ₹{sig['max_pain']:,.0f}  → score {sig['max_pain_score']:+.2f}")
    print(f"  OI Trend:      score {sig['oi_trend_score']:+.2f}")
    print(f"  ► Composite:   {sig['composite']:+.3f}")
    print(f"─────────────────────────────────────────────────────────\n")
