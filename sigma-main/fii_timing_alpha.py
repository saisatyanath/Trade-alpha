"""
fii_timing_alpha.py — NIFTY EDGE v30: FII/DII Intraday Provisional Timing Signal

Free signal from NSE's provisional FII/DII net buy/sell data published
intraday (typically 4:30 PM) and confirmed EOD.

Why timing matters more than level:
  The existing fii_dii.py uses the daily net flow level.
  This module extracts the RATE OF CHANGE and ACCELERATION of FII flows
  to detect regime inflections BEFORE they're obvious in price:

  1. Flow momentum:  FII net flow this week vs last week
  2. Flow trend:     Is FII net flow accelerating or decelerating?
  3. DII counter-flow:  When DII is buying while FII is selling (or vice
     versa), DII is often absorbing supply. DII vs FII divergence predicts
     bottoms/tops better than either alone.
  4. Flow concentration: Are flows concentrated in a few days (panic/euphoria)
     or distributed (structural)?

All data is fetched from NSE's public API — no subscription required.
Provisional data is published by NSE by ~5PM on trading days.

Usage:
    from fii_timing_alpha import get_fii_timing_signal
    sig = get_fii_timing_signal()
    # sig["momentum_score"]      ∈ [-1, +1]
    # sig["divergence_score"]    ∈ [-1, +1]  (FII vs DII disagreement)
    # sig["acceleration_score"]  ∈ [-1, +1]
    # sig["concentration_score"] ∈ [-1, +1]
    # sig["composite"]           ∈ [-1, +1]
    # sig["fii_5d_net_cr"]       float — FII net ₹Cr last 5 days
    # sig["dii_5d_net_cr"]       float — DII net ₹Cr last 5 days
"""

import logging
import time
from datetime import date, timedelta
from typing import Optional

import numpy as np
import requests

import config

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────
_CACHE_TTL    = getattr(config, "FII_TIMING_CACHE_TTL",   900)   # 15 min
_LOOKBACK     = getattr(config, "FII_TIMING_LOOKBACK",    15)    # trading days
_TIMEOUT      = getattr(config, "FII_TIMING_TIMEOUT",     5)

_W_MOMENTUM   = getattr(config, "FII_W_MOMENTUM",    0.30)
_W_DIVERGENCE = getattr(config, "FII_W_DIVERGENCE",  0.30)
_W_ACCEL      = getattr(config, "FII_W_ACCELERATION",0.25)
_W_CONC       = getattr(config, "FII_W_CONCENTRATION",0.15)

_NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept":     "application/json",
    "Referer":    "https://www.nseindia.com/",
}

_session: Optional[requests.Session] = None
_cache: dict = {}


def _get_session() -> requests.Session:
    global _session
    if _session is None:
        _session = requests.Session()
        _session.headers.update(_NSE_HEADERS)
        try:
            _session.get("https://www.nseindia.com/", timeout=_TIMEOUT)
        except Exception:
            pass
    return _session


def _fetch(url: str, ttl: int = _CACHE_TTL) -> Optional[dict | list]:
    entry = _cache.get(url)
    if entry and (time.time() - entry["ts"]) < ttl:
        return entry["data"]
    try:
        sess = _get_session()
        resp = sess.get(url, timeout=_TIMEOUT)
        if resp.status_code != 200:
            return None
        data = resp.json()
        _cache[url] = {"data": data, "ts": time.time()}
        return data
    except Exception as e:
        logger.debug(f"FII timing fetch failed: {e}")
        return None


# ─────────────────────────────────────────────────────────────
# Data Fetcher
# ─────────────────────────────────────────────────────────────

def _fetch_fii_dii_history(days: int = _LOOKBACK) -> list[dict]:
    """
    Fetch daily FII and DII provisional net flows from NSE.
    Returns list of dicts sorted oldest-first:
      {date, fii_net_cr, dii_net_cr}

    NSE provisional FII/DII endpoint provides recent history.
    """
    url  = "https://www.nseindia.com/api/fiidiiTradeReact"
    data = _fetch(url, ttl=_CACHE_TTL)
    if not data:
        return []

    records = []
    raw_list = data if isinstance(data, list) else data.get("data", [])

    for item in raw_list:
        try:
            dt_str  = str(item.get("date", "") or "")[:10]
            if not dt_str:
                continue

            # FII net: "netPurchasesSalesCr" or compute from buy - sell
            fii_buy  = float(item.get("fiiBuyValue",  0) or 0)
            fii_sell = float(item.get("fiiSellValue", 0) or 0)
            fii_net  = float(item.get("fiiNetValue",  fii_buy - fii_sell) or (fii_buy - fii_sell))

            dii_buy  = float(item.get("diiBuyValue",  0) or 0)
            dii_sell = float(item.get("diiSellValue", 0) or 0)
            dii_net  = float(item.get("diiNetValue",  dii_buy - dii_sell) or (dii_buy - dii_sell))

            records.append({
                "date":       dt_str,
                "fii_net_cr": fii_net,
                "dii_net_cr": dii_net,
            })
        except Exception:
            continue

    # Sort oldest-first, take last `days`
    records = sorted(records, key=lambda r: r["date"])[-days:]
    return records


# ─────────────────────────────────────────────────────────────
# Signal Computers
# ─────────────────────────────────────────────────────────────

def _momentum_score(fii_flows: list[float]) -> float:
    """
    FII flow momentum: recent 5-day sum vs prior 5-day sum.
    Positive and accelerating → bullish. Negative and worsening → bearish.
    """
    if len(fii_flows) < 6:
        return 0.0

    recent = sum(fii_flows[-5:])
    prior  = sum(fii_flows[-10:-5]) if len(fii_flows) >= 10 else sum(fii_flows[:-5])

    if abs(prior) < 1.0:   # avoid divide by near-zero
        prior = 1.0 if recent >= 0 else -1.0

    ratio = recent / abs(prior)   # positive = same direction, amplifying

    if   recent > 0 and ratio >  2.0: return  1.0   # strong acceleration
    elif recent > 0 and ratio >  1.0: return  0.7   # improving
    elif recent > 0:                   return  0.3   # positive but decelerating
    elif recent > -500:                return  0.0   # roughly neutral
    elif ratio  < -1.0:                return -0.7   # worsening
    else:                              return -0.4


def _divergence_score(fii_flows: list[float], dii_flows: list[float]) -> float:
    """
    FII vs DII divergence signal.

    DII (domestic institutions: MFs, insurance) tend to be VALUE buyers.
    FII (foreign institutions) tend to be MOMENTUM-driven.

    Key patterns:
      FII selling + DII buying: DII absorbing supply → near-term stabilisation
        Often marks a bottom (DII smart money stepping in)
        Score: mild positive (contrarian bottom signal)

      FII buying + DII selling: DII distributing to FII → rally is late-stage
        DII taking profits = careful, rally may be mature
        Score: mild negative

      Both buying: strong bull signal → +1.0
      Both selling: strong bear signal → -1.0
    """
    if len(fii_flows) < 3 or len(dii_flows) < 3:
        return 0.0

    fii_5d = sum(fii_flows[-5:]) if len(fii_flows) >= 5 else sum(fii_flows)
    dii_5d = sum(dii_flows[-5:]) if len(dii_flows) >= 5 else sum(dii_flows)

    fii_sign = np.sign(fii_5d)
    dii_sign = np.sign(dii_5d)

    if fii_sign > 0 and dii_sign > 0:
        # Both buying → strong bull
        magnitude = min(abs(fii_5d) + abs(dii_5d), 10000) / 10000
        return float(np.clip(0.5 + 0.5 * magnitude, 0, 1.0))

    elif fii_sign < 0 and dii_sign < 0:
        # Both selling → strong bear
        magnitude = min(abs(fii_5d) + abs(dii_5d), 10000) / 10000
        return float(np.clip(-(0.5 + 0.5 * magnitude), -1.0, 0))

    elif fii_sign < 0 and dii_sign > 0:
        # FII selling, DII buying → contrarian bottom signal
        # Strength depends on DII conviction vs FII pressure
        dii_dominance = abs(dii_5d) / (abs(fii_5d) + abs(dii_5d) + 1)
        return float(np.clip(dii_dominance * 0.6, 0, 0.6))

    else:
        # FII buying, DII selling → distribution, late-stage
        fii_dominance = abs(fii_5d) / (abs(fii_5d) + abs(dii_5d) + 1)
        return float(np.clip(-fii_dominance * 0.4, -0.4, 0))


def _acceleration_score(fii_flows: list[float]) -> float:
    """
    Second derivative of FII flows — is the trend accelerating or reversing?
    Positive acceleration from negative territory = bottom formation signal.
    Negative acceleration from positive territory = top formation signal.
    """
    if len(fii_flows) < 5:
        return 0.0

    # Compute week-over-week differences (first derivative)
    weekly_flows = [sum(fii_flows[max(0, i-5):i]) for i in range(5, len(fii_flows)+1, 5)]
    if len(weekly_flows) < 2:
        # Use daily diffs
        diffs = np.diff(fii_flows[-10:])
        if len(diffs) < 2:
            return 0.0
        accel = float(diffs[-1] - diffs[-2])
    else:
        diffs = np.diff(weekly_flows)
        if len(diffs) < 1:
            return 0.0
        accel = float(diffs[-1])

    # Normalise acceleration by recent flow magnitude
    ref = float(np.std(fii_flows) or 1.0)
    norm_accel = float(np.clip(accel / ref, -3.0, 3.0))

    if   norm_accel >  2.0: return  1.0
    elif norm_accel >  1.0: return  0.5
    elif norm_accel >  0.3: return  0.2
    elif norm_accel > -0.3: return  0.0
    elif norm_accel > -1.0: return -0.2
    elif norm_accel > -2.0: return -0.5
    else:                   return -1.0


def _concentration_score(fii_flows: list[float]) -> float:
    """
    Flow concentration: highly concentrated flows (one or two days dominate)
    suggest panic (if selling) or FOMO (if buying) — both are mean-reverting signals.
    Distributed flows suggest structural accumulation/distribution.

    Herfindahl-Hirschman Index (HHI) of absolute daily flows:
      HHI close to 1.0: one day dominates → panic/FOMO → contrarian signal
      HHI close to 1/N: equally distributed → structural → trend-following signal

    Concentrated buying   → slight negative (FOMO, already happened)
    Concentrated selling  → slight positive (panic, bottom signal)
    Distributed buying    → positive (structural accumulation)
    Distributed selling   → negative (systematic distribution)
    """
    if len(fii_flows) < 3:
        return 0.0

    recent = fii_flows[-10:] if len(fii_flows) >= 10 else fii_flows
    abs_flows = np.abs(recent)
    total     = abs_flows.sum()
    if total < 1.0:
        return 0.0

    shares = abs_flows / total
    hhi    = float(np.sum(shares ** 2))   # ∈ [1/N, 1.0]
    n      = len(recent)
    hhi_norm = (hhi - 1/n) / (1 - 1/n + 1e-9)   # normalise to [0, 1]

    net_sign = np.sign(sum(recent))

    if hhi_norm > 0.6:
        # Concentrated: contrarian signal
        return float(-0.4 * net_sign)
    elif hhi_norm > 0.3:
        # Moderate concentration
        return float(-0.1 * net_sign)
    else:
        # Distributed: trend signal
        return float(0.4 * net_sign)


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def get_fii_timing_signal() -> dict:
    """
    Compute FII/DII timing alpha signal.

    Returns:
        {
            "momentum_score":      float ∈ [-1, +1]
            "divergence_score":    float ∈ [-1, +1]
            "acceleration_score":  float ∈ [-1, +1]
            "concentration_score": float ∈ [-1, +1]
            "composite":           float ∈ [-1, +1]
            "fii_5d_net_cr":       float
            "dii_5d_net_cr":       float
            "fii_flows":           list[float]  — daily net ₹Cr (last N days)
            "n_days":              int
            "data_ok":             bool
        }
    """
    null = {
        "momentum_score": 0.0, "divergence_score": 0.0,
        "acceleration_score": 0.0, "concentration_score": 0.0,
        "composite": 0.0, "fii_5d_net_cr": 0.0, "dii_5d_net_cr": 0.0,
        "fii_flows": [], "n_days": 0, "data_ok": False,
    }

    try:
        history = _fetch_fii_dii_history()
        if len(history) < 3:
            return null

        fii_flows = [r["fii_net_cr"] for r in history]
        dii_flows = [r["dii_net_cr"] for r in history]

        fii_5d = sum(fii_flows[-5:]) if len(fii_flows) >= 5 else sum(fii_flows)
        dii_5d = sum(dii_flows[-5:]) if len(dii_flows) >= 5 else sum(dii_flows)

        mom_score   = _momentum_score(fii_flows)
        div_score   = _divergence_score(fii_flows, dii_flows)
        accel_score = _acceleration_score(fii_flows)
        conc_score  = _concentration_score(fii_flows)

        w_sum     = _W_MOMENTUM + _W_DIVERGENCE + _W_ACCEL + _W_CONC
        composite = (
            mom_score   * _W_MOMENTUM   +
            div_score   * _W_DIVERGENCE +
            accel_score * _W_ACCEL      +
            conc_score  * _W_CONC
        ) / w_sum
        composite = float(np.clip(composite, -1.0, 1.0))

        logger.debug(
            f"FIITiming: n={len(history)} fii5d=₹{fii_5d:.0f}Cr dii5d=₹{dii_5d:.0f}Cr "
            f"mom={mom_score:+.2f} div={div_score:+.2f} "
            f"accel={accel_score:+.2f} conc={conc_score:+.2f} → {composite:+.2f}"
        )

        return {
            "momentum_score":      round(mom_score,   3),
            "divergence_score":    round(div_score,   3),
            "acceleration_score":  round(accel_score, 3),
            "concentration_score": round(conc_score,  3),
            "composite":           round(composite,   3),
            "fii_5d_net_cr":       round(fii_5d, 2),
            "dii_5d_net_cr":       round(dii_5d, 2),
            "fii_flows":           [round(f, 2) for f in fii_flows],
            "n_days":              len(history),
            "data_ok":             True,
        }

    except Exception as e:
        logger.warning(f"FII timing signal failed: {e}")
        return null
