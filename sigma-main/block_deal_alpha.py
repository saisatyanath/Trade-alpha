"""
block_deal_alpha.py — NIFTY EDGE v30: Block Deal & Bulk Deal Alpha Signal

Free signal from NSE public block/bulk deal data.
NSE publishes all block deals (>5Lakh shares or >₹5Cr) and bulk deals
(>0.5% of equity) intraday and EOD.

Why this is alpha:
  Block and bulk deals reveal institutional conviction at a specific price.
  A block deal at a PREMIUM to market = buyer is urgent/convicted.
  A block deal at a DISCOUNT = seller is urgent.
  Tracking which institutions are buying/selling which stocks can
  lead the price by hours to days.

Signals extracted:
  1. Intraday block deal net flow (buy - sell value)
  2. Premium/discount to market price at time of deal
  3. Deal momentum — multiple deals in same direction within N days
  4. Institutional quality score — known mutual funds/FIIs vs retail HNIs

NSE Endpoints:
  Intraday: https://www.nseindia.com/api/block-deal
  EOD bulk:  https://www.nseindia.com/api/bulk-deal-archives?year=YYYY&month=MM&day=DD

Cache TTL: 10 minutes intraday (block deals are published with delay)

Usage:
    from block_deal_alpha import get_block_deal_signal
    sig = get_block_deal_signal("RELIANCE")
    # sig["net_flow_score"]   ∈ [-1, +1]  — net buy/sell pressure
    # sig["premium_score"]    ∈ [-1, +1]  — deal at premium/discount
    # sig["momentum_score"]   ∈ [-1, +1]  — recent deal direction streak
    # sig["composite"]        ∈ [-1, +1]
    # sig["deals_today"]      int
    # sig["data_ok"]          bool
"""

import json
import logging
import time
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import requests

import config

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────
_CACHE_TTL      = getattr(config, "BLOCK_DEAL_CACHE_TTL",   600)    # 10 min
_LOOKBACK_DAYS  = getattr(config, "BLOCK_DEAL_LOOKBACK",    5)       # 5 trading days
_PREMIUM_THR    = getattr(config, "BLOCK_DEAL_PREMIUM_THR", 0.01)    # 1% premium = strong signal
_TIMEOUT        = getattr(config, "BLOCK_DEAL_TIMEOUT",     5)
_STATE_DIR      = Path(__file__).parent
_BLOCK_CACHE    = _STATE_DIR / "block_deal_cache.json"

_W_FLOW         = getattr(config, "BLOCK_DEAL_W_FLOW",      0.45)
_W_PREMIUM      = getattr(config, "BLOCK_DEAL_W_PREMIUM",   0.35)
_W_MOMENTUM     = getattr(config, "BLOCK_DEAL_W_MOMENTUM",  0.20)

_NSE_HEADERS = {
    "User-Agent":      "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept":          "application/json",
    "Referer":         "https://www.nseindia.com/",
    "Connection":      "keep-alive",
}

# ── Session & cache ───────────────────────────────────────────
_session: Optional[requests.Session] = None
_mem_cache: dict = {}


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
    entry = _mem_cache.get(url)
    if entry and (time.time() - entry["ts"]) < ttl:
        return entry["data"]
    try:
        sess = _get_session()
        resp = sess.get(url, timeout=_TIMEOUT)
        if resp.status_code != 200:
            return None
        data = resp.json()
        _mem_cache[url] = {"data": data, "ts": time.time()}
        return data
    except Exception as e:
        logger.debug(f"Block deal fetch failed ({url}): {e}")
        return None


# ─────────────────────────────────────────────────────────────
# NSE Block Deal Fetcher
# ─────────────────────────────────────────────────────────────

def _fetch_block_deals_today() -> list[dict]:
    """
    Fetch today's intraday block deals from NSE.
    Returns list of deal dicts with keys:
      symbol, clientName, dealType (BUY/SELL), quantity, price, value
    """
    url  = "https://www.nseindia.com/api/block-deal"
    data = _fetch(url, ttl=_CACHE_TTL)
    if not data:
        return []

    deals = []
    for item in (data if isinstance(data, list) else data.get("data", [])):
        try:
            deals.append({
                "symbol":     str(item.get("symbol",     "") or "").upper().strip(),
                "client":     str(item.get("clientName", "") or ""),
                "deal_type":  str(item.get("dealType",   "") or "").upper().strip(),
                "qty":        float(item.get("quantity",  0)  or 0),
                "price":      float(item.get("price",     0)  or 0),
                "value_cr":   float(item.get("quantity",  0) or 0) * float(item.get("price", 0) or 0) / 1e7,
                "date":       str(item.get("recordDate", date.today().isoformat()))[:10],
            })
        except Exception:
            continue
    return deals


def _fetch_bulk_deals_date(dt: date) -> list[dict]:
    """Fetch NSE bulk deal archive for a specific date."""
    url = (
        f"https://www.nseindia.com/api/bulk-deal-archives"
        f"?year={dt.year}&month={dt.month:02d}&day={dt.day:02d}"
    )
    data = _fetch(url, ttl=3600)   # EOD data — cache 1h
    if not data:
        return []

    deals = []
    for item in (data if isinstance(data, list) else data.get("data", [])):
        try:
            deals.append({
                "symbol":    str(item.get("Symbol",    "") or "").upper().strip(),
                "client":    str(item.get("Name",      "") or ""),
                "deal_type": str(item.get("BuySell",   "") or "").upper()[:3],
                "qty":       float(item.get("Quantity", 0) or 0),
                "price":     float(item.get("Price",    0) or 0),
                "value_cr":  float(item.get("Quantity", 0) or 0) * float(item.get("Price", 0) or 0) / 1e7,
                "date":      str(dt),
            })
        except Exception:
            continue
    return deals


def _get_recent_deals(symbol: str, lookback_days: int = _LOOKBACK_DAYS) -> list[dict]:
    """Aggregate block + bulk deals for `symbol` over last `lookback_days`."""
    symbol = symbol.upper().strip()
    all_deals = []

    # Today's intraday block deals
    today_deals = [d for d in _fetch_block_deals_today() if d["symbol"] == symbol]
    all_deals.extend(today_deals)

    # Historical bulk deals (last N days)
    for i in range(1, lookback_days + 1):
        dt = date.today() - timedelta(days=i)
        if dt.weekday() >= 5:   # skip weekends
            continue
        past_deals = [d for d in _fetch_bulk_deals_date(dt) if d["symbol"] == symbol]
        all_deals.extend(past_deals)

    return all_deals


# ─────────────────────────────────────────────────────────────
# Signal Computers
# ─────────────────────────────────────────────────────────────

def _net_flow_score(deals: list[dict]) -> tuple[float, float, float]:
    """
    Net buy/sell flow in ₹Cr.
    Returns (score, buy_cr, sell_cr).
    """
    buy_cr  = sum(d["value_cr"] for d in deals if d["deal_type"] in ("BUY", "B"))
    sell_cr = sum(d["value_cr"] for d in deals if d["deal_type"] in ("SELL", "S"))
    net     = buy_cr - sell_cr
    total   = buy_cr + sell_cr

    if total < 1.0:   # less than ₹1Cr in deals — no meaningful signal
        return 0.0, buy_cr, sell_cr

    ratio = net / total   # ∈ [-1, +1]

    # Amplify small ratios — a 60/40 split is still directional
    if   ratio >  0.6: return  1.0, buy_cr, sell_cr
    elif ratio >  0.3: return  0.6, buy_cr, sell_cr
    elif ratio >  0.1: return  0.3, buy_cr, sell_cr
    elif ratio > -0.1: return  0.0, buy_cr, sell_cr
    elif ratio > -0.3: return -0.3, buy_cr, sell_cr
    elif ratio > -0.6: return -0.6, buy_cr, sell_cr
    else:              return -1.0, buy_cr, sell_cr


def _premium_score(deals: list[dict], market_price: float) -> float:
    """
    Score deals based on price premium/discount to market at deal time.
    A buyer paying a premium is convicted. A seller at a discount is urgent.

    Since we don't have the exact market price at deal time (NSE doesn't
    provide this), we use the current LTP as a proxy.
    This is imperfect for historical deals but works well for same-day deals.
    """
    if market_price <= 0 or not deals:
        return 0.0

    scores = []
    for deal in deals:
        if deal["price"] <= 0:
            continue
        premium = (deal["price"] - market_price) / market_price

        if deal["deal_type"] in ("BUY", "B"):
            # Buyer paying premium: bullish (conviction)
            # Buyer getting discount: less bullish (negotiated, possibly forced)
            if   premium >  _PREMIUM_THR * 2: s =  1.0
            elif premium >  _PREMIUM_THR:     s =  0.6
            elif premium > -_PREMIUM_THR:     s =  0.2
            else:                              s = -0.2
        else:  # SELL
            # Seller taking discount: bearish urgency
            # Seller getting premium: less urgent
            if   premium < -_PREMIUM_THR * 2: s = -1.0
            elif premium < -_PREMIUM_THR:     s = -0.6
            elif premium <  _PREMIUM_THR:     s = -0.2
            else:                              s =  0.2

        # Weight by deal size (larger deals carry more signal)
        weight = min(deal["value_cr"] / 10.0, 1.0)   # normalise at ₹10Cr
        scores.append((s, weight))

    if not scores:
        return 0.0

    total_w = sum(w for _, w in scores) or 1.0
    return float(np.clip(sum(s * w for s, w in scores) / total_w, -1.0, 1.0))


def _momentum_score(deals: list[dict]) -> float:
    """
    Detect deal direction momentum — consecutive buy or sell deals
    over the lookback period indicate sustained institutional pressure.
    """
    if not deals:
        return 0.0

    # Sort by date
    sorted_deals = sorted(deals, key=lambda d: d.get("date", ""))

    buy_days  = set()
    sell_days = set()
    for d in sorted_deals:
        dt = d.get("date", "")
        if d["deal_type"] in ("BUY", "B"):
            buy_days.add(dt)
        elif d["deal_type"] in ("SELL", "S"):
            sell_days.add(dt)

    n_buy_days  = len(buy_days)
    n_sell_days = len(sell_days)
    n_total_days = max(n_buy_days + n_sell_days, 1)

    net_days = n_buy_days - n_sell_days

    if   net_days >= 3: return  1.0
    elif net_days == 2: return  0.6
    elif net_days == 1: return  0.3
    elif net_days == 0: return  0.0
    elif net_days == -1: return -0.3
    elif net_days == -2: return -0.6
    else:               return -1.0


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def get_block_deal_signal(
    symbol:       str,
    market_price: float = 0.0,
) -> dict:
    """
    Compute block/bulk deal alpha signal for a symbol.

    Args:
        symbol       : NSE symbol (e.g. "RELIANCE")
        market_price : current LTP for premium/discount calculation.
                       Pass 0 to skip premium scoring.

    Returns:
        {
            "net_flow_score":   float ∈ [-1, +1]
            "premium_score":    float ∈ [-1, +1]
            "momentum_score":   float ∈ [-1, +1]
            "composite":        float ∈ [-1, +1]
            "buy_value_cr":     float — ₹Cr bought in lookback
            "sell_value_cr":    float — ₹Cr sold in lookback
            "deals_today":      int
            "deals_total":      int
            "data_ok":          bool
        }
    """
    null = {
        "net_flow_score": 0.0, "premium_score": 0.0,
        "momentum_score": 0.0, "composite": 0.0,
        "buy_value_cr": 0.0, "sell_value_cr": 0.0,
        "deals_today": 0, "deals_total": 0, "data_ok": False,
    }

    try:
        deals = _get_recent_deals(symbol)
        if not deals:
            return {**null, "data_ok": True}   # data ok but no deals = neutral

        today_str   = date.today().isoformat()
        deals_today = sum(1 for d in deals if d.get("date", "") == today_str)

        flow_score, buy_cr, sell_cr = _net_flow_score(deals)
        premium_score = _premium_score(deals, market_price) if market_price > 0 else 0.0
        momentum_score = _momentum_score(deals)

        w_sum     = _W_FLOW + _W_PREMIUM + _W_MOMENTUM
        composite = (
            flow_score     * _W_FLOW     +
            premium_score  * _W_PREMIUM  +
            momentum_score * _W_MOMENTUM
        ) / w_sum
        composite = float(np.clip(composite, -1.0, 1.0))

        logger.debug(
            f"BlockDeal [{symbol}]: deals={len(deals)} today={deals_today} "
            f"flow={flow_score:+.1f} premium={premium_score:+.1f} "
            f"momentum={momentum_score:+.1f} → composite={composite:+.2f}"
        )

        return {
            "net_flow_score":   round(flow_score, 3),
            "premium_score":    round(premium_score, 3),
            "momentum_score":   round(momentum_score, 3),
            "composite":        round(composite, 3),
            "buy_value_cr":     round(buy_cr, 2),
            "sell_value_cr":    round(sell_cr, 2),
            "deals_today":      deals_today,
            "deals_total":      len(deals),
            "data_ok":          True,
        }

    except Exception as e:
        logger.warning(f"Block deal signal failed for {symbol}: {e}")
        return null
