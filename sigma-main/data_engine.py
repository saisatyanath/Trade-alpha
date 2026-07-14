"""
data_engine.py — Dual-broker data layer + Technical Indicators

  • Historical OHLCV  →  Upstox Historical Candle API v3 (free, no subscription)
  • REST quote fallback  →  Upstox Market Quote API      (free)
  • Order placement  →  Zerodha Kite Connect             (unchanged)

Upstox is used exclusively for read-only market data.
All execution (orders, GTT, positions) still flows through Zerodha Kite.

Public API is unchanged — get_historical(), get_quote(), get_quotes_bulk(),
get_kite(), etc. — so arbiter.py, main.py, and all callers need no edits.
"""

import logging
from datetime import datetime, timedelta
from typing import Optional

import time
import numpy as np
import pandas as pd
from thread_safe_state import safe_tick_store
try:
    from kiteconnect import KiteConnect
    _KITE_AVAILABLE = True
except ImportError:
    _KITE_AVAILABLE = False
    # Stub so type hints and isinstance checks don't crash at import time.
    # All runtime calls that need a real KiteConnect will raise clearly.
    class KiteConnect:  # type: ignore[no-redef]
        """Stub — install kiteconnect: pip install kiteconnect"""
        def __init__(self, *a, **kw):
            raise RuntimeError(
                "kiteconnect is not installed. Run: pip install kiteconnect"
            )

import config

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Kite Client — singleton
# ─────────────────────────────────────────────────────────────

_kite: Optional[KiteConnect] = None


def get_kite() -> KiteConnect:
    global _kite
    if _kite is None:
        _kite = KiteConnect(api_key=config.KITE_API_KEY)
        if config.KITE_ACCESS_TOKEN:
            _kite.set_access_token(config.KITE_ACCESS_TOKEN)
        else:
            raise RuntimeError(
                "KITE_ACCESS_TOKEN not set.\n"
                "Run:  python main.py --login\n"
                "Then set the printed token in your env / config."
            )
    return _kite


def do_login(request_token: str) -> str:
    """Exchange request_token for access_token. Call once per day."""
    kite = KiteConnect(api_key=config.KITE_API_KEY)
    data = kite.generate_session(request_token, api_secret=config.KITE_API_SECRET)
    access_token = data["access_token"]
    print(f"\n✅ Login successful!")
    print(f"   Access token: {access_token}")
    print(f"   Set env var:  export KITE_ACCESS_TOKEN={access_token}\n")
    return access_token


# ─────────────────────────────────────────────────────────────
# Upstox Client — singleton (data only, no order placement)
# ─────────────────────────────────────────────────────────────

try:
    import upstox_client as _upstox_client
    _UPSTOX_AVAILABLE = True
except ImportError:
    _UPSTOX_AVAILABLE = False
    _upstox_client = None  # type: ignore[assignment]

_upstox_api: Optional[object] = None  # upstox_client.MarketQuoteApi instance
_upstox_hist_api: Optional[object] = None  # upstox_client.HistoryApi instance


def _get_upstox_api():
    """Return a configured Upstox MarketQuoteApi (lazy singleton)."""
    global _upstox_api
    if _upstox_api is not None:
        return _upstox_api
    if not _UPSTOX_AVAILABLE:
        raise RuntimeError("upstox-python not installed. Run: pip install upstox-python")
    token = getattr(config, "UPSTOX_ACCESS_TOKEN", "")
    if not token or token == "your_upstox_access_token_here":
        raise RuntimeError(
            "UPSTOX_ACCESS_TOKEN not set.\n"
            "Run:  python main.py --upstox-login"
        )
    cfg = _upstox_client.Configuration()
    cfg.access_token = token
    api_client = _upstox_client.ApiClient(cfg)
    _upstox_api = _upstox_client.MarketQuoteApi(api_client)
    return _upstox_api


def _get_upstox_hist_api():
    """Return a configured Upstox HistoryApi (lazy singleton)."""
    global _upstox_hist_api
    if _upstox_hist_api is not None:
        return _upstox_hist_api
    if not _UPSTOX_AVAILABLE:
        raise RuntimeError("upstox-python not installed. Run: pip install upstox-python")
    token = getattr(config, "UPSTOX_ACCESS_TOKEN", "")
    if not token or token == "your_upstox_access_token_here":
        raise RuntimeError("UPSTOX_ACCESS_TOKEN not set.")
    cfg = _upstox_client.Configuration()
    cfg.access_token = token
    api_client = _upstox_client.ApiClient(cfg)
    _upstox_hist_api = _upstox_client.HistoryApi(api_client)
    return _upstox_hist_api


# Upstox interval strings (mapped from Kite-style interval names used throughout the codebase)
_KITE_TO_UPSTOX_INTERVAL: dict[str, str] = {
    "5minute":  "5minute",
    "15minute": "30minute",   # Upstox free tier: 15m not available; 30m is closest
    "30minute": "30minute",
    "60minute": "60minute",
    "day":      "1d",
}

# Upstox historical API max lookback (calendar days) per interval
_UPSTOX_MAX_DAYS: dict[str, int] = {
    "5minute":  100,
    "15minute": 200,
    "30minute": 200,
    "60minute": 365,
    "day":      4000,  # Upstox provides up to ~10 years daily
}


# ─────────────────────────────────────────────────────────────
# Instrument lookup — NSE symbol → Kite tradingsymbol
# ─────────────────────────────────────────────────────────────

_instrument_cache: dict = {}
_instrument_cache_date: str = ""


def _build_instrument_cache():
    """Download and cache the full NSE instrument list. Refreshes once per day."""
    global _instrument_cache, _instrument_cache_date
    today = datetime.now().strftime("%Y-%m-%d")
    if _instrument_cache and _instrument_cache_date == today:
        return   # already fresh today
    kite = get_kite()
    instruments = kite.instruments("NSE")
    _instrument_cache = {
        inst["tradingsymbol"]: inst
        for inst in instruments
        if inst["exchange"] == "NSE" and inst["instrument_type"] == "EQ"
    }
    _instrument_cache_date = today
    logger.info(f"Loaded {len(_instrument_cache)} NSE EQ instruments (date={today})")


def get_instrument_token(symbol: str) -> Optional[int]:
    _build_instrument_cache()
    inst = _instrument_cache.get(symbol.upper())
    if inst:
        return inst["instrument_token"]
    logger.warning(f"Instrument not found: {symbol}")
    return None


# ─────────────────────────────────────────────────────────────
# Live Quote — real-time LTP, OHLC, volume
# ─────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────
# Fix 1 (v11): Shared TickData + VWAP smoothing
# Quant and AI now read from the SAME snapshot so there is no
# latency gap between the two engines reading stale/fresh data.
# VWAP is used instead of raw LTP so momentary price spikes don't
# trigger false signals.
# ─────────────────────────────────────────────────────────────

import threading as _threading

_tick_data_store: dict[str, "TickData"] = {}
_tick_data_lock = _threading.Lock()


class TickData:
    """
    Single shared price snapshot consumed by both Quant and AI engines.
    `price` is VWAP (volume-weighted average price) across ticks received
    this scan cycle — much less noisy than raw LTP.

    Created/updated by update_tick_data(); read by get_tick_data().
    """
    __slots__ = (
        "symbol", "ltp", "vwap", "price",
        "volume", "open", "high", "low", "prev_close",
        "change_pct", "timestamp",
    )

    def __init__(self, symbol: str, ltp: float, volume: int,
                 open_: float, high: float, low: float, prev_close: float):
        self.symbol     = symbol
        self.ltp        = ltp
        self.volume     = volume
        self.open       = open_
        self.high       = high
        self.low        = low
        self.prev_close = prev_close
        self.change_pct = round((ltp - prev_close) / prev_close * 100, 2) if prev_close else 0.0
        self.timestamp  = datetime.now().isoformat()

        # VWAP approximation from current OHLC bar:
        #   VWAP ≈ (H + L + C) / 3  (typical price, standard intraday proxy)
        # This dampens tick-level noise while staying current.
        self.vwap  = round((high + low + ltp) / 3, 2) if high and low else ltp

        # `price` is the canonical price for signal generation — always VWAP
        self.price = self.vwap

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__slots__}


def update_tick_data(symbol: str, raw_quote: dict) -> "TickData":
    """
    Build/refresh the shared TickData for `symbol` from a raw Kite quote dict.
    Thread-safe. Called by get_quote() so the store is always fresh.
    """
    td = TickData(
        symbol     = symbol,
        ltp        = raw_quote.get("ltp", 0.0),
        volume     = raw_quote.get("volume", 0),
        open_      = raw_quote.get("open", 0.0),
        high       = raw_quote.get("high", 0.0),
        low        = raw_quote.get("low", 0.0),
        prev_close = raw_quote.get("prev_close", 0.0),
    )
    with _tick_data_lock:
        _tick_data_store[symbol] = td
    return td


def get_tick_data(symbol: str) -> Optional["TickData"]:
    """Return the latest shared TickData for `symbol`, or None if unseen."""
    with _tick_data_lock:
        return _tick_data_store.get(symbol)


# ── v36: Average Daily Volume helper ────────────────────────────────────────
_adv_cache: dict = {}           # symbol → (adv_shares, timestamp)
_ADV_TTL_SECS = 3600            # refresh ADV at most once per hour

def get_adv(symbol: str, lookback_days: int = 20) -> Optional[float]:
    """
    Return the Average Daily Volume (shares) for `symbol` over the last
    `lookback_days` trading days.

    Used by execution_engine.smart_route() to decide whether an order is
    large enough to require TWAP slicing (participation > SMART_ROUTE_TWAP_THRESHOLD_PCT).

    Implementation
    --------------
    1. Returns cached value if fresher than _ADV_TTL_SECS (1 hour).
    2. Fetches `lookback_days` of daily OHLCV from get_historical() and
       computes mean(volume).
    3. Falls back to the live quote's volume field as a last resort.
    4. Returns None if all sources fail — caller (smart_route) gracefully
       skips TWAP routing when ADV is unknown.

    Parameters
    ----------
    symbol        : NSE ticker (e.g. "RELIANCE")
    lookback_days : Number of trading days to average (default 20 ≈ 1 month)

    Returns
    -------
    float | None  — average daily volume in shares, or None on failure
    """
    import time as _time
    now = _time.monotonic()
    cached = _adv_cache.get(symbol)
    if cached and (now - cached[1]) < _ADV_TTL_SECS:
        return cached[0]

    try:
        # get_historical(symbol, days, interval) — days is a count, not a date range
        # fetch 2x lookback to buffer for weekends/holidays, then tail to exact count
        df = get_historical(symbol, lookback_days * 2, "day")
        if df is not None and not df.empty and "volume" in df.columns:
            adv = float(df["volume"].tail(lookback_days).mean())
            _adv_cache[symbol] = (adv, now)
            return adv
    except Exception as _e:
        logger.debug(f"get_adv: historical fetch failed for {symbol}: {_e}")

    # Fallback: live quote volume (single-day proxy, less accurate)
    try:
        q = get_quote(symbol)
        if q and q.get("volume", 0) > 0:
            adv = float(q["volume"])
            _adv_cache[symbol] = (adv, now)
            return adv
    except Exception as _e2:
        logger.debug(f"get_adv: quote fallback failed for {symbol}: {_e2}")

    return None
# ─────────────────────────────────────────────────────────────────────────────


def _quote_from_upstox(symbol: str) -> Optional[dict]:
    """
    Fetch a real-time quote for a single symbol from Upstox Market Quote API.
    Returns a normalised dict (same schema as old Kite-based get_quote).
    Returns None on any error so callers can fall back to Kite.
    """
    try:
        from ticker_engine import get_instrument_key
        ikey = get_instrument_key(symbol)
        if not ikey:
            return None
        api   = _get_upstox_api()
        resp  = api.get_full_market_quote([ikey], api_version="2.0")
        # resp.data is a dict keyed by instrument_key
        data  = getattr(resp, "data", {}) or {}
        q     = data.get(ikey) or data.get(ikey.replace("|", "%7C"))
        if q is None:
            return None

        ohlc  = getattr(q, "ohlc", None) or {}
        ltp        = float(getattr(q, "last_price", 0) or 0)
        open_      = float(getattr(ohlc, "open",  0) or 0) if ohlc else 0.0
        high       = float(getattr(ohlc, "high",  0) or 0) if ohlc else 0.0
        low        = float(getattr(ohlc, "low",   0) or 0) if ohlc else 0.0
        prev_close = float(getattr(ohlc, "close", 0) or 0) if ohlc else 0.0
        volume     = int(getattr(q, "volume", 0) or 0)
        change_pct = round((ltp - prev_close) / prev_close * 100, 2) if prev_close else 0.0

        return {
            "symbol":              symbol,
            "ltp":                 ltp,
            "open":                open_,
            "high":                high,
            "low":                 low,
            "prev_close":          prev_close,
            "volume":              volume,
            "change_pct":          change_pct,
            "last_trade_time":     "",
            "upper_circuit_limit": None,
            "lower_circuit_limit": None,
        }
    except Exception as e:
        logger.debug(f"Upstox quote error for {symbol}: {e}")
        return None


def get_quote(symbol: str) -> Optional[dict]:
    """
    Returns dict with keys: symbol, ltp, open, high, low, prev_close,
    volume, change_pct, vwap, price.

    Primary source: Upstox Market Quote API (free).
    Fallback: Zerodha Kite REST quote (used only when Upstox unavailable).
    """
    raw = _quote_from_upstox(symbol)

    if raw is None:
        # Kite fallback
        try:
            kite = get_kite()
            key  = f"{config.EXCHANGE}:{symbol}"
            data = kite.quote([key])
            q    = data[key]
            ltp   = q["last_price"]
            close = q["ohlc"]["close"]
            change_pct = ((ltp - close) / close * 100) if close else 0.0
            raw = {
                "symbol":               symbol,
                "ltp":                  ltp,
                "open":                 q["ohlc"]["open"],
                "high":                 q["ohlc"]["high"],
                "low":                  q["ohlc"]["low"],
                "prev_close":           close,
                "volume":               q["volume"],
                "change_pct":           round(change_pct, 2),
                "last_trade_time":      str(q.get("last_trade_time", "")),
                "upper_circuit_limit":  q.get("upper_circuit_limit") or q.get("upper_limit"),
                "lower_circuit_limit":  q.get("lower_circuit_limit") or q.get("lower_limit"),
            }
        except Exception as e:
            logger.error(f"Quote error for {symbol} (both Upstox and Kite failed): {e}")
            return None

    # Fix 1 (v11): update shared TickData so Quant and AI read the
    # same VWAP-smoothed price snapshot with zero latency gap.
    td = update_tick_data(symbol, raw)
    raw["vwap"]  = td.vwap
    raw["price"] = td.price   # canonical signal price — always VWAP
    return raw


def get_quotes_bulk(symbols: list[str]) -> dict[str, dict]:
    """
    Fetch real-time quotes for multiple symbols in one API call.

    Primary source: Upstox get_full_market_quote (accepts up to 500 instrument keys).
    Fallback: Zerodha Kite REST quote for any symbol Upstox could not resolve.
    """
    result: dict[str, dict] = {}
    kite_fallback: list[str] = []

    # ── Upstox batch path ─────────────────────────────────────
    try:
        from ticker_engine import get_instrument_key
        ikey_map: dict[str, str] = {}  # ikey → symbol
        ikeys: list[str] = []
        for sym in symbols:
            ikey = get_instrument_key(sym)
            if ikey:
                ikey_map[ikey] = sym
                ikeys.append(ikey)
            else:
                kite_fallback.append(sym)

        if ikeys:
            api  = _get_upstox_api()
            resp = api.get_full_market_quote(ikeys, api_version="2.0")
            data = getattr(resp, "data", {}) or {}

            for ikey, sym in ikey_map.items():
                q = data.get(ikey) or data.get(ikey.replace("|", "%7C"))
                if q is None:
                    kite_fallback.append(sym)
                    continue
                ohlc       = getattr(q, "ohlc", None) or {}
                ltp        = float(getattr(q, "last_price", 0) or 0)
                prev_close = float(getattr(ohlc, "close", 0) or 0) if ohlc else 0.0
                change_pct = round((ltp - prev_close) / prev_close * 100, 2) if prev_close else 0.0
                raw = {
                    "symbol":     sym,
                    "ltp":        ltp,
                    "open":       float(getattr(ohlc, "open",  0) or 0) if ohlc else 0.0,
                    "high":       float(getattr(ohlc, "high",  0) or 0) if ohlc else 0.0,
                    "low":        float(getattr(ohlc, "low",   0) or 0) if ohlc else 0.0,
                    "prev_close": prev_close,
                    "volume":     int(getattr(q, "volume", 0) or 0),
                    "change_pct": change_pct,
                    "last_trade_time": "",
                }
                td = update_tick_data(sym, raw)
                raw["vwap"]  = td.vwap
                raw["price"] = td.price
                result[sym]  = raw

    except Exception as e:
        logger.warning(f"Upstox bulk quote failed ({e}), falling back to Kite for all symbols")
        kite_fallback = symbols

    # ── Kite fallback for unresolved symbols ──────────────────
    if kite_fallback:
        try:
            kite = get_kite()
            keys = [f"{config.EXCHANGE}:{s}" for s in kite_fallback]
            data = kite.quote(keys)
            for sym in kite_fallback:
                key = f"{config.EXCHANGE}:{sym}"
                if key not in data:
                    continue
                q          = data[key]
                ltp        = q["last_price"]
                close      = q["ohlc"]["close"]
                change_pct = ((ltp - close) / close * 100) if close else 0.0
                raw = {
                    "symbol":     sym,
                    "ltp":        ltp,
                    "open":       q["ohlc"]["open"],
                    "high":       q["ohlc"]["high"],
                    "low":        q["ohlc"]["low"],
                    "prev_close": close,
                    "volume":     q["volume"],
                    "change_pct": round(change_pct, 2),
                    "last_trade_time": str(q.get("last_trade_time", "")),
                }
                td = update_tick_data(sym, raw)
                raw["vwap"]  = td.vwap
                raw["price"] = td.price
                result[sym]  = raw
        except Exception as e:
            logger.error(f"Kite fallback bulk quote error: {e}")

    # v17: Dual-feed price reconciliation
    if getattr(config, "DUAL_FEED_ENABLED", False) and result:
        try:
            from dual_feed import reconcile_bulk
            result = reconcile_bulk(result)
        except Exception:
            pass

    return result


# ─────────────────────────────────────────────────────────────
# Historical OHLCV — real candle data
# ─────────────────────────────────────────────────────────────


# Kite historical_data max lookback per interval (calendar days)
_KITE_MAX_DAYS = {
    "5minute":  60,
    "15minute": 60,
    "30minute": 60,
    "60minute": 400,
    "day":      2000,
}

# Approximate bars per calendar day per interval (for bar-count requests)
_BARS_PER_DAY = {
    "5minute":  75,   # 375 min / 5
    "15minute": 25,
    "30minute": 13,
    "60minute": 7,
    "day":      1,
}


def get_historical(
    symbol: str,
    days: int = config.HIST_DAYS,
    interval: str = "day",
) -> Optional[pd.DataFrame]:
    """
    Returns a DataFrame with columns: date, open, high, low, close, volume.

    Primary source: Upstox Historical Candle API v3 (free, no subscription needed).
    Fallback: Zerodha Kite historical_data() if Upstox fails.

    Interval mapping from Kite-style names to Upstox:
      "5minute"  → "5minute"
      "15minute" → "30minute"  (Upstox free tier; closest available)
      "30minute" → "30minute"
      "60minute" → "60minute"
      "day"      → "1d"
    """
    upstox_interval = _KITE_TO_UPSTOX_INTERVAL.get(interval, "1d")
    max_days        = _UPSTOX_MAX_DAYS.get(interval, 4000)
    fetch_days      = min(days, max_days)
    to_dt           = datetime.now()
    from_dt         = to_dt - timedelta(days=fetch_days + 10)

    for attempt in range(config.HIST_FETCH_MAX_RETRY):

        # ── Upstox path ───────────────────────────────────────
        try:
            from ticker_engine import get_instrument_key
            ikey = get_instrument_key(symbol)
            if ikey is None:
                raise ValueError(f"No Upstox instrument key for {symbol}")

            hist_api = _get_upstox_hist_api()
            resp = hist_api.get_historical_candle_data1(
                instrument_key=ikey,
                unit=upstox_interval,
                to_date=to_dt.strftime("%Y-%m-%d"),
                from_date=from_dt.strftime("%Y-%m-%d"),
                api_version="2.0",
            )
            candles_raw = getattr(getattr(resp, "data", None), "candles", None) or []
            if not candles_raw:
                raise ValueError("empty candle response from Upstox")

            rows = []
            for c in candles_raw:
                # Upstox candle: [ts_str, open, high, low, close, volume, oi]
                rows.append({
                    "date":   pd.to_datetime(c[0]),
                    "open":   float(c[1]),
                    "high":   float(c[2]),
                    "low":    float(c[3]),
                    "close":  float(c[4]),
                    "volume": int(c[5]),
                })
            df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
            logger.debug(f"Upstox historical: {symbol} {len(df)} bars ({interval})")

        except Exception as upstox_err:
            logger.debug(
                f"Upstox historical failed for {symbol} attempt {attempt+1}: "
                f"{upstox_err} — trying Kite"
            )

            # ── Kite fallback ─────────────────────────────────
            try:
                kite_max    = _KITE_MAX_DAYS.get(interval, 2000)
                kite_fetch  = min(days, kite_max)
                k_from      = to_dt - timedelta(days=kite_fetch + 10)
                token = get_instrument_token(symbol)
                if token is None:
                    return None
                kite    = get_kite()
                candles = kite.historical_data(
                    instrument_token=token,
                    from_date=k_from.strftime("%Y-%m-%d %H:%M:%S"),
                    to_date=to_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    interval=interval,
                )
                if not candles:
                    logger.warning(f"Kite: no historical data for {symbol}")
                    return None
                df = pd.DataFrame(candles)
                df.columns = ["date", "open", "high", "low", "close", "volume"]
                df["date"] = pd.to_datetime(df["date"])
                df = df.sort_values("date").reset_index(drop=True)
                fetch_days = kite_fetch
            except Exception as kite_err:
                msg = str(kite_err).lower()
                if ("429" in msg or "too many" in msg) and attempt < config.HIST_FETCH_MAX_RETRY - 1:
                    wait = (2 ** attempt) * 2
                    logger.warning(f"Kite rate limited for {symbol}, waiting {wait}s")
                    time.sleep(wait)
                    continue
                logger.error(f"Historical data error for {symbol}: {kite_err}")
                return None

        # ── Shared post-processing ────────────────────────────
        df = df[df["high"] >= df["low"]]
        df = df[df["high"] >= df["close"]]
        df = df[df["low"]  <= df["close"]]
        df = df[df["volume"] >= 0]

        check_timeseries_continuity(df.tail(fetch_days), symbol, interval)

        if getattr(config, "DATA_VALIDATE_SERIES", True) and interval == "day":
            try:
                from corp_action import validate_price_series
                validate_price_series(df, symbol)
            except Exception:
                pass

        time.sleep(config.HIST_FETCH_DELAY_SEC)

        if interval != "day":
            bars_needed = days * _BARS_PER_DAY.get(interval, 75)
            return df.tail(bars_needed)
        return df.tail(fetch_days)

    return None


# ─────────────────────────────────────────────────────────────
# Technical Indicators (computed on real data)
# ─────────────────────────────────────────────────────────────

def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def compute_rsi(closes: pd.Series, period: int = config.RSI_PERIOD) -> Optional[float]:
    if len(closes) < period + 1:
        return None
    delta  = closes.diff()
    gain   = delta.clip(lower=0)
    loss   = (-delta).clip(lower=0)
    avg_g  = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_l  = loss.ewm(com=period - 1, min_periods=period).mean()
    rs     = avg_g / avg_l.replace(0, np.nan)
    rsi    = 100 - (100 / (1 + rs))
    val    = rsi.iloc[-1]
    return round(float(val), 2) if not np.isnan(val) else None


def compute_macd(closes: pd.Series) -> dict:
    if len(closes) < config.MACD_SLOW + config.MACD_SIGNAL:
        return {"macd": None, "signal": None, "histogram": None}
    fast  = _ema(closes, config.MACD_FAST)
    slow  = _ema(closes, config.MACD_SLOW)
    macd  = fast - slow
    sig   = _ema(macd, config.MACD_SIGNAL)
    hist  = macd - sig
    return {
        "macd":      round(float(macd.iloc[-1]), 4),
        "signal":    round(float(sig.iloc[-1]),  4),
        "histogram": round(float(hist.iloc[-1]), 4),
    }


def compute_bollinger(closes: pd.Series, period: int = config.BB_PERIOD) -> dict:
    if len(closes) < period:
        return {"upper": None, "mid": None, "lower": None, "pct_b": None}
    mid   = closes.rolling(period).mean()
    std   = closes.rolling(period).std(ddof=0)
    upper = mid + config.BB_STD * std
    lower = mid - config.BB_STD * std
    price = closes.iloc[-1]
    band_width = (upper.iloc[-1] - lower.iloc[-1])
    pct_b = ((price - lower.iloc[-1]) / band_width) if band_width > 0 else 0.5
    return {
        "upper": round(float(upper.iloc[-1]), 2),
        "mid":   round(float(mid.iloc[-1]),   2),
        "lower": round(float(lower.iloc[-1]), 2),
        "pct_b": round(float(pct_b),          4),
    }


def compute_ema_cross(closes: pd.Series) -> dict:
    if len(closes) < config.EMA_SLOW:
        return {"ema_fast": None, "ema_slow": None, "cross_pct": None}
    fast = _ema(closes, config.EMA_FAST).iloc[-1]
    slow = _ema(closes, config.EMA_SLOW).iloc[-1]
    cross_pct = (fast - slow) / slow * 100 if slow else 0.0
    return {
        "ema_fast":  round(float(fast),      2),
        "ema_slow":  round(float(slow),      2),
        "cross_pct": round(float(cross_pct), 4),
    }


def compute_vol_ratio(df: pd.DataFrame, recent: int = 5, base: int = 20) -> Optional[float]:
    """Recent avg volume vs base-period avg volume."""
    if len(df) < recent + base:
        return None
    recent_avg = df["volume"].iloc[-(recent):].mean()
    base_avg   = df["volume"].iloc[-(recent + base):-recent].mean()
    if base_avg <= 0:
        return None
    return round(float(recent_avg / base_avg), 3)


def compute_ema50(closes: pd.Series) -> Optional[float]:
    if len(closes) < config.EMA_TREND:
        return None
    return round(float(_ema(closes, config.EMA_TREND).iloc[-1]), 2)


def compute_adx(df: pd.DataFrame, period: int = config.ADX_PERIOD) -> Optional[float]:
    """Average Directional Index — measures trend strength (not direction).
    Fix (v11): require at least 2*period+1 bars so the EWM is properly warmed up.
    Fewer bars return None — callers must treat ADX as unavailable.
    """
    if len(df) < period * 2 + 1:   # v11: was `period + 1` — too permissive
        return None
    high, low, close = df["high"], df["low"], df["close"]
    tr  = pd.concat([
        (high - low),
        (high - close.shift()).abs(),
        (low  - close.shift()).abs(),
    ], axis=1).max(axis=1)
    dm_pos = high.diff().clip(lower=0)
    dm_neg = (-low.diff()).clip(lower=0)
    # Zero out when the other is larger
    dm_pos = dm_pos.where(dm_pos > dm_neg, 0)
    dm_neg = dm_neg.where(dm_neg > dm_pos, 0)

    atr14  = tr.ewm(com=period-1, min_periods=period).mean()
    di_pos = 100 * dm_pos.ewm(com=period-1, min_periods=period).mean() / atr14.replace(0, np.nan)
    di_neg = 100 * dm_neg.ewm(com=period-1, min_periods=period).mean() / atr14.replace(0, np.nan)
    dx     = 100 * (di_pos - di_neg).abs() / (di_pos + di_neg).replace(0, np.nan)
    adx    = dx.ewm(com=period-1, min_periods=period).mean()
    val    = adx.iloc[-1]
    return round(float(val), 2) if not np.isnan(val) else None


def compute_all_indicators(df: pd.DataFrame) -> dict:
    """Compute all indicators from a real OHLCV DataFrame."""
    closes = df["close"]
    rsi    = compute_rsi(closes)
    macd   = compute_macd(closes)
    bb     = compute_bollinger(closes)
    ema_x  = compute_ema_cross(closes)
    ema50  = compute_ema50(closes)
    # v10: use fixed Wilder's ADX from advanced_indicators
    try:
        from advanced_indicators import compute_adx_fixed, enrich_indicators
        adx = compute_adx_fixed(df)
    except ImportError:
        adx = compute_adx(df)
    vol_r  = compute_vol_ratio(df)

    # ATR — average true range (volatility measure)
    if len(df) >= 15:
        hl  = df["high"] - df["low"]
        hpc = (df["high"] - df["close"].shift()).abs()
        lpc = (df["low"]  - df["close"].shift()).abs()
        tr  = pd.concat([hl, hpc, lpc], axis=1).max(axis=1)
        atr = round(float(tr.rolling(14).mean().iloc[-1]), 2)
    else:
        atr = None

    # Trend context
    ltp = float(closes.iloc[-1])
    above_ema50 = (ltp > ema50) if ema50 else None

    base = {
        "rsi":           rsi,
        "macd":          macd["macd"],
        "macd_signal":   macd["signal"],
        "macd_hist":     macd["histogram"],
        "bb_upper":      bb["upper"],
        "bb_mid":        bb["mid"],
        "bb_lower":      bb["lower"],
        "pct_b":         bb["pct_b"],
        "ema_fast":      ema_x["ema_fast"],
        "ema_slow":      ema_x["ema_slow"],
        "ema_cross_pct": ema_x["cross_pct"],
        "ema50":         ema50,
        "above_ema50":   above_ema50,
        "adx":           adx,
        "vol_ratio":     vol_r,
        "atr":           atr,
        "bars_used":     len(df),
    }
    # v10: enrich with StochRSI, OBV divergence, candle patterns
    try:
        from advanced_indicators import enrich_indicators
        enrich_indicators(df, base)
    except Exception as _adv_err:
        logger.debug(f"Advanced indicators skipped: {_adv_err}")
    return base


# ─────────────────────────────────────────────────────────────
# Fix 1: Market Regime Detection
# ─────────────────────────────────────────────────────────────

def detect_market_regime(nifty_indicators: dict) -> str:
    """
    Determine overall NSE market regime from Nifty 50 indicators.

    Returns: "bull", "bear", or "range"

    "bull"  → Nifty above EMA50 AND ADX trending (strong uptrend)
    "bear"  → Nifty below EMA50 AND ADX trending (strong downtrend)
    "range" → ADX weak — market has no clear direction

    Used to scale all individual stock scores so the bot doesn't
    buy aggressively during a market crash or sell during a boom.
    """
    above = nifty_indicators.get("above_ema50")
    adx   = nifty_indicators.get("adx")
    trending = (adx is not None and adx >= config.ADX_MIN_FOR_TREND)

    if trending and above is True:
        return "bull"
    if trending and above is False:
        return "bear"
    return "range"


def regime_multiplier(regime: str) -> float:
    """Score multiplier based on market regime (Fix 1)."""
    return {
        "bull":  config.REGIME_BULL_MULT,
        "bear":  config.REGIME_BEAR_MULT,
        "range": config.REGIME_RANGE_MULT,
    }.get(regime, 1.0)


# ─────────────────────────────────────────────────────────────
# Fix 3: ATR-Based Position Sizing
# ─────────────────────────────────────────────────────────────

def atr_position_size(atr: Optional[float], ltp: float,
                       portfolio_value: float) -> Optional[int]:
    """
    Size a position so that 1 ATR move = ATR_RISK_PCT % of portfolio.

    Formula:
        risk_rupees = portfolio_value * ATR_RISK_PCT / 100
        qty         = risk_rupees / ATR

    Calm stock (small ATR) → more shares.
    Wild stock (large ATR) → fewer shares.
    Hard cap: qty * ltp cannot exceed MAX_POSITION_PCT% of portfolio.

    Returns None if ATR unavailable (caller falls back to flat sizing).
    """
    if not config.ATR_SIZING_ENABLED or not atr or atr <= 0 or ltp <= 0:
        return None
    risk_rupees = portfolio_value * (config.ATR_RISK_PCT / 100.0)
    qty         = int(risk_rupees / atr)
    # Hard cap
    max_qty     = int(portfolio_value * (config.MAX_POSITION_PCT / 100.0) / ltp)
    qty         = max(1, min(qty, max_qty))
    return qty


# ─────────────────────────────────────────────────────────────
# Fix 5: AI Confidence Smoothing (rolling window per symbol)
# ─────────────────────────────────────────────────────────────

_confidence_history: dict[str, list[float]] = {}   # symbol → last N scores

CONFIDENCE_HISTORY_FILE = "confidence_history.json"


def _load_confidence_history():
    """Load persisted confidence window from disk on startup."""
    global _confidence_history
    import json, os
    if not os.path.exists(CONFIDENCE_HISTORY_FILE):
        return
    try:
        with open(CONFIDENCE_HISTORY_FILE) as f:
            _confidence_history = json.load(f)
        logger.info(f"Loaded confidence history for {len(_confidence_history)} symbols")
    except Exception as e:
        logger.warning(f"Could not load confidence history: {e} — starting fresh")
        _confidence_history = {}


def _save_confidence_history():
    """Persist confidence window to disk so restarts don't wipe smoothing state."""
    import json
    try:
        with open(CONFIDENCE_HISTORY_FILE, "w") as f:
            json.dump(_confidence_history, f, indent=2)
    except Exception as e:
        logger.warning(f"Could not save confidence history: {e}")


# Load on module import — runs once when data_engine is first imported
_load_confidence_history()


_confidence_dirty: bool = False   # track if history needs saving

def smooth_confidence(symbol: str, new_confidence: float) -> float:
    """
    Keep a rolling window of the last N AI confidence scores and return the average.
    Eliminates single-call mood swings.

    v13 fix: no longer writes to disk on every call (was hitting disk 20×/scan
    for a 20-symbol watchlist — every scan). Now uses a dirty flag and writes
    only when flush_confidence_history() is called (once per scan cycle).
    """
    global _confidence_dirty
    window = config.AI_CONFIDENCE_WINDOW
    hist   = _confidence_history.setdefault(symbol, [])
    hist.append(new_confidence)
    if len(hist) > window:
        hist.pop(0)
    _confidence_dirty = True   # mark dirty; write deferred to end of scan
    return round(sum(hist) / len(hist), 4)


def flush_confidence_history():
    """Write confidence history to disk once per scan cycle (not per symbol)."""
    global _confidence_dirty
    if _confidence_dirty:
        _save_confidence_history()
        _confidence_dirty = False


# ─────────────────────────────────────────────────────────────
# Fix 5: Closed Candle Validation
# ─────────────────────────────────────────────────────────────

def is_candle_closed(interval: str = "day") -> bool:
    # v10: delegate to fixed implementation
    try:
        from advanced_indicators import is_candle_closed_v10
        return is_candle_closed_v10(interval)
    except ImportError:
        pass
    # fallback original
    """
    Check whether the current candle period is fully closed (not in-progress).

    For daily candles: the candle for today is only closed AFTER 15:30 IST.
    Signals fired on a partial candle (e.g. at 11am on a daily chart) use
    incomplete OHLCV data and will be wrong. This gate prevents that.

    interval:
      "day"    → candle closes at 15:30
      "60minute" → candle closes on the hour (xx:00)
      "30minute" → candle closes at :00 or :30
      "15minute" → candle closes at :00 :15 :30 :45
      "5minute"  → candle closes at every :00 :05 :10 ...
    """
    now = datetime.now()

    if interval == "day":
        # Daily candle closes at market end 15:30
        h, m = now.hour, now.minute
        closed = (h > 15) or (h == 15 and m >= 30)
        if not closed:
            logger.info(
                f"is_candle_closed(day): market still open at {h:02d}:{m:02d} — "
                f"daily candle not yet closed, skipping auto-execution"
            )
        return closed

    elif interval == "60minute":
        # Hourly candle: closed if we're past the :00 mark of this hour
        # i.e. we are at least 1 minute into the new hour
        return now.minute >= 1

    elif interval == "30minute":
        closed = now.minute >= 1 or now.minute >= 31
        return now.minute % 30 >= 1

    elif interval == "15minute":
        return now.minute % 15 >= 1

    elif interval == "5minute":
        return now.minute % 5 >= 1

    # Unknown interval — be conservative, allow through
    logger.warning(f"is_candle_closed: unknown interval '{interval}' — assuming closed")
    return True


# ─────────────────────────────────────────────────────────────
# Fix 6: Time-Series Continuity Check
# ─────────────────────────────────────────────────────────────

def check_timeseries_continuity(df: pd.DataFrame, symbol: str,
                                  interval: str = "day") -> bool:
    """
    Verify there are no unexpected gaps in the OHLCV time series before
    computing indicators. Gaps cause indicators (especially EMAs) to silently
    drift — an EMA computed across a missing-data gap is mathematically wrong.

    For daily intervals, checks that consecutive date gaps are ≤ 5 calendar days
    (covers long weekends + NSE holidays). Larger gaps = data outage or missing
    trading days, and are logged as warnings.

    Returns True if series looks continuous (safe to compute indicators).
    Returns False if gaps were found (caller can decide to skip or warn).
    """
    if df is None or len(df) < 2:
        logger.warning(f"{symbol}: too few bars for continuity check ({len(df) if df is not None else 0} bars)")
        return False

    if interval != "day":
        # Intraday continuity is complex (market hours vary); skip for now
        return True

    dates   = pd.to_datetime(df["date"]).dt.normalize()
    deltas  = dates.diff().dropna()
    max_gap = int(deltas.dt.days.max())

    # Allow up to 5 calendar days (e.g. Thu → Mon + 2-day holiday = 4 days)
    MAX_ALLOWED_GAP_DAYS = 5
    bad_gaps = deltas[deltas.dt.days > MAX_ALLOWED_GAP_DAYS]

    if len(bad_gaps) > 0:
        for idx in bad_gaps.index:
            gap_days = int(deltas[idx].days)
            from_date = str(dates.iloc[idx - 1])[:10]
            to_date   = str(dates.iloc[idx])[:10]
            logger.warning(
                f"{symbol}: time-series gap of {gap_days} calendar days "
                f"({from_date} → {to_date}) — indicators may be unreliable"
            )
        return False

    logger.debug(f"{symbol}: continuity OK — {len(df)} bars, max gap {max_gap}d")
    return True


# ─────────────────────────────────────────────────────────────
# Fix 6: Sigmoid Score → Confidence (no integer cliff)
# ─────────────────────────────────────────────────────────────

def sigmoid_confidence(raw_score: float, threshold: float) -> float:
    """
    Map a raw weighted score to a smooth 0-1 confidence via sigmoid.

    A score exactly at the threshold → 0.5 confidence.
    Scores further away → approach 1.0 or 0.0 smoothly.
    No more "1.9 = trash, 2.0 = gold" cliff.
    """
    x = config.SCORE_SIGMOID_STEEPNESS * (abs(raw_score) - threshold)
    return round(1.0 / (1.0 + np.exp(-x)), 4)


# ─────────────────────────────────────────────────────────────
# Quant Scoring Model — v5 (weighted + regime + sigmoid + ATR)
# ─────────────────────────────────────────────────────────────

def quant_score(
    indicators:       dict,
    position:         Optional[dict],
    ltp:              float,
    regime:           str = "bull",
    portfolio_val:    float = 0.0,
    adaptive_weights: Optional[dict] = None,   # HMM regime-adaptive weights
) -> dict:
    """
    Weighted, regime-aware, sigmoid-smoothed scoring model.

    Fix 1 — Market Regime:   score multiplied by regime_multiplier()
    Fix 2 — Weights:         each indicator has its own importance weight
    Fix 3 — ATR Sizing:      suggested_qty computed from volatility
    Fix 6 — Sigmoid:         continuous confidence, no integer cliff
    HMM   — Adaptive Weights: weights shift per detected regime state

    Strategy modes (config.STRATEGY_MODE):
      "trend"     — trade with the EMA50 macro trend
      "reversion" — classic oversold/overbought
      "hybrid"    — trend filter gates reversion (default)
    """
    # Use HMM-adaptive weights if provided, else fall back to config constants
    aw = adaptive_weights or {}
    W_EMA50 = aw.get("WEIGHT_TREND_EMA50", config.WEIGHT_TREND_EMA50)
    W_MACD  = aw.get("WEIGHT_MACD",        config.WEIGHT_MACD)
    W_RSI   = aw.get("WEIGHT_RSI",         config.WEIGHT_RSI)
    W_EMA_X = aw.get("WEIGHT_EMA_CROSS",   config.WEIGHT_EMA_CROSS)
    W_BB    = aw.get("WEIGHT_BB",          config.WEIGHT_BB)
    W_VOL   = aw.get("WEIGHT_VOLUME",      config.WEIGHT_VOLUME)

    weighted_score = 0.0
    reasons        = []
    mode           = config.STRATEGY_MODE

    # ── Stop loss / take profit override (always first) ───────
    if position and ltp:
        entry = position["avg_price"]
        ret   = (ltp - entry) / entry * 100
        if ret >= config.TAKE_PROFIT_PCT:
            return {
                "signal": "SELL", "score": 10.0, "confidence": 0.95,
                "regime": regime, "suggested_qty": None,
                "reasoning": f"Take profit hit: +{ret:.2f}% (entry ₹{entry:.2f})",
            }
        if ret <= -config.STOP_LOSS_PCT:
            return {
                "signal": "SELL", "score": -10.0, "confidence": 0.95,
                "regime": regime, "suggested_qty": None,
                "reasoning": f"Stop loss hit: {ret:.2f}% (entry ₹{entry:.2f})",
            }

    # ── Trend context ─────────────────────────────────────────
    ema50       = indicators.get("ema50")
    above_ema50 = indicators.get("above_ema50")
    adx         = indicators.get("adx")
    trending    = (adx is not None and adx >= config.ADX_MIN_FOR_TREND) if config.ADX_MIN_FOR_TREND > 0 else True

    # EMA50 trend signal — weight from HMM adaptive or config static
    if mode in ("trend", "hybrid") and ema50 and above_ema50 is not None:
        w = W_EMA50
        if above_ema50 and trending:
            weighted_score += w
            reasons.append(f"[W={w}] Price above EMA50 ₹{ema50:.0f} uptrend ADX={adx:.0f}" if adx else f"[W={w}] Price above EMA50 ₹{ema50:.0f}")
        elif not above_ema50 and trending:
            weighted_score -= w
            reasons.append(f"[W={w}] Price below EMA50 ₹{ema50:.0f} downtrend ADX={adx:.0f}" if adx else f"[W={w}] Price below EMA50 ₹{ema50:.0f}")
        elif not trending and adx:
            reasons.append(f"Ranging market ADX={adx:.0f} — trend weight suppressed")

    # RSI — weight from HMM adaptive or config static
    rsi = indicators.get("rsi")
    if rsi is not None:
        w = W_RSI
        if mode == "trend":
            if above_ema50 and rsi < 50:
                weighted_score += w; reasons.append(f"[W={w}] RSI pullback in uptrend ({rsi:.1f})")
            elif above_ema50 is False and rsi > 50:
                weighted_score -= w; reasons.append(f"[W={w}] RSI bounce in downtrend ({rsi:.1f})")
        else:
            if rsi < config.RSI_OVERSOLD_STRONG:
                depth = (config.RSI_OVERSOLD_STRONG - rsi) / config.RSI_OVERSOLD_STRONG
                contrib = w * (1.0 + depth)
                weighted_score += contrib
                reasons.append(f"[W={contrib:.2f}] RSI strongly oversold ({rsi:.1f})")
            elif rsi < config.RSI_OVERSOLD_MILD:
                contrib = w * 0.6
                weighted_score += contrib
                reasons.append(f"[W={contrib:.2f}] RSI oversold ({rsi:.1f})")
            elif rsi > config.RSI_OVERBOUGHT_STRONG:
                depth = (rsi - config.RSI_OVERBOUGHT_STRONG) / (100 - config.RSI_OVERBOUGHT_STRONG)
                contrib = w * (1.0 + depth)
                weighted_score -= contrib
                reasons.append(f"[W={contrib:.2f}] RSI strongly overbought ({rsi:.1f})")
            elif rsi > config.RSI_OVERBOUGHT_MILD:
                contrib = w * 0.6
                weighted_score -= contrib
                reasons.append(f"[W={contrib:.2f}] RSI overbought ({rsi:.1f})")

    # MACD — weight from HMM adaptive or config static
    macd = indicators.get("macd")
    hist = indicators.get("macd_hist")
    if macd is not None and hist is not None:
        w = W_MACD
        if macd > 0 and hist > 0:
            weighted_score += w;       reasons.append(f"[W={w}] MACD bullish + rising histogram")
        elif macd > 0:
            weighted_score += w * 0.5; reasons.append(f"[W={w*0.5:.2f}] MACD above zero")
        elif macd < 0 and hist < 0:
            weighted_score -= w;       reasons.append(f"[W={w}] MACD bearish + falling histogram")
        elif macd < 0:
            weighted_score -= w * 0.5; reasons.append(f"[W={w*0.5:.2f}] MACD below zero")

    # Bollinger Bands — weight from HMM adaptive or config static
    pct_b = indicators.get("pct_b")
    if pct_b is not None:
        w = W_BB
        if mode == "trend" and above_ema50:
            if pct_b > 0.8:
                weighted_score += w * 0.5; reasons.append(f"[W={w*0.5:.2f}] Breaking BB upper in uptrend (%B={pct_b:.2f})")
        else:
            if pct_b < 0.1:
                weighted_score += w;       reasons.append(f"[W={w}] Near BB lower band (%B={pct_b:.2f})")
            elif pct_b < 0.2:
                weighted_score += w * 0.5; reasons.append(f"[W={w*0.5:.2f}] Below BB midline (%B={pct_b:.2f})")
            elif pct_b > 0.9:
                weighted_score -= w;       reasons.append(f"[W={w}] Near BB upper band (%B={pct_b:.2f})")
            elif pct_b > 0.8:
                weighted_score -= w * 0.5; reasons.append(f"[W={w*0.5:.2f}] Above BB midline (%B={pct_b:.2f})")

    # EMA cross — weight from HMM adaptive or config static
    cross_pct = indicators.get("ema_cross_pct")
    if cross_pct is not None:
        w = W_EMA_X
        strength = min(abs(cross_pct) / 0.3, 1.5)
        if cross_pct > 0:
            weighted_score += w * strength; reasons.append(f"[W={w*strength:.2f}] EMA9 above EMA21 (+{cross_pct:.2f}%)")
        else:
            weighted_score -= w * strength; reasons.append(f"[W={w*strength:.2f}] EMA9 below EMA21 ({cross_pct:.2f}%)")

    # Volume — weight from HMM adaptive or config static
    vol_ratio = indicators.get("vol_ratio")
    if vol_ratio is not None:
        w = W_VOL
        if vol_ratio > 2.5:
            weighted_score += w;       reasons.append(f"[W={w}] High volume spike ({vol_ratio:.1f}x)")
        elif vol_ratio > 1.5:
            weighted_score += w * 0.5; reasons.append(f"[W={w*0.5:.2f}] Above-avg volume ({vol_ratio:.1f}x)")

    # ── Hybrid: suppress counter-trend signals ────────────────
    if mode == "hybrid" and trending and above_ema50 is not None:
        if above_ema50 and weighted_score < 0:
            weighted_score = max(weighted_score, 0.0)
            reasons.append("Hybrid: suppressed weak sell in uptrend")
        elif not above_ema50 and weighted_score > 0:
            weighted_score = min(weighted_score, 0.0)
            reasons.append("Hybrid: suppressed weak buy in downtrend")

    # Fix 1: apply regime multiplier to the raw score ─────────
    r_mult = regime_multiplier(regime)
    if regime == "bear" and weighted_score > 0:
        # In bear market: dampen buy scores heavily
        weighted_score *= r_mult
        reasons.append(f"Bear market regime — BUY score dampened x{r_mult}")
    elif regime == "range":
        weighted_score *= r_mult
        reasons.append(f"Ranging market regime — score dampened x{r_mult}")
    # Bull regime: no dampening (mult = 1.0)

    # Fix 6: sigmoid confidence (smooth, no integer cliff) ─────
    buy_thresh  = config.SCORE_BUY_THRESHOLD
    sell_thresh = abs(config.SCORE_SELL_THRESHOLD)

    if weighted_score >= buy_thresh:
        signal     = "BUY"
        confidence = sigmoid_confidence(weighted_score, buy_thresh)
    elif weighted_score <= -sell_thresh:
        signal     = "SELL"
        confidence = sigmoid_confidence(weighted_score, sell_thresh)
    else:
        signal     = "HOLD"
        # Confidence = how close to either threshold (0 = dead centre)
        nearest    = min(buy_thresh - weighted_score, weighted_score + sell_thresh)
        confidence = round(max(0.0, 1.0 - (nearest / buy_thresh)), 4)

    # ── v10: StochRSI ─────────────────────────────────────────
    stoch_k = indicators.get("stoch_rsi_k")
    stoch_sig = indicators.get("stoch_signal", "neutral")
    if stoch_k is not None and getattr(config, "STOCH_RSI_ENABLED", True):
        w = aw.get("WEIGHT_STOCH_RSI", getattr(config, "WEIGHT_STOCH_RSI", 1.0))
        if stoch_sig == "oversold":
            weighted_score += w * 0.8
            reasons.append(f"[W={w*0.8:.2f}] StochRSI oversold ({stoch_k:.1f})")
        elif stoch_sig == "overbought":
            weighted_score -= w * 0.8
            reasons.append(f"[W={w*0.8:.2f}] StochRSI overbought ({stoch_k:.1f})")

    # ── v10: OBV Divergence ───────────────────────────────────
    obv_div = indicators.get("obv_divergence")
    if obv_div and getattr(config, "OBV_DIV_ENABLED", True):
        w = aw.get("WEIGHT_OBV_DIV", getattr(config, "WEIGHT_OBV_DIV", 0.8))
        if obv_div == "bullish":
            weighted_score += w
            reasons.append(f"[W={w}] OBV bullish divergence")
        elif obv_div == "bearish":
            weighted_score -= w
            reasons.append(f"[W={w}] OBV bearish divergence")

    # ── v10: Candle Pattern ───────────────────────────────────
    pattern = indicators.get("candle_pattern")
    if pattern and getattr(config, "CANDLE_PATTERN_ENABLED", True):
        try:
            from advanced_indicators import candle_pattern_bias
            bias = candle_pattern_bias(pattern)
            w    = aw.get("WEIGHT_CANDLE", getattr(config, "WEIGHT_CANDLE", 0.6))
            contrib = w * bias
            if abs(contrib) > 0.1:
                weighted_score += contrib
                direction = "bullish" if contrib > 0 else "bearish"
                reasons.append(f"[W={abs(contrib):.2f}] Candle pattern: {pattern} ({direction})")
        except ImportError:
            pass

    # Fix 3: ATR-based suggested position size ─────────────────
    atr = indicators.get("atr")
    suggested_qty = atr_position_size(atr, ltp, portfolio_val) if portfolio_val > 0 else None

    return {
        "signal":        signal,
        "score":         round(weighted_score, 4),
        "confidence":    confidence,
        "regime":        regime,
        "suggested_qty": suggested_qty,
        "reasoning":     "; ".join(reasons) if reasons else "Neutral",
    }
