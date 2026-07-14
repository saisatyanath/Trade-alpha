"""
ticker_engine.py — Real-time WebSocket tick streaming via Upstox

Architecture:
  - Upstox MarketDataStreamerV3 runs in a background thread
  - Ticks are stored in _tick_store (thread-safe dict, keyed by symbol)
  - Any module calls get_last_tick(symbol) to read the latest price
  - On disconnect: auto-reconnect handled by Upstox SDK
  - Order book (5-level depth) captured when available in FULL mode

  Upstox instrument keys have the form  "NSE_EQ|<ISIN>"  or  "NSE_EQ|<symbol>"
  depending on how the symbol list is resolved.  This module maintains a
  symbol ↔ instrument_key map built at startup from Upstox's instrument CSV.

  Order execution still flows through Zerodha Kite (data_engine / arbiter).
  This file is data-only — no orders are ever placed here.

Usage:
  from ticker_engine import start_ticker, get_last_tick, stop_ticker

  start_ticker(symbols)          # call once at startup
  tick = get_last_tick("TCS")    # returns latest tick dict or None
  stop_ticker()                  # call on clean shutdown

Public surface is identical to the old KiteTicker-based ticker_engine so
that main.py, arbiter.py, and dual_feed.py require zero changes.
"""

import logging
import threading
import time
import io
import zipfile
from collections import deque
from datetime import datetime
from typing import Optional

import requests

import config

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Tick Store — thread-safe in-memory price cache
# ─────────────────────────────────────────────────────────────

_tick_store: dict[str, dict] = {}       # symbol → tick dict
_symbol_to_ikey: dict[str, str] = {}    # "TCS" → "NSE_EQ|INE059A01026"
_ikey_to_symbol: dict[str, str] = {}    # reverse map
_store_lock = threading.Lock()

# ── Order Book Store ─────────────────────────────────────────
_book_store: dict[str, dict] = {}       # symbol → {bids, asks, ts}

# ── Spoof Detection Ring Buffer ───────────────────────────────
_SPOOF_WINDOW_SEC  = 30
_SPOOF_WALL_MIN_QTY = 5000
_spoof_history: dict[str, deque] = {}   # symbol → deque of wall events

_streamer   = None
_running    = False
_lock       = threading.Lock()

# ─────────────────────────────────────────────────────────────
# Upstox Instrument Key Resolution
# ─────────────────────────────────────────────────────────────

_UPSTOX_NSE_EQ_CSV = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.csv.gz"

_ikey_cache: dict[str, str] = {}       # tradingsymbol.upper() → instrument_key
_ikey_cache_date: str = ""


def _build_ikey_cache() -> None:
    """
    Download Upstox's NSE instrument CSV (refreshed daily) and build a
    tradingsymbol → instrument_key lookup.

    Upstox publishes a compressed CSV at a stable URL; each row has columns:
      instrument_key, exchange_token, tradingsymbol, name, expiry,
      strike, segment, lot_size, instrument_type, exchange

    We filter for segment == "NSE_EQ" and index by tradingsymbol.
    """
    global _ikey_cache, _ikey_cache_date

    today = datetime.now().strftime("%Y-%m-%d")
    if _ikey_cache and _ikey_cache_date == today:
        return  # already fresh

    try:
        logger.info("Downloading Upstox NSE instrument list…")
        resp = requests.get(_UPSTOX_NSE_EQ_CSV, timeout=30)
        resp.raise_for_status()

        # The file is a .gz — decompress in memory
        import gzip
        content = gzip.decompress(resp.content).decode("utf-8")

        import csv
        reader = csv.DictReader(io.StringIO(content))
        cache: dict[str, str] = {}
        for row in reader:
            seg = row.get("segment", "").strip()
            if seg != "NSE_EQ":
                continue
            sym  = row.get("tradingsymbol", "").strip().upper()
            ikey = row.get("instrument_key", "").strip()
            if sym and ikey:
                cache[sym] = ikey

        _ikey_cache      = cache
        _ikey_cache_date = today
        logger.info(f"Loaded {len(cache)} NSE EQ instrument keys from Upstox")

    except Exception as e:
        logger.error(f"Failed to build Upstox instrument cache: {e}")
        # Leave existing cache in place if we have one


def get_instrument_key(symbol: str) -> Optional[str]:
    """Return the Upstox instrument_key for an NSE EQ symbol, e.g. 'NSE_EQ|INE059A01026'."""
    _build_ikey_cache()
    return _ikey_cache.get(symbol.upper())


# ─────────────────────────────────────────────────────────────
# Upstox Access Token Helper
# ─────────────────────────────────────────────────────────────

def _get_upstox_access_token() -> str:
    """
    Return a valid Upstox access token.

    Reads UPSTOX_ACCESS_TOKEN from config (set daily via --upstox-login or env var).
    Raises RuntimeError with a clear message if not set.
    """
    token = getattr(config, "UPSTOX_ACCESS_TOKEN", "")
    if not token or token in ("", "your_upstox_access_token_here"):
        raise RuntimeError(
            "UPSTOX_ACCESS_TOKEN not set.\n"
            "Run:  python main.py --upstox-login\n"
            "Then set the printed token:  export UPSTOX_ACCESS_TOKEN=<token>"
        )
    return token


# ─────────────────────────────────────────────────────────────
# Upstox Protobuf Decoder
# ─────────────────────────────────────────────────────────────

def _decode_upstox_tick(msg) -> Optional[dict]:
    """
    Decode an Upstox MarketDataStreamerV3 message into a normalised tick dict.

    Upstox V3 sends Protobuf-encoded frames.  The upstox-python SDK decodes
    them into a FeedResponse object whose structure mirrors the proto file:

      feed_response.feeds  →  dict[instrument_key → MarketFullFeed | ...]
      Each feed has:
        ff.market_ff.ltpc  → {ltp, ltt, ltq, cp}       (LTP + close price)
        ff.market_ff.ohlcv → {open, high, low, close, volume, ...}
        ff.market_ff.depth → {bid, ask}  each a list of {quantity, price, orders}

    We normalise to the same dict schema the old KiteTicker ticker used so
    that data_engine.update_tick_data() and all callers need no changes.
    """
    try:
        # The SDK wraps the decoded proto in a dict-like object or raw proto message.
        # Upstox SDK ≥ 2.x returns a dict from the on_message callback.
        if not msg or not hasattr(msg, "feeds"):
            return None

        result = {}
        for ikey, feed in msg.feeds.items():
            symbol = _ikey_to_symbol.get(ikey)
            if not symbol:
                continue

            mff = getattr(feed, "market_ff", None) or getattr(feed, "index_ff", None)
            if mff is None:
                continue

            ltpc   = getattr(mff, "ltpc",  None)
            ohlcv  = getattr(mff, "ohlcv", None)
            depth  = getattr(mff, "depth", None)

            ltp        = float(getattr(ltpc,  "ltp",    0) or 0)
            prev_close = float(getattr(ltpc,  "cp",     0) or 0)
            open_      = float(getattr(ohlcv, "open",   0) or 0) if ohlcv else 0.0
            high       = float(getattr(ohlcv, "high",   0) or 0) if ohlcv else 0.0
            low        = float(getattr(ohlcv, "low",    0) or 0) if ohlcv else 0.0
            volume     = int(getattr(ohlcv,   "volume", 0) or 0) if ohlcv else 0
            change_pct = round((ltp - prev_close) / prev_close * 100, 2) if prev_close else 0.0

            # Best bid / ask from depth
            bid = ask = 0.0
            bids_raw = asks_raw = []
            if depth:
                bid_levels = list(getattr(depth, "bid", []))
                ask_levels = list(getattr(depth, "ask", []))
                bids_raw   = [{"price": float(l.price or 0),
                                "quantity": int(l.quantity or 0),
                                "orders":   int(getattr(l, "orders", 0) or 0)}
                               for l in bid_levels[:5]]
                asks_raw   = [{"price": float(l.price or 0),
                                "quantity": int(l.quantity or 0),
                                "orders":   int(getattr(l, "orders", 0) or 0)}
                               for l in ask_levels[:5]]
                bid = bids_raw[0]["price"] if bids_raw else 0.0
                ask = asks_raw[0]["price"] if asks_raw else 0.0

            now_ts = time.time()
            tick = {
                "symbol":     symbol,
                "ltp":        ltp,
                "open":       open_,
                "high":       high,
                "low":        low,
                "prev_close": prev_close,
                "volume":     volume,
                "bid":        bid,
                "ask":        ask,
                "change_pct": change_pct,
                "timestamp":  datetime.now().isoformat(),
            }
            result[symbol] = (tick, bids_raw, asks_raw, now_ts)

        return result  # type: ignore[return-value]

    except Exception as e:
        logger.debug(f"Tick decode error: {e}")
        return None


# ─────────────────────────────────────────────────────────────
# Streamer Callbacks
# ─────────────────────────────────────────────────────────────

def _on_message(msg) -> None:
    decoded = _decode_upstox_tick(msg)
    if not decoded:
        return

    with _store_lock:
        for symbol, (tick, bids_raw, asks_raw, now_ts) in decoded.items():
            _tick_store[symbol] = tick

            # Order book
            _book_store[symbol] = {
                "bids": bids_raw,
                "asks": asks_raw,
                "ts":   now_ts,
            }

            # Spoof wall tracking
            if symbol not in _spoof_history:
                _spoof_history[symbol] = deque(maxlen=200)
            for side, levels in (("bid", bids_raw), ("ask", asks_raw)):
                for lvl in levels:
                    if lvl["quantity"] >= _SPOOF_WALL_MIN_QTY:
                        _spoof_history[symbol].append({
                            "price": lvl["price"],
                            "qty":   lvl["quantity"],
                            "side":  side,
                            "ts":    now_ts,
                        })


def _on_open() -> None:
    logger.info("Upstox WebSocket connected ✅")


def _on_close() -> None:
    logger.warning("Upstox WebSocket disconnected")


def _on_error(msg) -> None:
    logger.error(f"Upstox WebSocket error: {msg}")


# ─────────────────────────────────────────────────────────────
# Public API  (identical surface to old KiteTicker version)
# ─────────────────────────────────────────────────────────────

def start_ticker(symbols: list[str]) -> bool:
    """
    Build the Upstox instrument key map and start the MarketDataStreamerV3.

    Must be called after UPSTOX_ACCESS_TOKEN is set in config / env.
    Returns True if started successfully, False on error.
    """
    global _streamer, _running

    with _lock:
        if _running:
            logger.info("Upstox ticker already running")
            return True

        try:
            import upstox_client  # pip install upstox-python

            access_token = _get_upstox_access_token()

            # Build symbol ↔ instrument_key maps
            logger.info(f"Resolving Upstox instrument keys for {len(symbols)} symbols…")
            ikeys: list[str] = []
            missing: list[str] = []
            for sym in symbols:
                ikey = get_instrument_key(sym)
                if ikey is None:
                    missing.append(sym)
                    continue
                _symbol_to_ikey[sym.upper()] = ikey
                _ikey_to_symbol[ikey]         = sym.upper()
                ikeys.append(ikey)

            if missing:
                logger.warning(f"No Upstox instrument key for: {', '.join(missing)}")

            if not ikeys:
                logger.error("No valid instrument keys — cannot start Upstox ticker")
                return False

            # Configure Upstox client
            configuration = upstox_client.Configuration()
            configuration.access_token = access_token

            # MarketDataStreamerV3 — full mode includes OHLCV + depth
            _streamer = upstox_client.MarketDataStreamerV3(
                upstox_client.ApiClient(configuration),
                ikeys,
                "full",  # "ltpc" | "full" — full gives OHLCV + order book
            )

            _streamer.on("open",    _on_open)
            _streamer.on("message", _on_message)
            _streamer.on("close",   _on_close)
            _streamer.on("error",   _on_error)

            # Run streamer in a daemon thread
            t = threading.Thread(target=_streamer.connect, daemon=True, name="upstox-ticker")
            t.start()

            _running = True

            # Wait up to 6s for first tick
            deadline = time.time() + 6
            while time.time() < deadline:
                if _tick_store:
                    break
                time.sleep(0.25)

            logger.info(f"Upstox MarketDataStreamerV3 started 🚀  ({len(ikeys)} instruments)")
            return True

        except ImportError:
            logger.error(
                "upstox-python SDK not installed.\n"
                "Run:  pip install upstox-python"
            )
            _running = False
            return False
        except Exception as e:
            logger.error(f"Failed to start Upstox ticker: {e}")
            _running = False
            return False


def stop_ticker() -> None:
    """Gracefully close the Upstox WebSocket connection."""
    global _running
    _running = False
    if _streamer:
        try:
            _streamer.close()
            logger.info("Upstox ticker stopped")
        except Exception as e:
            logger.warning(f"Upstox ticker close error: {e}")


def get_last_tick(symbol: str) -> Optional[dict]:
    """
    Return the latest tick dict for a symbol, or None if not yet received.

    Same return schema as the old KiteTicker version:
      symbol, ltp, open, high, low, prev_close, volume,
      bid, ask, change_pct, timestamp
    """
    with _store_lock:
        return _tick_store.get(symbol.upper())


def get_all_ticks() -> dict[str, dict]:
    """Return a snapshot of all latest ticks keyed by symbol."""
    with _store_lock:
        return dict(_tick_store)


def is_ticker_alive() -> bool:
    """True if ticker is running and has received at least one tick."""
    return _running and bool(_tick_store)


def get_order_book(symbol: str) -> Optional[dict]:
    """
    Return the latest 5-level order book for a symbol, or None.

    Returns dict with keys:
      bids : list of {price, quantity, orders} — best bid first
      asks : list of {price, quantity, orders} — best ask first
      ts   : epoch timestamp of last update

    ── v33 GUARDRAIL: NO MICROSTRUCTURE ALPHA ──────────────────────────────
    The order book is modelled for EXECUTION purposes only:
      ✓  Permitted uses: timing child order placement (TWAP/VWAP slice sizing),
         spread estimation for pretrade cost, spoof-wall detection for risk,
         smart order routing urgency decisions.

      ✗  Forbidden uses: predicting SHORT-TERM PRICE DIRECTION from LOB state.
         Book imbalance, quote pressure, or depth signals must NOT be fed into
         ml_features.extract_features(), signal_engine, or arbiter alpha scores.

    Rationale: LOB-derived price prediction (microstructure alpha) is a
    distinct, high-frequency strategy requiring co-location and sub-ms
    execution.  This system operates at minute-to-day horizons.  Mixing
    microstructure signals with daily-horizon ML creates look-ahead bias in
    backtests and unstable live signals.  The boundary is intentional.
    ────────────────────────────────────────────────────────────────────────
    """
    with _store_lock:
        return _book_store.get(symbol.upper())


def get_book_imbalance(symbol: str) -> Optional[float]:
    """
    Order book imbalance across all 5 bid/ask levels.

    Range: -1.0 (fully ask-heavy) to +1.0 (fully bid-heavy)

    ── v33 GUARDRAIL: EXECUTION USE ONLY — NOT AN ALPHA SIGNAL ────────────
    Book imbalance is provided for:
      ✓  Execution timing — gauge whether to be passive/aggressive on a slice
      ✓  Risk monitoring  — detect structural order book stress
      ✓  Spoof detection  — used by detect_spoof_wall() for compliance

    It MUST NOT be used as:
      ✗  A feature in ml_features.extract_features()
      ✗  A signal in signal_engine.py (e.g. imbalance > threshold → BUY)
      ✗  An alpha term added to arbiter's composite score

    Short-term price prediction from LOB imbalance is microstructure alpha
    (see Cont et al. 2014).  This system does not implement microstructure
    alpha — see module-level guardrail in market_impact.py and ml_features.py.
    ────────────────────────────────────────────────────────────────────────
    """
    book = get_order_book(symbol)
    if not book:
        return None
    bid_qty = sum(l["quantity"] for l in book["bids"] if l["quantity"] > 0)
    ask_qty = sum(l["quantity"] for l in book["asks"] if l["quantity"] > 0)
    total = bid_qty + ask_qty
    if total == 0:
        return None
    return round((bid_qty - ask_qty) / total, 4)


def detect_spoof_wall(symbol: str) -> dict:
    """
    Detect spoofing: large walls that appear and vanish within SPOOF_WINDOW_SEC.
    Returns dict: {spoof_detected, side, vanished_count, details}
    """
    sym = symbol.upper()
    result = {
        "spoof_detected": False,
        "side":           None,
        "vanished_count": 0,
        "details":        [],
    }

    with _store_lock:
        history = list(_spoof_history.get(sym, []))
        book    = _book_store.get(sym)

    if not book or not history:
        return result

    now_ts = time.time()
    cutoff = now_ts - _SPOOF_WINDOW_SEC
    current_bid_prices = {l["price"] for l in book["bids"] if l["quantity"] >= _SPOOF_WALL_MIN_QTY}
    current_ask_prices = {l["price"] for l in book["asks"] if l["quantity"] >= _SPOOF_WALL_MIN_QTY}

    vanished = []
    for entry in history:
        if entry["ts"] < cutoff:
            continue
        price, side = entry["price"], entry["side"]
        if side == "bid" and price not in current_bid_prices:
            vanished.append(entry)
        elif side == "ask" and price not in current_ask_prices:
            vanished.append(entry)

    if vanished:
        result["spoof_detected"] = True
        result["vanished_count"] = len(vanished)
        result["details"]        = vanished
        bid_v = sum(1 for v in vanished if v["side"] == "bid")
        result["side"] = "bid" if bid_v >= len(vanished) - bid_v else "ask"
        logger.info(
            f"⚠️  Spoof wall detected on {symbol}: {len(vanished)} wall(s) "
            f"vanished within {_SPOOF_WINDOW_SEC}s (side={result['side']})"
        )

    return result


# ─────────────────────────────────────────────────────────────
# Drop-in replacement for data_engine.get_quotes_bulk()
# ─────────────────────────────────────────────────────────────

import threading as _rest_threading
_rest_fallback_lock = _rest_threading.Lock()


def get_quotes_streaming(symbols: list[str]) -> dict[str, dict]:
    """
    Drop-in replacement for data_engine.get_quotes_bulk() using WebSocket ticks.

    Symbols with no live tick yet (pre-market, WS gap) fall back to a single
    batched Kite REST call — execution broker, not data broker.
    """
    from data_engine import get_quotes_bulk as _rest_bulk

    result: dict[str, dict] = {}
    missing: list[str] = []

    for sym in symbols:
        tick = get_last_tick(sym)
        if tick and tick.get("ltp", 0) > 0:
            result[sym] = tick
        else:
            missing.append(sym)

    if missing:
        logger.debug(
            f"WS→REST fallback: {len(missing)} symbol(s) missing ticks "
            f"— fetching via Kite REST"
        )
        with _rest_fallback_lock:
            rest = _rest_bulk(missing)
        result.update(rest)

    return result
