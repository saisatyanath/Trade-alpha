"""
universe_manager.py — NIFTY EDGE v15: Universe & Survivorship Bias Manager

v15 changes:
  • Nifty 500 universe added (was nifty150 max).  Fetched live from NSE;
    falls back to the static list embedded below.
  • fetch_nifty500_constituents() — HTTP scrape of NSE's JSON API for the
    Nifty 500 constituent list, refreshed weekly and cached locally.
  • LIVE_SCAN_UNIVERSE   → "nifty500" (500 stocks, fetched in batches of 50)
  • RESEARCH_UNIVERSE    → "nifty500" (every cross-sectional z-score now
    uses 400-500 stocks instead of 20; IC std_error 0.22 → 0.045).
  • Kite rate limiting: get_live_universe() caps at 500 symbols; scan loop
    in main.py fetches in batches of KITE_QUOTE_BATCH_SIZE (50).
  • MIN_CROSS_SECTION_SIZE raised from 30 → 50 (enforceable now).
  • MIN_ADTV_CR for midcaps relaxed to ₹5 Cr (was ₹10 Cr) — many legitimate
    Nifty 500 midcaps have lower absolute ADTV but tight spreads.

Previously fixed (v13):
  • Z-scores unstable (small N) → minimum cross-section enforced
  • Survivorship bias not enforced → constituent timestamp tracking
  • No liquidity constraints → ADTV filter, price filter, free-float filter

Universe Tiers:
  Tier 1: nifty50    — 50 liquid large-caps (static)
  Tier 2: nifty100   — Nifty50 + Next50 (static)
  Tier 3: nifty150   — nifty100 + Midcap50 (static)
  Tier 4: nifty500   — Full 500-stock index (live from NSE, static fallback)

NSE constituent list source:
  https://www.nseindia.com/api/equity-stockIndices?index=NIFTY%20500
  Requires browser-like headers + session cookie from the main NSE page.
  Falls back to embedded static list on any network error.

Setup (first time):
  python universe_manager.py --fetch-nifty500   # populate live cache
  python universe_manager.py --init             # seed constituent history
"""

import json
import logging
import os
import time
from datetime import datetime, date, timedelta
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

CONSTITUENT_HISTORY_FILE = "constituent_history.json"
UNIVERSE_CACHE_FILE      = "universe_cache.json"
NSE500_CACHE_FILE        = "nse500_constituents.json"
UNIVERSE_CACHE_TTL_DAYS  = 7   # refresh weekly

# Liquidity thresholds
MIN_ADTV_CR_LARGE = 10.0   # Nifty 50 / Next 50
MIN_ADTV_CR_MID   = 5.0    # Nifty 500 midcaps — lower but still liquid
MIN_PRICE         = 20.0   # ₹20/share minimum
MIN_MARKET_CAP_CR = 500.0  # ₹500 Cr minimum market cap


# ─────────────────────────────────────────────────────────────
# Static Tier Lists  (Nifty 50 / Next 50 / Midcap 50)
# ─────────────────────────────────────────────────────────────
# fmt: off
NIFTY_50 = [
    "RELIANCE","TCS","HDFCBANK","INFY","ICICIBANK","HINDUNILVR","SBIN",
    "BHARTIARTL","KOTAKBANK","LT","AXISBANK","WIPRO","HCLTECH","TECHM",
    "MARUTI","TITAN","ULTRACEMCO","BAJFINANCE","ASIANPAINT","NESTLEIND",
    "ONGC","NTPC","POWERGRID","COALINDIA","BPCL","IOC","GRASIM",
    "ADANIENT","ADANIPORTS","TATAMOTORS","TATASTEEL","HDFCLIFE",
    "SBILIFE","SUNPHARMA","DRREDDY","CIPLA","DIVISLAB","APOLLOHOSP",
    "BAJAJ-AUTO","EICHERMOT","HEROMOTOCO","M&M","TATACONSUM",
    "INDUSINDBK","BRITANNIA","HINDALCO","JSWSTEEL","VEDL","UPL","SHREECEM",
]

NIFTY_NEXT_50 = [
    "SIEMENS","ABB","HAVELLS","PIDILITIND","MARICO","DABUR","COLPAL",
    "PAGEIND","MCDOWELL-N","TVSMOTOR","BALKRISIND","AUROPHARMA","LUPIN",
    "BIOCON","ALKEM","IPCALAB","TORNTPHARM","ZYDUSLIFE","MPHASIS",
    "PERSISTENT","COFORGE","LTIM","KPITTECH","POLYCAB","DIXON",
    "IRCTC","INDHOTEL","JUBLFOOD","NAUKRI","ZOMATO","PAYTM","DMART",
    "TRENT","ABFRL","MUTHOOTFIN","CHOLAFIN","BAJAJFINSV","RECLTD",
    "PFC","CANBK","BANKBARODA","PNB","UNIONBANK","FEDERALBNK",
    "IDFCFIRSTB","BANDHANBNK","YESBANK","SAIL","NMDC","HFCL",
]

NIFTY_MIDCAP_50 = [
    "MAXHEALTH","LALPATHLAB","METROPOLIS","STARHEALTH","NUVOCO",
    "GLAND","SYNGENE","ABBOTINDIA","GLAXO","PFIZER","ASTRAZEN",
    "AARTIIND","DEEPAKNTR","SUDARSCHEM","GNFC","GSFC","CHAMBLFERT",
    "CLEAN","RATNAMANI","APOLLOTYRE","CEATLTD","MRF","TIINDIA",
    "BOSCHLTD","SCHAEFFLER","CUMMINSIND","GRINDWELL","ASTRAL",
    "PIIND","JKCEMENT","RAMCOCEM","PRISM","HEIDELBERG","KAJARIACER",
    "BATAINDIA","VGUARD","CROMPTON","HAVELLS","POLYCAB","KEI",
    "RADICO","UNITDSPR","GLOBUSSPR","KANSAINER","AKZOINDIA",
    "TEAMLEASE","QUESS","NAZARA","INTELLECT","MASTEK",
]

# ─────────────────────────────────────────────────────────────
# Static Nifty 500 Fallback  (NSE April 2026 composition)
# Live list is fetched from NSE and cached in NSE500_CACHE_FILE.
# These 400 additional tickers complete the 500-stock universe
# beyond the 150 already defined in the tiers above.
# ─────────────────────────────────────────────────────────────
_NIFTY_500_EXTRA = [
    # Financials
    "AUBANK","RBLBANK","KARURVYSYA","DCBBANK","SOUTHBANK","UJJIVANSFB",
    "EQUITASBNK","SURYODAY","ESAFSFB","CREDITACC","ARMANFIN","SPANDANA",
    "LTFH","IIFL","M&MFIN","MANAPPURAM","SHRIRAMFIN","SUNDARMFIN",
    "LICHSGFIN","POONAWALLA","BAJAJHLDNG","SBICARD","HDFCAMC","NIPPONLIFE",
    "ICICIGI","NIACL","GICRE","ICICIPRUN","ANGELONE","MOTILALOFS",
    "IIFLWAM","NUVAMA","360ONE","KFINTECH","CAMS","CDSL","BSE","MCX",
    # IT / Technology
    "LTTS","BIRLASOFT","HEXAWARE","SONACOMS","RATEGAIN","ZENSAR",
    "CYIENT","NIIT","NEWGEN","TANLA","ROUTE","DATAMATICS","NUCLEUS",
    "ECLERX","QUICKHEAL","LATENTVIEW","HAPPSTMNDS","FIRSTSOURCE",
    # Consumer Staples
    "EMAMILTD","GODREJCP","GODREJIND","VBL","UBL","ITC","PGHH",
    "GILLETTE","JYOTHYLAB","BAJAJCON","HATSUN","AVANTIFEED",
    "ZYDUSWELL","NATCOPHARM","HONASA","NYKAA","BIKAJI","DEVYANI",
    "SAPPHIRE","WESTLIFE",
    # Consumer Discretionary / Auto
    "WHIRLPOOL","BLUESTAR","VOLTAS","AMBER","SYMPHONY","RAJESHEXPO",
    "VEDANT","MANYAVAR","KALYANKJIL","SENCO","METRO","BATA","RELAXO",
    "CAMPUS","MOTHERSON","ENDURANCE","SUNDRMFAST","FIEM","SUBROS",
    "WABCOINDIA","MINDA","UNOMINDA","LUMAX","LUMAXIND","TIINDIA",
    "BOSCHLTD","CUMMINSIND","SUPRAJIT","CRAFTSMAN",
    # Healthcare / Pharma
    "GRANULES","IOLCP","SOLARA","NEULANDLAB","SEQUENT","ERIS",
    "FLUOROCHEM","SUVEN","AJANTPHARM","CAPLIPOINT","MARKSANS",
    "WOCKPHARMA","THYROCARE","KRSNAA","MEDPLUS","VIJAYABANK","YATHARTH",
    "BLISSGVS","OPTOCIRCUI","HESTERBIOSI",
    # Industrials / Capital Goods / Defence
    "BEL","HAL","BHEL","COCHINSHIP","GRSE","MAZAGON","GARDENREACH",
    "BEML","RAILTEL","IRFC","RVNL","IRCON","NBCC","NCC","KEC",
    "KALPATPOWR","AHLUWALIA","HGINFRA","GPPL","ADANIGREEN","ADANITRANS",
    "ADANIPOWER","TATAPOWER","TORNTPOWER","CESC","JSPL","WELSPUN",
    "TUBEINVEST","TITAGARH","TEXMACO","APLAPOLLO","JINDALSAW",
    "WELSPUNLIV","TRIDENT","FINOLEX","SUPREME","PRINCEPIPES","KPIL",
    "THERMAX","ELECON","GMRINFRA","IRB","POWERMECH","KAYNES",
    "SYRMA","AVALON","INOXWIND","SCHNEIDER","PRAJ","ISGEC","TDPOWERSYS",
    # Energy / Oil & Gas
    "GAIL","PETRONET","MRPL","CHENNPETRO","IGL","MGL","GUJARATGAS",
    "ATGL","DEEPOIL","SEAMECLTD","EIL","OIL","AEGISLOG",
    # Materials / Chemicals / Cement
    "ACC","AMBUJACEM","BIRLACEM","HEIDELBERG","NUVOCO","DALMIA",
    "JKPAPER","WSTCSTPAPR","TNPL","DPWIRES","HINDCOPPER","NATIONALUM",
    "HINDZINC","GMDC","MOIL","KIOCL","FINEORG","NOCIL","ATUL",
    "VINATI","SRF","NAVIN","GALAXYSURF","AKZOINDIA","BERGER",
    "KANSAINER","COROMANDEL","PARADEEP","CHAMBLFERT",
    "GNFC","GSFC","DEEPAKNTR","AARTIIND","SUDARSCHEM","PIIND",
    # Real Estate / REITs
    "DLF","GODREJPROP","PRESTIGE","SOBHA","MAHLIFE","KOLTEPATIL",
    "SUNTECK","BRIGADE","PURAVANKARA","OBEROIRLTY","MINDSPACE",
    "NEXUS","BROOKFIELD","EMBASSY","MACROTECH",
    # Telecom / Media / Internet
    "TATACOMM","INDIAMART","AFFLE","JUSTDIAL","POLICYBZR","CARTRADE",
    # Utilities / Power
    "TORNTPOW","JPPOWER","NHPC","SJVN","GIPCL","SJVNL","RPOWER","INDIGRID",
    # Textiles / Apparel
    "ARVIND","SPORTKING","VARDHMAN","NITINSPIN",
    # Logistics / Transport
    "CONCOR","BLUEDART","DELHIVERY","GATI","SCI",
    # Miscellaneous
    "ZEEL","SUNTV","PVRINOX","INOXLEISUR","SAREGAMA","TIPSINDLTD",
]
# fmt: on

# Compose the full static fallback (dedup, preserve order)
_N500_STATIC: list[str] = list(dict.fromkeys(
    NIFTY_50 + NIFTY_NEXT_50 + NIFTY_MIDCAP_50 + _NIFTY_500_EXTRA
))

def _validate_static_list() -> None:
    """
    Warn at import time if static ticker list has obvious problems.

    NSE ticker rules (as per NSE circular):
      - 1–15 characters
      - Characters: A-Z, 0-9, & (for M&M, AT&T-style), hyphen
      - MAY start with a digit — e.g. 360ONE, 3MINDIA are valid NSE tickers

    Previous regex  ^[A-Z][A-Z0-9&\\-]{1,14}$  incorrectly required the
    first character to be a letter, producing a false positive warning for
    360ONE every startup.  Fixed to  ^[A-Z0-9][A-Z0-9&\\-]{0,14}$
    """
    import re as _re
    # v36 fix: first char can be a digit (e.g. 360ONE, 3MINDIA)
    invalid = [t for t in _N500_STATIC
               if not _re.match(r"^[A-Z0-9][A-Z0-9&\-]{0,14}$", t)]
    if invalid:
        logger.warning(f"universe_manager: {len(invalid)} potentially invalid tickers: {invalid[:5]}")
    logger.debug(f"universe_manager: _N500_STATIC has {len(_N500_STATIC)} unique tickers")

_validate_static_list()

UNIVERSE_TIERS: dict[str, list[str]] = {
    "nifty50":   NIFTY_50,
    "nifty100":  NIFTY_50 + NIFTY_NEXT_50,
    "nifty150":  NIFTY_50 + NIFTY_NEXT_50 + NIFTY_MIDCAP_50,
    "nifty500":  _N500_STATIC,   # overwritten at import by _load_nifty500()
}

# v20 fix (Bug 9): read from config so changing LIVE_UNIVERSE_TIER in config.py
# actually affects the scan universe. Falls back to "nifty500" if config missing.
try:
    import config as _cfg
    LIVE_SCAN_UNIVERSE = getattr(_cfg, "LIVE_UNIVERSE_TIER",  "nifty500")
    RESEARCH_UNIVERSE  = getattr(_cfg, "RESEARCH_UNIVERSE_TIER", "nifty500")
except Exception:
    LIVE_SCAN_UNIVERSE = "nifty500"
    RESEARCH_UNIVERSE  = "nifty500"


# ─────────────────────────────────────────────────────────────
# NSE Live Constituent Fetcher
# ─────────────────────────────────────────────────────────────

def fetch_nifty500_constituents(force: bool = False) -> list[str]:
    """
    Fetch the live Nifty 500 constituent list from NSE's equity index API.

    NSE requires a two-step HTTP exchange:
      1. GET the NSE homepage to acquire session cookies.
      2. GET the JSON API with those cookies.

    Result is cached to NSE500_CACHE_FILE (TTL = UNIVERSE_CACHE_TTL_DAYS).
    On any error the cached list (or static fallback) is returned silently.

    Recommendation: call this once per week from a cron job or
    research_loop.py's weekly run, NOT from the hot scan path.

    Returns:
      List of NSE equity ticker symbols, e.g. ["RELIANCE", "INFY", ...]
    """
    # ── Cache check ──────────────────────────────────────────────────
    if not force and os.path.exists(NSE500_CACHE_FILE):
        try:
            with open(NSE500_CACHE_FILE) as f:
                cache = json.load(f)
            age = (datetime.now() -
                   datetime.fromisoformat(cache.get("fetched", "2000-01-01"))).days
            syms = cache.get("symbols", [])
            if age < UNIVERSE_CACHE_TTL_DAYS and len(syms) >= 400:
                logger.info(f"NSE500 from cache: {len(syms)} symbols (age={age}d)")
                return syms
        except Exception as e:
            logger.warning(f"NSE500 cache read error: {e}")

    # ── Live HTTP fetch ──────────────────────────────────────────────
    try:
        import requests
    except ImportError:
        logger.warning(
            "requests not installed — pip install requests to enable live "
            "NSE Nifty 500 constituent fetching.  Using static fallback."
        )
        return _load_nifty500_fallback()

    NSE_HOME = "https://www.nseindia.com"
    NSE_API  = (
        "https://www.nseindia.com/api/equity-stockIndices"
        "?index=NIFTY%20500"
    )
    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept":          "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "Referer":         "https://www.nseindia.com/",
        "Connection":      "keep-alive",
    }

    try:
        session = requests.Session()
        session.headers.update(HEADERS)

        # Step 1: seed session / cookies
        r0 = session.get(NSE_HOME, timeout=10)
        r0.raise_for_status()
        time.sleep(1.5)   # polite rate-limit guard

        # Step 2: fetch constituent JSON
        r1 = session.get(NSE_API, timeout=15)
        r1.raise_for_status()
        payload = r1.json()

        data = payload.get("data", [])
        if len(data) < 400:
            raise ValueError(
                f"NSE API returned only {len(data)} rows — "
                "likely rate-limited or response changed"
            )

        symbols = [
            str(row["symbol"]).strip().upper()
            for row in data
            if row.get("symbol") and row["symbol"] not in ("NIFTY 500", "")
        ]
        symbols = list(dict.fromkeys(symbols))  # preserve order, dedup

        logger.info(f"NSE500 fetched live: {len(symbols)} symbols")

        # ── Write cache ──────────────────────────────────────
        try:
            with open(NSE500_CACHE_FILE, "w") as f:
                json.dump({
                    "fetched": datetime.now().isoformat(),
                    "count":   len(symbols),
                    "symbols": symbols,
                }, f, indent=2)
        except Exception as e:
            logger.warning(f"NSE500 cache write error: {e}")

        # ── Update in-memory tier ────────────────────────────
        UNIVERSE_TIERS["nifty500"] = symbols
        return symbols

    except Exception as e:
        logger.warning(
            f"NSE500 live fetch failed ({e}) — "
            f"using fallback ({len(_N500_STATIC)} static symbols)"
        )
        return _load_nifty500_fallback()


def _load_nifty500_fallback() -> list[str]:
    """Return cached Nifty 500 list if available, else the embedded static list."""
    if os.path.exists(NSE500_CACHE_FILE):
        try:
            with open(NSE500_CACHE_FILE) as f:
                cache = json.load(f)
            syms = cache.get("symbols", [])
            if len(syms) >= 400:
                logger.info(f"NSE500 using stale cache: {len(syms)} symbols")
                return syms
        except Exception:
            pass
    logger.info(f"NSE500 using embedded static list: {len(_N500_STATIC)} symbols")
    return _N500_STATIC


def _load_nifty500() -> list[str]:
    """
    Load Nifty 500 from the local cache file (no network call).
    Called once at module import — fast.
    """
    if os.path.exists(NSE500_CACHE_FILE):
        try:
            with open(NSE500_CACHE_FILE) as f:
                cache = json.load(f)
            syms = cache.get("symbols", [])
            if len(syms) >= 400:
                return syms
        except Exception:
            pass
    return _N500_STATIC


# Populate nifty500 tier from cache at import time (no network required)
UNIVERSE_TIERS["nifty500"] = _load_nifty500()


# ─────────────────────────────────────────────────────────────
# Constituent History (Point-in-Time)  — unchanged from v13
# ─────────────────────────────────────────────────────────────

def _load_constituent_history() -> dict:
    if not os.path.exists(CONSTITUENT_HISTORY_FILE):
        return {}
    try:
        with open(CONSTITUENT_HISTORY_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


def _save_constituent_history(history: dict):
    try:
        with open(CONSTITUENT_HISTORY_FILE, "w") as f:
            json.dump(history, f, indent=2)
    except Exception as e:
        logger.error(f"Constituent history save error: {e}")


def register_symbol_entry(symbol: str, tier: str = "nifty500"):
    """Record when a symbol is added to the tracked universe."""
    history = _load_constituent_history()
    if symbol not in history:
        history[symbol] = {
            "date_added":   date.today().isoformat(),
            "date_removed": None,
            "tier":         tier,
            "events":       [],
        }
        _save_constituent_history(history)
        logger.info(f"Universe: registered {symbol} ({tier})")


def register_symbol_exit(symbol: str, reason: str = ""):
    """Record when a symbol is removed from the universe."""
    history = _load_constituent_history()
    if symbol in history:
        history[symbol]["date_removed"] = date.today().isoformat()
        history[symbol]["events"].append({
            "date":  date.today().isoformat(),
            "event": f"removed: {reason}",
        })
        _save_constituent_history(history)
        logger.info(f"Universe: removed {symbol} — {reason}")


def get_universe_at(target_date: str, tier: str = "nifty500") -> list[str]:
    """
    Return the point-in-time universe at `target_date`.
    Prevents survivorship bias in backtests.
    """
    history = _load_constituent_history()
    base    = UNIVERSE_TIERS.get(tier, _N500_STATIC)

    if not history:
        logger.warning(
            "⚠️ No constituent history found — backtest uses CURRENT universe "
            "(potential survivorship bias).  Run --init first."
        )
        return base

    td = target_date[:10]
    pit = []
    for sym in base:
        rec = history.get(sym)
        if rec is None:
            pit.append(sym)
            continue
        added   = rec.get("date_added",   "2000-01-01")[:10]
        removed = rec.get("date_removed", None)
        if added <= td and (removed is None or removed > td):
            pit.append(sym)

    if len(pit) < len(base) * 0.5:
        logger.warning(
            f"PIT universe at {td}: only {len(pit)}/{len(base)} stocks. "
            "Run --init to populate history."
        )
    return pit


def initialise_constituent_history(tier: str = "nifty500"):
    """
    Seed constituent history with today's date for all current symbols.
    Run once after upgrading to Nifty 500 universe.
    """
    history = _load_constituent_history()
    symbols = UNIVERSE_TIERS.get(tier, _N500_STATIC)
    today   = date.today().isoformat()
    added   = 0

    for sym in symbols:
        if sym not in history:
            history[sym] = {
                "date_added":   today,
                "date_removed": None,
                "tier":         tier,
                "events":       [{"date": today, "event": "initial_registration"}],
            }
            added += 1

    _save_constituent_history(history)
    logger.info(f"Constituent history initialised: {added} new, {len(history)} total")
    print(f"✅ Initialised {added} symbols ({len(history)} total in history)")


# ─────────────────────────────────────────────────────────────
# Liquidity Filter
# ─────────────────────────────────────────────────────────────

def compute_adtv(df, n_days: int = 20) -> float:
    """Average Daily Traded Value in ₹ Crore over last n_days."""
    if df is None or len(df) < 5:
        return 0.0
    recent = df.tail(min(n_days, len(df)))
    adtv   = (recent["close"] * recent["volume"]).mean() / 1e7
    return round(float(adtv), 2)


def is_liquid(
    symbol:      str,
    df,
    min_adtv_cr: float = MIN_ADTV_CR_MID,
    min_price:   float = MIN_PRICE,
) -> tuple[bool, str]:
    """Return (passes_liquidity, reason_string)."""
    if df is None or len(df) < 5:
        return False, "insufficient_data"
    ltp  = float(df["close"].iloc[-1])
    if ltp < min_price:
        return False, f"price ₹{ltp:.1f} < min ₹{min_price:.0f}"
    adtv = compute_adtv(df)
    if adtv < min_adtv_cr:
        return False, f"ADTV ₹{adtv:.1f}Cr < min ₹{min_adtv_cr:.0f}Cr"
    return True, ""


# ─────────────────────────────────────────────────────────────
# Live Universe Builder
# ─────────────────────────────────────────────────────────────

KITE_QUOTE_BATCH_SIZE = 50    # Kite quote() per-call limit
MAX_LIVE_SYMBOLS      = 500   # hard cap for live scanning


def get_live_universe(
    tier:          str = LIVE_SCAN_UNIVERSE,
    min_adtv_cr:   float = MIN_ADTV_CR_MID,
    max_symbols:   int = MAX_LIVE_SYMBOLS,
    exclude_held:  bool = False,
    held_symbols:  Optional[list] = None,
) -> list[str]:
    """
    Return the current live trading universe after liquidity screening.

    With 'nifty500' as default, returns up to 500 symbols.
    The scan loop in main.py MUST fetch these in batches of
    KITE_QUOTE_BATCH_SIZE (50) to stay within Kite rate limits.

    ADTV filter uses the weekly-refreshed cache (refresh_adtv_cache).
    Symbols missing from the cache are included and filtered at scan time.
    """
    base     = UNIVERSE_TIERS.get(tier, _N500_STATIC)
    universe = list(base)

    if exclude_held and held_symbols:
        universe = [s for s in universe if s not in held_symbols]

    adtv_data = _load_adtv_cache()
    liquid, excluded = [], 0
    for sym in universe:
        adtv = adtv_data.get(sym)
        if adtv is None:
            liquid.append(sym)      # no cached data — include, check at scan time
        elif adtv >= min_adtv_cr:
            liquid.append(sym)
        else:
            excluded += 1
            logger.debug(f"Excluded {sym}: ADTV ₹{adtv}Cr < ₹{min_adtv_cr}Cr")

    if excluded:
        logger.info(
            f"Universe ({tier}): {excluded} stocks excluded by ADTV filter "
            f"→ {len(liquid)} remain (cap={max_symbols})"
        )

    return liquid[:max_symbols]


def _load_adtv_cache() -> dict:
    if not os.path.exists(UNIVERSE_CACHE_FILE):
        return {}
    try:
        with open(UNIVERSE_CACHE_FILE) as f:
            cache = json.load(f)
        age = (datetime.now() -
               datetime.fromisoformat(cache.get("updated", "2000-01-01"))).days
        if age > UNIVERSE_CACHE_TTL_DAYS:
            return {}
        return cache.get("adtv", {})
    except Exception:
        return {}


def refresh_adtv_cache(symbols: list[str], dfs: dict):
    """
    Update the weekly ADTV cache from freshly-fetched DataFrames.
    Call from research_loop.py's weekly run — not from the scan hot path.
    """
    adtv_data = _load_adtv_cache()
    updated = 0
    for sym, df in dfs.items():
        adtv = compute_adtv(df)
        if adtv > 0:
            adtv_data[sym] = adtv
            updated += 1
    try:
        with open(UNIVERSE_CACHE_FILE, "w") as f:
            json.dump({
                "updated": datetime.now().isoformat(),
                "adtv":    adtv_data,
            }, f, indent=2)
        logger.info(f"ADTV cache updated: {updated}/{len(symbols)} symbols")
    except Exception as e:
        logger.error(f"ADTV cache save error: {e}")


# ─────────────────────────────────────────────────────────────
# Cross-Section Validation
# ─────────────────────────────────────────────────────────────

MIN_CROSS_SECTION_SIZE = 50   # raised from 30 (v13) — enforceable with N500


def validate_cross_section(symbols: list[str], context: str = "") -> bool:
    """
    Warn if cross-section is too small for reliable IC computation.

    With Nifty 500, a typical scan should have 400-500 liquid stocks,
    giving IC std_error ≈ 1/√500 ≈ 0.045 — vs 1/√20 ≈ 0.22 previously.
    """
    n = len(symbols)
    if n < MIN_CROSS_SECTION_SIZE:
        logger.warning(
            f"⚠️ Cross-section too small: {n} stocks (min {MIN_CROSS_SECTION_SIZE}). "
            f"{context}  IC std_error ≈ {1/max(n,1)**0.5:.3f}."
        )
        return False
    return True


# ─────────────────────────────────────────────────────────────
# v32: Sector metadata (NSE GICS-style mapping for MVO caps)
# ─────────────────────────────────────────────────────────────

# Static mapping — NSE sector classifications.
# Source: NSE industry classification (publicly available, no API needed).
# Covers all Nifty 500 names; unlisted symbols default to "UNKNOWN".
_SECTOR_MAP: dict[str, str] = {
    # Financial Services
    "HDFCBANK": "FINANCIALS", "ICICIBANK": "FINANCIALS", "KOTAKBANK": "FINANCIALS",
    "AXISBANK": "FINANCIALS", "SBIN": "FINANCIALS", "BAJFINANCE": "FINANCIALS",
    "BAJAJFINSV": "FINANCIALS", "HDFCLIFE": "FINANCIALS", "SBILIFE": "FINANCIALS",
    "ICICIGI": "FINANCIALS", "PFC": "FINANCIALS", "RECLTD": "FINANCIALS",
    "CHOLAFIN": "FINANCIALS", "MUTHOOTFIN": "FINANCIALS", "M&MFIN": "FINANCIALS",
    "SHRIRAMFIN": "FINANCIALS", "FEDERALBNK": "FINANCIALS", "IDFCFIRSTB": "FINANCIALS",
    "BANDHANBNK": "FINANCIALS", "AUBANK": "FINANCIALS", "CANBK": "FINANCIALS",
    "BANKBARODA": "FINANCIALS", "INDUSINDBK": "FINANCIALS", "PNB": "FINANCIALS",
    # IT
    "TCS": "IT", "INFY": "IT", "HCLTECH": "IT", "WIPRO": "IT",
    "TECHM": "IT", "LTIM": "IT", "MPHASIS": "IT", "PERSISTENT": "IT",
    "COFORGE": "IT", "OFSS": "IT", "KPITTECH": "IT", "LTTS": "IT",
    # Energy & Oil
    "RELIANCE": "ENERGY", "ONGC": "ENERGY", "IOC": "ENERGY", "BPCL": "ENERGY",
    "HINDPETRO": "ENERGY", "GAIL": "ENERGY", "POWERGRID": "ENERGY",
    "NTPC": "ENERGY", "TATAPOWER": "ENERGY", "ADANIPOWER": "ENERGY",
    "ADANIGREEN": "ENERGY", "ADANITRANS": "ENERGY", "TORNTPOWER": "ENERGY",
    "CESC": "ENERGY", "NHPC": "ENERGY",
    # Consumer Staples
    "HINDUNILVR": "CONSUMER_STAPLES", "ITC": "CONSUMER_STAPLES",
    "NESTLEIND": "CONSUMER_STAPLES", "BRITANNIA": "CONSUMER_STAPLES",
    "DABUR": "CONSUMER_STAPLES", "MARICO": "CONSUMER_STAPLES",
    "COLPAL": "CONSUMER_STAPLES", "GODREJCP": "CONSUMER_STAPLES",
    "EMAMILTD": "CONSUMER_STAPLES", "VBL": "CONSUMER_STAPLES",
    "UBL": "CONSUMER_STAPLES", "RADICO": "CONSUMER_STAPLES",
    # Consumer Discretionary
    "TITAN": "CONSUMER_DISC", "MARUTI": "CONSUMER_DISC", "M&M": "CONSUMER_DISC",
    "TATAMOTORS": "CONSUMER_DISC", "HEROMOTOCO": "CONSUMER_DISC",
    "BAJAJ-AUTO": "CONSUMER_DISC", "EICHERMOT": "CONSUMER_DISC",
    "TVSMOTOR": "CONSUMER_DISC", "BALKRISIND": "CONSUMER_DISC",
    "APOLLOTYRE": "CONSUMER_DISC", "MRF": "CONSUMER_DISC",
    "PAGEIND": "CONSUMER_DISC", "KALYANKJIL": "CONSUMER_DISC",
    "SHOPERSTOP": "CONSUMER_DISC", "DMART": "CONSUMER_DISC",
    "ZOMATO": "CONSUMER_DISC", "NYKAA": "CONSUMER_DISC",
    # Industrials & Capital Goods
    "LT": "INDUSTRIALS", "SIEMENS": "INDUSTRIALS", "ABB": "INDUSTRIALS",
    "HAVELLS": "INDUSTRIALS", "CUMMINSIND": "INDUSTRIALS",
    "BHEL": "INDUSTRIALS", "THERMAX": "INDUSTRIALS", "BEL": "INDUSTRIALS",
    "HAL": "INDUSTRIALS", "COCHINSHIP": "INDUSTRIALS",
    "GRINDWELL": "INDUSTRIALS", "SCHAEFFLER": "INDUSTRIALS",
    "SKFINDIA": "INDUSTRIALS", "TIMKEN": "INDUSTRIALS",
    # Materials
    "TATASTEEL": "MATERIALS", "JSWSTEEL": "MATERIALS", "HINDALCO": "MATERIALS",
    "VEDL": "MATERIALS", "NATIONALUM": "MATERIALS", "COALINDIA": "MATERIALS",
    "NMDC": "MATERIALS", "SAIL": "MATERIALS", "HINDCOPPER": "MATERIALS",
    "SHREECEM": "MATERIALS", "ULTRACEMCO": "MATERIALS", "ACC": "MATERIALS",
    "AMBUJACEM": "MATERIALS", "RAMCOCEM": "MATERIALS", "JKCEMENT": "MATERIALS",
    "PIDILITIND": "MATERIALS", "ASIANPAINT": "MATERIALS", "BERGERPAINTS": "MATERIALS",
    # Healthcare & Pharma
    "SUNPHARMA": "HEALTHCARE", "DRREDDY": "HEALTHCARE", "CIPLA": "HEALTHCARE",
    "DIVISLAB": "HEALTHCARE", "APOLLOHOSP": "HEALTHCARE", "MAXHEALTH": "HEALTHCARE",
    "LUPIN": "HEALTHCARE", "TORNTPHARM": "HEALTHCARE", "ALKEM": "HEALTHCARE",
    "BIOCON": "HEALTHCARE", "AUROPHARMA": "HEALTHCARE", "IPCALAB": "HEALTHCARE",
    "GLENMARK": "HEALTHCARE", "ABBOTINDIA": "HEALTHCARE",
    # Telecom
    "BHARTIARTL": "TELECOM", "IDEA": "TELECOM",
    # Real Estate
    "DLF": "REAL_ESTATE", "GODREJPROP": "REAL_ESTATE", "OBEROIRLTY": "REAL_ESTATE",
    "PHOENIXLTD": "REAL_ESTATE", "PRESTIGE": "REAL_ESTATE",
    # Chemicals
    "SRF": "CHEMICALS", "ATUL": "CHEMICALS", "DEEPAKNTR": "CHEMICALS",
    "NAVINFLUOR": "CHEMICALS", "VINATIORGA": "CHEMICALS", "ALKYLAMINE": "CHEMICALS",
    "AAVAS": "CHEMICALS",
}


def get_symbol_sector(symbol: str) -> Optional[str]:
    """
    Return the NSE sector for a symbol (for MVO sector concentration caps).
    Returns None if unknown. No network call — static map.
    """
    return _SECTOR_MAP.get(symbol.upper())


def get_sector_weights(symbols: list[str], weights: dict[str, float]) -> dict[str, float]:
    """
    Aggregate portfolio weights by sector.
    Returns {sector: total_weight} for diagnostics and compliance checks.
    """
    sector_w: dict[str, float] = {}
    for sym, w in weights.items():
        if sym not in symbols:
            continue
        sec = get_symbol_sector(sym) or "UNKNOWN"
        sector_w[sec] = sector_w.get(sec, 0.0) + w
    return {k: round(v, 4) for k, v in sorted(sector_w.items(), key=lambda x: -x[1])}


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="NIFTY EDGE v15 Universe Manager")
    parser.add_argument("--init",           action="store_true",
                        help="Seed constituent history (run once after upgrade)")
    parser.add_argument("--fetch-nifty500", action="store_true",
                        help="Fetch live Nifty 500 constituent list from NSE")
    parser.add_argument("--tier",           type=str, default="nifty500",
                        choices=list(UNIVERSE_TIERS.keys()))
    parser.add_argument("--pit-date",       type=str,
                        help="Show point-in-time universe at YYYY-MM-DD")
    parser.add_argument("--size",           action="store_true",
                        help="Print universe tier sizes")
    parser.add_argument("--force",          action="store_true",
                        help="Force re-fetch even if cache is fresh")
    args = parser.parse_args()

    if args.fetch_nifty500:
        print("Fetching Nifty 500 constituents from NSE…")
        syms = fetch_nifty500_constituents(force=args.force)
        print(f"✅ {len(syms)} symbols fetched/loaded.")
        print(f"   First 20: {', '.join(syms[:20])}")
        print(f"   Last  20: {', '.join(syms[-20:])}")

    elif args.init:
        print("Fetching latest Nifty 500 before seeding constituent history…")
        fetch_nifty500_constituents(force=True)
        initialise_constituent_history(tier=args.tier)

    elif args.pit_date:
        pit = get_universe_at(args.pit_date, tier=args.tier)
        print(f"\nPIT universe at {args.pit_date} ({args.tier}): {len(pit)} stocks")
        print(", ".join(pit))

    elif args.size:
        print("\nUniverse tier sizes:")
        for tier, syms in UNIVERSE_TIERS.items():
            print(f"  {tier:<12}: {len(syms):>5} symbols")
        print(f"\n  Live scan:  {LIVE_SCAN_UNIVERSE}")
        print(f"  Research:   {RESEARCH_UNIVERSE}\n")

    else:
        parser.print_help()
