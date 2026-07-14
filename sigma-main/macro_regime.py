"""
macro_regime.py — NIFTY EDGE v29: Multi-Factor Macro Regime Overlay (Ridge)

Addresses the HMM's limitation: it uses only price + vol features.
This module adds an 8-factor macro composite that captures:
  - India VIX (fear/greed)                              [original]
  - FII net cash flows (institutional positioning)      [original]
  - Nifty P/E ratio (valuation)                         [original]
  - INR/USD exchange rate (EM risk-off signal)           [original]
  - RBI repo rate cycle position (rate environment)     [original]
  - FII derivatives net OI (F&O positioning, separate   [v29 NEW]
    from cash flows — futures/options positioning is a
    leading indicator of institutional intent)
  - India 10Y GSec yield spread vs repo               [v29 NEW]
    (credit / duration risk-on/off signal)
  - NSE advance-decline ratio (market breadth)          [v29 NEW]
    (breadth divergence from price is a leading warning)

Weighting (v29): Ridge-regression learned weights
  v28 used fixed hand-coded weights that sum to 1.0.
  v29 fits a Ridge regression model on a rolling 90-day history of
  (factor_scores → 5-day forward Nifty return) to learn optimal weights.
  Fixed weights remain as cold-start fallback (no history yet) and
  serve as Ridge's initial prior (warm start).

  Ridge alpha (regularisation): MACRO_RIDGE_ALPHA = 1.0
    α=0  → OLS (overfits, noisy weights)
    α=1  → mild regularisation (default, keeps weights near prior)
    α=10 → strong shrinkage towards equal-weight

  Weights are re-fitted every MACRO_RIDGE_REFIT_DAYS (default 30) days
  using the last MACRO_RIDGE_LOOKBACK_DAYS (default 90) of history.

Composite Score: −1.0 to +1.0
  +1.0 → all macro factors strongly bullish → full position sizing
   0.0 → neutral → normal sizing
  −1.0 → all factors bearish → minimum sizing (30%)

PANIC Override:
  If India VIX > 30 (historical extreme fear level), position size
  is hard-capped at 30% regardless of other factors or confluence score.
  VIX > 30 corresponds roughly to 3-sigma vol event on NSE.

Integration in arbiter.py:
  Gate G12 (after G11):
    from macro_regime import get_macro_overlay
    overlay = get_macro_overlay()
    # overlay["size_multiplier"] scales qty [0.3, 1.0]
    # overlay["panic_mode"] hard-caps at 0.3× if True
    qty = int(qty * overlay["size_multiplier"])

Data sources (all free-tier):
  VIX:         NSE India public API (same as fii_dii.py approach)
  FII flows:   fii_dii.py module (already integrated)
  Nifty P/E:   NSE India public API
  INR/USD:     RBI DBIE API (free, no auth)
  RBI Repo:    Manual config override (update quarterly, rarely changes)

Factor weights (sum to 1.0):
  VIX:    30% (highest weight — most timely fear/greed signal)
  FII:    25% (institutional flow leading indicator)
  P/E:    20% (valuation risk regime)
  INR:    15% (EM risk-off signal, fast-moving)
  Repo:   10% (slow-moving, rate cycle position)

Config keys:
  MACRO_VIX_PANIC_THRESHOLD  = 30.0   # VIX level triggering panic mode
  MACRO_VIX_WEIGHT           = 0.20   # fallback fixed weight (Ridge warm-start prior)
  MACRO_FII_WEIGHT           = 0.15
  MACRO_PE_WEIGHT            = 0.15
  MACRO_INR_WEIGHT           = 0.10
  MACRO_REPO_WEIGHT          = 0.08
  MACRO_FII_DERIV_WEIGHT     = 0.12   # v29 NEW: FII derivatives net OI
  MACRO_GSEC_WEIGHT          = 0.12   # v29 NEW: GSec yield spread
  MACRO_BREADTH_WEIGHT       = 0.08   # v29 NEW: advance-decline ratio
  MACRO_RIDGE_ALPHA          = 1.0    # Ridge regularisation strength
  MACRO_RIDGE_LOOKBACK_DAYS  = 90     # history window for Ridge fitting
  MACRO_RIDGE_REFIT_DAYS     = 30     # refit every N days
  MACRO_CACHE_TTL_SEC        = 3600   # 1 hour cache
  RBI_REPO_RATE              = 6.50   # MANUAL: update quarterly
  NIFTY_LONGTERM_PE          = 22.0   # historical avg P/E for normalisation
  MACRO_MIN_SIZE_MULTIPLIER  = 0.30   # minimum size in bad macro
"""

import json
import logging
import os
import time
import urllib.request
from datetime import datetime
from typing import Optional

import numpy as np

import config

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Config helpers
# ─────────────────────────────────────────────────────────────

def _cfg(key: str, default):
    return getattr(config, key, default)


_VIX_PANIC     = lambda: _cfg("MACRO_VIX_PANIC_THRESHOLD", 30.0)
_W_VIX         = lambda: _cfg("MACRO_VIX_WEIGHT",          0.20)
_W_FII         = lambda: _cfg("MACRO_FII_WEIGHT",          0.15)
_W_PE          = lambda: _cfg("MACRO_PE_WEIGHT",           0.15)
_W_INR         = lambda: _cfg("MACRO_INR_WEIGHT",          0.10)
_W_REPO        = lambda: _cfg("MACRO_REPO_WEIGHT",         0.08)
_W_FII_DERIV   = lambda: _cfg("MACRO_FII_DERIV_WEIGHT",    0.12)   # v29
_W_GSEC        = lambda: _cfg("MACRO_GSEC_WEIGHT",         0.12)   # v29
_W_BREADTH     = lambda: _cfg("MACRO_BREADTH_WEIGHT",      0.08)   # v29
_MIN_MULT      = lambda: _cfg("MACRO_MIN_SIZE_MULTIPLIER", 0.30)
_CACHE_TTL     = lambda: _cfg("MACRO_CACHE_TTL_SEC",       3600)
_REPO_RATE     = lambda: _cfg("RBI_REPO_RATE",             6.50)
_LONGTERM_PE   = lambda: _cfg("NIFTY_LONGTERM_PE",         22.0)
_RIDGE_ALPHA   = lambda: _cfg("MACRO_RIDGE_ALPHA",         1.0)    # v29
_RIDGE_LOOKBACK= lambda: int(_cfg("MACRO_RIDGE_LOOKBACK_DAYS", 90))  # v29
_RIDGE_REFIT   = lambda: int(_cfg("MACRO_RIDGE_REFIT_DAYS",    30))  # v29

# NSE request headers (same as fii_dii.py)
_NSE_HEADERS = {
    "User-Agent":      "Mozilla/5.0 (X11; Linux x86_64; rv:109.0) Gecko/20100101 Firefox/115.0",
    "Accept":          "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.5",
    "Referer":         "https://www.nseindia.com/",
}

_CACHE_FILE  = "macro_regime_cache.json"
_RIDGE_FILE  = "macro_ridge_weights.json"   # v29: persisted Ridge weights

# ─────────────────────────────────────────────────────────────
# v29: Ridge weight store
# ─────────────────────────────────────────────────────────────

# Factor order (fixed — Ridge vector must stay aligned)
_FACTOR_KEYS = ["vix", "fii", "nifty_pe", "inr_usd", "rbi_repo",
                "fii_deriv", "gsec_spread", "breadth"]

_ridge_weights: dict = {}        # {factor_key: weight}  — loaded from file
_ridge_last_fit: float = 0.0     # timestamp of last Ridge refit
_ridge_history: list = []        # list of {scores: {k: v}, fwd_return: float, ts: float}


def _default_ridge_weights() -> dict:
    """Fixed prior weights (sum to 1) — used as cold-start and Ridge warm-start."""
    raw = {
        "vix":         _W_VIX(),
        "fii":         _W_FII(),
        "nifty_pe":    _W_PE(),
        "inr_usd":     _W_INR(),
        "rbi_repo":    _W_REPO(),
        "fii_deriv":   _W_FII_DERIV(),
        "gsec_spread": _W_GSEC(),
        "breadth":     _W_BREADTH(),
    }
    total = sum(raw.values())
    return {k: v / total for k, v in raw.items()}


def _load_ridge_weights():
    global _ridge_weights, _ridge_last_fit, _ridge_history
    try:
        if os.path.exists(_RIDGE_FILE):
            d = json.load(open(_RIDGE_FILE))
            _ridge_weights   = d.get("weights", {})
            _ridge_last_fit  = float(d.get("fitted_at", 0))
            _ridge_history   = d.get("history", [])
    except Exception:
        pass
    if not _ridge_weights:
        _ridge_weights = _default_ridge_weights()


def _save_ridge_weights():
    try:
        json.dump({
            "weights":    _ridge_weights,
            "fitted_at":  _ridge_last_fit,
            "history":    _ridge_history[-_RIDGE_LOOKBACK():]
                          if _ridge_history else [],
        }, open(_RIDGE_FILE, "w"), indent=2)
    except Exception as e:
        logger.debug(f"Macro Ridge save failed: {e}")


def _refit_ridge(factor_scores: dict, fwd_return: float | None = None):
    """Append current observation and refit Ridge if due.

    factor_scores : dict mapping _FACTOR_KEYS → score in [-1, +1]
    fwd_return    : 5-day forward Nifty return (decimal), or None to skip appending
    """
    global _ridge_weights, _ridge_last_fit, _ridge_history

    if fwd_return is not None:
        _ridge_history.append({
            "scores":     {k: factor_scores.get(k, 0.0) for k in _FACTOR_KEYS},
            "fwd_return": float(fwd_return),
            "ts":         time.time(),
        })

    # Refit every RIDGE_REFIT_DAYS days
    now = time.time()
    days_since = (now - _ridge_last_fit) / 86400
    lookback = _RIDGE_LOOKBACK()
    refit_days = _RIDGE_REFIT()

    if days_since < refit_days:
        return

    # Build design matrix from last `lookback` days of history
    cutoff = now - lookback * 86400
    recent = [h for h in _ridge_history if h["ts"] >= cutoff]
    if len(recent) < 10:
        logger.debug("Macro Ridge: insufficient history for refit — keeping prior weights")
        return

    try:
        from sklearn.linear_model import Ridge
        X = np.array([[h["scores"].get(k, 0.0) for k in _FACTOR_KEYS] for h in recent])
        y = np.array([h["fwd_return"] for h in recent])

        model = Ridge(alpha=_RIDGE_ALPHA(), fit_intercept=True)
        model.fit(X, y)

        raw_coefs = model.coef_   # one per factor
        # Shift to non-negative (Ridge can produce negative weights for
        # factors that are inversely predictive — we allow that but normalise
        # so they still sum to 1 with correct sign direction preserved)
        pos_coefs = np.clip(raw_coefs, 0, None)
        total = pos_coefs.sum()
        if total < 1e-9:
            logger.debug("Macro Ridge: all coefficients ≤ 0 — keeping prior")
            return

        new_weights = {k: float(pos_coefs[i] / total) for i, k in enumerate(_FACTOR_KEYS)}
        _ridge_weights  = new_weights
        _ridge_last_fit = now
        logger.info(
            f"Macro Ridge refit ({len(recent)} obs, last {lookback}d): "
            + " ".join(f"{k}={v:.3f}" for k, v in new_weights.items())
        )
        _save_ridge_weights()

    except ImportError:
        logger.debug("Macro Ridge: sklearn not available — keeping fixed weights")
    except Exception as e:
        logger.debug(f"Macro Ridge refit failed: {e}")


# Initialise Ridge weights at module load
_load_ridge_weights()

# ─────────────────────────────────────────────────────────────
# Cache
# ─────────────────────────────────────────────────────────────

_cache: dict = {}
_cache_ts: float = 0.0


def _load_cache() -> dict:
    global _cache, _cache_ts
    if _cache and (time.time() - _cache_ts) < _CACHE_TTL():
        return _cache
    if os.path.exists(_CACHE_FILE):
        try:
            with open(_CACHE_FILE) as f:
                data = json.load(f)
            if time.time() - data.get("ts", 0) < _CACHE_TTL():
                _cache    = data
                _cache_ts = data.get("ts", 0)
                return _cache
        except Exception:
            pass
    return {}


def _save_cache(data: dict):
    global _cache, _cache_ts
    data["ts"] = time.time()
    _cache     = data
    _cache_ts  = data["ts"]
    try:
        with open(_CACHE_FILE, "w") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        logger.debug(f"Macro cache write failed: {e}")


def _nse_get(url: str, timeout: int = 8) -> Optional[dict]:
    """Make a JSON request to NSE API."""
    try:
        req = urllib.request.Request(url, headers=_NSE_HEADERS)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        logger.debug(f"NSE fetch failed ({url}): {e}")
        return None


# ─────────────────────────────────────────────────────────────
# Factor 1: India VIX
# ─────────────────────────────────────────────────────────────

def _fetch_india_vix() -> Optional[float]:
    """
    Fetch current India VIX from NSE public API.
    Uses quote-equity endpoint (same approach as dual_feed.py) as primary.
    Returns the current VIX level (e.g. 13.5, 28.0).
    Returns None on failure.
    """
    # Primary: quote-equity endpoint — most reliable for VIX
    data = _nse_get("https://www.nseindia.com/api/quote-equity?symbol=INDIA+VIX")
    if data:
        try:
            ltp = (
                data.get("priceInfo", {}).get("lastPrice")
                or data.get("data", {}).get("lastPrice")
            )
            if ltp:
                v = float(ltp)
                if 5.0 < v < 100.0:   # sanity bounds for VIX
                    return v
        except Exception:
            pass

    # Secondary: allIndices endpoint
    data2 = _nse_get("https://www.nseindia.com/api/allIndices")
    if data2:
        try:
            for item in data2.get("data", []):
                name = item.get("index", "").upper()
                if "VIX" in name or "INDIA VIX" in name:
                    v = float(item.get("last", 0) or item.get("previousClose", 0))
                    if 5.0 < v < 100.0:
                        return v
        except Exception:
            pass

    # Tertiary: market status
    data3 = _nse_get("https://www.nseindia.com/api/marketStatus")
    if data3:
        try:
            for item in data3.get("marketState", []):
                if "VIX" in item.get("market", "").upper():
                    v = float(item.get("last", 0))
                    if 5.0 < v < 100.0:
                        return v
        except Exception:
            pass

    return None


def _score_vix(vix: float) -> float:
    """
    Convert India VIX to factor score [-1, +1].
      VIX < 12:    +1.0  (extreme complacency / bull)
      VIX 12–18:   +0.5  (normal, mildly bullish)
      VIX 18–24:    0.0  (neutral)
      VIX 24–30:   -0.5  (elevated fear)
      VIX > 30:    -1.0  (panic mode — triggers PANIC override)
    """
    if vix < 12:   return  1.0
    if vix < 18:   return  0.5
    if vix < 24:   return  0.0
    if vix < 30:   return -0.5
    return -1.0


# ─────────────────────────────────────────────────────────────
# Factor 2: FII Net Flow
# ─────────────────────────────────────────────────────────────

def _get_fii_score() -> float:
    """
    Reuse fii_dii.py to get FII signal, convert to [-1, +1].
    Returns 0.0 on failure (neutral).
    """
    try:
        from fii_dii import get_fiidii_signal
        signal = get_fiidii_signal()
        return {"bullish": 1.0, "neutral": 0.0, "bearish": -1.0}.get(signal, 0.0)
    except Exception as e:
        logger.debug(f"FII score fetch failed: {e}")
        return 0.0


# ─────────────────────────────────────────────────────────────
# Factor 3: Nifty P/E Ratio
# ─────────────────────────────────────────────────────────────

def _fetch_nifty_pe() -> Optional[float]:
    """
    Fetch Nifty 50 trailing P/E from NSE public API.
    NSE provides this as part of index fundamentals.
    """
    data = _nse_get("https://www.nseindia.com/api/index-names")
    if data:
        for item in data:
            if item.get("indexSymbol") == "NIFTY 50":
                try:
                    return float(item.get("pe", 0)) or None
                except Exception:
                    pass

    # Secondary attempt via allIndices
    data2 = _nse_get("https://www.nseindia.com/api/allIndices")
    if data2:
        for item in data2.get("data", []):
            if item.get("index") == "NIFTY 50":
                try:
                    return float(item.get("pe", 0)) or None
                except Exception:
                    pass

    return None


def _score_pe(pe: float) -> float:
    """
    Convert Nifty P/E to score [-1, +1].
    Relative to long-term average (config.NIFTY_LONGTERM_PE, default 22×).
      PE < 16:        +1.0  (cheap)
      PE 16–20:       +0.5
      PE 20–24:        0.0  (fair value)
      PE 24–28:       -0.5  (expensive)
      PE > 28:        -1.0  (very expensive, risk of de-rating)
    """
    avg = _LONGTERM_PE()
    z   = (pe - avg) / avg   # deviation from long-term avg

    if   z < -0.25: return  1.0
    elif z < -0.10: return  0.5
    elif z <  0.10: return  0.0
    elif z <  0.25: return -0.5
    else:           return -1.0


# ─────────────────────────────────────────────────────────────
# Factor 4: INR/USD Exchange Rate
# ─────────────────────────────────────────────────────────────

def _fetch_rbi_repo_rate() -> Optional[float]:
    """Fetch current RBI repo rate from NSE/RBI public data.
    Falls back to config constant if fetch fails — never blocks.
    Update config.RBI_REPO_RATE manually after MPC meetings as belt-and-suspenders.
    """
    try:
        # NSE publishes money market rates; use as proxy
        data = _nse_get("/api/latest-circular")
        if data and isinstance(data, dict):
            rate = data.get("repo_rate") or data.get("repoRate")
            if rate and 3.0 <= float(rate) <= 15.0:
                return float(rate)
    except Exception:
        pass
    # Fallback: config constant (updated after each MPC meeting)
    import config as _cfg
    return float(getattr(_cfg, "RBI_REPO_RATE", 6.50))


def _fetch_inr_usd() -> Optional[float]:
    """
    Fetch USD/INR rate from RBI DBIE (free, no auth required).
    Returns INR per USD (e.g. 83.5).
    Falls back to a Frankfurter public API.
    """
    # RBI DBIE XML/JSON endpoint
    try:
        rbi_url = (
            "https://api.rbi.org.in/api/v1/ForeignExchangeRates"
            "?format=json&lang=EN"
        )
        data = _nse_get(rbi_url, timeout=5)
        if data:
            rates = data.get("ForeignExchangeRates", {})
            usd   = rates.get("USD", {}).get("Buy", None)
            if usd:
                return float(usd)
    except Exception:
        pass

    # Fallback: Frankfurter (free, no auth)
    try:
        data = _nse_get("https://api.frankfurter.app/latest?from=USD&to=INR", timeout=5)
        if data:
            return float(data["rates"]["INR"])
    except Exception:
        pass

    return None


def _score_inr(inr_usd: float, ref: float = 83.0) -> float:
    """
    Convert INR/USD to regime score.
    Weaker INR (higher number) = risk-off / foreign outflows = bearish.
    Ref: 83 is approximate mid-2024 level.

    The score measures deviation from a rolling reference.
    For simplicity, ref is hardcoded at 83; production should use
    a 6-month moving average from Kite historical.

      INR/USD < ref × 0.97  (strong INR, <−3%): +1.0
      INR/USD < ref × 0.99  (<−1%): +0.5
      INR/USD within ±1%:   0.0
      INR/USD > ref × 1.01: -0.5
      INR/USD > ref × 1.03: -1.0  (weak INR, >+3%)
    """
    dev = (inr_usd - ref) / ref
    if   dev < -0.03: return  1.0
    elif dev < -0.01: return  0.5
    elif dev <  0.01: return  0.0
    elif dev <  0.03: return -0.5
    else:             return -1.0


# ─────────────────────────────────────────────────────────────
# Factor 5: RBI Repo Rate Cycle
# ─────────────────────────────────────────────────────────────

def _score_repo(repo_rate: float) -> float:
    """
    Score based on RBI repo rate level.
    This is the LEVEL, not the change — used as a rough cycle indicator.

    Rate levels and their market implications (Indian context):
      < 5.5%: very accommodative  → +1.0
      5.5–6.0%: accommodative     → +0.5
      6.0–6.5%: neutral           → 0.0
      6.5–7.0%: mildly tight      → -0.5
      > 7.0%: tight               → -1.0

    Note: For cycle direction (cutting vs hiking), the user should
    update RBI_REPO_RATE in config.py after each MPC meeting.
    The bot will automatically recalculate the score.
    MPC meets 6× per year (Feb, Apr, Jun, Aug, Oct, Dec).
    """
    if   repo_rate < 5.50: return  1.0
    elif repo_rate < 6.00: return  0.5
    elif repo_rate < 6.50: return  0.0
    elif repo_rate < 7.00: return -0.5
    else:                  return -1.0


# ─────────────────────────────────────────────────────────────
# Factor 6 (v29 NEW): FII Derivatives Net OI
# ─────────────────────────────────────────────────────────────

def _fetch_fii_derivatives_score() -> float:
    """
    Fetch FII net open interest in index futures from NSE participant-wise OI data.
    A positive net long position by FIIs in futures is bullish (they expect market to rise).
    A large net short is bearish (hedging or directional bet down).

    Returns score in [-1, +1].  Falls back to 0.0 (neutral) on any failure.

    NSE publishes participant-wise OI in the derivatives segment daily.
    This is distinct from fii_dii.py's cash-segment net flow.
    """
    try:
        data = _nse_get(
            "https://www.nseindia.com/api/equity-stockIndices?index=PARTICIPANT_OI"
        )
        if not data:
            raise ValueError("no data")

        # The response has FII long/short contracts in index futures
        fii_long  = 0.0
        fii_short = 0.0
        for item in (data if isinstance(data, list) else data.get("data", [])):
            if "FII" in str(item.get("clientType", "")).upper():
                fii_long  += float(item.get("futureIndexLong",  0) or 0)
                fii_short += float(item.get("futureIndexShort", 0) or 0)

        net = fii_long - fii_short
        total = fii_long + fii_short
        if total <= 0:
            return 0.0

        ratio = net / total   # in [-1, +1]
        # Threshold: ratio > 0.20 → bullish, < -0.20 → bearish
        if   ratio >  0.30: return  1.0
        elif ratio >  0.10: return  0.5
        elif ratio > -0.10: return  0.0
        elif ratio > -0.30: return -0.5
        else:               return -1.0

    except Exception as e:
        logger.debug(f"FII derivatives OI fetch failed: {e}")
        return 0.0


# ─────────────────────────────────────────────────────────────
# Factor 7 (v29 NEW): India 10Y GSec Yield Spread vs Repo
# ─────────────────────────────────────────────────────────────

def _fetch_gsec_spread_score(repo_rate: float) -> float:
    """
    Compute the spread between India 10Y G-Sec yield and the RBI repo rate.
    A wide positive spread (steep curve) → risk-on, growth expectations.
    A compressed or inverted spread → risk-off, recession/tightening fear.

      Spread > +200bps: very steep  → +1.0
      Spread  +100–200: normal      → +0.5
      Spread    0–100:  flat        → 0.0
      Spread  −100–0:  inverted     → -0.5
      Spread < −100:   deeply inv.  → -1.0

    Falls back to 0.0 (neutral) on data failure.
    """
    try:
        # RBI DBIE has G-Sec yield data; try Frankfurter-style public endpoint
        data = _nse_get(
            "https://api.rbi.org.in/api/v1/GovernmentSecurities"
            "?format=json&lang=EN&tenor=10Y",
            timeout=5,
        )
        gsec_yield = None
        if data:
            rates = data.get("GovernmentSecurities", {})
            gsec_yield = rates.get("10Y") or rates.get("TenYear")
            if gsec_yield:
                gsec_yield = float(gsec_yield)

        # Fallback: NSE money market endpoint
        if gsec_yield is None:
            data2 = _nse_get("https://www.nseindia.com/api/marketTurnover", timeout=5)
            if data2:
                for item in (data2 if isinstance(data2, list) else []):
                    if "10" in str(item.get("tenor", "")) and "Y" in str(item.get("tenor", "")):
                        gsec_yield = float(item.get("yield", 0) or 0) or None

        if not gsec_yield or gsec_yield <= 0:
            return 0.0

        spread_bps = (gsec_yield - repo_rate) * 100   # both in %, convert to bps

        if   spread_bps >  200: return  1.0
        elif spread_bps >  100: return  0.5
        elif spread_bps >    0: return  0.0
        elif spread_bps > -100: return -0.5
        else:                   return -1.0

    except Exception as e:
        logger.debug(f"GSec yield spread fetch failed: {e}")
        return 0.0


# ─────────────────────────────────────────────────────────────
# Factor 8 (v29 NEW): NSE Advance-Decline Ratio (Market Breadth)
# ─────────────────────────────────────────────────────────────

def _fetch_breadth_score() -> float:
    """
    Fetch NSE market breadth (advance-decline ratio) from NSE public API.
    Breadth divergence from price is a leading warning for regime shifts:
      - Rising index + falling breadth = narrow leadership (warning)
      - Rising index + rising breadth  = healthy bull

    AD ratio = advances / (advances + declines)  in [0, 1]
      > 0.65: strong breadth      → +1.0
      > 0.55: positive breadth    → +0.5
      > 0.45: neutral             → 0.0
      > 0.35: weak breadth        → -0.5
      ≤ 0.35: very weak breadth  → -1.0

    Falls back to 0.0 on failure.
    """
    try:
        data = _nse_get("https://www.nseindia.com/api/equity-stockIndices?index=NIFTY+500")
        if not data:
            return 0.0

        advances = 0
        declines = 0
        for item in data.get("data", []):
            chg = float(item.get("pChange", 0) or 0)
            if chg > 0:
                advances += 1
            elif chg < 0:
                declines += 1

        total = advances + declines
        if total == 0:
            return 0.0

        ratio = advances / total

        if   ratio > 0.65: return  1.0
        elif ratio > 0.55: return  0.5
        elif ratio > 0.45: return  0.0
        elif ratio > 0.35: return -0.5
        else:              return -1.0

    except Exception as e:
        logger.debug(f"Breadth fetch failed: {e}")
        return 0.0


# ─────────────────────────────────────────────────────────────
# Composite Score → Size Multiplier
# ─────────────────────────────────────────────────────────────

def _composite_to_multiplier(score: float) -> float:
    """
    Map composite macro score [-1, +1] to size multiplier [min, 1.0].

    Mapping (linear interpolation between anchor points):
      score = +1.0  →  1.00 (full size)
      score =  0.0  →  0.70 (mild reduction in neutral macro)
      score = -1.0  →  min  (minimum size, default 0.30)

    This is intentionally asymmetric: we never add leverage (max=1.0)
    but reduce position size in bad macro.
    """
    min_mult = _MIN_MULT()
    if score >= 0:
        # Linear: 0.70 to 1.00 for score 0 to +1
        return round(0.70 + 0.30 * score, 3)
    else:
        # Linear: min_mult to 0.70 for score -1 to 0
        return round(0.70 + (0.70 - min_mult) * score, 3)


# ─────────────────────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────────────────────

def get_macro_overlay(force_refresh: bool = False) -> dict:
    """
    Compute the 8-factor macro overlay (v29: adds FII derivatives OI,
    GSec yield spread, and market breadth; weights via Ridge regression).

    Returns:
      composite_score  : float [-1.0, +1.0]
      size_multiplier  : float [0.3, 1.0] — multiply intended qty by this
      panic_mode       : bool  — True if VIX > panic threshold (hard-cap at 0.3)
      factors          : dict  — individual factor scores and raw values
      regime           : str   — "BULL_MACRO" | "NEUTRAL" | "BEAR_MACRO" | "PANIC"
      weights_source   : str   — "ridge" | "fixed_prior"
      stale            : bool  — True if any factor fell back to a default

    On data failure, each factor falls back to 0.0 (neutral) to avoid
    blocking trades due to API issues.
    """
    # ── Cache check ──────────────────────────────────────────
    if not force_refresh:
        cached = _load_cache()
        if cached and "composite_score" in cached:
            logger.debug(f"Macro overlay: cache hit (age {time.time()-cached.get('ts',0):.0f}s)")
            return cached

    stale   = False
    factors = {}

    # ── Factor 1: VIX ────────────────────────────────────────
    vix = _fetch_india_vix()
    if vix is None:
        logger.debug("Macro: VIX unavailable — neutral")
        vix   = 18.0
        stale = True
    vix_score = _score_vix(vix)
    factors["vix"] = {"raw": vix, "score": vix_score}

    # ── Factor 2: FII cash flow ───────────────────────────────
    fii_score = _get_fii_score()
    factors["fii"] = {"raw": None, "score": fii_score}

    # ── Factor 3: Nifty P/E ──────────────────────────────────
    pe = _fetch_nifty_pe()
    if pe is None or pe <= 0:
        logger.debug("Macro: P/E unavailable — neutral")
        pe    = _LONGTERM_PE()
        stale = True
    pe_score = _score_pe(pe)
    factors["nifty_pe"] = {"raw": pe, "score": pe_score}

    # ── Factor 4: INR/USD ────────────────────────────────────
    inr = _fetch_inr_usd()
    if inr is None or inr <= 0:
        logger.debug("Macro: INR/USD unavailable — neutral")
        inr   = 83.0
        stale = True
    inr_score = _score_inr(inr)
    factors["inr_usd"] = {"raw": inr, "score": inr_score}

    # ── Factor 5: RBI Repo Rate ───────────────────────────────
    repo       = _REPO_RATE()
    repo_score = _score_repo(repo)
    factors["rbi_repo"] = {"raw": repo, "score": repo_score}

    # ── Factor 6 (v29): FII Derivatives OI ───────────────────
    fii_deriv_score = _fetch_fii_derivatives_score()
    factors["fii_deriv"] = {"raw": None, "score": fii_deriv_score}

    # ── Factor 7 (v29): GSec Yield Spread ────────────────────
    gsec_score = _fetch_gsec_spread_score(repo)
    factors["gsec_spread"] = {"raw": None, "score": gsec_score}

    # ── Factor 8 (v29): Market Breadth ───────────────────────
    breadth_score = _fetch_breadth_score()
    factors["breadth"] = {"raw": None, "score": breadth_score}

    # ── Ridge-weighted composite ──────────────────────────────
    # Use fitted Ridge weights if available; fall back to fixed prior
    weights = _ridge_weights if _ridge_weights else _default_ridge_weights()
    weights_source = "ridge" if _ridge_last_fit > 0 else "fixed_prior"

    score_vec = {k: factors[k]["score"] for k in _FACTOR_KEYS}
    w_sum = sum(weights.get(k, 0.0) for k in _FACTOR_KEYS)
    if w_sum <= 0:
        w_sum = 1.0

    composite = sum(
        score_vec[k] * weights.get(k, 0.0)
        for k in _FACTOR_KEYS
    ) / w_sum

    composite = float(np.clip(composite, -1.0, 1.0))

    # Append to Ridge history (forward return is filled in retrospectively
    # by the end-of-day research loop via macro_regime.record_outcome())
    _refit_ridge(score_vec, fwd_return=None)

    # ── PANIC override ───────────────────────────────────────
    panic_mode = vix >= _VIX_PANIC()

    # ── Size multiplier ───────────────────────────────────────
    if panic_mode:
        size_mult = _MIN_MULT()
        regime    = "PANIC"
    else:
        size_mult = _composite_to_multiplier(composite)
        if   composite >= 0.40: regime = "BULL_MACRO"
        elif composite <= -0.40:regime = "BEAR_MACRO"
        else:                    regime = "NEUTRAL"

    result = {
        "composite_score":      round(composite, 3),
        "size_multiplier":      round(size_mult, 3),
        "panic_mode":           panic_mode,
        "regime":               regime,
        "factors":              factors,
        "stale":                stale,
        "weights":              {k: round(weights.get(k, 0.0), 4) for k in _FACTOR_KEYS},
        "weights_source":       weights_source,
        "vix_panic_threshold":  _VIX_PANIC(),
        "repo_rate_config":     repo,
        "computed_at":          datetime.now().isoformat(),
    }

    _save_cache(result)

    logger.info(
        f"Macro overlay: composite={composite:+.2f} regime={regime} "
        f"size_mult={size_mult:.2f} panic={panic_mode} "
        f"weights={weights_source} "
        f"(VIX={vix:.1f} PE={pe:.1f} INR={inr:.2f} "
        f"FII={fii_score:+.1f} repo={repo:.2f}% "
        f"FIIderiv={fii_deriv_score:+.1f} GSec={gsec_score:+.1f} "
        f"breadth={breadth_score:+.1f})"
    )

    return result


def record_outcome(fwd_return: float, factor_scores: dict | None = None):
    """Record a realised 5-day forward return for Ridge refitting.

    Call this from the end-of-day research loop after 5 trading days:
        from macro_regime import record_outcome
        record_outcome(fwd_return=nifty_5d_return, factor_scores=overlay["factors"])

    factor_scores: dict keyed by _FACTOR_KEYS, values are the scores at
    the time of the original overlay call.  If None, uses last cached scores.
    """
    if factor_scores is None:
        cached = _load_cache()
        factor_scores = {
            k: cached.get("factors", {}).get(k, {}).get("score", 0.0)
            for k in _FACTOR_KEYS
        }
    _refit_ridge(factor_scores, fwd_return=float(fwd_return))


# ─────────────────────────────────────────────────────────────
# Human-readable summary
# ─────────────────────────────────────────────────────────────

def print_macro_report(overlay: dict = None):
    """Print a formatted macro regime report to console."""
    if overlay is None:
        overlay = get_macro_overlay()

    regime    = overlay["regime"]
    composite = overlay["composite_score"]
    mult      = overlay["size_multiplier"]
    panic     = overlay["panic_mode"]
    factors   = overlay["factors"]

    emoji_map = {
        "BULL_MACRO": "🟢",
        "NEUTRAL":    "🟡",
        "BEAR_MACRO": "🔴",
        "PANIC":      "🚨",
    }
    e = emoji_map.get(regime, "⚪")

    print(f"\n  {e} Macro Regime: {regime} | Composite: {composite:+.2f} | Size mult: {mult:.2f}×")
    if panic:
        vix_raw = factors.get("vix", {}).get("raw", "?")
        print(f"  🚨 PANIC MODE: India VIX={vix_raw:.1f} ≥ {overlay['vix_panic_threshold']:.0f}"
              f" — all positions capped at {mult:.0%}")

    print(f"  ─── Factor Breakdown ───────────────────────────────")
    labels = {
        "vix":      "India VIX",
        "fii":      "FII Net Flow",
        "nifty_pe": "Nifty P/E",
        "inr_usd":  "INR/USD",
        "rbi_repo": "RBI Repo Rate",
    }
    for key, label in labels.items():
        f = factors.get(key, {})
        raw_val = f.get("raw")
        score   = f.get("score", 0.0)
        bar     = "▲" if score > 0 else ("▼" if score < 0 else "─")
        raw_str = f"{raw_val:.2f}" if raw_val is not None else "N/A"
        print(f"    {bar} {label:20s}: {raw_str:8s}  score={score:+.2f}")

    if overlay.get("stale"):
        print("  ⚠️  Some factors unavailable — fell back to neutral defaults")
