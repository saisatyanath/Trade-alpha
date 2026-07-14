"""
factor_monitor.py — NIFTY EDGE v20: IC Decay Monitoring & Factor Sunset

Tracks rolling Information Coefficient (IC) and ICIR for each factor.
Automatically sunsets (disables) factors whose ICIR has decayed below
the configured threshold, preventing stale signals from polluting decisions.

Also monitors execution benchmark: compares fill prices to arrival price
(price at signal time) and VWAP, tracking slippage in basis points.

Integration:
  from factor_monitor import (
      record_factor_ic, check_factor_health, sunset_report,
      record_fill_benchmark, execution_quality_report,
      maybe_refresh_rbi_repo_rate,
  )

Called from:
  - alpha_research.flush_realised_ics()  → record_factor_ic per factor
  - arbiter.execute() after fills        → record_fill_benchmark
  - research_loop.py weekly sweep        → check_factor_health + sunset_report
  - main.py startup                      → maybe_refresh_rbi_repo_rate
"""

import json
import logging
import os
import time
from collections import deque
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import numpy as np

import config

logger = logging.getLogger(__name__)

# ── Paths ────────────────────────────────────────────────────
_STATE_DIR  = Path(os.path.dirname(__file__))
_IC_DB_PATH = _STATE_DIR / "factor_ic_history.json"
_FILL_PATH  = _STATE_DIR / "fill_benchmark.json"

# ── Config with safe defaults ────────────────────────────────
IC_SUNSET_ICIR      = getattr(config, "IC_SUNSET_ICIR",       0.20)   # ICIR below this → sunset factor
IC_SUNSET_MIN_OBS   = getattr(config, "IC_SUNSET_MIN_OBS",    30)     # need at least N IC observations
IC_ROLLING_WINDOW   = getattr(config, "IC_ROLLING_WINDOW",    60)     # rolling IC window (observations)
FILL_SLIPPAGE_ALERT = getattr(config, "FILL_QUALITY_ALERT_BPS", 20.0)
RBI_FETCH_INTERVAL  = 6 * 3600   # re-fetch RBI rate every 6 hours


# ─────────────────────────────────────────────────────────────
# IC History store (in-memory with JSON persistence)
# ─────────────────────────────────────────────────────────────

class _ICStore:
    """Rolling IC history per factor, persisted to JSON."""

    def __init__(self):
        self._data: dict[str, deque] = {}   # factor_name → deque of (ic, timestamp)
        self._sunsets: set[str] = set()      # factors currently sunset
        self._load()

    def _load(self):
        if _IC_DB_PATH.exists():
            try:
                raw = json.loads(_IC_DB_PATH.read_text())
                for factor, obs in raw.get("ics", {}).items():
                    self._data[factor] = deque(
                        [(o["ic"], o["ts"]) for o in obs],
                        maxlen=IC_ROLLING_WINDOW
                    )
                self._sunsets = set(raw.get("sunsets", []))
            except Exception as e:
                logger.warning(f"factor_monitor: could not load IC history: {e}")

    def _save(self):
        try:
            payload = {
                "ics": {
                    f: [{"ic": ic, "ts": ts} for ic, ts in obs]
                    for f, obs in self._data.items()
                },
                "sunsets": list(self._sunsets),
                "updated": datetime.now().isoformat(),
            }
            _IC_DB_PATH.write_text(json.dumps(payload, indent=2))
        except Exception as e:
            logger.warning(f"factor_monitor: could not save IC history: {e}")

    def record(self, factor: str, ic: float):
        if factor not in self._data:
            self._data[factor] = deque(maxlen=IC_ROLLING_WINDOW)
        self._data[factor].append((ic, time.time()))

    def icir(self, factor: str) -> Optional[float]:
        obs = self._data.get(factor)
        if not obs or len(obs) < IC_SUNSET_MIN_OBS:
            return None
        ics = np.array([x[0] for x in obs])
        std = np.std(ics, ddof=1)
        if std < 1e-9:
            return 0.0
        return float(np.mean(ics) / std * np.sqrt(len(ics)))

    def mean_ic(self, factor: str) -> Optional[float]:
        obs = self._data.get(factor)
        if not obs or len(obs) < 5:
            return None
        return float(np.mean([x[0] for x in obs]))

    def sunset(self, factor: str):
        self._sunsets.add(factor)
        self._save()

    def revive(self, factor: str):
        self._sunsets.discard(factor)
        self._save()

    def is_sunset(self, factor: str) -> bool:
        return factor in self._sunsets

    def all_factors(self) -> list[str]:
        return list(self._data.keys())

    def flush(self):
        self._save()


_ic_store = _ICStore()


# ─────────────────────────────────────────────────────────────
# Public API — IC Monitoring
# ─────────────────────────────────────────────────────────────

def record_factor_ic(factor: str, ic: float):
    """Record one IC observation for a factor. Thread-safe (GIL-protected dict ops)."""
    _ic_store.record(factor, ic)


def check_factor_health(alert: bool = True) -> dict:
    """
    Evaluate all factors. Sunset those with ICIR < IC_SUNSET_ICIR.
    Revive sunsetted factors whose ICIR has recovered.

    Returns dict: {factor: {"icir": float, "mean_ic": float, "status": "active"|"sunset"|"insufficient_data"}}
    """
    results = {}
    for factor in _ic_store.all_factors():
        icir      = _ic_store.icir(factor)
        mean_ic   = _ic_store.mean_ic(factor)
        was_sunset = _ic_store.is_sunset(factor)

        if icir is None:
            results[factor] = {"icir": None, "mean_ic": mean_ic, "status": "insufficient_data"}
            continue

        if icir < IC_SUNSET_ICIR:
            if not was_sunset:
                logger.warning(
                    f"🔻 FACTOR SUNSET [{factor}]: ICIR={icir:.3f} < {IC_SUNSET_ICIR:.3f} — disabling"
                )
                _ic_store.sunset(factor)
                if alert:
                    try:
                        from alerts import alert as _alert
                        _alert(
                            f"⚠️ Factor sunset: {factor} ICIR={icir:.3f} < {IC_SUNSET_ICIR:.3f}. "
                            f"Mean IC={mean_ic:.4f}. Factor disabled until ICIR recovers."
                        )
                    except Exception:
                        pass
            results[factor] = {"icir": icir, "mean_ic": mean_ic, "status": "sunset"}
        else:
            if was_sunset:
                logger.info(f"🔺 FACTOR REVIVED [{factor}]: ICIR={icir:.3f} recovered above threshold")
                _ic_store.revive(factor)
                if alert:
                    try:
                        from alerts import alert as _alert
                        _alert(f"✅ Factor revived: {factor} ICIR={icir:.3f} recovered.")
                    except Exception:
                        pass
            results[factor] = {"icir": icir, "mean_ic": mean_ic, "status": "active"}

    _ic_store.flush()
    return results


def is_factor_active(factor: str) -> bool:
    """Returns False if a factor has been sunset due to IC decay."""
    return not _ic_store.is_sunset(factor)


def sunset_report() -> str:
    """Human-readable factor health table for logs / Telegram."""
    health = check_factor_health(alert=False)
    if not health:
        return "No factor IC history yet."

    lines = ["Factor Health Report", "─" * 50]
    for factor, info in sorted(health.items(), key=lambda x: -(x[1]["icir"] or -99)):
        icir_s    = f"{info['icir']:.3f}"  if info["icir"] is not None else "N/A"
        mean_ic_s = f"{info['mean_ic']:.4f}" if info["mean_ic"] is not None else "N/A"
        icon      = {"active": "✅", "sunset": "🔻", "insufficient_data": "⏳"}.get(info["status"], "?")
        lines.append(f"  {icon} {factor:<30} ICIR={icir_s:<8} mean_IC={mean_ic_s}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────
# Execution Benchmark — fill vs arrival price
# ─────────────────────────────────────────────────────────────

class _FillStore:
    """Tracks fill quality: actual fill vs arrival price."""

    def __init__(self):
        self._fills: list[dict] = []
        self._load()

    def _load(self):
        if _FILL_PATH.exists():
            try:
                self._fills = json.loads(_FILL_PATH.read_text()).get("fills", [])[-500:]
            except Exception:
                self._fills = []

    def _save(self):
        try:
            _FILL_PATH.write_text(json.dumps({"fills": self._fills[-500:]}, indent=2))
        except Exception:
            pass

    def record(self, symbol: str, side: str, arrival_price: float, fill_price: float,
               qty: int, signal_source: str = "arbiter",
               order_ts: float = 0.0, fill_ts: float = 0.0):
        if arrival_price <= 0:
            return
        slippage_bps = (fill_price - arrival_price) / arrival_price * 10_000
        if side == "SELL":
            slippage_bps = -slippage_bps   # negative slippage = bad for SELL

        now = time.time()
        # Order-to-fill latency in ms.  order_ts is stamped just before
        # place_order(); fill_ts is stamped when the fill callback fires.
        # Falls back to 0 if caller doesn't supply timestamps (backward-compat).
        latency_ms = 0.0
        if order_ts > 0 and fill_ts > 0 and fill_ts >= order_ts:
            latency_ms = (fill_ts - order_ts) * 1000.0
        elif order_ts > 0:
            latency_ms = (now - order_ts) * 1000.0

        entry = {
            "symbol":        symbol,
            "side":          side,
            "arrival":       arrival_price,
            "fill":          fill_price,
            "qty":           qty,
            "slippage_bps":  round(slippage_bps, 2),
            "latency_ms":    round(latency_ms, 1),
            "signal_source": signal_source,
            "date":          date.today().isoformat(),
            "ts":            now,
        }
        self._fills.append(entry)
        self._save()

        if abs(slippage_bps) > FILL_SLIPPAGE_ALERT:
            logger.warning(
                f"⚠️  Fill quality [{symbol} {side}]: slippage={slippage_bps:+.1f}bps "
                f"(arrival={arrival_price:.2f} fill={fill_price:.2f})"
            )

    def recent(self, n: int = 100) -> list[dict]:
        return self._fills[-n:]


_fill_store = _FillStore()


def record_fill_benchmark(symbol: str, side: str, arrival_price: float,
                          fill_price: float, qty: int, signal_source: str = "arbiter",
                          order_ts: float = 0.0, fill_ts: float = 0.0):
    """
    Record execution quality: compare fill_price to arrival_price (signal LTP).
    Positive slippage_bps = paid more than arrival (bad for BUY, good for SELL).

    order_ts / fill_ts: Unix timestamps (time.time()) stamped at order placement
    and fill confirmation respectively.  Used to compute order-to-fill latency.
    Both are optional — omit for backward compatibility.
    """
    _fill_store.record(symbol, side, arrival_price, fill_price, qty, signal_source,
                       order_ts=order_ts, fill_ts=fill_ts)


def execution_quality_report(n: int = 100) -> dict:
    """
    Compute aggregate execution quality metrics over last N fills.

    Returns:
        avg_slippage_bps   : average slippage across all fills
        p95_slippage_bps   : 95th percentile slippage
        pct_within_budget  : % fills within MAX_ACCEPTABLE_SLIPPAGE_BPS
        by_side            : {"BUY": avg_bps, "SELL": avg_bps}
        p50_latency_ms     : median order-to-fill latency
        p99_latency_ms     : 99th percentile order-to-fill latency (SLA target)
        sla_breach_pct     : % fills exceeding LATENCY_SLA_MS
    """
    fills = _fill_store.recent(n)
    if not fills:
        return {"avg_slippage_bps": 0.0, "p95_slippage_bps": 0.0,
                "pct_within_budget": 100.0, "n_fills": 0, "by_side": {},
                "p50_latency_ms": 0.0, "p99_latency_ms": 0.0, "sla_breach_pct": 0.0}

    slippages = np.array([f["slippage_bps"] for f in fills])
    budget    = getattr(config, "MAX_ACCEPTABLE_SLIPPAGE_BPS", 30.0)

    buy_slip  = [f["slippage_bps"] for f in fills if f["side"] == "BUY"]
    sell_slip = [f["slippage_bps"] for f in fills if f["side"] == "SELL"]

    # Latency SLA — configurable; default 500ms for NSE cash equities
    # (sub-second is achievable over co-lo; 500ms is conservative for VPS)
    latency_sla_ms = getattr(config, "EXECUTION_LATENCY_SLA_MS", 500.0)
    latencies = np.array([f.get("latency_ms", 0.0) for f in fills])
    # Only include non-zero latency samples (zero = timestamp not supplied)
    timed = latencies[latencies > 0]

    p50_lat = float(np.percentile(timed, 50)) if len(timed) >= 2 else 0.0
    p99_lat = float(np.percentile(timed, 99)) if len(timed) >= 2 else 0.0
    sla_breach = float(np.mean(timed > latency_sla_ms) * 100) if len(timed) >= 2 else 0.0

    if p99_lat > latency_sla_ms and len(timed) >= 5:
        logger.warning(
            f"⚠️  Execution latency SLA breach: P99={p99_lat:.0f}ms "
            f"> SLA={latency_sla_ms:.0f}ms  ({sla_breach:.1f}% of fills)"
        )

    return {
        "avg_slippage_bps":  float(np.mean(slippages)),
        "p95_slippage_bps":  float(np.percentile(slippages, 95)),
        "pct_within_budget": float(np.mean(np.abs(slippages) <= budget) * 100),
        "n_fills":           len(fills),
        "by_side": {
            "BUY":  float(np.mean(buy_slip))  if buy_slip  else 0.0,
            "SELL": float(np.mean(sell_slip)) if sell_slip else 0.0,
        },
        "p50_latency_ms":    round(p50_lat, 1),
        "p99_latency_ms":    round(p99_lat, 1),
        "sla_breach_pct":    round(sla_breach, 1),
        "latency_sla_ms":    latency_sla_ms,
        "n_timed_fills":     int(len(timed)),
    }


def print_execution_quality_report(n: int = 100):
    rpt = execution_quality_report(n)
    if rpt["n_fills"] == 0:
        print("  No fill benchmark data yet.")
        return
    print(f"  Execution Quality (last {rpt['n_fills']} fills):")
    print(f"    Avg slippage:   {rpt['avg_slippage_bps']:+.1f} bps")
    print(f"    P95 slippage:   {rpt['p95_slippage_bps']:+.1f} bps")
    print(f"    Within budget:  {rpt['pct_within_budget']:.0f}%  "
          f"(≤{getattr(config, 'MAX_ACCEPTABLE_SLIPPAGE_BPS', 30):.0f}bps)")
    print(f"    BUY avg:        {rpt['by_side'].get('BUY',0):+.1f} bps  |  "
          f"SELL avg: {rpt['by_side'].get('SELL',0):+.1f} bps")
    if rpt["n_timed_fills"] >= 2:
        sla = rpt["latency_sla_ms"]
        breach_flag = " ⚠️ SLA BREACH" if rpt["p99_latency_ms"] > sla else " ✅"
        print(f"    Order-to-fill latency ({rpt['n_timed_fills']} timed fills):")
        print(f"      P50: {rpt['p50_latency_ms']:.0f}ms  |  "
              f"P99: {rpt['p99_latency_ms']:.0f}ms  "
              f"(SLA={sla:.0f}ms){breach_flag}")
        print(f"      SLA breaches: {rpt['sla_breach_pct']:.1f}% of fills")
    else:
        print("    Latency: insufficient timed fills (supply order_ts/fill_ts to record_fill_benchmark)")


# ─────────────────────────────────────────────────────────────
# RBI Repo Rate Auto-Refresh
# ─────────────────────────────────────────────────────────────

_last_rbi_fetch: float = 0.0


def maybe_refresh_rbi_repo_rate(force: bool = False) -> float:
    """
    Attempt to refresh config.RBI_REPO_RATE from the RBI website.
    Rate is cached for RBI_FETCH_INTERVAL seconds (default 6h).

    Returns the current rate (fetched or cached).
    Falls back to config.RBI_REPO_RATE silently on any network/parse error.

    v20: implements the previously hardcoded RBI rate auto-refresh.
    """
    global _last_rbi_fetch

    current_rate = getattr(config, "RBI_REPO_RATE", 6.50)

    if not force and (time.time() - _last_rbi_fetch < RBI_FETCH_INTERVAL):
        return current_rate

    try:
        import urllib.request
        import re

        # RBI publishes current policy rates at this URL
        url = "https://www.rbi.org.in/scripts/BS_PressReleaseDisplay.aspx"
        # Use a lightweight approach: fetch the RBI "Key Rates" page
        rbi_url = "https://www.rbi.org.in/Scripts/bs_viewcontent.aspx?Id=2009"
        req = urllib.request.Request(
            rbi_url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; NiftyEdgeBot/20)"}
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            html = resp.read().decode("utf-8", errors="ignore")

        # Parse repo rate from the Key Rates table
        # Pattern: "Repo Rate" followed by a percentage
        match = re.search(
            r"[Rr]epo\s+[Rr]ate[^0-9]{0,50}(\d+\.\d+)\s*%",
            html
        )
        if match:
            fetched_rate = float(match.group(1))
            if 2.0 <= fetched_rate <= 15.0:   # sanity check: realistic RBI repo range
                if abs(fetched_rate - current_rate) > 0.01:
                    logger.info(
                        f"🏦 RBI repo rate updated: {current_rate:.2f}% → {fetched_rate:.2f}%"
                    )
                    try:
                        from alerts import alert as _alert
                        _alert(f"🏦 RBI repo rate changed: {current_rate:.2f}% → {fetched_rate:.2f}%")
                    except Exception:
                        pass
                config.RBI_REPO_RATE = fetched_rate
                current_rate = fetched_rate
                _last_rbi_fetch = time.time()
            else:
                logger.debug(f"RBI parse returned implausible rate {fetched_rate} — ignoring")
        else:
            logger.debug("RBI repo rate pattern not found in page — keeping cached value")
            _last_rbi_fetch = time.time()   # don't retry immediately on parse miss

    except Exception as e:
        logger.debug(f"RBI repo rate fetch failed (non-fatal): {e}")
        _last_rbi_fetch = time.time() - RBI_FETCH_INTERVAL + 1800   # retry in 30 min

    return current_rate
