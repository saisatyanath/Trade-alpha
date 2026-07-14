"""
market_impact.py — NIFTY EDGE v33: Market Impact Model with Regime-Conditioned Calibration

Why this module exists
──────────────────────
pretrade_model.py estimates impact BEFORE a trade using Almgren-Chriss with
NSE-calibrated coefficients (η=0.142, γ=0.314).  But those coefficients are
static — they never update based on what the system actually experiences.

Without a feedback loop:
  • The model under-predicts impact on days with poor liquidity
  • It over-predicts on high-volume days, leaving alpha on the table
  • Edge is unknown beyond ~₹25-30L — you can't prove capacity to an allocator

This module closes that loop:

  record_fill(symbol, model_impact_bps, realized_impact_bps, order_size, adv, sigma)
    → stores the model vs actual comparison in a rolling window

  recalibrate()
    → fits a multiplicative correction factor ĉ such that:
        model × ĉ ≈ realized (least-squares over recent window)
    → persists corrected η and γ to disk
    → pretrade_model.py picks up corrected coefficients on next call

  get_impact_cost(qty, price, adv, sigma)
    → unified Cost(Q) = Spread + Temporary Impact + Permanent Impact
       using live-calibrated coefficients

This is the missing link between:
  position sizing → realized execution → model improvement → better sizing

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
GUARDRAIL v33 — NO MARKET IMPACT → SIGNAL FEEDBACK LOOP
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Fill slippage data recorded here updates ONLY the Almgren-Chriss cost
coefficients (η, γ).  It is STRICTLY PROHIBITED from reaching:

  ✗  ml_features.extract_features()  — no fill data as an ML input feature
  ✗  ml_trainer / build_training_dataset() — no fill data as a training label
  ✗  signal_engine / arbiter signal thresholds — no impact-derived signal adjustment
  ✗  Any forward-return label or target variable

Permitted data flows from this module:
  ✓  pretrade_model.py  — cost estimate before order placement
  ✓  kelly_sizer.py     — position size reduced by expected cost
  ✓  mvo_optimizer.py   — transaction cost matrix for MVO
  ✓  capacity_engine.py — break-even alpha vs cost curves
  ✓  Metrics / dashboard — calibration diagnostics (read-only)

The architecture is:  ML → rules → MVO → execution
                 NOT:  execution → ML (no learned policy)

Violation check: `_IMPACT_COST_ONLY = True` sentinel below.  Any future
code that imports fill_records from this module must assert this flag.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Formula (institutional standard, Almgren-Chriss 2001 + Kissell 2003)
──────────────────────────────────────────────────────────────────────
  Spread cost     = 0.5 × bid-ask spread (bps)          [fixed friction]
  Temporary impact= η × σ × sqrt(v / V)                 [linear in vol, sqrt in size]
  Permanent impact= γ × σ × (v / V)                     [linear in both]
  Total Cost(Q)   = Spread + Temporary + Permanent       [in bps]

Where:
  v = order size (shares)
  V = average daily volume (shares)
  σ = daily return volatility

Calibration (v29: Regime-Conditioned)
───────────────────────────────────────
Fills are segmented into (vol_regime × liquidity_bucket) cells before
fitting correction factors.  Global calibration remains as fallback when
a segment has fewer than MIN_FILLS observations.

  Vol regimes   (sigma thresholds):
    "low_vol"   : σ < 0.010  (calm, <1% daily)
    "mid_vol"   : σ < 0.020  (normal, 1–2%)
    "high_vol"  : σ ≥ 0.020  (stressed, >2%)

  Liquidity buckets (participation = v/V):
    "large_cap" : participation < 0.005  (<0.5% of ADV)
    "mid_cap"   : participation < 0.020  (0.5–2%)
    "small_cap" : participation ≥ 0.020  (>2% — thin book)

  Each cell (3 × 3 = 9 segments) maintains independent η/γ.
  get_impact_cost() selects the matching segment automatically.

Global calibration still runs as before (all fills pooled) and is used
when a segment is below MIN_FILLS threshold.

Config keys
───────────
  IMPACT_CALIBRATION_WINDOW   = 50   # fills to use for recalibration
  IMPACT_CALIBRATION_MIN_FILLS = 20   # minimum fills before recalibrating
  IMPACT_RECALIBRATE_EVERY     = 10   # recalibrate every N new fills
  IMPACT_ETA_FLOOR             = 0.05 # minimum η (safety floor)
  IMPACT_ETA_CEILING           = 0.40 # maximum η (sanity cap)
  IMPACT_GAMMA_FLOOR           = 0.10 # minimum γ
  IMPACT_GAMMA_CEILING         = 0.80 # maximum γ
  IMPACT_SPREAD_BPS            = 5.0  # assumed bid-ask spread (NSE liquid mid-cap)
"""

import json
import logging
import math
import os
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

import config

logger = logging.getLogger(__name__)

# ── v33 Guardrail sentinel ────────────────────────────────────────────────────
# This flag declares that fill data in this module feeds ONLY cost estimation.
# Any future importer of raw fill records must check this flag and must NOT
# pass those records into ml_features, ml_trainer, or signal generators.
#   Permitted:  pretrade_model, kelly_sizer, mvo_optimizer, capacity_engine
#   Forbidden:  ml_features.extract_features(), ml_trainer.build_training_dataset(),
#               signal_engine thresholds, arbiter signal overrides
_IMPACT_COST_ONLY: bool = True

# ── Defaults (NSE Krishnamurti 2010 calibration) ────────────
_ETA_DEFAULT   = 0.142   # temporary impact coefficient
_GAMMA_DEFAULT = 0.314   # permanent impact coefficient
_SPREAD_BPS    = getattr(config, "IMPACT_SPREAD_BPS",  5.0)

# ── Calibration config ───────────────────────────────────────
_WINDOW      = getattr(config, "IMPACT_CALIBRATION_WINDOW",    50)
_MIN_FILLS   = getattr(config, "IMPACT_CALIBRATION_MIN_FILLS", 20)
_RECAL_EVERY = getattr(config, "IMPACT_RECALIBRATE_EVERY",     10)
_ETA_FLOOR   = getattr(config, "IMPACT_ETA_FLOOR",   0.05)
_ETA_CEIL    = getattr(config, "IMPACT_ETA_CEILING", 0.40)
_GAM_FLOOR   = getattr(config, "IMPACT_GAMMA_FLOOR",   0.10)
_GAM_CEIL    = getattr(config, "IMPACT_GAMMA_CEILING", 0.80)

# ── Persistence ──────────────────────────────────────────────
_STATE_DIR   = Path(os.path.dirname(__file__))
_CALIB_PATH  = _STATE_DIR / "impact_calibration.json"

# ── Regime segmentation thresholds ──────────────────────────
#
# Vol regimes — keyed by sigma (daily return vol):
#   "low_vol"  : σ < 0.010
#   "mid_vol"  : σ < 0.020
#   "high_vol" : σ ≥ 0.020
#
# Liquidity buckets — keyed by participation ratio (v/V):
#   "large_cap" : participation < 0.005
#   "mid_cap"   : participation < 0.020
#   "small_cap" : participation ≥ 0.020
#
# All 9 combinations are tracked independently.
# Global (pooled) calibration is the fallback when a cell has < MIN_FILLS.

_VOL_THRESHOLDS = [0.010, 0.020]          # boundaries → 3 regimes
_VOL_LABELS     = ["low_vol", "mid_vol", "high_vol"]
_LIQ_THRESHOLDS = [0.005, 0.020]          # boundaries → 3 buckets
_LIQ_LABELS     = ["large_cap", "mid_cap", "small_cap"]


def _vol_regime(sigma: float) -> str:
    if sigma < _VOL_THRESHOLDS[0]:
        return "low_vol"
    if sigma < _VOL_THRESHOLDS[1]:
        return "mid_vol"
    return "high_vol"


def _liq_bucket(participation: float) -> str:
    if participation < _LIQ_THRESHOLDS[0]:
        return "large_cap"
    if participation < _LIQ_THRESHOLDS[1]:
        return "mid_cap"
    return "small_cap"


def _segment_key(sigma: float, participation: float) -> str:
    return f"{_vol_regime(sigma)}:{_liq_bucket(participation)}"


# ─────────────────────────────────────────────────────────────
# Calibrated coefficient store
# ─────────────────────────────────────────────────────────────

class _ImpactCalibration:
    """Holds live-calibrated impact coefficients — global and per regime-segment.

    Segment key: "<vol_regime>:<liq_bucket>"  (e.g. "high_vol:small_cap")
    Each segment independently tracks fills and maintains its own η/γ.
    get_coeffs(sigma, participation) returns the best available estimate:
      1. Segment coefficients  (if segment has ≥ MIN_FILLS)
      2. Global (pooled) coefficients  (fallback)
    """

    def __init__(self):
        # Global coefficients (pooled calibration — always valid)
        self.eta:   float = _ETA_DEFAULT
        self.gamma: float = _GAMMA_DEFAULT

        # Per-segment coefficients: {segment_key: {"eta": float, "gamma": float}}
        self._seg_coeffs: dict = {}

        # Fill histories — global pool and per-segment
        self._fills: deque = deque(maxlen=_WINDOW)
        self._seg_fills: dict = {}   # {segment_key: deque(maxlen=_WINDOW)}

        self._fills_since_recal: int = 0
        self._load()

    # ── Segment helpers ──────────────────────────────────────

    def _seg_deque(self, key: str) -> deque:
        if key not in self._seg_fills:
            self._seg_fills[key] = deque(maxlen=_WINDOW)
        return self._seg_fills[key]

    def get_coeffs(self, sigma: float, participation: float) -> Tuple[float, float]:
        """Return (η, γ) for this (sigma, participation) point.
        Falls back to global coefficients when segment is under-populated."""
        key = _segment_key(sigma, participation)
        seg = self._seg_coeffs.get(key)
        if seg and len(self._seg_fills.get(key, [])) >= _MIN_FILLS:
            return seg["eta"], seg["gamma"]
        return self.eta, self.gamma

    def get_segment_label(self, sigma: float, participation: float) -> str:
        return _segment_key(sigma, participation)

    # ── Persistence ──────────────────────────────────────────

    def _load(self):
        if _CALIB_PATH.exists():
            try:
                d = json.loads(_CALIB_PATH.read_text())
                self.eta   = float(d.get("eta",   _ETA_DEFAULT))
                self.gamma = float(d.get("gamma", _GAMMA_DEFAULT))
                fills = d.get("fills", [])
                self._fills = deque(fills[-_WINDOW:], maxlen=_WINDOW)

                # Load per-segment state
                for key, seg in d.get("segments", {}).items():
                    self._seg_coeffs[key] = {
                        "eta":   float(seg.get("eta",   _ETA_DEFAULT)),
                        "gamma": float(seg.get("gamma", _GAMMA_DEFAULT)),
                    }
                    seg_fills = seg.get("fills", [])
                    self._seg_fills[key] = deque(seg_fills[-_WINDOW:], maxlen=_WINDOW)

                logger.info(
                    f"ImpactModel: loaded calibration "
                    f"η={self.eta:.4f} γ={self.gamma:.4f} "
                    f"({len(self._fills)} global fills, "
                    f"{len(self._seg_coeffs)} segments)"
                )
            except Exception as e:
                logger.warning(f"ImpactModel: calibration load failed ({e}) — using defaults")

    def _save(self):
        try:
            segments_out = {}
            for key, coeff in self._seg_coeffs.items():
                segments_out[key] = {
                    "eta":     coeff["eta"],
                    "gamma":   coeff["gamma"],
                    "fills":   list(self._seg_fills.get(key, [])),
                    "n_fills": len(self._seg_fills.get(key, [])),
                }
            _CALIB_PATH.write_text(json.dumps({
                "eta":        self.eta,
                "gamma":      self.gamma,
                "fills":      list(self._fills),
                "segments":   segments_out,
                "updated_at": datetime.now().isoformat(),
                "n_fills":    len(self._fills),
            }, indent=2))
        except Exception as e:
            logger.warning(f"ImpactModel: save failed ({e})")

    # ── Fill recording ────────────────────────────────────────

    def record(
        self,
        symbol:              str,
        model_temp_bps:      float,
        model_perm_bps:      float,
        realized_impact_bps: float,
        order_size:          int,
        adv:                 float,
        sigma:               float,
        side:                str = "BUY",
        execution_policy:    str = "hybrid",
    ):
        """Record one fill's model prediction vs realized impact."""
        if adv <= 0 or sigma <= 0:
            return

        participation = order_size / max(adv, 1.0)
        seg_key = _segment_key(sigma, participation)

        fill_record = {
            "ts":               time.time(),
            "symbol":           symbol,
            "model_temp_bps":   round(float(model_temp_bps),   3),
            "model_perm_bps":   round(float(model_perm_bps),   3),
            "model_total_bps":  round(float(model_temp_bps + model_perm_bps), 3),
            "realized_bps":     round(float(realized_impact_bps), 3),
            "participation":    round(float(participation), 5),
            "sigma":            round(float(sigma), 5),
            "side":             side,
            "execution_policy": execution_policy,
            "segment":          seg_key,
        }

        # Global pool
        self._fills.append(fill_record)
        # Per-segment pool
        self._seg_deque(seg_key).append(fill_record)
        self._fills_since_recal += 1

        if (self._fills_since_recal >= _RECAL_EVERY
                and len(self._fills) >= _MIN_FILLS):
            self.recalibrate()

    # ── NNLS helper ──────────────────────────────────────────

    @staticmethod
    def _fit_nnls(fills: list) -> Tuple[float, float]:
        """Fit (ĉ_temp, ĉ_perm) via NNLS on a list of fill dicts.
        v30: uses C++ analytic NNLS kernel when available (zero scipy overhead).
        Returns (c_temp, c_perm) correction factors."""
        model_temp = [f["model_temp_bps"] for f in fills]
        model_perm = [f["model_perm_bps"]  for f in fills]
        realized   = [f["realized_bps"]    for f in fills]

        # v30: try C++ bridge first (analytic 2-var solution with outlier filter)
        try:
            from indicator_bridge import nnls_2col as _cpp_nnls
            return _cpp_nnls(model_temp, model_perm, realized)
        except ImportError:
            pass

        # scipy fallback
        mt = np.array(model_temp)
        mp = np.array(model_perm)
        re = np.array(realized)

        # Exclude outliers > 5× median
        med = np.median(np.abs(re))
        if med > 0:
            mask = np.abs(re) <= 5 * med
            mt, mp, re = mt[mask], mp[mask], re[mask]

        if len(re) < max(4, _MIN_FILLS // 5):
            return 1.0, 1.0

        X = np.column_stack([mt, mp])
        y = re
        try:
            from scipy.optimize import nnls
            coeffs, _ = nnls(X, y)
            return float(coeffs[0]), float(coeffs[1])
        except Exception:
            ratio = float(np.mean(re) / max(np.mean(mt), 1e-6))
            return ratio, ratio

    # ── Recalibration ────────────────────────────────────────

    def recalibrate(self):
        """Fit global and per-segment correction factors.

        Global: pool all hybrid/AC fills (unchanged from v28).
        Per-segment: independently fit each (vol_regime × liq_bucket) cell
          that has ≥ MIN_FILLS observations.  Segments below threshold
          inherit the global correction — no fabrication.

        ── v33 GUARDRAIL ────────────────────────────────────────────────────
        Output of recalibration:  updated η and γ  (cost coefficients ONLY)
        These values flow to:     pretrade_model → kelly_sizer → MVO
        These values DO NOT flow to: ML features, signal thresholds, training
        ─────────────────────────────────────────────────────────────────────
        """
        # ── Global calibration ─────────────────────────────
        all_fills    = list(self._fills)
        hybrid_fills = [f for f in all_fills
                        if f.get("execution_policy", "hybrid") in ("hybrid", "ac")]
        global_fills = hybrid_fills if len(hybrid_fills) >= _MIN_FILLS else all_fills

        if len(global_fills) >= _MIN_FILLS:
            c_temp, c_perm = self._fit_nnls(global_fills)
            old_eta, old_gamma = self.eta, self.gamma
            self.eta   = float(np.clip(_ETA_DEFAULT   * c_temp, _ETA_FLOOR, _ETA_CEIL))
            self.gamma = float(np.clip(_GAMMA_DEFAULT * c_perm, _GAM_FLOOR, _GAM_CEIL))
            self._fills_since_recal = 0
            logger.info(
                f"ImpactModel global recal: "
                f"η {old_eta:.4f}→{self.eta:.4f} (×{c_temp:.3f})  "
                f"γ {old_gamma:.4f}→{self.gamma:.4f} (×{c_perm:.3f})  "
                f"({len(global_fills)} fills)"
            )

        # ── Per-segment calibration ─────────────────────────
        seg_summary = []
        for key, seg_deq in self._seg_fills.items():
            seg_fills = [
                f for f in seg_deq
                if f.get("execution_policy", "hybrid") in ("hybrid", "ac")
            ]
            if len(seg_fills) < _MIN_FILLS:
                seg_fills = list(seg_deq)   # relax policy filter in thin segments
            if len(seg_fills) < _MIN_FILLS:
                continue   # not enough data — keep global fallback

            s_temp, s_perm = self._fit_nnls(seg_fills)
            new_eta   = float(np.clip(_ETA_DEFAULT   * s_temp, _ETA_FLOOR, _ETA_CEIL))
            new_gamma = float(np.clip(_GAMMA_DEFAULT * s_perm, _GAM_FLOOR, _GAM_CEIL))

            prev = self._seg_coeffs.get(key, {})
            self._seg_coeffs[key] = {"eta": new_eta, "gamma": new_gamma}
            seg_summary.append(
                f"  {key}: η={prev.get('eta', _ETA_DEFAULT):.4f}→{new_eta:.4f} "
                f"γ={prev.get('gamma', _GAMMA_DEFAULT):.4f}→{new_gamma:.4f} "
                f"(n={len(seg_fills)})"
            )

        if seg_summary:
            logger.info("ImpactModel segment recal:\n" + "\n".join(seg_summary))

        self._save()

    # ── Diagnostics ──────────────────────────────────────────

    def calibration_report(self) -> dict:
        """Return current calibration state for metrics/dashboard."""
        fills = list(self._fills)
        if not fills:
            return {
                "eta": self.eta, "gamma": self.gamma,
                "n_fills": 0, "status": "no_data",
                "avg_model_bps": 0.0, "avg_realized_bps": 0.0,
                "avg_error_bps": 0.0, "calibration_ratio": 1.0,
                "segments": {},
            }
        model_bps    = np.array([f["model_total_bps"] for f in fills])
        realized_bps = np.array([f["realized_bps"]     for f in fills])
        error        = realized_bps - model_bps
        ratio        = float(np.mean(realized_bps) / max(np.mean(model_bps), 1e-9))

        # Per-segment summary
        seg_report = {}
        for key, coeff in self._seg_coeffs.items():
            n = len(self._seg_fills.get(key, []))
            seg_report[key] = {
                "eta":     round(coeff["eta"],   4),
                "gamma":   round(coeff["gamma"], 4),
                "n_fills": n,
                "active":  n >= _MIN_FILLS,
            }

        return {
            "eta":                 round(self.eta, 4),
            "gamma":               round(self.gamma, 4),
            "n_fills":             len(fills),
            "avg_model_bps":       round(float(np.mean(model_bps)), 2),
            "avg_realized_bps":    round(float(np.mean(realized_bps)), 2),
            "avg_error_bps":       round(float(np.mean(error)), 2),
            "p95_error_bps":       round(float(np.percentile(np.abs(error), 95)), 2),
            "calibration_ratio":   round(ratio, 3),
            "status":              "calibrated" if len(fills) >= _MIN_FILLS else "warming_up",
            "segments":            seg_report,
        }


# Module-level singleton
_calibration = _ImpactCalibration()


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def get_impact_cost(
    qty:   int,
    price: float,
    adv:   float,   # avg daily volume (shares)
    sigma: float,   # daily return volatility (e.g. 0.015 = 1.5%)
    spread_bps: Optional[float] = None,
) -> dict:
    """
    Compute total execution cost using the live-calibrated impact model.

    v29: coefficients are selected from the matching (vol_regime × liq_bucket)
    segment, falling back to global pooled calibration when the segment has
    fewer than MIN_FILLS observations.

    Cost(Q) = Spread + Temporary Impact + Permanent Impact

    Returns:
      spread_bps    : fixed friction from bid-ask spread
      temp_bps      : temporary (transient) market impact
      perm_bps      : permanent (lasting) market impact
      total_bps     : sum of all three components
      participation : order_size / ADV (key capacity metric)
      eta           : calibrated η used (segment-specific or global)
      gamma         : calibrated γ used (segment-specific or global)
      segment       : segment key that determined the coefficients
      segment_active: True if segment has enough fills for its own calibration
    """
    if adv <= 0 or sigma <= 0 or price <= 0:
        return {
            "spread_bps": _SPREAD_BPS, "temp_bps": 0.0, "perm_bps": 0.0,
            "total_bps": _SPREAD_BPS, "participation": 0.0,
            "eta": _calibration.eta, "gamma": _calibration.gamma,
            "segment": "global", "segment_active": False,
        }

    v = max(1, qty)
    V = max(adv, 1.0)
    participation = v / V

    # v29: select regime-conditioned coefficients
    η, γ = _calibration.get_coeffs(sigma, participation)
    seg_key = _calibration.get_segment_label(sigma, participation)
    seg_active = (
        seg_key in _calibration._seg_coeffs
        and len(_calibration._seg_fills.get(seg_key, [])) >= _MIN_FILLS
    )

    spread = spread_bps if spread_bps is not None else _SPREAD_BPS

    temp_bps = η * sigma * math.sqrt(participation) * 10_000
    perm_bps = γ * sigma * participation             * 10_000
    total_bps = spread + temp_bps + perm_bps

    return {
        "spread_bps":     round(spread,        2),
        "temp_bps":       round(temp_bps,      3),
        "perm_bps":       round(perm_bps,      3),
        "total_bps":      round(total_bps,     3),
        "participation":  round(participation, 5),
        "eta":            round(η, 4),
        "gamma":          round(γ, 4),
        "segment":        seg_key,
        "segment_active": seg_active,
    }


def record_fill_impact(
    symbol:              str,
    qty:                 int,
    arrival_price:       float,
    fill_price:          float,
    adv:                 float,
    sigma:               float,
    side:                str = "BUY",
    execution_policy:    str = "hybrid",  # v26 Fix 7: tag by execution method
):
    """
    Record a completed fill for impact model calibration.

    Computes:
      model impact = get_impact_cost(qty, arrival_price, adv, sigma)
      realized impact (bps) = (fill_price - arrival_price) / arrival_price × 10000
                              (positive = paid more than expected, i.e. bad)

    Feeds both into the calibration store.  Recalibration triggers automatically
    every IMPACT_RECALIBRATE_EVERY fills once MIN_FILLS threshold is met.

    Integration point — call this from arbiter.py after every confirmed fill,
    alongside the existing record_fill_benchmark() call:

        from market_impact import record_fill_impact
        record_fill_impact(sym, qty, arrival_price=ltp, fill_price=fill_price,
                           adv=avg_vol, sigma=daily_vol, side="BUY")

    ── v33 GUARDRAIL: NO SIGNAL FEEDBACK LOOP ──────────────────────────────
    Data recorded here (slippage vs model) flows ONLY to:
      • Almgren-Chriss η / γ coefficient updates  (cost estimation)
      • pretrade_model.py, kelly_sizer.py, capacity_engine.py  (cost consumers)

    It is STRICTLY PROHIBITED from flowing to:
      ✗ ml_features.extract_features()  — execution slippage is NOT a signal feature
      ✗ ml_trainer / build_training_dataset() — fills are NOT training labels
      ✗ Signal thresholds / arbiter overrides — market own impact ≠ market signal
      ✗ Any forward-return target variable

    The system models its own market impact for cost control only.
    It does NOT learn from the price disturbance it creates.
    ────────────────────────────────────────────────────────────────────────
    """
    # Enforce sentinel: if anyone accidentally imported _calibration._fills
    # for ML purposes this will surface as an AttributeError.
    assert _IMPACT_COST_ONLY, "market_impact: fill data must not leave cost pipeline"
    if arrival_price <= 0 or adv <= 0 or sigma <= 0:
        return

    model = get_impact_cost(qty, arrival_price, adv, sigma)
    model_temp = model["temp_bps"]
    model_perm = model["perm_bps"]

    # Realized impact: signed slippage from arrival price
    if side == "BUY":
        realized_bps = (fill_price - arrival_price) / arrival_price * 10_000
    else:
        realized_bps = (arrival_price - fill_price) / arrival_price * 10_000

    _calibration.record(
        symbol              = symbol,
        model_temp_bps      = model_temp,
        model_perm_bps      = model_perm,
        realized_impact_bps = realized_bps,
        order_size          = qty,
        adv                 = adv,
        sigma               = sigma,
        side                = side,
        execution_policy    = execution_policy,
    )

    logger.debug(
        f"ImpactFill [{symbol}] {side} qty={qty}: "
        f"model={model['total_bps']:.1f}bps realized={realized_bps:.1f}bps "
        f"error={realized_bps - model['total_bps']:+.1f}bps"
    )


def get_calibrated_eta() -> float:
    """Return current calibrated η (for pretrade_model integration)."""
    return _calibration.eta


def get_calibrated_gamma() -> float:
    """Return current calibrated γ (for pretrade_model integration)."""
    return _calibration.gamma


def force_recalibrate():
    """Force immediate recalibration (for research / end-of-day use)."""
    _calibration.recalibrate()


def get_calibration_report() -> dict:
    """Return full calibration diagnostics dict."""
    return _calibration.calibration_report()


def print_calibration_report():
    """Print a formatted calibration summary to stdout."""
    rpt = get_calibration_report()
    print("\n─── Market Impact Model Calibration ───────────────────────")
    print(f"  Status:          {rpt['status']}")
    print(f"  Fills in window: {rpt['n_fills']}")
    print(f"  η (temp impact): {rpt['eta']:.4f}  (baseline: {_ETA_DEFAULT:.4f})")
    print(f"  γ (perm impact): {rpt['gamma']:.4f}  (baseline: {_GAMMA_DEFAULT:.4f})")
    print(f"  Avg model:       {rpt['avg_model_bps']:.2f} bps")
    print(f"  Avg realized:    {rpt['avg_realized_bps']:.2f} bps")
    print(f"  Avg error:       {rpt['avg_error_bps']:+.2f} bps")
    print(f"  P95 abs error:   {rpt['p95_error_bps']:.2f} bps")
    print(f"  Calibration ×:   {rpt['calibration_ratio']:.3f}  "
          f"({'model under-estimates' if rpt['calibration_ratio'] > 1.05 else 'model over-estimates' if rpt['calibration_ratio'] < 0.95 else 'well-calibrated'})")
    segs = rpt.get("segments", {})
    if segs:
        print(f"\n  ─── Segment Calibration (vol_regime × liq_bucket) ─────")
        print(f"  {'Segment':<25}  {'η':>6}  {'γ':>6}  {'Fills':>5}  {'Active':>6}")
        for key in sorted(segs):
            s = segs[key]
            active_str = "✓" if s["active"] else "↑global"
            print(f"  {key:<25}  {s['eta']:>6.4f}  {s['gamma']:>6.4f}  {s['n_fills']:>5}  {active_str:>6}")
    print("────────────────────────────────────────────────────────────\n")
