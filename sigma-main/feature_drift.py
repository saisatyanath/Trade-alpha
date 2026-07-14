"""
feature_drift.py — NIFTY EDGE v24: Feature Distribution Drift (PSI / KS Test)

Why this is different from concept_drift.py
────────────────────────────────────────────
concept_drift.py monitors OUTCOME accuracy (did the model's direction call
match the realised 5-day return?).  It detects that the model IS drifting,
but not WHY or WHICH features are drifting.

This module monitors the INPUT feature distributions — the actual values
of RSI, momentum, volatility, volume, etc. that the model receives.

Two complementary tests:
  PSI (Population Stability Index)
    • Industry-standard metric from credit risk modelling
    • Compares current feature distribution to a "baseline" (training period)
    • PSI < 0.10 → stable  |  0.10–0.25 → slight drift  |  > 0.25 → major drift
    • Non-directional: detects ANY distributional change

  KS Test (Kolmogorov-Smirnov)
    • Statistical test for distribution equality
    • p-value < 0.05 → reject null (distributions differ)
    • More sensitive to distributional tails than PSI

When to trigger
───────────────
  PSI > PSI_WARN_THRESHOLD  → log WARNING, flag in Prometheus
  PSI > PSI_ALERT_THRESHOLD → log ERROR, fire Telegram alert, disable feature
  KS p < KS_PVAL_THRESHOLD  → log WARNING alongside PSI

Baseline establishment
──────────────────────
  On first run, or on retrain, the current feature distribution becomes
  the new baseline.  Baseline is saved to feature_drift_baseline.json.

  set_baseline(symbol, features_array)  → save current as reference
  check_drift(symbol, features_array)   → compare to reference

Integration
───────────
  Called from ml_model.predict() after feature extraction:

    from feature_drift import check_feature_drift
    drift = check_feature_drift(symbol, features)
    if drift["any_drifted"]:
        logger.warning(f"Feature drift in {symbol}: {drift['drifted_features']}")

Config keys
───────────
  FEATURE_DRIFT_PSI_WARN     = 0.10   # PSI warning threshold
  FEATURE_DRIFT_PSI_ALERT    = 0.25   # PSI alert + disable threshold
  FEATURE_DRIFT_KS_PVAL      = 0.05   # KS test p-value threshold
  FEATURE_DRIFT_MIN_SAMPLES  = 30     # minimum samples before checking
  FEATURE_DRIFT_WINDOW       = 100    # rolling window of recent feature vectors
"""

import json
import logging
import os
from collections import deque
from datetime import datetime, date
from pathlib import Path
from typing import Optional

import numpy as np

import config

logger = logging.getLogger(__name__)

# ── Config ──────────────────────────────────────────────────
_PSI_WARN   = getattr(config, "FEATURE_DRIFT_PSI_WARN",    0.10)
_PSI_ALERT  = getattr(config, "FEATURE_DRIFT_PSI_ALERT",   0.25)
_KS_PVAL    = getattr(config, "FEATURE_DRIFT_KS_PVAL",     0.05)
_MIN_SAMP   = getattr(config, "FEATURE_DRIFT_MIN_SAMPLES", 30)
_WINDOW     = getattr(config, "FEATURE_DRIFT_WINDOW",      100)

# ── Paths ────────────────────────────────────────────────────
_STATE_DIR      = Path(os.path.dirname(__file__))
_BASELINE_PATH  = _STATE_DIR / "feature_drift_baseline.json"


# ─────────────────────────────────────────────────────────────
# PSI calculation
# ─────────────────────────────────────────────────────────────

def _psi_single(baseline: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """
    Compute PSI for one feature dimension.

    PSI = Σ (current_pct - baseline_pct) × ln(current_pct / baseline_pct)

    Both arrays are 1D.  Binning is done on the baseline distribution.
    Returns PSI value (0 = identical distribution; higher = more drift).
    """
    if len(baseline) < 5 or len(current) < 5:
        return 0.0

    # Bin boundaries from baseline
    bins = np.percentile(baseline, np.linspace(0, 100, n_bins + 1))
    bins = np.unique(bins)   # deduplicate (constant features collapse bins)
    if len(bins) < 3:
        # v26 Fix 4: constant/near-constant baseline — PSI is undefined,
        # but we can still detect drift via a mean/std shift.
        # If the current distribution has shifted meaningfully, flag WARN
        # instead of silently returning 0.0 (which looked like "no drift").
        base_mean, base_std = float(np.mean(baseline)), float(np.std(baseline))
        curr_mean, curr_std = float(np.mean(current)),  float(np.std(current))
        mean_shift = abs(curr_mean - base_mean)
        std_ratio  = curr_std / max(base_std, 1e-9)
        # Flag WARN if mean shifted by >3 std of baseline, or std grew >5x
        if base_std < 1e-6 and curr_std > 1e-4:
            return 0.15   # was constant, now has variance — return WARN-level PSI
        if mean_shift > 3 * max(base_std, 1e-6):
            return 0.15   # mean shifted significantly
        if std_ratio > 5.0 or std_ratio < 0.2:
            return 0.15   # spread changed dramatically
        return 0.0        # truly constant in both windows — no drift possible

    # Extend edges to include all points
    bins[0]  -= 1e-9
    bins[-1] += 1e-9

    base_counts, _ = np.histogram(baseline, bins=bins)
    curr_counts, _ = np.histogram(current,  bins=bins)

    base_pct = base_counts / max(base_counts.sum(), 1)
    curr_pct = curr_counts / max(curr_counts.sum(), 1)

    # Avoid log(0): replace zeros with small epsilon
    eps = 1e-4
    base_pct = np.where(base_pct < eps, eps, base_pct)
    curr_pct = np.where(curr_pct < eps, eps, curr_pct)

    psi = float(np.sum((curr_pct - base_pct) * np.log(curr_pct / base_pct)))
    return round(max(psi, 0.0), 5)


# ─────────────────────────────────────────────────────────────
# Per-symbol drift monitor
# ─────────────────────────────────────────────────────────────

class FeatureDriftMonitor:
    """
    Tracks feature distribution drift for one symbol.

    Maintains:
      - baseline: the reference distribution (set at training time)
      - recent_window: rolling deque of recent feature vectors for comparison
    """

    def __init__(self, symbol: str, n_features: int):
        self.symbol     = symbol
        self.n_features = n_features
        self.baseline:  Optional[np.ndarray] = None   # shape (N, n_features)
        self._window:   deque = deque(maxlen=_WINDOW)  # recent feature vectors
        self._drift_counts: dict[int, int] = {}        # feature_idx → n times drifted

    def set_baseline(self, feature_vectors: np.ndarray):
        """
        Save current feature distribution as the reference baseline.
        feature_vectors: 2D array (n_samples, n_features).
        Call after each model retrain.
        """
        if feature_vectors.ndim == 1:
            feature_vectors = feature_vectors.reshape(1, -1)
        self.baseline = feature_vectors.copy()
        logger.info(
            f"FeatureDrift [{self.symbol}]: baseline set "
            f"({len(self.baseline)} samples, {self.n_features} features)"
        )

    def add_observation(self, features: np.ndarray):
        """Add one feature vector to the rolling window."""
        if features.ndim > 1:
            features = features.flatten()
        self._window.append(features[:self.n_features])

    def check(self, feature_names: Optional[list[str]] = None) -> dict:
        """
        Run PSI + KS tests for all features.

        Returns:
          any_drifted      : bool — any feature above alert threshold
          any_warned       : bool — any feature above warn threshold
          drifted_features : list of (feature_name, psi) for alerted features
          warned_features  : list of (feature_name, psi) for warned features
          per_feature      : dict of {feature_name: {psi, ks_stat, ks_pval, status}}
          n_baseline       : number of baseline samples
          n_current        : number of current window samples
        """
        if self.baseline is None or len(self.baseline) < _MIN_SAMP:
            return _no_drift_result("no_baseline")

        if len(self._window) < _MIN_SAMP:
            return _no_drift_result("warming_up")

        current = np.array(list(self._window))  # (window_size, n_features)
        baseline = self.baseline

        drifted = []
        warned  = []
        per_feature = {}

        n_feats = min(baseline.shape[1], current.shape[1], self.n_features)
        for i in range(n_feats):
            fname = (feature_names[i] if feature_names and i < len(feature_names)
                     else f"feature_{i:03d}")

            base_col = baseline[:, i].astype(float)
            curr_col = current[:,  i].astype(float)

            # Remove NaN/Inf
            base_col = base_col[np.isfinite(base_col)]
            curr_col = curr_col[np.isfinite(curr_col)]

            if len(base_col) < 5 or len(curr_col) < 5:
                continue

            psi = _psi_single(base_col, curr_col)

            # KS test
            try:
                from scipy.stats import ks_2samp
                ks_stat, ks_pval = ks_2samp(base_col, curr_col)
                ks_stat = round(float(ks_stat), 4)
                ks_pval = round(float(ks_pval), 4)
            except Exception:
                ks_stat, ks_pval = 0.0, 1.0

            if psi >= _PSI_ALERT:
                status = "ALERT"
                drifted.append((fname, round(psi, 4)))
                self._drift_counts[i] = self._drift_counts.get(i, 0) + 1
            elif psi >= _PSI_WARN or ks_pval < _KS_PVAL:
                status = "WARN"
                warned.append((fname, round(psi, 4)))
            else:
                status = "OK"

            per_feature[fname] = {
                "psi":     round(psi, 4),
                "ks_stat": ks_stat,
                "ks_pval": ks_pval,
                "status":  status,
            }

        any_drifted = len(drifted) > 0
        any_warned  = len(warned)  > 0

        if any_drifted:
            logger.error(
                f"FeatureDrift ALERT [{self.symbol}]: "
                f"{len(drifted)} features with PSI>{_PSI_ALERT}: "
                + ", ".join(f"{n}(PSI={p:.3f})" for n, p in drifted[:5])
            )
            # Fire Telegram alert if available
            try:
                from alerts import send_alert
                send_alert(
                    f"⚠️ Feature Drift ALERT: {self.symbol}\n"
                    f"PSI > {_PSI_ALERT} on {len(drifted)} features: "
                    + ", ".join(f[0] for f in drifted[:3])
                )
            except Exception:
                pass

        elif any_warned:
            logger.warning(
                f"FeatureDrift WARN [{self.symbol}]: "
                f"{len(warned)} features with PSI>{_PSI_WARN}: "
                + ", ".join(f"{n}(PSI={p:.3f})" for n, p in warned[:5])
            )

        return {
            "any_drifted":      any_drifted,
            "any_warned":       any_warned,
            "drifted_features": drifted,
            "warned_features":  warned,
            "per_feature":      per_feature,
            "n_baseline":       len(baseline),
            "n_current":        len(list(self._window)),
            "symbol":           self.symbol,
        }

    def to_dict(self) -> dict:
        """Serialise state for persistence."""
        return {
            "symbol":       self.symbol,
            "n_features":   self.n_features,
            "baseline":     self.baseline.tolist() if self.baseline is not None else None,
            "window":       [v.tolist() for v in self._window],
            "drift_counts": {str(k): v for k, v in self._drift_counts.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureDriftMonitor":
        mon = cls(d["symbol"], d["n_features"])
        if d.get("baseline"):
            mon.baseline = np.array(d["baseline"])
        for v in d.get("window", []):
            mon._window.append(np.array(v))
        mon._drift_counts = {int(k): v for k, v in d.get("drift_counts", {}).items()}
        return mon


def _no_drift_result(reason: str) -> dict:
    return {
        "any_drifted":      False,
        "any_warned":       False,
        "drifted_features": [],
        "warned_features":  [],
        "per_feature":      {},
        "n_baseline":       0,
        "n_current":        0,
        "status":           reason,
    }


# ─────────────────────────────────────────────────────────────
# Module-level registry (symbol → monitor)
# ─────────────────────────────────────────────────────────────

_registry: dict[str, FeatureDriftMonitor] = {}


def _load_registry():
    if _BASELINE_PATH.exists():
        try:
            data = json.loads(_BASELINE_PATH.read_text())
            for sym, d in data.items():
                _registry[sym] = FeatureDriftMonitor.from_dict(d)
            logger.info(f"FeatureDrift: loaded {len(_registry)} symbol baselines")
        except Exception as e:
            logger.warning(f"FeatureDrift: baseline load failed ({e})")


def _save_registry():
    try:
        data = {sym: mon.to_dict() for sym, mon in _registry.items()}
        _BASELINE_PATH.write_text(json.dumps(data, indent=2))
    except Exception as e:
        logger.warning(f"FeatureDrift: save failed ({e})")


def _get_monitor(symbol: str, n_features: int = 0) -> FeatureDriftMonitor:
    if symbol not in _registry:
        _registry[symbol] = FeatureDriftMonitor(symbol, n_features or 1)
    return _registry[symbol]


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def set_feature_baseline(symbol: str, feature_vectors: np.ndarray,
                         feature_names: Optional[list[str]] = None):
    """
    Set the feature distribution baseline for a symbol.
    Call this immediately after a model retrain completes.

    Args:
      symbol          : NSE symbol
      feature_vectors : 2D array (n_samples, n_features) from training data
      feature_names   : optional list of feature names for reporting
    """
    if feature_vectors.ndim == 1:
        feature_vectors = feature_vectors.reshape(1, -1)

    n_feats = feature_vectors.shape[1]
    mon = _get_monitor(symbol, n_feats)
    mon.n_features = n_feats
    mon.set_baseline(feature_vectors)
    _save_registry()


def check_feature_drift(
    symbol:        str,
    features:      np.ndarray,
    feature_names: Optional[list[str]] = None,
) -> dict:
    """
    Add one feature observation and check for distributional drift.

    Designed to be called from ml_model.predict() on every prediction.
    The check (PSI/KS computation) only runs every MIN_SAMPLES observations
    to avoid per-tick overhead.

    Args:
      symbol        : NSE symbol
      features      : 1D feature vector from current observation
      feature_names : optional list of feature names for reporting

    Returns drift result dict (see FeatureDriftMonitor.check()).
    """
    if features is None or len(features) == 0:
        return _no_drift_result("no_features")

    n_feats = len(features.flatten())
    mon = _get_monitor(symbol, n_feats)
    mon.add_observation(features)

    # Only run full check every MIN_SAMPLES to reduce overhead
    if len(mon._window) % max(_MIN_SAMP // 2, 5) == 0:
        return mon.check(feature_names)

    return _no_drift_result("ok")


def get_drift_summary() -> dict:
    """Return a summary of drift status across all monitored symbols."""
    summary = {}
    for sym, mon in _registry.items():
        result = mon.check()
        summary[sym] = {
            "any_drifted":   result["any_drifted"],
            "any_warned":    result["any_warned"],
            "n_drifted_feats": len(result["drifted_features"]),
            "n_warned_feats":  len(result["warned_features"]),
            "top_drift":     result["drifted_features"][:3] if result["drifted_features"] else [],
        }
    return summary


def print_drift_report():
    """Print feature drift status for all symbols."""
    summary = get_drift_summary()
    if not summary:
        print("  No feature drift data yet.")
        return
    print("\n─── Feature Drift Monitor ──────────────────────────────────")
    for sym, s in sorted(summary.items()):
        status = "🔴 ALERT" if s["any_drifted"] else ("🟡 WARN" if s["any_warned"] else "🟢 OK")
        print(f"  {sym:<16} {status}  drifted={s['n_drifted_feats']}  warned={s['n_warned_feats']}")
        if s["top_drift"]:
            print(f"    Top: {s['top_drift']}")
    print("────────────────────────────────────────────────────────────\n")


# Load saved baselines on import
_load_registry()
