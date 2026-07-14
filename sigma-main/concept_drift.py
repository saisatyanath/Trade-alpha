"""
concept_drift.py — NIFTY EDGE v17: ML Concept Drift Detection

Problem: ML models trained on historical data degrade when market
regime changes (distribution shift). Without drift detection, a model
may keep generating confident but increasingly wrong predictions for
weeks before offline eval catches it.

Two complementary detectors:
  1. Page-Hinkley Test (PH)
       Designed for gradual drift (slow regime change).
       Monitors the cumulative sum of deviations from a running mean.
       Alert when: PH_t = sum(x_i - mean - delta) > lambda
       Sensitive to sustained mean-shift in prediction errors.
       Ref: Page (1954) — "Continuous inspection schemes"

  2. ADWIN (Adaptive Windowing)
       Designed for abrupt drift (sudden regime change).
       Maintains two windows; compares their means. When they diverge
       beyond a confidence threshold, shrinks the window and raises alarm.
       Ref: Bifet & Gavaldà (2007) — "Learning from time-changing data"

Error metric tracked: binary prediction accuracy
  correct = 1 if sign(prediction) == sign(realised_5d_return) else 0
  error   = 1 - correct   (so higher error = worse model)

Both tests monitor the error series. When either fires:
  1. Set model metadata flag needs_retrain=True
  2. Send Telegram alert
  3. Optionally trigger auto-retrain subprocess

Usage in ml_model.py:
  from concept_drift import DriftMonitor
  _drift = DriftMonitor(symbol)
  
  # In predict():
  pred = _predict_internal(features)
  _drift.record_prediction(pred, features)
  
  # After realised return is known (5 days later):
  _drift.record_outcome(symbol, realised_return)
  
  # After each predict() call:
  if _drift.check():
      logger.warning(f"Drift detected in {symbol} — scheduling retrain")

Config keys:
  DRIFT_PH_DELTA        = 0.005   # PH sensitivity (min shift to detect)
  DRIFT_PH_LAMBDA       = 50.0    # PH alert threshold (cumsum height)
  DRIFT_ADWIN_DELTA     = 0.002   # ADWIN confidence parameter
  DRIFT_MIN_SAMPLES     = 30      # ignore drift before N predictions
  DRIFT_AUTO_RETRAIN    = False   # True = spawn retrain subprocess on drift
"""

import json
import logging
import os
import time
from collections import deque
from datetime import datetime, date
from typing import Optional

import numpy as np

import config

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Page-Hinkley Detector
# ─────────────────────────────────────────────────────────────

class PageHinkley:
    """
    Page-Hinkley test for gradual concept drift.

    Monitors whether the mean of the error stream is drifting upward.
    Raises alarm when PH statistic exceeds lambda threshold.

    Parameters:
      delta  : minimum amplitude of change to detect (sensitivity)
      lambda : detection threshold (higher = less sensitive, fewer FP)
    """

    def __init__(self, delta: float = 0.005, lam: float = 50.0):
        self.delta   = delta
        self.lam     = lam
        self.reset()

    def reset(self):
        self.n       = 0
        self.x_sum   = 0.0
        self.ph_pos  = 0.0   # monitors upward drift (error increase)
        self.ph_neg  = 0.0   # monitors downward drift (error decrease)
        self.detected_pos = False
        self.detected_neg = False

    def update(self, x: float) -> bool:
        """
        Add one observation. Returns True if drift detected.
        x should be the error value (higher = worse prediction).
        """
        self.n      += 1
        self.x_sum  += x
        mean_t       = self.x_sum / self.n

        # PH statistic: cumulative sum of (x - mean - delta)
        self.ph_pos  = max(0.0, self.ph_pos + (x - mean_t - self.delta))
        self.ph_neg  = max(0.0, self.ph_neg - (x - mean_t + self.delta))

        self.detected_pos = self.ph_pos > self.lam
        self.detected_neg = self.ph_neg > self.lam
        return self.detected_pos or self.detected_neg

    @property
    def drift_detected(self) -> bool:
        return self.detected_pos or self.detected_neg

    @property
    def direction(self) -> str:
        if self.detected_pos:
            return "degrading"    # error increasing = model getting worse
        if self.detected_neg:
            return "improving"    # error decreasing (unusual but track it)
        return "stable"


# ─────────────────────────────────────────────────────────────
# ADWIN Detector
# ─────────────────────────────────────────────────────────────

class ADWIN:
    """
    Adaptive Windowing (ADWIN) drift detector.

    Maintains a sliding window of recent error observations.
    Splits the window into two halves and tests if their means
    differ significantly. If so, shrinks the window (removing old data)
    and raises an alarm.

    This is a simplified implementation of Bifet & Gavaldà (2007).
    Full implementation would use geometric histogram binning; here
    we use a fixed min-window split for tractability.

    Parameters:
      delta     : confidence parameter (lower = more sensitive)
      min_window: minimum window size before splitting
    """

    def __init__(self, delta: float = 0.002, min_window: int = 20):
        self.delta      = delta
        self.min_window = min_window
        self.window     = deque()
        self._drift     = False

    def reset(self):
        self.window.clear()
        self._drift = False

    def update(self, x: float) -> bool:
        """
        Add one observation. Returns True if drift detected.
        """
        self.window.append(x)
        self._drift = False

        n = len(self.window)
        if n < self.min_window * 2:
            return False

        arr = np.array(self.window)

        # Test all possible splits; look for the most significant change
        best_eps = 0.0
        best_split = -1

        for split in range(self.min_window, n - self.min_window):
            w0 = arr[:split]
            w1 = arr[split:]
            n0, n1 = len(w0), len(w1)
            m0, m1 = np.mean(w0), np.mean(w1)

            # ADWIN epsilon bound
            m   = n0 + n1
            eps = np.sqrt((1.0 / (2 * min(n0, n1))) * np.log(4 * m / self.delta))

            if abs(m0 - m1) >= eps and eps > best_eps:
                best_eps   = eps
                best_split = split

        if best_split > 0:
            # Drift detected — shrink window to the newer half
            arr_list = list(arr)
            self.window = deque(arr_list[best_split:])
            self._drift = True
            logger.debug(
                f"ADWIN: drift at split={best_split}/{n}, "
                f"Δmean={np.mean(arr[:best_split]):.3f}→{np.mean(arr[best_split:]):.3f}"
            )

        return self._drift

    @property
    def drift_detected(self) -> bool:
        return self._drift

    @property
    def window_size(self) -> int:
        return len(self.window)


# ─────────────────────────────────────────────────────────────
# Prediction Buffer (links predictions to outcomes 5 days later)
# ─────────────────────────────────────────────────────────────

class _PredictionBuffer:
    """
    FIFO buffer linking predictions to their 5-day outcomes.
    Entries: {pred_direction: +1/-1, timestamp, features_hash, resolved: bool}
    """

    def __init__(self, horizon_bars: int = 5):
        self.horizon = horizon_bars
        self._buffer = deque(maxlen=500)
        self._errors: list[float] = []

    def add(self, pred: float, timestamp: float = None):
        """Record a new prediction."""
        self._buffer.append({
            "pred":      pred,
            "direction": 1 if pred > 0 else -1,
            "ts":        timestamp or time.time(),
            "outcome":   None,
        })

    def resolve(self, realised_return: float) -> Optional[float]:
        """
        Resolve the oldest unresolved prediction with the given realised return.
        Returns the error (0 or 1) if resolved, None if buffer is empty.
        """
        for entry in self._buffer:
            if entry["outcome"] is None:
                actual_direction = 1 if realised_return > 0 else -1
                correct = (entry["direction"] == actual_direction)
                error   = 0.0 if correct else 1.0
                entry["outcome"] = error
                self._errors.append(error)
                return error
        return None

    @property
    def errors(self) -> list[float]:
        return self._errors

    @property
    def recent_accuracy(self) -> float:
        if not self._errors:
            return 1.0
        recent = self._errors[-50:]
        return 1.0 - float(np.mean(recent))


# ─────────────────────────────────────────────────────────────
# Drift Monitor — combines PH + ADWIN
# ─────────────────────────────────────────────────────────────

class DriftMonitor:
    """
    Combined Page-Hinkley + ADWIN drift monitor for one ML model.

    Instantiate once per symbol in ml_model.py:
      _drift_monitors: dict[str, DriftMonitor] = {}
      monitor = _drift_monitors.setdefault(symbol, DriftMonitor(symbol))

    Then in predict():
      monitor.record_prediction(pred_value)

    And when 5-day return is known:
      monitor.record_outcome(realised_return)
    """

    def __init__(
        self,
        symbol:        str,
        ph_delta:      float = None,
        ph_lambda:     float = None,
        adwin_delta:   float = None,
        min_samples:   int   = None,
    ):
        self.symbol = symbol

        ph_d   = ph_delta   or _cfg("DRIFT_PH_DELTA",   0.005)
        ph_l   = ph_lambda  or _cfg("DRIFT_PH_LAMBDA",  50.0)
        adwin_d= adwin_delta or _cfg("DRIFT_ADWIN_DELTA", 0.002)

        self.min_samples = min_samples or _cfg("DRIFT_MIN_SAMPLES", 30)

        self.ph      = PageHinkley(delta=ph_d, lam=ph_l)
        self.adwin   = ADWIN(delta=adwin_d)
        self.buffer  = _PredictionBuffer()

        self.n_predictions = 0
        self.n_drifts      = 0
        self.last_drift_ts: Optional[float] = None

        # Metadata path
        self._meta_dir = os.path.join(
            os.path.dirname(__file__), "models"
        )
        os.makedirs(self._meta_dir, exist_ok=True)

    def record_prediction(self, pred_value: float):
        """Call this every time predict() generates a signal."""
        self.buffer.add(pred_value)
        self.n_predictions += 1

    def record_outcome(self, realised_return: float) -> Optional[float]:
        """
        Call this when the 5-day return for the oldest prediction is known.
        Returns the error value (0=correct, 1=wrong) or None.
        """
        error = self.buffer.resolve(realised_return)
        if error is None:
            return None

        if self.n_predictions < self.min_samples:
            return error   # not enough data to make drift calls

        # Feed both detectors
        ph_fired    = self.ph.update(error)
        adwin_fired = self.adwin.update(error)

        if ph_fired or adwin_fired:
            self._on_drift_detected(ph_fired, adwin_fired)

        return error

    def check(self) -> bool:
        """Returns True if either detector has fired since last reset."""
        return self.ph.drift_detected or self.adwin.drift_detected

    def recent_accuracy(self) -> float:
        return self.buffer.recent_accuracy

    def _on_drift_detected(self, ph_fired: bool, adwin_fired: bool):
        """Handle drift: flag model, alert, optionally retrain."""
        self.n_drifts     += 1
        self.last_drift_ts = time.time()

        detectors = []
        if ph_fired:    detectors.append(f"Page-Hinkley ({self.ph.direction})")
        if adwin_fired: detectors.append("ADWIN")

        acc = self.buffer.recent_accuracy
        msg = (
            f"🤖 CONCEPT DRIFT DETECTED [{self.symbol}]\n"
            f"  Detector(s): {', '.join(detectors)}\n"
            f"  Recent accuracy: {acc:.1%} (last 50 predictions)\n"
            f"  Total predictions: {self.n_predictions}\n"
            f"  Total drift events: {self.n_drifts}\n"
            f"  Action: model flagged for retrain"
        )
        logger.warning(msg)

        # Flag model metadata
        self._flag_needs_retrain(detectors, acc)

        # Telegram alert
        try:
            from alerts import alert
            alert(msg)
        except Exception as _e:
            logger.debug(f"Alert failed (non-fatal): {_e}")

        # Auto-retrain if enabled
        if _cfg("DRIFT_AUTO_RETRAIN", False):
            self._trigger_retrain()

        # Reset detectors after firing (avoid duplicate alerts)
        self.ph.reset()
        self.adwin.reset()

    def _flag_needs_retrain(self, detectors: list, accuracy: float):
        """Write needs_retrain=True to model metadata JSON."""
        meta_path = os.path.join(self._meta_dir, f"{self.symbol}_meta.json")
        try:
            meta = {}
            if os.path.exists(meta_path):
                with open(meta_path) as f:
                    meta = json.load(f)
            meta["needs_retrain"]    = True
            meta["drift_detected_at"]= datetime.now().isoformat()
            meta["drift_detectors"]  = detectors
            meta["drift_accuracy"]   = round(accuracy, 4)
            meta["n_drifts"]         = self.n_drifts
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)
            logger.info(f"Drift: flagged {self.symbol} meta needs_retrain=True")
        except Exception as e:
            logger.error(f"Drift: could not write meta for {self.symbol}: {e}")

    def _trigger_retrain(self):
        """Launch ml_trainer.py as a subprocess, respecting DRIFT_MAX_RETRAINS_PER_DAY cap."""
        import subprocess
        import sys
        from datetime import date as _date

        # Enforce daily retrain cap (config.DRIFT_MAX_RETRAINS_PER_DAY)
        max_retrains = _cfg("DRIFT_MAX_RETRAINS_PER_DAY", 2)
        today = _date.today().isoformat()
        retrain_log = os.path.join(os.path.dirname(__file__), "logs", "retrain_count.json")
        try:
            os.makedirs(os.path.dirname(retrain_log), exist_ok=True)
            counts: dict = {}
            if os.path.exists(retrain_log):
                with open(retrain_log) as _f:
                    counts = json.load(_f)
            # Reset counter on new day
            if counts.get("date") != today:
                counts = {"date": today, "count": 0}
            if counts["count"] >= max_retrains:
                logger.info(
                    f"Drift: retrain cap reached ({counts['count']}/{max_retrains}) for today. "                    f"Skipping auto-retrain for {self.symbol}."
                )
                return
            counts["count"] += 1
            with open(retrain_log, "w") as _f:
                json.dump(counts, _f)
        except Exception as _cap_err:
            logger.debug(f"Retrain cap check failed (non-fatal): {_cap_err}")

        try:
            trainer = os.path.join(os.path.dirname(__file__), "ml_trainer.py")
            cmd = [sys.executable, trainer, "--symbols", self.symbol, "--quiet"]
            subprocess.Popen(cmd, start_new_session=True)
            logger.info(f"Drift auto-retrain launched for {self.symbol}: {' '.join(cmd)}")
        except Exception as e:
            logger.error(f"Drift: auto-retrain launch failed for {self.symbol}: {e}")

    def status(self) -> dict:
        return {
            "symbol":          self.symbol,
            "n_predictions":   self.n_predictions,
            "n_drifts":        self.n_drifts,
            "recent_accuracy": round(self.buffer.recent_accuracy, 4),
            "ph_stat_pos":     round(self.ph.ph_pos, 3),
            "ph_stat_neg":     round(self.ph.ph_neg, 3),
            "adwin_window":    self.adwin.window_size,
            "drift_active":    self.check(),
            "last_drift":      (
                datetime.fromtimestamp(self.last_drift_ts).isoformat()
                if self.last_drift_ts else None
            ),
        }


# ─────────────────────────────────────────────────────────────
# Module-level registry (one monitor per symbol)
# ─────────────────────────────────────────────────────────────

_monitors: dict[str, DriftMonitor] = {}


def get_monitor(symbol: str) -> DriftMonitor:
    """Get or create a DriftMonitor for the given symbol."""
    if symbol not in _monitors:
        _monitors[symbol] = DriftMonitor(symbol)
    return _monitors[symbol]


def all_drift_statuses() -> list[dict]:
    """Return status dicts for all active monitors."""
    return [m.status() for m in _monitors.values()]


def symbols_needing_retrain() -> list[str]:
    """Return symbols where drift was detected and retrain is flagged."""
    return [s for s, m in _monitors.items() if m.check()]


# ─────────────────────────────────────────────────────────────
# Config helper
# ─────────────────────────────────────────────────────────────

def _cfg(key: str, default):
    return getattr(config, key, default)
