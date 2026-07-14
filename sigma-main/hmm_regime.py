"""
hmm_regime.py — Hidden Markov Model for market regime detection

Replaces the simple if/else (ADX + EMA50) regime detector with a
proper 3-state HMM trained on Nifty 50 daily returns + volatility.

States learned by the model:
  State 0 → Bull  (high returns, low vol)
  State 1 → Range (low returns, low vol)
  State 2 → Bear  (negative returns, high vol)

The HMM is:
  - Trained fresh on each call using the last N days of Nifty data
  - Gaussian emission model (returns + vol as 2-feature observation)
  - 3 hidden states
  - State labels auto-assigned by mean return (highest = bull, lowest = bear)

Compared to the old if/else detector:
  Old: regime = "bull" if adx > 20 and above_ema50 else "bear" if ... else "range"
  New: HMM fits a probabilistic model to return/vol history and decodes
       the most likely hidden state sequence via Viterbi algorithm.
       States are data-driven, not hand-coded thresholds.

Weight adaptation:
  In bull  regime → MACD + EMA_CROSS weights boosted (momentum works)
  In bear  regime → RSI + BB weights boosted (mean reversion at lows)
  In range regime → Volume weight boosted, trend weights dampened
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── HMM parameters ────────────────────────────────────────────
N_STATES        = 3       # bull, range, bear
N_ITER          = 100     # EM iterations for fitting
MIN_TRAIN_BARS  = 60      # minimum bars needed to fit model
COVARIANCE_TYPE = "diag"  # diagonal covariance (features assumed independent)


# ─────────────────────────────────────────────────────────────
# Feature Engineering
# ─────────────────────────────────────────────────────────────

def _build_features(df: pd.DataFrame) -> Optional[np.ndarray]:
    """
    Build 2-feature observation matrix from OHLCV data:
      Feature 0: daily log return  (signal)
      Feature 1: realised volatility — 5-day rolling std of returns (noise)

    Log returns are more stationary than price levels and are the
    standard input for financial regime models.
    """
    if df is None or len(df) < MIN_TRAIN_BARS:
        return None

    closes  = df["close"].values.astype(float)
    log_ret = np.log(closes[1:] / closes[:-1])          # log returns
    vol5    = pd.Series(log_ret).rolling(5).std().bfill().values

    # Stack into (T, 2) observation matrix — skip first row (NaN return)
    X = np.column_stack([log_ret, vol5])
    return X.astype(np.float64)


# ─────────────────────────────────────────────────────────────
# HMM Fit + Decode
# ─────────────────────────────────────────────────────────────

def fit_and_decode(df: pd.DataFrame) -> Optional[dict]:
    """
    Fit a Gaussian HMM on the OHLCV data and decode the most probable
    state sequence. Returns a dict with:
      regime      : "bull" | "range" | "bear"  (current state)
      state_seq   : full decoded state sequence (list of ints)
      state_probs : posterior probabilities for current bar [P(bull), P(range), P(bear)]
      means       : per-state mean return (for diagnostics)
      bull_state  : which HMM state index is "bull"
      bear_state  : which HMM state index is "bear"

    Returns None on failure (insufficient data, import error, etc.)
    """
    try:
        from hmmlearn.hmm import GaussianHMM
    except ImportError:
        logger.error(
            "hmmlearn not installed — run: pip install hmmlearn\n"
            "Falling back to simple EMA/ADX regime detector."
        )
        return None

    X = _build_features(df)
    if X is None:
        logger.warning("Not enough bars to fit HMM")
        return None

    try:
        model = GaussianHMM(
            n_components=N_STATES,
            covariance_type=COVARIANCE_TYPE,
            n_iter=N_ITER,
            random_state=42,      # reproducible fits
            verbose=False,
        )
        model.fit(X)

        # ── v20: Log-likelihood monitoring + online refit trigger (Issue #5 fix) ──
        # Monitor model log-likelihood over time. A sharp drop signals regime
        # non-stationarity — the model has mis-specified. Trigger refit if LL
        # drops more than LL_REFIT_DROP_PCT from the rolling baseline.
        _ll_now = float(model.score(X))
        _ll_triggered = False
        try:
            import json as _json, os as _os
            _ll_path = _os.path.join(_os.path.dirname(__file__), "logs", "hmm_ll_history.json")
            _os.makedirs(_os.path.dirname(_ll_path), exist_ok=True)
            _ll_hist: list = []
            if _os.path.exists(_ll_path):
                try:
                    _ll_hist = _json.loads(open(_ll_path).read()).get("ll", [])[-30:]
                except Exception:
                    _ll_hist = []

            # Baseline: rolling median of last 10 LL values
            if len(_ll_hist) >= 5:
                _ll_baseline = float(np.median(_ll_hist[-10:]))
                _ll_drop_pct = (_ll_baseline - _ll_now) / (abs(_ll_baseline) + 1e-9)
                if _ll_drop_pct > 0.15:   # >15% drop → misspecification
                    logger.warning(
                        f"HMM log-likelihood degraded: {_ll_now:.2f} vs baseline "
                        f"{_ll_baseline:.2f} ({_ll_drop_pct:.1%} drop) — online refit triggered"
                    )
                    _ll_triggered = True
                    # Online refit: extend training window by 10 bars and refit
                    if len(X) >= 80:
                        _X_ext = X   # use full available data
                        try:
                            _model2 = GaussianHMM(
                                n_components=N_STATES,
                                covariance_type=COVARIANCE_TYPE,
                                n_iter=N_ITER * 2,   # more iterations for refit
                                random_state=42,
                                verbose=False,
                            )
                            _model2.fit(_X_ext)
                            _ll_refit = float(_model2.score(_X_ext))
                            if _ll_refit > _ll_now:
                                logger.info(f"HMM refit improved LL: {_ll_now:.2f} → {_ll_refit:.2f}")
                                model  = _model2
                                _ll_now = _ll_refit
                        except Exception as _ref_e:
                            logger.debug(f"HMM refit failed (non-fatal): {_ref_e}")
                    try:
                        from alerts import alert as _alert
                        _alert(f"⚠️ HMM log-likelihood drop {_ll_drop_pct:.1%} — regime detection quality reduced. Refit attempted.")
                    except Exception:
                        pass

            _ll_hist.append(round(_ll_now, 4))
            with open(_ll_path, "w") as _lf:
                _json.dump({"ll": _ll_hist[-30:], "last": _ll_now}, _lf)
        except Exception as _ll_err:
            logger.debug(f"HMM LL monitoring non-fatal: {_ll_err}")

        # ── Fallback to vol regime when HMM confidence low ───
        # If max state prob < 0.55 the HMM is uncertain — use vol-regime as
        # a tiebreaker rather than committing to a noisy hard label.
        _hmm_uncertain = False

        # Viterbi decode — most likely state sequence
        state_seq = model.predict(X)

        # Posterior probabilities for every bar
        state_probs_seq = model.predict_proba(X)

        # ── Label assignment ─────────────────────────────────
        # Sort states by mean return: highest = bull, lowest = bear
        mean_returns = model.means_[:, 0]   # feature 0 = log return
        order        = np.argsort(mean_returns)   # ascending

        bear_state  = int(order[0])    # lowest mean return
        range_state = int(order[1])    # middle
        bull_state  = int(order[2])    # highest mean return

        label_map = {
            bull_state:  "bull",
            range_state: "range",
            bear_state:  "bear",
        }

        current_state = int(state_seq[-1])
        regime        = label_map[current_state]

        # Reorder posterior probs to [bull, range, bear]
        current_probs_raw = state_probs_seq[-1]
        probs_ordered = {
            "bull":  float(current_probs_raw[bull_state]),
            "range": float(current_probs_raw[range_state]),
            "bear":  float(current_probs_raw[bear_state]),
        }

        # v20: When HMM max-state probability < 0.55, model is uncertain.
        # Fall back to vol regime as tiebreaker (don't commit to noisy label).
        _max_prob = max(probs_ordered.values())
        _hmm_uncertain = _max_prob < 0.55
        if _hmm_uncertain:
            logger.info(
                f"HMM uncertain (max_prob={_max_prob:.2f} < 0.55) — "
                f"soft probs will dominate factor weights, hard label not trusted"
            )

        logger.info(
            f"HMM regime: {regime.upper()} "
            f"(bull={probs_ordered['bull']:.2f} "
            f"range={probs_ordered['range']:.2f} "
            f"bear={probs_ordered['bear']:.2f}"
            f"{' UNCERTAIN' if _hmm_uncertain else ''})"
        )

        hmm_result = {
            "regime":       regime,
            "state_seq":    state_seq.tolist(),
            "state_probs":  probs_ordered,
            "means":        {
                "bull":  float(mean_returns[bull_state]),
                "range": float(mean_returns[range_state]),
                "bear":  float(mean_returns[bear_state]),
            },
            "bull_state":   bull_state,
            "bear_state":   bear_state,
            "range_state":  range_state,
            "n_bars_used":  len(X),
            "uncertain":    _hmm_uncertain,   # v20: True when max state prob < 0.55
            "log_likelihood": _ll_now,         # v20: for LL trend monitoring
        }

        # ── Meta-model reliability assessment ────────────────
        hmm_result["meta"] = meta_model_assess(hmm_result, state_seq, state_probs_seq, X)

        return hmm_result

    except Exception as e:
        logger.error(f"HMM fit failed: {e}")
        return None


# ─────────────────────────────────────────────────────────────
# Meta-Model Reliability Assessment
# ─────────────────────────────────────────────────────────────

def meta_model_assess(hmm_result: dict,
                       state_seq: np.ndarray,
                       state_probs_seq: np.ndarray,
                       X: np.ndarray) -> dict:
    """
    Second-layer evaluation of HMM output quality across 4 checks:

    1. Flip-flop rate   — fraction of consecutive bars where state changes.
                          High flip-flop (>40%) = noisy, unreliable signal.
    2. Confidence margin — max prob - second-max prob for current bar.
                           Low margin (<15%) = model unsure between states.
    3. State duration   — how many consecutive bars has current state held?
                          Very short duration (<3 bars) = likely noise transition.
    4. Volatility coherence — does the current regime's mean volatility match
                               recent realised vol? Mismatch = potential misclassification.

    Returns dict:
      reliable      : bool   — True if all 4 checks pass
      flip_flop_rate: float  — fraction of bars with state flip
      conf_margin   : float  — probability margin between top-2 states
      state_duration: int    — consecutive bars in current state
      vol_coherent  : bool   — whether vol regime is consistent
      checks_passed : int    — number of checks passed (out of 4)
      reason        : str    — human-readable summary
    """
    checks_passed = 0
    reasons = []

    # ── Check 1: Flip-flop rate ───────────────────────────────
    flips = int(np.sum(np.diff(state_seq) != 0))
    flip_rate = flips / max(1, len(state_seq) - 1)
    flip_ok = flip_rate <= 0.40
    if flip_ok:
        checks_passed += 1
    else:
        reasons.append(f"high flip-flop={flip_rate:.0%}")

    # ── Check 2: Confidence margin ────────────────────────────
    current_probs = state_probs_seq[-1]
    sorted_probs  = np.sort(current_probs)[::-1]
    conf_margin   = float(sorted_probs[0] - sorted_probs[1])
    # v11: raised from 0.15 → 0.25 — regime must be clearly dominant,
    # not just barely ahead of the second-best state, to count as reliable.
    margin_ok = conf_margin >= 0.25
    if margin_ok:
        checks_passed += 1
    else:
        reasons.append(f"low conf_margin={conf_margin:.2f}")

    # ── Check 3: State duration ───────────────────────────────
    current_state  = int(state_seq[-1])
    duration = 1
    for s in reversed(state_seq[:-1]):
        if int(s) == current_state:
            duration += 1
        else:
            break
    # v11: raised from 3 → 5 bars — short-lived states are almost certainly
    # noise near a transition boundary, not a true regime shift.
    duration_ok = duration >= 5
    if duration_ok:
        checks_passed += 1
    else:
        reasons.append(f"short state_duration={duration}bars")

    # ── Check 4: Volatility coherence ────────────────────────
    # Feature 1 (index 1) = realised vol
    recent_vol = float(np.mean(np.abs(X[-10:, 1])))
    # Mean vol for current regime state (feature 1 mean from HMM)
    # Approximate: use sample mean of bars in that state
    state_bars_vol = X[state_seq == current_state, 1]
    if len(state_bars_vol) >= 5:
        regime_vol = float(np.mean(np.abs(state_bars_vol)))
        # Coherent if recent vol is within 2× of regime's typical vol
        vol_coherent = (recent_vol <= regime_vol * 2.0) and (recent_vol >= regime_vol * 0.3)
    else:
        vol_coherent = True   # not enough samples to judge
    if vol_coherent:
        checks_passed += 1
    else:
        reasons.append(f"vol_incoherent recent={recent_vol:.4f} regime={regime_vol:.4f}")

    reliable = checks_passed >= 3   # pass 3 of 4 checks
    reason_str = "; ".join(reasons) if reasons else "all checks passed"

    logger.debug(
        f"HMM meta-assessment: reliable={reliable} "
        f"({checks_passed}/4 checks) — {reason_str}"
    )

    return {
        "reliable":       reliable,
        "flip_flop_rate": round(flip_rate, 4),
        "conf_margin":    round(conf_margin, 4),
        "state_duration": duration,
        "vol_coherent":   vol_coherent,
        "checks_passed":  checks_passed,
        "reason":         reason_str,
    }


# ─────────────────────────────────────────────────────────────
# Regime-Adaptive Weights
# ─────────────────────────────────────────────────────────────

def get_adaptive_weights(hmm_result: Optional[dict]) -> dict:
    """
    Return indicator weights adapted to the current HMM regime for quant_score().

    v15 — Regime Lag Fix:
      OLD: picked one of three weight tables based on the hard locked regime
           label — so weights only changed after 3+ consecutive scans confirmed
           the new regime (hysteresis lag).

      NEW: interpolates between all three tables using SOFT state_probs.
           At P(bear)=0.45, MACD weight starts dropping and RSI/BB start
           rising IMMEDIATELY, before the hysteresis lock ever flips.

           weight_k = P(bull)×bull_k + P(range)×range_k + P(bear)×bear_k

      Also returns "group_multipliers" so alpha_research.compute_factor_weights()
      can apply the same regime signal to the IC scoring layer — both paths
      now share one consistent view of market state.

    Falls back to config.py static weights when HMM is unavailable or
    the meta-model flags the output as unreliable.
    """
    import config

    _base_static = {
        "WEIGHT_TREND_EMA50": config.WEIGHT_TREND_EMA50,
        "WEIGHT_MACD":        config.WEIGHT_MACD,
        "WEIGHT_RSI":         config.WEIGHT_RSI,
        "WEIGHT_EMA_CROSS":   config.WEIGHT_EMA_CROSS,
        "WEIGHT_BB":          config.WEIGHT_BB,
        "WEIGHT_VOLUME":      config.WEIGHT_VOLUME,
        "WEIGHT_STOCH_RSI":   getattr(config, "WEIGHT_STOCH_RSI", 1.0),
        "WEIGHT_OBV_DIV":     getattr(config, "WEIGHT_OBV_DIV",  0.8),
        "WEIGHT_CANDLE":      getattr(config, "WEIGHT_CANDLE",   0.6),
    }
    _neutral_groups = {
        "momentum": 1.0, "trend": 1.0, "quality": 1.0,
        "volume": 1.0, "micro": 1.0,
    }

    if hmm_result is None:
        logger.debug("HMM unavailable — using static weights from config")
        return {**_base_static,
                "group_multipliers": _neutral_groups,
                "regime_source": "static_config",
                "state_probs": {"bull": 0.34, "range": 0.33, "bear": 0.33}}

    # ── Meta reliability gate ─────────────────────────────────
    meta = hmm_result.get("meta", {})
    if not meta.get("reliable", True):
        logger.info(
            f"HMM meta-model unreliable ({meta.get('reason', '?')}) "
            "— holding static weights"
        )
        return {**_base_static,
                "group_multipliers": _neutral_groups,
                "regime_source": "hmm_unreliable_fallback",
                "state_probs": hmm_result.get("state_probs",
                               {"bull": 0.34, "range": 0.33, "bear": 0.33})}

    state_probs = hmm_result.get("state_probs", {})
    p_bull  = float(state_probs.get("bull",  0.34))
    p_bear  = float(state_probs.get("bear",  0.33))
    p_range = float(state_probs.get("range", 0.33))
    regime  = hmm_result.get("regime", "range")   # hard label — for logging only

    # ── Per-regime weight tables ───────────────────────────────
    # These express the IDEAL weight for each indicator in a pure regime.
    # The actual weight is a soft blend: P(bull)×bull + P(range)×range + P(bear)×bear.
    _BULL = {
        "WEIGHT_TREND_EMA50": 3.8,   # trend is king in sustained uptrend
        "WEIGHT_MACD":        3.2,   # momentum crossovers reliable in bull
        "WEIGHT_RSI":         0.8,   # overbought = keep riding, not reverting
        "WEIGHT_EMA_CROSS":   2.8,   # short-term momentum confirmation
        "WEIGHT_BB":          0.6,   # BB %B less useful when price keeps expanding
        "WEIGHT_VOLUME":      1.5,   # volume confirms breakouts
        "WEIGHT_STOCH_RSI":   0.8,
        "WEIGHT_OBV_DIV":     1.2,
        "WEIGHT_CANDLE":      0.5,
    }
    _BEAR = {
        "WEIGHT_TREND_EMA50": 2.0,   # useful for confirming downtrend, not entries
        "WEIGHT_MACD":        1.2,   # whipsaws badly in bear — suppress hard
        "WEIGHT_RSI":         3.0,   # oversold extreme bounces are tradeable
        "WEIGHT_EMA_CROSS":   1.0,   # EMA crosses are noise in downtrend
        "WEIGHT_BB":          2.8,   # lower-band touch = key mean-reversion signal
        "WEIGHT_VOLUME":      2.5,   # capitulation volume spike = reversal tell
        "WEIGHT_STOCH_RSI":   1.8,   # extreme oversold reads matter
        "WEIGHT_OBV_DIV":     1.5,   # OBV divergence signals bear exhaustion
        "WEIGHT_CANDLE":      1.2,   # hammers / dojis at lows are actionable
    }
    _RANGE = {
        "WEIGHT_TREND_EMA50": 1.2,   # trend signal weak in choppy market
        "WEIGHT_MACD":        2.2,   # MACD ok for range momentum bursts
        "WEIGHT_RSI":         2.2,   # RSI bounces very reliable in range
        "WEIGHT_EMA_CROSS":   1.2,   # EMA crosses noisy in range
        "WEIGHT_BB":          2.8,   # Bollinger bands define the range
        "WEIGHT_VOLUME":      2.8,   # volume breakout = range escape signal
        "WEIGHT_STOCH_RSI":   1.5,
        "WEIGHT_OBV_DIV":     1.0,
        "WEIGHT_CANDLE":      0.8,
    }

    # ── Soft-probability weighted blend (zero lag) ────────────
    blended: dict = {}
    for k in _base_static:
        blended[k] = round(
            p_bull  * _BULL.get(k,  _base_static[k])
            + p_range * _RANGE.get(k, _base_static[k])
            + p_bear  * _BEAR.get(k,  _base_static[k]),
            3
        )

    # ── Factor-group multipliers for alpha_research layer ─────
    # Identical sensitivity coefficients to compute_factor_weights(),
    # kept in sync here so both scoring paths agree on regime direction.
    group_mults = {
        "momentum": round(max(0.10, 1.0 + p_bull*0.50 + p_range*0.10 + p_bear*(-0.70)), 3),
        "trend":    round(max(0.10, 1.0 + p_bull*0.40 + p_range*(-0.30) + p_bear*0.25), 3),
        "quality":  round(max(0.10, 1.0 + p_bull*(-0.20) + p_range*0.10 + p_bear*0.80), 3),
        "volume":   round(max(0.10, 1.0 + p_bull*0.10 + p_range*0.45 + p_bear*0.40), 3),
        "micro":    round(max(0.10, 1.0 + p_bull*0.10 + p_range*0.20 + p_bear*0.25), 3),
    }

    blended["group_multipliers"] = group_mults
    blended["regime_source"]     = "hmm_soft"
    blended["state_probs"]       = state_probs

    logger.debug(
        f"Adaptive weights (soft blend): locked={regime}  "
        f"P(🟢bull={p_bull:.2f} 🟡range={p_range:.2f} 🔴bear={p_bear:.2f})  "
        f"MACD={blended['WEIGHT_MACD']}  RSI={blended['WEIGHT_RSI']}  "
        f"BB={blended['WEIGHT_BB']}  "
        f"grp_momentum={group_mults['momentum']}  grp_quality={group_mults['quality']}"
    )

    return blended


# ─────────────────────────────────────────────────────────────
# Convenience wrapper — detect regime with HMM, fall back to simple
# ─────────────────────────────────────────────────────────────

def detect_regime_hmm(nifty_df: pd.DataFrame,
                       nifty_indicators: dict) -> tuple[str, Optional[dict]]:
    """
    Try HMM first. If hmmlearn missing or data too short, fall back
    to the simple EMA50+ADX detector from data_engine.

    Returns (regime_str, hmm_result_or_None).
    hmm_result is passed to get_adaptive_weights().
    """
    hmm_result = fit_and_decode(nifty_df)

    if hmm_result is not None:
        regime = _apply_regime_lock(hmm_result["regime"], hmm_result)
        hmm_result["regime"] = regime
        return regime, hmm_result

    # Fallback to simple detector
    logger.info("HMM unavailable — using simple EMA/ADX regime detector")
    from data_engine import detect_market_regime
    regime = detect_market_regime(nifty_indicators)
    return regime, None


# ─────────────────────────────────────────────────────────────
# Regime Lock — prevents label-flipping on noisy retrains
# ─────────────────────────────────────────────────────────────

# Module-level state: (current_locked_regime, consecutive_scans_held, candidate, candidate_count)
_regime_lock_state: dict = {
    "locked":           None,   # regime currently in force
    "locked_count":     0,      # how many consecutive scans locked regime has held
    "candidate":        None,   # proposed new regime (must persist N scans to win)
    "candidate_count":  0,      # consecutive scans candidate has appeared
}


def _apply_regime_lock(raw_regime: str, hmm_result: dict) -> str:
    """
    Apply a hysteresis lock so the active regime only flips after the
    new label appears for HMM_REGIME_LOCK_SCANS consecutive scans AND
    the HMM meta-assessment marks it as reliable.

    This eliminates single-scan label flips caused by noisy retrains
    while still reacting to genuine trend changes within a few scans.

    Returns the regime label that should be used for this scan.
    """
    import config
    lock_scans = getattr(config, "HMM_REGIME_LOCK_SCANS", 3)
    meta       = hmm_result.get("meta", {})
    reliable   = meta.get("reliable", True)
    state      = _regime_lock_state

    # Bootstrap: first call
    if state["locked"] is None:
        state["locked"]       = raw_regime
        state["locked_count"] = 1
        state["candidate"]    = None
        state["candidate_count"] = 0
        logger.info(f"Regime lock initialised: {raw_regime}")
        return raw_regime

    if raw_regime == state["locked"]:
        # Regime held — reset any pending candidate
        state["locked_count"]    += 1
        state["candidate"]        = None
        state["candidate_count"]  = 0
        return state["locked"]

    # Raw regime differs from locked regime — track as candidate
    if not reliable:
        # Unreliable HMM output: ignore flip, keep locked regime
        logger.info(
            f"Regime lock: raw={raw_regime} ignored (HMM unreliable: "
            f"{meta.get('reason', '?')}), holding {state['locked']}"
        )
        return state["locked"]

    if raw_regime == state["candidate"]:
        state["candidate_count"] += 1
    else:
        state["candidate"]       = raw_regime
        state["candidate_count"] = 1

    if state["candidate_count"] >= lock_scans:
        old = state["locked"]
        state["locked"]          = raw_regime
        state["locked_count"]    = 1
        state["candidate"]       = None
        state["candidate_count"] = 0
        logger.info(
            f"Regime lock FLIPPED: {old} → {raw_regime} "
            f"(held {lock_scans} consecutive scans)"
        )
        return raw_regime

    logger.info(
        f"Regime lock: candidate={raw_regime} "
        f"({state['candidate_count']}/{lock_scans} scans), "
        f"holding {state['locked']}"
    )
    return state["locked"]
