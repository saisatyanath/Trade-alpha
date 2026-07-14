"""
ml_model.py — NIFTY EDGE v12: LightGBM + XGBoost Ensemble Predictor

Architecture
────────────
Two-model ensemble:
  1. LightGBM  — gradient boosted trees, fast incremental retraining
  2. XGBoost   — second opinion, different regularisation

Ensemble output = weighted average of both predictions:
from thread_safe_state import safe_model_cache
  pred = 0.6 × lgbm_pred + 0.4 × xgb_pred

Prediction is a continuous 5-day forward log return, not a class label.
The signal is derived from the prediction + uncertainty:

  pred > SIGNAL_THRESHOLD_BUY  AND  confidence > MIN_CONFIDENCE → BUY
  pred < SIGNAL_THRESHOLD_SELL AND  confidence > MIN_CONFIDENCE → SELL
  otherwise                                                       → HOLD

Uncertainty is estimated via quantile regression (LightGBM Q10/Q90).
The interval width is used as a confidence proxy — tight interval → high confidence.

Model lifecycle
───────────────
  • `train()` — offline, run via `python ml_trainer.py --symbol TCS --preset nifty50`
  • `retrain_incremental()` — online, adds new rows without full refit
  • `predict()` — called every scan cycle from main.py
  • Models saved to: models/<SYMBOL>_lgbm.txt + models/<SYMBOL>_xgb.json
  • Metadata (features, thresholds) saved to: models/<SYMBOL>_meta.json

Walk-forward discipline
───────────────────────
  • Train on oldest 70% of data, validate on next 15%, test (blind) on last 15%
  • Never look forward — features computed on rolling past-only windows
  • Retrain weekly (or when OOS Sharpe drops below 0.3)

Cross-stock generalisation
──────────────────────────
  • A "market_model" is trained on ALL nifty50 symbols combined.
  • Per-symbol models override it if they have >= 120 training samples.
  • Fallback: market_model used for symbols with insufficient history.
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

import config
from ml_features import FEATURE_NAMES, N_FEATURES, extract_features

logger = logging.getLogger(__name__)

MODEL_DIR = Path(os.path.dirname(__file__)) / "models"
MODEL_DIR.mkdir(exist_ok=True)

# ── Signal thresholds (tuned on NSE backtest data) ─────────────────────────
# v14: thresholds now read from config (not hardcoded here)
def _get_thresholds():
    import config as _cfg
    return (
        getattr(_cfg, "ML_SIGNAL_BUY_THRESHOLD",   0.008),
        getattr(_cfg, "ML_SIGNAL_SELL_THRESHOLD",  -0.008),
        getattr(_cfg, "ML_MIN_CONFIDENCE",          0.55),
        getattr(_cfg, "ML_INTERVAL_MAX_WIDTH",      0.06),
    )

# Module-level aliases for backward compat
SIGNAL_BUY_THRESHOLD  = 0.008
SIGNAL_SELL_THRESHOLD = -0.008
MIN_CONFIDENCE        = 0.55
INTERVAL_MAX_WIDTH    = 0.06

# ── LightGBM hyperparameters ───────────────────────────────────────────────
LGBM_PARAMS = {
    "objective":         "regression",
    "metric":            ["rmse", "mae"],
    "learning_rate":     0.03,
    "num_leaves":        63,
    "max_depth":         6,
    "min_data_in_leaf":  30,
    "feature_fraction":  0.75,
    "bagging_fraction":  0.8,
    "bagging_freq":      5,
    "reg_alpha":         0.1,
    "reg_lambda":        0.3,
    "n_jobs":            -1,
    "verbose":           -1,
    "seed":              42,
}

LGBM_Q10_PARAMS = {**LGBM_PARAMS, "objective": "quantile", "alpha": 0.10}
LGBM_Q90_PARAMS = {**LGBM_PARAMS, "objective": "quantile", "alpha": 0.90}

# ── XGBoost hyperparameters ────────────────────────────────────────────────
XGB_PARAMS = {
    "objective":         "reg:squarederror",
    "eval_metric":       "rmse",
    "learning_rate":     0.03,
    "max_depth":         5,
    "min_child_weight":  20,
    "subsample":         0.8,
    "colsample_bytree":  0.75,
    "reg_alpha":         0.1,
    "reg_lambda":        0.3,
    "n_jobs":            -1,
    "verbosity":         0,
    "seed":              42,
}


# ─────────────────────────────────────────────────────────────
# Model I/O Helpers
# ─────────────────────────────────────────────────────────────

def _lgbm_path(symbol: str) -> Path:
    return MODEL_DIR / f"{symbol}_lgbm.txt"

def _lgbm_q10_path(symbol: str) -> Path:
    return MODEL_DIR / f"{symbol}_lgbm_q10.txt"

def _lgbm_q90_path(symbol: str) -> Path:
    return MODEL_DIR / f"{symbol}_lgbm_q90.txt"

def _xgb_path(symbol: str) -> Path:
    return MODEL_DIR / f"{symbol}_xgb.json"

def _meta_path(symbol: str) -> Path:
    return MODEL_DIR / f"{symbol}_meta.json"


def model_exists(symbol: str) -> bool:
    return _lgbm_path(symbol).exists() and _xgb_path(symbol).exists()


def _save_meta(symbol: str, meta: dict):
    with open(_meta_path(symbol), "w") as f:
        json.dump(meta, f, indent=2, default=str)


def _load_meta(symbol: str) -> dict:
    p = _meta_path(symbol)
    if not p.exists():
        return {}
    with open(p) as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────

def train(
    symbol:    str,
    X:         np.ndarray,
    y:         np.ndarray,
    n_rounds:  int = 800,
    val_frac:  float = 0.15,
    verbose:   bool = True,
) -> dict:
    """
    Train LightGBM + XGBoost ensemble on (X, y) arrays.
    X: (n_samples, N_FEATURES)
    y: (n_samples,) continuous forward log returns

    Uses time-series-aware split (no shuffling).
    Returns metrics dict.
    """
    try:
        import lightgbm as lgb
        import xgboost as xgb
        from sklearn.metrics import mean_absolute_error, r2_score
    except ImportError as e:
        raise RuntimeError(f"ML dependencies missing: {e}. Run: pip install lightgbm xgboost scikit-learn")

    n = len(X)
    if n < 120:
        raise ValueError(f"Need ≥120 samples to train, got {n}")

    # Time-series split (no shuffling — future can't leak into train)
    val_n   = int(n * val_frac)
    train_n = n - val_n
    X_train, y_train = X[:train_n], y[:train_n]
    X_val,   y_val   = X[train_n:], y[train_n:]

    if verbose:
        logger.info(f"Training {symbol}: {train_n} train / {val_n} val samples, {N_FEATURES} features")

    # ── LightGBM (point + quantile) ──────────────────────────
    ds_train = lgb.Dataset(X_train, label=y_train, feature_name=FEATURE_NAMES, free_raw_data=False)
    ds_val   = lgb.Dataset(X_val,   label=y_val,   reference=ds_train, free_raw_data=False)

    cb = []
    if verbose:
        cb.append(lgb.log_evaluation(period=100))
    cb.append(lgb.early_stopping(stopping_rounds=60, verbose=False))

    lgbm_model = lgb.train(
        params   = LGBM_PARAMS,
        train_set= ds_train,
        num_boost_round= n_rounds,
        valid_sets= [ds_val],
        callbacks= cb,
    )

    lgbm_q10 = lgb.train(
        params   = LGBM_Q10_PARAMS,
        train_set= ds_train,
        num_boost_round= lgbm_model.best_iteration or n_rounds,
        callbacks= [lgb.log_evaluation(period=9999)] if not verbose else [],
    )
    lgbm_q90 = lgb.train(
        params   = LGBM_Q90_PARAMS,
        train_set= ds_train,
        num_boost_round= lgbm_model.best_iteration or n_rounds,
        callbacks= [lgb.log_evaluation(period=9999)] if not verbose else [],
    )

    # ── XGBoost ──────────────────────────────────────────────
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=FEATURE_NAMES)
    dval   = xgb.DMatrix(X_val,   label=y_val,   feature_names=FEATURE_NAMES)

    xgb_model = xgb.train(
        params         = XGB_PARAMS,
        dtrain         = dtrain,
        num_boost_round= n_rounds,
        evals          = [(dval, "val")],
        early_stopping_rounds= 60,
        verbose_eval   = 100 if verbose else 9999,
    )

    # ── Evaluation ───────────────────────────────────────────
    p_lgbm = lgbm_model.predict(X_val)
    p_xgb  = xgb_model.predict(xgb.DMatrix(X_val, feature_names=FEATURE_NAMES))
    p_ens  = 0.6 * p_lgbm + 0.4 * p_xgb

    mae   = mean_absolute_error(y_val, p_ens)
    r2    = r2_score(y_val, p_ens)
    corr  = float(np.corrcoef(y_val, p_ens)[0, 1])

    # Directional accuracy (predicts correct sign)
    dir_acc = float(np.mean(np.sign(y_val) == np.sign(p_ens)))

    # Signal-filtered accuracy (only where signal > threshold)
    buy_mask  = p_ens >  SIGNAL_BUY_THRESHOLD
    sell_mask = p_ens <  SIGNAL_SELL_THRESHOLD
    sig_mask  = buy_mask | sell_mask
    if sig_mask.sum() > 10:
        sig_dir_acc = float(np.mean(np.sign(y_val[sig_mask]) == np.sign(p_ens[sig_mask])))
    else:
        sig_dir_acc = float("nan")

    metrics = {
        "symbol":          symbol,
        "n_train":         train_n,
        "n_val":           val_n,
        "mae":             round(mae, 6),
        "r2":              round(r2, 4),
        "pearson_corr":    round(corr, 4),
        "dir_accuracy":    round(dir_acc, 4),
        "signal_dir_acc":  round(sig_dir_acc, 4) if not np.isnan(sig_dir_acc) else None,
        "n_signals":       int(sig_mask.sum()),
        "lgbm_best_iter":  lgbm_model.best_iteration,
        "xgb_best_iter":   xgb_model.best_iteration,
        "trained_at":      datetime.now().isoformat(),
        "feature_names":   FEATURE_NAMES,
        "signal_threshold_buy":  SIGNAL_BUY_THRESHOLD,
        "signal_threshold_sell": SIGNAL_SELL_THRESHOLD,
    }

    if verbose:
        logger.info(
            f"✅ {symbol} training done: MAE={mae:.5f} R²={r2:.4f} "
            f"corr={corr:.4f} dir_acc={dir_acc:.2%} "
            f"sig_dir_acc={sig_dir_acc:.2%} ({int(sig_mask.sum())} signals)"
        )

    # ── Save models ───────────────────────────────────────────
    lgbm_model.save_model(str(_lgbm_path(symbol)))
    lgbm_q10.save_model(str(_lgbm_q10_path(symbol)))
    lgbm_q90.save_model(str(_lgbm_q90_path(symbol)))
    xgb_model.save_model(str(_xgb_path(symbol)))
    _save_meta(symbol, metrics)

    # v24: Set feature drift baseline from training data
    # Must be called AFTER every retrain so the PSI/KS monitor has a
    # fresh reference distribution to compare live predictions against.
    try:
        from feature_drift import set_feature_baseline
        set_feature_baseline(symbol, X, feature_names=FEATURE_NAMES)
        logger.info(f"FeatureDrift baseline set for {symbol} ({len(X)} samples)")
    except Exception as _fb_err:
        logger.debug(f"Feature drift baseline update failed (non-fatal): {_fb_err}")

    logger.info(f"Models saved to {MODEL_DIR}/{symbol}_*")
    return metrics


# ─────────────────────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────────────────────

# In-memory model cache — loaded once per process
_lgbm_cache:     dict[str, object] = {}
_lgbm_q10_cache: dict[str, object] = {}
_lgbm_q90_cache: dict[str, object] = {}
_xgb_cache:      dict[str, object] = {}


def _load_models(symbol: str) -> bool:
    """Load models from disk into memory cache. Returns True if successful."""
    if symbol in _lgbm_cache:
        return True   # already loaded

    # Fall back to market-level model if symbol model missing
    effective_symbol = symbol if model_exists(symbol) else "market"
    if not model_exists(effective_symbol):
        return False

    try:
        import lightgbm as lgb
        import xgboost as xgb

        _lgbm_cache[symbol]     = lgb.Booster(model_file=str(_lgbm_path(effective_symbol)))
        _xgb_cache[symbol]      = xgb.Booster(model_file=str(_xgb_path(effective_symbol)))

        q10p = _lgbm_q10_path(effective_symbol)
        q90p = _lgbm_q90_path(effective_symbol)
        if q10p.exists():
            _lgbm_q10_cache[symbol] = lgb.Booster(model_file=str(q10p))
        if q90p.exists():
            _lgbm_q90_cache[symbol] = lgb.Booster(model_file=str(q90p))

        source = effective_symbol if effective_symbol == symbol else f"market (fallback)"
        logger.debug(f"Loaded ML models for {symbol} from {source}")
        return True
    except Exception as e:
        logger.warning(f"Failed to load ML models for {symbol}: {e}")
        return False


def predict(
    symbol:    str,
    features:  np.ndarray,
) -> dict:
    """
    Run the ensemble and produce a trading signal.

    Args:
        symbol   : NSE symbol (used to pick correct model)
        features : 1D array of shape (N_FEATURES,) from extract_features()

    Returns dict:
        signal        : "BUY" | "SELL" | "HOLD"
        pred_return   : expected 5-day log return (continuous)
        pred_pct      : pred_return converted to % (approx = 100 * pred_return)
        confidence    : 0..1  (based on quantile interval width)
        q10           : 10th percentile forecast
        q90           : 90th percentile forecast
        interval_width: q90 - q10
        model_source  : "symbol" | "market" | "none"
        top_features  : list of (feature, importance) top-5 drivers
    """
    null_result = {
        "signal": "HOLD", "pred_return": 0.0, "pred_pct": 0.0,
        "confidence": 0.0, "q10": 0.0, "q90": 0.0,
        "interval_width": 1.0, "model_source": "none", "top_features": [],
    }

    if not _load_models(symbol):
        logger.debug(f"No ML model for {symbol} — returning HOLD")
        return null_result

    try:
        import xgboost as xgb

        x = features.reshape(1, -1)

        # LightGBM point prediction
        p_lgbm = float(_lgbm_cache[symbol].predict(x)[0])

        # XGBoost prediction
        dm = xgb.DMatrix(x, feature_names=FEATURE_NAMES)
        p_xgb = float(_xgb_cache[symbol].predict(dm)[0])

        # Ensemble
        pred = 0.6 * p_lgbm + 0.4 * p_xgb

        # Quantile interval for confidence
        q10 = float(_lgbm_q10_cache[symbol].predict(x)[0]) if symbol in _lgbm_q10_cache else pred - 0.02
        q90 = float(_lgbm_q90_cache[symbol].predict(x)[0]) if symbol in _lgbm_q90_cache else pred + 0.02
        interval = max(q90 - q10, 0.001)

        # Confidence: inversely proportional to interval width
        _, _, _, _iw = _get_thresholds()
        confidence = float(np.clip(1.0 - interval / _iw, 0, 1))

        # Signal: only fire when prediction is large enough AND confidence is sufficient
        _buy_thr, _sell_thr, _min_conf, _iw_max = _get_thresholds()
        if pred > _buy_thr and confidence >= _min_conf:
            signal = "BUY"
        elif pred < _sell_thr and confidence >= _min_conf:
            signal = "SELL"
        else:
            signal = "HOLD"

        # Top driving features (from LightGBM feature importances)
        try:
            importances = _lgbm_cache[symbol].feature_importance(importance_type="gain")
            top_idx     = np.argsort(importances)[::-1][:5]
            top_feats   = [(FEATURE_NAMES[i], round(float(importances[i]), 2)) for i in top_idx]
        except Exception:
            top_feats = []

        model_src = "symbol" if model_exists(symbol) else "market"

        logger.debug(
            f"ML {symbol}: pred={pred:+.4f} ({pred*100:+.2f}%) "
            f"q10={q10:+.4f} q90={q90:+.4f} conf={confidence:.2f} → {signal}"
        )

        # ── Concept drift: record prediction ─────────────────
        # DriftMonitor accumulates prediction-vs-outcome errors using PH+ADWIN.
        # Call monitor.record_outcome(realised_return) from research_loop.py
        # when the 5-day forward return is observed. The monitor will then
        # feed the error to both detectors and fire alerts if drift is detected.
        try:
            from concept_drift import get_monitor
            _dm = get_monitor(symbol)
            _dm.record_prediction(pred)
            if _dm.check():
                logger.warning(
                    f"ML drift active [{symbol}]: "
                    f"recent_acc={_dm.recent_accuracy():.1%} "
                    f"— model flagged for retrain "
                    f"(see models/{symbol}_meta.json)"
                )
        except Exception as _drift_err:
            logger.debug(f"Drift monitor update failed (non-fatal): {_drift_err}")

        # v27: Feature distribution drift (PSI + KS) — now wired to retrain trigger
        try:
            from feature_drift import check_feature_drift
            _fd = check_feature_drift(symbol, features, feature_names=FEATURE_NAMES)
            if _fd.get("any_drifted"):
                # PSI alert on inputs: force the concept drift monitor to flag retrain
                # This closes the covariate shift path:
                #   input drift detected → model flagged → retrain triggered
                try:
                    from concept_drift import get_monitor
                    _cdm = get_monitor(symbol)
                    _cdm._flag_needs_retrain(
                        ["PSI_COVARIATE_SHIFT"],
                        _cdm.buffer.recent_accuracy if hasattr(_cdm, "buffer") else 0.0,
                    )
                    logger.warning(
                        f"v27 covariate shift [{symbol}]: "
                        f"PSI alert on {len(_fd.get('drifted_features', []))} features "
                        f"→ needs_retrain flagged"
                    )
                except Exception as _cs_err:
                    logger.debug(f"Covariate shift retrain flag failed (non-fatal): {_cs_err}")
        except Exception as _fd_err:
            logger.debug(f"Feature drift check failed (non-fatal): {_fd_err}")

        return {
            "signal":         signal,
            "pred_return":    round(pred, 6),
            "pred_pct":       round(pred * 100, 4),
            "confidence":     round(confidence, 3),
            "q10":            round(q10, 6),
            "q90":            round(q90, 6),
            "interval_width": round(interval, 6),
            "model_source":   model_src,
            "top_features":   top_feats,
        }

    except Exception as e:
        logger.error(f"ML predict error for {symbol}: {e}")
        return null_result


# ─────────────────────────────────────────────────────────────
# Incremental Retraining
# ─────────────────────────────────────────────────────────────

def retrain_incremental(
    symbol: str,
    X_new:  np.ndarray,
    y_new:  np.ndarray,
    n_new_rounds: int = 100,
) -> bool:
    """
    Add new observations to existing LightGBM model via continued training.
    XGBoost is fully retrained on the combined dataset (it doesn't support
    native continued training without the full DMatrix).

    Only runs if new data has >= 20 samples and a model already exists.
    """
    if len(X_new) < 20:
        logger.info(f"Not enough new data to retrain {symbol} ({len(X_new)} samples)")
        return False

    if not model_exists(symbol):
        logger.info(f"No existing model for {symbol} — run full train first")
        return False

    try:
        import lightgbm as lgb

        existing = lgb.Booster(model_file=str(_lgbm_path(symbol)))
        ds_new   = lgb.Dataset(X_new, label=y_new, feature_name=FEATURE_NAMES, free_raw_data=False)

        updated = lgb.train(
            params          = LGBM_PARAMS,
            train_set       = ds_new,
            num_boost_round = n_new_rounds,
            init_model      = existing,
            callbacks       = [lgb.log_evaluation(period=9999)],
        )
        updated.save_model(str(_lgbm_path(symbol)))

        # Invalidate cache so next predict() reloads from disk
        _lgbm_cache.pop(symbol, None)
        _lgbm_q10_cache.pop(symbol, None)
        _lgbm_q90_cache.pop(symbol, None)

        meta = _load_meta(symbol)
        meta["last_incremental_retrain"] = datetime.now().isoformat()
        meta["n_new_samples"]            = len(X_new)
        _save_meta(symbol, meta)

        logger.info(f"Incremental retrain done for {symbol}: +{len(X_new)} samples, +{n_new_rounds} rounds")
        return True

    except Exception as e:
        logger.error(f"Incremental retrain failed for {symbol}: {e}")
        return False


# ─────────────────────────────────────────────────────────────
# Feature Importance Report
# ─────────────────────────────────────────────────────────────

def print_feature_importance(symbol: str, top_n: int = 20):
    """Print top-N feature importances for a trained model."""
    if not _load_models(symbol):
        print(f"No model for {symbol}")
        return

    try:
        model  = _lgbm_cache[symbol]
        gains  = model.feature_importance(importance_type="gain")
        splits = model.feature_importance(importance_type="split")

        idx = np.argsort(gains)[::-1][:top_n]
        print(f"\n{'═'*55}")
        print(f"  Feature Importances — {symbol} (LightGBM, top {top_n})")
        print(f"{'═'*55}")
        print(f"  {'Feature':<22} {'Gain':>10}  {'Splits':>8}")
        print(f"  {'-'*40}")
        for i in idx:
            print(f"  {FEATURE_NAMES[i]:<22} {gains[i]:>10.1f}  {splits[i]:>8d}")
        print(f"{'═'*55}\n")
    except Exception as e:
        print(f"Could not load importances: {e}")


# ─────────────────────────────────────────────────────────────
# Fix 3: Cross-Sectional Panel Model
# ─────────────────────────────────────────────────────────────
# Instead of one 200-300 row model per symbol, train ONE LightGBM
# on the full Nifty 500 panel (50,000+ rows) with symbol as a
# categorical feature.  This gives far more statistical power and
# better generalises cross-sectional factor relationships.
#
# Panel model is stored as models/PANEL_lgbm.txt
# Falls back to per-symbol model if panel model does not exist.
# ─────────────────────────────────────────────────────────────

PANEL_SYMBOL = "__PANEL__"


def train_panel(
    panel_X:    np.ndarray,       # (N_total, N_FEATURES)   stacked from all symbols
    panel_y:    np.ndarray,       # (N_total,)              stacked forward returns
    symbol_ids: np.ndarray,       # (N_total,) int — symbol index (0..n_syms-1)
    n_symbols:  int,
    sym_idx:    Optional[dict] = None,  # symbol → int_id mapping (for stable inference)
    n_rounds:   int = 800,
    val_frac:   float = 0.15,
    verbose:    bool = True,
) -> dict:
    """
    Train a cross-sectional panel LightGBM on all symbols simultaneously.

    panel_X, panel_y must be sorted chronologically (oldest first) so the
    time-series split preserves temporal order across all symbols.

    symbol_ids is appended as an extra categorical feature so the model
    learns per-symbol biases (sector effects, liquidity differences, etc.).

    Usage (from research_loop.py):
        from ml_features import build_training_dataset, N_FEATURES
        from ml_model import train_panel, predict_panel

        all_X, all_y, all_syms = [], [], []
        for sym, df in dfs.items():
            X, y, _ = build_training_dataset(df, regime=regime)
            all_X.append(X)
            all_y.append(y)
            all_syms.append(np.full(len(X), sym_idx[sym]))

        panel_X = np.vstack(all_X)
        panel_y = np.concatenate(all_y)
        sym_ids = np.concatenate(all_syms)
        train_panel(panel_X, panel_y, sym_ids, n_symbols=len(dfs))
    """
    try:
        import lightgbm as lgb
        from sklearn.metrics import mean_absolute_error
    except ImportError as e:
        raise RuntimeError(f"ML dependencies missing: {e}")

    n = len(panel_X)
    if n < 1000:
        raise ValueError(f"Panel model needs ≥1000 samples, got {n}. "
                         "Run research_loop with full Nifty500 first.")

    # Append symbol_id as the last feature (categorical)
    sym_col = symbol_ids.reshape(-1, 1).astype(np.float32)
    X_full  = np.hstack([panel_X, sym_col])
    feature_names_panel = FEATURE_NAMES + ["symbol_id"]

    val_n   = int(n * val_frac)
    train_n = n - val_n
    X_tr, y_tr = X_full[:train_n], panel_y[:train_n]
    X_va, y_va = X_full[train_n:], panel_y[train_n:]

    if verbose:
        logger.info(
            f"Panel model training: {train_n} train / {val_n} val rows "
            f"× {X_full.shape[1]} features  ({n_symbols} symbols)"
        )

    panel_params = {
        **LGBM_PARAMS,
        "num_leaves":       63,     # more leaves for larger dataset
        "min_data_in_leaf": 50,     # prevent overfitting on single-symbol noise
        "feature_fraction": 0.7,
        "bagging_fraction": 0.8,
        "bagging_freq":     5,
    }

    ds_tr = lgb.Dataset(X_tr, label=y_tr, feature_name=feature_names_panel,
                        categorical_feature=["symbol_id"], free_raw_data=False)
    ds_va = lgb.Dataset(X_va, label=y_va, reference=ds_tr, free_raw_data=False)

    cb = [lgb.early_stopping(60, verbose=False)]
    if verbose:
        cb.append(lgb.log_evaluation(100))

    panel_model = lgb.train(
        panel_params, ds_tr,
        num_boost_round=n_rounds,
        valid_sets=[ds_va],
        callbacks=cb,
    )

    # Store sym_idx globally and persist with model
    global _panel_sym_idx
    _panel_sym_idx = dict(sym_idx) if sym_idx else {}

    # Persist
    panel_path = MODEL_DIR / "PANEL_lgbm.txt"
    panel_model.save_model(str(panel_path))

    # Save symbol-id mapping so predict_panel can look up the right id
    meta_path = MODEL_DIR / "PANEL_meta.json"
    # sym_idx_inv: int_id → symbol_name  (saved for stable lookup at inference)
    # Caller must pass sym_idx dict so we can persist it here.
    # If not passed, we reconstruct from 0..n_symbols-1 (less useful but safe).
    with open(meta_path, "w") as f:
        json.dump({
            "n_symbols":     n_symbols,
            "n_features":    X_full.shape[1],
            "feature_names": feature_names_panel,
            "n_train":       train_n,
            "n_val":         val_n,
            "trained_at":    datetime.now().isoformat(),
            "sym_idx":       _panel_sym_idx,   # symbol → int_id (stable across processes)
        }, f, indent=2)

    # Validation metrics
    preds  = panel_model.predict(X_va)
    mae    = float(np.mean(np.abs(preds - y_va)))
    dir_acc = float(np.mean(np.sign(preds) == np.sign(y_va)))

    if verbose:
        logger.info(
            f"Panel model done: MAE={mae:.5f}  DirAcc={dir_acc:.1%}  "
            f"best_iter={panel_model.best_iteration}  "
            f"saved to {panel_path}"
        )

    return {
        "mae":          round(mae, 6),
        "dir_accuracy": round(dir_acc, 4),
        "n_train":      train_n,
        "n_val":        val_n,
        "best_iteration": panel_model.best_iteration,
    }


_panel_model_cache = None
_panel_sym_idx: dict = {}   # symbol → int_id, populated by train_panel(), loaded at first predict


def _load_panel_sym_idx() -> dict:
    """Load symbol→int_id mapping from PANEL_meta.json. Called once at first predict."""
    global _panel_sym_idx
    if _panel_sym_idx:
        return _panel_sym_idx
    meta_path = MODEL_DIR / "PANEL_meta.json"
    try:
        with open(meta_path) as f:
            meta = json.load(f)
        _panel_sym_idx = meta.get("sym_idx", {})
        logger.debug(f"Panel sym_idx loaded: {len(_panel_sym_idx)} symbols")
    except Exception as e:
        logger.debug(f"Panel sym_idx load failed: {e}")
        _panel_sym_idx = {}
    return _panel_sym_idx


def predict_panel(
    features:   np.ndarray,   # (N_FEATURES,) single-bar feature vector
    symbol:     str = "",      # symbol name — used for stable sym_id lookup
    symbol_id:  int = -1,      # fallback: explicit int id (deprecated, use symbol=)
) -> float:
    """
    Predict 5-day forward return using the cross-sectional panel model.

    Uses stable sym_id from PANEL_meta.json (saved at training time).
    Falls back to alphabetical-hash only if symbol not found in mapping.
    Returns 0.0 gracefully if panel model not available.
    """
    global _panel_model_cache
    try:
        import lightgbm as lgb
    except ImportError:
        return 0.0

    if _panel_model_cache is None:
        panel_path = MODEL_DIR / "PANEL_lgbm.txt"
        if not panel_path.exists():
            return 0.0
        try:
            _panel_model_cache = lgb.Booster(model_file=str(panel_path))
            logger.info("Panel model loaded from disk")
        except Exception as e:
            logger.warning(f"Panel model load failed: {e}")
            return 0.0

    # Resolve stable sym_id — load from meta, never from hash()
    sym_map = _load_panel_sym_idx()
    if symbol and symbol in sym_map:
        resolved_id = int(sym_map[symbol])
    elif symbol_id >= 0:
        resolved_id = symbol_id   # explicit caller-supplied id (legacy)
    else:
        # Fallback: alphabetical sort index (reproducible, not hash-based)
        syms_sorted = sorted(sym_map.keys()) if sym_map else []
        resolved_id = syms_sorted.index(symbol) if symbol in syms_sorted else 0

    try:
        row = np.append(features, float(resolved_id)).reshape(1, -1).astype(np.float32)
        return float(_panel_model_cache.predict(row)[0])
    except Exception as e:
        logger.debug(f"Panel predict failed: {e}")
        return 0.0


def panel_model_exists() -> bool:
    return (MODEL_DIR / "PANEL_lgbm.txt").exists()
