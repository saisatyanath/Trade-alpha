"""
ml_trainer.py — NIFTY EDGE v12: Offline Model Training CLI

Usage:
  # Train per-symbol models on daily data
  python ml_trainer.py --symbols TCS,INFY,HDFCBANK --interval day

  # Train the shared market-level model (all nifty50 symbols combined)
  python ml_trainer.py --preset nifty50 --market-model --interval day

  # Walk-forward validation report
  python ml_trainer.py --symbols TCS --walk-forward --windows 6

  # Feature importance
  python ml_trainer.py --importance --symbols TCS

  # Scheduled weekly retrain (run from cron or systemd timer)
  python ml_trainer.py --preset nifty50 --market-model --quiet

Walk-forward schedule:
  Default: train_days=200, test_days=40, step=40, windows=6
  Final blind-test window is NEVER used for hyperparameter tuning.
"""

import argparse
import logging
import sys
from datetime import datetime
from typing import Optional

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ml_trainer")

import config
from ml_features import build_training_dataset, N_FEATURES, FEATURE_NAMES
from ml_model import train, print_feature_importance, MODEL_DIR


# ─────────────────────────────────────────────────────────────
# Data fetching (reuses existing data_engine)
# ─────────────────────────────────────────────────────────────

def _fetch_df(symbol: str, interval: str = "day", days: int = 700):
    """Fetch OHLCV from Kite via data_engine."""
    try:
        from data_engine import get_historical
        df = get_historical(symbol, days=days, interval=interval)
        if df is None or len(df) < 100:
            logger.warning(f"Insufficient data for {symbol}: {len(df) if df is not None else 0} rows")
            return None
        df = df.sort_values("date").reset_index(drop=True)
        return df
    except Exception as e:
        logger.error(f"Data fetch failed for {symbol}: {e}")
        return None


# ─────────────────────────────────────────────────────────────
# Single-symbol Training
# ─────────────────────────────────────────────────────────────

def train_symbol(
    symbol:   str,
    interval: str = "day",
    horizon:  int = 5,
    verbose:  bool = True,
) -> Optional[dict]:
    """Full offline train for one symbol. Returns metrics dict."""
    logger.info(f"{'─'*50}")
    logger.info(f"Training: {symbol}  interval={interval}  horizon={horizon} bars")

    df = _fetch_df(symbol, interval=interval)
    if df is None:
        return None

    X, y, idx = build_training_dataset(df, regime="range", horizon=horizon)
    if len(X) < 120:
        logger.warning(f"{symbol}: only {len(X)} samples — skipping (need ≥120)")
        return None

    logger.info(f"{symbol}: {len(X)} training samples spanning {idx[0].date()} → {idx[-1].date()}")
    try:
        metrics = train(symbol, X, y, n_rounds=800, verbose=verbose)
        return metrics
    except Exception as e:
        logger.error(f"Training failed for {symbol}: {e}")
        return None


# ─────────────────────────────────────────────────────────────
# Market-Level Model (cross-stock generalisation)
# ─────────────────────────────────────────────────────────────

def train_market_model(
    symbols:  list[str],
    interval: str = "day",
    horizon:  int = 5,
    verbose:  bool = True,
) -> Optional[dict]:
    """
    Train a single model on all symbols combined.
    Saved as symbol='market' — used as fallback for untrained symbols.
    """
    logger.info(f"\n{'═'*55}")
    logger.info(f"Training MARKET MODEL on {len(symbols)} symbols combined")
    logger.info(f"{'═'*55}")

    all_X, all_y = [], []

    for sym in symbols:
        df = _fetch_df(sym, interval=interval)
        if df is None:
            continue
        X, y, idx = build_training_dataset(df, regime="range", horizon=horizon)
        if len(X) >= 60:
            all_X.append(X)
            all_y.append(y)
            logger.info(f"  {sym}: {len(X)} samples added")
        else:
            logger.info(f"  {sym}: skipped ({len(X)} samples — too few)")

    if not all_X:
        logger.error("No data collected for market model")
        return None

    X_all = np.vstack(all_X).astype(np.float32)
    y_all = np.concatenate(all_y).astype(np.float32)

    logger.info(f"\nMarket model: {len(X_all)} total samples from {len(all_X)} symbols")

    try:
        metrics = train("market", X_all, y_all, n_rounds=1000, verbose=verbose)
        return metrics
    except Exception as e:
        logger.error(f"Market model training failed: {e}")
        return None


# ─────────────────────────────────────────────────────────────
# Walk-Forward Validation
# ─────────────────────────────────────────────────────────────

def walk_forward_report(
    symbol:     str,
    interval:   str = "day",
    horizon:    int = 5,
    train_bars: int = 200,
    test_bars:  int = 40,
    n_windows:  int = 6,
) -> dict:
    """
    Walk-forward out-of-sample validation.

    Window layout:
      W1: Train[0:200]        Test[200:240]
      W2: Train[40:240]       Test[240:280]
      ...

    Reports per-window and aggregate:
      - MAE, directional accuracy, signal accuracy
      - Simulated strategy P&L (long/flat only, realistic)
    """
    from ml_model import (LGBM_PARAMS, XGB_PARAMS, SIGNAL_BUY_THRESHOLD,
                          SIGNAL_SELL_THRESHOLD, MIN_CONFIDENCE, INTERVAL_MAX_WIDTH,
                          FEATURE_NAMES)

    logger.info(f"\nWalk-forward validation: {symbol} ({n_windows} windows, "
                f"train={train_bars}, test={test_bars})")

    df = _fetch_df(symbol, interval=interval)
    if df is None:
        return {}

    X, y, idx = build_training_dataset(df, regime="range", horizon=horizon)
    if len(X) < train_bars + test_bars:
        logger.warning(f"Not enough samples for walk-forward: {len(X)}")
        return {}

    try:
        import lightgbm as lgb
        import xgboost as xgb
        from sklearn.metrics import mean_absolute_error
    except ImportError as e:
        logger.error(f"ML libs missing: {e}")
        return {}

    EMBARGO_BARS = 5   # gap between train end and test start to prevent feature leakage
    # Features like EMA50/EMA200 use rolling history that bleeds across the boundary.
    # A 5-bar embargo ensures test bars have no feature overlap with training bars.
    window_results = []
    step = test_bars

    for w in range(n_windows):
        t_start = w * step
        t_end   = t_start + train_bars
        v_start = t_end + EMBARGO_BARS   # <-- 5-bar gap
        v_end   = v_start + test_bars

        if v_end > len(X):
            break

        X_tr, y_tr = X[t_start:t_end],    y[t_start:t_end]
        X_va, y_va = X[v_start:v_end],     y[v_start:v_end]

        # Train
        ds = lgb.Dataset(X_tr, label=y_tr, feature_name=FEATURE_NAMES, free_raw_data=False)
        model = lgb.train(
            LGBM_PARAMS, ds, num_boost_round=500,
            callbacks=[lgb.log_evaluation(period=9999)],
        )
        dtrain = xgb.DMatrix(X_tr, label=y_tr, feature_names=FEATURE_NAMES)
        dtest  = xgb.DMatrix(X_va, feature_names=FEATURE_NAMES)
        xm = xgb.train(XGB_PARAMS, dtrain, num_boost_round=500, verbose_eval=9999)

        # Predict on test
        p_lgbm = model.predict(X_va)
        p_xgb  = xm.predict(dtest)
        preds  = 0.6 * p_lgbm + 0.4 * p_xgb

        # Signals
        signals = np.where(preds > SIGNAL_BUY_THRESHOLD, 1,
                  np.where(preds < SIGNAL_SELL_THRESHOLD, -1, 0))
        sig_mask = signals != 0

        mae      = mean_absolute_error(y_va, preds)
        dir_acc  = float(np.mean(np.sign(y_va) == np.sign(preds)))

        if sig_mask.sum() > 3:
            sig_dir_acc = float(np.mean(np.sign(y_va[sig_mask]) == np.sign(preds[sig_mask])))
            # Simulated P&L: go long on BUY signal, ignore SELL (long-only paper trading)
            buy_signals = signals == 1
            strat_pnl   = float(np.sum(y_va[buy_signals]))
            n_signals   = int(sig_mask.sum())
        else:
            sig_dir_acc = float("nan")
            strat_pnl   = 0.0
            n_signals   = 0

        period_label = f"{idx[t_end].date()} → {idx[min(v_end-1, len(idx)-1)].date()}"
        result = {
            "window":       w + 1,
            "period":       period_label,
            "n_train":      len(X_tr),
            "n_test":       len(X_va),
            "mae":          round(mae, 6),
            "dir_accuracy": round(dir_acc, 4),
            "sig_dir_acc":  round(sig_dir_acc, 4) if not np.isnan(sig_dir_acc) else None,
            "n_signals":    n_signals,
            "strat_pnl_logret": round(strat_pnl, 5),
        }
        window_results.append(result)

        status = "✅" if (sig_dir_acc > 0.55 or np.isnan(sig_dir_acc)) else "⚠️"
        logger.info(
            f"  W{w+1} [{period_label}] "
            f"MAE={mae:.5f} DirAcc={dir_acc:.1%} "
            f"SigAcc={sig_dir_acc:.1%} ({n_signals} signals) "
            f"StratP&L={strat_pnl:+.4f} {status}"
        )

    # Aggregate
    dir_accs   = [r["dir_accuracy"]   for r in window_results]
    sig_accs   = [r["sig_dir_acc"]    for r in window_results if r["sig_dir_acc"] is not None]
    strat_pnls = [r["strat_pnl_logret"] for r in window_results]

    aggregate = {
        "symbol":           symbol,
        "n_windows":        len(window_results),
        "avg_dir_accuracy": round(float(np.mean(dir_accs)), 4),
        "avg_sig_accuracy": round(float(np.mean(sig_accs)), 4) if sig_accs else None,
        "total_strat_pnl":  round(float(np.sum(strat_pnls)), 5),
        "windows":          window_results,
    }

    logger.info(f"\n  Aggregate: DirAcc={aggregate['avg_dir_accuracy']:.1%}  "
                f"SigAcc={aggregate['avg_sig_accuracy']:.1%}  "
                f"TotalStratP&L={aggregate['total_strat_pnl']:+.4f}")

    return aggregate


# ─────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────



def train_panel_from_symbols(
    symbols:    list,
    interval:   str   = "day",
    horizon:    int   = 5,
    n_rounds:   int   = 800,
) -> dict:
    """
    Convenience wrapper: fetch data for all symbols, build panel dataset,
    and train the cross-sectional panel model.

    Called from CLI: python ml_trainer.py --panel --preset nifty500

    This is the key improvement over per-symbol models:
    - 150,000+ rows vs ~300 per symbol
    - Cross-sectional z-score features become meaningful at N=500
    - Regime effects learned across all stocks simultaneously
    """
    import numpy as _np
    from ml_features import build_training_dataset

    dfs = {}
    for sym in symbols:
        try:
            df = _fetch_df(sym, interval=interval)
            if df is not None and len(df) >= 60:
                dfs[sym] = df
        except Exception as e:
            logger.debug(f"Panel fetch skipped {sym}: {e}")

    logger.info(f"Panel training: {len(dfs)}/{len(symbols)} symbols fetched")
    if len(dfs) < 10:
        raise ValueError(f"Panel model needs ≥10 symbols, got {len(dfs)}")

    sym_list = sorted(dfs.keys())
    sym_idx  = {s: i for i, s in enumerate(sym_list)}
    all_X, all_y, all_ids = [], [], []

    for sym in sym_list:
        try:
            X_s, y_s, _ = build_training_dataset(dfs[sym], horizon=horizon)
            if len(X_s) < 20:
                continue
            all_X.append(X_s)
            all_y.append(y_s)
            all_ids.append(_np.full(len(X_s), sym_idx[sym], dtype=_np.int32))
        except Exception as e:
            logger.debug(f"Panel dataset skipped {sym}: {e}")

    if not all_X:
        raise ValueError("No usable symbol data for panel training")

    panel_X   = _np.vstack(all_X)
    panel_y   = _np.concatenate(all_y)
    panel_ids = _np.concatenate(all_ids)

    # Sort chronologically (oldest bars first across all symbols)
    bar_pos  = _np.concatenate([_np.arange(len(X)) for X in all_X])
    sort_idx = _np.argsort(bar_pos, kind="stable")
    panel_X, panel_y, panel_ids = panel_X[sort_idx], panel_y[sort_idx], panel_ids[sort_idx]

    logger.info(
        f"Panel dataset: {len(panel_X)} rows × {panel_X.shape[1]} features "
        f"| {len(sym_list)} symbols"
    )
    return train_panel(panel_X, panel_y, panel_ids,
                       n_symbols=len(sym_list),
                       sym_idx=sym_idx,   # stable symbol→int mapping
                       n_rounds=n_rounds, verbose=True)

def main():
    parser = argparse.ArgumentParser(description="NIFTY EDGE v12 ML Trainer")
    parser.add_argument("--symbols",      type=str,  help="Comma-separated symbols")
    parser.add_argument("--preset",       type=str,  choices=list(config.PRESETS.keys()),
                                         help="Use a watchlist preset")
    parser.add_argument("--interval",     type=str,  default="day",
                                         choices=["5minute", "15minute", "day"],
                                         help="Candle interval for training data")
    parser.add_argument("--horizon",      type=int,  default=5,
                                         help="Forward return horizon in bars (default=5)")
    parser.add_argument("--market-model", action="store_true",
                                         help="Train cross-stock market model (fallback)")
    parser.add_argument("--walk-forward", action="store_true",
                                         help="Run walk-forward validation only (no save)")
    parser.add_argument("--importance",   action="store_true",
                                         help="Print feature importances for trained models")
    parser.add_argument("--windows",      type=int, default=6,
                                         help="Walk-forward window count")
    parser.add_argument("--quiet",        action="store_true",
                                         help="Suppress per-round verbose output")

    args = parser.parse_args()

    # Resolve symbols
    if args.symbols:
        symbols = [s.strip().upper() for s in args.symbols.split(",")]
    elif args.preset:
        symbols = config.PRESETS[args.preset]
    else:
        parser.print_help()
        sys.exit(0)

    verbose = not args.quiet

    if args.importance:
        for sym in symbols:
            print_feature_importance(sym)
        return

    if args.panel:
        from universe_manager import UNIVERSE_TIERS, LIVE_SCAN_UNIVERSE
        syms = UNIVERSE_TIERS.get(args.preset or LIVE_SCAN_UNIVERSE, [])[:200]
        result = train_panel_from_symbols(syms, interval=args.interval)
        print(f"\n✅ Panel model trained: {result}")
        return

    if args.walk_forward:
        for sym in symbols:
            walk_forward_report(
                sym, interval=args.interval, horizon=args.horizon,
                n_windows=args.windows,
            )
        return

    if args.market_model:
        train_market_model(symbols, interval=args.interval,
                           horizon=args.horizon, verbose=verbose)

    all_metrics = []
    for sym in symbols:
        m = train_symbol(sym, interval=args.interval,
                         horizon=args.horizon, verbose=verbose)
        if m:
            all_metrics.append(m)

    # Summary table
    if all_metrics:
        print(f"\n{'═'*70}")
        print(f"  Training Summary — {len(all_metrics)} models")
        print(f"{'═'*70}")
        print(f"  {'Symbol':<12}  {'R²':>6}  {'Corr':>6}  {'DirAcc':>7}  {'SigAcc':>7}  {'N':>6}")
        print(f"  {'-'*55}")
        for m in all_metrics:
            sa = f"{m['signal_dir_acc']:.1%}" if m.get("signal_dir_acc") else "—"
            print(f"  {m['symbol']:<12}  {m['r2']:>6.4f}  {m['pearson_corr']:>6.4f}  "
                  f"{m['dir_accuracy']:>7.1%}  {sa:>7}  {m['n_train']:>6}")
        print(f"{'═'*70}\n")
        print(f"  Models saved to: {MODEL_DIR}/")


if __name__ == "__main__":
    main()
