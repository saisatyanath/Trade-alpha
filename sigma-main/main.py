#!/usr/bin/env python3
"""
main.py — NIFTY EDGE AI: Real Kite data + Gemini analysis

Usage:
  python main.py --login                    # get daily Kite access token
  python main.py --scan                     # run one scan cycle
  python main.py --scan --symbols TCS,INFY  # scan specific symbols
  python main.py --preset nifty50           # scan a preset watchlist
  python main.py --watch                    # continuous scanning loop
  python main.py --portfolio                # show portfolio summary
  python main.py --buy SYMBOL               # manual paper buy at last price
  python main.py --sell SYMBOL              # manual paper sell at last price
  python main.py --trades                   # show trade history
"""

import numpy as np
import argparse
import logging
import sys
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import config
from token_manager   import ensure_token
from alerts           import alert, alert_daily_summary, alert_health_check
from data_engine     import (get_kite, get_quotes_bulk, get_historical,
                              compute_all_indicators, quant_score,
                              smooth_confidence,
                              flush_confidence_history,
                              is_candle_closed, check_timeseries_continuity)
from analysis_engine import portfolio_commentary
from portfolio       import Portfolio, reconcile_positions

# ── v10: Arbiter + Advanced Indicators ──────────────────────
from arbiter import (
    execute as arbiter_execute,
    AnalysisResult, ArbiterDecision,
    maybe_reconcile, check_partial_exits, check_trailing_stops,
    pending_exits_summary, trailing_stops_summary, get_loss_status,
    register_partial_exit, register_trailing_stop,
)
# v19: arbiter state persistence moved to thread_safe_state
from thread_safe_state import load_arbiter_state, save_arbiter_state
from advanced_indicators import enrich_indicators, is_candle_closed_v10

# ── Professional Quant Engines ────────────────────────────────
from ticker_engine   import (start_ticker, get_quotes_streaming,
                              stop_ticker, is_ticker_alive)
from hmm_regime      import detect_regime_hmm, get_adaptive_weights
from fii_dii         import get_fiidii_signal, fiidii_regime_adjust, print_fiidii_summary
from risk_engine     import compute_portfolio_var, print_var_report, \
                              check_max_daily_loss, is_kill_switch_active, \
                              record_session_start_equity
from hot_failover    import (acquire_active_lock, release_active_lock,
                              start_heartbeat, stop_heartbeat,
                              run_watchdog, failover_status)

# ── v12: Signal Engine + Smart Exit + Trade Journal ──────────
from signal_engine   import (mtf_confluence, detect_momentum_divergence,
                              volatility_regime_filter, opening_range_breakout,
                              compute_confluence_score)
from smart_exit      import (register_smart_exit, check_smart_exits,
                              load_exit_states_from_positions, smart_exits_summary,
                              deregister_smart_exit)
from trade_journal   import (is_blacklisted,
                              compute_rolling_metrics, print_performance_report)

# ── v20: Factor Monitor + Execution Benchmark ──────────────
from dynamic_threshold import apply_dynamic_thresholds
from tick_snapshot import TickSnapshotStore
from async_execution import stop_tracker as stop_async_tracker
from broker_reconciler import (start_reconciler, stop_reconciler, reconciler_status,
                               is_reconcile_halted, reconcile_halt_reason,
                               deactivate_kill_switch as reconcile_deactivate_kill_switch)
from factor_monitor import (
    check_factor_health, sunset_report,
    record_fill_benchmark, print_execution_quality_report,
    maybe_refresh_rbi_repo_rate,
)

# ── v17: Data Integrity & Feed Reconciliation ───────────────
from dual_feed      import reconcile_bulk, feed_health_summary
from async_fetcher  import fetch_quotes_bulk as async_quotes_bulk
from corp_action    import validate_price_series

# ── v13: Institutional Research Layer ────────────────────────
from execution_engine    import (eod_position_sweep, smart_route,
                                  print_fill_quality_report, has_open_order)
from metrics_writer import mark_scan_start, write_scan_metrics
from alpha_research      import (get_ic_weighted_score, get_regime_weights,
                                  record_signal_snapshot, flush_realised_ics,
                                  print_alpha_report)
from portfolio_optimizer import build_target_portfolio
from universe_manager    import (get_live_universe, is_liquid, validate_cross_section,
                                  LIVE_SCAN_UNIVERSE, UNIVERSE_TIERS)

# ── NSE Trading Holidays (update each year) ──────────────────
NSE_HOLIDAYS_2025 = {
    "2025-02-26", "2025-03-14", "2025-03-31", "2025-04-10",
    "2025-04-14", "2025-04-18", "2025-05-01", "2025-08-15",
    "2025-08-27", "2025-10-02", "2025-10-21", "2025-10-24",
    "2025-11-05", "2025-12-25",
}
NSE_HOLIDAYS_2026 = {
    "2026-01-26", "2026-02-18", "2026-03-20", "2026-04-02",
    "2026-04-03", "2026-04-14", "2026-05-01", "2026-06-29",
    "2026-08-15", "2026-08-17", "2026-10-02", "2026-10-22",
    "2026-11-14", "2026-11-25", "2026-12-25",
}

# 2027 NSE Holidays — update each December from NSE circular
# Auto-fetch: kite.holidays('NSE', year=2027) in token_manager.py
NSE_HOLIDAYS_2027: set = set()   # populated by _load_nse_holidays() below


def _load_nse_holidays() -> set:
    """
    Attempt to fetch NSE holidays for the current + next year from Kite API.
    Falls back to the static sets above if Kite is unavailable.
    Populates NSE_HOLIDAYS_2027 if year=2027 data is returned.
    v20: implements the previously missing function (Bug 4 fix).
    """
    global NSE_HOLIDAYS_2027
    fetched: set = set()
    try:
        from data_engine import get_kite
        kite = get_kite()
        if kite is None:
            return fetched
        import datetime as _dt
        current_year = _dt.date.today().year
        for yr in [current_year, current_year + 1]:
            try:
                holidays = kite.holidays(exchange="NSE", year=yr)
                for h in holidays:
                    date_str = str(h.get("date", ""))[:10]
                    if date_str:
                        fetched.add(date_str)
                        if yr == 2027:
                            NSE_HOLIDAYS_2027.add(date_str)
            except Exception:
                pass  # individual year fetch failure is non-fatal
    except Exception:
        pass  # Kite unavailable at import time — use static sets
    return fetched


# Call at module load so 2027 is populated if token is already available
_load_nse_holidays()

NSE_HOLIDAYS = NSE_HOLIDAYS_2025 | NSE_HOLIDAYS_2026 | NSE_HOLIDAYS_2027

# ── Logging ──────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("nifty_edge")
logging.getLogger("kiteconnect").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
# V8: Static IP Whitelist Check
# ─────────────────────────────────────────────────────────────

def check_static_ip() -> bool:
    """
    Verify that the machine's current public IP matches EXPECTED_PUBLIC_IP
    from config.  Zerodha requires API calls to originate from a whitelisted
    IP; trading from an unexpected IP will result in 403 errors mid-session.

    Returns True if check passes (or is disabled).
    Logs a CRITICAL error and returns False if the IP doesn't match.
    Set EXPECTED_PUBLIC_IP = "" in config.py to skip (not recommended for live).
    """
    expected = getattr(config, "EXPECTED_PUBLIC_IP", "").strip()
    if not expected:
        logger.info("Static IP check skipped (EXPECTED_PUBLIC_IP not set)")
        return True

    import urllib.request
    try:
        current_ip = urllib.request.urlopen(
            "https://api.ipify.org", timeout=5
        ).read().decode().strip()
    except Exception as e:
        logger.warning(f"Could not fetch public IP: {e} — skipping IP check")
        return True   # network may be down; don't block startup

    if current_ip == expected:
        logger.info(f"✅ Static IP verified: {current_ip}")
        return True

    logger.critical(
        f"🔴 IP MISMATCH: current={current_ip}  expected={expected}\n"
        f"   This IP is likely NOT whitelisted on Zerodha.\n"
        f"   Switch to your static IP or update EXPECTED_PUBLIC_IP in config.py."
    )
    return False


def ist_now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def is_market_open() -> bool:
    now = datetime.now()
    if now.weekday() >= 5:   # Saturday / Sunday
        return False
    if now.strftime("%Y-%m-%d") in NSE_HOLIDAYS:
        return False
    h, m = now.hour, now.minute
    return (h > 9 or (h == 9 and m >= 15)) and (h < 15 or (h == 15 and m <= 30))


def print_separator(title: str = ""):
    w = 70
    if title:
        pad = (w - len(title) - 2) // 2
        print("─" * pad + f" {title} " + "─" * pad)
    else:
        print("─" * w)


def print_stock_result(sym: str, quote: dict, indicators: dict, quant: dict, ai: dict):
    """Pretty-print one stock's full analysis."""
    ltp   = quote["ltp"]
    chg   = quote["change_pct"]
    chg_s = f"{chg:+.2f}%"
    rsi   = indicators.get("rsi")
    macd  = indicators.get("macd")
    pct_b = indicators.get("pct_b")
    vol_r = indicators.get("vol_ratio")

    decision   = ai.get("decision", "SKIP")
    confidence = ai.get("confidence", 0)
    risk       = ai.get("risk", "?")
    plain      = ai.get("plain_english", "")
    reason     = ai.get("reason", "")
    votes      = ai.get("consensus_votes", [])

    dec_color = {
        "BUY":  "\033[92m",   # green
        "SELL": "\033[91m",   # red
        "HOLD": "\033[93m",   # yellow
        "SKIP": "\033[90m",   # grey
    }.get(decision, "")
    RESET = "\033[0m"

    print(f"\n  {dec_color}{'█'*3} {sym:<12}{RESET}  ₹{ltp:>10,.2f}  ({chg_s})")
    print(f"  RSI: {rsi or '—':>6}  MACD: {macd or '—':>8}  BB%B: {pct_b or '—':>5}  VolRatio: {vol_r or '—':>5}")

    vote_str = f"  consensus={'/'.join(votes)}" if votes else ""
    print(f"  Quant: {quant['signal']:<5} (score {quant['score']:+.2f})  regime={quant.get('regime','?')}  |  AI: {dec_color}{decision}{RESET} ({confidence:.0%} conf, {risk} risk){vote_str}")
    if quant.get("suggested_qty"):
        print(f"  📐 ATR-sized qty: {quant['suggested_qty']} shares")
    print(f"  📝 {plain}")
    if reason:
        print(f"  📊 {reason}")


# ─────────────────────────────────────────────────────────────
# Login flow
# ─────────────────────────────────────────────────────────────

def cmd_login():
    """Open Kite login URL and exchange request token for access token."""
    from data_engine import do_login
    from kiteconnect import KiteConnect
    kite = KiteConnect(api_key=config.KITE_API_KEY)
    login_url = kite.login_url()
    print(f"\n🔑 Opening Kite login URL:\n   {login_url}\n")
    webbrowser.open(login_url)
    print("After login, you'll be redirected to your redirect URL.")
    print("Copy the 'request_token' parameter from the URL.\n")
    request_token = input("Paste request_token here: ").strip()
    if not request_token:
        print("No token entered. Aborting.")
        return
    do_login(request_token)


def cmd_upstox_login():
    """Open Upstox OAuth URL and exchange auth code for access token."""
    from upstox_token_manager import interactive_login
    interactive_login()


# ─────────────────────────────────────────────────────────────
# Core Scan
# ─────────────────────────────────────────────────────────────

def scan_symbols(symbols: list[str], portfolio: Portfolio, run_ai: bool = True) -> list[dict]:
    """
    Full scan: real quotes + real historical + indicators + quant + Gemini AI.
    Returns list of result dicts.
    """
    mark_scan_start()   # v15: metrics timing — must be first line
    print_separator(f"SCAN — {ist_now()}")
    print(f"  Market {'OPEN 🟢' if is_market_open() else 'CLOSED 🔴'}  |  "
          f"Symbols: {len(symbols)}  |  "
          f"Cash: ₹{portfolio.cash:,.0f}")
    print_separator()

    # ── Fix 4: Kill switch check — abort scan if MDL triggered today ─
    if is_kill_switch_active():
        print("\n  🔴 KILL SWITCH ACTIVE — Max Daily Loss triggered today.")
        print("  All trading is blocked until tomorrow. No scan will execute.")
        return []

    # ── v22: Reconciliation halt check — abort scan if broker drift is CRITICAL ─
    if is_reconcile_halted():
        reason = reconcile_halt_reason()
        print(f"\n  🔴 RECONCILE HALT ACTIVE — {reason}")
        print("  Trading blocked. Fix drift then run: python main.py --reconcile-override")
        logger.critical(f"Scan aborted — reconcile halt active: {reason}")
        return []

    # ── v13: Expand universe + liquidity filter ───────────────────
    # If config requests a broader live universe, merge it with passed symbols
    live_universe = get_live_universe(tier=LIVE_SCAN_UNIVERSE, max_symbols=120)
    # Union: keep explicitly requested symbols + add liquid universe members
    symbols = list(dict.fromkeys(symbols + [s for s in live_universe if s not in symbols]))
    validate_cross_section(symbols, context="scan:")

    # ── Step 1: Quotes — WebSocket streaming or REST fallback ───
    if config.WEBSOCKET_ENABLED and is_ticker_alive():
        print(f"\n📡 Fetching live quotes via WebSocket stream ({len(symbols)} symbols)...")
        quotes = get_quotes_streaming(symbols)
    else:
        print(f"\n📡 Fetching live quotes via REST for {len(symbols)} symbols...")
        if getattr(config, "ASYNC_FETCH_ENABLED", True) and len(symbols) > 50:
            quotes = async_quotes_bulk(symbols)
        else:
            quotes = get_quotes_bulk(symbols)
    if not quotes:
        print("❌ No quotes returned. Check Kite credentials and market hours.")
        return []

    # v17: Dual-feed price reconciliation
    if getattr(config, "DUAL_FEED_ENABLED", True):
        try:
            recon = reconcile_bulk(quotes)
            h = feed_health_summary(recon)
            if h.get("diverged", 0) > 0:
                logger.warning(f"Dual-feed: {h['diverged']}/{h['total']} price divergences this cycle")
            for sym, res in recon.items():
                if sym in quotes and res.validated_ltp > 0:
                    quotes[sym]["ltp"] = res.validated_ltp
                if res.circuit_open and sym in quotes:
                    logger.warning(f"Removing {sym}: dual-feed circuit open — price integrity uncertain")
                    del quotes[sym]
        except Exception as _dfe:
            logger.warning(f"Dual-feed reconciliation error: {_dfe}")

    missing = [s for s in symbols if s not in quotes]
    if missing:
        print(f"⚠️  No quote for: {', '.join(missing)}")

    current_prices = {sym: q["ltp"] for sym, q in quotes.items()}

    # v20: Publish atomic snapshot — all engines read same version this cycle (Issue #1 fix)
    _cycle_snapshot = TickSnapshotStore.publish(quotes)

    # ── Fix 1 + HMM: Market Regime Detection ─────────────────
    # HMM fits a probabilistic model to Nifty return+vol history.
    # Falls back to simple EMA/ADX detector if hmmlearn not installed.
    regime     = "bull"   # safe default
    hmm_result = None
    nifty_df   = None

    # v17: Macro regime overlay — VIX, P/E, FII, repo rate composite
    _macro_overlay = {}
    try:
        from macro_regime import get_macro_overlay
        _macro_overlay = get_macro_overlay()
        _macro_mult    = _macro_overlay.get("size_multiplier", 1.0)
        if _macro_overlay.get("regime") in ("RISK_OFF", "PANIC", "BEAR_MACRO"):
            print(f"  🌐 Macro: {_macro_overlay.get('regime','?')} — {_macro_overlay.get('regime','?') + f" score={_macro_overlay.get('composite_score',0):.2f}"}")
        else:
            print(f"  🌐 Macro: {_macro_overlay.get('regime','?')} "
                  f"(mult={_macro_mult:.2f}  score={_macro_overlay.get('composite_score',0):.2f})")
    except Exception as _me:
        pass   # macro overlay is supplementary, never blocks

    try:
        nifty_df = get_historical(config.MARKET_REGIME_SYMBOL)  # always daily for HMM
        if nifty_df is not None and len(nifty_df) >= 60:
            nifty_ind               = compute_all_indicators(nifty_df)
            regime, hmm_result      = detect_regime_hmm(nifty_df, nifty_ind)
        else:
            logger.warning("Could not fetch Nifty index data — defaulting to bull regime")
    except Exception as e:
        logger.warning(f"Regime detection failed: {e} — defaulting to bull")

    regime_icons = {"bull": "🟢 BULL", "bear": "🔴 BEAR", "range": "🟡 RANGE"}
    hmm_label    = " (HMM)" if hmm_result else " (EMA/ADX)"
    print(f"  🌍 Market Regime: {regime_icons.get(regime, regime)}{hmm_label}")
    if hmm_result:
        p = hmm_result["state_probs"]
        print(f"  📊 HMM confidence: bull={p['bull']:.0%}  range={p['range']:.0%}  bear={p['bear']:.0%}")

    # ── V9: FII/DII Alternative Data Overlay ─────────────────
    fiidii_sig = get_fiidii_signal()
    regime     = fiidii_regime_adjust(regime, fiidii_sig)
    fii_icons  = {"bullish": "🟢", "bearish": "🔴", "neutral": "🟡"}
    print(f"  {fii_icons.get(fiidii_sig['signal'], '⚪')} FII/DII ({fiidii_sig['latest_date']}): "
          f"{fiidii_sig['signal'].upper()}  "
          f"5d net ₹{fiidii_sig['fii_5d_net']:+,.0f}Cr  "
          f"({fiidii_sig['fii_buy_days']}▲/{fiidii_sig['fii_sell_days']}▼)")

    # Get regime-adaptive weights (HMM soft-probability blend or static fallback)
    adaptive_weights = get_adaptive_weights(hmm_result)
    adaptive_weights["macro_multiplier"] = _macro_overlay.get("size_multiplier", 1.0)

    # Extract soft state probs for the IC scoring layer (eliminates regime lag)
    # adaptive_weights["state_probs"] is always set (neutral 0.34/0.33/0.33 if no HMM)
    hmm_state_probs = adaptive_weights.get("state_probs")
    hmm_group_mults = adaptive_weights.get("group_multipliers", {})

    # ── Fix 4: Sector Exposure — count open positions per sector ─
    def get_sector(sym: str) -> str:
        return config.SECTOR_MAP.get(sym, "OTHER")

    sector_open: dict[str, int] = {}
    for sym in portfolio.positions:
        sec = get_sector(sym)
        sector_open[sec] = sector_open.get(sec, 0) + 1

    # ── v12: Boot smart exits from existing positions ─────────
    if getattr(config, "SMART_EXIT_ENABLED", True):
        load_exit_states_from_positions(portfolio.positions)

    # ── Step 2: Parallel historical data + indicators ────────
    # Uses ThreadPoolExecutor so all symbols fetch concurrently
    # (Kite allows parallel calls — rate limit is per second, not per connection)
    results     = []
    results_map = {}

    def _fetch_one(sym):
        quote          = quotes[sym]
        candle_interval = getattr(config, "CANDLE_INTERVAL", "day")
        df    = get_historical(sym, interval=candle_interval)
        min_bars = 30 if candle_interval == "day" else 150  # ~2 days of 5min bars
        _feat_vec_for_ic = None   # v15: initialised here, set in ML branch below
        if df is None or len(df) < min_bars:
            ind  = {}
            qr   = {"signal": "HOLD", "score": 0.0, "confidence": 0,
                    "regime": regime, "suggested_qty": None,
                    "reasoning": "Insufficient data"}
            ml_result = {"signal": "HOLD", "pred_return": 0.0, "pred_pct": 0.0,
                         "confidence": 0.0, "model_source": "none", "top_features": []}
        else:
            # v20: data integrity check before indicator computation
            if getattr(config, "DATA_VALIDATE_SERIES", True):
                if not validate_price_series(df, sym):
                    logger.warning(f"Data integrity failed for {sym} — skipping indicators")
                    ind  = {}
                    qr   = {"signal": "HOLD", "score": 0.0, "confidence": 0,
                            "regime": regime, "suggested_qty": None,
                            "reasoning": "Data integrity check failed"}
                    ml_result = {"signal": "HOLD", "pred_return": 0.0, "pred_pct": 0.0,
                                 "confidence": 0.0, "model_source": "none", "top_features": []}
                    return {
                        "symbol": sym, "ltp": quote["ltp"], "change_pct": quote["change_pct"],
                        "open": quote["open"], "high": quote["high"], "low": quote["low"],
                        "prev_close": quote["prev_close"], "volume": quote["volume"],
                        "indicators": {}, "recent_candles": [], "quant_signal": "HOLD",
                        "vol_regime": "NORMAL", "vol_tradeable": True,
                        "quant_score": 0.0, "quant_conf": 0, "quant_reason": "Data integrity failed",
                        "quant_regime": regime, "suggested_qty": None,
                        "ml_signal": "HOLD", "ml_pred_pct": 0.0, "ml_confidence": 0.0,
                        "ml_top_features": [], "ml_q10": 0.0, "ml_q90": 0.0,
                        "ml_interval": 1.0, "ml_source": "none", "ml_features": None,
                        "news_sentiment": "neutral", "news_score": 0.0,
                        "news_events": [], "news_conflicts": False,
                        "blacklisted": False, "sector": config.SECTOR_MAP.get(sym, "OTHER"),
                        "held": sym in portfolio.positions,
                        "entry_price": portfolio.positions.get(sym, {}).get("avg_price"),
                    }
            ind = compute_all_indicators(df)
            portfolio_val = portfolio.cash + sum(
                p["avg_price"] * p["qty"] for p in portfolio.positions.values()
            )
            # v17: Volatility regime filter — suppress BUY in EXTREME vol
            _vol_regime = volatility_regime_filter(df) if df is not None else {}
            _vol_tradeable = _vol_regime.get("tradeable", True)

            qr = quant_score(
                ind,
                portfolio.positions.get(sym),
                quote["ltp"],
                regime=regime,
                portfolio_val=portfolio_val,
                adaptive_weights=adaptive_weights,
            )

            # v17: MTF confluence gate — requires alignment across 3 timeframes
            # v20 fix: fetch all 3 required timeframes separately (Bug 2 fix)
            if getattr(config, "MTF_ENABLED", False) and _vol_tradeable:
                try:
                    df_15m = get_historical(sym, interval="15minute")
                    df_60m = get_historical(sym, interval="60minute")
                    _mtf = mtf_confluence(df, df_15m, df_60m, regime=regime)
                    _mtf_ok = _mtf.get("score", 0) >= getattr(config, "MTF_MIN_CONFLUENCE", 60)
                    if not _mtf_ok and qr.get("signal") == "BUY":
                        qr["signal"] = "HOLD"
                        qr["reasoning"] = (f"MTF confluence={_mtf.get('score',0)} "
                                           f"< {getattr(config,'MTF_MIN_CONFLUENCE',60)} — hold")
                except Exception:
                    pass   # never block trade on MTF failure

            # v17: Suppress BUY if volatility regime is EXTREME
            if not _vol_tradeable and qr.get("signal") == "BUY":
                qr["signal"] = "HOLD"
                qr["reasoning"] = f"VOL_EXTREME — ATR rank {_vol_regime.get('atr_pct_rank','?')}%"

            # ── v12: ML Model primary signal ─────────────────────
            # 1. Extract feature vector from the latest bar
            # 2. Run LightGBM+XGBoost ensemble → predict 5-day forward return
            # 3. ML signal replaces Gemini BUY/SELL decision as trade gate
            from ml_features import extract_features
            from ml_model import predict as ml_predict, predict_panel, panel_model_exists

            hmm_p = hmm_result.get("state_probs", {}) if hmm_result else {}
            feat_vec = extract_features(df, regime=regime, hmm_probs=hmm_p)
            ml_result = ml_predict(sym, feat_vec)
            # Store feature vector — retrieved by IC scorer in Step 3
            _feat_vec_for_ic = feat_vec

            # Blend with panel model if available (Fix 3 — cross-sectional model)
            # Panel model uses full 500-stock dataset, more statistically reliable
            try:
                if panel_model_exists():
                    # Use symbol name for stable lookup in PANEL_meta.json
                    # predict_panel() resolves the correct int_id from training metadata
                    panel_pred = predict_panel(feat_vec, symbol=sym)
                    if panel_pred != 0.0:
                        # Blend: 50% per-symbol + 50% panel (equal weight)
                        orig_pred = ml_result.get("pred_return", 0.0)
                        blended   = 0.5 * orig_pred + 0.5 * panel_pred
                        ml_result["pred_return"] = blended
                        ml_result["pred_pct"]    = round(blended * 100, 4)
                        ml_result["panel_used"]  = True
            except Exception as _pe:
                logger.debug(f"Panel blend failed for {sym} (non-fatal): {_pe}")

        # Pass last 5 candles as price action context for Gemini news
        recent = []
        if df is not None and len(df) >= 5:
            for _, row in df.tail(5).iterrows():
                recent.append({
                    "date":   str(row["date"])[:10],
                    "open":   float(row["open"]),
                    "high":   float(row["high"]),
                    "low":    float(row["low"]),
                    "close":  float(row["close"]),
                    "volume": float(row["volume"]),
                })

        # ── v12: News sentiment (async, cached 30min) ─────────────
        from gemini_news import get_news_sentiment
        news = get_news_sentiment(
            sym,
            ml_pred_pct  = ml_result.get("pred_pct", 0.0),
            ml_signal    = ml_result.get("signal", "HOLD"),
        )

        # ── v12: Blacklist check ──────────────────────────────────
        from trade_journal import is_blacklisted
        blacklisted = is_blacklisted(sym)

        return {
            "symbol":         sym,
            "ltp":            quote["ltp"],
            "change_pct":     quote["change_pct"],
            "open":           quote["open"],
            "high":           quote["high"],
            "low":            quote["low"],
            "prev_close":     quote["prev_close"],
            "volume":         quote["volume"],
            "indicators":     ind,
            "recent_candles": recent,
            "quant_signal":   qr["signal"],
            "vol_regime":     _vol_regime.get("regime","NORMAL"),
            "vol_tradeable":  _vol_tradeable,
            "quant_score":    qr["score"],
            "quant_conf":     qr["confidence"],
            "quant_reason":   qr["reasoning"],
            "quant_regime":   qr.get("regime", regime),
            "suggested_qty":  qr.get("suggested_qty"),
            # ── v12 ML ──────────────────────────────────────
            "ml_signal":      ml_result["signal"],
            "ml_pred_pct":    ml_result["pred_pct"],
            "ml_confidence":  ml_result["confidence"],
            "ml_top_features":ml_result.get("top_features", []),
            "ml_q10":         ml_result.get("q10", 0.0),
            "ml_q90":         ml_result.get("q90", 0.0),
            "ml_interval":    ml_result.get("interval_width", 1.0),
            "ml_source":      ml_result.get("model_source", "none"),
            "ml_features":    _feat_vec_for_ic,   # v15: for IC scorer in Step 3
            # ── v12 News ─────────────────────────────────────
            "news_sentiment": news.get("sentiment", "neutral"),
            "news_score":     news.get("sentiment_score", 0.0),
            "news_events":    news.get("key_events", []),
            "news_conflicts": news.get("conflicts_ml", False),
            # ── v12 Blacklist ─────────────────────────────────
            "blacklisted":    blacklisted,
            "sector":         config.SECTOR_MAP.get(sym, "OTHER"),
            "held":           sym in portfolio.positions,
            "entry_price":    portfolio.positions.get(sym, {}).get("avg_price"),
        }

    valid_syms = [s for s in symbols if s in quotes]
    print(f"\n📈 Fetching history + indicators for {len(valid_syms)} symbols in parallel...")
    # Cap workers at 4 — Kite historical API rate limit is ~3 req/s
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(_fetch_one, sym): sym for sym in valid_syms}
        for fut in as_completed(futures):
            sym = futures[fut]
            try:
                r = fut.result()
                results_map[sym] = r
                rsi_s = f"RSI={r['indicators'].get('rsi','—')}" if r["indicators"] else "no data"
                print(f"  ✓ {sym}: ₹{r['ltp']:,.2f} ({r['change_pct']:+.2f}%)  {rsi_s}  quant={r['quant_signal']}")
            except Exception as e:
                print(f"  ✗ {sym}: {e}")

    # Preserve original symbol order
    results = [results_map[s] for s in valid_syms if s in results_map]

    if not run_ai:
        return results

    # ── Step 3: v12/v13 — ML signal is already in results (computed in _fetch_one)
    # Gemini is now used ONLY for news sentiment (done per-symbol above).
    # We still run portfolio commentary via Gemini for the daily narrative.
    # ── v19: Cross-sectional momentum filter ────────────────────────────────
    # Rank each symbol's 20-day return vs universe. Suppress BUY for bottom quartile.
    _cs_momentum: dict = {}
    try:
        _returns_20d = {}
        for r in results:
            ind = r.get("indicators") or {}
            roc = ind.get("roc_10") or ind.get("roc_5")
            if roc is not None:
                _returns_20d[r["symbol"]] = float(roc)
        if len(_returns_20d) >= 10:
            _vals = sorted(_returns_20d.values())
            _q25  = _vals[len(_vals) // 4]
            for r in results:
                sym = r["symbol"]
                _cs_momentum[sym] = _returns_20d.get(sym, 0.0)
                if _cs_momentum[sym] < _q25 and r.get("quant_signal") == "BUY":
                    r["quant_signal"] = "HOLD"
                    r["quant_reason"] = (r.get("quant_reason", "") +
                        f" [cs_mom={_cs_momentum[sym]:+.2f} < Q25={_q25:+.2f} suppressed]")
            logger.debug(f"Cross-sectional momentum: Q25={_q25:.2f}, {len(_returns_20d)} symbols")
    except Exception as _cse:
        pass   # never block scan on momentum filter failure

    # v20: Apply cross-sectional dynamic thresholds (Issue #3 fix)
    if len(results) >= 5:
        results = apply_dynamic_thresholds(
            results   = results,
            regime    = regime,
            hmm_probs = hmm_result.get("state_probs") if hmm_result else None,
        )

    print(f"\n📊 ML signals computed inline. Running IC-weighted scoring + portfolio optimiser...")

    for r in results:
        # ── v15: IC-weighted factor score with HMM soft-prob prior ──
        from ml_features import FEATURE_NAMES

        # Retrieve the feature vector stored per-symbol during _fetch_one
        # (stored as r["ml_features"] if the ML pipeline ran successfully)
        feat_vec = r.get("ml_features")
        if feat_vec is None:
            feat_vec = np.zeros(len(FEATURE_NAMES))

        # IC-weighted score — now blended with live HMM soft probs (no regime lag)
        ic_result = get_ic_weighted_score(
            features        = feat_vec,
            feature_names   = FEATURE_NAMES,
            regime          = regime,
            hmm_state_probs = hmm_state_probs,   # ← v15: soft probs, not hard label
        )

        # Use ML signal as the primary AI decision feed into arbiter
        r["ai_decision"]   = r.get("ml_signal", "HOLD")
        r["ai_confidence"] = r.get("ml_confidence", 0.0)
        r["ai_conf_raw"]   = r.get("ml_confidence", 0.0)
        r["ai_risk"]       = "LOW" if r.get("ml_confidence", 0) > 0.7 else (
                             "MEDIUM" if r.get("ml_confidence", 0) > 0.55 else "HIGH")
        r["ai_plain"]      = (
            f"ML model predicts {r.get('ml_pred_pct', 0):+.2f}% 5-day return "
            f"(Q10={r.get('ml_q10',0)*100:+.2f}% … Q90={r.get('ml_q90',0)*100:+.2f}%). "
            f"News: {r.get('news_sentiment','neutral')}. "
            f"{'⚠️ News conflicts ML signal!' if r.get('news_conflicts') else ''}"
        )
        r["ai_reason"]     = (
            f"Top features: {', '.join(f[0] for f in r.get('ml_top_features', [])[:3])}. "
            f"Model source: {r.get('ml_source','none')}. "
            f"Interval width: {r.get('ml_interval',1)*100:.2f}%."
        )
        r["ai_votes"]      = [r.get("ml_signal", "HOLD"), r.get("quant_signal", "HOLD")]
        r["ic_score"]      = ic_result.get("norm_score", 0.0)
        r["ic_quality"]    = ic_result.get("ic_quality", "prior")

    # ── v15: Flush realised IC observations (online learning + HMM prior) ─
    flush_realised_ics(current_prices, portfolio, hmm_state_probs=hmm_state_probs)

    # ── v13: Portfolio Optimiser (MVO + Ledoit-Wolf shrinkage) ────
    # Build target weights from ML predictions + IC scores
    ml_preds  = {r["symbol"]: r.get("ml_pred_pct", 0.0) / 100.0 for r in results}
    ic_scores = {r["symbol"]: r.get("ic_score", 0.0) for r in results}
    portfolio_val = portfolio.cash + sum(
        current_prices.get(s, p["avg_price"]) * p["qty"]
        for s, p in portfolio.positions.items()
    )

    # Fetch returns matrix for covariance estimation
    try:
        from risk_engine import _fetch_returns
        returns_df = _fetch_returns([r["symbol"] for r in results], days=252)
    except Exception:
        returns_df = None

    opt_result = build_target_portfolio(
        symbols           = [r["symbol"] for r in results],
        ml_predictions    = ml_preds,
        ic_scores         = ic_scores,
        returns_df        = returns_df,
        current_portfolio = portfolio.positions,
        portfolio_value   = portfolio_val,
    )

    # Store target weights in results for arbiter position sizing
    target_weights = opt_result.get("target_weights", {})
    for r in results:
        r["target_weight"] = target_weights.get(r["symbol"], 0.0)

    # ── v13: flush deferred disk writes once per scan ────────────────────
    flush_confidence_history()

    # ── Step 4: Portfolio commentary ─────────────────────────
    upnl = portfolio.unrealised_pnl(current_prices)
    commentary = portfolio_commentary(results, portfolio.cash, portfolio.positions, upnl)

    # ── Fix 4: Portfolio VaR ────────────────────────────────────
    var_result  = {}
    var_breach  = False
    if config.VAR_ENABLED and portfolio.positions:
        portfolio_val = portfolio.cash + sum(
            current_prices.get(s, p["avg_price"]) * p["qty"]
            for s, p in portfolio.positions.items()
        )
        var_result = compute_portfolio_var(
            portfolio.positions, current_prices, portfolio_val, nifty_df
        )
        var_breach = var_result.get("breach", False)

    # ── Fix 4: Max Daily Loss Kill Switch ────────────────────
    if portfolio.positions and check_max_daily_loss(portfolio, current_prices):
        print("\n  🚨 MAX DAILY LOSS KILL SWITCH TRIGGERED")
        print("  All positions sold. GTTs cancelled. Trading locked for today.")
        return []

    # ── Step 5: Print results ─────────────────────────────────
    print_separator("ANALYSIS RESULTS")
    for r in sorted(results, key=lambda x: -abs(x.get("quant_score", 0))):
        q_result = {
            "signal":        r["quant_signal"],
            "score":         r["quant_score"],
            "confidence":    r["quant_conf"],
            "regime":        r.get("quant_regime", regime),
            "suggested_qty": r.get("suggested_qty"),
        }
        ai_result = {
            "decision":    r.get("ai_decision", "SKIP"),
            "confidence":  r.get("ai_confidence", 0),
            "risk":        r.get("ai_risk", "?"),
            "plain_english": r.get("ai_plain", ""),
            "reason":      r.get("ai_reason", ""),
            "consensus_votes": r.get("ai_votes", []),
        }
        print_stock_result(r["symbol"], quotes[r["symbol"]], r["indicators"], q_result, ai_result)

    print_separator("PORTFOLIO COMMENTARY")
    print(f"\n  {commentary.get('market_commentary', '')}")
    if commentary.get("top_opportunity"):
        print(f"\n  🎯 Top opportunity: {commentary['top_opportunity']} — {commentary.get('top_opportunity_reason', '')}")
    print(f"  ⚠️  Risk:      {commentary.get('biggest_risk', '')}")
    print(f"  💼 Portfolio: {commentary.get('portfolio_health', '')}")

    # ── VaR Risk Report ───────────────────────────────────────
    if config.VAR_ENABLED and var_result:
        print_separator("PORTFOLIO RISK (VaR)")
        print_var_report(var_result)

    # ── Step 6: Auto trade suggestions ───────────────────────
    # Fix 4: Sector gate — skip BUY if sector already at max positions
    # Fix 5: Closed candle gate — never act on a still-forming candle
    print_separator("TRADE SIGNALS (v10 ARBITER)")

    candle_interval = getattr(config, "CANDLE_INTERVAL", "day")

    # ── v10: 30s reconcile check ────────────────────────────
    mismatch = maybe_reconcile(portfolio, current_prices)
    if mismatch:
        print("\n  🔴 Reconcile mismatch detected — positions liquidated. See log.")
        return []

    # ── v10: Partial exits and trailing stops ───────────────
    partial_triggered = check_partial_exits(portfolio, current_prices)
    if partial_triggered:
        print(f"\n  💰 Partial exit (+3%) triggered: {', '.join(partial_triggered)}")

    trail_triggered = check_trailing_stops(portfolio, current_prices)
    if trail_triggered:
        print(f"\n  🔻 Trailing stop fired: {', '.join(trail_triggered)}")

    # ── v12: Smart ATR-based tiered exits (per-symbol, separate from trailing stops) ──
    if getattr(config, "SMART_EXIT_ENABLED", True) and portfolio.positions:
        _smart_triggered = []
        for _sym, _pos in list(portfolio.positions.items()):
            _cprice = current_prices.get(_sym, _pos.get("avg_price", 0))
            try:
                _df_sym = results_map.get(_sym, {})
                _exit_actions = check_smart_exits(
                    symbol        = _sym,
                    current_price = _cprice,
                    current_high  = current_prices.get(_sym, _cprice),
                    df            = None,   # df not available here; smart_exit uses ATR from state
                    regime        = regime,
                    portfolio     = portfolio,
                )
                for _act in _exit_actions:
                    if _act.get("action") in ("PARTIAL_SELL", "FULL_SELL"):
                        _smart_triggered.append(_sym)
                        break
            except Exception as _se:
                logger.debug(f"check_smart_exits [{_sym}] non-fatal: {_se}")
        if _smart_triggered:
            print(f"\n  🎯 Smart exit triggered: {', '.join(_smart_triggered)}")

    # ── v10: Loss cooldown status ────────────────────────────
    loss_status = get_loss_status()
    if loss_status["in_cooldown"]:
        remaining = max(0, int(loss_status["cooldown_until"] - __import__("time").time()))
        print(f"\n  ⏸  60-min cooldown active ({loss_status['loss_count']} losses). "
              f"{remaining//60}m{remaining%60}s remaining — no new BUY.")

    # ── v10: Build AnalysisResult and run through Arbiter ───
    decisions: list[ArbiterDecision] = []

    for r in results:
        candle_ok  = is_candle_closed_v10(candle_interval)
        ws_age     = r.get("ws_age_sec", 0.0)

        ar = AnalysisResult(
            symbol           = r["symbol"],
            ltp              = r["ltp"],
            change_pct       = r.get("change_pct", 0),
            quant_signal     = r.get("quant_signal", "HOLD"),
            quant_score      = r.get("quant_score", 0),
            quant_confidence = r.get("quant_conf", 0),
            quant_reason     = r.get("quant_reason", ""),
            regime           = r.get("quant_regime", regime),
            hmm_available    = hmm_result is not None,
            hmm_probs        = hmm_result.get("state_probs", {}) if hmm_result else {},
            ai_decision      = r.get("ai_decision", "SKIP"),
            ai_confidence    = r.get("ai_confidence", 0),
            ai_confidence_raw= r.get("ai_conf_raw", 0),
            # Fix 4: pass feature vector + IC score for PnL attribution
            features         = (r.get("ml_features") or np.zeros(1)).tolist(),
            ic_score         = r.get("ic_score", 0.0),
            ai_risk          = r.get("ai_risk", "HIGH"),
            ai_votes         = r.get("ai_votes", []),
            ai_plain         = r.get("ai_plain", ""),
            ai_reason        = r.get("ai_reason", ""),
            stoch_rsi_k      = r.get("indicators", {}).get("stoch_rsi_k"),
            stoch_rsi_d      = r.get("indicators", {}).get("stoch_rsi_d"),
            obv_divergence   = r.get("indicators", {}).get("obv_divergence"),
            candle_pattern   = r.get("indicators", {}).get("candle_pattern"),
            held             = r["held"],
            entry_price      = r.get("entry_price"),
            suggested_qty    = r.get("suggested_qty"),
            sector           = r.get("sector", "OTHER"),
            candle_closed    = candle_ok,
            ws_age_sec       = ws_age,
            # v24: ML quantile fields for uncertainty-weighted Kelly sizing
            ml_pred_return   = r.get("ml_pred_pct", 0.0) / 100.0,
            ml_q10           = r.get("ml_q10", 0.0),
            ml_q90           = r.get("ml_q90", 0.0),
            ml_interval_width= r.get("ml_interval", 1.0),
        )

        # v28: log full AnalysisResult to event_log for replay engine
        try:
            from event_log import log_signal
            log_signal(
                symbol     = ar.symbol,
                signal     = ar.quant_signal,
                score      = ar.quant_score,
                confidence = ar.ai_confidence,
                source     = "arbiter_input",
                extra      = {
                    "ai_decision":      ar.ai_decision,
                    "regime":           ar.regime,
                    "ltp":              ar.ltp,
                    "change_pct":       ar.change_pct,
                    "quant_confidence": ar.quant_confidence,
                    "ai_risk":          ar.ai_risk,
                    "ai_votes":         ar.ai_votes,
                    "ml_pred_return":   ar.ml_pred_return,
                    "ml_q10":           ar.ml_q10,
                    "ml_q90":           ar.ml_q90,
                    "ml_interval_width": ar.ml_interval_width,
                    "stoch_rsi_k":      ar.stoch_rsi_k,
                    "obv_divergence":   ar.obv_divergence,
                    "candle_pattern":   ar.candle_pattern,
                    "sector":           ar.sector,
                    "ws_age_sec":       ar.ws_age_sec,
                    "candle_closed":    ar.candle_closed,
                    "ic_score":         ar.ic_score,
                },
            )
        except Exception:
            pass

        decision = arbiter_execute(
            analysis       = ar,
            portfolio      = portfolio,
            current_prices = current_prices,
            var_breach     = var_breach,
            sector_counts  = sector_open,
        )
        decisions.append(decision)

        # Fix (v11): update sector_open immediately after a confirmed BUY so the
        # sector cap is enforced within the current scan cycle, not just across cycles.
        # Previously sector_open was built once before the loop — two stocks from the
        # same sector could both pass the cap check in a single scan.
        if decision.action == "BUY":
            bought_sec = r.get("sector", "OTHER")
            sector_open[bought_sec] = sector_open.get(bought_sec, 0) + 1

        # Print decision with gate info
        if decision.action == "BUY":
            print(f"\n  ✅ ARBITER BUY  {decision.symbol:<12} ₹{decision.ltp:,.2f}  {decision.reason}")
        elif decision.action == "SELL":
            print(f"\n  ✅ ARBITER SELL {decision.symbol:<12} ₹{decision.ltp:,.2f}  {decision.reason}")
        elif decision.gate_failed:
            print(f"  ⏸  {decision.symbol:<12} SKIP [{decision.gate_failed}] {decision.reason}")

    # Summary
    buys  = [d for d in decisions if d.action == "BUY"]
    sells = [d for d in decisions if d.action == "SELL"]
    skips = [d for d in decisions if d.action == "SKIP"]

    print(f"\n  Arbiter summary: {len(buys)} BUY  {len(sells)} SELL  {len(skips)} SKIP")

    # Show pending partial exits and trailing stops
    pending = pending_exits_summary()
    if pending:
        print(f"\n  💰 Pending partial exits (+3%):")
        for p in pending:
            status = "✅ triggered" if p["triggered"] else f"target ₹{p['target_price']:.2f}"
            print(f"     {p['symbol']}: sell {p['half_qty']} qty — {status}")

    stops = trailing_stops_summary()
    if stops:
        print(f"\n  🔻 Trailing stops active:")
        for s in stops:
            print(f"     {s['symbol']}: stop=₹{s['current_stop']:.2f}  peak=₹{s['peak_price']:.2f}  trail={s['trail_pct']}%")

    # ── v15: Write Prometheus metrics snapshot (atomic, ~0.1ms, never raises) ─
    try:
        from factor_monitor import execution_quality_report as _eq_report
        _exec_quality = _eq_report(n=200)
    except Exception:
        _exec_quality = None

    write_scan_metrics(
        results          = results,
        portfolio        = portfolio,
        regime           = regime,
        hmm_result       = hmm_result,
        var_result       = var_result if config.VAR_ENABLED else {},
        current_prices   = current_prices,
        kill_switch      = is_kill_switch_active(),
        symbols_scanned  = len(results),
        exec_quality     = _exec_quality,   # v23: P50/P99 latency SLA
    )

    # v24: Event log — snapshot every scan cycle
    try:
        from event_log import log_snapshot
        port_snap = {
            "cash":      portfolio.cash,
            "positions": {s: {"qty": p["qty"], "avg_price": p.get("avg_price", 0)}
                          for s, p in portfolio.positions.items()},
        }
        log_snapshot(port_snap, current_prices)
    except Exception:
        pass

    return results


# ─────────────────────────────────────────────────────────────
# CLI Commands
# ─────────────────────────────────────────────────────────────

def cmd_portfolio(portfolio: Portfolio):
    quotes = {}
    try:
        all_syms = list(portfolio.positions.keys())
        if all_syms:
            q = get_quotes_bulk(all_syms)
            quotes = {sym: d["ltp"] for sym, d in q.items()}
    except Exception:
        pass

    s = portfolio.summary(quotes)
    print_separator("PORTFOLIO SUMMARY")
    print(f"\n  Cash:            ₹{s['cash']:>12,.2f}")
    print(f"  Total equity:    ₹{s['equity']:>12,.2f}")
    print(f"  Unrealised P&L:  ₹{s['unrealised_pnl']:>+12,.2f}")
    print(f"  Realised P&L:    ₹{s['realised_net']:>+12,.2f}")
    print(f"  Total P&L:       ₹{s['total_pnl']:>+12,.2f}")
    print(f"  Win rate:        {s['win_rate']:>11.1f}%")
    print(f"  Closed trades:   {s['total_trades']:>12}")

    print_separator("P&L BREAKDOWN")
    print(f"  Gross realised P&L: ₹{s.get('realised_gross', 0):>+12,.2f}")
    print(f"  Total charges paid: ₹{s.get('total_charges', 0):>12,.2f}  (STT + GST + exchange + DP)")
    print(f"  Net realised P&L:   ₹{s.get('realised_net', 0):>+12,.2f}")
    if s["total_trades"] > 0:
        print(f"  Avg win:  ₹{s.get('avg_win', 0):>+8,.0f}  |  Avg loss: ₹{s.get('avg_loss', 0):>+8,.0f}  |  R:R = {s.get('risk_reward', 0):.2f}")

    if s["open_positions"]:
        print_separator("OPEN POSITIONS")
        for sym, pos in s["open_positions"].items():
            pnl_s = f"₹{pos['pnl']:+,.0f} ({pos['pnl_pct']:+.2f}%)" if pos["pnl"] is not None else "N/A"
            ltp_s = f"₹{pos['ltp']:,.2f}" if pos["ltp"] else "N/A"
            charges_s = f"buy charges ₹{pos.get('buy_charges', 0):.0f}"
            print(f"  {sym:<12} {pos['qty']:>5} qty @ ₹{pos['avg_price']:,.2f}  LTP={ltp_s}  P&L={pnl_s}  ({charges_s})")


def cmd_trades(portfolio: Portfolio, limit: int = 20):
    print_separator(f"LAST {limit} TRADES")
    trades = [t for t in portfolio.trades if t.get("side") == "SELL"][-limit:]
    if not trades:
        print("  No closed trades yet.")
        return
    for t in reversed(trades):
        pnl_s = f"₹{t['pnl']:+,.0f} ({t.get('pnl_pct', 0):+.2f}%)" if t.get("pnl") is not None else ""
        print(f"  {t['time'][:16]}  {t['side']:<4} {t['symbol']:<12} ×{t['qty']:>4}  @₹{t['price']:>10,.2f}  {pnl_s}")


# ─────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────

def main():
    # Fail fast on placeholder API keys (Design 16 fix)
    try:
        config._validate_api_keys()
    except RuntimeError as _cfg_err:
        print(_cfg_err); return

    parser = argparse.ArgumentParser(description="NIFTY EDGE AI — Real Kite + Gemini Paper Trader")
    parser.add_argument("--login",         action="store_true",  help="Kite daily login flow")
    parser.add_argument("--upstox-login",  action="store_true",  help="Upstox daily login flow (market data token)")
    parser.add_argument("--sebi-report",   action="store_true",  help="Generate all SEBI regulatory reports and exit")
    parser.add_argument("--capacity",      action="store_true",  help="Run capacity decay analysis and exit")
    parser.add_argument("--scan",      action="store_true",  help="Run one scan cycle")
    parser.add_argument("--watch",     action="store_true",  help="Continuous scan loop")
    parser.add_argument("--portfolio", action="store_true",  help="Show portfolio summary")
    parser.add_argument("--trades",    action="store_true",  help="Show trade history")
    parser.add_argument("--buy",       type=str,             help="Paper buy SYMBOL at current price")
    parser.add_argument("--sell",      type=str,             help="Paper sell SYMBOL at current price")
    parser.add_argument("--symbols",   type=str,             help="Comma-separated symbols to scan")
    parser.add_argument("--preset",    type=str,             choices=list(config.PRESETS.keys()),
                                                             help="Use a preset watchlist")
    parser.add_argument("--no-ai",     action="store_true",  help="Skip Gemini AI (quant only)")
    parser.add_argument("--factor-report", action="store_true", help="Print IC factor health + execution quality report")
    parser.add_argument("--interval",  type=int,             default=config.SCAN_INTERVAL_SEC,
                                                             help="Watch loop interval (seconds)")
    parser.add_argument("--auto-login", action="store_true", help="Selenium auto-login (needs selenium + pyotp)")
    parser.add_argument("--reconcile-override", action="store_true",
                        help="Clear active reconciliation halt and resume trading")
    args = parser.parse_args()

    print("\n" + "═"*70)
    print("  NIFTY EDGE AI  |  Real Kite Data  |  Gemini Analysis  |  Paper Trading")
    print("═"*70 + "\n")

    # v20: refresh RBI repo rate at startup (non-blocking)
    maybe_refresh_rbi_repo_rate()
    # v20: log factor health at startup so stale factors are visible immediately
    try:
        _fh = check_factor_health(alert=False)
        sunset_ct = sum(1 for v in _fh.values() if v["status"] == "sunset")
        if sunset_ct:
            logger.warning(f"⚠️  {sunset_ct} factor(s) currently sunset — run --factor-report for details")
    except Exception:
        pass

    if args.login:
        cmd_login()
        return

    if getattr(args, "upstox_login", False):
        cmd_upstox_login()
        return

    if getattr(args, "sebi_report", False):
        from sebi_reporter import run_all_reports
        paths = run_all_reports()
        print(f"\n✅ SEBI reports saved to sebi_reports/:")
        for p in paths:
            print(f"   {p.name}")
        return

    if getattr(args, "capacity", False):
        from capacity_engine import compute_portfolio_capacity, print_capacity_report
        syms = config.PRESETS.get(args.preset, config.PRESETS["nifty50"])
        mo   = getattr(config, "CAPACITY_MONTHS_DEPLOYED", 0.0)
        r    = compute_portfolio_capacity(syms, months_deployed=mo)
        print_capacity_report(r)
        return

    if getattr(args, "factor_report", False):
        print(sunset_report())
        print()
        print_execution_quality_report(200)
        # v25: add factor risk report
        try:
            from factor_risk import print_factor_report
            portfolio = Portfolio()
            prices    = {}
            try:
                from data_engine import get_quotes_bulk
                if portfolio.positions:
                    prices = {s: d["ltp"] for s, d in
                              get_quotes_bulk(list(portfolio.positions.keys())).items()}
            except Exception:
                pass
            print_factor_report(portfolio, prices)
        except Exception as _fre:
            logger.debug(f"Factor report CLI error: {_fre}")
        return

    # ── V8: Static IP whitelist check ────────────────────────
    if not check_static_ip():
        print("\n🔴 Aborting: IP mismatch. See log above.")
        sys.exit(1)

    # ── Ensure valid Kite token before anything else ──────────
    # Retry until 09:14 IST so a slow Selenium auto-login or a brief
    # TOTP race at market open does not hard-crash the bot.
    auto = getattr(args, "auto_login", False)
    if not ensure_token(auto=auto):
        from datetime import datetime as _dt
        import time as _time
        from alerts import alert as _alert

        _alert(
            "⚠️ Kite token unavailable at startup — retrying every 60 s "
            "until 09:14 IST. Set KITE_ACCESS_TOKEN or run --login manually."
        )
        print("⚠️  Token not ready — retrying until 09:14 IST (Ctrl-C to abort)...")
        gave_up = True
        while True:
            now = _dt.now()
            # Stop retrying once market is about to open
            if now.hour > 9 or (now.hour == 9 and now.minute >= 14):
                break
            _time.sleep(60)
            if ensure_token(auto=auto):
                gave_up = False
                print("✅ Token acquired after retry.")
                break
            print(f"  [{_dt.now().strftime('%H:%M:%S')}] Still waiting for token...")

        if gave_up:
            _alert(
                "🔴 Kite token still unavailable at 09:14 IST — bot will not trade today. "
                "Manual login required: python main.py --login"
            )
            print("🔴 Token not available by 09:14 IST — exiting. Run: python main.py --login")
            sys.exit(1)

    # ── Warn if live trading is enabled ───────────────────────
    if not config.PAPER_TRADING:
        print("⚠️  *** LIVE TRADING MODE — REAL MONEY AT RISK ***")
        confirm = input("Type YES to continue: ").strip()
        if confirm != "YES":
            print("Aborted.")
            sys.exit(0)

    portfolio = Portfolio()

    # ── State reconciliation ──────────────────────────────────
    adopted = reconcile_positions(portfolio)
    if adopted:
        print(f"⚡ Reconciled {adopted} position(s) from Zerodha into bot state")

    # ── v27: Compliance initialisation (F&O ban list pre-load) ─
    try:
        from compliance import initialise as _compliance_init
        _compliance_init()
    except Exception as _ce:
        import logging as _logging
        _logging.getLogger(__name__).warning(f"Compliance init failed (non-fatal): {_ce}")

    # ── V8: Snapshot session-start equity for MTM kill switch ─
    record_session_start_equity(portfolio)

    # ── Upstox token — load saved token or warn ───────────────
    from upstox_token_manager import ensure_upstox_token
    if not ensure_upstox_token():
        print("⚠️  Upstox token not set — tick streaming and historical data will fall back to Kite REST.")
        print("   Run:  python main.py --upstox-login  to authenticate Upstox.")
    else:
        print("✅ Upstox token loaded (market data: tick stream + historical)")

    # ── v32: Broker router — start health monitor ─────────────
    try:
        from broker_router import start_health_monitor, get_broker_status
        start_health_monitor()
        bs = get_broker_status()
        print(f"✅ Broker router: primary={bs['active_broker'].upper()}  "
              f"failover={'ON' if config.BROKER_FAILOVER_ENABLED else 'OFF'}")
    except Exception as _bre:
        print(f"⚠️  Broker router init failed: {_bre}")

    # ── v32: SEBI — generate daily trade register at startup ──
    try:
        from sebi_reporter import generate_daily_register
        generate_daily_register()
    except Exception as _sebie:
        logger.debug(f"SEBI daily register (startup): {_sebie}")

    # ── WebSocket Ticker — start streaming before scan ────────
    if config.WEBSOCKET_ENABLED:
        if args.symbols:
            ws_symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        elif args.preset:
            ws_symbols = config.PRESETS[args.preset]
        else:
            ws_symbols = config.PRESETS["nifty50"]
        ws_ok = start_ticker(ws_symbols)
        if ws_ok:
            print(f"🔌 WebSocket streaming started ({len(ws_symbols)} symbols)")
        else:
            print(f"⚠️  WebSocket failed — falling back to REST polling")

    if args.portfolio:
        cmd_portfolio(portfolio)
        return

    # ── v22: Reconcile override ───────────────────────────────────
    if getattr(args, "reconcile_override", False):
        if is_reconcile_halted():
            reason = reconcile_halt_reason()
            reconcile_deactivate_kill_switch(operator="CLI --reconcile-override")
            print(f"✅ Reconcile halt cleared (was: {reason})")
            print("   Trading will resume on next scan/watch cycle.")
        else:
            print("ℹ️  No reconcile halt is currently active.")
        return

    if args.trades:
        cmd_trades(portfolio)
        return

    if args.buy:
        sym = args.buy.upper()
        quotes = get_quotes_bulk([sym])
        if sym not in quotes:
            print(f"❌ Could not get quote for {sym}")
            return
        result = portfolio.buy(sym, quotes[sym]["ltp"], "manual")
        if result["ok"]:
            t = result["trade"]
            print(f"✅ BUY  {sym} ×{t['qty']} @ ₹{t['price']:.2f} = ₹{t['amount']:,.0f}")
        else:
            print(f"❌ {result['reason']}")
        return

    if args.sell:
        sym = args.sell.upper()
        quotes = get_quotes_bulk([sym])
        if sym not in quotes:
            print(f"❌ Could not get quote for {sym}")
            return
        result = portfolio.sell(sym, quotes[sym]["ltp"], "manual")
        if result["ok"]:
            t = result["trade"]
            print(f"✅ SELL {sym} ×{t['qty']} @ ₹{t['price']:.2f}  P&L: ₹{t['pnl']:+,.0f} ({t['pnl_pct']:+.2f}%)")
        else:
            print(f"❌ {result['reason']}")
        return

    # Determine symbols for scan/watch
    if args.symbols:
        symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    elif args.preset:
        symbols = config.PRESETS[args.preset]
    else:
        symbols = config.PRESETS["nifty50"]

    run_ai = not args.no_ai

    if args.scan:
        scan_symbols(symbols, portfolio, run_ai=run_ai)
        cmd_portfolio(portfolio)
        return

    if args.watch:
        load_arbiter_state()   # Bug 6 fix: restore trailing stops + exits
        start_reconciler(portfolio)   # v20: broker drift detection + zombie order cleanup

        # v24: Log system startup event
        try:
            from event_log import log_system_event, compress_old_logs
            log_system_event("NIFTY EDGE v24 watch mode started",
                             extra={"symbols": len(symbols), "cash": portfolio.cash})
            compress_old_logs()   # compress logs older than COMPRESS_AFTER_DAYS
        except Exception:
            pass

        print(f"👁  Watch mode — scanning every {args.interval}s. Ctrl+C to stop.\n")

        # ── Hot Failover: acquire active-node lock ────────────
        failover_enabled = getattr(config, "FAILOVER_ENABLED", False)
        if failover_enabled:
            if not acquire_active_lock():
                print("🟡 Another node is active. Entering standby watchdog mode...")
                print("   This node will take over automatically if the active node stops.\n")

                def _on_takeover():
                    print("\n🟢 FAILOVER: This node is now ACTIVE — resuming watch loop\n")

                run_watchdog(on_takeover=_on_takeover, blocking=True)
                # After takeover returns, fall through and start the watch loop below

            start_heartbeat()
            status = failover_status()
            print(f"🔒 Active-node lock held by pid={status['pid']} on {status['hostname']}")

        last_heartbeat = 0.0   # Fix 3: hourly Telegram heartbeat
        while True:
            try:
                scan_symbols(symbols, portfolio, run_ai=run_ai)

                # ── v20: Periodic RBI repo rate refresh (every 6h) ─
                try:
                    maybe_refresh_rbi_repo_rate()
                except Exception:
                    pass

                # ── Fix 3: Hourly health-check heartbeat ────────
                now_ts = time.time()
                if now_ts - last_heartbeat >= 3600:
                    s = portfolio.summary()
                    details = (
                        f"Cash: ₹{s['cash']:,.0f}  |  "
                        f"Equity: ₹{s['equity']:,.0f}  |  "
                        f"P&L: ₹{s['total_pnl']:+,.0f}  |  "
                        f"Positions: {len(portfolio.positions)}"
                    )
                    alert_health_check("OK", details)
                    last_heartbeat = now_ts
                    logger.info("💓 Heartbeat sent to Telegram")

                # ── Fix 4: Abort watch if kill switch triggered ──
                if is_kill_switch_active():
                    print("\n  🔴 Kill switch active — watch mode terminated.")
                    stop_ticker()
                    stop_async_tracker()
                    failover_enabled = getattr(config, "FAILOVER_ENABLED", False)
                    if failover_enabled:
                        stop_heartbeat()
                        release_active_lock()
                    break

                # ── v22: Abort watch if reconcile halt active ──
                if is_reconcile_halted():
                    reason = reconcile_halt_reason()
                    print(f"\n  🔴 Reconcile halt active — {reason}")
                    print("  Watch paused. Fix drift then run: python main.py --reconcile-override")
                    logger.critical(f"Watch loop paused — reconcile halt: {reason}")
                    # Don't break — keep watch alive so positions are still managed
                    # but skip signal scanning on next tick


                # ── v14: EOD force-close sweep ─────────────────────
                # v20 fix: fetch current prices for EOD sweep (current_prices is
                # scoped inside scan_symbols; use REST fallback here — Bug 3 fix)
                _eod_syms = list(portfolio.positions.keys())
                _eod_prices = {}
                if _eod_syms:
                    try:
                        _eod_q = get_quotes_bulk(_eod_syms)
                        _eod_prices = {s: d["ltp"] for s, d in _eod_q.items()}
                    except Exception:
                        _eod_prices = {s: portfolio.positions[s]["avg_price"] for s in _eod_syms}
                eod_closed = eod_position_sweep(portfolio, _eod_prices)
                if eod_closed:
                    print(f"\n  ⏰ EOD sweep closed: {', '.join(eod_closed)}")

                save_arbiter_state()   # persist trailing stops + partial exits

                # v24: Weekly capacity analysis (every ~500 scans ≈ once/week at 60s interval)
                try:
                    _scan_n = getattr(main, "_v24_scan_count", 0) + 1
                    main._v24_scan_count = _scan_n
                    _CAPACITY_EVERY = getattr(config, "CAPACITY_SCAN_INTERVAL", 500)
                    if _scan_n % _CAPACITY_EVERY == 1:
                        from capacity_engine import compute_portfolio_capacity, print_capacity_report
                        _cap = compute_portfolio_capacity(
                            symbols=symbols,
                            current_aum=portfolio.cash + sum(
                                portfolio.positions.get(s, {}).get("avg_price", 0)
                                * portfolio.positions.get(s, {}).get("qty", 0)
                                for s in portfolio.positions
                            ),
                        )
                        print_capacity_report(_cap)
                        from event_log import log_system_event
                        log_system_event("capacity_analysis", extra={
                            "capacity_cr": _cap.get("capacity_cr"),
                            "utilisation": _cap.get("utilisation"),
                            "binding":     _cap.get("binding_constraint"),
                        })

                        # v25: Factor risk report alongside capacity
                        try:
                            from factor_risk import print_factor_report, compute_factor_exposure
                            if portfolio.positions:
                                print_factor_report(portfolio, current_prices)
                                _fe = compute_factor_exposure(portfolio, current_prices, regime)
                                log_system_event("factor_exposure", extra={
                                    "portfolio_beta":   _fe.get("portfolio_beta"),
                                    "beta_breach":      _fe.get("beta_breach"),
                                    "sizing_mult":      _fe.get("sizing_multiplier"),
                                    "macro":            _fe.get("macro_exposures"),
                                    "warnings":         _fe.get("factor_warnings"),
                                })
                        except Exception as _fe_e:
                            logger.debug(f"Factor risk report skipped (non-fatal): {_fe_e}")

                        # v25: VWAP curve diagnostic for held symbols
                        try:
                            from vwap_curve import print_volume_curve
                            _VWAP_DIAG = getattr(config, "VWAP_PRINT_CURVE_ON_REPORT", False)
                            if _VWAP_DIAG and portfolio.positions:
                                for _vsym in list(portfolio.positions.keys())[:2]:
                                    print_volume_curve(_vsym)
                        except Exception:
                            pass

                except Exception as _cap_e:
                    logger.debug(f"Capacity analysis skipped (non-fatal): {_cap_e}")

                print(f"\n⏱  Next scan in {args.interval}s...")
                time.sleep(args.interval)
            except KeyboardInterrupt:
                print("\n\n👋 Stopped.")
                save_arbiter_state()
                stop_ticker()
                stop_async_tracker()
                stop_reconciler()
                # ── Hot Failover: graceful shutdown ───────────
                failover_enabled = getattr(config, "FAILOVER_ENABLED", False)
                if failover_enabled:
                    stop_heartbeat()
                    release_active_lock()
                cmd_portfolio(portfolio)
                s = portfolio.summary()
                alert_daily_summary(
                    s["equity"], s["cash"], s["total_pnl"],
                    s["total_trades"], s["win_rate"]
                )
                break
        return

    # Default: show help
    parser.print_help()


if __name__ == "__main__":
    main()
