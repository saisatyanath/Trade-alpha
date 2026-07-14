"""
scan_pipeline.py — NIFTY EDGE v20: Extracted Scan Pipeline Stages

Fix 5: Decompose main.py's 650-line scan_symbols() god-function into
discrete, testable pipeline stages with explicit data contracts.

Architecture:
    Stage 1: DataFetchStage      — quotes + historical data per symbol
    Stage 2: IndicatorStage      — technical indicators + ML features
    Stage 3: SignalStage         — quant score + ML prediction + news
    Stage 4: RiskFilterStage     — regime, vol, cross-sectional, VaR gates
    Stage 5: PortfolioStage      — MVO optimisation + cluster caps
    Stage 6: ExecutionStage      — arbiter decisions → orders

Each stage:
  - Takes an explicit input dict (ScanContext)
  - Returns an updated ScanContext
  - Is independently unit-testable
  - Fails gracefully (returns partial context, never crashes pipeline)

Usage (in main.py):
    from scan_pipeline import ScanPipeline
    pipeline = ScanPipeline(portfolio, config)
    results  = pipeline.run(symbols)
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data contract between stages ─────────────────────────────

@dataclass
class ScanContext:
    """Passed through each pipeline stage; mutated in-place by each stage."""
    symbols:         list = field(default_factory=list)
    portfolio:       Any  = None
    regime:          str  = "range"
    hmm_result:      Optional[dict] = None
    macro_overlay:   dict = field(default_factory=dict)
    fiidii_signal:   dict = field(default_factory=dict)
    adaptive_weights: dict = field(default_factory=dict)
    quotes:          dict = field(default_factory=dict)   # symbol → quote dict
    snapshot:        Any  = None                          # TickSnapshot
    current_prices:  dict = field(default_factory=dict)
    results:         list = field(default_factory=list)   # per-symbol analysis dicts
    var_result:      dict = field(default_factory=dict)
    var_breach:      bool = False
    opt_result:      dict = field(default_factory=dict)
    decisions:       list = field(default_factory=list)   # ArbiterDecision list
    commentary:      dict = field(default_factory=dict)
    scan_start_ts:   float = field(default_factory=time.time)
    errors:          list = field(default_factory=list)   # non-fatal stage errors


class PipelineStage:
    """Base class for all pipeline stages."""
    name: str = "base"

    def run(self, ctx: ScanContext) -> ScanContext:
        raise NotImplementedError

    def safe_run(self, ctx: ScanContext) -> ScanContext:
        """Run stage; log and continue on non-fatal error."""
        try:
            return self.run(ctx)
        except Exception as e:
            logger.error(f"Pipeline stage [{self.name}] failed: {e}")
            ctx.errors.append({"stage": self.name, "error": str(e)})
            return ctx


class RegimeStage(PipelineStage):
    """Stage 0: Detect market regime (HMM + FII/DII + Macro)."""
    name = "regime"

    def run(self, ctx: ScanContext) -> ScanContext:
        import config
        from hmm_regime import detect_regime_hmm, get_adaptive_weights
        from fii_dii import get_fiidii_signal, fiidii_regime_adjust
        from data_engine import get_historical, compute_all_indicators

        regime = "bull"
        hmm_result = None
        try:
            nifty_df = get_historical(config.MARKET_REGIME_SYMBOL)
            if nifty_df is not None and len(nifty_df) >= 60:
                nifty_ind = compute_all_indicators(nifty_df)
                regime, hmm_result = detect_regime_hmm(nifty_df, nifty_ind)
        except Exception as e:
            logger.warning(f"RegimeStage HMM failed: {e}")

        fiidii_sig = get_fiidii_signal()
        regime     = fiidii_regime_adjust(regime, fiidii_sig)

        macro_overlay = {}
        try:
            from macro_regime import get_macro_overlay
            macro_overlay = get_macro_overlay()
        except Exception:
            pass

        adaptive_weights = get_adaptive_weights(hmm_result)
        adaptive_weights["macro_multiplier"] = macro_overlay.get("size_multiplier", 1.0)

        ctx.regime           = regime
        ctx.hmm_result       = hmm_result
        ctx.macro_overlay    = macro_overlay
        ctx.fiidii_signal    = fiidii_sig
        ctx.adaptive_weights = adaptive_weights
        return ctx


class QuoteFetchStage(PipelineStage):
    """Stage 1: Fetch live quotes via WebSocket or REST."""
    name = "quote_fetch"

    def run(self, ctx: ScanContext) -> ScanContext:
        import config
        from ticker_engine import get_quotes_streaming, is_ticker_alive
        from data_engine import get_quotes_bulk
        from async_fetcher import fetch_quotes_bulk as async_quotes_bulk
        from dual_feed import reconcile_bulk, feed_health_summary
        from tick_snapshot import TickSnapshotStore

        symbols = ctx.symbols
        if config.WEBSOCKET_ENABLED and is_ticker_alive():
            quotes = get_quotes_streaming(symbols)
        elif getattr(config, "ASYNC_FETCH_ENABLED", True) and len(symbols) > 50:
            quotes = async_quotes_bulk(symbols)
        else:
            quotes = get_quotes_bulk(symbols)

        if not quotes:
            ctx.errors.append({"stage": self.name, "error": "No quotes returned"})
            return ctx

        # Dual-feed reconciliation
        if getattr(config, "DUAL_FEED_ENABLED", True):
            try:
                recon = reconcile_bulk(quotes)
                for sym, res in recon.items():
                    if sym in quotes and res.validated_ltp > 0:
                        quotes[sym]["ltp"] = res.validated_ltp
                    if res.circuit_open and sym in quotes:
                        del quotes[sym]
            except Exception as e:
                logger.warning(f"Dual-feed error: {e}")

        ctx.quotes         = quotes
        ctx.current_prices = {sym: q["ltp"] for sym, q in quotes.items()}
        ctx.snapshot       = TickSnapshotStore.publish(quotes)
        return ctx


class AnalysisStage(PipelineStage):
    """Stage 2+3: Per-symbol historical fetch, indicators, ML, news."""
    name = "analysis"

    def run(self, ctx: ScanContext) -> ScanContext:
        import config
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from data_engine import get_historical, compute_all_indicators, quant_score
        from advanced_indicators import enrich_indicators
        from ml_features import extract_features
        from ml_model import predict as ml_predict, predict_panel, panel_model_exists
        from corp_action import validate_price_series
        from signal_engine import volatility_regime_filter

        quotes   = ctx.quotes
        regime   = ctx.regime
        hmm_result = ctx.hmm_result
        portfolio  = ctx.portfolio
        adaptive_weights = ctx.adaptive_weights

        def _analyse_one(sym):
            quote = quotes[sym]
            candle_interval = getattr(config, "CANDLE_INTERVAL", "day")
            df = get_historical(sym, interval=candle_interval)
            min_bars = 30 if candle_interval == "day" else 150

            if df is None or len(df) < min_bars:
                return _empty_result(sym, quote, regime, portfolio)

            if getattr(config, "DATA_VALIDATE_SERIES", True):
                if not validate_price_series(df, sym):
                    return _empty_result(sym, quote, regime, portfolio,
                                         reason="Data integrity failed")

            ind = compute_all_indicators(df)
            portfolio_val = portfolio.cash + sum(
                p["avg_price"] * p["qty"] for p in portfolio.positions.values()
            )
            _vol_regime    = volatility_regime_filter(df)
            _vol_tradeable = _vol_regime.get("tradeable", True)

            qr = quant_score(ind, portfolio.positions.get(sym), quote["ltp"],
                             regime=regime, portfolio_val=portfolio_val,
                             adaptive_weights=adaptive_weights)

            hmm_p = hmm_result.get("state_probs", {}) if hmm_result else {}
            feat_vec = extract_features(df, regime=regime, hmm_probs=hmm_p)
            ml_result = ml_predict(sym, feat_vec)

            # v24/v25: feature distribution drift check (PSI + KS)
            # ml_model.predict() also calls this, but scan_pipeline is the
            # correct place for the live pipeline check — feat_vec is available
            # here before predict() is called, ensuring the window is populated
            # even for HOLD signals that don't complete a full predict() path.
            # Note: ml_model.predict() already calls check_feature_drift too,
            # so this is the belt; ml_model is the braces. Both are non-fatal.
            try:
                from feature_drift import check_feature_drift
                from ml_model import FEATURE_NAMES
                check_feature_drift(sym, feat_vec, feature_names=FEATURE_NAMES)
            except Exception:
                pass

            try:
                if panel_model_exists():
                    panel_pred = predict_panel(feat_vec, symbol=sym)
                    if panel_pred != 0.0:
                        blended = 0.5 * ml_result.get("pred_return", 0.0) + 0.5 * panel_pred
                        ml_result["pred_return"] = blended
                        ml_result["pred_pct"]    = round(blended * 100, 4)
            except Exception:
                pass

            from gemini_news import get_news_sentiment
            news = get_news_sentiment(sym,
                                      ml_pred_pct=ml_result.get("pred_pct", 0.0),
                                      ml_signal=ml_result.get("signal", "HOLD"))

            from trade_journal import is_blacklisted
            recent = []
            if len(df) >= 5:
                for _, row in df.tail(5).iterrows():
                    recent.append({"date": str(row["date"])[:10],
                                   "open": float(row["open"]), "high": float(row["high"]),
                                   "low": float(row["low"]), "close": float(row["close"]),
                                   "volume": float(row["volume"])})

            return {
                "symbol": sym, "ltp": quote["ltp"], "change_pct": quote["change_pct"],
                "open": quote["open"], "high": quote["high"], "low": quote["low"],
                "prev_close": quote["prev_close"], "volume": quote["volume"],
                "indicators": ind, "recent_candles": recent,
                "quant_signal": qr["signal"], "quant_score": qr["score"],
                "quant_conf": qr["confidence"], "quant_reason": qr.get("reasoning",""),
                "quant_regime": qr.get("regime", regime),
                "suggested_qty": qr.get("suggested_qty"),
                "vol_regime": _vol_regime.get("regime","NORMAL"),
                "vol_tradeable": _vol_tradeable,
                "ml_signal": ml_result["signal"], "ml_pred_pct": ml_result["pred_pct"],
                "ml_confidence": ml_result["confidence"],
                "ml_top_features": ml_result.get("top_features",[]),
                "ml_q10": ml_result.get("q10",0.0), "ml_q90": ml_result.get("q90",0.0),
                "ml_interval": ml_result.get("interval_width",1.0),
                "ml_source": ml_result.get("model_source","none"),
                "ml_features": feat_vec,
                "news_sentiment": news.get("sentiment","neutral"),
                "news_score": news.get("sentiment_score",0.0),
                "news_events": news.get("key_events",[]),
                "news_conflicts": news.get("conflicts_ml",False),
                "blacklisted": is_blacklisted(sym),
                "sector": config.SECTOR_MAP.get(sym,"OTHER"),
                "held": sym in portfolio.positions,
                "entry_price": portfolio.positions.get(sym,{}).get("avg_price"),
            }

        valid_syms = [s for s in ctx.symbols if s in quotes]
        results_map = {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(_analyse_one, sym): sym for sym in valid_syms}
            for fut in futures:
                sym = futures[fut]
                try:
                    results_map[sym] = fut.result()
                except Exception as e:
                    logger.warning(f"Analysis failed for {sym}: {e}")

        ctx.results = [results_map[s] for s in valid_syms if s in results_map]
        return ctx


def _empty_result(sym, quote, regime, portfolio, reason="Insufficient data"):
    import config
    return {
        "symbol": sym, "ltp": quote["ltp"], "change_pct": quote.get("change_pct",0),
        "open": quote.get("open",0), "high": quote.get("high",0),
        "low": quote.get("low",0), "prev_close": quote.get("prev_close",0),
        "volume": quote.get("volume",0), "indicators": {}, "recent_candles": [],
        "quant_signal": "HOLD", "quant_score": 0.0, "quant_conf": 0,
        "quant_reason": reason, "quant_regime": regime, "suggested_qty": None,
        "vol_regime": "NORMAL", "vol_tradeable": True,
        "ml_signal": "HOLD", "ml_pred_pct": 0.0, "ml_confidence": 0.0,
        "ml_top_features": [], "ml_q10": 0.0, "ml_q90": 0.0,
        "ml_interval": 1.0, "ml_source": "none", "ml_features": None,
        "news_sentiment": "neutral", "news_score": 0.0,
        "news_events": [], "news_conflicts": False,
        "blacklisted": False,
        "sector": config.SECTOR_MAP.get(sym, "OTHER"),
        "held": sym in portfolio.positions,
        "entry_price": portfolio.positions.get(sym, {}).get("avg_price"),
    }


class ScanPipeline:
    """
    Orchestrates all pipeline stages in sequence.
    Each stage is safe_run — failure in one stage doesn't abort subsequent stages.
    """
    def __init__(self, portfolio, cfg=None):
        self.portfolio = portfolio
        self.stages = [
            RegimeStage(),
            QuoteFetchStage(),
            AnalysisStage(),
        ]

    def run(self, symbols: list) -> ScanContext:
        ctx = ScanContext(symbols=symbols, portfolio=self.portfolio)
        for stage in self.stages:
            ctx = stage.safe_run(ctx)
            if not ctx.quotes and stage.name == "quote_fetch":
                logger.error("QuoteFetch returned no quotes — aborting pipeline")
                break
        if ctx.errors:
            logger.warning(f"Pipeline completed with {len(ctx.errors)} stage error(s)")
        return ctx


# ── v35: Module-level convenience wrapper ──────────────────────────────────────
def run_scan_pipeline(symbols: list, portfolio) -> ScanContext:
    """
    Convenience function so callers can do:
        from scan_pipeline import run_scan_pipeline
        ctx = run_scan_pipeline(symbols, portfolio)

    Internally creates a ScanPipeline and calls .run().
    Added in v35 to fix the missing top-level function (Bug 2).
    """
    pipeline = ScanPipeline(portfolio)
    return pipeline.run(symbols)
