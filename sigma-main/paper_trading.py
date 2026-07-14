"""
paper_trading.py — NIFTY EDGE v35: Live Paper Trading Engine

Runs the complete production pipeline against live market data
with simulated fills — no real orders sent. Tracks a virtual
₹10L portfolio from market open to close with realistic:

  • Almgren-Chriss impact cost simulation (from market_impact.py)
  • Full NSE charge simulation via sebi_reporter.compute_transaction_costs()
    (STT, exchange charge, SEBI fee, GST, stamp duty, brokerage — all correct
    rates for MIS intraday trades)
  • VWAP-based fill price simulation (±0.5× impact from VWAP)
  • Drawdown tracking and Kelly scaling
  • Full event log (same NDJSON format as live trading)

Purpose:
  Paper trade for at least 20 sessions before going live with real capital.
  Paper P&L directly comparable to backtest because both use the same
  fill simulation model (system_backtester.py Mode 2 = same model).

  Key validation: paper_sharpe > 0.5 × backtest_sharpe → signal is real.
  If paper_sharpe ≈ 0 → overfitting or data snooping in backtest.

Usage:
  # Start paper trading (runs until market close or Ctrl+C)
  python paper_trading.py

  # Run for one scan cycle only (useful for testing)
  python paper_trading.py --one-shot

  # Show paper portfolio status
  python paper_trading.py --status

  # Compare paper P&L vs backtest expectations
  python paper_trading.py --validate

Architecture:
  PaperPortfolio — tracks virtual positions and cash
  PaperFillSimulator — simulates realistic fills using impact model
  PaperTradingLoop — main loop (mirrors main.py's scan cycle exactly)
  PaperArbiter — thin wrapper around real arbiter with fill simulation
"""

import json
import logging
import os
import time
from copy import deepcopy
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np

import config
from sebi_reporter import compute_transaction_costs as _compute_tc

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────
_PAPER_CAPITAL     = getattr(config, "PAPER_TRADING_CAPITAL",   1_000_000)  # ₹10L
_PAPER_STATE_FILE  = Path(__file__).parent / "paper_portfolio.json"
_PAPER_LOG_DIR     = Path(__file__).parent / "paper_logs"
_PAPER_LOG_DIR.mkdir(exist_ok=True)
_SCAN_INTERVAL_SEC = getattr(config, "PAPER_SCAN_INTERVAL_SEC", 300)        # 5 min
_MAX_POSITIONS     = getattr(config, "PAPER_MAX_POSITIONS",     5)
_SLIPPAGE_SIGMA    = 0.5      # fill price = VWAP ± (0.5 × impact_bps / 10000 × price)
# Transaction costs are computed by sebi_reporter.compute_transaction_costs()
# using the centralised config.py rates (MIS product type for intraday paper trades).

NSE_OPEN  = (9,  15)   # 9:15 AM
NSE_CLOSE = (15, 30)   # 3:30 PM


# ─────────────────────────────────────────────────────────────
# Paper Portfolio
# ─────────────────────────────────────────────────────────────

class PaperPortfolio:
    """Tracks virtual positions and cash for paper trading."""

    def __init__(self, initial_capital: float = _PAPER_CAPITAL):
        self.initial_capital = initial_capital
        self.cash:      float = initial_capital
        self.positions: dict  = {}   # {symbol: {qty, avg_price, entry_date}}
        self.trades:    list  = []   # all completed trades
        self.peak_nav:  float = initial_capital
        self.session_pnl: float = 0.0
        self._load()

    def _load(self):
        if _PAPER_STATE_FILE.exists():
            try:
                d = json.loads(_PAPER_STATE_FILE.read_text())
                self.cash        = float(d.get("cash",        self.initial_capital))
                self.positions   = d.get("positions",  {})
                self.trades      = d.get("trades",     [])
                self.peak_nav    = float(d.get("peak_nav",    self.initial_capital))
                logger.info(
                    f"Paper portfolio loaded: cash=₹{self.cash:,.0f} "
                    f"positions={list(self.positions.keys())}"
                )
            except Exception as e:
                logger.warning(f"Paper portfolio load failed: {e}")

    def save(self):
        try:
            _PAPER_STATE_FILE.write_text(json.dumps({
                "cash":       round(self.cash, 2),
                "positions":  self.positions,
                "trades":     self.trades[-200:],  # keep last 200
                "peak_nav":   round(self.peak_nav, 2),
                "updated_at": datetime.now().isoformat(),
            }, indent=2))
        except Exception as e:
            logger.warning(f"Paper portfolio save failed: {e}")

    def nav(self, prices: dict[str, float]) -> float:
        """Net asset value at current prices."""
        pos_value = sum(
            self.positions[s]["qty"] * prices.get(s, self.positions[s]["avg_price"])
            for s in self.positions
        )
        return self.cash + pos_value

    def update_peak(self, nav: float):
        if nav > self.peak_nav:
            self.peak_nav = nav

    def drawdown(self, nav: float) -> float:
        if self.peak_nav <= 0:
            return 0.0
        return max(0.0, (self.peak_nav - nav) / self.peak_nav)

    def buy(
        self,
        symbol:     str,
        qty:        int,
        fill_price: float,
        cost_bps:   float = 0.0,
    ) -> dict:
        """Simulate a BUY fill with full MIS intraday charge breakdown."""
        value    = qty * fill_price
        charges  = _compute_tc(symbol, "BUY", qty, fill_price, product="MIS")
        tc       = charges["total_charges"] + value * cost_bps / 10_000
        total_out = value + tc

        if total_out > self.cash:
            # Reduce qty to fit available cash (rough: 98% of cash, iterate once)
            max_qty = int((self.cash * 0.98) / fill_price)
            if max_qty <= 0:
                return {"ok": False, "reason": "insufficient_cash"}
            qty       = max_qty
            value     = qty * fill_price
            charges   = _compute_tc(symbol, "BUY", qty, fill_price, product="MIS")
            tc        = charges["total_charges"] + value * cost_bps / 10_000
            total_out = value + tc

        self.cash -= total_out

        if symbol in self.positions:
            pos = self.positions[symbol]
            total_qty    = pos["qty"] + qty
            total_cost   = pos["qty"] * pos["avg_price"] + value
            pos["qty"]   = total_qty
            pos["avg_price"] = total_cost / total_qty
        else:
            self.positions[symbol] = {
                "qty":        qty,
                "avg_price":  fill_price,
                "entry_date": date.today().isoformat(),
                "entry_price": fill_price,
            }

        trade = {
            "ts":         datetime.now().isoformat(),
            "symbol":     symbol,
            "side":       "BUY",
            "qty":        qty,
            "price":      round(fill_price, 2),
            "value_inr":  round(value, 2),
            "cost_bps":   round(cost_bps, 2),
            "tc_inr":     round(tc, 2),
            "charges":    charges,   # full breakdown: brokerage, stamp, exchange, sebi, gst
        }
        self.trades.append(trade)
        logger.info(
            f"PAPER BUY {symbol}: {qty}@₹{fill_price:.2f} "
            f"value=₹{value:,.0f} TC=₹{tc:.0f} cost={cost_bps:.1f}bps"
        )
        return {"ok": True, **trade}

    def sell(
        self,
        symbol:     str,
        qty:        Optional[int] = None,
        fill_price: float = 0.0,
        cost_bps:   float = 0.0,
        reason:     str = "signal",
    ) -> dict:
        """Simulate a SELL fill."""
        if symbol not in self.positions:
            return {"ok": False, "reason": "not_held"}

        pos = self.positions[symbol]
        if qty is None or qty >= pos["qty"]:
            qty = pos["qty"]
            del self.positions[symbol]
        else:
            pos["qty"] -= qty

        value   = qty * fill_price
        charges = _compute_tc(symbol, "SELL", qty, fill_price, product="MIS")
        tc      = charges["total_charges"] + value * cost_bps / 10_000
        self.cash += value - tc

        entry_price = pos.get("entry_price", fill_price)
        pnl         = (fill_price - entry_price) * qty - tc

        trade = {
            "ts":         datetime.now().isoformat(),
            "symbol":     symbol,
            "side":       "SELL",
            "qty":        qty,
            "price":      round(fill_price, 2),
            "value_inr":  round(value, 2),
            "cost_bps":   round(cost_bps, 2),
            "tc_inr":     round(tc, 2),
            "pnl_inr":    round(pnl, 2),
            "reason":     reason,
            "charges":    charges,   # full breakdown: stt, exchange, sebi, gst, brokerage
        }
        self.trades.append(trade)
        self.session_pnl += pnl

        logger.info(
            f"PAPER SELL {symbol}: {qty}@₹{fill_price:.2f} "
            f"P&L=₹{pnl:+,.0f} reason={reason}"
        )
        return {"ok": True, **trade}

    def status(self, prices: dict[str, float]) -> dict:
        nav_val = self.nav(prices)
        self.update_peak(nav_val)
        total_pnl = nav_val - self.initial_capital
        return {
            "nav":           round(nav_val, 2),
            "cash":          round(self.cash, 2),
            "positions":     len(self.positions),
            "total_pnl":     round(total_pnl, 2),
            "total_pnl_pct": round(total_pnl / self.initial_capital * 100, 2),
            "session_pnl":   round(self.session_pnl, 2),
            "drawdown_pct":  round(self.drawdown(nav_val) * 100, 2),
            "peak_nav":      round(self.peak_nav, 2),
            "n_trades":      len(self.trades),
        }


# ─────────────────────────────────────────────────────────────
# Paper Fill Simulator
# ─────────────────────────────────────────────────────────────

class PaperFillSimulator:
    """Simulates realistic fill prices using the impact model."""

    @staticmethod
    def simulate_fill(
        symbol:    str,
        qty:       int,
        ltp:       float,
        adv:       float,
        sigma:     float,
        side:      str = "BUY",
    ) -> tuple[float, float]:
        """
        Simulate fill price and impact cost.

        Returns: (fill_price, impact_bps)

        Fill price = LTP ± impact/2 ± random noise
          (half the impact is adverse, half is random)
        """
        try:
            from market_impact import get_impact_cost
            impact = get_impact_cost(qty, ltp, adv, sigma)
            impact_bps = impact["total_bps"]
        except Exception:
            impact_bps = 15.0   # fallback estimate

        # Fill price: VWAP ± (slippage)
        # BUY: pay LTP + half impact (adverse selection)
        # SELL: receive LTP - half impact
        direction = 1 if side == "BUY" else -1
        adverse   = direction * (impact_bps / 2) / 10_000 * ltp

        # Random component (market microstructure noise)
        noise_bps = np.random.normal(0, _SLIPPAGE_SIGMA * impact_bps / 10_000 * ltp)

        fill_price = max(ltp + adverse + noise_bps, 0.01)
        return round(fill_price, 2), round(impact_bps, 2)


# ─────────────────────────────────────────────────────────────
# Paper Trading Loop
# ─────────────────────────────────────────────────────────────

class PaperTradingLoop:
    """
    Main paper trading engine. Mirrors main.py's scan cycle
    but sends no real orders.
    """

    def __init__(self):
        self.portfolio  = PaperPortfolio()
        self.simulator  = PaperFillSimulator()
        self.log_file   = _PAPER_LOG_DIR / f"paper_{date.today()}.ndjson"
        self._running   = False

    def _log_event(self, event_type: str, data: dict):
        """Write to paper trading NDJSON event log."""
        try:
            with open(self.log_file, "a") as f:
                f.write(json.dumps({
                    "ts":   datetime.now().isoformat(),
                    "type": event_type,
                    **data
                }) + "\n")
        except Exception:
            pass

    def _is_market_hours(self) -> bool:
        now = datetime.now()
        if now.weekday() >= 5:   # weekend
            return False
        t = (now.hour, now.minute)
        return NSE_OPEN <= t < NSE_CLOSE

    def _get_prices_and_data(self, symbols: list[str]) -> dict:
        """Fetch live prices for a symbol list."""
        try:
            from data_engine import get_quotes_bulk
            return get_quotes_bulk(symbols) or {}
        except Exception as e:
            logger.debug(f"Paper: price fetch failed: {e}")
            return {}

    def _run_scan(self) -> list[dict]:
        """
        Run one scan cycle — identical to main.py but with paper fills.
        Returns list of paper trade dicts.
        """
        trades_this_scan = []

        try:
            # Import the full production signal pipeline
            from main import _fetch_one
            from universe_manager import get_live_universe
            from hmm_regime import detect_regime_hmm
            from data_engine import get_historical, compute_all_indicators

            symbols = get_live_universe()
            if not symbols:
                return []

            # Get Nifty regime
            nifty_df = get_historical(getattr(config, "MARKET_REGIME_SYMBOL", "NIFTY 50"))
            regime = "range"
            if nifty_df is not None and len(nifty_df) >= 60:
                nifty_ind = compute_all_indicators(nifty_df)
                regime, _ = detect_regime_hmm(nifty_df, nifty_ind)

            # Fetch prices
            prices = self._get_prices_and_data(symbols)
            current_nav = self.portfolio.nav({s: d.get("ltp", 0) for s, d in prices.items()})
            self.portfolio.update_peak(current_nav)

            # Drawdown check — mirror kelly_sizer.drawdown_scale
            from kelly_sizer import drawdown_scale
            dd_scale, dd_frac, dd_tier = drawdown_scale(current_nav)
            if dd_tier == "floor":
                logger.warning(f"PAPER: drawdown {dd_frac:.1%} — floor sizing ({dd_tier})")

            # Run signal pipeline for each symbol
            for symbol in symbols[:30]:   # cap at 30 for speed
                try:
                    result = _fetch_one(symbol, regime=regime)
                    if result is None:
                        continue

                    ai_decision = result.get("ai_decision", "HOLD")
                    confidence  = result.get("ai_confidence", 0.5)
                    ltp         = float(result.get("ltp", 0) or 0)

                    if ltp <= 0:
                        continue

                    # BUY logic
                    if (
                        ai_decision == "BUY"
                        and confidence >= 0.60
                        and symbol not in self.portfolio.positions
                        and len(self.portfolio.positions) < _MAX_POSITIONS
                    ):
                        # Size: Kelly-informed but capped at 15% NAV
                        target_pct = min(
                            confidence * 0.12 * dd_scale,   # up to 12% at full confidence
                            0.15,
                        )
                        alloc   = current_nav * target_pct
                        qty     = max(1, int(alloc / ltp))
                        adv     = float(result.get("adv", ltp * 100_000))
                        sigma   = float(result.get("realvol_20", 0.015) or 0.015)

                        fill_price, impact_bps = self.simulator.simulate_fill(
                            symbol, qty, ltp, adv, sigma, "BUY"
                        )

                        trade = self.portfolio.buy(symbol, qty, fill_price, impact_bps)
                        if trade.get("ok"):
                            trades_this_scan.append(trade)
                            self._log_event("PAPER_BUY", {
                                "symbol": symbol, "qty": qty,
                                "fill": fill_price, "impact_bps": impact_bps,
                                "confidence": confidence, "regime": regime,
                                "dd_scale": dd_scale,
                            })

                    # SELL logic
                    elif ai_decision == "SELL" and symbol in self.portfolio.positions:
                        pos = self.portfolio.positions[symbol]
                        qty = pos["qty"]
                        adv = float(result.get("adv", ltp * 100_000))
                        sigma = float(result.get("realvol_20", 0.015) or 0.015)

                        fill_price, impact_bps = self.simulator.simulate_fill(
                            symbol, qty, ltp, adv, sigma, "SELL"
                        )

                        trade = self.portfolio.sell(symbol, qty, fill_price, impact_bps, "signal")
                        if trade.get("ok"):
                            trades_this_scan.append(trade)
                            self._log_event("PAPER_SELL", {
                                "symbol": symbol, "qty": qty,
                                "fill": fill_price, "impact_bps": impact_bps,
                                "pnl": trade.get("pnl_inr"), "regime": regime,
                            })

                except Exception as e:
                    logger.debug(f"Paper scan error for {symbol}: {e}")

            # Log portfolio snapshot
            prices_simple = {s: d.get("ltp", 0) for s, d in prices.items()}
            status = self.portfolio.status(prices_simple)
            self._log_event("PAPER_SNAPSHOT", status)
            self.portfolio.save()

            logger.info(
                f"PAPER SCAN: {len(trades_this_scan)} trades  "
                f"NAV=₹{status['nav']:,.0f} "
                f"P&L={status['total_pnl_pct']:+.2f}% "
                f"DD={status['drawdown_pct']:.1f}%  "
                f"Positions={status['positions']}"
            )

        except Exception as e:
            logger.error(f"Paper scan failed: {e}")

        return trades_this_scan

    def run(self, one_shot: bool = False):
        """Run paper trading loop until market close."""
        logger.info(f"PAPER TRADING START — capital=₹{_PAPER_CAPITAL:,}")
        self._log_event("SESSION_START", {
            "capital": _PAPER_CAPITAL,
            "date": date.today().isoformat(),
        })
        self._running = True

        try:
            while self._running:
                if not self._is_market_hours():
                    if one_shot:
                        logger.info("Paper: outside market hours, running one scan anyway")
                        self._run_scan()
                        break
                    logger.debug("Paper: outside market hours — sleeping 60s")
                    time.sleep(60)
                    continue

                self._run_scan()

                if one_shot:
                    break

                time.sleep(_SCAN_INTERVAL_SEC)

        except KeyboardInterrupt:
            logger.info("Paper trading stopped by user")
        finally:
            self._log_event("SESSION_END", {
                "n_trades": len(self.portfolio.trades),
                "session_pnl": round(self.portfolio.session_pnl, 2),
            })
            self.portfolio.save()

    def print_status(self):
        """Print current paper portfolio status."""
        from data_engine import get_quotes_bulk
        symbols = list(self.portfolio.positions.keys())
        prices  = {}
        if symbols:
            try:
                raw = get_quotes_bulk(symbols)
                prices = {s: d.get("ltp", 0) for s, d in (raw or {}).items()}
            except Exception:
                prices = {s: self.portfolio.positions[s]["avg_price"] for s in symbols}

        status  = self.portfolio.status(prices)
        trades  = self.portfolio.trades

        print(f"\n{'═'*55}")
        print(f"  PAPER TRADING PORTFOLIO — {date.today()}")
        print(f"{'═'*55}")
        print(f"  NAV:          ₹{status['nav']:>12,.2f}")
        print(f"  Cash:         ₹{status['cash']:>12,.2f}")
        print(f"  Total P&L:    ₹{status['total_pnl']:>+12,.2f}  ({status['total_pnl_pct']:+.2f}%)")
        print(f"  Session P&L:  ₹{status['session_pnl']:>+12,.2f}")
        print(f"  Drawdown:     {status['drawdown_pct']:.2f}% from ₹{status['peak_nav']:,.0f}")
        print(f"  Trades total: {status['n_trades']}")

        if self.portfolio.positions:
            print(f"\n  {'Symbol':<12}  {'Qty':>6}  {'AvgCost':>10}  {'LTP':>10}  {'P&L':>12}")
            print(f"  {'-'*52}")
            for sym, pos in self.portfolio.positions.items():
                ltp = prices.get(sym, pos["avg_price"])
                pnl = (ltp - pos["avg_price"]) * pos["qty"]
                print(
                    f"  {sym:<12}  {pos['qty']:>6}  "
                    f"₹{pos['avg_price']:>9.2f}  ₹{ltp:>9.2f}  "
                    f"₹{pnl:>+11,.0f}"
                )

        if trades:
            print(f"\n  Last 5 trades:")
            for t in trades[-5:][::-1]:
                pnl_str = f"  P&L ₹{t['pnl_inr']:+,.0f}" if "pnl_inr" in t else ""
                print(
                    f"  {t['ts'][:16]}  {t['side']:<4}  {t['symbol']:<12}  "
                    f"{t['qty']:>5}@₹{t['price']:.2f}{pnl_str}"
                )
        print(f"{'═'*55}\n")

    def validate_vs_backtest(self):
        """
        Compare paper trading results vs backtest expectations.
        Prints a validation report.
        """
        trades = self.portfolio.trades
        if len(trades) < 10:
            print("Insufficient paper trades for validation (need ≥ 10)")
            return

        sell_trades = [t for t in trades if t.get("side") == "SELL" and "pnl_inr" in t]
        if not sell_trades:
            print("No completed (sold) trades for P&L validation")
            return

        pnls     = [t["pnl_inr"] for t in sell_trades]
        win_rate = sum(1 for p in pnls if p > 0) / len(pnls)
        avg_win  = np.mean([p for p in pnls if p > 0]) if any(p > 0 for p in pnls) else 0
        avg_loss = np.mean([p for p in pnls if p < 0]) if any(p < 0 for p in pnls) else 0
        total_pnl = sum(pnls)
        avg_impact = np.mean([t.get("cost_bps", 0) for t in trades])

        print(f"\n{'═'*55}")
        print(f"  PAPER vs BACKTEST VALIDATION")
        print(f"{'═'*55}")
        print(f"  Completed trades:  {len(sell_trades)}")
        print(f"  Win rate:          {win_rate:.1%}  (backtest target: ~52–58%)")
        print(f"  Avg win:           ₹{avg_win:+,.0f}")
        print(f"  Avg loss:          ₹{avg_loss:+,.0f}")
        print(f"  Win/Loss ratio:    {abs(avg_win/avg_loss):.2f}x  (target: >1.5x)")
        print(f"  Total P&L:         ₹{total_pnl:+,.0f}")
        print(f"  Avg impact cost:   {avg_impact:.1f}bps  (model: ~12–20bps)")
        nav = self.portfolio.nav({})
        total_ret = (nav - _PAPER_CAPITAL) / _PAPER_CAPITAL
        print(f"  Paper return:      {total_ret:+.2f}%")
        print(f"\n  Rule of thumb: Paper Sharpe > 0.5 × Backtest Sharpe = live-ready")
        print(f"{'═'*55}\n")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def main():
    import argparse
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="NIFTY EDGE v30 Paper Trading")
    parser.add_argument("--one-shot",  action="store_true", help="Run one scan cycle only")
    parser.add_argument("--status",    action="store_true", help="Show portfolio status")
    parser.add_argument("--validate",  action="store_true", help="Validate vs backtest")
    args = parser.parse_args()

    loop = PaperTradingLoop()

    if args.status:
        loop.print_status()
    elif args.validate:
        loop.validate_vs_backtest()
    else:
        loop.run(one_shot=args.one_shot)


if __name__ == "__main__":
    main()
