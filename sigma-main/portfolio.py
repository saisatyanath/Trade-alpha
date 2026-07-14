"""
portfolio.py — Paper/Live trading portfolio manager

Fixes:
  1. Slippage simulation in paper mode (0.05% per side)
  2. Real Zerodha brokerage + STT + exchange + GST + stamp + DP charges
  3. Live order tracking via order_tracker (circuit breaker aware)
  4. Net P&L = Gross P&L − all charges
  5. Win/loss stats + risk-reward ratio
  V8: SEBI audit trail — every trade appended to trades_audit.csv with order_id
"""

import csv
import json
import logging
import os
from datetime import datetime
from typing import Optional

import config
from alerts import alert_trade, alert_error

logger = logging.getLogger(__name__)
PORTFOLIO_FILE = "portfolio_state.json"

# ─────────────────────────────────────────────────────────────
# V8: SEBI Audit Trail — append every trade to CSV
# ─────────────────────────────────────────────────────────────

_AUDIT_FIELDS = [
    "id", "timestamp", "symbol", "side", "qty", "signal_price",
    "fill_price", "slippage", "amount", "order_id", "signal_source",
    "gross_pnl", "net_pnl", "net_pnl_pct", "total_charges",
    "live", "notes",
]


def _append_audit_csv(trade: dict) -> None:
    """
    Append one trade row to TRADES_CSV_PATH (default: trades_audit.csv).
    Creates the file with a header row if it doesn't exist yet.
    order_id is mandatory for SEBI automated-order audit trail.
    """
    path = getattr(config, "TRADES_CSV_PATH", "trades_audit.csv")
    write_header = not os.path.exists(path)
    try:
        with open(path, "a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=_AUDIT_FIELDS, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            row = {
                "id":             trade.get("id"),
                "timestamp":      trade.get("time", datetime.now().isoformat()),
                "symbol":         trade.get("symbol"),
                "side":           trade.get("side"),
                "qty":            trade.get("qty"),
                "signal_price":   trade.get("ltp"),
                "fill_price":     trade.get("price"),
                "slippage":       trade.get("slippage"),
                "amount":         trade.get("amount"),
                "order_id":       trade.get("order_id") or "PAPER",
                "signal_source":  trade.get("source"),
                "gross_pnl":      trade.get("gross_pnl", ""),
                "net_pnl":        trade.get("net_pnl", ""),
                "net_pnl_pct":    trade.get("net_pnl_pct", ""),
                "total_charges":  trade.get("total_charges", trade.get("charges", {}).get("total", "") if isinstance(trade.get("charges"), dict) else ""),
                "live":           trade.get("live", False),
                "notes":          "",
            }
            writer.writerow(row)
    except Exception as e:
        logger.error(f"Audit CSV write failed: {e}")

GTT_STATE_FILE = "gtt_state.json"   # Fix 3: persist GTT IDs so we can cancel them


# ─────────────────────────────────────────────────────────────
# Fix 3: GTT Stop-Loss Helpers
# ─────────────────────────────────────────────────────────────

def _load_gtt_state() -> dict:
    """Load symbol → gtt_id mapping from disk."""
    if not os.path.exists(GTT_STATE_FILE):
        return {}
    try:
        with open(GTT_STATE_FILE) as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"Could not load GTT state: {e}")
        return {}


def _save_gtt_state(state: dict):
    try:
        with open(GTT_STATE_FILE, "w") as f:
            json.dump(state, f, indent=2)
    except Exception as e:
        logger.error(f"Could not save GTT state: {e}")


def place_gtt_stop_loss(symbol: str, qty: int, entry_price: float) -> Optional[int]:
    """
    Place a GTT (Good Till Triggered) single-leg stop-loss order on Kite
    immediately after a BUY fills. The GTT sits on the exchange and fires
    even if our process crashes.

    Trigger price  = entry_price × (1 − STOP_LOSS_PCT / 100)
    Limit price    = trigger × 0.995  (0.5% below trigger, ensures fill)

    Returns the GTT ID (int) on success, None on failure.
    Only runs in LIVE mode — no GTTs in paper trading.
    """
    if config.PAPER_TRADING:
        logger.info(f"Paper mode — skipping GTT for {symbol}")
        return None

    trigger_price = round(entry_price * (1 - config.STOP_LOSS_PCT / 100), 2)
    limit_price   = round(trigger_price * 0.995, 2)

    try:
        from data_engine import get_kite
        kite   = get_kite()
        gtt_id = kite.place_gtt(
            trigger_type=kite.GTT_TYPE_SINGLE,
            tradingsymbol=symbol,
            exchange=config.EXCHANGE,
            trigger_values=[trigger_price],
            last_price=entry_price,
            orders=[{
                "transaction_type": kite.TRANSACTION_TYPE_SELL,
                "quantity":         qty,
                "product":          config.PRODUCT,
                "order_type":       kite.ORDER_TYPE_LIMIT,
                "price":            limit_price,
            }],
        )
        logger.info(
            f"GTT SL placed for {symbol}: trigger=₹{trigger_price} "
            f"limit=₹{limit_price} qty={qty} gtt_id={gtt_id}"
        )
        # Persist GTT ID so we can cancel it on SELL
        state = _load_gtt_state()
        state[symbol] = gtt_id
        _save_gtt_state(state)
        return gtt_id

    except Exception as e:
        logger.error(f"GTT placement failed for {symbol}: {e}")
        alert_error(f"GTT stop-loss FAILED for {symbol} — manual SL required!", e)
        return None


def cancel_gtt_stop_loss(symbol: str) -> bool:
    """
    Cancel the GTT stop-loss for a symbol after we've manually sold it,
    so a stale GTT doesn't re-sell a position we no longer hold.

    Returns True if cancelled (or no GTT existed), False on error.
    """
    if config.PAPER_TRADING:
        return True

    state  = _load_gtt_state()
    gtt_id = state.get(symbol)

    if not gtt_id:
        logger.info(f"No GTT on record for {symbol} — nothing to cancel")
        return True

    try:
        from data_engine import get_kite
        get_kite().delete_gtt(gtt_id)
        logger.info(f"GTT {gtt_id} cancelled for {symbol}")
        del state[symbol]
        _save_gtt_state(state)
        return True
    except Exception as e:
        # GTT may have already triggered (stop was hit before we sold)
        logger.warning(f"GTT cancel failed for {symbol} gtt_id={gtt_id}: {e}")
        # Remove from local state regardless — don't want stale IDs
        state.pop(symbol, None)
        _save_gtt_state(state)
        return False


# ─────────────────────────────────────────────────────────────
# Charge Calculator — Zerodha NSE Equity (CNC delivery only)
# ─────────────────────────────────────────────────────────────

def calculate_charges(side: str, qty: int, price: float,
                      product: str = "CNC") -> dict:
    """
    Real Zerodha charges for NSE equity trades.

    This function is CNC (delivery) only. Calling with product="MIS"
    raises ValueError — use sebi_reporter.compute_transaction_costs()
    for intraday charge calculations.

    CNC rates:
      Brokerage:    ₹0 (free for delivery at Zerodha)
      STT:          0.1% on SELL side only
      Exchange:     0.00297% per side (NSE cash market, revised rate)
      SEBI:         ₹10 per crore (0.000001 per ₹) both sides
      GST:          18% on (brokerage + exchange + SEBI)
      Stamp duty:   0.015% on BUY only
      DP charges:   ₹15.93 on SELL (demat debit, Zerodha fixed)
    """
    if product != "CNC":
        raise ValueError(
            f"calculate_charges() is CNC-only (got product={product!r}). "
            "Use sebi_reporter.compute_transaction_costs() for intraday."
        )

    value     = qty * price
    brokerage = 0.0
    stt       = value * 0.001   if side == "SELL" else 0.0   # 0.1% sell only
    exchange  = value * 0.0000297                             # 0.00297% revised
    sebi      = value * 0.000001
    gst       = (brokerage + exchange + sebi) * 0.18
    stamp     = (value * 0.00015) if side == "BUY" else 0.0  # 0.015% buy only
    dp        = 15.93 if side == "SELL" else 0.0
    total     = brokerage + stt + exchange + sebi + gst + stamp + dp
    return {
        "brokerage": round(brokerage, 2),
        "stt":       round(stt, 2),
        "exchange":  round(exchange, 4),
        "sebi":      round(sebi, 4),
        "gst":       round(gst, 4),
        "stamp":     round(stamp, 4),
        "dp":        round(dp, 2),
        "total":     round(total, 2),
    }


def simulate_slippage(price: float, side: str,
                       qty: int = 0, adtv_cr: float = 0.0) -> float:
    """
    Simulate realistic fill price including bid-ask spread + market impact.

    Model:
      base_slip  = price × BASE_SLIP_PCT   (bid-ask half-spread)
      impact     = price × IMPACT_COEFF × sqrt(order_value / adtv_value)
      total_slip = base_slip + impact

    BASE_SLIP_PCT calibrated by ADTV tier (NSE empirical):
      ADTV > ₹100 Cr  (Nifty50 large-caps):  0.02% = 2 bps
      ADTV > ₹20 Cr   (mid-cap):             0.05% = 5 bps
      ADTV ≤ ₹20 Cr   (small-cap / illiquid): 0.15% = 15 bps

    Impact model: sqrt(participation) × 10 bps per √(1% participation).
    For a ₹1L order on a ₹10 Cr ADTV stock: impact ≈ sqrt(1L/10Cr) × 10bps = 3 bps.

    If adtv_cr = 0 (not provided), falls back to flat 0.05% (conservative, fast).
    """
    order_value = price * max(qty, 1)

    if adtv_cr > 0:
        adtv_value = adtv_cr * 1e7   # Cr to ₹
        # Tier-based base spread
        if adtv_cr >= 100:
            base_bps = 2.0
        elif adtv_cr >= 20:
            base_bps = 5.0
        else:
            base_bps = 15.0
        # Square-root impact (Kyle's lambda approximation)
        participation = order_value / adtv_value
        impact_bps    = 10.0 * (participation ** 0.5)
        total_bps     = base_bps + impact_bps
    else:
        # Fallback: flat 5 bps (conservative for unknown liquidity)
        total_bps = 5.0

    slip_pct = total_bps / 10_000
    if side == "BUY":
        return round(price * (1 + slip_pct), 2)
    else:
        return round(price * (1 - slip_pct), 2)


# ─────────────────────────────────────────────────────────────
# Portfolio
# ─────────────────────────────────────────────────────────────

class Portfolio:
    def __init__(self):
        self.cash:      float = config.DEMO_CASH
        self.positions: dict  = {}
        self.trades:    list  = []
        self._load()

    def _load(self):
        if not os.path.exists(PORTFOLIO_FILE):
            return
        try:
            with open(PORTFOLIO_FILE) as f:
                state = json.load(f)
            self.cash      = state.get("cash", config.DEMO_CASH)
            self.positions = state.get("positions", {})
            self.trades    = state.get("trades", [])
            logger.info(f"Portfolio: cash=₹{self.cash:,.0f}, positions={list(self.positions.keys())}")
        except Exception as e:
            logger.warning(f"Could not load portfolio ({e}) — starting fresh")

    def _save(self):
        """
        Atomic write: serialise to a .tmp file first, then os.replace().
        os.replace() is atomic on POSIX — if the process crashes mid-write,
        the old portfolio_state.json remains intact (no partial-write corruption).
        Without this, open(file,'w') truncates the file BEFORE json.dump
        finishes, so a crash leaves an empty file and wipes all state.
        """
        import tempfile
        tmp_path = PORTFOLIO_FILE + ".tmp"
        try:
            payload = {"cash": self.cash, "positions": self.positions,
                       "trades": self.trades}
            with open(tmp_path, "w") as f:
                json.dump(payload, f, indent=2, default=str)
                f.flush()
                os.fsync(f.fileno())   # ensure bytes hit disk before rename
            os.replace(tmp_path, PORTFOLIO_FILE)   # atomic on POSIX
        except Exception as e:
            logger.error(f"Atomic save failed: {e}")
            # Try direct write as last resort (non-atomic fallback)
            try:
                with open(PORTFOLIO_FILE, "w") as f:
                    json.dump({"cash": self.cash, "positions": self.positions,
                               "trades": self.trades}, f, indent=2, default=str)
            except Exception as e2:
                logger.critical(f"Portfolio save completely failed: {e2}")

    # ── BUY ──────────────────────────────────────────────────

    def buy(self, symbol: str, ltp: float, signal_source: str = "manual",
             target_weight: float = 0.0) -> dict:
        """target_weight: fraction of total portfolio value (0=use MAX_POSITION_PCT)."""
        portfolio_val = self.cash + sum(
            p["avg_price"] * p["qty"] for p in self.positions.values()
        )
        if target_weight > 0:
            max_invest = min(
                portfolio_val * min(target_weight, getattr(config, "MAX_KELLY_PCT", 0.15)),
                self.cash * (getattr(config, "MAX_POSITION_PCT", 10) / 100),
            )
        else:
            max_invest = self.cash * (config.MAX_POSITION_PCT / 100)
        if max_invest < ltp:
            return {"ok": False, "reason": "Insufficient cash"}
        if symbol in self.positions:
            return {"ok": False, "reason": f"Already holding {symbol}"}

        order_id, fill_price = None, None

        if not config.PAPER_TRADING:
            try:
                from data_engine import get_kite
                from twap_engine import execute_twap
                qty_est = max(1, int(max_invest / ltp))

                if config.TWAP_ENABLED and qty_est >= config.TWAP_MIN_QTY:
                    # TWAP: slice into N child limit orders over time
                    twap = execute_twap(symbol, "BUY", qty_est)
                    if not twap.ok and twap.filled_qty == 0:
                        return {"ok": False, "reason": twap.reason}
                    fill_price = twap.avg_price
                    order_id   = ",".join(twap.order_ids)   # store all child IDs
                    qty        = twap.filled_qty
                else:
                    # Single market order for small qty
                    from order_tracker import wait_for_fill
                    kite     = get_kite()
                    order_id = kite.place_order(
                        variety=kite.VARIETY_REGULAR, exchange=config.EXCHANGE,
                        tradingsymbol=symbol, transaction_type=kite.TRANSACTION_TYPE_BUY,
                        quantity=qty_est, product=config.PRODUCT, order_type=config.ORDER_TYPE,
                    )
                    result = wait_for_fill(str(order_id), symbol, "BUY")
                    if not result["filled"]:
                        return {"ok": False, "reason": result["message"]}
                    fill_price = result["fill_price"]
                    qty        = qty_est
            except Exception as e:
                alert_error(f"BUY order failed: {symbol}", e)
                return {"ok": False, "reason": str(e)}
        else:
            fill_price = simulate_slippage(ltp, "BUY")

        qty      = max(1, int(max_invest / fill_price))
        amount   = qty * fill_price
        charges  = calculate_charges("BUY", qty, fill_price)
        net_cost = round(amount + charges["total"], 2)

        if net_cost > self.cash:
            qty      = max(1, qty - 1)
            amount   = qty * fill_price
            charges  = calculate_charges("BUY", qty, fill_price)
            net_cost = round(amount + charges["total"], 2)

        self.cash -= net_cost
        # Resolve sector for stress test and decomposition modules
        _sector = "OTHER"
        try:
            from stress_test import _resolve_sector
            from universe_manager import get_live_universe
            # Simple sector lookup from symbol prefix patterns
            _sector_map = {
                "BANK": ["HDFCBANK","ICICIBANK","SBIN","KOTAKBANK","AXISBANK","INDUSINDBK","BANDHANBNK","FEDERALBNK","YESBANK","IDFCFIRSTB","BAJFINANCE","HDFCLIFE","SBILIFE"],
                "IT":   ["TCS","INFY","WIPRO","HCLTECH","TECHM","MPHASIS","LTIM","COFORGE","PERSISTENT","KPITTECH"],
                "PHARMA":["SUNPHARMA","DRREDDY","CIPLA","DIVISLAB","AUROPHARMA","LUPIN","BIOCON","ALKEM"],
                "AUTO": ["MARUTI","TATAMOTORS","M&M","BAJAJ-AUTO","EICHERMOT","HEROMOTOCO","TVSMOTOR"],
                "METAL":["TATASTEEL","JSWSTEEL","HINDALCO","VEDL","COALINDIA"],
                "ENERGY":["ONGC","BPCL","IOC","NTPC","POWERGRID"],
                "FMCG": ["HINDUNILVR","NESTLEIND","BRITANNIA","MARICO","DABUR","COLPAL","TATACONSUM"],
            }
            sym_up = symbol.upper()
            for sec, syms in _sector_map.items():
                if sym_up in syms:
                    _sector = sec
                    break
        except Exception:
            pass

        self.positions[symbol] = {
            "qty": qty, "avg_price": fill_price,
            "sector": _sector,
            "entry_time": datetime.now().isoformat(),
            "invested": round(amount, 2),
            "buy_charges": charges["total"], "order_id": order_id,
            "signal_scores": {},   # set by set_signal_scores() after arbiter confirms BUY
        }

        trade = {
            "id": len(self.trades)+1, "symbol": symbol, "side": "BUY",
            "qty": qty, "ltp": round(ltp, 2), "price": fill_price,
            "slippage": round(fill_price-ltp, 4), "amount": round(amount, 2),
            "charges": charges, "net_cost": net_cost,
            "time": datetime.now().isoformat(), "source": signal_source,
            "pnl": None, "order_id": order_id, "live": not config.PAPER_TRADING,
        }
        self.trades.append(trade)
        self._save()
        _append_audit_csv(trade)   # V8: SEBI audit trail

        # Fix 3: Place exchange-side GTT stop-loss immediately after BUY fills.
        # This hard stop fires even if this process crashes overnight.
        gtt_id = place_gtt_stop_loss(symbol, qty, fill_price)
        if gtt_id:
            self.positions[symbol]["gtt_id"] = gtt_id
            self._save()

        mode = "LIVE" if not config.PAPER_TRADING else "PAPER"
        logger.info(f"[{mode}] BUY  {symbol} ×{qty} @ ₹{fill_price:.2f} "
                    f"(slip ₹{fill_price-ltp:+.2f}) charges ₹{charges['total']:.2f}")
        alert_trade("BUY", symbol, qty, fill_price, live=not config.PAPER_TRADING)
        return {"ok": True, "trade": trade}

    def set_signal_scores(self, symbol: str, scores: dict) -> None:
        """Store entry signal scores on open position for attribution at SELL time.
        Called by arbiter after portfolio.buy() confirms fill.
        Persisted to portfolio_state.json so scores survive process restarts.
        """
        if symbol in self.positions:
            self.positions[symbol]["signal_scores"] = scores
            self._save()

    # ── SELL ─────────────────────────────────────────────────

    def sell(self, symbol: str, ltp: float, signal_source: str = "manual") -> dict:
        if symbol not in self.positions:
            return {"ok": False, "reason": f"No position in {symbol}"}

        pos, qty = self.positions[symbol], self.positions[symbol]["qty"]
        order_id, fill_price = None, None

        if not config.PAPER_TRADING:
            try:
                from data_engine import get_kite
                from twap_engine import execute_twap

                if config.TWAP_ENABLED and qty >= config.TWAP_MIN_QTY:
                    twap = execute_twap(symbol, "SELL", qty)
                    if not twap.ok and twap.filled_qty == 0:
                        alert_error(f"SELL {symbol} unfilled — position kept open. Check Kite.")
                        return {"ok": False, "reason": twap.reason}
                    fill_price = twap.avg_price
                    order_id   = ",".join(twap.order_ids)
                    qty        = twap.filled_qty   # use actual filled qty
                else:
                    from order_tracker import wait_for_fill
                    kite     = get_kite()
                    order_id = kite.place_order(
                        variety=kite.VARIETY_REGULAR, exchange=config.EXCHANGE,
                        tradingsymbol=symbol, transaction_type=kite.TRANSACTION_TYPE_SELL,
                        quantity=qty, product=config.PRODUCT, order_type=config.ORDER_TYPE,
                    )
                    result = wait_for_fill(str(order_id), symbol, "SELL")
                    if not result["filled"]:
                        alert_error(f"SELL {symbol} unfilled — position kept open. Check Kite.")
                        return {"ok": False, "reason": result["message"]}
                    fill_price = result["fill_price"]
            except Exception as e:
                alert_error(f"SELL order failed: {symbol}", e)
                return {"ok": False, "reason": str(e)}
        else:
            fill_price = simulate_slippage(ltp, "SELL")

        amount        = qty * fill_price
        gross_pnl     = round((fill_price - pos["avg_price"]) * qty, 2)
        sell_charges  = calculate_charges("SELL", qty, fill_price)
        total_charges = round(sell_charges["total"] + pos.get("buy_charges", 0), 2)
        net_pnl       = round(gross_pnl - total_charges, 2)
        net_pnl_pct   = round(net_pnl / pos["invested"] * 100, 2) if pos["invested"] else 0
        slip_cost     = round((ltp - fill_price) * qty, 2)

        self.cash += round(amount - sell_charges["total"], 2)
        del self.positions[symbol]

        # Fix 3: Cancel the GTT stop-loss now that we've exited the position.
        # Without this, the stale GTT would re-sell shares we no longer hold.
        cancel_gtt_stop_loss(symbol)

        trade = {
            "id": len(self.trades)+1, "symbol": symbol, "side": "SELL",
            "qty": qty, "ltp": round(ltp, 2), "price": fill_price,
            "slippage": round(ltp-fill_price, 4), "slippage_cost": slip_cost,
            "amount": round(amount, 2), "entry_price": pos["avg_price"],
            "gross_pnl": gross_pnl, "charges": sell_charges,
            "buy_charges": pos.get("buy_charges", 0),
            "total_charges": total_charges, "net_pnl": net_pnl,
            "net_pnl_pct": net_pnl_pct,
            "time": datetime.now().isoformat(), "source": signal_source,
            "order_id": order_id, "live": not config.PAPER_TRADING,
            "signal_scores": pos.get("signal_scores", {}),
        }
        self.trades.append(trade)
        self._save()
        _append_audit_csv(trade)   # V8: SEBI audit trail
        mode = "LIVE" if not config.PAPER_TRADING else "PAPER"
        logger.info(f"[{mode}] SELL {symbol} ×{qty} @ ₹{fill_price:.2f}  "
                    f"Gross ₹{gross_pnl:+,.0f}  Charges ₹{total_charges:.0f}  "
                    f"Net ₹{net_pnl:+,.0f} ({net_pnl_pct:+.2f}%)")

        # v17: P&L factor decomposition (alpha vs beta vs timing vs sizing)
        if getattr(config, "PNL_DECOMP_ENABLED", True):
            try:
                from pnl_decomposition import decompose_trade, record_decomposition
                decomp = decompose_trade(
                    symbol=symbol,
                    entry_price=entry,
                    exit_price=fill_price,
                    qty=qty,
                    entry_time=pos.get("entry_time", ""),
                    exit_time=datetime.now().isoformat(),
                    position_value=entry * qty,
                )
                record_decomposition(decomp)
            except Exception as _de:
                pass   # never block a trade on decomp failure
        alert_trade("SELL", symbol, qty, fill_price, pnl=gross_pnl,
                    charges=total_charges, net_pnl=net_pnl, live=not config.PAPER_TRADING)
        return {"ok": True, "trade": trade}

    # ── Metrics ──────────────────────────────────────────────

    def unrealised_pnl(self, prices: dict) -> float:
        return round(sum(
            (prices[s] - p["avg_price"]) * p["qty"]
            for s, p in self.positions.items() if s in prices
        ), 2)

    def equity(self, prices: dict) -> float:
        invested = sum(p["avg_price"] * p["qty"] for p in self.positions.values())
        return round(self.cash + invested + self.unrealised_pnl(prices), 2)

    def summary(self, prices: dict = None) -> dict:
        prices   = prices or {}
        upnl     = self.unrealised_pnl(prices)
        sells    = [t for t in self.trades if t.get("side") == "SELL"]
        net_r    = sum(t.get("net_pnl", 0) or 0 for t in sells)
        gross_r  = sum(t.get("gross_pnl", 0) or 0 for t in sells)
        charges  = sum(t.get("total_charges", 0) or 0 for t in sells)
        wins     = [t for t in sells if (t.get("net_pnl") or 0) > 0]
        losses   = [t for t in sells if (t.get("net_pnl") or 0) <= 0]
        win_rate = len(wins) / max(1, len(sells)) * 100
        avg_win  = sum(t.get("net_pnl", 0) for t in wins)  / max(1, len(wins))
        avg_loss = sum(t.get("net_pnl", 0) for t in losses)/ max(1, len(losses)) if losses else 0
        rr       = abs(avg_win / avg_loss) if avg_loss else 0.0
        return {
            "cash": round(self.cash, 2), "equity": self.equity(prices),
            "unrealised_pnl": upnl, "realised_net": round(net_r, 2),
            "realised_gross": round(gross_r, 2), "total_charges": round(charges, 2),
            "total_pnl": round(upnl + net_r, 2),
            "positions": len(self.positions), "total_trades": len(sells),
            "win_rate": round(win_rate, 1), "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2), "risk_reward": round(rr, 2),
            "open_positions": {
                sym: {**pos, "ltp": prices.get(sym),
                      "pnl": round((prices[sym]-pos["avg_price"])*pos["qty"], 2) if sym in prices else None,
                      "pnl_pct": round((prices[sym]-pos["avg_price"])/pos["avg_price"]*100, 2) if sym in prices else None}
                for sym, pos in self.positions.items()
            },
        }

# ─────────────────────────────────────────────────────────────
# State Reconciliation — sync portfolio_state.json with
# actual Zerodha holdings after a mid-day restart
# ─────────────────────────────────────────────────────────────

def reconcile_positions(portfolio: Portfolio) -> int:
    """
    Compare bot's internal positions against real Zerodha holdings.
    Adopts any positions found in Kite but missing from portfolio_state.json.
    Returns number of positions adopted.

    Call this once at startup (after ensure_token) in live trading mode.
    Safe to call in paper mode — will do nothing (no real positions exist).
    """
    if config.PAPER_TRADING:
        logger.info("Paper mode — skipping reconciliation")
        return 0

    try:
        from data_engine import get_kite
        kite = get_kite()
        holdings = kite.holdings()   # long-term CNC delivery positions
    except Exception as e:
        logger.error(f"Reconciliation failed — could not fetch holdings: {e}")
        return 0

    adopted = 0
    for h in holdings:
        sym = h.get("tradingsymbol", "")
        qty = h.get("quantity", 0)
        avg = h.get("average_price", 0.0)

        if not sym or qty <= 0:
            continue

        if sym not in portfolio.positions:
            # Bot doesn't know about this position — adopt it
            portfolio.positions[sym] = {
                "qty":         qty,
                "avg_price":   avg,
                "entry_time":  datetime.now().isoformat(),
                "invested":    round(qty * avg, 2),
                "buy_charges": 0.0,   # unknown, conservative
                "order_id":    None,
                "reconciled":  True,  # flag: auto-adopted on restart
            }
            logger.warning(f"Reconciled: adopted {sym} x{qty} @ Rs{avg:.2f} from Zerodha")
            adopted += 1
        else:
            # Position exists — check qty match
            bot_qty = portfolio.positions[sym]["qty"]
            if bot_qty != qty:
                logger.warning(
                    f"Reconcile qty mismatch {sym}: bot={bot_qty} zerodha={qty} — "
                    f"updating to Zerodha qty"
                )
                portfolio.positions[sym]["qty"] = qty

    if adopted:
        portfolio._save()
        logger.info(f"Reconciliation complete — adopted {adopted} position(s)")
    else:
        logger.info("Reconciliation complete — no discrepancies found")

    return adopted
