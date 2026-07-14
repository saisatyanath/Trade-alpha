"""
alerts.py — Telegram notifications for the trading bot

Setup:
  1. Message @BotFather on Telegram → /newbot → get BOT_TOKEN
  2. Message your bot once, then run:
       python alerts.py --get-chat-id
     to get your CHAT_ID
  3. Set env vars:
       export TELEGRAM_BOT_TOKEN="123456:ABC..."
       export TELEGRAM_CHAT_ID="987654321"

Usage in code:
  from alerts import alert, alert_trade, alert_error
"""

import logging
import os
import time
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID",   "")
BOT_NAME           = "NIFTY EDGE AI"


# ─────────────────────────────────────────────────────────────
# Core send function
# ─────────────────────────────────────────────────────────────

def _send(text: str, parse_mode: str = "HTML") -> bool:
    """Send a Telegram message. Returns True on success."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        logger.debug("Telegram not configured — skipping alert")
        return False
    try:
        import urllib.request, urllib.parse, json as _json
        url     = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        payload = _json.dumps({
            "chat_id":    TELEGRAM_CHAT_ID,
            "text":       text,
            "parse_mode": parse_mode,
        }).encode()
        req = urllib.request.Request(url, data=payload,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status == 200
    except Exception as e:
        logger.warning(f"Telegram alert failed: {e}")
        return False


# ─────────────────────────────────────────────────────────────
# Alert types
# ─────────────────────────────────────────────────────────────

def alert(message: str, level: str = "INFO") -> bool:
    """Generic alert."""
    icons = {"INFO": "ℹ️", "WARN": "⚠️", "ERROR": "🚨", "SUCCESS": "✅"}
    icon  = icons.get(level, "📢")
    ts    = datetime.now().strftime("%H:%M:%S")
    text  = f"{icon} <b>{BOT_NAME}</b> [{ts}]\n{message}"
    return _send(text)


def alert_trade(side: str, symbol: str, qty: int, price: float,
                pnl: Optional[float] = None, charges: Optional[float] = None,
                net_pnl: Optional[float] = None, live: bool = False) -> bool:
    """Alert for BUY/SELL execution."""
    mode  = "🔴 LIVE" if live else "📄 Paper"
    ts    = datetime.now().strftime("%H:%M:%S")
    emoji = "🟢" if side == "BUY" else "🔴"
    amount = qty * price

    lines = [
        f"{emoji} <b>{side} {symbol}</b> [{mode}]",
        f"Qty: {qty}  |  Price: ₹{price:,.2f}  |  Value: ₹{amount:,.0f}",
    ]
    if pnl is not None:
        lines.append(f"Gross P&L: ₹{pnl:+,.2f}")
    if charges is not None:
        lines.append(f"Charges:   ₹{charges:.2f}")
    if net_pnl is not None:
        colour = "🟢" if net_pnl >= 0 else "🔴"
        lines.append(f"{colour} Net P&L:  ₹{net_pnl:+,.2f}")
    lines.append(f"<i>{ts}</i>")
    return _send("\n".join(lines))


def alert_signal(symbol: str, decision: str, confidence: float,
                 price: float, reason: str) -> bool:
    """Alert for AI signal (before trade execution)."""
    emoji = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡", "SKIP": "⚫"}.get(decision, "⚪")
    text  = (
        f"{emoji} <b>SIGNAL: {decision} {symbol}</b>\n"
        f"Price: ₹{price:,.2f}  |  Confidence: {confidence:.0%}\n"
        f"<i>{reason[:120]}</i>"
    )
    return _send(text)


def alert_error(message: str, exception: Optional[Exception] = None) -> bool:
    """Alert for critical errors — circuit breaker, login failure, etc."""
    text = f"🚨 <b>ERROR — {BOT_NAME}</b>\n{message}"
    if exception:
        text += f"\n<code>{str(exception)[:200]}</code>"
    return _send(text, parse_mode="HTML")


def alert_login_failed(method: str = "Selenium") -> bool:
    return alert_error(
        f"Kite login FAILED via {method}.\n"
        f"Bot will NOT trade today.\n"
        f"Run manually: <code>python main.py --login</code>",
    )


def alert_order_unfilled(symbol: str, order_id: str, side: str,
                          elapsed_sec: int) -> bool:
    return alert_error(
        f"Order UNFILLED after {elapsed_sec}s!\n"
        f"{side} {symbol} | Order ID: {order_id}\n"
        f"Possible circuit breaker. Check Zerodha Kite immediately."
    )


def alert_circuit_breaker(symbol: str, direction: str) -> bool:
    return alert_error(
        f"⚡ CIRCUIT BREAKER — {symbol}\n"
        f"Stock hit {direction} circuit. SELL order may not fill.\n"
        f"Manual intervention required."
    )


def alert_daily_summary(equity: float, cash: float, pnl: float,
                         trades: int, win_rate: float) -> bool:
    colour = "🟢" if pnl >= 0 else "🔴"
    text   = (
        f"📊 <b>Daily Summary — {BOT_NAME}</b>\n"
        f"Equity:   ₹{equity:>12,.2f}\n"
        f"Cash:     ₹{cash:>12,.2f}\n"
        f"{colour} P&L:     ₹{pnl:>+12,.2f}\n"
        f"Trades:   {trades}  |  Win rate: {win_rate:.1f}%"
    )
    return _send(text)


def alert_health_check(status: str, details: str = "") -> bool:
    icon = "✅" if status == "OK" else "⚠️"
    text = f"{icon} <b>Health Check — {BOT_NAME}</b>\n{status}"
    if details:
        text += f"\n{details}"
    return _send(text)


# ─────────────────────────────────────────────────────────────
# CLI helper to get chat ID
# ─────────────────────────────────────────────────────────────

def get_chat_id():
    if not TELEGRAM_BOT_TOKEN:
        print("Set TELEGRAM_BOT_TOKEN env var first.")
        return
    try:
        import urllib.request, json as _json
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getUpdates"
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = _json.loads(resp.read())
        updates = data.get("result", [])
        if not updates:
            print("No messages found. Send any message to your bot first, then re-run.")
            return
        chat_id = updates[-1]["message"]["chat"]["id"]
        print(f"\n✅ Your CHAT_ID: {chat_id}")
        print(f"   Set env var: export TELEGRAM_CHAT_ID={chat_id}\n")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--get-chat-id", action="store_true")
    parser.add_argument("--test",        action="store_true", help="Send a test message")
    args = parser.parse_args()
    if args.get_chat_id:
        get_chat_id()
    elif args.test:
        ok = alert("Test message from NIFTY EDGE AI bot 🚀", "SUCCESS")
        print("✅ Sent!" if ok else "❌ Failed — check your token and chat ID")
    else:
        parser.print_help()
