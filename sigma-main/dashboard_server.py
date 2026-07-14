"""
dashboard_server.py — NIFTY EDGE v15: Zero-Cost Monitoring Dashboard

Architecture: completely isolated from the trading engine.
  • Runs as a separate process: python dashboard_server.py
  • NEVER imports any trading module — reads state files directly
  • Zero performance impact on the main bot (no shared memory, no locks)
  • Kill switch writes a lock file — same mechanism as risk_engine.py
  • All reads are best-effort; stale/missing files degrade gracefully

State files read (all in same directory):
  portfolio_state.json   — positions, cash, trades
  alpha_state.json       — factor IC weights, regime
  trade_journal.json     — trade history for P&L curve
  trades_audit.csv       — SEBI audit trail
  locks/kill_switch_*.lock — kill switch status

Kill switch write:
  locks/kill_switch_<today>.lock — same file risk_engine.py checks

Usage:
  python dashboard_server.py                # default port 8765
  python dashboard_server.py --port 9000    # custom port
  python dashboard_server.py --host 0.0.0.0 # expose to LAN

Open: http://localhost:8765
"""

import argparse
import csv
import glob
import json
import os
import sys
import threading
import time
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

# ── Path helpers ──────────────────────────────────────────────
BASE_DIR = Path(__file__).parent

def _path(name):
    return BASE_DIR / name

LOCKS_DIR       = _path("locks")
PORTFOLIO_FILE  = _path("portfolio_state.json")
ALPHA_FILE      = _path("alpha_state.json")
JOURNAL_FILE    = _path("trade_journal.json")
AUDIT_CSV       = _path("trades_audit.csv")
NSE500_CACHE    = _path("nse500_constituents.json")
UNIVERSE_CACHE  = _path("universe_cache.json")

LOCKS_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────
# State Readers — all return safe defaults on any error
# ─────────────────────────────────────────────────────────────

def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}


def kill_switch_active():
    today = date.today().isoformat()
    return bool(glob.glob(str(LOCKS_DIR / f"kill_switch_{today}.lock")))


def kill_switch_reason():
    today = date.today().isoformat()
    files = glob.glob(str(LOCKS_DIR / f"kill_switch_{today}.lock"))
    if not files:
        return ""
    try:
        with open(files[0]) as f:
            return f.read().strip()
    except Exception:
        return "unknown"


def activate_kill_switch(reason="Manual dashboard kill switch"):
    LOCKS_DIR.mkdir(exist_ok=True)
    today = date.today().isoformat()
    lock_path = LOCKS_DIR / f"kill_switch_{today}.lock"
    with open(lock_path, "w") as f:
        f.write(f"activated={datetime.now().isoformat()}\nreason={reason}\n")


def deactivate_kill_switch():
    """Remove today's lock file — allows trading to resume."""
    today = date.today().isoformat()
    files = glob.glob(str(LOCKS_DIR / f"kill_switch_{today}.lock"))
    for f in files:
        try:
            os.remove(f)
        except Exception:
            pass


def get_portfolio_state():
    data = _read_json(PORTFOLIO_FILE)
    positions = data.get("positions", {})
    cash = float(data.get("cash", 0))
    trades = data.get("trades", [])

    invested = sum(
        float(p.get("avg_price", 0)) * float(p.get("qty", 0))
        for p in positions.values()
    )

    sells = [t for t in trades if t.get("action") == "SELL"]
    net_pnl = sum(float(t.get("net_pnl", 0) or 0) for t in sells)
    gross_pnl = sum(float(t.get("gross_pnl", 0) or 0) for t in sells)
    wins = [t for t in sells if float(t.get("net_pnl", 0) or 0) > 0]
    losses = [t for t in sells if float(t.get("net_pnl", 0) or 0) <= 0]
    win_rate = len(wins) / max(1, len(sells)) * 100

    return {
        "cash": cash,
        "invested": round(invested, 2),
        "total_equity": round(cash + invested, 2),
        "net_pnl": round(net_pnl, 2),
        "gross_pnl": round(gross_pnl, 2),
        "win_rate": round(win_rate, 1),
        "trade_count": len(sells),
        "open_positions": len(positions),
        "positions": {
            sym: {
                "qty": p.get("qty"),
                "avg_price": p.get("avg_price"),
                "invested": round(float(p.get("avg_price", 0)) * float(p.get("qty", 0)), 2),
                "sector": p.get("sector", "OTHER"),
            }
            for sym, p in positions.items()
        },
        "recent_trades": sorted(
            [t for t in sells[-20:]],
            key=lambda x: x.get("timestamp", ""),
            reverse=True
        )[:10],
    }


def get_alpha_state():
    data = _read_json(ALPHA_FILE)
    stats = data.get("factor_stats", {})
    weights = data.get("weights", {}).get("overall", {})
    regime = data.get("last_regime", "unknown")
    updated = data.get("last_updated", "")

    factors = []
    for fname, fstat in stats.items():
        factors.append({
            "name": fname,
            "label": fstat.get("label", fname),
            "icir": round(float(fstat.get("icir", 0)), 4),
            "mean_ic": round(float(fstat.get("mean_ic", 0)), 5),
            "half_life": round(float(fstat.get("half_life", 0)), 1),
            "n_obs": fstat.get("n_obs", 0),
            "weight": round(float(weights.get(fname, 0)), 5),
            "quality": fstat.get("decay_quality", "unknown"),
        })

    factors.sort(key=lambda x: -abs(x["icir"]))

    regime_weights = {}
    for r in ("bull", "range", "bear"):
        rw = data.get("weights", {}).get(r, {})
        if not rw:
            continue
        # rw can be a dict {factor: weight} or a list [{factor, weight}]
        if isinstance(rw, dict):
            top5 = sorted(rw.items(), key=lambda x: -x[1])[:5]
            regime_weights[r] = [{"factor": k, "weight": round(v, 4)} for k, v in top5]
        elif isinstance(rw, list):
            regime_weights[r] = sorted(rw, key=lambda x: -x.get("weight", 0))[:5]

    return {
        "regime": regime,
        "last_updated": updated[:19] if updated else "never",
        "top_factors": factors[:15],
        "regime_weights": regime_weights,
    }


def get_pnl_curve():
    """Build daily cumulative P&L from trade journal."""
    data = _read_json(JOURNAL_FILE)
    trades = data.get("trades", [])
    sells = [t for t in trades if t.get("action") == "SELL"]

    by_date = {}
    for t in sells:
        ts = str(t.get("timestamp", ""))[:10]
        if ts:
            by_date[ts] = by_date.get(ts, 0) + float(t.get("net_pnl", 0) or 0)

    dates = sorted(by_date.keys())
    cumulative = 0
    curve = []
    for d in dates:
        cumulative += by_date[d]
        curve.append({"date": d, "daily": round(by_date[d], 2), "cumulative": round(cumulative, 2)})

    return curve[-60:]  # last 60 trading days


def get_universe_info():
    nse = _read_json(NSE500_CACHE)
    adtv = _read_json(UNIVERSE_CACHE)
    return {
        "nse500_count": len(nse.get("symbols", [])),
        "nse500_fetched": str(nse.get("fetched", ""))[:19],
        "adtv_cached": len(adtv.get("adtv", {})),
        "adtv_updated": str(adtv.get("updated", ""))[:19],
    }


def get_all_metrics():
    return {
        "ts": datetime.now().isoformat(),
        "kill_switch": kill_switch_active(),
        "kill_reason": kill_switch_reason(),
        "portfolio": get_portfolio_state(),
        "alpha": get_alpha_state(),
        "pnl_curve": get_pnl_curve(),
        "universe": get_universe_info(),
    }


# ─────────────────────────────────────────────────────────────
# HTML Dashboard (single file, zero external deps)
# ─────────────────────────────────────────────────────────────

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>NIFTY EDGE v15 — Command Centre</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:ital,wght@0,400;0,700;1,400&family=Syne:wght@400;700;800&display=swap');

  :root {
    --bg:       #0a0c10;
    --bg2:      #111520;
    --bg3:      #181d2a;
    --border:   #1e2535;
    --border2:  #252d42;
    --text:     #c8d4e8;
    --muted:    #5a6882;
    --accent:   #3b82f6;
    --accent2:  #6366f1;
    --bull:     #10b981;
    --bear:     #ef4444;
    --range:    #f59e0b;
    --kill:     #dc2626;
    --glow:     rgba(59,130,246,0.15);
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: 'Space Mono', monospace;
    font-size: 13px;
    line-height: 1.6;
    min-height: 100vh;
    overflow-x: hidden;
  }

  /* Grid noise texture overlay */
  body::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
      repeating-linear-gradient(0deg, transparent, transparent 40px, rgba(255,255,255,0.015) 40px, rgba(255,255,255,0.015) 41px),
      repeating-linear-gradient(90deg, transparent, transparent 40px, rgba(255,255,255,0.015) 40px, rgba(255,255,255,0.015) 41px);
    pointer-events: none;
    z-index: 0;
  }

  .wrap { position: relative; z-index: 1; max-width: 1440px; margin: 0 auto; padding: 20px; }

  /* Header */
  .hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 16px 24px;
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-bottom: 20px;
  }
  .hdr-left { display: flex; align-items: center; gap: 16px; }
  .logo {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 20px;
    letter-spacing: -0.5px;
    background: linear-gradient(135deg, #3b82f6, #6366f1);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  .version { color: var(--muted); font-size: 11px; }
  .hdr-right { display: flex; align-items: center; gap: 12px; }
  .pulse {
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--bull);
    box-shadow: 0 0 8px var(--bull);
    animation: pulse 2s infinite;
  }
  .pulse.dead { background: var(--muted); box-shadow: none; animation: none; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }
  .ts { color: var(--muted); font-size: 11px; }

  /* Kill Switch */
  .kill-bar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 14px 20px;
    border-radius: 8px;
    margin-bottom: 20px;
    border: 1px solid;
    transition: all 0.3s;
  }
  .kill-bar.active {
    background: rgba(220,38,38,0.1);
    border-color: var(--kill);
    box-shadow: 0 0 24px rgba(220,38,38,0.2);
  }
  .kill-bar.inactive {
    background: rgba(16,185,129,0.05);
    border-color: rgba(16,185,129,0.3);
  }
  .kill-label { font-family: 'Syne', sans-serif; font-weight: 700; font-size: 14px; }
  .kill-reason { color: var(--muted); font-size: 11px; margin-top: 2px; }
  .btn {
    padding: 8px 18px;
    border-radius: 6px;
    border: 1px solid;
    cursor: pointer;
    font-family: 'Space Mono', monospace;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.5px;
    transition: all 0.2s;
  }
  .btn-kill {
    background: rgba(220,38,38,0.15);
    border-color: var(--kill);
    color: #fca5a5;
  }
  .btn-kill:hover { background: rgba(220,38,38,0.3); }
  .btn-resume {
    background: rgba(16,185,129,0.15);
    border-color: var(--bull);
    color: #6ee7b7;
  }
  .btn-resume:hover { background: rgba(16,185,129,0.3); }

  /* Grid */
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 16px; }
  .grid-3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px; margin-bottom: 16px; }
  .grid-4 { display: grid; grid-template-columns: repeat(4,1fr); gap: 16px; margin-bottom: 16px; }

  /* Cards */
  .card {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 20px;
    position: relative;
    overflow: hidden;
  }
  .card::after {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(59,130,246,0.4), transparent);
  }
  .card-title {
    font-family: 'Syne', sans-serif;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 12px;
  }
  .stat-big {
    font-family: 'Syne', sans-serif;
    font-size: 28px;
    font-weight: 800;
    letter-spacing: -1px;
    line-height: 1;
  }
  .stat-sub { color: var(--muted); font-size: 11px; margin-top: 4px; }
  .pos { color: var(--bull); }
  .neg { color: var(--bear); }
  .neu { color: var(--range); }

  /* Regime badge */
  .regime {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 20px;
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 13px;
    letter-spacing: 1px;
  }
  .regime.bull { background: rgba(16,185,129,0.15); color: var(--bull); border: 1px solid rgba(16,185,129,0.3); }
  .regime.bear { background: rgba(239,68,68,0.15); color: var(--bear); border: 1px solid rgba(239,68,68,0.3); }
  .regime.range { background: rgba(245,158,11,0.15); color: var(--range); border: 1px solid rgba(245,158,11,0.3); }

  /* Tables */
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th {
    text-align: left;
    padding: 6px 10px;
    color: var(--muted);
    font-size: 10px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    border-bottom: 1px solid var(--border);
    font-weight: 400;
  }
  td { padding: 7px 10px; border-bottom: 1px solid rgba(30,37,53,0.6); }
  tr:last-child td { border-bottom: none; }
  tr:hover td { background: rgba(59,130,246,0.04); }

  /* Factor bars */
  .factor-row { display: flex; align-items: center; gap: 10px; padding: 5px 0; border-bottom: 1px solid var(--border); }
  .factor-row:last-child { border-bottom: none; }
  .factor-name { width: 140px; font-size: 11px; color: var(--text); flex-shrink: 0; }
  .factor-bar-wrap { flex: 1; height: 4px; background: var(--bg3); border-radius: 2px; overflow: hidden; }
  .factor-bar { height: 100%; border-radius: 2px; transition: width 0.6s ease; }
  .factor-icir { width: 54px; text-align: right; font-size: 11px; flex-shrink: 0; }
  .factor-weight { width: 48px; text-align: right; font-size: 10px; color: var(--muted); flex-shrink: 0; }

  /* P&L Sparkline */
  #pnl-canvas { width: 100%; height: 120px; }

  /* Positions */
  .pos-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 10px;
    background: var(--bg3);
    border: 1px solid var(--border2);
    border-radius: 6px;
    font-size: 11px;
    margin: 3px;
  }
  .pos-sym { font-weight: 700; color: var(--text); }
  .pos-amt { color: var(--muted); }

  /* Scrollable areas */
  .scroll-y { max-height: 280px; overflow-y: auto; }
  .scroll-y::-webkit-scrollbar { width: 4px; }
  .scroll-y::-webkit-scrollbar-track { background: transparent; }
  .scroll-y::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 2px; }

  /* Divider */
  .section-title {
    font-family: 'Syne', sans-serif;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--muted);
    margin: 20px 0 12px;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .section-title::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
  }

  /* Alert toast */
  #toast {
    position: fixed; bottom: 24px; right: 24px;
    padding: 12px 20px;
    background: var(--bg2);
    border: 1px solid var(--border2);
    border-radius: 8px;
    font-size: 12px;
    transform: translateY(80px);
    opacity: 0;
    transition: all 0.3s;
    z-index: 100;
    max-width: 320px;
  }
  #toast.show { transform: translateY(0); opacity: 1; }

  @media (max-width: 900px) {
    .grid-4 { grid-template-columns: 1fr 1fr; }
    .grid-3 { grid-template-columns: 1fr 1fr; }
    .grid-2 { grid-template-columns: 1fr; }
  }
  @media (max-width: 560px) {
    .grid-4, .grid-3, .grid-2 { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div class="wrap">

  <!-- Header -->
  <div class="hdr">
    <div class="hdr-left">
      <div>
        <div class="logo">NIFTY EDGE</div>
        <div class="version">v15 · Command Centre</div>
      </div>
    </div>
    <div class="hdr-right">
      <div class="pulse" id="live-dot"></div>
      <span class="ts" id="last-ts">—</span>
    </div>
  </div>

  <!-- Kill Switch Bar -->
  <div class="kill-bar inactive" id="kill-bar">
    <div>
      <div class="kill-label" id="kill-label">🟢 TRADING ACTIVE</div>
      <div class="kill-reason" id="kill-reason"></div>
    </div>
    <button class="btn btn-kill" id="kill-btn" onclick="triggerKill()">⚡ ENGAGE KILL SWITCH</button>
  </div>

  <!-- Stat Cards -->
  <div class="grid-4" id="stat-cards">
    <div class="card">
      <div class="card-title">Total Equity</div>
      <div class="stat-big" id="s-equity">₹—</div>
      <div class="stat-sub" id="s-equity-sub">cash + invested</div>
    </div>
    <div class="card">
      <div class="card-title">Realised P&amp;L</div>
      <div class="stat-big" id="s-pnl">₹—</div>
      <div class="stat-sub" id="s-pnl-sub">net after charges</div>
    </div>
    <div class="card">
      <div class="card-title">Win Rate</div>
      <div class="stat-big" id="s-winrate">—</div>
      <div class="stat-sub" id="s-trades">0 closed trades</div>
    </div>
    <div class="card">
      <div class="card-title">Market Regime</div>
      <div id="s-regime"><span class="regime range">— RANGE</span></div>
      <div class="stat-sub" id="s-regime-ts">alpha updated: —</div>
    </div>
  </div>

  <div class="grid-2">
    <!-- P&L Curve -->
    <div class="card">
      <div class="card-title">Cumulative P&amp;L — Last 60 Days</div>
      <canvas id="pnl-canvas"></canvas>
    </div>
    <!-- Open Positions -->
    <div class="card">
      <div class="card-title" id="pos-title">Open Positions (0)</div>
      <div id="positions-wrap" class="scroll-y" style="min-height:80px;"></div>
    </div>
  </div>

  <div class="grid-2">
    <!-- Factor IC Weights -->
    <div class="card">
      <div class="card-title">Factor IC-IR Weights (live regime prior)</div>
      <div id="factors-wrap" class="scroll-y"></div>
    </div>
    <!-- Recent Trades -->
    <div class="card">
      <div class="card-title">Recent Closed Trades</div>
      <div class="scroll-y">
        <table>
          <thead>
            <tr><th>Time</th><th>Sym</th><th>Qty</th><th>Net P&amp;L</th><th>%</th></tr>
          </thead>
          <tbody id="trades-body"></tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- Regime factor weights -->
  <div class="grid-3" id="regime-grids"></div>

  <!-- Universe info -->
  <div class="section-title">Universe</div>
  <div class="grid-4">
    <div class="card">
      <div class="card-title">NSE 500 Symbols</div>
      <div class="stat-big" id="u-count">—</div>
      <div class="stat-sub" id="u-fetched">last refresh: —</div>
    </div>
    <div class="card">
      <div class="card-title">ADTV Cache</div>
      <div class="stat-big" id="u-adtv">—</div>
      <div class="stat-sub" id="u-adtv-ts">symbols cached</div>
    </div>
    <div class="card">
      <div class="card-title">Cash Available</div>
      <div class="stat-big" id="u-cash">₹—</div>
      <div class="stat-sub">ready to deploy</div>
    </div>
    <div class="card">
      <div class="card-title">Positions Open</div>
      <div class="stat-big" id="u-pos">—</div>
      <div class="stat-sub">active holdings</div>
    </div>
  </div>

</div><!-- /wrap -->

<div id="toast"></div>

<script>
const fmt = (n) => new Intl.NumberFormat('en-IN', {maximumFractionDigits: 0}).format(n);
const fmtPct = (n) => (n >= 0 ? '+' : '') + n.toFixed(2) + '%';
const cls = (n) => n > 0 ? 'pos' : n < 0 ? 'neg' : '';

let _data = null;
let _refreshInterval = 5000;

function toast(msg, color='#3b82f6') {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.borderColor = color;
  el.classList.add('show');
  setTimeout(() => el.classList.remove('show'), 3500);
}

async function triggerKill() {
  if (!confirm('Activate kill switch? This will block all new BUY orders for today.')) return;
  const r = await fetch('/api/kill', {method: 'POST'});
  const j = await r.json();
  toast(j.ok ? '🔴 Kill switch activated' : '❌ ' + j.error, j.ok ? '#dc2626' : '#ef4444');
  refresh();
}

async function triggerResume() {
  if (!confirm('Resume trading? This removes today\'s kill switch lock.')) return;
  const r = await fetch('/api/resume', {method: 'POST'});
  const j = await r.json();
  toast(j.ok ? '🟢 Kill switch removed — trading can resume' : '❌ ' + j.error, j.ok ? '#10b981' : '#ef4444');
  refresh();
}

function applyKillSwitch(active, reason) {
  const bar   = document.getElementById('kill-bar');
  const label = document.getElementById('kill-label');
  const rsn   = document.getElementById('kill-reason');
  const btn   = document.getElementById('kill-btn');
  const dot   = document.getElementById('live-dot');

  if (active) {
    bar.className = 'kill-bar active';
    label.textContent = '🔴 KILL SWITCH ACTIVE — TRADING BLOCKED';
    rsn.textContent = reason || '';
    btn.className = 'btn btn-resume';
    btn.textContent = '↩ RESUME TRADING';
    btn.onclick = triggerResume;
    dot.className = 'pulse dead';
  } else {
    bar.className = 'kill-bar inactive';
    label.textContent = '🟢 TRADING ACTIVE';
    rsn.textContent = '';
    btn.className = 'btn btn-kill';
    btn.textContent = '⚡ ENGAGE KILL SWITCH';
    btn.onclick = triggerKill;
    dot.className = 'pulse';
  }
}

function renderFactors(factors) {
  const wrap = document.getElementById('factors-wrap');
  if (!factors.length) { wrap.innerHTML = '<div style="color:var(--muted);padding:20px 0">No IC data yet — run research loop first</div>'; return; }
  const maxAbs = Math.max(...factors.map(f => Math.abs(f.icir)), 0.001);
  wrap.innerHTML = factors.slice(0, 15).map(f => {
    const icir = f.icir;
    const pct  = Math.min(100, (Math.abs(icir) / maxAbs) * 100);
    const color = icir > 0.3 ? 'var(--bull)' : icir > 0.1 ? 'var(--range)' : icir < -0.1 ? 'var(--bear)' : 'var(--muted)';
    const lbl = (f.label || f.name).substring(0, 18);
    return `<div class="factor-row">
      <span class="factor-name" title="${f.name}">${lbl}</span>
      <div class="factor-bar-wrap"><div class="factor-bar" style="width:${pct}%;background:${color}"></div></div>
      <span class="factor-icir ${cls(icir)}">${icir.toFixed(3)}</span>
      <span class="factor-weight">${(f.weight*100).toFixed(2)}%</span>
    </div>`;
  }).join('');
}

function renderRegimeWeights(rw) {
  const icons = { bull: '🟢', range: '🟡', bear: '🔴' };
  const wrap = document.getElementById('regime-grids');
  if (!Object.keys(rw).length) { wrap.innerHTML=''; return; }
  wrap.innerHTML = Object.entries(rw).map(([r, items]) => `
    <div class="card">
      <div class="card-title">${icons[r]||''} ${r.toUpperCase()} Top Factors</div>
      ${items.map(f => `
        <div style="display:flex;justify-content:space-between;padding:5px 0;border-bottom:1px solid var(--border);font-size:12px;">
          <span>${f.factor.replace(/_/g,' ')}</span>
          <span style="color:var(--accent)">${(f.weight*100).toFixed(2)}%</span>
        </div>`).join('')}
    </div>`).join('');
}

function renderPositions(positions) {
  const keys = Object.keys(positions);
  document.getElementById('pos-title').textContent = `Open Positions (${keys.length})`;
  document.getElementById('u-pos').textContent = keys.length;
  const wrap = document.getElementById('positions-wrap');
  if (!keys.length) {
    wrap.innerHTML = '<div style="color:var(--muted);padding:16px 0;font-size:12px">No open positions</div>';
    return;
  }
  wrap.innerHTML = keys.map(sym => {
    const p = positions[sym];
    const inv = fmt(p.invested);
    return `<div class="pos-chip"><span class="pos-sym">${sym}</span><span class="pos-amt">×${p.qty} · ₹${inv}</span></div>`;
  }).join('');
}

function renderTrades(trades) {
  const tbody = document.getElementById('trades-body');
  if (!trades.length) { tbody.innerHTML = '<tr><td colspan="5" style="color:var(--muted);text-align:center;padding:20px">No closed trades yet</td></tr>'; return; }
  tbody.innerHTML = trades.map(t => {
    const pnl = parseFloat(t.net_pnl || 0);
    const pct  = parseFloat(t.net_pnl_pct || 0);
    const ts   = (t.timestamp||'').substring(5,16).replace('T',' ');
    return `<tr>
      <td style="color:var(--muted)">${ts}</td>
      <td style="font-weight:700">${t.symbol||'—'}</td>
      <td>${t.qty||'—'}</td>
      <td class="${cls(pnl)}">₹${fmt(pnl)}</td>
      <td class="${cls(pct)}">${fmtPct(pct)}</td>
    </tr>`;
  }).join('');
}

function drawPnlCurve(curve) {
  const canvas = document.getElementById('pnl-canvas');
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.offsetWidth, H = 120;
  canvas.width  = W * dpr;
  canvas.height = H * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);

  if (!curve.length) {
    ctx.fillStyle = 'rgba(90,104,130,0.4)';
    ctx.font = '12px Space Mono, monospace';
    ctx.textAlign = 'center';
    ctx.fillText('No closed trades yet', W/2, H/2);
    return;
  }

  const vals = curve.map(c => c.cumulative);
  const minV = Math.min(...vals, 0);
  const maxV = Math.max(...vals, 1);
  const range = maxV - minV || 1;
  const pad = { t: 10, b: 20, l: 10, r: 10 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  const x = (i) => pad.l + (i / (vals.length - 1 || 1)) * plotW;
  const y = (v) => pad.t + plotH - ((v - minV) / range) * plotH;

  // Zero line
  const zy = y(0);
  ctx.beginPath();
  ctx.strokeStyle = 'rgba(90,104,130,0.3)';
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 4]);
  ctx.moveTo(pad.l, zy); ctx.lineTo(pad.l + plotW, zy);
  ctx.stroke();
  ctx.setLineDash([]);

  // Area fill
  const grad = ctx.createLinearGradient(0, pad.t, 0, pad.t + plotH);
  const lastVal = vals[vals.length - 1];
  const posColor = 'rgba(16,185,129,';
  const negColor = 'rgba(239,68,68,';
  const c = lastVal >= 0 ? posColor : negColor;
  grad.addColorStop(0, c + '0.25)');
  grad.addColorStop(1, c + '0.02)');

  ctx.beginPath();
  ctx.moveTo(x(0), y(vals[0]));
  for (let i = 1; i < vals.length; i++) ctx.lineTo(x(i), y(vals[i]));
  ctx.lineTo(x(vals.length - 1), H - pad.b);
  ctx.lineTo(x(0), H - pad.b);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  // Line
  ctx.beginPath();
  ctx.moveTo(x(0), y(vals[0]));
  for (let i = 1; i < vals.length; i++) ctx.lineTo(x(i), y(vals[i]));
  ctx.strokeStyle = lastVal >= 0 ? '#10b981' : '#ef4444';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // Labels
  ctx.fillStyle = 'rgba(90,104,130,0.8)';
  ctx.font = '10px Space Mono, monospace';
  ctx.textAlign = 'left';
  const label = (lastVal >= 0 ? '+₹' : '-₹') + fmt(Math.abs(lastVal));
  ctx.fillStyle = lastVal >= 0 ? '#10b981' : '#ef4444';
  ctx.textAlign = 'right';
  ctx.fillText(label, pad.l + plotW, pad.t + 8);
}

function applyData(d) {
  _data = d;
  const p = d.portfolio;
  const a = d.alpha;
  const u = d.universe;

  // Header
  document.getElementById('last-ts').textContent = new Date(d.ts).toLocaleTimeString('en-IN');

  // Kill switch
  applyKillSwitch(d.kill_switch, d.kill_reason);

  // Stats
  document.getElementById('s-equity').textContent = '₹' + fmt(p.total_equity);
  document.getElementById('s-equity-sub').textContent = `₹${fmt(p.cash)} cash + ₹${fmt(p.invested)} invested`;
  const pnl = p.net_pnl;
  document.getElementById('s-pnl').textContent = '₹' + fmt(pnl);
  document.getElementById('s-pnl').className = 'stat-big ' + cls(pnl);

  const wr = p.win_rate;
  document.getElementById('s-winrate').textContent = wr.toFixed(1) + '%';
  document.getElementById('s-winrate').className = 'stat-big ' + (wr >= 50 ? 'pos' : wr >= 40 ? 'neu' : 'neg');
  document.getElementById('s-trades').textContent = p.trade_count + ' closed trades';

  // Regime
  const r = a.regime || 'range';
  document.getElementById('s-regime').innerHTML = `<span class="regime ${r}">${{bull:'🟢 BULL',bear:'🔴 BEAR',range:'🟡 RANGE'}[r] || r.toUpperCase()}</span>`;
  document.getElementById('s-regime-ts').textContent = 'alpha updated: ' + a.last_updated;

  // Components
  renderFactors(a.top_factors || []);
  renderRegimeWeights(a.regime_weights || {});
  renderPositions(p.positions || {});
  renderTrades(p.recent_trades || []);
  drawPnlCurve(d.pnl_curve || []);

  // Universe
  document.getElementById('u-count').textContent = u.nse500_count || '—';
  document.getElementById('u-fetched').textContent = 'last refresh: ' + (u.nse500_fetched || 'never');
  document.getElementById('u-adtv').textContent = u.adtv_cached || '—';
  document.getElementById('u-adtv-ts').textContent = 'updated: ' + (u.adtv_updated || 'never');
  document.getElementById('u-cash').textContent = '₹' + fmt(p.cash);
}

async function refresh() {
  try {
    const r = await fetch('/api/metrics');
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const d = await r.json();
    applyData(d);
  } catch(e) {
    document.getElementById('live-dot').className = 'pulse dead';
    console.warn('Refresh failed:', e);
  }
}

// Auto-refresh every 5 seconds
refresh();
setInterval(refresh, _refreshInterval);

// Redraw canvas on resize
window.addEventListener('resize', () => { if (_data) drawPnlCurve(_data.pnl_curve || []); });
</script>
</body>
</html>
"""


# ─────────────────────────────────────────────────────────────
# HTTP Request Handler
# ─────────────────────────────────────────────────────────────

class DashboardHandler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args):
        # Suppress default access log spam; only log errors
        pass

    def log_error(self, fmt, *args):
        pass

    def _json(self, data, status=200):
        body = json.dumps(data, default=str).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _html(self, body):
        b = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/dashboard"):
            self._html(DASHBOARD_HTML)
        elif path == "/api/metrics":
            try:
                self._json(get_all_metrics())
            except Exception as e:
                self._json({"error": str(e)}, 500)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/kill":
            try:
                activate_kill_switch("Manual dashboard kill switch")
                self._json({"ok": True, "message": "Kill switch activated"})
            except Exception as e:
                self._json({"ok": False, "error": str(e)}, 500)
        elif path == "/api/resume":
            try:
                deactivate_kill_switch()
                self._json({"ok": True, "message": "Kill switch removed"})
            except Exception as e:
                self._json({"ok": False, "error": str(e)}, 500)
        else:
            self.send_response(404)
            self.end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()


# ─────────────────────────────────────────────────────────────
# Server
# ─────────────────────────────────────────────────────────────

class ThreadedHTTPServer(HTTPServer):
    """Handle each request in a new thread so slow file reads don't block."""
    def process_request(self, request, client_address):
        t = threading.Thread(target=self._handle, args=(request, client_address), daemon=True)
        t.start()

    def _handle(self, request, client_address):
        try:
            self.finish_request(request, client_address)
        except Exception:
            pass
        finally:
            self.shutdown_request(request)


def run(host="127.0.0.1", port=8765):
    server = ThreadedHTTPServer((host, port), DashboardHandler)
    print(f"""
╔══════════════════════════════════════════════════╗
║  NIFTY EDGE v15 — Dashboard                      ║
║  URL:  http://{host}:{port:<29} ║
║  Kill switch file: locks/kill_switch_<date>.lock ║
║  Ctrl+C to stop                                  ║
╚══════════════════════════════════════════════════╝
""")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NIFTY EDGE v15 Dashboard Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port (default: 8765)")
    args = parser.parse_args()
    run(host=args.host, port=args.port)
