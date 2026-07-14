"""
metrics_exporter.py — NIFTY EDGE v15: Prometheus Exposition Endpoint

Runs as a COMPLETELY SEPARATE PROCESS from the trading bot.
Prometheus scrapes GET /metrics every 15 seconds.
This process reads metrics_snapshot.json (written by metrics_writer.py)
and formats it into the Prometheus text exposition format.

Zero imports from the trading engine. Zero shared memory. Zero locks.
If metrics_snapshot.json is missing or stale, it emits safe zero-values.

Usage:
  python metrics_exporter.py               # default port 9101
  python metrics_exporter.py --port 9101

Prometheus scrape config (prometheus.yml):
  scrape_configs:
    - job_name: nifty_edge
      static_configs:
        - targets: ['localhost:9101']
      scrape_interval: 15s
"""

import argparse
import json
import os
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

SNAPSHOT_FILE = Path(__file__).parent / "metrics_snapshot.json"
STALE_AFTER_SEC = 300   # warn if snapshot older than 5 minutes

# ── Prometheus text format builder ────────────────────────────

def _g(name, value, labels=None, help_text=None, type_hint="gauge"):
    """Render one Prometheus metric in text exposition format."""
    lines = []
    if help_text:
        lines.append(f"# HELP {name} {help_text}")
    lines.append(f"# TYPE {name} {type_hint}")
    label_str = ""
    if labels:
        pairs = ",".join(f'{k}="{v}"' for k, v in labels.items())
        label_str = "{" + pairs + "}"
    lines.append(f"{name}{label_str} {value}")
    return "\n".join(lines)


def _c(name, value, labels=None, help_text=None):
    return _g(name, value, labels, help_text, type_hint="counter")


def build_prometheus_output(snap: dict, stale: bool) -> str:
    """Convert snapshot dict → Prometheus text format."""
    lines = []
    ts = snap.get("scan_ts_unix", 0)
    now = time.time()
    age = now - ts if ts else 9999

    # ── Bot health ────────────────────────────────────────────
    lines.append(_g("nifty_edge_up",
                    1 if (not stale and age < STALE_AFTER_SEC) else 0,
                    help_text="1 if metrics snapshot is fresh (< 5 min old)"))

    lines.append(_g("nifty_edge_snapshot_age_seconds",
                    round(age, 1),
                    help_text="Seconds since last metrics snapshot was written"))

    lines.append(_g("nifty_edge_scan_duration_seconds",
                    snap.get("scan_duration_sec", 0),
                    help_text="Wall-clock time of last full scan cycle"))

    lines.append(_g("nifty_edge_symbols_scanned_total",
                    snap.get("symbols_scanned", 0),
                    help_text="Number of symbols processed in last scan"))

    lines.append(_g("nifty_edge_kill_switch_active",
                    snap.get("kill_switch", 0),
                    help_text="1 if daily kill switch is engaged"))

    # ── Portfolio ─────────────────────────────────────────────
    lines.append(_g("nifty_edge_portfolio_equity_rupees",
                    snap.get("total_equity", 0),
                    help_text="Total portfolio equity (cash + invested) in INR"))

    lines.append(_g("nifty_edge_portfolio_cash_rupees",
                    snap.get("cash", 0),
                    help_text="Available cash in INR"))

    lines.append(_g("nifty_edge_portfolio_invested_rupees",
                    snap.get("invested", 0),
                    help_text="Capital currently deployed in open positions"))

    lines.append(_g("nifty_edge_portfolio_open_positions",
                    snap.get("open_positions", 0),
                    help_text="Number of open stock positions"))

    lines.append(_g("nifty_edge_portfolio_net_pnl_rupees",
                    snap.get("net_pnl", 0),
                    help_text="Cumulative net realised P&L in INR (after charges)"))

    lines.append(_g("nifty_edge_portfolio_win_rate",
                    snap.get("win_rate", 0),
                    help_text="Fraction of closed trades that were profitable (0–1)"))

    lines.append(_g("nifty_edge_portfolio_trade_count_total",
                    snap.get("trade_count", 0),
                    help_text="Total number of closed (SELL) trades"))

    # ── Signal quality ────────────────────────────────────────
    lines.append(_g("nifty_edge_signals_buy",
                    snap.get("signals_buy", 0),
                    help_text="Number of BUY signals in last scan"))

    lines.append(_g("nifty_edge_signals_sell",
                    snap.get("signals_sell", 0),
                    help_text="Number of SELL signals in last scan"))

    lines.append(_g("nifty_edge_signals_hold",
                    snap.get("signals_hold", 0),
                    help_text="Number of HOLD signals in last scan"))

    lines.append(_g("nifty_edge_avg_ml_confidence",
                    snap.get("avg_ml_confidence", 0),
                    help_text="Average ML model confidence across scanned symbols (0–1)"))

    lines.append(_g("nifty_edge_avg_ic_score",
                    snap.get("avg_ic_score", 0),
                    help_text="Average absolute IC-weighted factor score across symbols"))

    lines.append(_g("nifty_edge_avg_quant_score",
                    snap.get("avg_quant_score", 0),
                    help_text="Average absolute quant score across symbols"))

    # ── HMM regime ────────────────────────────────────────────
    lines.append(_g("nifty_edge_hmm_probability",
                    snap.get("hmm_p_bull", 0),
                    labels={"regime": "bull"},
                    help_text="HMM soft probability for each market regime"))
    lines.append("# TYPE nifty_edge_hmm_probability gauge")  # already emitted above
    lines.append(f'nifty_edge_hmm_probability{{regime="range"}} {snap.get("hmm_p_range", 0)}')
    lines.append(f'nifty_edge_hmm_probability{{regime="bear"}} {snap.get("hmm_p_bear", 0)}')

    lines.append(_g("nifty_edge_hmm_reliable",
                    snap.get("hmm_reliable", 0),
                    help_text="1 if HMM meta-model passed reliability checks this scan"))

    # ── Risk ──────────────────────────────────────────────────
    lines.append(_g("nifty_edge_portfolio_var_pct",
                    snap.get("var_pct", 0),
                    help_text="1-day 95% VaR as fraction of portfolio value"))

    lines.append(_g("nifty_edge_portfolio_cvar_pct",
                    snap.get("cvar_pct", 0),
                    help_text="1-day 95% CVaR (Expected Shortfall) as fraction of portfolio"))

    # ── v19: Kelly, correlation gate, live risk-adjusted returns, macro ──
    lines.append(_g("nifty_edge_kelly_fraction",
                    snap.get("kelly_fraction", 0),
                    help_text="Kelly fraction used for position sizing in last scan (0–1)"))

    lines.append(_g("nifty_edge_corr_gate_blocks_total",
                    snap.get("corr_gate_blocks", 0),
                    help_text="Number of trades blocked by correlation gate in last scan"))

    lines.append(_g("nifty_edge_live_sharpe",
                    snap.get("live_sharpe", 0),
                    help_text="Rolling live Sharpe ratio (annualised) from closed trades"))

    lines.append(_g("nifty_edge_live_sortino",
                    snap.get("live_sortino", 0),
                    help_text="Rolling live Sortino ratio (annualised) from closed trades"))

    lines.append(_g("nifty_edge_max_drawdown_pct",
                    snap.get("max_drawdown_pct", 0),
                    help_text="Maximum drawdown from equity peak as fraction of peak (0–1)"))

    lines.append(_g("nifty_edge_macro_size_multiplier",
                    snap.get("macro_size_mult", 1.0),
                    labels={"regime": snap.get("macro_regime", "unknown")},
                    help_text="Macro overlay position-size multiplier (e.g. 0.5 in panic mode)"))

    # ── v23: Execution Latency SLA ────────────────────────────
    # P50 and P99 order-to-fill latency in milliseconds.
    # Grafana alert rule: fire when nifty_edge_execution_latency_p99_ms > SLA.
    sla_ms = snap.get("exec_latency_sla_ms", 500.0)
    p99_ms = snap.get("exec_p99_latency_ms", 0.0)

    lines.append(_g("nifty_edge_execution_latency_p50_ms",
                    snap.get("exec_p50_latency_ms", 0.0),
                    help_text="Median order-to-fill latency in milliseconds"))

    lines.append(_g("nifty_edge_execution_latency_p99_ms",
                    p99_ms,
                    help_text="P99 order-to-fill latency in milliseconds (SLA target)"))

    lines.append(_g("nifty_edge_execution_latency_sla_ms",
                    sla_ms,
                    help_text="Configured execution latency SLA in milliseconds (EXECUTION_LATENCY_SLA_MS)"))

    # 1 = SLA currently breached, 0 = within SLA.  Used for Grafana alerting.
    lines.append(_g("nifty_edge_execution_latency_sla_breach",
                    1 if (p99_ms > sla_ms and p99_ms > 0) else 0,
                    help_text="1 if P99 order-to-fill latency exceeds the configured SLA"))

    lines.append(_g("nifty_edge_execution_sla_breach_pct",
                    snap.get("exec_sla_breach_pct", 0.0),
                    help_text="Percentage of fills exceeding the latency SLA"))

    lines.append(_g("nifty_edge_execution_timed_fills_total",
                    snap.get("exec_n_timed_fills", 0),
                    help_text="Number of fills with order-to-fill latency recorded"))

    # ── Per-symbol alpha scores (labelled gauge) ──────────────
    per_sym = snap.get("per_symbol", [])
    if per_sym:
        lines.append("# HELP nifty_edge_symbol_quant_score Quant score per symbol in last scan")
        lines.append("# TYPE nifty_edge_symbol_quant_score gauge")
        for s in per_sym:
            sym = s["symbol"].replace("-", "_")
            lines.append(f'nifty_edge_symbol_quant_score{{symbol="{sym}",signal="{s["signal"]}"}} {s["quant_score"]}')

        lines.append("# HELP nifty_edge_symbol_ml_confidence ML confidence per symbol")
        lines.append("# TYPE nifty_edge_symbol_ml_confidence gauge")
        for s in per_sym:
            sym = s["symbol"].replace("-", "_")
            lines.append(f'nifty_edge_symbol_ml_confidence{{symbol="{sym}"}} {s["ml_conf"]}')

        lines.append("# HELP nifty_edge_symbol_ic_score IC-weighted factor score per symbol")
        lines.append("# TYPE nifty_edge_symbol_ic_score gauge")
        for s in per_sym:
            sym = s["symbol"].replace("-", "_")
            lines.append(f'nifty_edge_symbol_ic_score{{symbol="{sym}"}} {s["ic_score"]}')

    return "\n".join(lines) + "\n"


def read_snapshot() -> tuple[dict, bool]:
    """Read metrics_snapshot.json. Returns (data, is_stale)."""
    try:
        with open(SNAPSHOT_FILE) as f:
            snap = json.load(f)
        age = time.time() - snap.get("scan_ts_unix", 0)
        return snap, age > STALE_AFTER_SEC
    except FileNotFoundError:
        return {}, True
    except Exception:
        return {}, True


# ── HTTP Handler ──────────────────────────────────────────────

class PrometheusHandler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args):
        pass   # suppress default access log

    def do_GET(self):
        if self.path in ("/metrics", "/metrics/"):
            snap, stale = read_snapshot()
            body = build_prometheus_output(snap, stale).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type",
                             "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif self.path in ("/", "/health"):
            snap, stale = read_snapshot()
            age = time.time() - snap.get("scan_ts_unix", 0) if snap else 9999
            status = 200 if age < STALE_AFTER_SEC else 503
            body = json.dumps({
                "status":   "ok" if status == 200 else "stale",
                "age_sec":  round(age, 1),
                "snapshot": bool(snap),
            }).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        else:
            self.send_response(404)
            self.end_headers()


def run(host="0.0.0.0", port=9101):
    server = HTTPServer((host, port), PrometheusHandler)
    print(f"""
╔══════════════════════════════════════════════════════╗
║  NIFTY EDGE v15 — Prometheus Metrics Exporter        ║
║  Metrics endpoint: http://{host}:{port}/metrics       ║
║  Health check:     http://{host}:{port}/health        ║
║  Scrape interval:  15s (set in prometheus.yml)       ║
║  Ctrl+C to stop                                      ║
╚══════════════════════════════════════════════════════╝
""")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nExporter stopped.")
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NIFTY EDGE v15 Prometheus Exporter")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9101)
    args = parser.parse_args()
    run(host=args.host, port=args.port)
