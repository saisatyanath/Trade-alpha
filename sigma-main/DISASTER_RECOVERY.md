# NIFTY EDGE — Disaster Recovery Runbook
**Version:** v23 | **Last reviewed:** 2026-04 | **Owner:** operator

Read this document before going live. Print a copy or keep it on a phone.
When things break during market hours, you will not have time to think.

---

## 1. Severity Classification

| Level | Definition | Response time | First action |
|---|---|---|---|
| **P0** | Open positions + bot unreachable + can't place manual orders | Immediate | Call broker, flatten manually |
| **P1** | Bot down, positions open, can place manual orders | < 5 min | Activate standby, monitor manually |
| **P2** | Bot running but producing errors / kill-switch fired | < 15 min | Diagnose; escalate to P1 if stale |
| **P3** | Degraded (stale data, one feed down, metrics gap) | < 30 min | Failover feed, continue trading |

---

## 2. Emergency Contacts & Credentials

Fill this in before going live. Store a printed copy offline.

```
Zerodha support:    080-40402020 / support@zerodha.com
NSE emergency:      022-26598190
Broker account:     [YOUR_CLIENT_ID]
Kite API key:       [stored in config.py / env var KITE_API_KEY]
Server SSH:         ssh [user]@[host] -p [port] -i ~/.ssh/nifty_edge
Backup server SSH:  ssh [user]@[backup_host] -p [port]
Grafana:            http://[host]:3000  (admin / [password])
Prometheus:         http://[host]:9090
```

---

## 3. Runbook Sections

- [3.1 Kill switch fired](#31-kill-switch-fired)
- [3.2 Bot process crash](#32-bot-process-crash)
- [3.3 Primary server unreachable](#33-primary-server-unreachable)
- [3.4 Broker reconciliation halt](#34-broker-reconciliation-halt)
- [3.5 Data feed failure](#35-data-feed-failure)
- [3.6 Kite token expiry mid-session](#36-kite-token-expiry-mid-session)
- [3.7 Execution latency SLA breach](#37-execution-latency-sla-breach)
- [3.8 Full manual flatten](#38-full-manual-flatten)
- [3.9 End-of-day checklist](#39-end-of-day-checklist)

---

## 3.1 Kill Switch Fired

**Symptoms:** `nifty_edge_kill_switch_active 1` in Grafana. Bot stops placing orders.
All existing positions remain open — the kill switch does NOT auto-flatten.

**Cause:** Broker reconciliation drift > `CRITICAL_DRIFT_PCT` (5%), or manual activation.

**Steps:**

```bash
# 1. Check why it fired
grep "kill_switch\|KILL\|CRITICAL" /path/to/nifty_edge/logs/nifty_edge.log | tail -30

# 2. Check reconciliation status
python main.py --reconcile-status

# 3. If drift is a known ghost position (manual trade outside bot):
#    Deactivate kill switch and sync state
python main.py --deactivate-kill-switch

# 4. If drift is unexplained: DO NOT deactivate.
#    Flatten manually (see 3.8) then investigate.
```

**Do NOT restart the bot to clear the kill switch.** Restart does not reset it —
the kill switch state persists via `risk_engine.py` flag file.

---

## 3.2 Bot Process Crash

**Symptoms:** `systemctl status nifty_edge` shows `failed` or `inactive`.
`nifty_edge_up 0` in Grafana for > 5 minutes.

**Steps:**

```bash
# 1. Check crash reason
journalctl -u nifty_edge -n 100 --no-pager
# or
tail -100 /path/to/nifty_edge/logs/nifty_edge.log

# 2. Check if positions are open before restarting
python main.py --portfolio 2>/dev/null || true

# 3. Restart
sudo systemctl restart nifty_edge
sleep 10
sudo systemctl status nifty_edge

# 4. Verify recovery
python main.py --portfolio
```

**If crash repeats within 10 minutes:** do not keep restarting.
Check disk space, memory, and Python traceback. Activate standby (see 3.3).

---

## 3.3 Primary Server Unreachable

**Symptoms:** SSH timeout, Grafana unreachable, no metrics for > 10 minutes during
market hours.

**Steps:**

```bash
# From your local machine — check if server is pingable
ping [primary_host]

# If unreachable: activate hot failover on backup server
ssh [user]@[backup_host]
cd /path/to/nifty_edge_backup
python main.py --login          # get today's Kite token on backup
sudo systemctl start nifty_edge

# Confirm it's active and holding the hot_failover lock
python main.py --failover-status
```

**Hot failover design:** `hot_failover.py` uses a file lock to ensure only one
instance trades at a time. The backup instance will refuse to trade if the primary
is still holding the lock. If the primary is truly dead, the lock will be stale and
the backup will acquire it automatically after `FAILOVER_LOCK_TIMEOUT_SEC` (default 60s).

**After primary recovers:**

```bash
# On primary: ensure backup has released lock before starting
sudo systemctl start nifty_edge
# The primary will reclaim the lock within one heartbeat cycle
```

---

## 3.4 Broker Reconciliation Halt

**Symptoms:** Log line `BrokerReconciler: CRITICAL DRIFT — HALT`. Kill switch fires.
New orders blocked. Existing positions unaffected.

**Common causes:**
- Manual trade placed in Kite app outside the bot
- Partial fill not captured by order tracker
- Network blip caused fill callback to be dropped

**Steps:**

```bash
# 1. View current reconciliation state
grep "RECONCILE\|DRIFT\|reconciler" logs/nifty_edge.log | tail -40

# 2. Compare bot state vs broker
python main.py --portfolio           # bot's view
# Log into Kite app and check actual positions

# 3a. If mismatch is a known manual trade:
#     Sync bot state to broker reality, then clear halt
python main.py --sync-positions      # pulls actual positions from broker
python main.py --deactivate-kill-switch

# 3b. If mismatch is unexplained and > 5% of portfolio value:
#     Flatten all positions manually (see 3.8) then investigate offline
```

---

## 3.5 Data Feed Failure

**Symptoms:** `dual_feed.py` logging `STALE` for primary feed.
Signals continuing from secondary (REST) feed. No trading impact unless both fail.

**Single feed failure — no action needed:**

```bash
# Confirm secondary feed is healthy
grep "feed_health\|STALE\|fallback" logs/nifty_edge.log | tail -20
```

**Both feeds stale (no price data):**

```bash
# 1. Check NSE / Kite status
# https://status.zerodha.com
# https://twitter.com/zerodhaonline

# 2. If exchange halt (circuit breaker, technical glitch):
#    Bot will stop placing orders automatically (no price = no signal).
#    Monitor positions manually via Kite app.

# 3. If Kite WebSocket specifically failing:
sudo systemctl restart nifty_edge    # reconnects WebSocket on startup
```

---

## 3.6 Kite Token Expiry Mid-Session

**Symptoms:** `403 TokenException` in logs. All API calls failing.
Token is valid 6:00 AM – 6:00 AM (24h) but sometimes expires earlier.

**Steps:**

```bash
# 1. Re-login to get a fresh token
python main.py --login
# Follow the browser OAuth flow — takes ~30 seconds

# 2. Restart bot to pick up new token
sudo systemctl restart nifty_edge

# 3. Verify
python main.py --portfolio
```

**Prevention:** `token_manager.py` auto-refreshes at 6:00 AM via systemd timer.
If you changed your Kite password, you must `--login` manually.

---

## 3.7 Execution Latency SLA Breach

**Symptoms:** Grafana alert `nifty_edge_execution_latency_sla_breach = 1`.
P99 order-to-fill latency exceeds `EXECUTION_LATENCY_SLA_MS` (default 500ms).

**This does not stop trading.** It is an early warning of execution degradation.

**Diagnose:**

```bash
# Check recent fill latencies
grep "shortfall\|fill.*ms\|latency" logs/shortfall_$(date +%Y-%m-%d).csv | tail -20

# Check network latency to Kite servers
ping api.kite.trade -c 10
traceroute api.kite.trade
```

**Common causes and fixes:**

| Cause | Fix |
|---|---|
| Server under CPU load during scan | Reduce `SCAN_MAX_WORKERS` in config, or upgrade instance |
| Network route degraded | Switch to backup ISP / VPN endpoint if available |
| Kite API latency spike (their end) | Monitor https://status.zerodha.com; no action if < 30 min |
| Too many concurrent TWAP threads | Reduce `TWAP_POOL_MAX_WORKERS` in config |

If P99 > 2× SLA for more than one scan cycle, consider widening TWAP slices
(`TWAP_INTERVAL_SEC`) to reduce time-sensitivity of individual fills.

---

## 3.8 Full Manual Flatten

Use this when you need to exit all positions immediately and disable the bot.

```bash
# Step 1: Stop the bot FIRST to prevent it re-entering
sudo systemctl stop nifty_edge

# Step 2: Verify it stopped
sudo systemctl status nifty_edge

# Step 3: Check what positions are open
python main.py --portfolio

# Step 4: Place exit orders manually via Kite app
#   Log in to kite.zerodha.com → Positions → Exit All
#   OR use Kite mobile app → Positions → square off each

# Step 5: Confirm all positions closed in Kite app
#   Wait for fills, check P&L tab

# Step 6: Clear bot position state to match reality
python main.py --sync-positions     # reads actual broker state
python main.py --portfolio          # should show 0 open positions

# Step 7: Document the incident before restarting
```

**Do not restart the bot until you understand why you flattened.**

---

## 3.9 End-of-Day Checklist

Run this every day after 15:30 IST before shutting down for the night.

```bash
# 1. Confirm all intraday positions squared off (if MIS product)
python main.py --portfolio

# 2. Check today's P&L
python main.py --trades | tail -20

# 3. Check reconciliation passed
grep "reconcile\|DRIFT" logs/nifty_edge.log | grep $(date +%Y-%m-%d) | tail -10

# 4. Check execution quality
python main.py --execution-quality

# 5. Verify metrics snapshot is fresh (< 5 min old)
curl -s http://localhost:9101/health | python -m json.tool

# 6. Check disk space (logs accumulate)
df -h /path/to/nifty_edge
du -sh logs/ research_reports/ models/

# 7. Rotate logs if > 500MB
# (configure logrotate — see README_v10.md)

# 8. If running systemd timer for 6 AM token refresh, confirm it's active
systemctl status nifty-edge-token-refresh.timer
```

---

## 4. File Locations

| File | Purpose |
|---|---|
| `logs/nifty_edge.log` | Main application log |
| `logs/shortfall_YYYY-MM-DD.csv` | Per-day implementation shortfall |
| `metrics_snapshot.json` | Live Prometheus snapshot (atomic write) |
| `locks/*.lock` | Per-ticker TWAP execution locks |
| `locks/active.lock` | Hot failover primary lock |
| `models/` | Serialised XGBoost / HMM model files |
| `state/fill_benchmark.json` | Persisted fill quality records |
| `state/arbiter_state.json` | Pending exits, trailing stops |

---

## 5. Latency Budget (reference)

| Component | Target | Alert threshold |
|---|---|---|
| Scan cycle (50 symbols) | < 30s | > 55s |
| Order placement (Kite API) | < 200ms | > 500ms (SLA) |
| WebSocket tick lag | < 100ms | > 500ms (stale detection) |
| Metrics snapshot write | < 1ms | > 5s (stale exporter) |
| TWAP slice (incl. fill wait) | 60s ± 5s | > 90s |

---

*Keep this document version-controlled alongside the codebase.
Update the Emergency Contacts section before each live deployment.*
