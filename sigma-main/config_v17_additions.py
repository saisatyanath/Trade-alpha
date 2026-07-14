"""
config_v17_additions.py — NIFTY EDGE v17: New Config Keys

HOW TO USE:
  Copy the block below into your existing config.py file,
  at the bottom under the v16 settings.

  These keys use getattr() defaults in all v17 modules,
  so they are fully backward-compatible — adding them is optional.
  Defaults are chosen to be safe (most features ON, conservative thresholds).
"""

# ─────────────────────────────────────────────────────────────
# v17 Block — paste this into your config.py
# ─────────────────────────────────────────────────────────────

# ── Corporate Action Adjustment ──────────────────────────────
CORP_ACTION_ADJUST    = True          # True = auto-adjust splits/bonuses in historical data
CORP_ACTION_GAP_PCT   = 8.0           # min % day-over-day gap to investigate as corp action
CORP_ACTION_CACHE_DIR = "ca_cache"    # directory for adjusted price cache files
CORP_ACTION_LOG_PATH  = "corp_action_log.csv"  # audit trail of detected events

# ── Dual-Feed Price Reconciliation ───────────────────────────
DUAL_FEED_ENABLED         = True      # True = cross-validate Kite prices vs NSE public API
DUAL_FEED_DIVERGENCE_PCT  = 0.5       # 50 bps divergence triggers warning + conservative price
DUAL_FEED_STALE_SEC       = 5.0       # Kite tick age (seconds) before switching to NSE feed
DUAL_FEED_CIRCUIT_COUNT   = 3         # divergences in CIRCUIT_WINDOW before halting symbol
DUAL_FEED_CIRCUIT_WINDOW  = 300       # seconds for circuit breaker sliding window

# ── Backtest Statistical Significance ────────────────────────
BACKTEST_STATS_ENABLED  = True        # True = run significance tests after every backtest
BACKTEST_N_TRIALS       = 10          # honest estimate of how many configs/symbols you tested
                                      # before this strategy. Be honest — affects DSR.
BACKTEST_BOOTSTRAP_N    = 1000        # bootstrap resamples (1000 = ~1s compute)
BACKTEST_PERM_N         = 500         # permutation test iterations

# ── Async Fetcher ─────────────────────────────────────────────
ASYNC_FETCH_ENABLED     = True        # True = use asyncio batch fetcher for N500 scans
                                      # False = fall back to ThreadPoolExecutor (v16 behaviour)

# ── P&L Decomposition ─────────────────────────────────────────
PNL_DECOMP_ENABLED  = True            # True = decompose every trade into alpha/beta/timing
PNL_DECOMP_NIFTY    = "NIFTY 50"      # Kite index symbol for market return reference
PNL_DECOMP_FILE     = "pnl_decomp.json"

# ── Data Integrity ────────────────────────────────────────────
DATA_VALIDATE_SERIES = True           # Run validate_price_series() before indicator compute
