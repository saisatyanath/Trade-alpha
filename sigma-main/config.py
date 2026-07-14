# ─────────────────────────────────────────────────────────────
# NIFTY EDGE — Configuration
# ─────────────────────────────────────────────────────────────
# HOW TO GET YOUR KITE API CREDENTIALS:
#   1. Go to https://developers.kite.trade/
#   2. Create an app → get API_KEY and API_SECRET
#   3. Set redirect URL to http://127.0.0.1 in app settings
#   4. Run `python main.py --login` once to get your first token
#      Subsequent tokens are auto-refreshed via token_manager.py
#
# HOW TO GET YOUR GEMINI KEY:
#   https://aistudio.google.com/app/apikey  (free, no card)
# ─────────────────────────────────────────────────────────────

import os

# ── Kite Connect (Zerodha) ──────────────────────────────────
KITE_API_KEY      = os.getenv("KITE_API_KEY",    "your_api_key_here")
KITE_API_SECRET   = os.getenv("KITE_API_SECRET", "your_api_secret_here")
KITE_REDIRECT_URL = os.getenv("KITE_REDIRECT_URL", "http://127.0.0.1")
KITE_ACCESS_TOKEN = os.getenv("KITE_ACCESS_TOKEN", "")  # generated daily via --login; also settable via env

# ── Upstox (market data — tick streaming + historical, 100% free) ──
# HOW TO GET YOUR UPSTOX API CREDENTIALS:
#   1. Go to https://account.upstox.com/developer/apps
#   2. Create an app (App Type = "API Trading") → get API_KEY and API_SECRET
#   3. Set UPSTOX_REDIRECT_URL in your app settings (http://127.0.0.1 works)
#   4. Each morning run:  python main.py --upstox-login
#      Paste the 'code' from the redirect URL — token saved to upstox_token.json
UPSTOX_API_KEY      = os.getenv("UPSTOX_API_KEY",      "your_upstox_api_key_here")
UPSTOX_API_SECRET   = os.getenv("UPSTOX_API_SECRET",   "your_upstox_api_secret_here")
UPSTOX_REDIRECT_URL = os.getenv("UPSTOX_REDIRECT_URL", "http://127.0.0.1")
UPSTOX_ACCESS_TOKEN = os.getenv("UPSTOX_ACCESS_TOKEN", "")  # refreshed daily via --upstox-login

# ── Gemini AI ───────────────────────────────────────────────
GEMINI_API_KEY  = os.getenv("GEMINI_API_KEY", "your_gemini_key_here")
GEMINI_MODEL    = "gemini-2.0-flash"

# ── Trading Mode ─────────────────────────────────────────────
# PAPER_TRADING = True  → virtual trades only, real data
# PAPER_TRADING = False → REAL orders via Kite place_order()
#                         ⚠️  Only set False when you fully understand the risks
PAPER_TRADING   = True
DEMO_CASH       = 100_000

# ── Strategy Parameters ─────────────────────────────────────
MAX_POSITION_PCT  = 10          # max % of portfolio per position
STOP_LOSS_PCT     = 2.0
TAKE_PROFIT_PCT   = 5.0
MIN_CONFIDENCE    = 0.55
# V9: reduced from 300s → 60s to align with 5-minute candle close cadence.
# The WebSocket tick data is already collected at sub-second resolution;
# scanning every 60s means signals fire within 1 minute of a candle closing.
SCAN_INTERVAL_SEC = 60

# ── Kite API Rate Limiting ───────────────────────────────────
# Kite allows ~3 historical data requests/second
# These settings prevent rate limit errors during bulk scans
HIST_FETCH_DELAY_SEC  = 0.4    # delay between each historical fetch
HIST_FETCH_MAX_RETRY  = 3      # retries on 429 / network error
QUOTE_BATCH_SIZE      = 200    # max symbols per bulk quote call (Kite max=500)

# ── Watchlists ──────────────────────────────────────────────
PRESETS = {
    "nifty50": [
        "RELIANCE","TCS","HDFCBANK","INFY","ICICIBANK","HINDUNILVR","SBIN",
        "BHARTIARTL","KOTAKBANK","LT","AXISBANK","WIPRO","HCLTECH","TECHM",
        "MARUTI","TITAN","ULTRACEMCO","BAJFINANCE","ASIANPAINT","NESTLEIND",
        "ONGC","NTPC","POWERGRID","COALINDIA","BPCL","IOC","GRASIM",
        "ADANIENT","ADANIPORTS","TATAMOTORS","TATASTEEL","HDFCLIFE",
        "SBILIFE","SUNPHARMA","DRREDDY","CIPLA","DIVISLAB","APOLLOHOSP",
        "BAJAJ-AUTO","EICHERMOT","HEROMOTOCO","M&M","TATACONSUM",
        "INDUSINDBK","BRITANNIA","HINDALCO","JSWSTEEL","UPL","SHREECEM","VEDL"
    ],
    "it":     ["TCS","INFY","WIPRO","HCLTECH","TECHM","MPHASIS","LTIM","COFORGE","PERSISTENT","KPITTECH"],
    "bank":   ["HDFCBANK","ICICIBANK","SBIN","KOTAKBANK","AXISBANK","INDUSINDBK","BANDHANBNK","FEDERALBNK","YESBANK","IDFCFIRSTB"],
    "pharma": ["SUNPHARMA","DRREDDY","CIPLA","DIVISLAB","AUROPHARMA","LUPIN","BIOCON","ALKEM","ABBOTINDIA","IPCALAB"],
}

# ── Technical Indicator Settings ────────────────────────────
RSI_PERIOD   = 14
EMA_FAST     = 9
EMA_SLOW     = 21
EMA_TREND    = 50              # 50-day EMA for trend filter
MACD_FAST    = 12
MACD_SLOW    = 26
MACD_SIGNAL  = 9
BB_PERIOD    = 20
BB_STD       = 2
ADX_PERIOD   = 14              # ADX for trend strength
HIST_DAYS    = 120             # enough for 50-EMA + all indicators

# ── Scoring Thresholds ───────────────────────────────────────
RSI_OVERSOLD_STRONG   = 30
RSI_OVERSOLD_MILD     = 40
RSI_OVERBOUGHT_MILD   = 60
RSI_OVERBOUGHT_STRONG = 70
SCORE_BUY_THRESHOLD   = 2
SCORE_SELL_THRESHOLD  = -2

# ── Trend Mode ───────────────────────────────────────────────
# "trend"      → only BUY in uptrend (price > EMA50), only SELL in downtrend
# "reversion"  → classic oversold/overbought mean reversion
# "hybrid"     → trend filter + reversion signals (recommended)
STRATEGY_MODE = "hybrid"

# ── ADX Trend Strength Filter ────────────────────────────────
# Only trade when ADX > this threshold (strong trend present)
# Set to 0 to disable
ADX_MIN_FOR_TREND = 20

# ── Kite Order Settings ─────────────────────────────────────
EXCHANGE   = "NSE"
PRODUCT    = "CNC"             # CNC=delivery, MIS=intraday
ORDER_TYPE = "MARKET"

# ── Fix 1: Market Regime Detection ───────────────────────────
# Nifty 50 index symbol used to judge overall market mood.
# Regime is computed from the index's own EMA50 + ADX each scan.
# "bull"  → index above EMA50, ADX trending   → full signals allowed
# "bear"  → index below EMA50, ADX trending   → only SELL/HOLD allowed
# "range" → ADX weak (< ADX_MIN_FOR_TREND)    → tighten thresholds
MARKET_REGIME_SYMBOL  = "NIFTY 50"   # Kite quote key for Nifty index
REGIME_BULL_MULT      = 1.0          # score multiplier in bull market
REGIME_BEAR_MULT      = 0.5          # dampen BUY scores heavily in bear
REGIME_RANGE_MULT     = 0.75         # dampen all scores in ranging market

# ── Fix 2: Indicator Weights ──────────────────────────────────
# Each indicator contributes a weighted score instead of flat +1/+2/+3.
# Higher weight = more important signal. Must sum to any positive value
# (they are normalised internally). Tune these to your strategy.
WEIGHT_TREND_EMA50  = 3.0   # macro trend is most important
WEIGHT_MACD         = 2.5   # confirmed momentum crossover
WEIGHT_RSI          = 1.5   # mean reversion — useful but can be noisy
WEIGHT_EMA_CROSS    = 2.0   # short-term momentum confirmation
WEIGHT_BB           = 1.0   # band position — weakest signal
WEIGHT_VOLUME       = 1.5   # volume confirms price moves

# ── Fix 3: ATR-Based Position Sizing ─────────────────────────
# Instead of buying a fixed % of cash, size positions so that
# 1 ATR move = ATR_RISK_PCT % of total portfolio value.
# Calm stocks → bigger qty. Wild stocks → smaller qty.
# Hard cap: position still cannot exceed MAX_POSITION_PCT of cash.
ATR_RISK_PCT          = 1.0    # risk 1% of portfolio per ATR move
ATR_SIZING_ENABLED    = True   # set False to revert to flat sizing

# ── Fix 4: Sector Exposure Heat Map ──────────────────────────
# Maximum number of open positions allowed per sector at any time.
# Bot will skip a BUY if that sector is already at its limit.
MAX_POSITIONS_PER_SECTOR = 2

SECTOR_MAP = {
    # IT
    "TCS": "IT", "INFY": "IT", "WIPRO": "IT", "HCLTECH": "IT",
    "TECHM": "IT", "MPHASIS": "IT", "LTIM": "IT", "COFORGE": "IT",
    "PERSISTENT": "IT", "KPITTECH": "IT",
    # BANK
    "HDFCBANK": "BANK", "ICICIBANK": "BANK", "SBIN": "BANK",
    "KOTAKBANK": "BANK", "AXISBANK": "BANK", "INDUSINDBK": "BANK",
    "BANDHANBNK": "BANK", "FEDERALBNK": "BANK", "YESBANK": "BANK",
    "IDFCFIRSTB": "BANK",
    # PHARMA
    "SUNPHARMA": "PHARMA", "DRREDDY": "PHARMA", "CIPLA": "PHARMA",
    "DIVISLAB": "PHARMA", "AUROPHARMA": "PHARMA", "LUPIN": "PHARMA",
    "BIOCON": "PHARMA", "ALKEM": "PHARMA", "ABBOTINDIA": "PHARMA",
    "IPCALAB": "PHARMA",
    # FMCG
    "HINDUNILVR": "FMCG", "NESTLEIND": "FMCG", "BRITANNIA": "FMCG",
    "DABUR": "FMCG", "MARICO": "FMCG",
    # AUTO
    "MARUTI": "AUTO", "TATAMOTORS": "AUTO", "M&M": "AUTO",
    "BAJAJ-AUTO": "AUTO", "EICHERMOT": "AUTO",
    # ENERGY / OIL
    "RELIANCE": "ENERGY", "ONGC": "ENERGY", "BPCL": "ENERGY",
    "IOC": "ENERGY", "NTPC": "ENERGY",
    # INFRA / INDUSTRIAL
    "LT": "INFRA", "ULTRACEMCO": "INFRA", "ADANIPORTS": "INFRA",
    # FINANCE (non-bank)
    "BAJFINANCE": "FINANCE", "BAJAJFINSV": "FINANCE", "HDFCLIFE": "FINANCE",
    "SBILIFE": "FINANCE",
    # CONSUMER
    "TITAN": "CONSUMER", "ASIANPAINT": "CONSUMER", "PIDILITIND": "CONSUMER",
    "BHARTIARTL": "TELECOM",
}

# ── Fix 5 / V9: Candle Interval ──────────────────────────────
# V9 default is "5minute" — fires signals within 60s of each 5-min close.
# WebSocket ticks (ticker_engine.py) already deliver sub-second prices;
# switching from "day" to "5minute" makes full use of that live feed.
#
# Kite historical_data limits for intraday intervals:
#   5minute  → max 60 calendar days lookback
#   15minute → max 60 calendar days
#   60minute → max 400 calendar days
#   day      → max 2000 calendar days
#
# HIST_DAYS is auto-capped in data_engine.py based on this interval.
CANDLE_INTERVAL = "5minute"

# ── Fix 3: GTT Stop-Loss ─────────────────────────────────────
# In LIVE mode, a GTT (Good Till Triggered) resting stop-loss is placed
# on Kite immediately after every BUY. It fires even if the bot process
# crashes. The GTT is cancelled automatically when we SELL.
# Trigger = entry × (1 - STOP_LOSS_PCT/100)
# Limit   = trigger × 0.995  (slightly below trigger to guarantee fill)
# NOTE: GTTs are only placed in LIVE mode (PAPER_TRADING = False).
# Instead of trusting a single Gemini call, we keep a short rolling
# window of the last N confidence scores per symbol. The smoothed
# (average) confidence is used for trade decisions. This eliminates
# single-call mood swings.
AI_CONFIDENCE_WINDOW  = 3      # rolling average over last 3 scans
# Stored in memory only (resets on restart) — lightweight, no disk I/O

# ── Fix 6: Smooth Continuous Score (no integer cliff) ─────────
# Raw weighted score is mapped to a 0-1 confidence via a sigmoid
# function instead of hard integer steps.
# SCORE_BUY_THRESHOLD / SCORE_SELL_THRESHOLD still used as the
# centre-point of the sigmoid, but scores near the threshold get
# a proportionally lower confidence instead of a binary yes/no.
SCORE_SIGMOID_STEEPNESS = 0.4  # higher = steeper cliff (more binary)
                                # lower  = smoother gradient

# ═════════════════════════════════════════════════════════════
# Professional Quant Upgrades
# ═════════════════════════════════════════════════════════════

# ── 1. WebSocket Streaming (ticker_engine.py) ─────────────────
# Set True to use KiteTicker WebSocket instead of REST polling.
# Falls back to REST if connection fails.
WEBSOCKET_ENABLED = True

# ── 2. HMM Regime Detection (hmm_regime.py) ──────────────────
# Hidden Markov Model — learns bull/range/bear from return + vol history.
# Requires: pip install hmmlearn scipy
# Falls back to simple EMA/ADX detector if hmmlearn not installed.
HMM_ENABLED        = True
HMM_MIN_TRAIN_BARS = 60
# Minimum consecutive scans a regime must hold before the HARD LABEL flips.
# This lock prevents noisy label thrashing on retrain.
# v15 note: factor weights now use SOFT state_probs (not the locked label),
#   so they start adjusting as soon as P(bear) rises — no lag from this lock.
#   The lock only affects the printed regime label and arbiter regime gates.
HMM_REGIME_LOCK_SCANS = 5   # v11: raised from 3; v15: lag eliminated via soft probs

# ── 3. TWAP Execution (twap_engine.py) ───────────────────────
# Splits large orders into N time-sliced limit orders (live mode only).
# Paper trading always uses single simulated fill.
TWAP_ENABLED        = True
TWAP_SLICES         = 5      # 5 child orders
TWAP_INTERVAL_SEC   = 60     # one per minute (5 min total window)
TWAP_MIN_QTY        = 10     # below this qty → single market order
TWAP_LIMIT_BUFFER   = 0.002  # BUY limit = LTP × 1.002

# ── 4. Portfolio VaR (risk_engine.py) ────────────────────────
# Statistical worst-case loss computed each scan cycle.
# BUYs blocked when VaR exceeds VAR_LIMIT_PCT of portfolio.
VAR_ENABLED         = True
VAR_CONFIDENCE      = 0.95    # 95% confidence level
VAR_LIMIT_PCT       = 5.0     # block buys if 1-day VaR > 5% of portfolio
VAR_LOOKBACK_DAYS   = 252     # 1 year of return history
MONTE_CARLO_SIMS    = 10_000  # MC simulation paths

# ── Fix 1: Race Condition — File-Based Lock ───────────────────
# locks/<TICKER>.lock is created before any TWAP execution.
# If the lock file is held by another thread, the new request is
# silently skipped — preventing double-entry.
# No config needed; lock directory is auto-created by twap_engine.py.

# ── Fix 2: Adaptive VWAP Execution ───────────────────────────
# Each TWAP slice is capped at TWAP_VWAP_VOL_CAP_PCT of the
# last-minute traded volume. Protects against sweeping thin order books.
TWAP_VWAP_VOL_CAP_PCT = 0.10   # 10% of last-minute volume per slice

# ── Fix 3: High-Availability Heartbeat ───────────────────────
# In watch mode, a Telegram "OK" heartbeat is sent every hour.
# If heartbeats stop, the server has likely crashed.
# systemd service file: nifty_edge.service (see README for setup)
# No extra config needed — uses existing TELEGRAM_BOT_TOKEN.

# ── Fix 4: Max Daily Loss Kill Switch ────────────────────────
# If total daily MTM (realised + unrealised) drops below
# -MDL_PCT% of SESSION_START_EQUITY, the bot:
#   1. Cancels all GTT orders
#   2. Market-sells all open positions
#   3. Locks trading for the rest of the day
MDL_PCT = 2.0    # trigger kill switch at -2% of session-start equity

# ── V8: Static IP Whitelist Check ─────────────────────────────
# Set EXPECTED_PUBLIC_IP to your ISP-assigned static IP.
# At startup the bot fetches its current public IP and aborts
# if it doesn't match — prevents accidental trading from a
# dynamic IP that Zerodha has not whitelisted.
# Set to "" to skip the check (not recommended for live trading).
EXPECTED_PUBLIC_IP = os.getenv("EXPECTED_PUBLIC_IP", "")   # e.g. "203.0.113.42"

# ── V8: SEBI Audit Trail (trades.csv) ─────────────────────────
# Every BUY/SELL is appended to TRADES_CSV_PATH in addition to
# portfolio_state.json.  The CSV includes order_id, exchange
# timestamp, and signal_source for SEBI automated-order audit.
TRADES_CSV_PATH = os.getenv("TRADES_CSV_PATH", "trades_audit.csv")

# ── Fix 5: NSE Opening Noise Filter ──────────────────────────
# Execution is blocked during 9:15–9:25 AM.
# Signals are still calculated; orders wait until 9:25 AM.
NSE_OPEN_WAIT_MINUTES = 10   # wait 10 min after open (9:15 + 10 = 9:25)

# ── Fix 6: AI Consensus (3-prompt majority vote) ─────────────
# analyse_stock() now sends 3 prompts (momentum / mean-reversion /
# risk-first framing). Decision requires 2/3 agreement.
# No extra config needed — built into analysis_engine.py.

# ═════════════════════════════════════════════════════════════
# v10 New Configuration
# ═════════════════════════════════════════════════════════════

# ── Arbiter / Risk ────────────────────────────────────────────
# 50% exit at +3% profit (partial exit)
PARTIAL_EXIT_PCT       = 3.0      # trigger partial sell at +3%
PARTIAL_EXIT_FRACTION  = 0.5      # sell 50% of position

# Trailing stop-loss
TRAILING_STOP_PCT      = 1.5      # trail at 1.5% below running peak

# Cooldown after 3 consecutive losses
MAX_SESSION_LOSSES     = 3
LOSS_COOLDOWN_MINUTES  = 60

# Tick size filter for new BUY entries (% move today)
TICK_FILTER_MIN_PCT    = 2.0
TICK_FILTER_MAX_PCT    = 3.0

# WebSocket freshness guard
WS_MAX_IDLE_SEC        = 2.0      # WS tick older than this → no new BUY

# Market hours guards (no new BUY)
NO_ENTRY_OPEN_WAIT_MIN = 15       # block 09:15 → 09:30
NO_ENTRY_CLOSE_HOUR    = 15
NO_ENTRY_CLOSE_MIN     = 15       # block after 15:15

# Reconcile interval
RECONCILE_INTERVAL_SEC = 30

# ── Advanced Indicators ───────────────────────────────────────
STOCH_RSI_ENABLED      = True
OBV_DIV_ENABLED        = True
CANDLE_PATTERN_ENABLED = True

# StochRSI weight in quant score
WEIGHT_STOCH_RSI       = 1.0
# OBV divergence weight
WEIGHT_OBV_DIV         = 0.8
# Candle pattern weight (scaled by candle_pattern_bias() in advanced_indicators)
WEIGHT_CANDLE          = 0.6


# ═════════════════════════════════════════════════════════════
# v12 New Configuration
# ═════════════════════════════════════════════════════════════

# ── Signal Engine: Multi-Timeframe ───────────────────────────
MTF_ENABLED             = True       # compute 5min/15min/60min signals per symbol
MTF_MIN_CONFLUENCE      = 60         # skip BUY/SELL below this confluence score
MTF_HIGH_BAND           = 75         # confluence score for full position size

# ── Signal Engine: Volatility Regime Filter ──────────────────
VOL_REGIME_ENABLED      = True
VOL_ATR_PERIOD          = 14
VOL_ATR_LOOKBACK        = 60         # bars to compute percentile rank

# ── Signal Engine: Opening Range Breakout ────────────────────
ORB_ENABLED             = True

# ── Smart Exit ───────────────────────────────────────────────
SMART_EXIT_ENABLED      = True
ATR_STOP_MULT           = 1.5        # initial stop = entry − mult × ATR
CHANDELIER_MULT         = 3.0        # chandelier stop = peak − mult × ATR
TIER1_ATR_MULT          = 2.0        # +2 ATR → sell 40%
TIER2_ATR_MULT          = 4.0        # +4 ATR → sell 40%
TIER3_ATR_MULT          = 6.0        # +6 ATR → sell remainder
MAX_HOLD_BARS           = 48         # force exit after 48 bars (4h @ 5min)

# ── Trade Journal & Auto-Blacklist ───────────────────────────
JOURNAL_ENABLED         = True
BLACKLIST_CONSECUTIVE_LOSSES = 3     # blacklist after N consecutive losses

# ── Anthropic Claude AI (replaces Gemini) ────────────────────
# v12 switches AI backbone from Gemini to Claude Sonnet for:
#   - higher quality multi-frame reasoning
#   - deterministic JSON via tool_use schema enforcement
#   - better NSE market understanding from richer training data
# Set ANTHROPIC_API_KEY env var — get it at console.anthropic.com
ANTHROPIC_API_KEY       = __import__("os").getenv("ANTHROPIC_API_KEY", "your_anthropic_key_here")
ANTHROPIC_MODEL         = "claude-sonnet-4-20250514"

# Keep Gemini as fallback in case Anthropic quota is exceeded
GEMINI_FALLBACK_ENABLED = True       # fall back to Gemini if Claude fails

# ═════════════════════════════════════════════════════════════
# v13 Institutional Research Layer Configuration
# ═════════════════════════════════════════════════════════════

# ── Universe ─────────────────────────────────────────────────
LIVE_UNIVERSE_TIER      = "nifty500"    # 500-stock live scan universe (v15)
RESEARCH_UNIVERSE_TIER  = "nifty500"   # 500 stocks for IC computation (v15)
# Note: Nifty500 constituents are fetched fresh from NSE weekly via
# universe_manager.fetch_nifty500_constituents(). The static fallback list
# in universe_manager.py is used when NSE is unreachable.

# ── IC / Alpha Research ──────────────────────────────────────
IC_UPDATE_ENABLED       = True          # update IC online each scan
IC_FLUSH_HORIZON_BARS   = 5             # bars after signal to compute realised return
FACTOR_INVERSION_ALERT  = True          # Telegram alert on inverted factor ICIR

# ── Portfolio Optimiser ───────────────────────────────────────
MVO_ENABLED             = True          # use MVO for position sizing
MVO_RISK_AVERSION       = 2.0           # γ — higher = more conservative
MVO_TURNOVER_PENALTY    = 0.005         # λ_tc — penalise rebalancing churn

# ── v32: Universe & MVO Expansion ─────────────────────────────
# Raised from 25 → 150. MVO at 150 names runs in ~0.3s on modern hardware
# (Ledoit-Wolf O(n²p) with n=150 symbols, p=60 days ≈ trivial).
# The practical limit is data quality + ADV liquidity, not compute.
MVO_MAX_SYMBOLS         = 150           # optimise top N by μ (was 25 in v31)
MVO_MAX_WEIGHT          = 0.08          # tighter per-position cap at larger N (was 0.15)
MVO_MIN_WEIGHT          = 0.003         # floor weight (0.3%)
MVO_COV_LOOKBACK_DAYS   = 60            # Ledoit-Wolf lookback
MVO_LW_SHRINKAGE        = None          # None = auto Ledoit-Wolf; float = manual α
MVO_FALLBACK_EQUAL      = True          # equal-weight fallback on solver failure

# Sector concentration cap (v32): no single GICS sector > 35% of portfolio
MVO_SECTOR_CAP          = 0.35
# Factor exposure cap (v32): limit beta to Nifty 50 (market beta ≤ 1.15)
MVO_MARKET_BETA_CAP     = 1.15
MVO_SHRINKAGE           = "ledoit_wolf" # covariance estimator

# ── Research Loop Schedule ────────────────────────────────────
# Run: python research_loop.py  (add to cron: every Sunday 6pm)
# Example cron: 0 18 * * 0 cd /path/to/bot && python research_loop.py
RESEARCH_CYCLE_DAY      = 6            # 6 = Sunday
RESEARCH_AUTO_RETRAIN   = True         # retrain models if OOS degrades
RESEARCH_MIN_DIR_ACC    = 0.52         # retrain trigger threshold

# ── Survivorship Bias Guard ───────────────────────────────────
# Run once: python universe_manager.py --init
# Thereafter constituent_history.json tracks additions/removals
PIT_UNIVERSE_ENABLED    = True         # enforce point-in-time universe in backtests

# ═════════════════════════════════════════════════════════════
# v14 Execution & Safety Configuration
# ═════════════════════════════════════════════════════════════

# ── EOD Force-Close ───────────────────────────────────────────
EOD_CLOSE_CNC_ON_LOSS        = False       # True: close CNC positions at EOD if unrealised loss > threshold
EOD_CNC_LOSS_THRESHOLD_PCT   = 3.0         # % unrealised loss to trigger EOD CNC close
EOD_SWEEP_TIME_HOUR          = 15
EOD_SWEEP_TIME_MINUTE        = 20          # 15:20 IST

# ── ML Signal Thresholds (now in config, not hardcoded in ml_model.py) ────
ML_SIGNAL_BUY_THRESHOLD      = 0.008       # +0.8% 5-day expected return → BUY
ML_SIGNAL_SELL_THRESHOLD     = -0.008      # -0.8% 5-day expected return → SELL
ML_MIN_CONFIDENCE            = 0.55        # reject wide-interval predictions
ML_INTERVAL_MAX_WIDTH        = 0.06        # Q90-Q10 > 6% = low confidence

# ── Fill Quality Monitoring ────────────────────────────────────
FILL_QUALITY_ALERT_BPS       = 20.0        # alert if single fill > 20bps slippage
MAX_ACCEPTABLE_SLIPPAGE_BPS  = 30.0        # reject order if estimated impact > 30bps

# v23: Execution latency SLA — P99 order-to-fill time target in milliseconds.
# 500ms is conservative for a VPS → NSE path; tighten to 200ms for co-lo.
# Breaches are logged as warnings and exposed as nifty_edge_execution_latency_sla_breach
# in Prometheus for Grafana alerting.
EXECUTION_LATENCY_SLA_MS    = 500.0

# v23: ADV capacity constraint in Kelly sizer.
# Max fraction of a symbol's 30-day average daily turnover we can represent
# before our own orders start moving the price against us.
# 0.20 = 20% participation (NSE large-cap safe; tighten to 0.10 for mid-caps).
KELLY_MAX_ADV_PARTICIPATION  = 0.20

# v23: Bounded TWAP thread pool size.
# submit_twap() in twap_engine.py uses this pool instead of raw daemon threads.
# 4 concurrent TWAP executions is safe for a single Kite account (broker-side
# order rate limit is ~10 req/sec; 4 TWAP threads at 1 slice/60s is negligible).
TWAP_POOL_MAX_WORKERS        = 4

# ── Thread Safety ─────────────────────────────────────────────
USE_THREAD_SAFE_STATE        = True        # v14: use ThreadSafeDict for arbiter state

# ── v17: Corporate Action Adjustment ────────────────────────
CORP_ACTION_ADJUST        = True
CORP_ACTION_GAP_PCT       = 8.0
CORP_ACTION_CACHE_DIR     = "ca_cache"
CORP_ACTION_LOG_PATH      = "corp_action_log.csv"

# ── v17: Dual-Feed Price Reconciliation ─────────────────────
DUAL_FEED_ENABLED         = True
DUAL_FEED_DIVERGENCE_PCT  = 0.5
DUAL_FEED_STALE_SEC       = 5.0
DUAL_FEED_CIRCUIT_COUNT   = 3
DUAL_FEED_CIRCUIT_WINDOW  = 300

# ── v17: Backtest Statistical Significance ──────────────────
BACKTEST_STATS_ENABLED    = True
BACKTEST_N_TRIALS         = 10
BACKTEST_BOOTSTRAP_N      = 1000
BACKTEST_PERM_N           = 500

# ── v17: Async Fetcher ───────────────────────────────────────
ASYNC_FETCH_ENABLED       = True

# ── v17: P&L Decomposition ──────────────────────────────────
PNL_DECOMP_ENABLED        = True
PNL_DECOMP_NIFTY          = "NIFTY 50"
PNL_DECOMP_FILE           = "pnl_decomp.json"

# ── v17: Data Integrity ──────────────────────────────────────
DATA_VALIDATE_SERIES      = True

# ═════════════════════════════════════════════════════════════
# v17 Final: New Module Configuration
# ═════════════════════════════════════════════════════════════

# ── Almgren-Chriss Pre-Trade Impact Model ─────────────────────
# pretrade_model.py — called from arbiter G12b before every BUY
AC_SLIPPAGE_BUDGET_BPS   = 20.0    # max acceptable market impact (bps)
AC_TEMP_IMPACT_ETA       = 0.142   # η — temporary impact (NSE Krishnamurti 2010)
AC_PERM_IMPACT_GAMMA     = 0.314   # γ — permanent impact (NSE Krishnamurti 2010)
AC_MAX_PARTICIPATION     = 0.20    # max 20% of avg daily volume per trade
AC_TWAP_SLICES           = 5       # number of TWAP execution slices
AC_TWAP_WINDOW_MIN       = 30      # execution window in minutes
AC_RISK_AVERSION         = 1e-6    # κ — A-C risk aversion (higher = more front-loaded)

# ── Concept Drift Detection ────────────────────────────────────
# concept_drift.py — wired into ml_model.predict() + research_loop
DRIFT_PH_DELTA           = 0.005   # Page-Hinkley min detectable shift
DRIFT_PH_LAMBDA          = 50.0    # Page-Hinkley alert threshold (cumsum height)
DRIFT_ADWIN_DELTA        = 0.002   # ADWIN confidence parameter (lower = more sensitive)
DRIFT_MIN_SAMPLES        = 30      # ignore drift before N predictions (warmup)
DRIFT_AUTO_RETRAIN          = True    # v19: auto-retrain when drift detected
DRIFT_MAX_RETRAINS_PER_DAY  = 2       # safety cap: at most 2 auto-retrains per day

# ── Macro Regime Overlay ──────────────────────────────────────
# macro_regime.py — G12 gate in arbiter, scales position size
MACRO_VIX_PANIC_THRESHOLD = 30.0   # India VIX ≥ 30 → PANIC mode (hard-cap at 30%)
MACRO_VIX_WEIGHT          = 0.30   # Factor weight: India VIX
MACRO_FII_WEIGHT          = 0.25   # Factor weight: FII net flows
MACRO_PE_WEIGHT           = 0.20   # Factor weight: Nifty P/E
MACRO_INR_WEIGHT          = 0.15   # Factor weight: INR/USD
MACRO_REPO_WEIGHT         = 0.10   # Factor weight: RBI repo rate
MACRO_CACHE_TTL_SEC       = 3600   # seconds to cache macro overlay (1 hour)
MACRO_MIN_SIZE_MULTIPLIER = 0.30   # minimum position size multiplier in bad macro
# ⚠️  UPDATE THIS AFTER EACH MPC MEETING (6x per year):
RBI_REPO_RATE             = 6.50   # current RBI repo rate (%)
NIFTY_LONGTERM_PE         = 22.0   # historical avg Nifty P/E (normalisation base)

def _validate_api_keys() -> None:
    """Fail fast if critical config is still using placeholder values.
    Called at bot startup so misconfiguration is caught immediately,
    not silently at the first trade attempt.
    """
    placeholders = {"your_api_key_here", "your_secret_here", "your_access_token",
                    "", "YOUR_KEY", "PLACEHOLDER"}
    checks = {
        "KITE_API_KEY":        KITE_API_KEY,
        "KITE_API_SECRET":     KITE_API_SECRET,
        "KITE_ACCESS_TOKEN":   KITE_ACCESS_TOKEN,
        "UPSTOX_API_KEY":      UPSTOX_API_KEY,
        "UPSTOX_API_SECRET":   UPSTOX_API_SECRET,
        "UPSTOX_ACCESS_TOKEN": UPSTOX_ACCESS_TOKEN,
    }
    if PAPER_TRADING:
        return   # paper mode: real keys not required
    bad = [k for k, v in checks.items() if str(v).strip() in placeholders or not str(v).strip()]
    if bad:
        raise RuntimeError(
            f"\n{'='*60}\n"
            f"  CONFIG ERROR: Live trading requires real API credentials.\n"
            f"  Missing/placeholder values: {bad}\n"
            f"  Set via environment variables or config.py\n"
            f"{'='*60}"
        )

# ── v19: Kelly Criterion Position Sizing ─────────────────────
KELLY_FRACTION           = 0.25    # fractional Kelly (quarter Kelly is standard)
MAX_KELLY_PCT            = 0.15    # hard cap: never exceed 15% per position
MIN_KELLY_PCT            = 0.01    # minimum position size (1% of portfolio)
KELLY_CVAR_BUDGET_PCT    = 0.20    # max 20% of portfolio CVaR per position
KELLY_LOOKBACK_DAYS      = 60      # vol estimation window (bars)
KELLY_MULT_BULL          = 0.90    # Kelly multiplier in bull regime
KELLY_MULT_RANGE         = 0.70    # Kelly multiplier in range regime
KELLY_MULT_BEAR          = 0.30    # Kelly multiplier in bear regime (capital preservation)

# ── v19: Cross-Asset Correlation Risk Gate ───────────────────
CORR_GATE_MAX                = 0.65    # block BUY if portfolio avg correlation > 65%
CORR_GATE_WARN               = 0.50    # warn if > 50%
CORR_LOOKBACK_DAYS           = 60      # rolling window for correlation estimate
CORR_MIN_POSITIONS           = 3       # only activate gate with ≥ 3 open positions
SECTOR_MAX_CONCENTRATION_PCT = 35.0    # max sector concentration as % of portfolio

# ── v24: Market Impact Model Calibration ─────────────────────
IMPACT_SPREAD_BPS              = 5.0    # assumed bid-ask spread (NSE liquid mid-cap, bps)
IMPACT_CALIBRATION_WINDOW      = 50     # fills in rolling calibration window
IMPACT_CALIBRATION_MIN_FILLS   = 20     # minimum fills before first recalibration
IMPACT_RECALIBRATE_EVERY       = 10     # recalibrate every N new fills
IMPACT_ETA_FLOOR               = 0.05   # minimum η (safety floor)
IMPACT_ETA_CEILING             = 0.40   # maximum η (sanity cap)
IMPACT_GAMMA_FLOOR             = 0.10   # minimum γ
IMPACT_GAMMA_CEILING           = 0.80   # maximum γ

# ── v32: Capacity Engine (enhanced decay modeling) ─────────────
CAPACITY_ALPHA_BPS             = 50.0   # assumed alpha per trade (bps)
CAPACITY_TURNOVER_DAYS         = 5      # avg holding period (calendar days)
CAPACITY_CONFIDENCE            = 0.90   # Monte Carlo CI width
CAPACITY_MONTE_CARLO_SIMS      = 2000   # raised from 1000 — AR(1) MC needs more runs
CAPACITY_SCAN_INTERVAL         = 500    # run capacity analysis every N scans
CAPACITY_ALPHA_DECAY_EXP       = 0.5    # size decay exponent (power-law)
CAPACITY_TEMPORAL_DECAY_MONTHS = 12.0   # months to 50% alpha (temporal crowding)
CAPACITY_CROWDING_DISCOUNT     = 0.15   # alpha discount fraction for signal crowding
CAPACITY_REGIME_ADV_BULL       = 1.20   # ADV multiplier in bull regime
CAPACITY_REGIME_ADV_BEAR       = 0.65   # ADV multiplier in bear regime (tighter)
CAPACITY_REGIME_ADV_RANGE      = 0.90   # ADV multiplier in range regime
CAPACITY_REPORT_DIR            = "sebi_reports"

# ── v32: Walk-forward validation config ───────────────────────
WF_N_FOLDS                     = 5      # expanding walk-forward folds
WF_OOS_FRAC                    = 0.20   # fraction of data held out per fold

# ── v32: Broker router (dual-broker failover) ─────────────────
BROKER_PRIMARY                 = "kite"
BROKER_SECONDARY               = "upstox"
BROKER_FAILOVER_ENABLED        = True
BROKER_FAILOVER_THRESHOLD      = 3      # consecutive failures before auto-switch
BROKER_HEALTH_INTERVAL_SEC     = 60
BROKER_AUDIT_FILE              = "broker_audit.jsonl"

# ── v32: SEBI reporting ────────────────────────────────────────
SEBI_REPORT_DIR                = "sebi_reports"
SEBI_STT_RATE_EQUITY           = 0.001      # 0.1%  — CNC sell side
SEBI_STT_RATE_INTRADAY         = 0.00025    # 0.025% — MIS sell side only
SEBI_BROKERAGE_PCT             = 0.0003     # 0.03%  — capped at ₹20/order
SEBI_EXCHANGE_TXN_CHG          = 0.0000297  # 0.00297% — NSE cash market (revised)
SEBI_GST_RATE                  = 0.18       # 18% on brokerage + exchange + SEBI fee
SEBI_SEBI_TURNOVER_FEE         = 0.000001   # ₹10/Cr — both sides
SEBI_STAMP_DUTY_CNC            = 0.00015    # 0.015% — CNC buy side only
SEBI_STAMP_DUTY_MIS            = 0.00003    # 0.003% — MIS buy side only
SEBI_CLIENT_NAME               = "NIFTY EDGE"
SEBI_PAN                       = ""    # set your PAN for regulatory reports


# ── v24: Uncertainty-weighted Kelly (Q10-Q90 interval scaling) ─
KELLY_INTERVAL_NORM_WIDTH      = 0.04   # reference interval (4%) → mult = 1.0×
KELLY_UNCERTAINTY_WEIGHT       = 0.60   # weight on interval signal vs raw confidence

# ── v24: Dynamic Risk Constraints ─────────────────────────────
DYNAMIC_RISK_BULL_MULT         = 0.95   # regime risk multiplier: bull market
DYNAMIC_RISK_RANGE_MULT        = 0.80   # regime risk multiplier: range market
DYNAMIC_RISK_BEAR_MULT         = 0.50   # regime risk multiplier: bear market
DYNAMIC_RISK_FLOOR             = 0.15   # minimum combined multiplier (never go below 15%)

# ── v24: Event Log / Replay ───────────────────────────────────
EVENT_LOG_COMPRESS_DAYS        = 7      # gzip logs older than N days

# ── v24: Feature Drift (PSI / KS) ─────────────────────────────
FEATURE_DRIFT_PSI_WARN         = 0.10   # PSI warning threshold
FEATURE_DRIFT_PSI_ALERT        = 0.25   # PSI alert + disable threshold
FEATURE_DRIFT_KS_PVAL          = 0.05   # KS test p-value threshold
FEATURE_DRIFT_MIN_SAMPLES      = 30     # minimum samples before checking
FEATURE_DRIFT_WINDOW           = 100    # rolling window of recent feature vectors

# ── v25 Phase 3A: Liquidity-Aware VWAP Execution ─────────────
VWAP_PARTICIPATION_RATE    = 0.15   # max fraction of expected slice volume per order
VWAP_CURVE_BLEND_WEIGHT    = 0.40   # weight on symbol-specific vs NSE baseline curve
VWAP_CURVE_LOOKBACK_DAYS   = 20     # days of 5-min history for symbol curve estimation
VWAP_MIN_SLICE_PCT         = 0.02   # floor: each slice ≥ 2% of total order qty
VWAP_PRINT_CURVE_ON_REPORT = False  # set True to print volume curves in weekly report

# ── v25 Phase 3B: Cross-Asset Factor Risk Layer ───────────────
FACTOR_RISK_MAX_PORTFOLIO_BETA  = 1.30  # block BUY if portfolio β > 1.30
FACTOR_RISK_WARN_PORTFOLIO_BETA = 1.10  # warn + reduce weight if β > 1.10
FACTOR_RISK_MAX_SECTOR_BETA_PCT = 0.40  # warn if one sector > 40% of portfolio β
FACTOR_RISK_MAX_MACRO_EXPOSURE  = 0.50  # warn if |macro factor exposure| > 0.50
FACTOR_RISK_BETA_LOOKBACK_DAYS  = 60    # days for OLS beta estimation
FACTOR_RISK_CACHE_TTL_SECS      = 300   # beta cache TTL (5 minutes)

# ── v26: Fix patches ──────────────────────────────────────────
CAPACITY_ALPHA_DECAY_EXP        = 0.5    # Fix 3: alpha decay exponent (0=no decay, 1=linear)
VWAP_DERIV_WEIGHT               = 0.40   # Fix 8: weight on intra-window derivative signal
FACTOR_RISK_EMPIRICAL_MIN_DAYS  = 60     # Fix 6: min days for empirical macro regression
FACTOR_RISK_EMPIRICAL_BLEND     = 0.60   # Fix 6: weight on empirical vs prior sensitivity

# ── v27: Full-System Backtester ───────────────────────────────
SYSBT_TRAIN_DAYS               = 60      # walk-forward in-sample window
SYSBT_TEST_DAYS                = 20      # walk-forward OOS window
SYSBT_DEFAULT_WINDOWS          = 6       # number of walk-forward windows
SYSBT_OUTPUT_DIR               = "system_backtest_results"

# ── v27: SEBI Compliance Layer ────────────────────────────────
COMPLIANCE_ENABLED             = True
COMPLIANCE_BAN_LIST_URL        = "https://www1.nseindia.com/content/fo/fo_secban.csv"
COMPLIANCE_BAN_LIST_TTL_HOURS  = 6
COMPLIANCE_MAX_POSITION_INR    = 2_500_000   # ₹25L per-position cap
COMPLIANCE_CIRCUIT_WARN_PCT    = 1.0         # warn if within 1% of circuit limit
COMPLIANCE_CIRCUIT_BLOCK_PCT   = 0.3         # block if within 0.3% of circuit limit
COMPLIANCE_CACHE_FILE          = "compliance_cache.json"

# ── v27: Latency SLA ─────────────────────────────────────────
EXECUTION_LATENCY_SLA_MS       = 500     # P99 order-to-fill SLA in ms

# ── v27: Audit chain ─────────────────────────────────────────
AUDIT_CSV_FILE                 = "trades_audit.csv"
