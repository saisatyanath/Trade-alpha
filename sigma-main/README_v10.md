# NIFTY EDGE AI — v10

## What's New

### 1. Architecture: 3-Process + Single Arbiter Gate
- **P1**: WebSocket tick streaming (`ticker_engine.py`)
- **P2**: Analysis / HMM regime (`analysis_engine.py`, `hmm_regime.py`)
- **P3**: Execution — routed exclusively through the **Arbiter** (`arbiter.py`)

The Arbiter enforces a single, unambiguous decision gate. **No module may call `portfolio.buy()` or `portfolio.sell()` directly** — all execution flows through `arbiter.execute()`.

**Gate order** (first failing gate = SKIP):
| Gate | Rule |
|------|------|
| G1 | Kill switch active |
| G2 | Market hours: 09:15–09:30 no entry; after 15:15 no entry |
| G3 | WS idle > 2s → REST fallback, no new BUY |
| G4 | Candle not yet closed |
| G5 | Quant ≠ AI direction |
| G6 | Regime = BEAR + action = BUY |
| G7 | AI confidence < MIN_CONFIDENCE |
| G8 | 3 losses → 60-min cooldown |
| G9 | Tick filter: move must be 2–3% for new BUY |
| G10 | VaR breach |
| G11 | Sector cap |

**Strict Pydantic schemas** (`TickData`, `AnalysisResult`, `ArbiterDecision`) enforce data contracts between processes.

### 2. Execution & Safety
- **Single `execute()`** — arbiter.py is the only execution entry point
- **30s reconcile** — every 30s compares bot state vs Zerodha holdings; mismatch → liquidate + lock
- **WS idle guard** — if WebSocket tick age > 2s, falls back to REST; no new BUY on stale data

### 3. Intelligence
- **HMM = sole regime source** — EMA/ADX fallback only if hmmlearn not installed
- **StochRSI** — momentum oscillator more sensitive than RSI (in `advanced_indicators.py`)
- **OBV Divergence** — volume trend vs price trend detector
- **Candle Patterns** — hammer, shooting star, engulfing, morning/evening star, doji
- **AI 3-vote** — unchanged from v9 (Gemini consensus)

### 4. Risk
- **50% exit at +3%** — `register_partial_exit()` wired after every BUY fill
- **Trailing SL** — 1.5% trailing stop, ratchets up with price
- **3 losses → 60-min cooldown** — `_LossTracker` tracks session losses
- **Tick filter** — only enter new BUY if today's move is 2–3%

### 5. Fixes
- **ADX fix** — `compute_adx_fixed()` uses Wilder's RMA; v9 zeroed DM vectors after smoothing (wrong)
- **Candle timer fix** — `is_candle_closed_v10()` uses correct modulo; v9 30min check had `or` instead of `%`
- **Partial sell** — `_partial_sell()` reduces position by exact qty, preserves remainder

## Files Added / Modified
| File | Status | Description |
|------|--------|-------------|
| `arbiter.py` | **NEW** | Single decision gate, Pydantic schemas, partial exit, trailing stop, loss cooldown |
| `advanced_indicators.py` | **NEW** | StochRSI, OBV divergence, candle patterns, fixed ADX, fixed candle timer |
| `config.py` | Updated | v10 config block appended |
| `data_engine.py` | Updated | Uses fixed ADX; enrich_indicators() called from compute_all_indicators() |
| `main.py` | Updated | Trade signals section replaced by Arbiter gate; partial exits and trailing stops checked each cycle |
| `requirements.txt` | Updated | Added pydantic>=2.0.0 |
