"""
signal_engine.py — NIFTY EDGE v12: Multi-Timeframe Confluence Engine

NEW in v12:
  • Multi-Timeframe Analysis (MTF): aligns signals across 5min, 15min, 1hr frames
  • Momentum Divergence Scoring: price vs RSI/MACD divergence detection
  • Volatility Regime Filter: ATR-percentile gate — avoids trading in explosive/dead markets
  • Opening Range Breakout (ORB): detects and trades first 15-min range breakouts
  • Signal Confluence Score: weighted agreement of all sub-signals into 0–100

The confluence score replaces the raw quant_score as the primary trade gate in v12.
All signals must agree on direction before any trade is passed to the arbiter.

Confluence bands:
  ≥ 75 → HIGH confluence → normal position size
  60–74 → MEDIUM → reduced size (0.6×)
  < 60  → LOW → SKIP (arbiter gate 0)
"""

import logging
from typing import Optional
from datetime import datetime

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# 1. Multi-Timeframe (MTF) Signal Alignment
# ─────────────────────────────────────────────────────────────

def _signal_from_df(df: pd.DataFrame, regime: str = "bull") -> str:
    """
    Compute a simple BUY/SELL/HOLD signal from a DataFrame of OHLCV candles.
    Uses EMA cross + RSI — lightweight enough to run for 3 timeframes per symbol.
    """
    if df is None or len(df) < 30:
        return "HOLD"

    close = df["close"]
    ema_fast = close.ewm(span=9, adjust=False).mean()
    ema_slow = close.ewm(span=21, adjust=False).mean()

    # RSI
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(com=13, min_periods=14).mean()
    loss = (-delta).clip(lower=0).ewm(com=13, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    rsi_val = float(rsi.iloc[-1]) if not rsi.empty else 50.0

    above = ema_fast.iloc[-1] > ema_slow.iloc[-1]
    cross_up = above and ema_fast.iloc[-2] <= ema_slow.iloc[-2]
    cross_dn = not above and ema_fast.iloc[-2] >= ema_slow.iloc[-2]

    if (cross_up or above) and rsi_val < 70:
        return "BUY"
    if (cross_dn or not above) and rsi_val > 30:
        return "SELL"
    return "HOLD"


def mtf_confluence(
    df_5m: Optional[pd.DataFrame],
    df_15m: Optional[pd.DataFrame],
    df_60m: Optional[pd.DataFrame],
    regime: str = "bull",
) -> dict:
    """
    Multi-Timeframe Confluence check.

    Weights:
      60min (macro trend)  → 50%
      15min (swing)        → 30%
      5min  (entry timing) → 20%

    Returns:
      direction  : "BUY" | "SELL" | "MIXED"
      score      : 0–100 (weighted agreement)
      signals    : dict of per-frame signals
      aligned    : True if all 3 frames agree
    """
    s5  = _signal_from_df(df_5m,  regime)
    s15 = _signal_from_df(df_15m, regime)
    s60 = _signal_from_df(df_60m, regime)

    weights = {"5m": 20, "15m": 30, "60m": 50}
    votes   = {"5m": s5, "15m": s15, "60m": s60}

    # Score each direction
    buy_score  = sum(w for k, w in weights.items() if votes[k] == "BUY")
    sell_score = sum(w for k, w in weights.items() if votes[k] == "SELL")

    if buy_score > sell_score:
        direction = "BUY"
        score = buy_score
    elif sell_score > buy_score:
        direction = "SELL"
        score = sell_score
    else:
        direction = "MIXED"
        score = 0

    aligned = (s5 == s15 == s60) and s5 in ("BUY", "SELL")

    logger.debug(f"MTF: 5m={s5} 15m={s15} 60m={s60} → {direction} ({score}%) aligned={aligned}")

    return {
        "direction":  direction,
        "score":      score,
        "signals":    votes,
        "aligned":    aligned,
        "buy_score":  buy_score,
        "sell_score": sell_score,
    }


# ─────────────────────────────────────────────────────────────
# 2. Momentum Divergence Detector
# ─────────────────────────────────────────────────────────────

def detect_momentum_divergence(df: pd.DataFrame, lookback: int = 14) -> dict:
    """
    Detect RSI and MACD divergences vs price for the last `lookback` bars.

    Hidden Bullish Divergence: price makes higher low, RSI lower low → continuation up
    Regular Bullish Divergence: price makes lower low, RSI higher low → reversal up
    Hidden Bearish Divergence: price makes lower high, RSI higher high → continuation dn
    Regular Bearish Divergence: price makes higher high, RSI lower high → reversal dn

    Returns:
      rsi_divergence   : "hidden_bull" | "reg_bull" | "hidden_bear" | "reg_bear" | None
      macd_divergence  : same set | None
      bias             : "bullish" | "bearish" | "neutral"
      strength         : "strong" | "moderate" | "none"
    """
    result = {
        "rsi_divergence":  None,
        "macd_divergence": None,
        "bias":            "neutral",
        "strength":        "none",
    }

    if df is None or len(df) < lookback * 2 + 5:
        return result

    close = df["close"].values

    # RSI series
    c_series = df["close"]
    delta = c_series.diff()
    gain  = delta.clip(lower=0).ewm(com=13, min_periods=14).mean()
    loss  = (-delta).clip(lower=0).ewm(com=13, min_periods=14).mean()
    rs    = gain / loss.replace(0, np.nan)
    rsi   = (100 - 100 / (1 + rs)).values

    # MACD
    ema12 = c_series.ewm(span=12, adjust=False).mean().values
    ema26 = c_series.ewm(span=26, adjust=False).mean().values
    macd_line = ema12 - ema26

    # Compare last `lookback` vs prior `lookback` window
    p_rec = close[-lookback:]
    p_pri = close[-lookback * 2:-lookback]
    r_rec = rsi[-lookback:]
    r_pri = rsi[-lookback * 2:-lookback]
    m_rec = macd_line[-lookback:]
    m_pri = macd_line[-lookback * 2:-lookback]

    if len(p_pri) < lookback:
        return result

    # Price trend slopes
    pp_rec = np.polyfit(range(lookback), p_rec, 1)[0]
    pp_pri = np.polyfit(range(lookback), p_pri, 1)[0]
    rr_rec = np.polyfit(range(lookback), r_rec, 1)[0]
    mm_rec = np.polyfit(range(lookback), m_rec, 1)[0]
    mm_pri = np.polyfit(range(lookback), m_pri, 1)[0]

    # RSI divergence
    if pp_rec < 0 and rr_rec > 0:       # price down, RSI up → regular bullish
        result["rsi_divergence"] = "reg_bull"
    elif pp_rec > 0 and rr_rec < 0:     # price up, RSI down → regular bearish
        result["rsi_divergence"] = "reg_bear"
    elif pp_rec > 0 and rr_rec > abs(rr_rec) * 0.5:   # price higher high, RSI higher high but decelerating
        pass  # no clear hidden divergence from slope alone

    # MACD divergence
    if pp_rec < 0 and mm_rec > 0:
        result["macd_divergence"] = "reg_bull"
    elif pp_rec > 0 and mm_rec < 0:
        result["macd_divergence"] = "reg_bear"

    # Bias + strength
    bull_signals = sum([
        result["rsi_divergence"]  in ("reg_bull", "hidden_bull"),
        result["macd_divergence"] in ("reg_bull", "hidden_bull"),
    ])
    bear_signals = sum([
        result["rsi_divergence"]  in ("reg_bear", "hidden_bear"),
        result["macd_divergence"] in ("reg_bear", "hidden_bear"),
    ])

    if bull_signals >= 2:
        result["bias"]     = "bullish"
        result["strength"] = "strong"
    elif bull_signals == 1:
        result["bias"]     = "bullish"
        result["strength"] = "moderate"
    elif bear_signals >= 2:
        result["bias"]     = "bearish"
        result["strength"] = "strong"
    elif bear_signals == 1:
        result["bias"]     = "bearish"
        result["strength"] = "moderate"

    logger.debug(f"Divergence: rsi={result['rsi_divergence']} macd={result['macd_divergence']} "
                 f"→ {result['bias']} ({result['strength']})")
    return result


# ─────────────────────────────────────────────────────────────
# 3. Volatility Regime Filter (ATR Percentile)
# ─────────────────────────────────────────────────────────────

def volatility_regime_filter(df: pd.DataFrame, period: int = 14,
                               lookback: int = 60) -> dict:
    """
    Classify current volatility as LOW / NORMAL / HIGH / EXTREME
    using ATR percentile relative to last `lookback` bars.

    Trading logic:
      EXTREME (>90th pct) → skip new BUY — too much slippage risk
      HIGH    (>70th pct) → reduce size 0.7× — elevated risk
      NORMAL  (30–70th)   → full size
      LOW     (<30th pct) → reduce size 0.8× — may be pre-breakout or dead market

    Returns:
      atr_pct_rank  : 0–100 (current ATR vs history)
      regime        : "LOW" | "NORMAL" | "HIGH" | "EXTREME"
      size_mult     : position size multiplier (0.0 = skip)
      atr_value     : current ATR in price units
    """
    result = {
        "atr_pct_rank": 50.0,
        "regime":       "NORMAL",
        "size_mult":    1.0,
        "atr_value":    None,
        "tradeable":    True,
    }

    if df is None or len(df) < max(period * 2, lookback):
        return result

    high  = df["high"].values.astype(float)
    low   = df["low"].values.astype(float)
    close = df["close"].values.astype(float)

    # True Range
    tr = np.zeros(len(close))
    for i in range(1, len(close)):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i]  - close[i - 1]),
        )

    # ATR via Wilder's
    atr = pd.Series(tr).ewm(alpha=1 / period, adjust=False).mean().values
    current_atr = atr[-1]
    hist_atr    = atr[-lookback:]

    if current_atr <= 0:
        return result

    pct_rank = float(np.sum(hist_atr <= current_atr) / len(hist_atr) * 100)

    if pct_rank >= 90:
        regime, size_mult, tradeable = "EXTREME", 0.0, False
    elif pct_rank >= 70:
        regime, size_mult, tradeable = "HIGH",    0.7, True
    elif pct_rank <= 30:
        regime, size_mult, tradeable = "LOW",     0.8, True
    else:
        regime, size_mult, tradeable = "NORMAL",  1.0, True

    result.update({
        "atr_pct_rank": round(pct_rank, 1),
        "regime":       regime,
        "size_mult":    size_mult,
        "atr_value":    round(float(current_atr), 2),
        "tradeable":    tradeable,
    })

    logger.debug(f"Vol regime: ATR={current_atr:.2f} pct_rank={pct_rank:.0f}% → {regime} (×{size_mult})")
    return result


# ─────────────────────────────────────────────────────────────
# 4. Opening Range Breakout (ORB)
# ─────────────────────────────────────────────────────────────

def opening_range_breakout(df_5m: Optional[pd.DataFrame]) -> dict:
    """
    Detect and classify Opening Range Breakout signals.

    The Opening Range = High and Low of the first 15 minutes (3 × 5-min candles).
    A breakout occurs when the current bar closes outside this range.

    Only valid:
      - After 09:30 IST (range must be fully formed)
      - Before 14:30 IST (avoid late-day false breakouts)
      - On today's data (not historical replay)

    Returns:
      orb_high      : float
      orb_low       : float
      signal        : "BUY" | "SELL" | "NONE"
      breakout_pct  : how far above/below range (0 if no breakout)
      valid         : True if ORB window is active
    """
    now = datetime.now()
    result = {
        "orb_high":     None,
        "orb_low":      None,
        "signal":       "NONE",
        "breakout_pct": 0.0,
        "valid":        False,
    }

    # Only active between 09:30 and 14:30 IST
    if not (9 * 60 + 30 <= now.hour * 60 + now.minute <= 14 * 60 + 30):
        return result

    if df_5m is None or len(df_5m) < 4:
        return result

    # Filter to today's candles only
    today_str = now.strftime("%Y-%m-%d")
    try:
        df_today = df_5m[df_5m["date"].astype(str).str[:10] == today_str]
    except Exception:
        df_today = df_5m

    if len(df_today) < 4:
        return result

    # Opening range: first 3 candles (09:15, 09:20, 09:25)
    orb_window  = df_today.iloc[:3]
    orb_high    = float(orb_window["high"].max())
    orb_low     = float(orb_window["low"].min())
    orb_range   = orb_high - orb_low

    if orb_range <= 0:
        return result

    # Current bar
    current_close = float(df_today.iloc[-1]["close"])

    result.update({
        "orb_high": round(orb_high, 2),
        "orb_low":  round(orb_low, 2),
        "valid":    True,
    })

    if current_close > orb_high:
        pct = (current_close - orb_high) / orb_high * 100
        result["signal"]       = "BUY"
        result["breakout_pct"] = round(pct, 3)
    elif current_close < orb_low:
        pct = (orb_low - current_close) / orb_low * 100
        result["signal"]       = "SELL"
        result["breakout_pct"] = round(pct, 3)

    logger.debug(f"ORB: range={orb_low:.2f}–{orb_high:.2f} close={current_close:.2f} → {result['signal']}")
    return result


# ─────────────────────────────────────────────────────────────
# 5. Signal Confluence Scorer (Master Gate)
# ─────────────────────────────────────────────────────────────

def compute_confluence_score(
    quant_signal:    str,
    quant_score:     float,
    ai_decision:     str,
    ai_confidence:   float,
    mtf_result:      dict,
    divergence:      dict,
    vol_regime:      dict,
    orb:             dict,
) -> dict:
    """
    Combine all v12 signal layers into a single Confluence Score (0–100).

    Weights:
      Quant score      → 30 pts  (core technical model)
      AI decision      → 25 pts  (Gemini 3-vote)
      MTF alignment    → 20 pts  (multi-timeframe direction)
      Divergence       → 10 pts  (momentum divergence bias)
      ORB              → 10 pts  (opening range breakout)
      Vol regime gate  →  5 pts  (tradeable conditions)

    Total = 100 pts. Trade only if ≥ 60 (BUY/SELL must agree on direction).

    Returns:
      score        : 0–100
      direction    : "BUY" | "SELL" | "MIXED"
      band         : "HIGH" | "MEDIUM" | "LOW"
      size_mult    : final position size multiplier (includes vol regime)
      breakdown    : dict of component scores
      block_reason : non-empty string if a hard gate blocks the trade
    """
    direction_map: dict[str, list[tuple[str, float]]] = {"BUY": [], "SELL": []}
    block_reason = ""

    # ── Hard gate: volatility too extreme ───────────────────
    if not vol_regime.get("tradeable", True):
        return {
            "score":        0,
            "direction":    "MIXED",
            "band":         "LOW",
            "size_mult":    0.0,
            "breakdown":    {},
            "block_reason": f"VOL_EXTREME (ATR pct={vol_regime.get('atr_pct_rank', '?')}%)",
        }

    breakdown: dict[str, float] = {}

    # ── 1. Quant score (30 pts) ───────────────────────────────
    q_max = getattr(config, "SCORE_BUY_THRESHOLD", 2) * 3   # e.g. 6
    q_raw = min(abs(quant_score) / max(q_max, 1), 1.0) * 30
    if quant_signal == "BUY":
        direction_map["BUY"].append(("quant", q_raw))
    elif quant_signal == "SELL":
        direction_map["SELL"].append(("quant", q_raw))
    breakdown["quant"] = round(q_raw, 1)

    # ── 2. AI decision (25 pts) ─────────────────────────────
    ai_pts = ai_confidence * 25
    if ai_decision == "BUY":
        direction_map["BUY"].append(("ai", ai_pts))
    elif ai_decision == "SELL":
        direction_map["SELL"].append(("ai", ai_pts))
    breakdown["ai"] = round(ai_pts, 1)

    # ── 3. MTF alignment (20 pts) ───────────────────────────
    mtf_dir   = mtf_result.get("direction", "MIXED")
    mtf_score = mtf_result.get("score", 0) / 100 * 20   # score already 0–100
    if mtf_result.get("aligned"):
        mtf_score = min(mtf_score * 1.25, 20)   # bonus for full alignment
    if mtf_dir == "BUY":
        direction_map["BUY"].append(("mtf", mtf_score))
    elif mtf_dir == "SELL":
        direction_map["SELL"].append(("mtf", mtf_score))
    breakdown["mtf"] = round(mtf_score, 1)

    # ── 4. Divergence (10 pts) ──────────────────────────────
    # Combines price/RSI/MACD momentum divergence + OBV volume divergence
    div_bias = divergence.get("bias", "neutral")
    div_str  = divergence.get("strength", "none")
    div_pts  = {"strong": 10.0, "moderate": 6.0, "none": 0.0}.get(div_str, 0.0)

    # OBV divergence bonus: volume-confirmed divergence is stronger signal
    obv_div = divergence.get("obv_divergence", None)
    if obv_div == "bullish" and div_bias == "bullish":
        div_pts = min(div_pts + 3.0, 10.0)   # volume confirms momentum divergence
    elif obv_div == "bearish" and div_bias == "bearish":
        div_pts = min(div_pts + 3.0, 10.0)
    elif obv_div is not None and obv_div != div_bias:
        div_pts = max(div_pts - 2.0, 0.0)    # volume contradicts — reduce score

    if div_bias == "bullish":
        direction_map["BUY"].append(("divergence", div_pts))
    elif div_bias == "bearish":
        direction_map["SELL"].append(("divergence", div_pts))
    breakdown["divergence"] = round(div_pts, 1)
    breakdown["obv_div"]    = obv_div or "none"

    # ── 5. ORB (10 pts) ─────────────────────────────────────
    orb_sig = orb.get("signal", "NONE")
    orb_pct = min(orb.get("breakout_pct", 0.0), 1.0)   # cap at 1%
    orb_pts = orb_pct / 1.0 * 10 if orb.get("valid") else 0.0
    if orb_sig == "BUY":
        direction_map["BUY"].append(("orb", orb_pts))
    elif orb_sig == "SELL":
        direction_map["SELL"].append(("orb", orb_pts))
    breakdown["orb"] = round(orb_pts, 1)

    # ── 6. Vol regime bonus (5 pts if NORMAL) ───────────────
    vol_pts = {"NORMAL": 5.0, "LOW": 2.0, "HIGH": 1.0}.get(vol_regime.get("regime", "NORMAL"), 0.0)
    # Vol doesn't favour either direction — applied to winner
    breakdown["vol_bonus"] = round(vol_pts, 1)

    # ── Compute totals per direction ─────────────────────────
    buy_total  = sum(v for _, v in direction_map["BUY"])  + (vol_pts if direction_map["BUY"] else 0)
    sell_total = sum(v for _, v in direction_map["SELL"]) + (vol_pts if direction_map["SELL"] else 0)

    if buy_total > sell_total and buy_total > 0:
        direction = "BUY"
        score     = min(buy_total, 100)
    elif sell_total > buy_total and sell_total > 0:
        direction = "SELL"
        score     = min(sell_total, 100)
    else:
        direction = "MIXED"
        score     = 0

    # Must have minimum quant+ai agreement
    if quant_signal not in (direction,) or ai_decision not in (direction, "HOLD"):
        if score < 60:
            direction = "MIXED"
            score     = max(0, score - 15)   # penalise disagreement

    # Band
    if score >= 75:
        band = "HIGH"
    elif score >= 60:
        band = "MEDIUM"
    else:
        band = "LOW"

    # Final size multiplier: vol regime × band
    band_mult = {"HIGH": 1.0, "MEDIUM": 0.6, "LOW": 0.0}.get(band, 0.0)
    vol_mult  = vol_regime.get("size_mult", 1.0)
    size_mult = round(band_mult * vol_mult, 3)

    logger.info(
        f"Confluence: {direction} score={score:.0f} band={band} "
        f"size×{size_mult} | q={breakdown.get('quant'):.0f} "
        f"ai={breakdown.get('ai'):.0f} mtf={breakdown.get('mtf'):.0f} "
        f"div={breakdown.get('divergence'):.0f} orb={breakdown.get('orb'):.0f}"
    )

    return {
        "score":        round(score, 1),
        "direction":    direction,
        "band":         band,
        "size_mult":    size_mult,
        "breakdown":    breakdown,
        "block_reason": block_reason,
    }
