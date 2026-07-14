"""
analysis_engine.py — v12: Claude-primary / Gemini-fallback AI analysis

v12 upgrade: Claude Sonnet is now the primary AI backend.
  - Richer multi-frame reasoning on NSE market structure
  - Deterministic JSON via structured output
  - Gemini is retained as fallback (GEMINI_FALLBACK_ENABLED in config)

Gemini/Claude NEVER generate prices. They analyse pre-computed real indicators
and provide BUY/SELL/HOLD decisions with reasoning.
"""

import json
import logging
import re
import time
from typing import Optional

import config

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Claude (Anthropic) Primary Backend
# ─────────────────────────────────────────────────────────────

_CLAUDE_SYSTEM = (
    "You are an expert NSE stock market analyst for PAPER TRADING purposes. "
    "You analyse pre-computed technical indicators from REAL Zerodha Kite market data. "
    "You NEVER fabricate prices or data — all numbers are provided to you. "
    "You ALWAYS respond with valid JSON only, exactly matching the requested schema. "
    "Never add markdown, preamble, or extra keys."
)


def _call_claude(prompt: str, retries: int = 3) -> str:
    """Call Claude Sonnet with exponential backoff on rate limits."""
    import urllib.request
    import urllib.error

    api_key = getattr(config, "ANTHROPIC_API_KEY", "")
    model   = getattr(config, "ANTHROPIC_MODEL", "claude-sonnet-4-20250514")

    if not api_key or api_key == "your_anthropic_key_here":
        raise RuntimeError("ANTHROPIC_API_KEY not set")

    headers = {
        "Content-Type":      "application/json",
        "anthropic-version": "2023-06-01",
    }

    payload = json.dumps({
        "model":      model,
        "max_tokens": 512,
        "system":     _CLAUDE_SYSTEM,
        "messages":   [{"role": "user", "content": prompt}],
    }).encode()

    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=payload,
                headers={**headers, "x-api-key": api_key},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read())
            return data["content"][0]["text"]
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            if e.code in (429, 529) or "overloaded" in body.lower():
                wait = (2 ** attempt) * 3
                logger.warning(f"Claude rate limit ({e.code}), waiting {wait}s...")
                time.sleep(wait)
                continue
            raise RuntimeError(f"Claude HTTP {e.code}: {body[:200]}")
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise
    raise RuntimeError("Claude max retries exceeded")


# ─────────────────────────────────────────────────────────────
# Gemini Fallback Backend
# ─────────────────────────────────────────────────────────────

def _get_gemini_model():
    """Lazy-init Gemini model to avoid import errors if not installed."""
    try:
        import google.generativeai as genai
        genai.configure(api_key=config.GEMINI_API_KEY)
        return genai.GenerativeModel(
            model_name=config.GEMINI_MODEL,
            generation_config=genai.types.GenerationConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
            system_instruction=_CLAUDE_SYSTEM,
        )
    except Exception as e:
        logger.warning(f"Gemini init failed: {e}")
        return None


def _call_gemini(prompt: str, retries: int = 3) -> str:
    """Call Gemini with exponential backoff on rate limits."""
    model = _get_gemini_model()
    if model is None:
        raise RuntimeError("Gemini not available")
    for attempt in range(retries):
        try:
            response = model.generate_content(prompt)
            return response.text
        except Exception as e:
            msg = str(e).lower()
            if "429" in msg or "quota" in msg or "resource_exhausted" in msg:
                wait = (2 ** attempt) * 3
                logger.warning(f"Gemini rate limit, waiting {wait}s...")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("Gemini max retries exceeded")


# ─────────────────────────────────────────────────────────────
# Unified AI Call (Claude → Gemini fallback)
# ─────────────────────────────────────────────────────────────

def _call_ai(prompt: str, retries: int = 3) -> tuple[str, str]:
    """
    Try Claude first, fall back to Gemini if configured.
    Returns (response_text, backend_used).
    """
    # Try Claude
    try:
        text = _call_claude(prompt, retries=retries)
        return text, "claude"
    except Exception as e:
        logger.warning(f"Claude failed: {e}")

    # Fallback to Gemini
    if getattr(config, "GEMINI_FALLBACK_ENABLED", True):
        try:
            text = _call_gemini(prompt, retries=retries)
            return text, "gemini"
        except Exception as e:
            logger.warning(f"Gemini fallback also failed: {e}")

    raise RuntimeError("All AI backends exhausted")


def _parse_json(raw: str) -> dict:
    """Robustly extract JSON from Gemini response."""
    raw = raw.strip()
    # Strip markdown fences if present
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    raw = raw.strip()
    # Find outermost JSON object
    start = raw.find("{")
    end   = raw.rfind("}")
    if start != -1 and end != -1:
        return json.loads(raw[start:end+1])
    raise ValueError(f"No JSON object found in: {raw[:200]}")


# ─────────────────────────────────────────────────────────────
# Single-Stock Analysis
# ─────────────────────────────────────────────────────────────

def _build_analysis_prompt(stock_data: dict, prompt_variant: int = 1) -> str:
    """
    Build one of 3 slightly different analysis prompts for consensus voting.
    Each variant frames the question differently to reduce single-prompt bias.
    """
    sym   = stock_data["symbol"]
    ltp   = stock_data["ltp"]
    chg   = stock_data.get("change_pct", 0)
    ind   = stock_data.get("indicators", {})
    held  = stock_data.get("held", False)
    entry = stock_data.get("entry_price")

    recent_candles = stock_data.get("recent_candles", [])
    candle_ctx = ""
    if recent_candles:
        lines = []
        for c in recent_candles[-5:]:
            body   = c["close"] - c["open"]
            shadow = c["high"] - c["low"]
            shape  = "BULL" if body > 0 else "BEAR"
            size   = "big" if abs(body) > shadow * 0.6 else "small" if abs(body) < shadow * 0.2 else "med"
            lines.append(
                f"  {c['date']}: O={c['open']:.0f} H={c['high']:.0f} L={c['low']:.0f} C={c['close']:.0f} "
                f"({shape} {size} body, vol={int(c.get('volume',0)/1000):.0f}K)"
            )
        candle_ctx = "LAST 5 CANDLES (real OHLCV from Kite):\n" + "\n".join(lines)

    ema50       = ind.get("ema50")
    above_ema50 = ind.get("above_ema50")
    adx         = ind.get("adx")
    trend_ctx   = ""
    if ema50:
        direction = "ABOVE (uptrend)" if above_ema50 else "BELOW (downtrend)"
        trend_ctx = f"EMA50: ₹{ema50:.0f} — price is {direction}"
        if adx:
            strength = "STRONG trend" if adx >= 25 else "MODERATE trend" if adx >= 20 else "WEAK/RANGING"
            trend_ctx += f"  |  ADX: {adx:.1f} ({strength})"

    base_data = f"""STOCK: {sym}
LTP: ₹{ltp:.2f}  |  Day change: {chg:+.2f}%
Held: {held}{f"  |  Entry: ₹{entry:.2f}  |  P&L: {((ltp-entry)/entry*100):+.2f}%" if held and entry else ""}

TREND CONTEXT:
{trend_ctx if trend_ctx else "Trend data unavailable"}

TECHNICAL INDICATORS (computed from {ind.get("bars_used", "?")} real trading days):
- RSI(14):       {ind.get("rsi", "N/A")}
- MACD:          {ind.get("macd", "N/A")}  Signal: {ind.get("macd_signal", "N/A")}  Hist: {ind.get("macd_hist", "N/A")}
- Bollinger %B:  {ind.get("pct_b", "N/A")}  (0=lower band, 0.5=mid, 1=upper)
- BB Bands:      ₹{ind.get("bb_lower","N/A")} / ₹{ind.get("bb_mid","N/A")} / ₹{ind.get("bb_upper","N/A")}
- EMA(9/21):     ₹{ind.get("ema_fast","N/A")} / ₹{ind.get("ema_slow","N/A")}  Cross: {ind.get("ema_cross_pct","N/A")}%
- Volume ratio:  {ind.get("vol_ratio","N/A")}x (vs 20-day avg)
- ATR(14):       ₹{ind.get("atr","N/A")}
- Quant model:   {stock_data.get("quant_signal","N/A")} (score: {stock_data.get("quant_score","N/A")})

{candle_ctx}"""

    rules = """⚠️ CRITICAL RULES — you MUST follow these:
1. RSI < 30 alone is NOT a buy signal if price is below EMA50 in a downtrend. This could be a "death spiral."
2. Only call BUY if: RSI oversold AND (price above EMA50 OR MACD histogram turning positive) AND volume supports it.
3. If the last 3+ candles are big BEAR candles with rising volume — that is a crash pattern. Call SKIP or SELL.
4. If ADX > 25 and price is below EMA50 — trend is strong downtrend. Do NOT buy.
5. Only SELL if held=true. Only BUY if not held.
6. SKIP if any signals conflict or confidence < 0.5."""

    schema = """Respond ONLY with this exact JSON (no markdown, no extra text):
{
  "decision": "BUY|SELL|HOLD|SKIP",
  "confidence": 0.0,
  "risk": "LOW|MEDIUM|HIGH",
  "plain_english": "2 clear sentences mentioning the actual ₹ price levels and the key reason",
  "reason": "cite specific indicator values that drove this decision"
}"""

    if prompt_variant == 1:
        # Standard momentum framing
        intro = "Analyse this NSE stock for PAPER TRADING. All prices and indicators are REAL data from Zerodha Kite."
        angle = "Focus on MOMENTUM: is the current price action likely to continue in its current direction?"
    elif prompt_variant == 2:
        # Mean-reversion framing
        intro = "You are a contrarian NSE analyst reviewing this stock for PAPER TRADING. All data is REAL from Zerodha Kite."
        angle = "Focus on MEAN REVERSION: is the stock overextended and due to revert, or is the current trend justified?"
    else:
        # Risk-first framing
        intro = "You are a risk-focused NSE analyst for PAPER TRADING. Your primary goal is capital preservation. All data is REAL from Zerodha Kite."
        angle = "Focus on RISK: what is the worst-case scenario here, and does the reward justify the risk?"

    return f"{intro}\n\n{base_data}\n\n{angle}\n\n{rules}\n\n{schema}"


def analyse_stock(stock_data: dict) -> dict:
    """
    Analyse one stock using 3-prompt Gemini consensus (majority vote).

    Runs 3 prompts with different analytical framings:
      1. Momentum perspective
      2. Mean-reversion perspective
      3. Risk-first perspective

    Decision is the majority vote (2/3 or 3/3 agreement).
    Confidence is the average of the agreeing prompts.
    If all 3 disagree, returns SKIP.

    Returns a dict with: decision, confidence, risk, plain_english, reason, consensus_votes
    """
    sym = stock_data["symbol"]

    votes     = []
    responses = []

    for variant in (1, 2, 3):
        prompt = _build_analysis_prompt(stock_data, prompt_variant=variant)
        try:
            raw, backend = _call_ai(prompt)
            logger.debug(f"AI backend used: {backend} (variant {variant})")
            result = _parse_json(raw)
            result["confidence"] = max(0.0, min(1.0, float(result.get("confidence", 0.5))))
            result["decision"]   = result.get("decision", "SKIP").upper()
            if result["decision"] not in ("BUY", "SELL", "HOLD", "SKIP"):
                result["decision"] = "SKIP"
            votes.append(result["decision"])
            responses.append(result)
            logger.debug(f"Consensus v{variant} {sym}: {result['decision']} ({result['confidence']:.0%})")
        except Exception as e:
            logger.warning(f"Consensus prompt {variant} failed for {sym}: {e}")
            votes.append("SKIP")
            responses.append({
                "decision": "SKIP", "confidence": 0.0, "risk": "HIGH",
                "plain_english": f"Prompt {variant} failed: {e}", "reason": str(e),
            })

    # ── Majority vote ─────────────────────────────────────────
    from collections import Counter
    vote_counts = Counter(votes)
    majority_decision, majority_count = vote_counts.most_common(1)[0]

    if majority_count == 1:
        # All 3 disagree — no consensus
        logger.info(f"Consensus {sym}: No majority ({votes}) → SKIP")
        return {
            "decision":       "SKIP",
            "confidence":     0.0,
            "risk":           "HIGH",
            "plain_english":  f"No AI consensus ({', '.join(votes)}) — skipping to avoid conflicting signals.",
            "reason":         f"Prompt votes: {votes}. No 2/3 majority reached.",
            "consensus_votes": votes,
        }

    # Gather responses that voted for the majority decision
    agreeing = [r for r in responses if r["decision"] == majority_decision]
    avg_conf = sum(r["confidence"] for r in agreeing) / len(agreeing)

    # Use the highest-confidence agreeing response for plain_english + reason
    best = max(agreeing, key=lambda r: r["confidence"])
    risk_votes = [r.get("risk", "MEDIUM") for r in agreeing]
    # Conservative: use worst risk among agreeing analysts
    risk_order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
    final_risk = max(risk_votes, key=lambda r: risk_order.get(r, 1))

    logger.info(
        f"Consensus {sym}: {majority_decision} ({majority_count}/3 agree, "
        f"avg conf={avg_conf:.0%}, risk={final_risk}) | votes={votes}"
    )

    return {
        "decision":       majority_decision,
        "confidence":     round(avg_conf, 3),
        "risk":           final_risk,
        "plain_english":  best.get("plain_english", ""),
        "reason":         best.get("reason", "") + f" [Consensus {majority_count}/3: {votes}]",
        "consensus_votes": votes,
    }


# ─────────────────────────────────────────────────────────────
# Portfolio-Level Commentary
# ─────────────────────────────────────────────────────────────

def portfolio_commentary(
    stocks: list[dict],
    cash: float,
    positions: dict,
    total_pnl: float,
) -> dict:
    """
    High-level AI commentary on the whole portfolio.
    Returns: { market_commentary, top_opportunity, biggest_risk, portfolio_health }
    """
    stock_summary = [
        {
            "symbol":  s["symbol"],
            "ltp":     s["ltp"],
            "change":  s.get("change_pct"),
            "rsi":     s.get("indicators", {}).get("rsi"),
            "macd":    s.get("indicators", {}).get("macd"),
            "pct_b":   s.get("indicators", {}).get("pct_b"),
            "signal":  s.get("quant_signal"),
            "score":   s.get("quant_score"),
            "held":    s.get("held", False),
        }
        for s in stocks if s.get("ltp")
    ]

    prompt = f"""You are analysing a paper trading portfolio of NSE stocks. All data is REAL from Zerodha Kite.

PORTFOLIO:
- Cash available: ₹{cash:,.0f}
- Open positions: {len(positions)}
- Total unrealised P&L: ₹{total_pnl:+,.0f}

WATCHLIST DATA (real prices + indicators):
{json.dumps(stock_summary, indent=2)}

Provide a brief but insightful market commentary. Identify the single best opportunity and the biggest risk.

Respond with this exact JSON:
{{
  "market_commentary": "2-3 sentences on overall market sentiment from the data",
  "top_opportunity": "SYMBOL or null",
  "top_opportunity_reason": "one sentence",
  "biggest_risk": "one sentence about the most dangerous signal",
  "portfolio_health": "one sentence on portfolio status"
}}"""

    try:
        raw, backend = _call_ai(prompt, retries=2)
        logger.debug(f"Portfolio commentary via {backend}")
        return _parse_json(raw)
    except Exception as e:
        logger.error(f"Portfolio commentary failed: {e}")
        return {
            "market_commentary":    "Analysis unavailable",
            "top_opportunity":      None,
            "top_opportunity_reason": "",
            "biggest_risk":         "Unknown",
            "portfolio_health":     "Unknown",
        }
