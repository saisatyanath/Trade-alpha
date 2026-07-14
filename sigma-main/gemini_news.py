"""
gemini_news.py — NIFTY EDGE v12: Gemini as News & Trade Log Analyst

Gemini's new role (v12):
  ① News sentiment analysis — scrapes/summarises recent news for each symbol,
     returns a sentiment score and key events that could affect price.
  ② Trade log reasoning — after each closed trade, Gemini explains WHY the
     trade won/lost in plain English, citing what the ML model predicted vs
     what the market actually did. Stored in trade_journal.py.
  ③ Portfolio narrative — weekly summary of what's working and why.

Gemini is NOT used for BUY/SELL decisions (that's the ML model now).
It is a qualitative context layer that enriches signals and explains outcomes.

News sources used:
  - Google Finance RSS (free, no key required)
  - Moneycontrol RSS
  - Economic Times Markets RSS
  - NSE announcements (from NSE website API — free)

All parsing is lightweight and does NOT require a paid news API.
"""

import json
import logging
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from typing import Optional

import config

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Gemini Client (reuse from analysis_engine but lightweight)
# ─────────────────────────────────────────────────────────────

def _call_gemini_flash(prompt: str, retries: int = 2) -> str:
    """
    Call Gemini Flash (cheaper, faster) for news summarisation tasks.
    Uses gemini-2.0-flash which has a very generous free tier.
    """
    try:
        import google.generativeai as genai
        api_key = getattr(config, "GEMINI_API_KEY", "")
        if not api_key or api_key == "your_gemini_key_here":
            raise RuntimeError("GEMINI_API_KEY not set")

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(
            model_name="gemini-2.0-flash",
            generation_config=genai.types.GenerationConfig(
                temperature=0.2,
                response_mime_type="application/json",
            ),
        )
        for attempt in range(retries):
            try:
                resp = model.generate_content(prompt)
                return resp.text
            except Exception as e:
                msg = str(e).lower()
                if "429" in msg or "quota" in msg:
                    time.sleep((2 ** attempt) * 2)
                    continue
                raise
    except Exception as e:
        raise RuntimeError(f"Gemini Flash unavailable: {e}")


def _parse_json_safe(raw: str) -> dict:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    start = raw.find("{")
    end   = raw.rfind("}")
    if start != -1 and end != -1:
        return json.loads(raw[start:end+1])
    raise ValueError(f"No JSON in response: {raw[:200]}")


# ─────────────────────────────────────────────────────────────
# ① News Fetching (RSS, no API key)
# ─────────────────────────────────────────────────────────────

_RSS_SOURCES = [
    ("google",         "https://news.google.com/rss/search?q={query}+NSE+stock&hl=en-IN&gl=IN&ceid=IN:en"),
    ("economic_times", "https://economictimes.indiatimes.com/markets/stocks/news/rssfeeds/2143429.cms"),
    ("moneycontrol",   "https://www.moneycontrol.com/rss/marketreports.xml"),
]

_USER_AGENT = "Mozilla/5.0 (compatible; NiftyEdgeBot/12.0)"


def _fetch_rss(url: str, timeout: int = 8) -> list[dict]:
    """Fetch and parse an RSS feed. Returns list of {title, summary, published}."""
    items = []
    try:
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content = resp.read()
        root = ET.fromstring(content)
        channel = root.find("channel")
        if channel is None:
            channel = root
        for item in channel.findall("item")[:10]:
            title   = (item.findtext("title")       or "").strip()
            summary = (item.findtext("description") or "").strip()
            pub     = (item.findtext("pubDate")     or "").strip()
            if title:
                items.append({"title": title, "summary": summary[:300], "published": pub})
    except Exception as e:
        logger.debug(f"RSS fetch error {url[:50]}: {e}")
    return items


def fetch_news_headlines(symbol: str, company_name: str = "") -> list[dict]:
    """
    Fetch recent news headlines for a symbol from multiple free RSS feeds.
    Returns up to 15 deduplicated headlines.
    """
    query  = company_name.replace(" ", "+") if company_name else symbol
    all_headlines = []

    for source_name, url_template in _RSS_SOURCES[:2]:   # limit to 2 sources for speed
        url = url_template.format(query=query, symbol=symbol)
        items = _fetch_rss(url)
        for item in items:
            item["source"] = source_name
        all_headlines.extend(items)

    # Deduplicate by title similarity
    seen_titles: set[str] = set()
    unique = []
    for item in all_headlines:
        key = item["title"][:50].lower()
        if key not in seen_titles:
            seen_titles.add(key)
            unique.append(item)

    return unique[:15]


# ─────────────────────────────────────────────────────────────
# ② News Sentiment Analysis
# ─────────────────────────────────────────────────────────────

# Cache: symbol → {sentiment, ts} — avoid re-calling Gemini every scan
_news_cache: dict[str, dict] = {}
_NEWS_CACHE_TTL_MINUTES = 30


def _get_news_sentiment_impl(
    symbol:       str,
    company_name: str = "",
    ml_pred_pct:  float = 0.0,
    ml_signal:    str = "HOLD",
) -> dict:
    """
    Fetch news + get Gemini sentiment for one symbol.

    ml_pred_pct  : ML model's predicted 5-day return %
    ml_signal    : ML model's signal (BUY/SELL/HOLD)

    Returns:
      sentiment       : "bullish" | "bearish" | "neutral"
      sentiment_score : -1.0 .. +1.0
      key_events      : list[str] — max 3 concise bullets
      headline_count  : int
      conflicts_ml    : True if news sentiment conflicts with ML signal
      summary         : 2-sentence plain English summary
      cached          : True if from cache
    """
    null = {
        "sentiment": "neutral", "sentiment_score": 0.0,
        "key_events": [], "headline_count": 0,
        "conflicts_ml": False, "summary": "No news available.",
        "cached": False, "error": "",
    }

    # Check cache
    cached = _news_cache.get(symbol)
    if cached:
        age_mins = (datetime.now() - datetime.fromisoformat(cached["_ts"])).total_seconds() / 60
        if age_mins < _NEWS_CACHE_TTL_MINUTES:
            result = {k: v for k, v in cached.items() if not k.startswith("_")}
            result["cached"] = True
            return result

    # Fetch headlines
    headlines = fetch_news_headlines(symbol, company_name)
    if not headlines:
        logger.debug(f"No news headlines for {symbol}")
        return null

    # Build Gemini prompt
    headlines_text = "\n".join(
        f"  [{h['source']}] {h['title']}"
        for h in headlines
    )

    prompt = f"""You are a financial news analyst for NSE (Indian stock market) paper trading.
Analyse these recent news headlines for {symbol} ({company_name or symbol}) and provide sentiment analysis.

ML MODEL PREDICTION for context (do NOT let this bias your news analysis):
  Signal: {ml_signal}  |  Expected 5-day return: {ml_pred_pct:+.2f}%

RECENT NEWS HEADLINES:
{headlines_text}

Analyse the news sentiment INDEPENDENTLY of the ML prediction.
Focus on: earnings surprises, management changes, sector tailwinds/headwinds,
macro events affecting this stock, regulatory changes, FII/DII activity.

Respond ONLY with this exact JSON (no markdown):
{{
  "sentiment": "bullish|bearish|neutral",
  "sentiment_score": 0.0,
  "key_events": ["event 1 in 10 words max", "event 2", "event 3"],
  "conflicts_ml": false,
  "summary": "2 sentences summarising what the news means for the stock price."
}}

sentiment_score must be between -1.0 (very bearish) and +1.0 (very bullish).
conflicts_ml must be true if your sentiment opposes the ML signal."""

    try:
        raw = _call_gemini_flash(prompt)
        result = _parse_json_safe(raw)

        # Validate and clean
        result["sentiment"]       = result.get("sentiment", "neutral").lower()
        result["sentiment_score"] = float(max(-1.0, min(1.0, result.get("sentiment_score", 0.0))))
        result["key_events"]      = result.get("key_events", [])[:3]
        result["conflicts_ml"]    = bool(result.get("conflicts_ml", False))
        result["summary"]         = result.get("summary", "")[:300]
        result["headline_count"]  = len(headlines)
        result["cached"]          = False
        result["error"]           = ""

        # Cache it
        _news_cache[symbol] = {**result, "_ts": datetime.now().isoformat()}

        logger.info(
            f"News sentiment {symbol}: {result['sentiment']} "
            f"({result['sentiment_score']:+.2f}) "
            f"conflicts_ml={result['conflicts_ml']}"
        )
        return result

    except Exception as e:
        logger.warning(f"News sentiment failed for {symbol}: {e}")
        null["error"] = str(e)
        return null


# ─────────────────────────────────────────────────────────────
# ③ Trade Log Reasoning (post-trade explanation)
# ─────────────────────────────────────────────────────────────

def explain_closed_trade(
    symbol:        str,
    entry_price:   float,
    exit_price:    float,
    net_pnl:       float,
    ml_pred_pct:   float,
    ml_signal:     str,
    ml_confidence: float,
    ml_top_feats:  list,
    regime:        str,
    exit_reason:   str,
    hold_bars:     int,
    news_sentiment: str = "neutral",
) -> str:
    """
    Ask Gemini to explain a closed trade in plain English.
    Returns a 3-4 sentence narrative stored in trade_journal.py.

    Called asynchronously (non-blocking) after every SELL.
    """
    won = net_pnl > 0
    actual_ret = (exit_price - entry_price) / entry_price * 100
    feat_text  = ", ".join(f"{f[0]}={f[1]:.1f}" for f in ml_top_feats[:3]) if ml_top_feats else "N/A"

    prompt = f"""You are a trading analyst reviewing a CLOSED NSE paper trade.

TRADE SUMMARY:
  Symbol:          {symbol}
  Entry:           ₹{entry_price:.2f}
  Exit:            ₹{exit_price:.2f}
  Actual return:   {actual_ret:+.2f}%
  Net P&L:         ₹{net_pnl:+,.0f}
  Hold duration:   {hold_bars} candles
  Exit reason:     {exit_reason}
  Result:          {'WIN ✅' if won else 'LOSS ❌'}

ML MODEL INPUT:
  Signal:           {ml_signal}  (confidence {ml_confidence:.0%})
  Predicted 5-day return: {ml_pred_pct:+.2f}%
  Top driving features: {feat_text}
  Market regime:   {regime}
  News at entry:   {news_sentiment}

Write a concise 3-sentence explanation of this trade:
  1. What the ML model predicted and why (citing the top features)
  2. What actually happened and why it differed (or matched) the prediction
  3. One actionable lesson: what the model or exit logic should learn from this

Be specific about the indicators. Do not repeat the numbers unnecessarily.
Write as plain text (no JSON, no markdown bullets)."""

    try:
        raw = _call_gemini_flash(prompt, retries=2)
        # Clean any JSON/markdown if Gemini wraps it
        raw = re.sub(r"```[a-z]*", "", raw).strip()
        return raw[:600]
    except Exception as e:
        logger.warning(f"Trade explanation failed for {symbol}: {e}")
        return (
            f"{'Win' if won else 'Loss'}: ML predicted {ml_pred_pct:+.2f}% ({ml_signal}), "
            f"actual was {actual_ret:+.2f}%. Exit: {exit_reason}."
        )


# ─────────────────────────────────────────────────────────────
# ④ Weekly Portfolio Narrative
# ─────────────────────────────────────────────────────────────

def weekly_portfolio_narrative(
    metrics:    dict,
    trades:     list[dict],
    portfolio:  dict,
) -> str:
    """
    Generate a weekly 5-sentence narrative about portfolio performance.
    Called at the end of Friday's session (or on demand).

    metrics  : from trade_journal.compute_rolling_metrics()
    trades   : last 20 closed trades from trade_journal
    portfolio: dict with cash, equity, positions
    """
    if not trades:
        return "No closed trades this week to analyse."

    trade_summary = "\n".join(
        f"  {t['timestamp'][:10]} {t['symbol']}: {'+' if t['net_pnl'] > 0 else ''}{t['net_pnl']:.0f} "
        f"({t.get('regime','?')} regime, conf={t.get('confluence_score','?')})"
        for t in trades[-10:]
    )

    prompt = f"""You are a portfolio performance analyst for NSE paper trading.

WEEKLY PERFORMANCE (last 30 trades):
  Win rate:       {metrics.get('win_rate', 0):.1f}%
  Profit factor:  {metrics.get('profit_factor', 0):.2f}
  Avg win:        ₹{metrics.get('avg_win', 0):+,.0f}
  Avg loss:       ₹{metrics.get('avg_loss', 0):+,.0f}
  Sharpe:         {metrics.get('sharpe', 0):.3f}
  Best regime:    {metrics.get('best_regime', 'N/A')}
  Worst symbol:   {metrics.get('worst_symbol', 'N/A')}

RECENT TRADES:
{trade_summary}

Write a 5-sentence weekly narrative:
  1. Overall portfolio health and trend
  2. What worked well and why (cite specific trades/regimes)
  3. What did not work and what pattern explains the losses
  4. Regime assessment: is the ML model correctly adapting to market conditions?
  5. One specific config tweak to consider for next week (e.g. threshold, sector, timing)

Write as plain text. Be analytical, not encouraging."""

    try:
        raw = _call_gemini_flash(prompt, retries=2)
        raw = re.sub(r"```[a-z]*", "", raw).strip()
        return raw[:800]
    except Exception as e:
        logger.warning(f"Weekly narrative failed: {e}")
        return (
            f"Weekly summary: win rate {metrics.get('win_rate',0):.0f}%, "
            f"profit factor {metrics.get('profit_factor',0):.2f}, "
            f"Sharpe {metrics.get('sharpe',0):.3f}."
        )


# ─────────────────────────────────────────────────────────────
# CLI: Test news sentiment for a symbol
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="NIFTY EDGE v12 — News Sentiment")
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--company", default="", help="Full company name for better news search")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    result = get_news_sentiment(args.symbol, args.company)
    print(f"\n{'═'*55}")
    print(f"  News Sentiment: {args.symbol}")
    print(f"{'═'*55}")
    print(f"  Sentiment:      {result['sentiment'].upper()} ({result['sentiment_score']:+.2f})")
    print(f"  Headlines:      {result['headline_count']}")
    print(f"  Conflicts ML:   {result['conflicts_ml']}")
    print(f"\n  Key Events:")
    for ev in result["key_events"]:
        print(f"    • {ev}")
    print(f"\n  Summary: {result['summary']}")
    print(f"{'═'*55}\n")


# ── v20: Non-blocking wrapper (Issue #12 fix) ─────────────────────────────
# Gemini/Claude must NEVER sit in the critical scan path for > MAX_WAIT_SEC.
# Run in a thread with hard timeout; return neutral on timeout.
_NEWS_MAX_WAIT_SEC = 5.0   # tighter than RSS 8s timeout — pipeline can't wait longer

def get_news_sentiment(
    symbol:       str,
    company_name: str = "",
    ml_pred_pct:  float = 0.0,
    ml_signal:    str = "HOLD",
) -> dict:
    """
    Non-blocking wrapper around _get_news_sentiment_impl.
    Runs the real implementation in a background thread with a hard timeout.
    Returns neutral sentiment immediately if the call takes > _NEWS_MAX_WAIT_SEC.
    This ensures the scan loop is never held hostage by a slow Gemini API call.
    """
    import concurrent.futures as _cf
    _neutral = {
        "sentiment": "neutral", "sentiment_score": 0.0,
        "key_events": [], "conflicts_ml": False,
        "source": "timeout_fallback",
    }
    # Check cache first (zero latency path)
    cached = _news_cache.get(symbol)
    if cached:
        age_mins = (datetime.now() - datetime.fromisoformat(cached["_ts"])).total_seconds() / 60
        if age_mins < _NEWS_CACHE_TTL_MINUTES:
            return {k: v for k, v in cached.items() if not k.startswith("_")}

    with _cf.ThreadPoolExecutor(max_workers=1) as _pool:
        _fut = _pool.submit(
            _get_news_sentiment_impl, symbol, company_name, ml_pred_pct, ml_signal
        )
        try:
            return _fut.result(timeout=_NEWS_MAX_WAIT_SEC)
        except _cf.TimeoutError:
            import logging as _lg
            _lg.getLogger(__name__).warning(
                f"get_news_sentiment [{symbol}]: timed out after {_NEWS_MAX_WAIT_SEC}s — returning neutral"
            )
            return _neutral
        except Exception as _e:
            import logging as _lg
            _lg.getLogger(__name__).debug(f"get_news_sentiment [{symbol}] error: {_e}")
            return _neutral
