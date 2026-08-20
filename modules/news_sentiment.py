"""
modules/news_sentiment.py
==========================
Live news aggregation + sentiment tagging.

Sources (no paid API key required):
    1. Google News RSS  - `https://news.google.com/rss/search?q=...`
    2. Yahoo Finance RSS - `https://feeds.finance.yahoo.com/rss/2.0/headline`

Sentiment is scored with TextBlob (lightweight, no model download needed).
Polarity in [-1, 1] is bucketed into Positive / Negative / Neutral using a
small dead-zone around 0 to avoid over-labeling ambiguous headlines.
"""

from __future__ import annotations

import logging
from urllib.parse import quote_plus

import feedparser
import pandas as pd
import streamlit as st
from textblob import TextBlob

from config import SETTINGS

logger = logging.getLogger("news_sentiment")

GOOGLE_NEWS_RSS = "https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
YAHOO_FINANCE_RSS = "https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=IN&lang=en-IN"

SENTIMENT_DEAD_ZONE = 0.08  # |polarity| below this is labeled Neutral


def _score_sentiment(text: str) -> tuple[str, float]:
    """Return (label, polarity_score) for a headline/snippet."""
    try:
        polarity = TextBlob(text).sentiment.polarity
    except Exception:  # noqa: BLE001
        polarity = 0.0
    if polarity > SENTIMENT_DEAD_ZONE:
        label = "Positive"
    elif polarity < -SENTIMENT_DEAD_ZONE:
        label = "Negative"
    else:
        label = "Neutral"
    return label, polarity


@st.cache_data(ttl=SETTINGS.NEWS_CACHE_TTL, show_spinner=False)
def fetch_google_news(company_name: str, symbol: str, max_items: int = 15) -> pd.DataFrame:
    """Fetch and parse Google News RSS results for the given company/stock."""
    query = quote_plus(f"{company_name} OR {symbol} stock NSE")
    url = GOOGLE_NEWS_RSS.format(query=query)
    return _parse_rss(url, source_label="Google News", max_items=max_items)


@st.cache_data(ttl=SETTINGS.NEWS_CACHE_TTL, show_spinner=False)
def fetch_yahoo_finance_news(symbol: str, max_items: int = 15) -> pd.DataFrame:
    """Fetch and parse Yahoo Finance RSS results for the given ticker."""
    from config import yf_ticker
    url = YAHOO_FINANCE_RSS.format(ticker=yf_ticker(symbol))
    return _parse_rss(url, source_label="Yahoo Finance", max_items=max_items)


def _parse_rss(url: str, source_label: str, max_items: int) -> pd.DataFrame:
    rows = []
    try:
        feed = feedparser.parse(url)
        for entry in feed.entries[:max_items]:
            title = entry.get("title", "")
            summary = entry.get("summary", "")
            link = entry.get("link", "")
            published = entry.get("published", entry.get("updated", ""))
            try:
                published_ts = pd.to_datetime(published, errors="coerce", utc=True)
            except Exception:  # noqa: BLE001
                published_ts = pd.NaT

            label, score = _score_sentiment(f"{title}. {summary}")
            rows.append({
                "title": title,
                "summary": summary,
                "link": link,
                "published": published_ts,
                "source": source_label,
                "sentiment": label,
                "sentiment_score": round(score, 3),
            })
    except Exception as e:  # noqa: BLE001
        logger.warning(f"RSS parse failed for {source_label} ({url}): {e}")

    df = pd.DataFrame(rows)
    if not df.empty and df["published"].notna().any():
        df = df.sort_values("published", ascending=False)
    return df


def get_combined_news_feed(company_name: str, symbol: str, max_items: int = 20) -> pd.DataFrame:
    """Merge Google News + Yahoo Finance RSS, dedupe by title, sort by recency."""
    google_df = fetch_google_news(company_name, symbol, max_items)
    yahoo_df = fetch_yahoo_finance_news(symbol, max_items)
    combined = pd.concat([google_df, yahoo_df], ignore_index=True)
    if combined.empty:
        return combined
    combined = combined.drop_duplicates(subset="title", keep="first")
    combined = combined.sort_values("published", ascending=False).reset_index(drop=True)
    return combined.head(max_items)


def sentiment_summary(news_df: pd.DataFrame) -> dict:
    """Aggregate sentiment counts + average score for a headline summary badge."""
    if news_df.empty:
        return {"positive": 0, "negative": 0, "neutral": 0, "avg_score": 0.0, "total": 0}
    counts = news_df["sentiment"].value_counts()
    return {
        "positive": int(counts.get("Positive", 0)),
        "negative": int(counts.get("Negative", 0)),
        "neutral": int(counts.get("Neutral", 0)),
        "avg_score": float(news_df["sentiment_score"].mean()),
        "total": len(news_df),
    }
