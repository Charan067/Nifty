"""
modules/news_ml.py
====================
Genuinely ML-based news sentiment analysis, as opposed to `news_sentiment.py`'s
lexicon-based TextBlob polarity scoring. Uses FinBERT (`ProsusAI/finbert`) --
a BERT model actually fine-tuned on financial text (analyst reports,
earnings calls) to classify Positive/Negative/Neutral -- via Hugging
Face's `transformers` library.

HONESTY NOTE (also surfaced in the UI):
    - This requires `transformers` + `torch` (a genuinely heavy dependency,
      several hundred MB, with a one-time model download from Hugging
      Face Hub on first use requiring internet access). It is treated as
      OPTIONAL: if unavailable, every function here degrades gracefully
      to using `news_sentiment.py`'s TextBlob scores instead, with the
      result clearly labeled `method: "textblob_fallback"` so callers
      (and the UI) never silently present a lexicon-based score as if it
      were the ML model's output.
    - FinBERT classifies individual headlines; it has no special
      knowledge of this app's specific stock universe or Indian markets
      beyond what's in the headline text itself.
    - This is scoped to the single currently-selected stock (Decision
      Snapshot / News tab), NOT the full-universe AI Screener -- running
      a BERT forward pass over dozens of headlines for every stock in a
      100+ stock scan would be far too slow for an interactive scan.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import streamlit as st

from config import SETTINGS

logger = logging.getLogger("news_ml")


@dataclass
class NewsMLResult:
    score_0_100: float             # 50 = neutral, 100 = extremely positive, 0 = extremely negative
    verdict: str                   # "Strongly Positive News Flow" ... "Strongly Negative News Flow"
    method: str                    # "finbert" or "textblob_fallback"
    num_headlines: int
    positive_count: int
    negative_count: int
    neutral_count: int
    top_reasons: list = field(default_factory=list)   # most-impactful headlines, for transparency
    error: str = None              # populated if ML path failed and we fell back


@st.cache_resource(show_spinner=False)
def _load_finbert_pipeline():
    """
    Load the FinBERT sentiment-analysis pipeline once per app session.
    Returns None (with the reason logged) if `transformers`/`torch` aren't
    installed, or if the model can't be downloaded/loaded (e.g. no
    internet access on first run, or a Hugging Face Hub outage) -- callers
    must treat None as "fall back to TextBlob", not raise.
    """
    try:
        from transformers import pipeline
    except Exception as e:  # noqa: BLE001 -- broad on purpose: a partial/broken transformers+torch
        # install (mismatched huggingface-hub API, missing torch backend, a Windows DLL load
        # failure, etc.) does not always surface as a plain ImportError -- any failure here
        # just means "no FinBERT", never a crash.
        logger.info(f"transformers/torch not usable -- news ML sentiment will fall back to TextBlob: {e}")
        return None
    try:
        return pipeline("sentiment-analysis", model=SETTINGS.NEWS_ML_MODEL_NAME)
    except Exception as e:  # noqa: BLE001 -- broad on purpose: model download/load can fail many ways
        logger.warning(f"Failed to load FinBERT ({SETTINGS.NEWS_ML_MODEL_NAME}) -- "
                        f"falling back to TextBlob: {e}")
        return None


def is_ml_sentiment_available() -> bool:
    """Cheap check the UI can use to decide whether to advertise the ML path at all."""
    return _load_finbert_pipeline() is not None


def _classify_headlines_finbert(texts: list) -> list:
    """Run FinBERT on a batch of headline/summary strings. Returns [{'label','score'}, ...] or None."""
    pipe = _load_finbert_pipeline()
    if pipe is None:
        return None
    try:
        # truncate to the model's max sequence length; headlines are short so this rarely triggers
        results = pipe(texts, truncation=True, max_length=256)
        # Defensive shape check: an unexpected pipeline output (e.g. a version mismatch between
        # transformers and the model's own config) should degrade to TextBlob, not raise a
        # KeyError further up the call chain and crash the Streamlit page.
        if not isinstance(results, list) or not all(
            isinstance(r, dict) and "label" in r and "score" in r for r in results
        ):
            logger.warning("FinBERT returned an unexpected output shape -- falling back to TextBlob")
            return None
        return results
    except Exception as e:  # noqa: BLE001
        logger.warning(f"FinBERT inference failed mid-batch -- falling back to TextBlob: {e}")
        return None


def _recency_weight(published_ts, now: pd.Timestamp) -> float:
    """Exponential recency decay so fresher headlines dominate the aggregate score."""
    if pd.isna(published_ts):
        return 0.5  # unknown publish time -> moderate default weight
    hours_ago = max(0.0, (now - published_ts).total_seconds() / 3600.0)
    halflife = SETTINGS.NEWS_ML_RECENCY_HALFLIFE_HOURS
    return float(0.5 ** (hours_ago / halflife))


def compute_news_ml_score(news_df: pd.DataFrame) -> NewsMLResult:
    """
    Main entry point. `news_df` is the output of
    `news_sentiment.get_combined_news_feed()` (columns: title, summary,
    link, published, source, sentiment, sentiment_score). Runs FinBERT
    over the headlines if available; otherwise aggregates the existing
    TextBlob `sentiment_score` column instead, clearly labeled either way.
    """
    if news_df.empty:
        return NewsMLResult(
            score_0_100=50.0, verdict="No Recent News", method="none",
            num_headlines=0, positive_count=0, negative_count=0, neutral_count=0,
        )

    subset = news_df.head(SETTINGS.NEWS_ML_MAX_HEADLINES).copy()
    # `published` is always tz-aware UTC (or NaT) coming out of news_sentiment.py's
    # RSS parser (`pd.to_datetime(..., utc=True)`), so comparing against a UTC "now"
    # is always safe -- no naive/aware mismatch risk.
    now = pd.Timestamp.now(tz="UTC")
    texts = (subset["title"].fillna("") + ". " + subset["summary"].fillna("")).tolist()

    finbert_results = _classify_headlines_finbert(texts)

    if finbert_results is not None:
        method = "finbert"
        signed_scores = []
        labels = []
        for r in finbert_results:
            label = r["label"].lower()
            conf = float(r["score"])
            if label == "positive":
                signed_scores.append(conf)
            elif label == "negative":
                signed_scores.append(-conf)
            else:
                signed_scores.append(0.0)
            labels.append(label)
        subset["_ml_label"] = labels
        subset["_ml_signed_score"] = signed_scores
    else:
        method = "textblob_fallback"
        # Reuse the existing lexicon-based scores already computed in news_sentiment.py
        # (sentiment_score is already in [-1, 1], same scale as FinBERT's signed score here).
        subset["_ml_label"] = subset["sentiment"].str.lower()
        subset["_ml_signed_score"] = subset["sentiment_score"]

    subset["_recency_weight"] = subset["published"].apply(lambda ts: _recency_weight(ts, now))
    total_weight = subset["_recency_weight"].sum()

    if total_weight > 0:
        weighted_avg = float((subset["_ml_signed_score"] * subset["_recency_weight"]).sum() / total_weight)
    else:
        weighted_avg = float(subset["_ml_signed_score"].mean())

    score_0_100 = float(np.clip(50 + weighted_avg * 50, 0, 100))

    pos_count = int((subset["_ml_label"] == "positive").sum())
    neg_count = int((subset["_ml_label"] == "negative").sum())
    neu_count = len(subset) - pos_count - neg_count

    if score_0_100 >= 70:
        verdict = "Strongly Positive News Flow"
    elif score_0_100 >= 58:
        verdict = "Positive News Flow"
    elif score_0_100 >= 42:
        verdict = "Neutral / Mixed News Flow"
    elif score_0_100 >= 30:
        verdict = "Negative News Flow"
    else:
        verdict = "Strongly Negative News Flow"

    # Most-impactful headlines (largest |signed score| x recency) as transparent evidence
    subset["_impact"] = subset["_ml_signed_score"].abs() * subset["_recency_weight"]
    top = subset.sort_values("_impact", ascending=False).head(3)
    top_reasons = [
        f"[{row['_ml_label'].title()}] {row['title']}"
        for _, row in top.iterrows()
    ]

    return NewsMLResult(
        score_0_100=round(score_0_100, 1),
        verdict=verdict,
        method=method,
        num_headlines=len(subset),
        positive_count=pos_count,
        negative_count=neg_count,
        neutral_count=neu_count,
        top_reasons=top_reasons,
    )
