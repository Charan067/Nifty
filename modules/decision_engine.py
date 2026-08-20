"""
modules/decision_engine.py
============================
Builds the "Decision Snapshot" -- a single glanceable verdict for a stock,
combining four independent signals so no one flawed model dominates:

    1. Trained ML price model probability (modules.ai_model)  -- weight 40%
    2. Transparent rule-based composite score (ai_screener)   -- weight 25%
    3. Multi-timeframe technical consensus (15m/1h/D/W)         -- weight 20%
    4. ML news sentiment (modules.news_ml, FinBERT)              -- weight 15%

Also computes illustrative ATR-based entry/stop-loss/target levels.

HONESTY NOTE (surfaced in the UI): this blend is a convenience summary of
signals this app already computes -- it is NOT a fifth independent model,
and the weights are a fixed, disclosed heuristic, not fitted/optimized.
Suggested stop-loss/target levels are mechanical ATR multiples, not a
trade recommendation. This is decision-support, not investment advice --
always do your own due diligence.

`get_multi_timeframe_consensus` is factored out here (rather than
duplicated inline in app.py) so both the main dashboard's Section 3 matrix
and this decision snapshot share one implementation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import SETTINGS
from modules import data_fetcher as df_fetch
from modules import indicators as ind
from modules import ai_screener as ai
from modules import ai_model as aim

MTF_TIMEFRAMES = ["15 Minute", "1 Hour", "Daily", "Weekly"]

# Approximate trading periods used only to annualize intraday historical
# volatility. These are deliberately explicit rather than pretending 252
# daily periods apply to every chart timeframe.
PERIODS_PER_YEAR = {
    "15 Minute": 25_200,  # ~25 bars/day x 252 sessions
    "1 Hour": 6_300,      # ~6.25 bars/day x 252 sessions
    "Daily": 252,
    "Weekly": 52,
}


def get_multi_timeframe_consensus(symbol: str, use_kite: bool) -> dict:
    """
    Compute the per-indicator trend verdict across 15m/1h/Daily/Weekly and
    an overall bull/bear/neutral vote count. Shared by app.py's Section 3
    technical matrix and the decision snapshot below.
    """
    results = {}
    for tf in MTF_TIMEFRAMES:
        tf_df = df_fetch.get_historical_candles(symbol, tf, use_kite)
        if not tf_df.empty and len(tf_df) > 5:
            tf_enriched = ind.compute_all_indicators(tf_df)
            results[tf] = ind.summarize_trend(tf_enriched.iloc[-1])
        else:
            results[tf] = {k: "N/A" for k in ["EMA Trend", "RSI", "MACD", "Supertrend", "Bollinger", "Overall"]}

    overall_votes = [v.get("Overall") for v in results.values() if v.get("Overall") != "N/A"]
    bulls = overall_votes.count("Bullish")
    bears = overall_votes.count("Bearish")
    total = len(overall_votes)
    mtf_score_0_100 = (
        50 + 50 * (bulls - bears) / total
        if total else np.nan
    )  # 100=all bullish, 0=all bearish; no data stays unavailable

    return {
        "per_timeframe": results,
        "bullish_count": bulls,
        "bearish_count": bears,
        "total_timeframes": len(overall_votes),
        "mtf_score_0_100": mtf_score_0_100,
    }


def _score_to_verdict(score_0_100: float) -> tuple[str, str]:
    """Map a 0-100 combined decision score to (verdict_label, color_hint)."""
    if score_0_100 >= 70:
        return "STRONG BUY", "positive"
    elif score_0_100 >= 58:
        return "BUY", "positive"
    elif score_0_100 >= 42:
        return "HOLD", "neutral"
    elif score_0_100 >= 30:
        return "SELL", "negative"
    else:
        return "STRONG SELL", "negative"


def build_decision_snapshot(
    symbol: str,
    sector: str,
    enriched_df: pd.DataFrame,
    cmp_: float,
    use_kite: bool,
    ml_bundle=None,
    mtf_consensus: dict = None,
    enriched_daily_df: pd.DataFrame = None,
    news_ml_result=None,
    timeframe: str = "Daily",
) -> dict:
    """
    Assemble the full decision snapshot for one stock.

    `enriched_df` is the indicator-enriched data for whatever chart
    timeframe the user currently has selected -- the rule-based score and
    ATR-based entry/stop-loss/target levels are computed from THIS, so
    they genuinely change when the sidebar's Chart Timeframe changes (a
    day-trader on a 15m chart wants 15m-ATR-based stops, not Daily ones).

    `enriched_daily_df` (optional; falls back to `enriched_df` if not
    given) is used ONLY for the ML model's features. This is deliberately
    pinned to Daily regardless of the selected chart timeframe: the model
    was trained exclusively on Daily-granularity indicators with a fixed
    5-trading-day forward horizon, and feeding it 15m/1h-computed
    indicators would silently be statistically invalid (a completely
    different distribution/noise profile than what it learned from) --
    so unlike the rule score, the ML probability intentionally does NOT
    track the chart timeframe. This is surfaced in the UI, not hidden.

    `news_ml_result` is an optional `news_ml.NewsMLResult` (from
    `news_ml.compute_news_ml_score`) -- the caller computes this
    separately (it requires a network fetch + model inference) and passes
    it in, same pattern as `ml_bundle`. If None, the news component is
    simply excluded and weight redistributes across the rest.

    `ml_bundle` is an optional pre-trained `ai_model.TrainedModelBundle` --
    if None or unusable, the ML component is simply excluded and weights
    are redistributed across the remaining available signals (rather than
    silently treating a missing model as maximally bearish/bullish).
    `mtf_consensus` lets a caller that already computed
    `get_multi_timeframe_consensus` (e.g. to also render Section 3's
    matrix) pass it in directly instead of paying for it twice.
    """
    if enriched_daily_df is None:
        enriched_daily_df = enriched_df

    reasons = []

    # --- Component 1: rule-based score (0-100), on the SELECTED timeframe ---
    rule_result = ai.compute_stock_score(
        symbol, sector, enriched_df,
        periods_per_year=PERIODS_PER_YEAR.get(timeframe, 252),
    ) if not enriched_df.empty else None
    rule_score = rule_result["score"] if rule_result else np.nan
    if rule_result:
        reasons.extend(rule_result["reasons"][:2])

    # --- Component 2: trained ML model probability, converted to 0-100 (ALWAYS Daily) ---
    ml_proba = np.nan
    ml_verdict = "N/A"
    if ml_bundle is not None and ml_bundle.model is not None and not enriched_daily_df.empty:
        features = aim.build_feature_row(enriched_daily_df)
        if not features.empty:
            ml_proba = aim.predict_bullish_probability(ml_bundle, features.iloc[[-1]])
            ml_verdict = aim.probability_to_verdict(ml_proba)
    ml_score = ml_proba * 100 if pd.notna(ml_proba) else np.nan

    # --- Component 3: multi-timeframe technical consensus (0-100) ---
    mtf = mtf_consensus if mtf_consensus is not None else get_multi_timeframe_consensus(symbol, use_kite)
    mtf_score = mtf["mtf_score_0_100"]
    if mtf["total_timeframes"] > 0:
        reasons.append(f"{mtf['bullish_count']} of {mtf['total_timeframes']} timeframes trending bullish")

    # --- Component 4: ML news sentiment (0-100) ---
    news_score = np.nan
    if news_ml_result is not None and news_ml_result.method != "none":
        news_score = news_ml_result.score_0_100
        if news_ml_result.top_reasons:
            reasons.append(f"News ({news_ml_result.method}): {news_ml_result.verdict} "
                            f"({news_ml_result.positive_count}+ / {news_ml_result.negative_count}- "
                            f"/ {news_ml_result.neutral_count}= headlines)")

    # --- Weighted blend, redistributing weight away from any missing component ---
    components = [
        (rule_score, SETTINGS.DECISION_RULE_WEIGHT),
        (ml_score, SETTINGS.DECISION_ML_WEIGHT),
        (mtf_score, SETTINGS.DECISION_MTF_WEIGHT),
        (news_score, SETTINGS.DECISION_NEWS_WEIGHT),
    ]
    available = [(s, w) for s, w in components if pd.notna(s)]
    if available:
        total_weight = sum(w for _, w in available)
        combined_score = sum(s * w for s, w in available) / total_weight
    else:
        combined_score = np.nan

    verdict, color_hint = _score_to_verdict(combined_score) if pd.notna(combined_score) else ("N/A", "neutral")

    # --- ATR-based illustrative levels, on the SELECTED timeframe ---
    entry = stop_loss = target = np.nan
    if not enriched_df.empty and "atr_14" in enriched_df.columns:
        latest_atr = enriched_df["atr_14"].iloc[-1]
        if pd.notna(latest_atr) and pd.notna(cmp_):
            entry = cmp_
            if color_hint == "positive":
                stop_loss = cmp_ - 1.5 * latest_atr
                target = cmp_ + 2.5 * latest_atr
            elif color_hint == "negative":
                stop_loss = cmp_ + 1.5 * latest_atr
                target = cmp_ - 2.5 * latest_atr
            else:
                stop_loss = cmp_ - 1.5 * latest_atr
                target = cmp_ + 1.5 * latest_atr

    return {
        "symbol": symbol,
        "verdict": verdict,
        "color_hint": color_hint,
        "combined_score": combined_score,
        "rule_score": rule_score,
        "ml_probability": ml_proba,
        "ml_verdict": ml_verdict,
        "mtf_score": mtf_score,
        "mtf_bullish_count": mtf["bullish_count"],
        "mtf_total": mtf["total_timeframes"],
        "news_score": news_score,
        "news_verdict": news_ml_result.verdict if news_ml_result is not None else "N/A",
        "news_method": news_ml_result.method if news_ml_result is not None else "none",
        "entry": entry,
        "stop_loss": stop_loss,
        "target": target,
        "reasons": reasons if reasons else ["No standout signals across any component."],
    }
