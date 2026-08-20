"""
modules/ai_screener.py
=======================
"AI Stock Screener" -- a transparent, rule-based composite scoring engine
that ranks the Nifty 50 / Sensex 30 universe by combining technical trend,
momentum, volume/volatility, and (optionally) news sentiment signals into
a single 0-100 score.

HONESTY NOTE (surfaced in the UI too): this is a deterministic, explainable
quant-scoring model -- not a trained ML/AI model making autonomous
predictions. Every component and its weight is listed below so the score
is fully auditable. This is intentional: a scoring system whose reasoning
you can inspect is more trustworthy for trading decisions than an opaque
black box, and it's honest about what it actually is.

Score components (weights sum to 100):
    - Trend alignment (30%): EMA/MACD/Supertrend/Bollinger bullish-signal count
    - Momentum (25%): 20-day price return, normalized
    - Volume interest (15%): RVOL -- rewards healthy elevated activity,
      penalizes extreme single-bar spikes (which often mean-revert)
    - Volatility risk (15%): penalizes very high annualized HV (thinner
      margin of safety for a swing position)
    - RSI positioning (15%): rewards recovering-from-oversold / healthy
      momentum zones, penalizes extreme overbought
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from modules import indicators as ind
from modules import volatility as vol

logger = logging.getLogger("ai_screener")

WEIGHTS = {
    "trend": 30,
    "momentum": 25,
    "volume_interest": 15,
    "volatility_risk": 15,
    "rsi_position": 15,
}


def _clip01(x: float) -> float:
    return float(np.clip(x, 0.0, 1.0))


def compute_stock_score(symbol: str, sector: str, daily_df: pd.DataFrame, periods_per_year: int = 252) -> dict | None:
    """
    Compute a composite 0-100 score for a single stock from its enriched
    Daily OHLCV+indicators DataFrame (output of `indicators.compute_all_indicators`).
    Returns None if there isn't enough history to score reliably.
    """
    if daily_df.empty or len(daily_df) < 30 or not pd.to_numeric(daily_df["close"], errors="coerce").notna().all():
        return None

    latest = daily_df.iloc[-1]
    reasons = []

    # --- 1. Trend alignment component ---
    trend_summary = ind.summarize_trend(latest)
    bullish_signals = sum(1 for k, v in trend_summary.items()
                           if k != "Overall" and v in ("Bullish", "Oversold"))
    bearish_signals = sum(1 for k, v in trend_summary.items()
                           if k != "Overall" and v in ("Bearish", "Overbought"))
    total_signals = max(1, bullish_signals + bearish_signals)
    trend_score = _clip01(0.5 + 0.5 * (bullish_signals - bearish_signals) / total_signals)
    if trend_summary.get("Overall") == "Bullish":
        reasons.append(f"Multi-indicator trend is Bullish ({bullish_signals}/{total_signals} signals aligned)")
    elif trend_summary.get("Overall") == "Bearish":
        reasons.append(f"Multi-indicator trend is Bearish ({bearish_signals}/{total_signals} signals aligned)")

    # --- 2. Momentum component (20-day return) ---
    lookback = min(20, len(daily_df) - 1)
    ret_20d = (latest["close"] / daily_df["close"].iloc[-lookback - 1] - 1) * 100 if lookback > 0 else 0.0
    # Normalize: -15% -> 0, 0% -> 0.5, +15% -> 1.0 (clipped)
    momentum_score = _clip01(0.5 + ret_20d / 30)
    if ret_20d > 5:
        reasons.append(f"Strong {lookback}-day momentum: {ret_20d:+.1f}%")
    elif ret_20d < -5:
        reasons.append(f"Weak {lookback}-day momentum: {ret_20d:+.1f}%")

    # --- 3. Volume interest component ---
    vol_snapshot = vol.compute_volatility_snapshot(daily_df, periods_per_year=periods_per_year)
    rvol = vol_snapshot.get("rvol", 1.0)
    if pd.isna(rvol):
        rvol = 1.0
    # Sweet spot ~1.2-2.5x average volume; extreme spikes (>4x) penalized (often 1-day news reaction)
    if rvol < 0.7:
        volume_score = 0.35
    elif rvol <= 2.5:
        volume_score = _clip01(0.5 + (rvol - 1.0) * 0.3)
    else:
        volume_score = _clip01(1.0 - (rvol - 2.5) * 0.15)
    if rvol >= 2.0:
        reasons.append(f"Elevated trading interest: RVOL {rvol:.1f}x average")

    # --- 4. Volatility risk component (lower HV = higher score, i.e. safer) ---
    hv = vol_snapshot.get("historical_volatility_pct", 30.0)
    if pd.isna(hv):
        hv = 30.0
    volatility_score = _clip01(1.0 - (hv - 15) / 60)  # 15% HV -> 1.0, 75% HV -> 0.0
    if hv > 50:
        reasons.append(f"High historical volatility ({hv:.0f}% annualized) -- larger swings expected")

    # --- 5. RSI positioning component ---
    rsi_val = latest.get("rsi_14", 50)
    if pd.isna(rsi_val):
        rsi_val = 50
    if 40 <= rsi_val <= 65:
        rsi_score = 1.0  # healthy zone
    elif rsi_val < 40:
        rsi_score = _clip01(rsi_val / 40)  # approaching oversold -> lower score but not penalized harshly
    else:
        rsi_score = _clip01(1.0 - (rsi_val - 65) / 35)  # overbought fades toward 0 at RSI=100
    if rsi_val >= 70:
        reasons.append(f"RSI overbought at {rsi_val:.0f} -- potential near-term pullback risk")
    elif rsi_val <= 30:
        reasons.append(f"RSI oversold at {rsi_val:.0f} -- potential mean-reversion setup")

    composite = (
        trend_score * WEIGHTS["trend"]
        + momentum_score * WEIGHTS["momentum"]
        + volume_score * WEIGHTS["volume_interest"]
        + volatility_score * WEIGHTS["volatility_risk"]
        + rsi_score * WEIGHTS["rsi_position"]
    )

    if composite >= 75:
        verdict = "Strong Bullish Setup"
    elif composite >= 60:
        verdict = "Bullish Setup"
    elif composite >= 40:
        verdict = "Neutral / Mixed"
    elif composite >= 25:
        verdict = "Bearish Setup"
    else:
        verdict = "Strong Bearish Setup"

    return {
        "symbol": symbol,
        "sector": sector,
        "score": round(composite, 1),
        "verdict": verdict,
        "cmp": float(latest["close"]),
        "return_20d_pct": round(float(ret_20d), 2),
        "rsi_14": round(float(rsi_val), 1),
        "rvol": round(float(rvol), 2),
        "historical_volatility_pct": round(float(hv), 1),
        "trend_overall": trend_summary.get("Overall", "N/A"),
        "reasons": reasons if reasons else ["No standout signals -- balanced/neutral setup"],
        "component_scores": {
            "trend": round(trend_score * 100, 0),
            "momentum": round(momentum_score * 100, 0),
            "volume_interest": round(volume_score * 100, 0),
            "volatility_risk": round(volatility_score * 100, 0),
            "rsi_position": round(rsi_score * 100, 0),
        },
    }


def rank_stocks(scored_stocks: list) -> pd.DataFrame:
    """Sort computed scores descending and attach a rank column."""
    valid = [s for s in scored_stocks if s is not None]
    if not valid:
        return pd.DataFrame()
    df = pd.DataFrame(valid).sort_values("score", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)
    return df


def sector_breakdown(ranked_df: pd.DataFrame) -> pd.DataFrame:
    """Average score per sector, for a quick 'which sectors look strongest' view."""
    if ranked_df.empty:
        return pd.DataFrame()
    grouped = ranked_df.groupby("sector").agg(
        avg_score=("score", "mean"),
        num_stocks=("symbol", "count"),
        avg_20d_return_pct=("return_20d_pct", "mean"),
    ).reset_index()
    return grouped.sort_values("avg_score", ascending=False).reset_index(drop=True)
