"""
modules/valuation_mismatch.py
==============================
Valuation vs. Earnings Mismatch Screener.

Flags two classic setups where a stock's price may not (yet) reflect its
underlying fundamentals:

    1. "Overvalued: Rich PE, Weak Earnings Growth" -- trades at a PE well
       above its sector peers while forward EPS growth estimates are weak
       or negative. A "priced for perfection that isn't showing up in the
       numbers yet" setup -- flagged as a correction-risk candidate.

    2. "Undervalued: Cheap PE, Strong Growth, Underreacted" -- trades at a
       PE well below sector peers with strong forward EPS growth, AND the
       stock barely moved around its last earnings report despite that
       strength. A potential re-rating candidate the market hasn't caught
       up to yet.

Two supporting, PE-independent signals are also flagged:
    3. "Earnings Beat, Muted Price Reaction" -- last quarter's EPS beat
       estimates by a wide margin, but the stock barely moved in the
       post-earnings window.
    4. "Earnings Miss, No Selloff (Complacency Risk)" -- last quarter
       missed estimates by a wide margin, but the stock didn't sell off.

METHODOLOGY NOTE (also surfaced in the UI): "sector peers" here means the
median trailing PE of all *successfully scanned* stocks in the same
`config.py` sector bucket during this run -- a relative, not absolute,
richness measure computed fresh each scan. Sectors with very few scanned
stocks produce a noisier median; a sector needs at least 2 scanned stocks
with valid PE data before a PE-relative flag is raised at all, and even
then small samples should be read with caution. These are statistical
screens over historical/consensus data, not investment recommendations --
always cross-check fundamentals independently.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from config import SETTINGS, yf_ticker
from modules import events as ev
from modules.time_utils import to_naive_ts

logger = logging.getLogger("valuation_mismatch")

# Thresholds (documented here so they're easy to tune in one place)
PE_RICH_THRESHOLD_PCT = 25       # PE this much (%) above sector median = "rich"
PE_CHEAP_THRESHOLD_PCT = -25     # PE this much (%) below sector median = "cheap"
WEAK_GROWTH_THRESHOLD_PCT = 5    # forward EPS growth below this = "weak"
STRONG_GROWTH_THRESHOLD_PCT = 12  # forward EPS growth above this = "strong"
MUTED_REACTION_THRESHOLD_PCT = 3  # |post-earnings return| below this = "muted"
BIG_SURPRISE_THRESHOLD_PCT = 10   # |EPS surprise| above this = "big" beat/miss
MIN_SECTOR_SAMPLE = 2             # minimum scanned stocks in a sector for PE comparison


@st.cache_data(ttl=SETTINGS.ESTIMATES_CACHE_TTL, show_spinner=False)
def get_pe_snapshot(symbol: str) -> dict:
    """Fetch trailing/forward PE via yfinance's fuller `.info` payload."""
    trailing_pe, forward_pe = None, None
    try:
        ticker = yf.Ticker(yf_ticker(symbol))
        info = ticker.info  # heavier call than fast_info, but PE isn't exposed on fast_info
        trailing_pe = info.get("trailingPE")
        forward_pe = info.get("forwardPE")
    except Exception as e:  # noqa: BLE001
        logger.info(f"PE snapshot fetch failed for {symbol}: {e}")
    return {"symbol": symbol, "trailing_pe": trailing_pe, "forward_pe": forward_pe}


@st.cache_data(ttl=SETTINGS.ESTIMATES_CACHE_TTL, show_spinner=False)
def get_last_earnings_surprise(symbol: str) -> dict:
    """Most recent PAST earnings: report date, EPS surprise %, reported vs. estimated EPS."""
    try:
        ticker = yf.Ticker(yf_ticker(symbol))
        dates_df = ticker.get_earnings_dates(limit=8)
        if dates_df is None or dates_df.empty:
            return {}
        dates_df = dates_df.copy()
        dates_df.index = [to_naive_ts(d) for d in dates_df.index]
        now = pd.Timestamp.now()
        past = dates_df[dates_df.index < now].sort_index(ascending=False)
        if past.empty:
            return {}
        last_row = past.iloc[0]
        reported_eps = last_row.get("Reported EPS", np.nan)
        eps_estimate = last_row.get("EPS Estimate", np.nan)

        # DELIBERATELY NOT using yfinance's own "Surprise(%)" column: its units
        # have changed across yfinance versions/data-source revisions -- some
        # return a fraction (e.g. 0.0968 = 9.68%), others already a percentage
        # (e.g. 13.15 = 13.15%) -- see ranaroussi/yfinance issues/PRs #2169,
        # #2181, #2365. Trusting it silently would make our surprise-based
        # flags either never fire or fire on the wrong scale depending on the
        # installed version, with no visible error. Computing it ourselves
        # from "Reported EPS" and "EPS Estimate" (both unambiguous
        # currency-per-share values) sidesteps that unit ambiguity entirely.
        #
        # Precision caveat: "Reported EPS"/"EPS Estimate" are themselves
        # displayed rounded to 2 decimals, so our back-calculated surprise %
        # is a close approximation (typically within a couple percentage
        # points of Yahoo's internally-precise figure), not an exact replica.
        # That's an acceptable tradeoff for a threshold-based screen (10%+
        # moves), and far safer than risking a 100x unit-scale error.
        surprise_pct = np.nan
        if pd.notna(reported_eps) and pd.notna(eps_estimate) and abs(eps_estimate) > 1e-6:
            surprise_pct = (reported_eps - eps_estimate) / abs(eps_estimate) * 100

        return {
            "last_earnings_date": past.index[0],
            "last_surprise_pct": surprise_pct,
            "last_reported_eps": reported_eps,
            "last_eps_estimate": eps_estimate,
        }
    except Exception as e:  # noqa: BLE001
        logger.info(f"Earnings surprise fetch failed for {symbol}: {e}")
        return {}


def get_post_earnings_reaction(daily_df: pd.DataFrame, earnings_date) -> float:
    """Immediate price reaction around the last earnings date (1 day pre -> 2 days post)."""
    if daily_df.empty or earnings_date is None:
        return float("nan")
    result = ev.analyze_event_reaction(daily_df, pd.Timestamp(earnings_date), pre_window=1, post_window=2)
    return result["return_pct"] if result else float("nan")


def classify_mismatch(row: pd.Series) -> tuple[str, float]:
    """
    Apply the four mismatch rules to one stock's combined valuation/earnings
    row. Returns (flag_description, severity_score). Multiple flags are
    joined with " | "; severity_score is a rough magnitude for sorting
    (larger = more pronounced mismatch), not a calibrated probability.
    """
    flags = []
    score = 0.0

    pe = row.get("trailing_pe")
    pe_dev = row.get("pe_vs_sector_pct")
    eps_growth = row.get("eps_growth_pct")
    post_return = row.get("post_earnings_return_pct")
    surprise = row.get("last_surprise_pct")

    if pd.notna(pe) and pe and pe > 0 and pd.notna(pe_dev) and pd.notna(eps_growth):
        if pe_dev > PE_RICH_THRESHOLD_PCT and eps_growth < WEAK_GROWTH_THRESHOLD_PCT:
            flags.append("Overvalued: Rich PE, Weak Earnings Growth")
            score += (pe_dev - PE_RICH_THRESHOLD_PCT) + (WEAK_GROWTH_THRESHOLD_PCT - eps_growth)
        elif pe_dev < PE_CHEAP_THRESHOLD_PCT and eps_growth > STRONG_GROWTH_THRESHOLD_PCT:
            underreacted = pd.isna(post_return) or abs(post_return) < MUTED_REACTION_THRESHOLD_PCT
            if underreacted:
                flags.append("Undervalued: Cheap PE, Strong Growth, Underreacted")
                score += abs(pe_dev - PE_CHEAP_THRESHOLD_PCT) + (eps_growth - STRONG_GROWTH_THRESHOLD_PCT)

    if pd.notna(surprise) and pd.notna(post_return):
        if surprise > BIG_SURPRISE_THRESHOLD_PCT and post_return < MUTED_REACTION_THRESHOLD_PCT:
            flags.append("Earnings Beat, Muted Price Reaction")
            score += (surprise - BIG_SURPRISE_THRESHOLD_PCT) + (MUTED_REACTION_THRESHOLD_PCT - post_return)
        elif surprise < -BIG_SURPRISE_THRESHOLD_PCT and post_return > -MUTED_REACTION_THRESHOLD_PCT:
            flags.append("Earnings Miss, No Selloff (Complacency Risk)")
            score += abs(surprise + BIG_SURPRISE_THRESHOLD_PCT) + (post_return + MUTED_REACTION_THRESHOLD_PCT)

    if not flags:
        return "No Mismatch Detected", 0.0
    return " | ".join(flags), round(score, 1)


def build_mismatch_table(symbol_rows: list) -> pd.DataFrame:
    """
    `symbol_rows` is a list of dicts, one per successfully-scanned stock,
    each containing at least: symbol, sector, trailing_pe, eps_growth_pct,
    last_surprise_pct, post_earnings_return_pct, last_earnings_date.
    Computes sector-relative PE deviation and applies the classifier.
    """
    if not symbol_rows:
        return pd.DataFrame()

    df = pd.DataFrame(symbol_rows)
    df["trailing_pe"] = pd.to_numeric(df["trailing_pe"], errors="coerce")

    sector_median = df.groupby("sector")["trailing_pe"].transform("median")
    sector_count = df.groupby("sector")["trailing_pe"].transform("count")
    df["sector_median_pe"] = sector_median
    df["pe_vs_sector_pct"] = np.where(
        (sector_median > 0) & (sector_count >= MIN_SECTOR_SAMPLE),
        (df["trailing_pe"] / sector_median - 1) * 100,
        np.nan,
    )

    results = df.apply(classify_mismatch, axis=1, result_type="expand")
    df["mismatch_flag"] = results[0]
    df["mismatch_score"] = results[1]

    return df.sort_values("mismatch_score", ascending=False).reset_index(drop=True)
