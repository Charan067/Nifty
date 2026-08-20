"""
modules/earnings_estimates.py
==============================
Upcoming-results calendar enriched with analyst *expected* financials
(EPS, revenue/sales, and an approximated net profit), plus a sector-level
roll-up ("which sectors does the Street expect to grow fastest").

DATA SOURCE & HONESTY NOTE: all figures here are *sell-side analyst
consensus estimates* sourced via `yfinance` (Yahoo Finance's aggregated
analyst estimates), not Claude/this app's own forecasts, and not
guaranteed outcomes. Where yfinance doesn't directly expose a figure
(e.g. net profit), it is *derived* (EPS estimate x shares outstanding)
and clearly labeled "(derived)" so it isn't mistaken for a reported
company figure. Coverage varies by stock -- smaller/less-covered names
may have partial or missing estimates.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from config import SETTINGS, yf_ticker
from modules.time_utils import to_naive_ts

logger = logging.getLogger("earnings_estimates")


@st.cache_data(ttl=SETTINGS.ESTIMATES_CACHE_TTL, show_spinner=False)
def get_stock_estimate(symbol: str, sector: str) -> dict | None:
    """
    Fetch the next-earnings date plus consensus EPS/revenue estimates for
    one stock. Returns None if no usable earnings-date data is available
    at all (estimate sub-fields may still individually be NaN/unavailable).
    """
    try:
        ticker = yf.Ticker(yf_ticker(symbol))

        # --- Next earnings date + EPS estimate (from the earnings-dates table) ---
        # Also separately surface the most recent PAST date whose "Reported EPS" is
        # already populated -- that's a results-just-announced flag (today or the last
        # few sessions), distinct from the next purely-estimated upcoming date.
        next_date, eps_estimate, eps_growth_hint = None, np.nan, np.nan
        last_reported_date, last_reported_eps, last_reported_surprise_pct = None, np.nan, np.nan
        try:
            dates_df = ticker.get_earnings_dates(limit=12)
            if dates_df is not None and not dates_df.empty:
                now = pd.Timestamp.now()
                today = now.normalize()
                dates_df = dates_df.copy()
                dates_df.index = [to_naive_ts(d) for d in dates_df.index]
                dates_df = dates_df.sort_index()

                # Already-reported rows: date has passed (or is today) AND "Reported EPS"
                # is a real number (yfinance leaves it NaN until the company has actually
                # reported, even same-day, so this can't mistake a same-day-but-not-yet-out
                # result for a reported one).
                reported = dates_df[
                    (dates_df.index <= now) & dates_df.get("Reported EPS", pd.Series(dtype=float)).notna()
                ]
                if not reported.empty:
                    reported = reported.sort_index()
                    last_reported_date = reported.index[-1]
                    last_reported_eps = reported.iloc[-1].get("Reported EPS", np.nan)
                    last_reported_surprise_pct = reported.iloc[-1].get("Surprise(%)", np.nan)
                    if pd.notna(last_reported_surprise_pct):
                        last_reported_surprise_pct = float(last_reported_surprise_pct) * 100

                # Next upcoming (still-estimated, not yet reported) date, including today
                # if today's slot hasn't actually reported yet.
                future = dates_df[
                    (dates_df.index >= today) & dates_df.get("Reported EPS", pd.Series(dtype=float)).isna()
                ]
                if not future.empty:
                    future = future.sort_index()
                    next_date = future.index[0]
                    eps_estimate = future.iloc[0].get("EPS Estimate", np.nan)
        except Exception as e:  # noqa: BLE001
            logger.info(f"Earnings-date fetch failed for {symbol}: {e}")

        # --- Revenue estimate (analyst consensus) ---
        revenue_avg, revenue_growth_pct, num_analysts_rev = np.nan, np.nan, np.nan
        try:
            rev_est = ticker.revenue_estimate
            if rev_est is not None and not rev_est.empty and "0q" in rev_est.index:
                row = rev_est.loc["0q"]
                revenue_avg = row.get("avg", np.nan)
                revenue_growth_pct = row.get("growth", np.nan)
                if pd.notna(revenue_growth_pct):
                    revenue_growth_pct = float(revenue_growth_pct) * 100
                num_analysts_rev = row.get("numberOfAnalysts", np.nan)
        except Exception as e:  # noqa: BLE001
            logger.info(f"Revenue estimate fetch failed for {symbol}: {e}")

        # --- EPS estimate / growth (analyst consensus, current quarter) ---
        eps_growth_pct, num_analysts_eps = np.nan, np.nan
        try:
            eps_est_df = ticker.earnings_estimate
            if eps_est_df is not None and not eps_est_df.empty and "0q" in eps_est_df.index:
                row = eps_est_df.loc["0q"]
                if pd.isna(eps_estimate):
                    eps_estimate = row.get("avg", np.nan)
                eps_growth_pct = row.get("growth", np.nan)
                if pd.notna(eps_growth_pct):
                    eps_growth_pct = float(eps_growth_pct) * 100
                num_analysts_eps = row.get("numberOfAnalysts", np.nan)
        except Exception as e:  # noqa: BLE001
            logger.info(f"EPS estimate fetch failed for {symbol}: {e}")

        # --- Derived net profit estimate = EPS estimate x shares outstanding ---
        net_profit_estimate = np.nan
        try:
            shares_out = ticker.fast_info.get("shares", np.nan) if hasattr(ticker, "fast_info") else np.nan
            if pd.notna(eps_estimate) and pd.notna(shares_out) and shares_out:
                net_profit_estimate = float(eps_estimate) * float(shares_out)
        except Exception as e:  # noqa: BLE001
            logger.info(f"Shares-outstanding fetch failed for {symbol}: {e}")

        if (next_date is None and last_reported_date is None
                and pd.isna(eps_estimate) and pd.isna(revenue_avg)):
            return None

        today = pd.Timestamp.now().normalize()
        reported_today = last_reported_date is not None and last_reported_date.normalize() == today

        return {
            "symbol": symbol,
            "sector": sector,
            "next_earnings_date": next_date,
            "days_to_earnings": (next_date - pd.Timestamp.now()).days if next_date is not None else None,
            "eps_estimate": eps_estimate,
            "eps_growth_pct": eps_growth_pct,
            "num_analysts_eps": num_analysts_eps,
            "revenue_estimate": revenue_avg,
            "revenue_growth_pct": revenue_growth_pct,
            "num_analysts_revenue": num_analysts_rev,
            "net_profit_estimate_derived": net_profit_estimate,
            # Results-just-announced fields (None/NaN if nothing reported in this window)
            "last_reported_date": last_reported_date,
            "last_reported_eps": last_reported_eps,
            "last_reported_surprise_pct": last_reported_surprise_pct,
            "reported_today": reported_today,
        }
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Estimate fetch failed entirely for {symbol}: {e}")
        return None


def sector_expectations(estimates_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate expected revenue/EPS growth by sector -- a quick "which
    sectors does the Street expect to outperform this results season" view.
    """
    if estimates_df.empty:
        return pd.DataFrame()
    grouped = estimates_df.groupby("sector").agg(
        num_stocks_covered=("symbol", "count"),
        avg_revenue_growth_pct=("revenue_growth_pct", "mean"),
        avg_eps_growth_pct=("eps_growth_pct", "mean"),
    ).reset_index()
    grouped = grouped.sort_values("avg_eps_growth_pct", ascending=False).reset_index(drop=True)
    return grouped
