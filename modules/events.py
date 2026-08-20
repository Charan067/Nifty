"""
modules/events.py
==================
Event Analysis Engine.

1. Upcoming events: pulled from yfinance's `Ticker.calendar` (earnings date)
   and `Ticker.get_earnings_dates()`, overlaid with macro calendar templates
   (RBI MPC, Fed FOMC, Union Budget) from config.py. This gives a best-effort
   "what's coming up" view without requiring a paid corporate-actions feed.

2. Past event reactions: given a list of historical event dates, measures
   the stock's price return, volume spike (RVOL), and ATR expansion in a
   window around each event, plus the India VIX level at the time --
   producing an evidence-based "how has this stock historically reacted"
   summary.

3. Expected impact modelling: uses the historical standard deviation of
   event-window returns to project an expected post-event price swing
   (i.e. "based on the last 8 earnings, this stock has moved +/-4.2% on
   average") -- a simple, transparent proxy for implied volatility when a
   live options-chain IV feed isn't available.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from config import MACRO_EVENT_TEMPLATES, SETTINGS, yf_ticker
from modules.volatility import relative_volume
from modules.indicators import atr as calc_atr
from modules.time_utils import to_naive_ts, ensure_naive_index

logger = logging.getLogger("events")


# --------------------------------------------------------------------------
# Upcoming events
# --------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def get_upcoming_company_events(symbol: str) -> pd.DataFrame:
    """
    Fetch upcoming company-specific events (earnings date, ex-dividend date)
    via yfinance. Returns a DataFrame: [date, event, type].
    """
    rows = []
    try:
        ticker = yf.Ticker(yf_ticker(symbol))

        # Earnings date(s)
        try:
            earnings = ticker.get_earnings_dates(limit=4)
            if earnings is not None and not earnings.empty:
                for dt in earnings.index:
                    dt_naive = to_naive_ts(dt)
                    if dt_naive >= pd.Timestamp.now() - timedelta(days=1):
                        rows.append({"date": dt_naive, "event": "Quarterly Earnings Release", "type": "Earnings"})
        except Exception as e:  # noqa: BLE001
            logger.info(f"No earnings-date data for {symbol}: {e}")

        # Calendar (next earnings + ex-dividend, format varies by yfinance version)
        try:
            cal = ticker.calendar
            ex_div = None
            if isinstance(cal, dict):
                ex_div = cal.get("Ex-Dividend Date")
            elif isinstance(cal, pd.DataFrame) and not cal.empty:
                # yfinance versions differ: some expose calendar fields as rows,
                # others as a one-column DataFrame.
                for key in ("Ex-Dividend Date", "Ex-Dividend"):
                    if key in cal.index:
                        ex_div = cal.loc[key].iloc[0] if hasattr(cal.loc[key], "iloc") else cal.loc[key]
                        break
                    if key in cal.columns:
                        ex_div = cal[key].iloc[0]
                        break
            if ex_div is not None and not pd.isna(ex_div):
                ex_div_ts = to_naive_ts(ex_div)
                if ex_div_ts >= pd.Timestamp.now() - timedelta(days=1):
                    rows.append({"date": ex_div_ts, "event": "Ex-Dividend Date", "type": "Corporate Action"})
        except Exception as e:  # noqa: BLE001
            logger.info(f"No calendar data for {symbol}: {e}")

    except Exception as e:  # noqa: BLE001
        logger.warning(f"Upcoming company events fetch failed for {symbol}: {e}")

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("date").reset_index(drop=True)
    return df


def get_upcoming_macro_events() -> pd.DataFrame:
    """
    Return only explicitly dated macro events. The old implementation projected
    RBI/Fed/CPI/VIX dates using arbitrary recurrence intervals; those dates were
    not real calendars and could be dangerously misleading. Undated macro events
    are omitted rather than fabricated.
    """
    rows = []
    now = pd.Timestamp.now()
    for template in MACRO_EVENT_TEMPLATES:
        for raw_date in template.get("dates", []):
            try:
                date = to_naive_ts(raw_date)
            except Exception:
                continue
            if date >= now - pd.Timedelta(days=1):
                rows.append({
                    "date": date,
                    "event": template["name"],
                    "type": template["type"],
                })
    if not rows:
        return pd.DataFrame(columns=["date", "event", "type"])
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def get_combined_upcoming_events(symbol: str) -> pd.DataFrame:
    """Merge company-specific + macro events into one sorted upcoming-events calendar."""
    company_df = get_upcoming_company_events(symbol)
    macro_df = get_upcoming_macro_events()
    combined = pd.concat([company_df, macro_df], ignore_index=True)
    if combined.empty:
        return combined
    combined = combined.sort_values("date").reset_index(drop=True)
    combined["days_away"] = (combined["date"] - pd.Timestamp.now()).dt.days
    return combined


# --------------------------------------------------------------------------
# Past event reaction analysis
# --------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def get_historical_earnings_dates(symbol: str, limit: int = 8) -> list:
    """Fetch the last `limit` historical earnings dates via yfinance."""
    try:
        ticker = yf.Ticker(yf_ticker(symbol))
        earnings = ticker.get_earnings_dates(limit=limit + 4)
        if earnings is None or earnings.empty:
            return []
        now = pd.Timestamp.now()
        past = [to_naive_ts(d) for d in earnings.index]
        past = [d for d in past if d < now]
        return sorted(past, reverse=True)[:limit]
    except Exception as e:  # noqa: BLE001
        logger.info(f"Historical earnings dates unavailable for {symbol}: {e}")
        return []


def analyze_event_reaction(
    price_df: pd.DataFrame,
    event_date: pd.Timestamp,
    pre_window: int = 3,
    post_window: int = 3,
) -> dict | None:
    """
    Measure the stock's reaction around a single historical event date:
        - Return from T-pre_window to T+post_window (close-to-close, %)
        - Volume spike (RVOL) on the event day / next trading day
        - ATR expansion: post-event ATR vs pre-event ATR

    `price_df` must be a Daily OHLCV DataFrame indexed by date, already
    enriched enough to compute RVOL/ATR (i.e. raw OHLCV is enough; this
    function computes RVOL/ATR internally on demand).
    """
    if price_df.empty:
        return None

    # Defensive normalization: guarantee both the index and the event date
    # are tz-naive before comparing, regardless of what the caller passed in
    # (yfinance/Kite dtype variants differ across versions/environments).
    price_df = ensure_naive_index(price_df)
    event_date = to_naive_ts(event_date)

    idx = price_df.index
    # Find nearest trading day on/after the event date
    future_idx = idx[idx >= event_date]
    if future_idx.empty:
        return None
    event_loc = idx.get_loc(future_idx[0])

    pre_loc = max(0, event_loc - pre_window)
    post_loc = min(len(idx) - 1, event_loc + post_window)
    if post_loc <= pre_loc:
        return None

    pre_price = price_df["close"].iloc[pre_loc]
    post_price = price_df["close"].iloc[post_loc]
    event_price = price_df["close"].iloc[event_loc]
    return_pct = (post_price - pre_price) / pre_price * 100 if pre_price else np.nan

    # Volume spike around event
    if "volume" in price_df.columns:
        rvol_series = relative_volume(price_df["volume"], period=20)
        event_rvol = float(rvol_series.iloc[event_loc]) if event_loc < len(rvol_series) else np.nan
    else:
        event_rvol = np.nan

    # ATR expansion (post-event 5-bar avg ATR vs pre-event 5-bar avg ATR)
    atr_expansion = np.nan
    if {"high", "low", "close"}.issubset(price_df.columns) and len(price_df) > 20:
        atr_series = calc_atr(price_df, 14)
        pre_atr = atr_series.iloc[max(0, event_loc - 5):event_loc].mean()
        post_atr = atr_series.iloc[event_loc:min(len(atr_series), event_loc + 5)].mean()
        if pre_atr and not np.isnan(pre_atr) and pre_atr != 0:
            atr_expansion = (post_atr - pre_atr) / pre_atr * 100

    return {
        "event_date": idx[event_loc],
        "pre_event_price": pre_price,
        "post_event_price": post_price,
        "event_day_price": event_price,
        "return_pct": return_pct,
        "event_day_rvol": event_rvol,
        "atr_expansion_pct": atr_expansion,
    }


def build_event_reaction_history(
    price_df: pd.DataFrame,
    event_dates: list,
    pre_window: int = 3,
    post_window: int = 3,
) -> pd.DataFrame:
    """Run `analyze_event_reaction` across a list of historical event dates."""
    results = []
    for ed in event_dates:
        r = analyze_event_reaction(price_df, pd.Timestamp(ed), pre_window, post_window)
        if r:
            results.append(r)
    return pd.DataFrame(results)


def expected_post_event_swing(reaction_history: pd.DataFrame) -> dict:
    """
    Given a DataFrame of past event reactions (output of
    `build_event_reaction_history`), compute the expected magnitude of the
    NEXT event's price swing using the historical standard deviation of
    returns -- a simple, transparent proxy for "implied volatility".
    """
    if reaction_history.empty or "return_pct" not in reaction_history.columns:
        return {"expected_move_pct": np.nan, "avg_return_pct": np.nan, "std_return_pct": np.nan,
                "hit_rate_positive": np.nan, "sample_size": 0}

    returns = reaction_history["return_pct"].dropna()
    if returns.empty:
        return {"expected_move_pct": np.nan, "avg_return_pct": np.nan, "std_return_pct": np.nan,
                "hit_rate_positive": np.nan, "sample_size": 0}

    avg_return = returns.mean()
    std_return = returns.std()
    hit_rate = (returns > 0).mean() * 100

    return {
        "expected_move_pct": std_return,   # 1-sigma expected swing magnitude
        "avg_return_pct": avg_return,
        "std_return_pct": std_return,
        "hit_rate_positive": hit_rate,
        "sample_size": len(returns),
    }


def vix_correlation(price_df: pd.DataFrame, vix_df: pd.DataFrame) -> float:
    """
    Correlation between the stock's daily returns and India VIX daily
    changes -- helps contextualize how sensitive the stock is to broad
    market-fear spikes (useful during RBI/Fed/Budget event windows).
    """
    if price_df.empty or vix_df.empty:
        return float("nan")
    price_df = ensure_naive_index(price_df)
    vix_df = ensure_naive_index(vix_df)
    stock_returns = price_df["close"].pct_change().dropna()
    vix_changes = vix_df["vix_close"].pct_change().dropna()
    aligned = pd.concat([stock_returns, vix_changes], axis=1, join="inner").dropna()
    if len(aligned) < 20:
        return float("nan")
    aligned.columns = ["stock", "vix"]
    return float(aligned["stock"].corr(aligned["vix"]))
