"""
modules/data_fetcher.py
========================
Unified data-access layer. Every function here tries the authenticated
Kite Connect session first (live, tick-accurate data). If Kite is not
authenticated (e.g. user hasn't entered API credentials yet, or a session
expired), it transparently falls back to `yfinance` delayed data so the
dashboard remains usable in a "demo mode" -- this is important for a
production app since Kite sessions expire daily and users need visibility
even before they authenticate.

All public functions are Streamlit-cached with sensible TTLs to respect
Kite's rate limits (3 req/sec, 3000 req/day on historical API).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from config import INTERVAL_MAP, HISTORY_LOOKBACK_DAYS, SETTINGS, yf_ticker, FNO_INDICES
from modules import kite_client as kc
from modules.time_utils import ensure_naive_index, to_naive_ts

logger = logging.getLogger("data_fetcher")


def get_best_bid_ask(quote: dict) -> tuple:
    """
    Extract the best (top-of-book) bid and ask price from a Kite quote's
    market depth, for realistic BUY-at-ask / SELL-at-bid order simulation.
    Returns (best_bid, best_ask), either of which is None if depth is
    unavailable (e.g. yfinance demo-mode quotes carry no depth data).
    """
    depth = quote.get("depth") or {}
    buy_levels = depth.get("buy") or []
    sell_levels = depth.get("sell") or []
    best_bid = buy_levels[0]["price"] if buy_levels and buy_levels[0].get("price") else None
    best_ask = sell_levels[0]["price"] if sell_levels and sell_levels[0].get("price") else None
    return best_bid, best_ask


# --------------------------------------------------------------------------
# Historical OHLCV (multi-timeframe)
# --------------------------------------------------------------------------
@st.cache_data(ttl=SETTINGS.HISTORICAL_CACHE_TTL, show_spinner=False)
def get_historical_candles(symbol: str, timeframe: str, use_kite: bool) -> pd.DataFrame:
    """
    Fetch historical OHLCV candles for `symbol` at the given `timeframe`
    ('1 Minute', '5 Minute', '15 Minute', '1 Hour', 'Daily', 'Weekly').

    Tries Kite Connect first when `use_kite=True` and a session is active;
    falls back to yfinance otherwise. Returns a DataFrame indexed by
    datetime with columns: open, high, low, close, volume.
    """
    df = pd.DataFrame()

    if use_kite and kc.is_authenticated():
        token = kc.resolve_instrument_token(symbol)
        if token is not None:
            lookback = HISTORY_LOOKBACK_DAYS.get(timeframe, 365)
            to_date = to_naive_ts(pd.Timestamp.now(tz="Asia/Kolkata"))
            from_date = to_date - timedelta(days=lookback)
            interval = INTERVAL_MAP.get(timeframe, "day")
            df = kc.fetch_historical(token, from_date, to_date, interval)
            df = ensure_naive_index(df)

    if df.empty:
        # yfinance fallback (delayed data, ~15 min lag)
        df = _yfinance_fallback(symbol, timeframe)

    return df


def _yfinance_fallback(symbol: str, timeframe: str) -> pd.DataFrame:
    """Map our timeframe vocabulary to yfinance's period/interval and fetch."""
    yf_interval_map = {
        "1 Minute": ("5d", "1m"),
        "5 Minute": ("1mo", "5m"),
        "15 Minute": ("2mo", "15m"),
        "1 Hour": ("6mo", "60m"),
        "Daily": ("3y", "1d"),
        "Weekly": ("5y", "1wk"),
    }
    period, interval = yf_interval_map.get(timeframe, ("2y", "1d"))
    try:
        ticker = yf.Ticker(yf_ticker(symbol))
        hist = ticker.history(period=period, interval=interval, auto_adjust=False)
        if hist.empty:
            return pd.DataFrame()
        hist = hist.rename(columns={
            "Open": "open", "High": "high", "Low": "low",
            "Close": "close", "Volume": "volume",
        })[["open", "high", "low", "close", "volume"]]
        hist.index.name = "date"
        # yfinance's index dtype can be tz-aware (named zone or fixed offset,
        # e.g. IST +05:30) depending on version/exchange -- always normalize
        # to tz-naive so downstream comparisons against pd.Timestamp.now()
        # and Kite's naive timestamps never raise a dtype mismatch.
        hist = ensure_naive_index(hist)
        return hist
    except Exception as e:  # noqa: BLE001
        logger.warning(f"yfinance fallback failed for {symbol} ({timeframe}): {e}")
        return pd.DataFrame()


# --------------------------------------------------------------------------
# Live quote / CMP / market depth
# --------------------------------------------------------------------------
@st.cache_data(ttl=SETTINGS.QUOTE_CACHE_TTL, show_spinner=False)
def get_live_quote(symbol: str, use_kite: bool) -> dict:
    """
    Return a normalized live-quote dict:
        {cmp, open, high, low, close(prev), volume, change, pct_change,
         depth: {buy: [...], sell: [...]}, source: 'kite'|'yfinance'}
    """
    if use_kite and kc.is_authenticated():
        raw = kc.fetch_quote([symbol])
        key = f"NSE:{symbol}"
        if raw and key in raw:
            q = raw[key]
            ohlc = q.get("ohlc", {})
            prev_close = ohlc.get("close", 0) or 1
            cmp_ = q.get("last_price", 0)
            change = cmp_ - prev_close
            pct = (change / prev_close * 100) if prev_close else 0.0
            return {
                "cmp": cmp_, "open": ohlc.get("open", 0), "high": ohlc.get("high", 0),
                "low": ohlc.get("low", 0), "prev_close": prev_close,
                "volume": q.get("volume", 0), "change": change, "pct_change": pct,
                "depth": q.get("depth", {}), "source": "kite",
                "oi": q.get("oi", None), "avg_price": q.get("average_price", None),
            }

    # Fallback: yfinance
    try:
        ticker = yf.Ticker(yf_ticker(symbol))
        fi = ticker.fast_info
        cmp_ = float(fi.get("lastPrice", np.nan))
        prev_close = float(fi.get("previousClose", np.nan))
        change = cmp_ - prev_close if not np.isnan(cmp_) and not np.isnan(prev_close) else 0
        pct = (change / prev_close * 100) if prev_close else 0.0
        return {
            "cmp": cmp_, "open": float(fi.get("open", np.nan)),
            "high": float(fi.get("dayHigh", np.nan)), "low": float(fi.get("dayLow", np.nan)),
            "prev_close": prev_close, "volume": int(fi.get("lastVolume", 0) or 0),
            "change": change, "pct_change": pct, "depth": {}, "source": "yfinance",
            "oi": None, "avg_price": None,
        }
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Live quote fetch failed for {symbol}: {e}")
        return {
            "cmp": 0, "open": 0, "high": 0, "low": 0, "prev_close": 0,
            "volume": 0, "change": 0, "pct_change": 0, "depth": {}, "source": "unavailable",
            "oi": None, "avg_price": None,
        }


@st.cache_data(ttl=SETTINGS.QUOTE_CACHE_TTL, show_spinner=False)
def get_index_spot_quote(index_symbol: str, use_kite: bool) -> dict:
    """
    Live spot quote for an F&O INDEX underlying (NIFTY, BANKNIFTY, FINNIFTY,
    MIDCPNIFTY, SENSEX, BANKEX) -- these aren't tradable equity instruments,
    so they need their own lookup path (`config.FNO_INDICES`) rather than
    `kite_client.resolve_instrument_token`. Same normalized shape as
    `get_live_quote` (cmp/open/high/low/prev_close/change/pct_change/source).
    """
    info = FNO_INDICES.get(index_symbol)
    if info is None:
        return {"cmp": 0, "open": 0, "high": 0, "low": 0, "prev_close": 0, "volume": 0,
                "change": 0, "pct_change": 0, "depth": {}, "source": "unavailable"}

    if use_kite and kc.is_authenticated():
        kite = kc.get_kite_client()
        if kite is not None:
            try:
                raw = kc._with_retry(kite.quote, [info["kite_quote_key"]])
                q = raw.get(info["kite_quote_key"])
                if q:
                    ohlc = q.get("ohlc", {})
                    prev_close = ohlc.get("close", 0) or 1
                    cmp_ = q.get("last_price", 0)
                    change = cmp_ - prev_close
                    pct = (change / prev_close * 100) if prev_close else 0.0
                    return {
                        "cmp": cmp_, "open": ohlc.get("open", 0), "high": ohlc.get("high", 0),
                        "low": ohlc.get("low", 0), "prev_close": prev_close, "volume": 0,
                        "change": change, "pct_change": pct, "depth": {}, "source": "kite",
                    }
            except kc.KiteClientError as e:
                logger.warning(f"Index spot quote (Kite) failed for {index_symbol}: {e}")

    # yfinance fallback
    try:
        ticker = yf.Ticker(info["yf_ticker"])
        fi = ticker.fast_info
        cmp_ = float(fi.get("lastPrice", np.nan))
        prev_close = float(fi.get("previousClose", np.nan))
        change = cmp_ - prev_close if not np.isnan(cmp_) and not np.isnan(prev_close) else 0
        pct = (change / prev_close * 100) if prev_close else 0.0
        return {
            "cmp": cmp_, "open": float(fi.get("open", np.nan)), "high": float(fi.get("dayHigh", np.nan)),
            "low": float(fi.get("dayLow", np.nan)), "prev_close": prev_close, "volume": 0,
            "change": change, "pct_change": pct, "depth": {}, "source": "yfinance",
        }
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Index spot quote (yfinance) failed for {index_symbol}: {e}")
        return {"cmp": 0, "open": 0, "high": 0, "low": 0, "prev_close": 0, "volume": 0,
                "change": 0, "pct_change": 0, "depth": {}, "source": "unavailable"}


# --------------------------------------------------------------------------
# Benchmark data (for Beta calculation)
# --------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def get_benchmark_returns(period: str = "2y") -> pd.Series:
    """Daily returns of the Nifty 50 index, used as the market factor for Beta."""
    try:
        idx = yf.Ticker(SETTINGS.NIFTY_BENCHMARK_SYMBOL)
        hist = idx.history(period=period, interval="1d")
        return hist["Close"].pct_change().dropna()
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Benchmark fetch failed: {e}")
        return pd.Series(dtype=float)


@st.cache_data(ttl=900, show_spinner=False)
def get_india_vix() -> Optional[float]:
    """Latest India VIX close, used to correlate event-driven volatility."""
    try:
        vix = yf.Ticker(SETTINGS.INDIA_VIX_YF_TICKER)
        hist = vix.history(period="5d", interval="1d")
        if hist.empty:
            return None
        return float(hist["Close"].iloc[-1])
    except Exception as e:  # noqa: BLE001
        logger.warning(f"India VIX fetch failed: {e}")
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def get_india_vix_history(period: str = "1y") -> pd.DataFrame:
    """Historical India VIX series, used for event-window volatility overlays."""
    try:
        vix = yf.Ticker(SETTINGS.INDIA_VIX_YF_TICKER)
        hist = vix.history(period=period, interval="1d")
        if hist.empty:
            return pd.DataFrame()
        hist = ensure_naive_index(hist)
        return hist[["Close"]].rename(columns={"Close": "vix_close"})
    except Exception as e:  # noqa: BLE001
        logger.warning(f"India VIX history fetch failed: {e}")
        return pd.DataFrame()
