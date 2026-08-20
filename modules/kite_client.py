"""
modules/kite_client.py
=======================
Thin, resilient wrapper around `kiteconnect.KiteConnect`.

Responsibilities
-----------------
1. Session lifecycle: build login URL, exchange `request_token` for an
   `access_token`, and cache the authenticated client in `st.session_state`.
2. Instrument master caching: Kite's historical/quote APIs key off
   integer `instrument_token`s, not trading symbols. We download the
   instrument dump once per session and cache a symbol -> token map.
3. Defensive wrappers around every network call with:
      - Exponential backoff retry on rate-limit / network errors
      - Graceful degradation (returns None / empty DataFrame + logs reason)
   so the rest of the app never crashes on a transient Kite API hiccup.

This module intentionally has ZERO Streamlit UI code beyond `st.session_state`
usage, so it can be unit-tested independently of the dashboard.
"""

from __future__ import annotations

import time
import logging
from typing import Optional

import pandas as pd
import streamlit as st

try:
    from kiteconnect import KiteConnect
    from kiteconnect.exceptions import (
        KiteException, TokenException, NetworkException,
        DataException, InputException, GeneralException,
    )
    KITE_AVAILABLE = True
except ImportError:
    # Allows the rest of the app (and demo/offline mode) to import cleanly
    # even if `kiteconnect` isn't installed yet.
    KITE_AVAILABLE = False
    KiteException = TokenException = NetworkException = Exception
    DataException = InputException = GeneralException = Exception

logger = logging.getLogger("kite_client")
logging.basicConfig(level=logging.INFO)

MAX_RETRIES = 3
BACKOFF_BASE_SECONDS = 1.5


class KiteClientError(Exception):
    """Raised for any unrecoverable Kite Connect failure surfaced to the UI."""


def _with_retry(fn, *args, **kwargs):
    """
    Call `fn` with exponential backoff on transient errors.
    Re-raises immediately on auth failures (no point retrying a bad token).
    """
    last_exc = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return fn(*args, **kwargs)
        except TokenException as e:
            # Access token expired / invalid -> not retryable, surface immediately
            raise KiteClientError(
                "Your Kite access token has expired or is invalid. "
                "Please re-authenticate using a fresh request_token."
            ) from e
        except (NetworkException, DataException, GeneralException) as e:
            last_exc = e
            wait = BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))
            logger.warning(f"Kite API transient error (attempt {attempt}/{MAX_RETRIES}): {e}. "
                            f"Retrying in {wait:.1f}s...")
            time.sleep(wait)
        except InputException as e:
            raise KiteClientError(f"Invalid request sent to Kite API: {e}") from e
        except Exception as e:  # noqa: BLE001 - last-resort catch-all for API robustness
            last_exc = e
            wait = BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))
            logger.warning(f"Unexpected error (attempt {attempt}/{MAX_RETRIES}): {e}. Retrying...")
            time.sleep(wait)
    raise KiteClientError(f"Kite API call failed after {MAX_RETRIES} retries: {last_exc}")


def get_login_url(api_key: str) -> str:
    """Build the Kite Connect login URL for the user to authenticate in-browser."""
    if not KITE_AVAILABLE:
        return "https://kite.trade/connect/login?api_key=" + api_key
    kite = KiteConnect(api_key=api_key)
    return kite.login_url()


def create_session(api_key: str, api_secret: str, request_token: str) -> Optional[dict]:
    """
    Exchange a one-time `request_token` (obtained after the user logs in via
    `get_login_url`) for a persistent `access_token`.

    Returns a dict with session info (incl. access_token) or None on failure.
    Any failure is surfaced to the caller via st.error for immediate visibility.
    """
    if not KITE_AVAILABLE:
        st.error("`kiteconnect` package is not installed. Run: pip install kiteconnect")
        return None
    try:
        kite = KiteConnect(api_key=api_key)
        session_data = _with_retry(kite.generate_session, request_token, api_secret=api_secret)
        return session_data
    except KiteClientError as e:
        st.error(f"Authentication failed: {e}")
        return None
    except Exception as e:  # noqa: BLE001
        st.error(f"Unexpected authentication error: {e}")
        return None


def get_kite_client() -> Optional["KiteConnect"]:
    """
    Return an authenticated KiteConnect instance built from credentials
    stashed in st.session_state, or None if not yet authenticated.
    """
    if not KITE_AVAILABLE:
        return None
    api_key = st.session_state.get("kite_api_key")
    access_token = st.session_state.get("kite_access_token")
    if not api_key or not access_token:
        return None
    kite = KiteConnect(api_key=api_key)
    kite.set_access_token(access_token)
    return kite


@st.cache_data(ttl=3600 * 6, show_spinner=False)
def _load_instrument_dump(_kite_key: str, exchange: str = "NSE") -> pd.DataFrame:
    """
    Download and cache the full instrument master for an exchange.
    Cached for 6 hours (instrument tokens rarely change intraday).
    The `_kite_key` param (prefixed with underscore) is only used to key the
    Streamlit cache per-API-key/session; it is not passed to the API call.
    """
    kite = get_kite_client()
    if kite is None:
        return pd.DataFrame()
    try:
        instruments = _with_retry(kite.instruments, exchange)
        return pd.DataFrame(instruments)
    except KiteClientError as e:
        logger.error(f"Failed to load instrument dump: {e}")
        return pd.DataFrame()


def resolve_instrument_token(symbol: str, exchange: str = "NSE") -> Optional[int]:
    """Resolve an NSE trading symbol (e.g. 'RELIANCE') to its instrument_token."""
    api_key = st.session_state.get("kite_api_key", "unauthenticated")
    df = _load_instrument_dump(api_key, exchange)
    if df.empty:
        return None
    match = df[(df["tradingsymbol"] == symbol) & (df["segment"] == f"{exchange}")]
    if match.empty:
        match = df[df["tradingsymbol"] == symbol]
    if match.empty:
        return None
    return int(match.iloc[0]["instrument_token"])


def fetch_quote(symbols: list[str], exchange: str = "NSE") -> dict:
    """
    Fetch live quotes (CMP, OHLC, volume, market depth) for a list of symbols.
    Returns a dict keyed by 'EXCHANGE:SYMBOL' -> quote payload, or {} on failure.
    """
    kite = get_kite_client()
    if kite is None:
        return {}
    keys = [f"{exchange}:{s}" for s in symbols]
    try:
        return _with_retry(kite.quote, keys)
    except KiteClientError as e:
        logger.error(f"fetch_quote failed: {e}")
        return {}


def fetch_ohlc(symbols: list[str], exchange: str = "NSE") -> dict:
    """Lightweight OHLC + last price fetch (cheaper than full quote())."""
    kite = get_kite_client()
    if kite is None:
        return {}
    keys = [f"{exchange}:{s}" for s in symbols]
    try:
        return _with_retry(kite.ohlc, keys)
    except KiteClientError as e:
        logger.error(f"fetch_ohlc failed: {e}")
        return {}


def fetch_historical(
    instrument_token: int,
    from_date,
    to_date,
    interval: str,
    continuous: bool = False,
) -> pd.DataFrame:
    """
    Fetch historical candles and return as a clean pandas DataFrame with
    columns: date, open, high, low, close, volume (indexed by date).
    """
    kite = get_kite_client()
    if kite is None or instrument_token is None:
        return pd.DataFrame()
    try:
        data = _with_retry(
            kite.historical_data,
            instrument_token, from_date, to_date, interval, continuous,
        )
        df = pd.DataFrame(data)
        if df.empty:
            return df
        df["date"] = pd.to_datetime(df["date"])
        df.set_index("date", inplace=True)
        return df
    except KiteClientError as e:
        logger.error(f"fetch_historical failed for token={instrument_token}: {e}")
        return pd.DataFrame()


def is_authenticated() -> bool:
    return bool(st.session_state.get("kite_access_token"))
