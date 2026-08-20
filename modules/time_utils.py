"""
modules/time_utils.py
======================
Centralized timezone-normalization helpers.

Root cause this module fixes:
    `yfinance` sometimes returns tz-aware indexes (e.g. dtype
    `datetime64[us, tzoffset(None, 19800)]` for IST) while other data paths
    (Kite Connect candles, `pd.Timestamp.now()`, macro event templates)
    produce tz-naive timestamps. Comparing a tz-aware and tz-naive
    timestamp/index raises `TypeError: Invalid comparison between
    dtype=datetime64[...] and Timestamp`.

    Rather than scattering ad-hoc `try/except (TypeError, AttributeError)`
    blocks (which don't reliably catch every tz-aware dtype variant), every
    module should route all datetime index/timestamp handling through the
    helpers below so the WHOLE app consistently works in tz-naive
    "wall-clock" time.
"""

from __future__ import annotations

import pandas as pd

APP_TIMEZONE = "Asia/Kolkata"


def to_naive_ts(value) -> pd.Timestamp:
    """
    Convert any timestamp-like value (str, datetime, pd.Timestamp, tz-aware
    or tz-naive) into a tz-naive pandas Timestamp. Safe to call on values
    that are already naive.
    """
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        # Convert the instant to the app's market timezone before dropping tz.
        # Simply stripping UTC would shift Indian market dates/times by 5h30m.
        ts = ts.tz_convert(APP_TIMEZONE).tz_localize(None)
    return ts


def ensure_naive_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a copy of `df` with a guaranteed tz-naive DatetimeIndex.
    No-op (returns df unchanged) if the index isn't a DatetimeIndex or
    is already tz-naive. Safe against any tz dtype variant (named zones,
    fixed UTC offsets, etc.) since it checks `.tz` directly rather than
    relying on exception types.
    """
    if df.empty or not isinstance(df.index, pd.DatetimeIndex):
        return df
    if df.index.tz is not None:
        df = df.copy()
        df.index = df.index.tz_convert(APP_TIMEZONE).tz_localize(None)
    return df
