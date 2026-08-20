"""
modules/indicators.py
======================
Pure pandas/numpy implementations of technical indicators. No external TA
library dependency (keeps deployment lightweight and avoids TA-Lib's C
build headaches). All functions accept/return pandas Series or DataFrames
and are safe against short/insufficient data (return NaNs rather than raise).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# Trend: EMA / SMA
# --------------------------------------------------------------------------
def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=period).mean()


# --------------------------------------------------------------------------
# Momentum: RSI
# --------------------------------------------------------------------------
def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder-style RSI. Insufficient history remains NaN; flat data is neutral (50)."""
    delta = pd.to_numeric(series, errors="coerce").diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    # If losses are zero but gains exist RSI=100; if gains are zero but losses
    # exist RSI=0. Only a genuinely flat window is neutral at 50.
    out = out.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    out = out.mask((avg_gain == 0) & (avg_loss > 0), 0.0)
    out = out.mask((avg_gain == 0) & (avg_loss == 0) & avg_gain.notna(), 50.0)
    return out


# --------------------------------------------------------------------------
# Momentum: MACD
# --------------------------------------------------------------------------
def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    ema_fast = ema(series, fast)
    ema_slow = ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    histogram = macd_line - signal_line
    return pd.DataFrame({"macd": macd_line, "signal": signal_line, "histogram": histogram})


# --------------------------------------------------------------------------
# Volatility: Bollinger Bands
# --------------------------------------------------------------------------
def bollinger_bands(series: pd.Series, period: int = 20, std_mult: float = 2.0) -> pd.DataFrame:
    mid = sma(series, period)
    std = series.rolling(window=period, min_periods=period).std()
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    bandwidth = (upper - lower) / mid.replace(0, np.nan)
    return pd.DataFrame({"bb_mid": mid, "bb_upper": upper, "bb_lower": lower, "bb_bandwidth": bandwidth})


# --------------------------------------------------------------------------
# Volatility: ATR (Average True Range)
# --------------------------------------------------------------------------
def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """`df` must have columns: high, low, close."""
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


# --------------------------------------------------------------------------
# Trend Strength: ADX (Average Directional Index, Wilder's method)
# --------------------------------------------------------------------------
def adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    `df` must have columns: high, low, close. Returns a DataFrame with
    columns: plus_di, minus_di, adx. ADX measures TREND STRENGTH
    (0-100, higher = stronger trend) regardless of direction; +DI/-DI show
    which direction is dominant. Classic reading: ADX > 25 = trending,
    < 20 = ranging/choppy -- useful context for whether momentum signals
    (RSI, MACD) are likely to actually follow through.
    """
    high, low, close = df["high"], df["low"], df["close"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr = pd.concat([
        high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr_smoothed = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(
        alpha=1 / period, min_periods=period, adjust=False).mean() / atr_smoothed.replace(0, np.nan)
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(
        alpha=1 / period, min_periods=period, adjust=False).mean() / atr_smoothed.replace(0, np.nan)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_line = dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return pd.DataFrame({"plus_di": plus_di, "minus_di": minus_di, "adx": adx_line})


# --------------------------------------------------------------------------
# Volume Confirmation: OBV (On-Balance Volume)
# --------------------------------------------------------------------------
def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """
    Cumulative volume-flow indicator: adds the day's volume when price
    closes up, subtracts it when price closes down. The RAW cumulative
    level isn't comparable across stocks (scale depends on total volume
    history) -- callers should use its recent SLOPE/momentum (e.g. OBV's
    own rate of change over N days) as the actual signal, not the level.
    """
    direction = np.sign(close.diff()).fillna(0)
    return (direction * volume).cumsum()


# --------------------------------------------------------------------------
# Trend/Support-Resistance: Classic Pivot Points
# --------------------------------------------------------------------------
def pivot_points(high: float, low: float, close: float) -> dict:
    """Classic floor-trader pivot points from the prior period's H/L/C."""
    pivot = (high + low + close) / 3
    r1 = 2 * pivot - low
    s1 = 2 * pivot - high
    r2 = pivot + (high - low)
    s2 = pivot - (high - low)
    r3 = high + 2 * (pivot - low)
    s3 = low - 2 * (high - pivot)
    return {"pivot": pivot, "r1": r1, "r2": r2, "r3": r3, "s1": s1, "s2": s2, "s3": s3}


# --------------------------------------------------------------------------
# Trend: Supertrend
# --------------------------------------------------------------------------
def supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    """
    Standard Supertrend implementation. Rows before the first valid ATR remain
    NaN instead of being forced bearish; this avoids the common initialization
    bug where NaN bands permanently lock the direction to -1.
    """
    required = {"high", "low", "close"}
    if not required.issubset(df.columns) or df.empty:
        return pd.DataFrame({"supertrend": np.nan, "direction": np.nan}, index=df.index)

    high, low, close = df["high"], df["low"], df["close"]
    atr_val = atr(df, period)
    hl2 = (high + low) / 2.0
    basic_upper = hl2 + multiplier * atr_val
    basic_lower = hl2 - multiplier * atr_val

    final_upper = pd.Series(np.nan, index=df.index, dtype=float)
    final_lower = pd.Series(np.nan, index=df.index, dtype=float)
    line = pd.Series(np.nan, index=df.index, dtype=float)
    direction = pd.Series(np.nan, index=df.index, dtype=float)

    for i in range(len(df)):
        if pd.isna(atr_val.iloc[i]):
            continue

        if i == 0 or pd.isna(final_upper.iloc[i - 1]):
            final_upper.iloc[i] = basic_upper.iloc[i]
            final_lower.iloc[i] = basic_lower.iloc[i]
            direction.iloc[i] = 1.0 if close.iloc[i] >= hl2.iloc[i] else -1.0
            line.iloc[i] = final_lower.iloc[i] if direction.iloc[i] > 0 else final_upper.iloc[i]
            continue

        prev_fu = final_upper.iloc[i - 1]
        prev_fl = final_lower.iloc[i - 1]
        final_upper.iloc[i] = (
            basic_upper.iloc[i]
            if basic_upper.iloc[i] < prev_fu or close.iloc[i - 1] > prev_fu
            else prev_fu
        )
        final_lower.iloc[i] = (
            basic_lower.iloc[i]
            if basic_lower.iloc[i] > prev_fl or close.iloc[i - 1] < prev_fl
            else prev_fl
        )

        prev_dir = direction.iloc[i - 1]
        if prev_dir > 0:
            direction.iloc[i] = -1.0 if close.iloc[i] < final_lower.iloc[i] else 1.0
        else:
            direction.iloc[i] = 1.0 if close.iloc[i] > final_upper.iloc[i] else -1.0
        line.iloc[i] = final_lower.iloc[i] if direction.iloc[i] > 0 else final_upper.iloc[i]

    return pd.DataFrame({"supertrend": line, "direction": direction})


# --------------------------------------------------------------------------
# Composite: compute all indicators onto a copy of the OHLCV DataFrame
# --------------------------------------------------------------------------
def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Given an OHLCV DataFrame (columns: open, high, low, close, volume),
    return an enriched copy with all indicators appended as columns.
    Safe to call on short DataFrames (indicators simply return NaN/neutral
    values until enough history accumulates).
    """
    if df.empty or "close" not in df.columns:
        return df

    out = df.copy()
    out["ema_20"] = ema(out["close"], 20)
    out["ema_50"] = ema(out["close"], 50)
    out["ema_200"] = ema(out["close"], 200)
    out["rsi_14"] = rsi(out["close"], 14)

    macd_df = macd(out["close"])
    out = out.join(macd_df)

    bb_df = bollinger_bands(out["close"])
    out = out.join(bb_df)

    if {"high", "low", "close"}.issubset(out.columns):
        out["atr_14"] = atr(out, 14)
        st_df = supertrend(out)
        out = out.join(st_df)
        adx_df = adx(out, 14)
        out = out.join(adx_df)

    if "volume" in out.columns:
        out["obv"] = obv(out["close"], out["volume"])

    return out


def summarize_trend(latest_row: pd.Series) -> dict:
    """
    Produce a human-readable Bullish/Bearish/Neutral verdict per indicator
    for the "Multi-Timeframe Summary Matrix" section of the dashboard.
    """
    verdict = {}

    # EMA alignment
    if pd.notna(latest_row.get("ema_20")) and pd.notna(latest_row.get("ema_50")):
        if latest_row["close"] > latest_row["ema_20"] > latest_row["ema_50"]:
            verdict["EMA Trend"] = "Bullish"
        elif latest_row["close"] < latest_row["ema_20"] < latest_row["ema_50"]:
            verdict["EMA Trend"] = "Bearish"
        else:
            verdict["EMA Trend"] = "Neutral"
    else:
        verdict["EMA Trend"] = "N/A"

    # RSI
    rsi_val = latest_row.get("rsi_14", np.nan)
    if pd.notna(rsi_val):
        if rsi_val >= 70:
            verdict["RSI"] = "Overbought"
        elif rsi_val <= 30:
            verdict["RSI"] = "Oversold"
        else:
            verdict["RSI"] = "Neutral"
    else:
        verdict["RSI"] = "N/A"

    # MACD
    if pd.notna(latest_row.get("macd")) and pd.notna(latest_row.get("signal")):
        verdict["MACD"] = "Bullish" if latest_row["macd"] > latest_row["signal"] else "Bearish"
    else:
        verdict["MACD"] = "N/A"

    # Supertrend
    dir_val = latest_row.get("direction", np.nan)
    if pd.notna(dir_val):
        verdict["Supertrend"] = "Bullish" if dir_val == 1 else "Bearish"
    else:
        verdict["Supertrend"] = "N/A"

    # Bollinger position
    if pd.notna(latest_row.get("bb_upper")) and pd.notna(latest_row.get("bb_lower")):
        if latest_row["close"] >= latest_row["bb_upper"]:
            verdict["Bollinger"] = "Overbought"
        elif latest_row["close"] <= latest_row["bb_lower"]:
            verdict["Bollinger"] = "Oversold"
        else:
            verdict["Bollinger"] = "Neutral"
    else:
        verdict["Bollinger"] = "N/A"

    bull_count = sum(1 for v in verdict.values() if v in ("Bullish", "Oversold"))
    bear_count = sum(1 for v in verdict.values() if v in ("Bearish", "Overbought"))
    if bull_count > bear_count:
        verdict["Overall"] = "Bullish"
    elif bear_count > bull_count:
        verdict["Overall"] = "Bearish"
    else:
        verdict["Overall"] = "Neutral"

    return verdict
