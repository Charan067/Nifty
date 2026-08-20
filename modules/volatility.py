"""
modules/volatility.py
======================
Volume and volatility analytics:
    - Volume Moving Average (VMA) & Relative Volume (RVOL)
    - Historical Volatility (annualized, from log returns)
    - Beta vs Nifty 50 benchmark
    - Accumulation/Distribution Line (A/D) for smart-money flow detection
    - Unusual volume spike / accumulation pattern detection
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from modules.indicators import atr as calc_atr


def volume_moving_average(volume: pd.Series, period: int = 20) -> pd.Series:
    return volume.rolling(window=period, min_periods=max(2, period // 2)).mean()


def relative_volume(volume: pd.Series, period: int = 20) -> pd.Series:
    """RVOL = current volume / rolling average volume. >1 means above-average activity."""
    vma = volume_moving_average(volume, period)
    return (volume / vma.replace(0, np.nan)).fillna(0)


def historical_volatility(close: pd.Series, period: int = 20, trading_days: int = 252) -> pd.Series:
    """Annualized historical volatility (%) from rolling std-dev of log returns."""
    log_returns = np.log(close / close.shift(1))
    rolling_std = log_returns.rolling(window=period, min_periods=max(2, period // 2)).std()
    return rolling_std * np.sqrt(trading_days) * 100


def compute_beta(stock_returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """
    Beta = Cov(stock, benchmark) / Var(benchmark), computed over the
    overlapping date range of both return series.
    """
    aligned = pd.concat([stock_returns, benchmark_returns], axis=1, join="inner").dropna()
    if len(aligned) < 30:
        return float("nan")
    aligned.columns = ["stock", "benchmark"]
    cov_matrix = aligned.cov()
    var_bench = aligned["benchmark"].var()
    if var_bench == 0 or pd.isna(var_bench):
        return float("nan")
    return float(cov_matrix.loc["stock", "benchmark"] / var_bench)


def accumulation_distribution(df: pd.DataFrame) -> pd.Series:
    """
    Accumulation/Distribution Line: cumulative money-flow-volume, used to
    spot divergence between price action and underlying buying/selling
    pressure (a classic "smart money" footprint indicator).
    """
    high, low, close, volume = df["high"], df["low"], df["close"], df["volume"]
    range_ = (high - low).replace(0, np.nan)
    mfm = ((close - low) - (high - close)) / range_
    mfm = mfm.fillna(0)
    mfv = mfm * volume
    return mfv.cumsum()


def detect_volume_spike(rvol_series: pd.Series, spike_threshold: float = 2.0) -> pd.Series:
    """Boolean mask marking bars where RVOL exceeds `spike_threshold`."""
    return rvol_series >= spike_threshold


def detect_accumulation_pattern(ad_line: pd.Series, price: pd.Series, lookback: int = 10) -> str:
    """
    Simple divergence check over the last `lookback` bars:
        - Price down but A/D line up  -> "Accumulation (Bullish Divergence)"
        - Price up but A/D line down  -> "Distribution (Bearish Divergence)"
        - Otherwise                   -> "No Divergence"
    """
    if len(ad_line) < lookback or len(price) < lookback:
        return "Insufficient Data"
    price_change = price.iloc[-1] - price.iloc[-lookback]
    ad_change = ad_line.iloc[-1] - ad_line.iloc[-lookback]
    if price_change < 0 and ad_change > 0:
        return "Accumulation (Bullish Divergence)"
    elif price_change > 0 and ad_change < 0:
        return "Distribution (Bearish Divergence)"
    return "No Divergence"


def compute_volatility_snapshot(
    df: pd.DataFrame,
    benchmark_returns: pd.Series | None = None,
    volume_period: int = 20,
    periods_per_year: int = 252,
) -> dict:
    """
    One-shot summary of all volume/volatility metrics for the dashboard's
    "RVOL & Volatility Gauge" panel. `df` must contain OHLCV columns.
    """
    if df.empty or len(df) < 5:
        return {}

    close = df["close"]
    volume = df["volume"] if "volume" in df.columns else pd.Series(dtype=float)

    vma_series = volume_moving_average(volume, volume_period) if not volume.empty else pd.Series(dtype=float)
    rvol_series = relative_volume(volume, volume_period) if not volume.empty else pd.Series(dtype=float)
    hv_series = historical_volatility(close, period=min(20, max(5, len(close) - 1)), trading_days=periods_per_year)
    atr_series = calc_atr(df, 14) if {"high", "low", "close"}.issubset(df.columns) else pd.Series(dtype=float)
    ad_line = accumulation_distribution(df) if {"high", "low", "close", "volume"}.issubset(df.columns) else pd.Series(dtype=float)

    stock_returns = np.log(close / close.shift(1)).dropna()
    beta = compute_beta(stock_returns, benchmark_returns) if benchmark_returns is not None else float("nan")

    latest_rvol = float(rvol_series.iloc[-1]) if not rvol_series.empty else float("nan")
    latest_atr = float(atr_series.iloc[-1]) if not atr_series.empty else float("nan")
    latest_hv = float(hv_series.iloc[-1]) if not hv_series.empty else float("nan")
    latest_vma = float(vma_series.iloc[-1]) if not vma_series.empty else float("nan")

    accumulation_pattern = (
        detect_accumulation_pattern(ad_line, close) if not ad_line.empty else "Insufficient Data"
    )
    volume_spike = bool(latest_rvol >= 2.0) if pd.notna(latest_rvol) else False

    return {
        "rvol": latest_rvol,
        "vma": latest_vma,
        "atr": latest_atr,
        "atr_pct_of_price": (latest_atr / close.iloc[-1] * 100) if close.iloc[-1] else float("nan"),
        "historical_volatility_pct": latest_hv,
        "beta": beta,
        "accumulation_pattern": accumulation_pattern,
        "volume_spike": volume_spike,
        "rvol_series": rvol_series,
        "hv_series": hv_series,
        "atr_series": atr_series,
        "ad_line": ad_line,
    }
