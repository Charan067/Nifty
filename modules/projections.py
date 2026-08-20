"""
modules/projections.py
=======================
Scenario Chart & Projection Generator.

Two complementary projection methods:

1. Monte Carlo (Geometric Brownian Motion): simulates thousands of possible
   future price paths using the stock's historical drift (mean daily log
   return) and volatility (std-dev of log returns), then extracts
   percentile bands (Bullish=90th pctile, Base=50th/median, Bearish=10th
   pctile) as the projected scenario corridor.

2. ATR-based corridor: a simpler, momentum/volatility-anchored projection
   that extends from the current price using multiples of the 14-period
   ATR, scaled by sqrt(time) -- useful as a sanity-check / faster alternative
   to Monte Carlo, and mirrors how many technical desks eyeball expected
   ranges around events.

Both are event-aware: when an `expected_move_pct` (from events.py) is
supplied, the corridor width is widened/blended to reflect the extra
uncertainty of an upcoming earnings/RBI/Budget event.

IMPORTANT: These are statistical projections based on historical
volatility, NOT price predictions or investment advice. The dashboard
must present them with that framing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import SETTINGS


def _daily_log_returns(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1)).dropna()


def monte_carlo_projection(
    close: pd.Series,
    horizon_days: int = SETTINGS.MONTE_CARLO_HORIZON_DAYS,
    n_simulations: int = SETTINGS.MONTE_CARLO_SIMULATIONS,
    event_vol_multiplier: float = 1.0,
    random_seed: int | None = 42,
) -> dict:
    """
    Run a Geometric Brownian Motion Monte Carlo simulation.

    `event_vol_multiplier` > 1.0 widens the simulated volatility to reflect
    an upcoming event's extra uncertainty (derived from events.py's
    `expected_post_event_swing`, e.g. multiplier = event_std / normal_std).

    Returns a dict with:
        paths: (n_simulations x horizon_days) ndarray of simulated prices
        percentiles: DataFrame indexed by day-offset with p10/p25/p50/p75/p90
        terminal_stats: dict of summary stats at the simulation horizon
    """
    log_returns = _daily_log_returns(close)
    if log_returns.empty or len(log_returns) < 10:
        return {}

    mu = log_returns.mean()
    sigma = log_returns.std() * max(event_vol_multiplier, 0.1)
    s0 = float(close.iloc[-1])

    rng = np.random.default_rng(random_seed)
    # Simulate daily log-return shocks: shape (n_simulations, horizon_days)
    # mu is the empirical mean LOG return, so the simulated log-return
    # shock is centered directly on mu. Subtracting 0.5*sigma^2 here would
    # double-adjust the drift and bias the median downward.
    shocks = rng.normal(loc=mu, scale=sigma, size=(n_simulations, horizon_days))
    cumulative_log_returns = np.cumsum(shocks, axis=1)
    paths = s0 * np.exp(cumulative_log_returns)
    # Prepend day-0 (current price) to every path for a clean chart anchor
    paths = np.hstack([np.full((n_simulations, 1), s0), paths])

    percentiles = pd.DataFrame({
        "p10": np.percentile(paths, 10, axis=0),
        "p25": np.percentile(paths, 25, axis=0),
        "p50": np.percentile(paths, 50, axis=0),
        "p75": np.percentile(paths, 75, axis=0),
        "p90": np.percentile(paths, 90, axis=0),
    })

    terminal = paths[:, -1]
    terminal_stats = {
        "mean": float(np.mean(terminal)),
        "median": float(np.median(terminal)),
        "p10": float(np.percentile(terminal, 10)),
        "p90": float(np.percentile(terminal, 90)),
        "prob_above_current": float(np.mean(terminal > s0) * 100),
        "current_price": s0,
        "annualized_vol_used_pct": float(sigma * np.sqrt(252) * 100),
    }

    return {"paths": paths, "percentiles": percentiles, "terminal_stats": terminal_stats}


def atr_projection_corridor(
    close: float,
    atr_value: float,
    horizon_days: int = SETTINGS.MONTE_CARLO_HORIZON_DAYS,
    base_multiplier: float = 1.0,
    bull_multiplier: float = 2.5,
    bear_multiplier: float = 2.5,
) -> pd.DataFrame:
    """
    Simple ATR-anchored projection corridor: extends from current price
    using ATR * multiplier * sqrt(day), producing Bullish/Base/Bearish
    bands day-by-day. This is a fast, transparent complement to the Monte
    Carlo simulation and is easy for a trading desk to sanity-check by eye.
    """
    days = np.arange(0, horizon_days + 1)
    sqrt_days = np.sqrt(days)

    base_case = np.full_like(days, close, dtype=float)  # flat base case (no directional drift assumed)
    bullish = close + bull_multiplier * atr_value * sqrt_days
    bearish = close - bear_multiplier * atr_value * sqrt_days
    bearish = np.clip(bearish, a_min=0, a_max=None)  # price can't go negative

    return pd.DataFrame({
        "day": days, "bearish": bearish, "base_case": base_case, "bullish": bullish,
    })


def blend_event_vol_multiplier(normal_hv_pct: float, expected_event_move_pct: float, event_window_days: int = 6) -> float:
    """
    Convert an event's expected 1-sigma move (%) into a volatility multiplier
    relative to the stock's normal historical volatility, for use in
    `monte_carlo_projection`'s `event_vol_multiplier` argument.
    Falls back to 1.0 (no adjustment) if either input is invalid.
    """
    if not normal_hv_pct or pd.isna(normal_hv_pct) or normal_hv_pct == 0:
        return 1.0
    if not expected_event_move_pct or pd.isna(expected_event_move_pct):
        return 1.0
    # Rough scaling: event move is measured over a multi-day window already,
    # so we compare it directly against normal HV as a relative uncertainty scaler.
    # expected_event_move_pct is a multi-session return standard deviation,
    # while normal_hv_pct is annualized. Convert the event move to an annualized
    # equivalent before taking the ratio so the units match.
    event_window_days = max(int(event_window_days), 1)
    event_hv_pct = expected_event_move_pct / np.sqrt(event_window_days / 252.0)
    ratio = event_hv_pct / normal_hv_pct
    return float(np.clip(ratio, 0.5, 3.0))
