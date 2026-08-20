"""
modules/greeks.py
==================
Black-Scholes option pricing, Greeks, and implied-volatility solver.

Standard European-option Black-Scholes-Merton formulas (no dividend yield
term -- fine for near-dated index/stock F&O where the approximation error
is small; NOT appropriate for long-dated LEAPS-style options on high-yield
stocks, where a dividend adjustment would materially change delta/theta).

All functions are pure math (no I/O, no Streamlit, no network) so they're
trivially unit-testable and reusable from any caller (risk_engine.py,
options_chain.py, a future backtester, etc).
"""

from __future__ import annotations

import math

from scipy.stats import norm
from scipy.optimize import brentq

MIN_T_YEARS = 1.0 / 365.0   # floor days-to-expiry at 1 day to avoid a division-by-zero on expiry day
MIN_SIGMA = 0.01             # floor IV at 1% -- a literal 0% IV breaks d1/d2 (division by zero)
MAX_SIGMA = 5.0               # 500% IV ceiling for the solver's search bracket (deep-OTM near-expiry options can spike this high)


def _d1_d2(spot: float, strike: float, t_years: float, r: float, sigma: float) -> tuple[float, float]:
    sigma = max(sigma, MIN_SIGMA)
    t_years = max(t_years, MIN_T_YEARS)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma ** 2) * t_years) / (sigma * math.sqrt(t_years))
    d2 = d1 - sigma * math.sqrt(t_years)
    return d1, d2


def bs_price(spot: float, strike: float, t_years: float, r: float, sigma: float, option_type: str) -> float:
    """Black-Scholes theoretical price. option_type: 'CE' or 'PE'."""
    if spot <= 0 or strike <= 0:
        return 0.0
    t_years = max(t_years, MIN_T_YEARS)
    d1, d2 = _d1_d2(spot, strike, t_years, r, sigma)
    if option_type == "CE":
        return spot * norm.cdf(d1) - strike * math.exp(-r * t_years) * norm.cdf(d2)
    else:  # PE
        return strike * math.exp(-r * t_years) * norm.cdf(-d2) - spot * norm.cdf(-d1)


def bs_greeks(spot: float, strike: float, t_years: float, r: float, sigma: float, option_type: str) -> dict:
    """
    Returns per-UNIT (not per-lot) Greeks, in the conventional scaling:
        delta: unitless, -1..1 for PE/CE
        gamma: unitless (change in delta per ₹1 spot move)
        theta: ₹ per CALENDAR DAY (already divided by 365, negative = time decay)
        vega:  ₹ per 1 percentage-point (1.00 = 1%) change in IV
    Multiply by (quantity * lot_size) at the call site to get position-level Greeks.
    """
    if spot <= 0 or strike <= 0:
        return {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0, "price": 0.0}
    t_years = max(t_years, MIN_T_YEARS)
    sigma = max(sigma, MIN_SIGMA)
    d1, d2 = _d1_d2(spot, strike, t_years, r, sigma)
    pdf_d1 = norm.pdf(d1)
    sqrt_t = math.sqrt(t_years)

    gamma = pdf_d1 / (spot * sigma * sqrt_t)
    vega = spot * pdf_d1 * sqrt_t / 100.0   # per 1 IV percentage point, not per 1.00 (100%)

    if option_type == "CE":
        delta = norm.cdf(d1)
        theta_annual = (
            -(spot * pdf_d1 * sigma) / (2 * sqrt_t) - r * strike * math.exp(-r * t_years) * norm.cdf(d2)
        )
        price = spot * norm.cdf(d1) - strike * math.exp(-r * t_years) * norm.cdf(d2)
    else:  # PE
        delta = norm.cdf(d1) - 1.0
        theta_annual = (
            -(spot * pdf_d1 * sigma) / (2 * sqrt_t) + r * strike * math.exp(-r * t_years) * norm.cdf(-d2)
        )
        price = strike * math.exp(-r * t_years) * norm.cdf(-d2) - spot * norm.cdf(-d1)

    return {
        "delta": delta, "gamma": gamma, "theta": theta_annual / 365.0, "vega": vega, "price": price,
    }


def implied_volatility(option_price: float, spot: float, strike: float, t_years: float,
                        r: float, option_type: str) -> float | None:
    """
    Back-solve IV from an observed market price via Brent's method (robust,
    doesn't need a derivative/starting guess like Newton-Raphson). Returns
    None if the price is outside any achievable Black-Scholes value for this
    bracket (e.g. a stale/bad quote, or a deep-ITM price below intrinsic
    value) -- callers should fall back to a reasonable default IV (e.g. the
    underlying's historical volatility) rather than crash on None.
    """
    if option_price <= 0 or spot <= 0 or strike <= 0:
        return None
    t_years = max(t_years, MIN_T_YEARS)

    def _diff(sigma):
        return bs_price(spot, strike, t_years, r, sigma, option_type) - option_price

    try:
        lo, hi = _diff(MIN_SIGMA), _diff(MAX_SIGMA)
        if lo * hi > 0:
            # Price is outside the achievable range at either bound (e.g. below
            # intrinsic value, or absurdly high) -- no root in bracket.
            return None
        return brentq(_diff, MIN_SIGMA, MAX_SIGMA, xtol=1e-4, maxiter=100)
    except Exception:  # noqa: BLE001 -- numerical solvers can fail in many benign ways on edge-case inputs
        return None
