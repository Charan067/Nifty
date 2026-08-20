"""
modules/risk_engine.py
=======================
Institutional-style portfolio risk analytics for the paper-trading book:
    - Per-position + portfolio-aggregate Greeks (Delta, Gamma, Theta, Vega),
      derived via Black-Scholes (modules/greeks.py) with IV back-solved from
      each option's own live LTP.
    - Parametric (delta-normal) Value at Risk, 1-day, at configurable
      confidence levels.
    - Scenario stress testing: reprices every position under a set of
      spot/IV shocks and reports portfolio-level P&L impact.
    - Exposure-limit checks: single-position, sector, and portfolio-delta
      concentration vs configured guardrails.

Design note on "margin": this paper-trading engine is LONG-ONLY (see
paper_trading.py docstring -- no short-selling/option-writing yet), so every
position is fully funded by cash, not leveraged against SPAN/exposure
margin the way a real F&O writing book would be. There is therefore no
authentic "margin utilization" number to compute. What this module reports
instead is CAPITAL UTILIZATION -- deployed market value vs total capital --
which is the honest long-only equivalent, clearly labeled as such in the UI
rather than presented as a real broker margin figure.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from config import SETTINGS, RISK_LIMITS, STRESS_SCENARIOS, ALL_STOCKS, FNO_STOCKS, FNO_INDICES
from modules import greeks as gk


def _days_to_expiry(expiry_str) -> float:
    """Calendar days from now to an ISO/'YYYY-MM-DD'-ish expiry string."""
    if expiry_str is None or (isinstance(expiry_str, float) and pd.isna(expiry_str)):
        return 0.0
    try:
        exp_date = pd.Timestamp(expiry_str).normalize()
        return max((exp_date - pd.Timestamp.now().normalize()).days, 0) + 1  # +1: still has today's decay ahead
    except Exception:  # noqa: BLE001
        return 0.0


def enrich_positions_with_greeks(positions_df: pd.DataFrame, spot_lookup: dict,
                                  price_lookup: dict, hv_lookup: dict) -> pd.DataFrame:
    """
    Adds per-position Greeks (already scaled by quantity*lot_size, i.e.
    position-level not per-unit) and supporting columns to a copy of
    `positions_df`. Equity rows get delta=1*quantity, all other Greeks 0
    (no optionality). Option rows with no resolvable spot price or option
    LTP fall back to all-zero Greeks (flagged via `greeks_available=False`)
    rather than raising, since live prices can be temporarily unavailable.

    `hv_lookup`: {symbol: annualized historical volatility (0..1)} -- used
    as the IV fallback when back-solving from the option's own LTP fails
    (e.g. a stale/crossed quote). Pass `modules.volatility.historical_volatility`
    output (or similar) per unique underlying in the book.
    """
    if positions_df.empty:
        return positions_df.assign(
            spot=[], days_to_expiry=[], iv=[], delta=[], gamma=[], theta=[], vega=[],
            position_delta=[], position_gamma=[], position_theta=[], position_vega=[],
            greeks_available=[],
        )

    r = SETTINGS.RISK_FREE_RATE
    rows = []
    for _, pos in positions_df.iterrows():
        symbol, itype = pos["symbol"], pos["instrument_type"]
        total_units = int(pos["quantity"])  # already total units (lots * lot_size), per positions table semantics
        spot = spot_lookup.get(symbol)

        if itype == "EQ":
            rows.append({
                **pos.to_dict(), "spot": spot, "days_to_expiry": None, "iv": None,
                "delta": 1.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0,
                "position_delta": float(total_units), "position_gamma": 0.0,
                "position_theta": 0.0, "position_vega": 0.0, "greeks_available": True,
            })
            continue

        strike = pos["strike"]
        expiry = pos["expiry"]
        option_ltp = price_lookup.get((symbol, itype, strike, expiry))
        dte_days = _days_to_expiry(expiry)
        t_years = dte_days / 365.0

        if spot is None or spot <= 0 or dte_days <= 0:
            rows.append({
                **pos.to_dict(), "spot": spot, "days_to_expiry": dte_days, "iv": None,
                "delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0,
                "position_delta": 0.0, "position_gamma": 0.0, "position_theta": 0.0,
                "position_vega": 0.0, "greeks_available": False,
            })
            continue

        iv = None
        if option_ltp and option_ltp > 0:
            iv = gk.implied_volatility(option_ltp, spot, strike, t_years, r, itype)
        if iv is None:
            # Fall back to the underlying's historical volatility -- a reasonable
            # stand-in when the option quote is missing/stale/crossed, clearly
            # inferior to a live-market IV but far better than zero Greeks.
            iv = hv_lookup.get(symbol, 0.25)  # 25% is a generic NSE-equity-ish fallback

        unit_greeks = gk.bs_greeks(spot, strike, t_years, r, iv, itype)
        rows.append({
            **pos.to_dict(), "spot": spot, "days_to_expiry": dte_days, "iv": iv,
            "delta": unit_greeks["delta"], "gamma": unit_greeks["gamma"],
            "theta": unit_greeks["theta"], "vega": unit_greeks["vega"],
            "position_delta": unit_greeks["delta"] * total_units,
            "position_gamma": unit_greeks["gamma"] * total_units,
            "position_theta": unit_greeks["theta"] * total_units,
            "position_vega": unit_greeks["vega"] * total_units,
            "greeks_available": True,
        })

    return pd.DataFrame(rows)


def portfolio_greeks_summary(enriched_df: pd.DataFrame) -> dict:
    """Aggregate portfolio-level Greeks + a plain-language directional-bias read."""
    if enriched_df.empty:
        return {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0, "delta_notional_rupees": 0.0,
                "n_positions_missing_greeks": 0, "bias": "Flat (no positions)"}

    total_delta = float(enriched_df["position_delta"].sum())
    total_gamma = float(enriched_df["position_gamma"].sum())
    total_theta = float(enriched_df["position_theta"].sum())
    total_vega = float(enriched_df["position_vega"].sum())
    missing = int((~enriched_df["greeks_available"]).sum())

    # Delta expressed in RUPEES (delta * underlying spot, summed), not raw
    # share-count-like delta units -- this is what makes it comparable to a
    # capital figure. For equity (delta=1/share) this collapses to plain
    # market value, as expected.
    valid = enriched_df[enriched_df["spot"].notna() & (enriched_df["spot"] > 0)]
    delta_notional_rupees = float((valid["position_delta"] * valid["spot"]).sum()) if not valid.empty else 0.0

    if abs(total_delta) < 1e-6:
        bias = "Delta-neutral"
    elif total_delta > 0:
        bias = "Net Long / Bullish bias"
    else:
        bias = "Net Short-equivalent / Bearish bias"

    return {
        "delta": total_delta, "gamma": total_gamma, "theta": total_theta, "vega": total_vega,
        "delta_notional_rupees": delta_notional_rupees,
        "n_positions_missing_greeks": missing, "bias": bias,
    }


def compute_var(enriched_df: pd.DataFrame, hv_lookup: dict,
                 confidence_levels: tuple = None, horizon_days: int = None) -> dict:
    """
    Parametric (delta-normal) 1-day VaR, computed THREE ways so the range
    itself communicates the correlation uncertainty rather than hiding
    behind one number:

        - "zero_corr"   -- each position's $-volatility combined assuming
                            ZERO cross-position correlation:
                                portfolio_$vol = sqrt(sum(vol_i^2))
                            Best case for diversification; UNDERSTATES risk
                            for a book of correlated same-direction bets.
        - "sector_corr" -- a BLOCK correlation model: positions in the SAME
                            sector assumed correlated at
                            RISK_LIMITS.VAR_SAME_SECTOR_CORRELATION (default
                            0.6, a reasonable empirical ballpark for
                            same-sector Indian equities, not a fitted
                            number), positions in DIFFERENT sectors assumed
                            uncorrelated. The realistic middle estimate --
                            RECOMMENDED figure to actually look at.
        - "full_corr"   -- every position assumed perfectly correlated:
                                portfolio_$vol = sum(vol_i)
                            Worst case, most conservative.

    Each position's $-volatility is approximated as
        |position_delta| * spot * daily_vol
    where daily_vol = annualized historical vol / sqrt(252).
    VaR_alpha = z_alpha * portfolio_$vol * sqrt(horizon_days)

    None of these is a real covariance-matrix risk system -- treat every
    number here as a directional risk gauge, not a precise loss-probability
    guarantee. Returns var_95/var_99 (etc, per confidence_levels) computed
    off the "sector_corr" figure for backward compatibility with existing
    callers, PLUS var_95_zero_corr/var_95_full_corr (etc) for the range.
    """
    confidence_levels = confidence_levels or RISK_LIMITS.VAR_CONFIDENCE_LEVELS
    horizon_days = horizon_days or RISK_LIMITS.VAR_HORIZON_DAYS

    if enriched_df.empty:
        empty = {f"var_{int(c*100)}": 0.0 for c in confidence_levels}
        return empty | {f"{k}_{suffix}": 0.0 for k in empty for suffix in ("zero_corr", "full_corr")} | \
            {"portfolio_daily_dollar_vol": 0.0, "portfolio_daily_dollar_vol_zero_corr": 0.0,
             "portfolio_daily_dollar_vol_full_corr": 0.0}

    sector_map = {**ALL_STOCKS, **FNO_STOCKS}
    position_dollar_vols = []   # (dollar_vol, sector)
    for _, pos in enriched_df.iterrows():
        spot = pos.get("spot")
        if spot is None or pd.isna(spot) or spot <= 0:
            continue
        annual_vol = hv_lookup.get(pos["symbol"], 0.25)
        daily_vol = annual_vol / np.sqrt(252)
        # Delta-equivalent notional -- for equity, position_delta IS the share count
        # (delta=1/share), so this collapses to quantity * spot, as expected.
        dollar_vol = abs(pos["position_delta"]) * spot * daily_vol
        sector = FNO_INDICES.get(pos["symbol"], {}).get("sector") or sector_map.get(pos["symbol"], "Unclassified")
        position_dollar_vols.append((dollar_vol, sector))

    vols = np.array([v for v, _ in position_dollar_vols])
    sectors = [s for _, s in position_dollar_vols]

    # Zero correlation
    zero_corr_vol = float(np.sqrt(np.sum(np.square(vols)))) if len(vols) else 0.0
    # Full correlation
    full_corr_vol = float(np.sum(vols)) if len(vols) else 0.0
    # Sector block correlation: variance = sum(vol_i^2) + rho * sum_{i!=j, same sector}(vol_i*vol_j)
    rho = RISK_LIMITS.VAR_SAME_SECTOR_CORRELATION
    variance = float(np.sum(np.square(vols)))
    for i in range(len(vols)):
        for j in range(i + 1, len(vols)):
            if sectors[i] == sectors[j]:
                variance += 2 * rho * vols[i] * vols[j]
    sector_corr_vol = float(np.sqrt(max(variance, 0.0)))

    from scipy.stats import norm as _norm
    result = {
        "portfolio_daily_dollar_vol": sector_corr_vol,
        "portfolio_daily_dollar_vol_zero_corr": zero_corr_vol,
        "portfolio_daily_dollar_vol_full_corr": full_corr_vol,
    }
    for c in confidence_levels:
        z = _norm.ppf(c)
        result[f"var_{int(c*100)}"] = z * sector_corr_vol * np.sqrt(horizon_days)
        result[f"var_{int(c*100)}_zero_corr"] = z * zero_corr_vol * np.sqrt(horizon_days)
        result[f"var_{int(c*100)}_full_corr"] = z * full_corr_vol * np.sqrt(horizon_days)
    return result


def stress_test(enriched_df: pd.DataFrame, scenarios: list = None) -> pd.DataFrame:
    """
    Reprices every position under each scenario in `scenarios` (default:
    config.STRESS_SCENARIOS) and returns a DataFrame of portfolio P&L impact
    per scenario. Equity positions: linear P&L = position_delta * spot *
    spot_shock_pct. Option positions: fully repriced via Black-Scholes at
    the shocked spot AND shocked IV (not just a delta approximation), so
    large moves and vol changes are captured more realistically than a
    first-order Greeks-only estimate would give.
    """
    scenarios = scenarios or STRESS_SCENARIOS
    if enriched_df.empty:
        return pd.DataFrame([{**s, "portfolio_pnl_impact": 0.0} for s in scenarios])

    r = SETTINGS.RISK_FREE_RATE
    results = []
    for scenario in scenarios:
        spot_shock = scenario["spot_shock_pct"] / 100.0
        vol_shock_pts = scenario["vol_shock_pts"]
        total_impact = 0.0

        for _, pos in enriched_df.iterrows():
            spot = pos.get("spot")
            if spot is None or pd.isna(spot) or spot <= 0 or not pos.get("greeks_available", False):
                continue
            shocked_spot = spot * (1 + spot_shock)
            total_units = int(pos["quantity"])

            if pos["instrument_type"] == "EQ":
                total_impact += (shocked_spot - spot) * total_units
            else:
                iv = pos.get("iv") or 0.25
                shocked_iv = max(iv + vol_shock_pts / 100.0, gk.MIN_SIGMA)
                t_years = max((pos.get("days_to_expiry") or 1) / 365.0, gk.MIN_T_YEARS)
                new_price = gk.bs_price(shocked_spot, pos["strike"], t_years, r, shocked_iv, pos["instrument_type"])
                old_price = gk.bs_price(spot, pos["strike"], t_years, r, iv, pos["instrument_type"])
                total_impact += (new_price - old_price) * total_units

        results.append({**scenario, "portfolio_pnl_impact": total_impact})

    return pd.DataFrame(results)


def strike_buffer_monitor(positions_df: pd.DataFrame, spot_lookup: dict,
                           warning_pct: float = 5.0, breach_pct: float = 2.0) -> pd.DataFrame:
    """
    For every open option position, computes the live "Buffer" -- how far
    (in %) the current spot is from that position's strike -- and
    classifies it into a traffic-light status. This mirrors how
    institutional short-strangle risk desks actually watch their book:
    strike proximity is a LEADING indicator, flagging risk well before
    P&L necessarily looks bad, purely because spot is drifting toward a
    written/held strike.

        Buffer % = |spot - strike| / spot x 100

    DIRECTION-AWARE: going ITM is BAD for a SHORT (written) option --
    unlimited/large loss risk -- but it's actually GOOD for a LONG option
    (that's the position paying off). So "breach" status only applies to
    SHORT positions going ITM; a LONG position crossing its strike is
    labeled "🔵 ITM (favorable)" instead of a red breach alert.

    Status (for SHORT positions, or as a neutral proximity read on LONGs):
        "🟢 Safe"          -- buffer >= warning_pct
        "🟡 Watch"         -- breach_pct <= buffer < warning_pct
        "🔴 Breach Risk"   -- buffer < breach_pct (spot very close to strike, still OTM)
        "🔴 Breached (ITM)" -- SHORT position, spot has crossed the strike (bad for the writer)
        "🔵 ITM (favorable)" -- LONG position, spot has crossed the strike (good for the holder)
    Equity positions are excluded (no strike to measure against). Positions
    with no resolvable spot price are excluded rather than guessed.
    """
    if positions_df.empty:
        return pd.DataFrame()
    rows = []
    for _, pos in positions_df.iterrows():
        if pos["instrument_type"] == "EQ":
            continue
        spot = spot_lookup.get(pos["symbol"])
        strike = pos["strike"]
        if spot is None or spot <= 0 or strike is None or pd.isna(strike):
            continue
        is_short = pos["quantity"] < 0
        buffer_pct = abs(spot - strike) / spot * 100
        itm = (pos["instrument_type"] == "CE" and spot > strike) or \
              (pos["instrument_type"] == "PE" and spot < strike)
        if itm:
            status = "🔴 Breached (ITM)" if is_short else "🔵 ITM (favorable)"
        elif buffer_pct < breach_pct:
            status = "🔴 Breach Risk" if is_short else "🟡 Watch"
        elif buffer_pct < warning_pct:
            status = "🟡 Watch"
        else:
            status = "🟢 Safe"
        rows.append({
            "symbol": pos["symbol"], "instrument_type": pos["instrument_type"], "strike": strike,
            "spot": spot, "buffer_pct": buffer_pct, "itm": itm, "is_short": is_short, "status": status,
            "strategy_tag": pos.get("strategy_tag") or "Untagged",
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("buffer_pct").reset_index(drop=True)


def check_exposure_limits(positions_df: pd.DataFrame, price_lookup: dict,
                           portfolio_value: float, delta_notional_rupees: float, initial_capital: float,
                           symbol_limits_inr: dict = None) -> list:
    """
    Checks single-position, sector, and portfolio-delta concentration vs
    `config.RISK_LIMITS`. Returns a list of dicts, one per check performed,
    each with a `breached` bool -- callers render all of them (not just
    breaches) so a clean book is visibly confirmed clean, not just silent.
    `delta_notional_rupees` should be `portfolio_greeks_summary(...)["delta_notional_rupees"]`.

    `symbol_limits_inr`, if given ({symbol: rupee limit}, e.g. from
    `paper_trading.get_symbol_exposure_limits()`), adds one additional
    check PER SYMBOL WITH A CUSTOM LIMIT SET: total notional exposure to
    that symbol (summed across all its legs/instrument types) vs its own
    fixed rupee limit -- independent of the flat portfolio-%-based single-
    position check above. This mirrors how a real multi-symbol options-
    selling book is actually risk-managed: a fixed rupee cap per symbol
    (set once per stock's liquidity/volatility), not a moving % of
    whatever the portfolio happens to be worth that day.
    """
    checks = []
    if positions_df.empty or portfolio_value <= 0:
        return checks

    sector_map = {**ALL_STOCKS, **FNO_STOCKS}
    market_values = []
    for _, pos in positions_df.iterrows():
        strike = None if pd.isna(pos["strike"]) else pos["strike"]
        expiry = None if pd.isna(pos["expiry"]) else pos["expiry"]
        key = (pos["symbol"], pos["instrument_type"], strike, expiry)
        price = price_lookup.get(key, pos["avg_price"])
        # For a SHORT position, raw option-premium notional (price*qty) is tiny relative to
        # the real capital at risk -- margin_blocked is what actually reflects that. Same
        # +margin_blocked pattern as paper_trading.portfolio_summary's market_value, so a
        # short strangle's "exposure" isn't wildly understated here relative to its real
        # capital footprint just because option premiums are small numbers.
        margin_blocked = pos.get("margin_blocked", 0.0) or 0.0
        mv = price * pos["quantity"] + margin_blocked
        sector = FNO_INDICES.get(pos["symbol"], {}).get("sector") or sector_map.get(pos["symbol"], "Unclassified")
        market_values.append({"symbol": pos["symbol"], "instrument_type": pos["instrument_type"],
                               "sector": sector, "market_value": mv})
    mv_df = pd.DataFrame(market_values)

    # --- Custom per-symbol rupee exposure limits (user-configured) ---
    if symbol_limits_inr:
        by_symbol_total = mv_df.groupby("symbol")["market_value"].sum()
        for symbol, limit_inr in symbol_limits_inr.items():
            actual = abs(by_symbol_total.get(symbol, 0.0))
            pct = (actual / limit_inr * 100) if limit_inr > 0 else 0.0
            checks.append({
                "check": f"Symbol limit: {symbol} (₹{limit_inr:,.0f} cap)",
                "value_pct": pct, "limit_pct": 100.0, "breached": actual > limit_inr,
            })

    # --- Single-position concentration ---
    by_symbol = mv_df.groupby(["symbol", "instrument_type"])["market_value"].sum().reset_index()
    for _, row in by_symbol.iterrows():
        pct = abs(row["market_value"]) / portfolio_value * 100
        checks.append({
            "check": f"Single position: {row['symbol']} {row['instrument_type']}",
            "value_pct": pct, "limit_pct": RISK_LIMITS.MAX_SINGLE_POSITION_EXPOSURE_PCT,
            "breached": pct > RISK_LIMITS.MAX_SINGLE_POSITION_EXPOSURE_PCT,
        })

    # --- Sector concentration ---
    by_sector = mv_df.groupby("sector")["market_value"].sum()
    for sector, mv in by_sector.items():
        pct = abs(mv) / portfolio_value * 100
        checks.append({
            "check": f"Sector: {sector}", "value_pct": pct,
            "limit_pct": RISK_LIMITS.MAX_SECTOR_EXPOSURE_PCT,
            "breached": pct > RISK_LIMITS.MAX_SECTOR_EXPOSURE_PCT,
        })

    # --- Portfolio delta (rupee notional) vs capital ---
    if initial_capital > 0:
        delta_notional_pct = abs(delta_notional_rupees) / initial_capital * 100
        checks.append({
            "check": "Portfolio Delta-Notional vs Capital", "value_pct": delta_notional_pct,
            "limit_pct": RISK_LIMITS.MAX_PORTFOLIO_DELTA_PCT_OF_CAPITAL,
            "breached": delta_notional_pct > RISK_LIMITS.MAX_PORTFOLIO_DELTA_PCT_OF_CAPITAL,
        })

    return checks
