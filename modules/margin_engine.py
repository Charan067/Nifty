"""
modules/margin_engine.py
==========================
Approximate margin requirement for option positions that involve writing
(selling to open) -- needed once the paper engine supports short-selling,
since a written option isn't "paid for" the way a long position is; it
blocks margin instead.

METHODOLOGY -- payoff-scan (SPAN-style scenario scan), not a real SPAN
calculation. Real NSE SPAN margin is computed by the exchange from a risk
array most retail traders never see directly. What this does instead:
scans the combo's INTRINSIC-VALUE-AT-EXPIRY payoff across a bounded range
of underlying price moves (+/- MARGIN_SCAN_RANGE_PCT, default 25%) and
takes the worst-case loss in that range as the margin requirement. This is
the same *shape* of methodology real exchanges use (scenario-based, not a
Black-Scholes VaR), just with a far simpler/coarser range and no volatility
scenarios layered in.

This means:
    - Defined-risk combos (bull call spread, iron condor, etc.) get a
      margin close to their true max loss, which is the economically
      correct number for a defined-risk strategy.
    - Undefined-risk combos (naked short call/put, short straddle/strangle)
      get a margin based on the worst loss WITHIN the scanned range, floored
      at a minimum % of notional -- this deliberately does NOT represent
      literal unlimited risk (impossible to margin against infinity), the
      same practical compromise real exchanges make with their own bounded
      scan ranges.

Never mistake this for a real broker's margin requirement -- it exists so
the paper engine can block a sensible amount of "capital" against a short
position, not to predict your actual Zerodha/Angel One margin call.
"""

from __future__ import annotations

import numpy as np

MARGIN_SCAN_RANGE_PCT = 25.0      # scan spot +/- this % for worst-case combo loss
MARGIN_SCAN_STEPS = 101            # resolution of the scan
MIN_MARGIN_PCT_OF_NOTIONAL = 10.0  # floor, regardless of what the scan says (matches typical NSE minimums)


def _intrinsic_value(spot: float, strike: float, option_type: str) -> float:
    if option_type == "CE":
        return max(spot - strike, 0.0)
    return max(strike - spot, 0.0)


def compute_strategy_margin(legs: list, spot: float, lot_size: int, lots: int = 1) -> dict:
    """
    `legs`: list of {option_type, action ('BUY'/'SELL'), strike, ltp}
    (same shape as modules/strategies.py's resolved legs). Returns:
        {"margin_required": float, "max_loss_in_scan": float,
         "worst_case_spot": float, "is_defined_risk": bool}

    `is_defined_risk` is True when the worst loss occurs INSIDE the scan
    range (not pinned to either boundary) -- a good proxy for whether the
    combo's risk is actually capped by its own long legs, vs. still
    growing at the edge of the scan (naked/undefined risk).
    """
    if not legs or spot is None or spot <= 0:
        return {"margin_required": 0.0, "max_loss_in_scan": 0.0, "worst_case_spot": spot, "is_defined_risk": True}

    total_units = lots * lot_size
    net_premium_per_unit = sum(
        (leg["ltp"] if leg["action"] == "SELL" else -leg["ltp"]) for leg in legs if leg["ltp"] is not None
    )  # credit received (positive) or debit paid (negative) per unit, at entry

    scan_prices = np.linspace(spot * (1 - MARGIN_SCAN_RANGE_PCT / 100),
                               spot * (1 + MARGIN_SCAN_RANGE_PCT / 100), MARGIN_SCAN_STEPS)
    pnl_per_unit = np.zeros(len(scan_prices))
    for leg in legs:
        if leg["ltp"] is None or leg["strike"] is None:
            continue
        intrinsic_at_scan = np.array([_intrinsic_value(p, leg["strike"], leg["option_type"]) for p in scan_prices])
        if leg["action"] == "BUY":
            pnl_per_unit += intrinsic_at_scan - leg["ltp"]
        else:  # SELL (written)
            pnl_per_unit += leg["ltp"] - intrinsic_at_scan

    worst_idx = int(np.argmin(pnl_per_unit))
    worst_pnl_per_unit = float(pnl_per_unit[worst_idx])
    worst_case_spot = float(scan_prices[worst_idx])
    max_loss_total = max(0.0, -worst_pnl_per_unit) * total_units

    # "Defined risk" means the payoff FLATTENS OUT at both scan boundaries (loss stops
    # growing once deep enough OTM/ITM on either side) -- true of any combo whose legs
    # net out to zero net delta far from spot (verticals, condors, butterflies, etc).
    # Checking boundary POSITION alone is wrong: a defined-risk spread's flat minimum
    # often touches the scan edge exactly (e.g. a bull call spread's max loss plateau
    # starts right at/before the lower strike), which would wrongly look "unbounded"
    # if we only checked whether argmin sat at index 0. Checking the SLOPE at each
    # edge instead correctly distinguishes "flat plateau touching the edge" (still
    # defined) from "still getting worse at the edge" (truly open-ended, e.g. a naked
    # short call's loss keeps growing as the scan's upper bound is pushed further out).
    slope_left = pnl_per_unit[1] - pnl_per_unit[0]
    slope_right = pnl_per_unit[-1] - pnl_per_unit[-2]
    is_defined_risk = abs(slope_left) < 1e-6 and abs(slope_right) < 1e-6

    notional = spot * total_units
    if is_defined_risk:
        # A defined-risk combo's true economic risk IS its max loss -- margining it at a
        # flat % of full underlying notional would wildly overstate the requirement for,
        # say, a narrow bull call spread. Real exchanges margin defined-risk spreads close
        # to max loss too (sometimes with a small addon we skip for simplicity).
        margin_required = max_loss_total
    else:
        # Undefined/naked risk: floor at a minimum % of notional regardless of the (already
        # large) scanned loss -- matches how real exchanges always enforce some minimum
        # margin floor on naked option writing, even when the scenario scan alone might
        # technically compute something smaller for a far-OTM strike.
        margin_floor = notional * MIN_MARGIN_PCT_OF_NOTIONAL / 100
        margin_required = max(max_loss_total, margin_floor)

    return {
        "margin_required": margin_required, "max_loss_in_scan": max_loss_total,
        "worst_case_spot": worst_case_spot, "is_defined_risk": is_defined_risk,
        "net_premium_per_unit": net_premium_per_unit,
    }


def compute_covered_margin(short_leg: dict, held_equity_qty: int, lot_size: int, lots: int) -> dict:
    """
    Margin for a SINGLE short option leg that may be fully/partially covered
    by an existing equity holding (e.g. a covered call). Covered units need
    (approximately) no additional margin beyond holding the stock itself;
    any uncovered units fall back to the naked payoff-scan margin.
    """
    total_units = lots * lot_size
    covered_units = min(total_units, max(held_equity_qty, 0))
    uncovered_units = total_units - covered_units
    if uncovered_units <= 0:
        return {"margin_required": 0.0, "covered_units": covered_units, "uncovered_units": 0}

    naked = compute_strategy_margin([short_leg], spot=short_leg.get("_spot", 0), lot_size=lot_size,
                                     lots=uncovered_units / lot_size if lot_size else 0)
    return {"margin_required": naked["margin_required"], "covered_units": covered_units,
            "uncovered_units": uncovered_units}
