"""
modules/strategies.py
======================
Named multi-leg options strategies: strike selection (relative to the live
option chain, not a hardcoded formula) + resolving a strategy into concrete
tradeable legs with live premiums.

All 12 strategies below are executable -- the paper trading engine
supports both long (buying) and short (writing/selling to open) option
legs, with margin priced via `modules.margin_engine` (a payoff-scan
approximation, not real broker SPAN -- see that module's docstring).
Strategies with a written leg require an explicit `spot_price` at
execution time to price their margin; see
`paper_trading.place_multi_leg_order`.
"""

from __future__ import annotations

import pandas as pd


def pick_strike(chain_df: pd.DataFrame, spot: float, option_type: str, otm_steps: int) -> float | None:
    """
    Selects a strike from the live option chain's available strikes,
    relative to the at-the-money strike.
        otm_steps = 0  -> ATM (strike closest to spot)
        otm_steps > 0  -> N steps further OUT of the money
                          (higher strikes for CE, lower strikes for PE)
        otm_steps < 0  -> N steps further IN the money (opposite direction)
    Steps are in units of whatever strike increments actually exist in the
    chain (e.g. 50-point Nifty strikes), not a fixed rupee offset -- so this
    always lands on a real, tradeable strike. Returns None if the chain has
    no strikes at all (e.g. options unavailable for this underlying).
    """
    strikes = sorted(chain_df["strike"].unique()) if chain_df is not None and not chain_df.empty else []
    if not strikes:
        return None
    atm_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - spot))
    idx = atm_idx + otm_steps if option_type == "CE" else atm_idx - otm_steps
    idx = max(0, min(idx, len(strikes) - 1))
    return strikes[idx]


# --------------------------------------------------------------------------
# Strategy catalog
# --------------------------------------------------------------------------
STRATEGIES = {
    "long_straddle": {
        "label": "Long Straddle", "category": "Volatility (Long)", "executable": True,
        "description": "Buy an ATM Call + ATM Put. Profits from a big move in either direction; "
                        "max loss is the total premium paid, if the underlying finishes right at "
                        "the strike at expiry.",
        "legs": [{"option_type": "CE", "action": "BUY", "otm_steps": 0},
                 {"option_type": "PE", "action": "BUY", "otm_steps": 0}],
    },
    "long_strangle": {
        "label": "Long Strangle", "category": "Volatility (Long)", "executable": True,
        "description": "Buy an OTM Call + OTM Put. Cheaper than a straddle, but needs a bigger move "
                        "to turn profitable. Max loss is the total premium paid.",
        "legs": [{"option_type": "CE", "action": "BUY", "otm_steps": 2},
                 {"option_type": "PE", "action": "BUY", "otm_steps": 2}],
    },
    "long_call_ladder": {
        "label": "Long Call Ladder", "category": "Directional (Long)", "executable": True,
        "description": "Buy an ATM Call + 2 progressively further OTM Calls. A pure-long bullish "
                        "ladder -- unlike a typical ladder spread no leg is written, so this is really "
                        "three separate long calls bundled into one strategy P&L.",
        "legs": [{"option_type": "CE", "action": "BUY", "otm_steps": 0},
                 {"option_type": "CE", "action": "BUY", "otm_steps": 2},
                 {"option_type": "CE", "action": "BUY", "otm_steps": 4}],
    },
    "long_put_ladder": {
        "label": "Long Put Ladder", "category": "Directional (Long)", "executable": True,
        "description": "Buy an ATM Put + 2 progressively further OTM Puts. A pure-long bearish ladder.",
        "legs": [{"option_type": "PE", "action": "BUY", "otm_steps": 0},
                 {"option_type": "PE", "action": "BUY", "otm_steps": 2},
                 {"option_type": "PE", "action": "BUY", "otm_steps": 4}],
    },
    "protective_put": {
        "label": "Protective Put", "category": "Hedge (Long)", "executable": True,
        "requires_equity_holding": True,
        "description": "Buy a slightly-OTM Put against shares you already hold in Paper Trading, to "
                        "cap downside risk on that holding. Requires an existing equity position here.",
        "legs": [{"option_type": "PE", "action": "BUY", "otm_steps": 1}],
    },
    "bull_call_spread": {
        "label": "Bull Call Spread", "category": "Directional (writes options)", "executable": True,
        "description": "Buy an ATM Call + Sell a further OTM Call. A moderately bullish, defined-risk "
                        "debit spread. Margin required is close to the spread's actual max loss (net "
                        "debit), not a naive naked-option margin, since the long leg caps the short leg's risk.",
        "legs": [{"option_type": "CE", "action": "BUY", "otm_steps": 0},
                 {"option_type": "CE", "action": "SELL", "otm_steps": 2}],
    },
    "bear_put_spread": {
        "label": "Bear Put Spread", "category": "Directional (writes options)", "executable": True,
        "description": "Buy an ATM Put + Sell a further OTM Put. A moderately bearish, defined-risk "
                        "debit spread. Margin required is close to the spread's actual max loss.",
        "legs": [{"option_type": "PE", "action": "BUY", "otm_steps": 0},
                 {"option_type": "PE", "action": "SELL", "otm_steps": 2}],
    },
    "short_straddle": {
        "label": "Short Straddle", "category": "Income (writes options)", "executable": True,
        "description": "Sell an ATM Call + ATM Put. Collects premium betting on low realized "
                        "movement; UNDEFINED risk on a big move in either direction -- both legs are "
                        "naked, so margin required is substantial (scenario-scanned, not just the premium).",
        "legs": [{"option_type": "CE", "action": "SELL", "otm_steps": 0},
                 {"option_type": "PE", "action": "SELL", "otm_steps": 0}],
    },
    "short_strangle": {
        "label": "Short Strangle", "category": "Income (writes options)", "executable": True,
        "description": "Sell an OTM Call + OTM Put. Collects premium on both sides betting the "
                        "underlying stays in a range; UNDEFINED risk on both sides -- both legs are "
                        "naked, so margin required is substantial (scenario-scanned, not just the premium).",
        "legs": [{"option_type": "CE", "action": "SELL", "otm_steps": 2},
                 {"option_type": "PE", "action": "SELL", "otm_steps": 2}],
    },
    "iron_condor": {
        "label": "Iron Condor", "category": "Income (writes options)", "executable": True,
        "description": "Sell an OTM Call + OTM Put, and buy further-OTM wings on each side to cap "
                        "risk. A DEFINED-risk version of the short strangle -- margin required is "
                        "close to the combo's actual max loss (wing width minus net credit), far less "
                        "than the naked strangle above.",
        "legs": [{"option_type": "PE", "action": "BUY", "otm_steps": 4},
                 {"option_type": "PE", "action": "SELL", "otm_steps": 2},
                 {"option_type": "CE", "action": "SELL", "otm_steps": 2},
                 {"option_type": "CE", "action": "BUY", "otm_steps": 4}],
    },
    "iron_butterfly": {
        "label": "Iron Butterfly", "category": "Income (writes options)", "executable": True,
        "description": "Sell an ATM Call + ATM Put, and buy OTM wings on each side to cap risk. "
                        "Similar to an Iron Condor but sells at-the-money for more premium and a "
                        "tighter profit zone. Defined-risk -- margin close to actual max loss.",
        "legs": [{"option_type": "PE", "action": "BUY", "otm_steps": 3},
                 {"option_type": "PE", "action": "SELL", "otm_steps": 0},
                 {"option_type": "CE", "action": "SELL", "otm_steps": 0},
                 {"option_type": "CE", "action": "BUY", "otm_steps": 3}],
    },
    "covered_call": {
        "label": "Covered Call", "category": "Income (writes options)", "executable": True,
        "requires_equity_holding": True,
        "description": "Sell an OTM Call against shares you already hold. Collects premium, caps "
                        "upside. NOTE: margin here is computed as if the call were NAKED (uncovered) -- "
                        "this engine doesn't yet auto-detect and discount margin for a genuinely covered "
                        "position, so it blocks more margin than a real broker would for a true covered "
                        "call. Safe/conservative, just not capital-efficient.",
        "legs": [{"option_type": "CE", "action": "SELL", "otm_steps": 2}],
    },
}


def resolve_strategy_legs(strategy_key: str, chain_df: pd.DataFrame, spot: float) -> list[dict]:
    """
    Resolves a strategy's abstract leg definitions into concrete strikes +
    live premiums using the given option chain. Returns a list of leg dicts:
        {option_type, action, strike, ltp, otm_steps}
    A leg's `ltp` (or `strike`) is None if that strike/side isn't in the
    fetched chain window or has no live quote right now -- callers must
    treat any leg with a None `ltp` as "not currently executable/previewable".
    """
    spec = STRATEGIES[strategy_key]
    resolved = []
    for leg in spec["legs"]:
        strike = pick_strike(chain_df, spot, leg["option_type"], leg["otm_steps"])
        ltp = None
        if strike is not None and chain_df is not None and not chain_df.empty:
            row = chain_df[chain_df["strike"] == strike]
            if not row.empty:
                val = row.iloc[0].get(f"{leg['option_type']}_ltp")
                ltp = float(val) if val is not None and pd.notna(val) else None
        resolved.append({
            "option_type": leg["option_type"], "action": leg["action"],
            "strike": strike, "ltp": ltp, "otm_steps": leg["otm_steps"],
        })
    return resolved


def net_premium(resolved_legs: list[dict]) -> float | None:
    """Net premium per unit (BUY legs cost, SELL legs credit). None if any leg's ltp is missing."""
    if any(leg["ltp"] is None for leg in resolved_legs):
        return None
    return sum(leg["ltp"] if leg["action"] == "BUY" else -leg["ltp"] for leg in resolved_legs)


# --------------------------------------------------------------------------
# Liquidity checks (adapted from a proven pattern in a prior Alpaca-based
# options terminal: minimum open interest + max bid-ask spread ratio)
# --------------------------------------------------------------------------
def check_leg_liquidity(chain_df: pd.DataFrame, strike: float, option_type: str,
                         min_oi: int = 500, max_spread_ratio: float = 0.15) -> dict:
    """
    Checks ONE leg's liquidity against two thresholds:
        - Open Interest >= min_oi (too little OI = hard to actually get filled at a fair price)
        - (Ask - Bid) / LTP <= max_spread_ratio (a wide spread means whatever price you
          see is not what you'll actually trade at -- the further from mid you'll likely
          get filled, the worse this ratio gets)
    Returns {"passes": bool, "oi": float|None, "spread_ratio": float|None, "reason": str}.
    If bid/ask aren't available (common outside live market hours, or thin
    strikes with no two-sided quote at all), spread_ratio is None and that
    check is skipped rather than failed -- OI alone still gates it.
    """
    if chain_df is None or chain_df.empty:
        return {"passes": False, "oi": None, "spread_ratio": None, "reason": "No option chain data"}
    row = chain_df[chain_df["strike"] == strike]
    if row.empty:
        return {"passes": False, "oi": None, "spread_ratio": None, "reason": "Strike not found in chain"}
    row = row.iloc[0]

    oi = row.get(f"{option_type}_oi")
    oi = float(oi) if oi is not None and pd.notna(oi) else None
    oi_ok = oi is not None and oi >= min_oi

    ltp = row.get(f"{option_type}_ltp")
    bid = row.get(f"{option_type}_bid")
    ask = row.get(f"{option_type}_ask")
    spread_ratio = None
    spread_ok = True  # skip (don't fail) if bid/ask genuinely unavailable
    if all(v is not None and pd.notna(v) for v in (ltp, bid, ask)) and ltp > 0 and bid > 0 and ask > 0:
        spread_ratio = (ask - bid) / ltp
        spread_ok = spread_ratio <= max_spread_ratio

    passes = oi_ok and spread_ok
    reasons = []
    if not oi_ok:
        reasons.append(f"OI {oi:.0f} < {min_oi}" if oi is not None else "OI unavailable")
    if spread_ratio is not None and not spread_ok:
        reasons.append(f"Spread {spread_ratio*100:.1f}% > {max_spread_ratio*100:.0f}%")
    reason = "; ".join(reasons) if reasons else "Liquid"
    return {"passes": passes, "oi": oi, "spread_ratio": spread_ratio, "reason": reason}


def check_strategy_liquidity(resolved_legs: list[dict], chain_df: pd.DataFrame,
                              min_oi: int = 500, max_spread_ratio: float = 0.15) -> list[dict]:
    """Runs check_leg_liquidity on every leg of a resolved strategy; returns one result dict per leg."""
    return [
        {**check_leg_liquidity(chain_df, leg["strike"], leg["option_type"], min_oi, max_spread_ratio),
         "option_type": leg["option_type"], "strike": leg["strike"], "action": leg["action"]}
        for leg in resolved_legs if leg["strike"] is not None
    ]
