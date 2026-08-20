"""
config.py
=========
Central configuration for the Indian Equity Analytics Dashboard.

Contains:
    - Nifty 50 & Sensex 30 constituent lists mapped to NSE trading symbols + sector
    - Kite Connect API constants
    - Timeframe -> Kite `interval` mapping
    - Global app settings (cache TTLs, thresholds, colors)

NOTE ON SYMBOLS:
    Kite Connect requires the *instrument_token* (an integer) for historical
    data calls, not the trading symbol. Because instrument tokens can change
    over time / differ per account, this file stores the NSE **trading
    symbol** (e.g. "RELIANCE") and exchange ("NSE"). The `kite_client.py`
    module resolves trading symbol -> instrument_token dynamically at runtime
    by downloading and caching the instrument dump via `kite.instruments()`.
    This is the recommended, future-proof approach.
"""

from dataclasses import dataclass

# --------------------------------------------------------------------------
# Kite Connect API constants
# --------------------------------------------------------------------------
KITE_LOGIN_URL = "https://kite.trade/connect/login"
KITE_REDIRECT_NOTE = (
    "After logging in via the Kite login URL, Zerodha will redirect you to "
    "your registered Redirect URL with a `request_token` query parameter. "
    "Paste that token in the sidebar to complete authentication."
)

# Kite historical API interval strings
INTERVAL_MAP = {
    "1 Minute": "minute",
    "5 Minute": "5minute",
    "15 Minute": "15minute",
    "1 Hour": "60minute",
    "Daily": "day",
    "Weekly": "week",
}

# How many calendar days of history to request per timeframe (Kite limits apply)
HISTORY_LOOKBACK_DAYS = {
    "1 Minute": 5,
    "5 Minute": 30,
    "15 Minute": 60,
    "1 Hour": 180,
    "Daily": 730,
    "Weekly": 1825,
}

# --------------------------------------------------------------------------
# Sector classification
# --------------------------------------------------------------------------
SECTORS = [
    "Banking & Financial Services", "IT", "Auto", "Energy & Oil-Gas",
    "FMCG", "Pharma", "Metals & Mining", "Infrastructure & Cement",
    "Telecom", "Consumer Durables", "Power", "Realty", "Media", "Diversified",
    "Defence & Aerospace", "Airlines", "Consumer Internet",
]

# --------------------------------------------------------------------------
# NIFTY 50 constituents (NSE trading symbol -> sector)
# --------------------------------------------------------------------------
NIFTY_50 = {
    "ADANIENT": "Diversified",
    "ADANIPORTS": "Infrastructure & Cement",
    "APOLLOHOSP": "Pharma",
    "ASIANPAINT": "Consumer Durables",
    "AXISBANK": "Banking & Financial Services",
    "BAJAJ-AUTO": "Auto",
    "BAJFINANCE": "Banking & Financial Services",
    "BAJAJFINSV": "Banking & Financial Services",
    "BEL": "Defence & Aerospace",
    "BHARTIARTL": "Telecom",
    "CIPLA": "Pharma",
    "COALINDIA": "Metals & Mining",
    "DRREDDY": "Pharma",
    "EICHERMOT": "Auto",
    "ETERNAL": "Consumer Internet",
    "GRASIM": "Infrastructure & Cement",
    "HCLTECH": "IT",
    "HDFCBANK": "Banking & Financial Services",
    "HDFCLIFE": "Banking & Financial Services",
    "HINDALCO": "Metals & Mining",
    "HINDUNILVR": "FMCG",
    "ICICIBANK": "Banking & Financial Services",
    "INDIGO": "Airlines",
    "INFY": "IT",
    "ITC": "FMCG",
    "JIOFIN": "Banking & Financial Services",
    "JSWSTEEL": "Metals & Mining",
    "KOTAKBANK": "Banking & Financial Services",
    "LT": "Infrastructure & Cement",
    "M&M": "Auto",
    "MARUTI": "Auto",
    "MAXHEALTH": "Pharma",
    "NESTLEIND": "FMCG",
    "NTPC": "Power",
    "ONGC": "Energy & Oil-Gas",
    "POWERGRID": "Power",
    "RELIANCE": "Energy & Oil-Gas",
    "SBILIFE": "Banking & Financial Services",
    "SBIN": "Banking & Financial Services",
    "SHRIRAMFIN": "Banking & Financial Services",
    "SUNPHARMA": "Pharma",
    "TATACONSUM": "FMCG",
    "TATASTEEL": "Metals & Mining",
    "TCS": "IT",
    "TECHM": "IT",
    "TITAN": "Consumer Durables",
    "TRENT": "Consumer Durables",
    "ULTRACEMCO": "Infrastructure & Cement",
    "WIPRO": "IT",
    "TMPV": "Auto",
}

# --------------------------------------------------------------------------
# SENSEX 30 constituents (NSE trading symbol -> sector)
# --------------------------------------------------------------------------
SENSEX_30 = {
    "BAJFINANCE": "Banking & Financial Services",
    "BEL": "Defence & Aerospace",
    "SBIN": "Banking & Financial Services",
    "TITAN": "Consumer Durables",
    "HDFCBANK": "Banking & Financial Services",
    "INFY": "IT",
    "KOTAKBANK": "Banking & Financial Services",
    "TRENT": "Consumer Durables",
    "RELIANCE": "Energy & Oil-Gas",
    "TATASTEEL": "Metals & Mining",
    "LT": "Infrastructure & Cement",
    "M&M": "Auto",
    "HINDUNILVR": "FMCG",
    "ASIANPAINT": "Consumer Durables",
    "ITC": "FMCG",
    "SUNPHARMA": "Pharma",
    "ICICIBANK": "Banking & Financial Services",
    "AXISBANK": "Banking & Financial Services",
    "HCLTECH": "IT",
    "BHARTIARTL": "Telecom",
    "MARUTI": "Auto",
    "ULTRACEMCO": "Infrastructure & Cement",
    "TCS": "IT",
    "NTPC": "Power",
    "TECHM": "IT",
    "POWERGRID": "Power",
    "ADANIPORTS": "Infrastructure & Cement",
    "BAJAJFINSV": "Banking & Financial Services",
    "INDIGO": "Airlines",
    "ETERNAL": "Consumer Internet",
}

# Index membership is a maintained snapshot. Nifty 50 membership was cross-checked against
# June 2026 constituent material (before the Sep-2026 rebalance); Sensex against the
# Aug-2026 HDFC Sensex ETF basket. The app must never silently claim these are live.
INDEX_CONSTITUENTS_LAST_VERIFIED = "2026-08-20"

# Combined universe (union of both indices, de-duplicated) for the stock selector
ALL_STOCKS = {**NIFTY_50, **SENSEX_30}

# --------------------------------------------------------------------------
# F&O (Futures & Options) eligible stock universe (NSE)
# --------------------------------------------------------------------------
# NSE reviews F&O eligibility quarterly based on criteria like Market Wide
# Position Limits and average daily traded value/delivery -- this list can
# drift from the live official list over time (stocks get added/removed
# each review cycle). It is a best-effort compiled snapshot for populating
# the options-underlying selector, NOT a live NSE eligibility feed. If a
# stock here has since been removed from F&O, the live option-chain fetch
# (`options_chain.py`, sourced from Kite's own instrument dump) will simply
# come back empty for it -- the UI already handles that gracefully -- and
# conversely any newly-F&O-eligible stock not yet added here just won't
# appear in the dropdown until this list is updated. Cross-check against
# NSE's published F&O stock list (nseindia.com) if exact current
# eligibility matters for your use case.
FNO_STOCKS = {
    **ALL_STOCKS,
    "TMPV": "Auto",
    # --- Banking & Financial Services ---
    "AUBANK": "Banking & Financial Services", "BANDHANBNK": "Banking & Financial Services",
    "FEDERALBNK": "Banking & Financial Services", "IDFCFIRSTB": "Banking & Financial Services",
    "PNB": "Banking & Financial Services", "BANKBARODA": "Banking & Financial Services",
    "CANBK": "Banking & Financial Services", "CHOLAFIN": "Banking & Financial Services",
    "PFC": "Banking & Financial Services", "RECLTD": "Banking & Financial Services",
    "SBICARD": "Banking & Financial Services", "MUTHOOTFIN": "Banking & Financial Services",
    "LICHSGFIN": "Banking & Financial Services", "M&MFIN": "Banking & Financial Services",
    "IEX": "Banking & Financial Services", "MFSL": "Banking & Financial Services",
    "ICICIGI": "Banking & Financial Services", "ICICIPRULI": "Banking & Financial Services",
    "IDFC": "Banking & Financial Services", "MANAPPURAM": "Banking & Financial Services",
    "PEL": "Banking & Financial Services", "POONAWALLA": "Banking & Financial Services",
    "L&TFH": "Banking & Financial Services",
    # --- IT ---
    "LTIM": "IT", "MPHASIS": "IT", "PERSISTENT": "IT", "COFORGE": "IT",
    "LTTS": "IT", "OFSS": "IT", "TATAELXSI": "IT", "KPITTECH": "IT",
    # --- Auto & Ancillaries ---
    "ASHOKLEY": "Auto", "TVSMOTOR": "Auto", "BALKRISIND": "Auto", "MOTHERSON": "Auto",
    "BOSCHLTD": "Auto", "MRF": "Auto", "EXIDEIND": "Auto", "BHARATFORG": "Auto",
    "APOLLOTYRE": "Auto",
    # --- Pharma & Healthcare ---
    "LUPIN": "Pharma", "AUROPHARMA": "Pharma", "BIOCON": "Pharma", "ALKEM": "Pharma",
    "TORNTPHARM": "Pharma", "ZYDUSLIFE": "Pharma", "IPCALAB": "Pharma", "GLENMARK": "Pharma",
    "LAURUSLABS": "Pharma", "MAXHEALTH": "Pharma", "SYNGENE": "Pharma", "ABBOTINDIA": "Pharma",
    "GRANULES": "Pharma",
    # --- FMCG ---
    "DABUR": "FMCG", "MARICO": "FMCG", "GODREJCP": "FMCG", "COLPAL": "FMCG",
    "UBL": "FMCG", "VBL": "FMCG", "PATANJALI": "FMCG", "UNITDSPR": "FMCG",
    # --- Metals & Mining ---
    "VEDL": "Metals & Mining", "SAIL": "Metals & Mining", "NMDC": "Metals & Mining",
    "NATIONALUM": "Metals & Mining", "JINDALSTEL": "Metals & Mining", "HINDZINC": "Metals & Mining",
    "HINDCOPPER": "Metals & Mining", "APLAPOLLO": "Metals & Mining",
    # --- Energy & Oil-Gas ---
    "IOC": "Energy & Oil-Gas", "GAIL": "Energy & Oil-Gas", "PETRONET": "Energy & Oil-Gas",
    "IGL": "Energy & Oil-Gas", "MGL": "Energy & Oil-Gas", "OIL": "Energy & Oil-Gas",
    "ATGL": "Energy & Oil-Gas", "GUJGASLTD": "Energy & Oil-Gas",
    # --- Infrastructure & Cement ---
    "AMBUJACEM": "Infrastructure & Cement", "SHREECEM": "Infrastructure & Cement",
    "ACC": "Infrastructure & Cement", "DALBHARAT": "Infrastructure & Cement",
    "RAMCOCEM": "Infrastructure & Cement", "IRCTC": "Infrastructure & Cement",
    "CONCOR": "Infrastructure & Cement", "GMRAIRPORT": "Infrastructure & Cement",
    "NBCC": "Infrastructure & Cement", "NCC": "Infrastructure & Cement", "RVNL": "Infrastructure & Cement",
    "IRFC": "Infrastructure & Cement", "PNCINFRA": "Infrastructure & Cement",
    "KEC": "Infrastructure & Cement", "HAL": "Infrastructure & Cement", "BEL": "Infrastructure & Cement",
    "BHEL": "Infrastructure & Cement", "CUMMINSIND": "Infrastructure & Cement",
    "SIEMENS": "Infrastructure & Cement", "ABB": "Infrastructure & Cement",
    "POLYCAB": "Infrastructure & Cement", "HAVELLS": "Consumer Durables",
    # --- Consumer Durables / Retail ---
    "DIXON": "Consumer Durables", "VOLTAS": "Consumer Durables", "CROMPTON": "Consumer Durables",
    "DMART": "Consumer Durables", "PAGEIND": "Consumer Durables", "RELAXO": "Consumer Durables",
    "PIDILITIND": "Consumer Durables",
    # --- Realty ---
    "DLF": "Realty", "GODREJPROP": "Realty", "OBEROIRLTY": "Realty", "PHOENIXLTD": "Realty",
    "PRESTIGE": "Realty", "LODHA": "Realty",
    # --- Telecom ---
    "IDEA": "Telecom", "INDUSTOWER": "Telecom",
    # --- Media & Diversified ---
    "PVRINOX": "Media", "SUNTV": "Media", "ADANIENSOL": "Diversified", "ADANIGREEN": "Diversified",
    "ADANIPOWER": "Diversified", "ABCAPITAL": "Diversified", "ABFRL": "Diversified",
    "ZOMATO": "Diversified", "NYKAA": "Diversified",
    "PAYTM": "Diversified", "POLICYBZR": "Diversified", "DELHIVERY": "Diversified",
    "LTF": "Banking & Financial Services",
    # --- Power ---
    "TATAPOWER": "Power", "TORNTPOWER": "Power", "JSWENERGY": "Power", "NHPC": "Power",
    "SJVN": "Power",
    # --- Chemicals & Others ---
    "UPL": "Diversified", "SRF": "Diversified", "PIIND": "Diversified", "DEEPAKNTR": "Diversified",
    "NAVINFLUOR": "Diversified", "AARTIIND": "Diversified", "GNFC": "Diversified",
    "COROMANDEL": "Diversified", "TATACHEM": "Diversified", "ASTRAL": "Diversified",
    "SUPREMEIND": "Diversified", "JUBLFOOD": "FMCG", "GLAND": "Pharma", "METROPOLIS": "Pharma",
    "LALPATHLAB": "Pharma", "CGPOWER": "Consumer Durables", "KALYANKJIL": "Consumer Durables",
    "TIINDIA": "Auto", "SONACOMS": "Auto",
}
# Remove any accidental key artifacts from copy/paste (defensive cleanup)
FNO_STOCKS = {k.strip(): v for k, v in FNO_STOCKS.items() if k.strip()}
# Surfaced in the UI wherever this list drives strike/order choices, so staleness is visible
# to the user rather than a silent assumption buried in a code comment -- update this date
# whenever the list above is manually cross-checked against NSE's published F&O universe.
FNO_STOCKS_LAST_VERIFIED = "2026-06-15"

# --------------------------------------------------------------------------
# F&O Index derivatives (the most heavily-traded contracts on NSE/BSE)
# --------------------------------------------------------------------------
# `kite_quote_key` is the exact "EXCHANGE:TRADINGSYMBOL" key Kite Connect's
# quote()/ohlc() APIs expect for the index SPOT value (not a tradable
# equity instrument, so it needs its own lookup path rather than
# `kite.instruments()` symbol resolution). `yf_ticker` is the yfinance
# fallback ticker for demo-mode spot price display (option CHAINS still
# require live Kite -- yfinance has no NSE/BSE F&O data at all).
FNO_INDICES = {
    "NIFTY": {"kite_quote_key": "NSE:NIFTY 50", "yf_ticker": "^NSEI", "sector": "Index"},
    "BANKNIFTY": {"kite_quote_key": "NSE:NIFTY BANK", "yf_ticker": "^NSEBANK", "sector": "Index"},
    "FINNIFTY": {"kite_quote_key": "NSE:NIFTY FIN SERVICE", "yf_ticker": "NIFTY_FIN_SERVICE.NS", "sector": "Index"},
    "MIDCPNIFTY": {"kite_quote_key": "NSE:NIFTY MID SELECT", "yf_ticker": "NIFTYMIDCAP150.NS", "sector": "Index"},
    "SENSEX": {"kite_quote_key": "BSE:SENSEX", "yf_ticker": "^BSESN", "sector": "Index"},
    "BANKEX": {"kite_quote_key": "BSE:BANKEX", "yf_ticker": "BSE-BANK.BO", "sector": "Index"},
}

# --------------------------------------------------------------------------
# Macro event dates that are explicitly published/known. Do not use recurrence
# arithmetic to manufacture dates; events.py intentionally ignores any template
# that has no explicit `dates` list.
# --------------------------------------------------------------------------
MACRO_EVENT_TEMPLATES = [
    # Exact published 2026 FOMC decision dates from the Federal Reserve calendar.
    {"name": "US Fed FOMC Rate Decision", "type": "Macro", "dates": [
        "2026-09-16", "2026-10-28", "2026-12-09"
    ]},
    # Union Budget date is constitutionally/administratively scheduled around Feb 1;
    # the exact 2027 presentation date should be confirmed from the Government before display.
    {"name": "Union Budget (India) — indicative", "type": "Macro", "dates": ["2027-02-01"]},
]


# --------------------------------------------------------------------------
# App-wide thresholds / cache settings
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Settings:
    QUOTE_CACHE_TTL: int = 5          # seconds, live quote cache
    HISTORICAL_CACHE_TTL: int = 300   # seconds, historical candle cache
    NEWS_CACHE_TTL: int = 600         # seconds
    RVOL_SPIKE_THRESHOLD: float = 2.0     # relative volume considered a "spike"
    RVOL_HIGH_THRESHOLD: float = 1.5
    MONTE_CARLO_SIMULATIONS: int = 2000
    MONTE_CARLO_HORIZON_DAYS: int = 10
    RISK_FREE_RATE: float = 0.065     # approx. India 10Y G-Sec, used in drift estimates
    NIFTY_BENCHMARK_SYMBOL: str = "^NSEI"   # yfinance ticker for Nifty 50 index (beta calc)
    INDIA_VIX_YF_TICKER: str = "^INDIAVIX"
    # --- Paper Trading ---
    PAPER_TRADING_STARTING_CAPITAL: float = 100_000.0
    PAPER_TRADING_MIN_CAPITAL: float = 100_000.0          # ₹1,00,000
    PAPER_TRADING_MAX_CAPITAL: float = 100_000_000.0      # ₹10,00,00,000 (10 crore)
    PAPER_TRADING_DB_PATH: str = "data/paper_trading.db"
    # --- Options ---
    OPTION_CHAIN_STRIKE_WINDOW: int = 10   # number of strikes above/below ATM to fetch
    OPTION_MIN_OI: int = 500                # minimum open interest for a leg to be considered liquid
    OPTION_MAX_SPREAD_RATIO: float = 0.15   # max (ask-bid)/ltp ratio for a leg to be considered liquid
    # --- AI Screener ---
    SCREENER_CACHE_TTL: int = 900     # seconds
    SCREENER_TOP_N_DEFAULT: int = 10
    # --- Earnings Estimates ---
    ESTIMATES_CACHE_TTL: int = 3600   # seconds
    # --- Trained ML Model ---
    ML_MODEL_CACHE_TTL: int = 86_400      # seconds (24h) -- auto-retrains daily on fresh data
    ML_FORWARD_HORIZON_DAYS: int = 5      # predict: will price be up this many trading days ahead
    ML_BULLISH_RETURN_THRESHOLD_PCT: float = 1.5   # forward return must exceed this to label "bullish"
    ML_MIN_TRAINING_ROWS: int = 1000      # minimum pooled training rows before we trust the model
    ML_TRAIN_TEST_SPLIT_FRACTION: float = 0.75      # chronological split point (time-based, no shuffling)
    ML_CV_FOLDS: int = 4                  # walk-forward TimeSeriesSplit folds for honest CV metrics
    # --- Decision Snapshot weighting (ML price model / rule score / MTF consensus / news ML sentiment) ---
    DECISION_ML_WEIGHT: float = 0.40
    DECISION_RULE_WEIGHT: float = 0.25
    DECISION_MTF_WEIGHT: float = 0.20
    DECISION_NEWS_WEIGHT: float = 0.15
    # --- News ML Sentiment ---
    NEWS_ML_MODEL_NAME: str = "ProsusAI/finbert"   # BERT genuinely fine-tuned on financial text (Hugging Face Hub)
    NEWS_ML_CACHE_TTL: int = 600       # seconds
    NEWS_ML_MAX_HEADLINES: int = 20    # cap per-stock inference batch size
    NEWS_ML_RECENCY_HALFLIFE_HOURS: float = 12.0   # recency-weighting decay for aggregating headline scores


SETTINGS = Settings()

# Approximate current (as configured) Indian discount-broker equity delivery
# charges, applied per executed paper-trading order for realism. These are
# illustrative/representative rates (Zerodha-style discount broker, delivery
# equity), NOT live-fetched, and can drift from actual current regulatory
# rates over time -- they exist to make paper P&L reflect real trading
# friction, not to be a source of truth for real tax/brokerage calculations.
@dataclass(frozen=True)
class ChargeRates:
    # Zerodha published schedule checked 2026-08-20. These are configuration
    # snapshots, not a regulatory feed; re-check before using for real-money
    # accounting because taxes/fees can change.
    EQUITY_DELIVERY_BROKERAGE_PCT: float = 0.0
    EQUITY_DELIVERY_STT_BUY_PCT: float = 0.001
    EQUITY_DELIVERY_STT_SELL_PCT: float = 0.001
    EQUITY_TRANSACTION_PCT: float = 0.0000307       # NSE 0.00307%
    EQUITY_SEBI_PCT: float = 0.0000010               # ₹10/crore
    EQUITY_STAMP_DUTY_BUY_PCT: float = 0.00015       # 0.015%
    OPTION_BROKERAGE_PER_ORDER: float = 20.0
    OPTION_TRANSACTION_PCT: float = 0.0003553        # NSE 0.03553% of premium
    OPTION_SEBI_PCT: float = 0.0000010
    OPTION_STT_SELL_PCT: float = 0.0015              # 0.15% of premium
    OPTION_STAMP_DUTY_BUY_PCT: float = 0.00003       # 0.003%
    GST_PCT: float = 0.18


CHARGE_RATES = ChargeRates()


# --------------------------------------------------------------------------
# Portfolio risk settings: VaR, stress-test scenarios, and exposure limits
# --------------------------------------------------------------------------
# These limits are configurable guardrails for the PAPER TRADING book, not a
# real broker/exchange enforcement mechanism -- breaching one just highlights
# a warning in the Risk & Portfolio tab, it does not block an order.
@dataclass(frozen=True)
class RiskLimits:
    MAX_SINGLE_POSITION_EXPOSURE_PCT: float = 20.0   # one position's mkt value vs total portfolio value
    MAX_SECTOR_EXPOSURE_PCT: float = 35.0            # one sector's combined mkt value vs total portfolio value
    MAX_PORTFOLIO_DELTA_PCT_OF_CAPITAL: float = 150.0  # |delta-equivalent notional| vs initial capital
    VAR_CONFIDENCE_LEVELS: tuple = (0.95, 0.99)
    VAR_HORIZON_DAYS: int = 1
    # VaR is now computed THREE ways (zero-corr / sector-corr / full-corr) -- see
    # risk_engine.compute_var docstring for the full methodology. This is the
    # correlation assumed BETWEEN positions in the SAME sector for the "sector_corr"
    # (recommended/default-displayed) figure -- an empirical ballpark for Indian
    # equities, not a fitted number from this app's own data.
    VAR_SAME_SECTOR_CORRELATION: float = 0.6


RISK_LIMITS = RiskLimits()

# Stress-test scenarios shown in the Risk & Portfolio tab: each is a shock to
# the underlying spot price (%) and, independently, a shock to implied
# volatility (in IV percentage points, applied only to option positions).
# Equity positions ignore vol_shock_pts (no optionality to reprice).
STRESS_SCENARIOS = [
    {"label": "Flat", "spot_shock_pct": 0.0, "vol_shock_pts": 0.0},
    {"label": "-3% Spot", "spot_shock_pct": -3.0, "vol_shock_pts": 0.0},
    {"label": "+3% Spot", "spot_shock_pct": 3.0, "vol_shock_pts": 0.0},
    {"label": "-5% Spot", "spot_shock_pct": -5.0, "vol_shock_pts": 0.0},
    {"label": "+5% Spot", "spot_shock_pct": 5.0, "vol_shock_pts": 0.0},
    {"label": "-10% Spot (Crash)", "spot_shock_pct": -10.0, "vol_shock_pts": 8.0},
    {"label": "+10% Spot (Melt-up)", "spot_shock_pct": 10.0, "vol_shock_pts": -3.0},
    {"label": "Vol Spike (+10 IV pts)", "spot_shock_pct": 0.0, "vol_shock_pts": 10.0},
    {"label": "Vol Crush (-8 IV pts)", "spot_shock_pct": 0.0, "vol_shock_pts": -8.0},
]

# Approximate NSE F&O lot sizes (illustrative; NSE revises these periodically --
# always confirm the live lot size from the Kite instrument dump before real trading).
# Used only as a LAST-RESORT fallback when the live lookup (options_chain.get_live_lot_size,
# sourced directly from Kite's NFO instrument dump) is unavailable. Falls back to 1 if unlisted.
# Legacy fallback only. Live NFO lot size from Kite is authoritative; paper options are disabled without it.
APPROX_LOT_SIZES = {
    "NIFTY": 25, "BANKNIFTY": 15, "FINNIFTY": 40, "MIDCPNIFTY": 75, "SENSEX": 10, "BANKEX": 15,
    "RELIANCE": 500, "TCS": 175, "HDFCBANK": 550, "ICICIBANK": 700,
    "INFY": 400, "SBIN": 750, "TATAMOTORS": 1425, "TATASTEEL": 5500,
    "ITC": 1600, "AXISBANK": 625, "KOTAKBANK": 400, "LT": 300,
    "WIPRO": 3000, "HCLTECH": 700, "TECHM": 700, "MARUTI": 100,
    "BAJFINANCE": 125, "BAJAJFINSV": 500, "M&M": 350, "SUNPHARMA": 700,
    "TITAN": 200, "ASIANPAINT": 300, "ADANIENT": 300, "ADANIPORTS": 800,
    "JSWSTEEL": 1350, "HINDALCO": 1400, "COALINDIA": 2100, "ONGC": 3850,
    "BPCL": 1800, "NTPC": 2250, "POWERGRID": 2700, "ULTRACEMCO": 100,
    "NESTLEIND": 40, "BRITANNIA": 200, "CIPLA": 650, "DRREDDY": 125,
    "APOLLOHOSP": 125, "DIVISLAB": 200, "EICHERMOT": 175, "HEROMOTOCO": 300,
    "INDUSINDBK": 500, "GRASIM": 250, "HDFCLIFE": 1100, "SBILIFE": 375,
    "TATACONSUM": 900, "SHRIRAMFIN": 300, "ZOMATO": 3425, "PAYTM": 900,
    "IDEA": 71000, "DLF": 1650, "TRENT": 100, "IRCTC": 1000,
}
DEFAULT_LOT_SIZE = 1

# yfinance ticker suffix for NSE-listed stocks (used for backup data / news / beta calc)
YF_SUFFIX = ".NS"


def yf_ticker(symbol: str) -> str:
    """Convert an NSE trading symbol to its Yahoo Finance ticker."""
    return f"{symbol.replace('&', '-')}{YF_SUFFIX}"
