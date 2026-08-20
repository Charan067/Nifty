# 📈 Nifty & Sensex Analytics Terminal

A hardened Streamlit analytics dashboard for deep fundamental, event, technical,
and news analytics on **Nifty 50** and **Sensex 30** constituents, powered by
**Zerodha Kite Connect** for live market data (with an automatic `yfinance`
fallback so the app is still usable before you authenticate).

---

## ✨ Features

| Area | Capability |
|---|---|
| **Live Data** | CMP, OHLC, volume, market depth via Kite Connect; multi-timeframe candles (1m/5m/15m/1h/Daily/Weekly) |
| **🎯 Decision Snapshot** | One glanceable verdict (STRONG BUY → STRONG SELL) per stock, blending the trained ML model, rule-based score, and multi-timeframe consensus, plus illustrative ATR-based entry/stop-loss/target |
| **🧠 Trained ML Model** | A genuinely trained scikit-learn RandomForest classifier (not hand-crafted rules) with honest backtested accuracy, AUC, and a naive-baseline comparison shown before any prediction |
| **Event Engine** | Historical earnings/RBI/Budget/Fed reaction analysis (return %, RVOL, ATR expansion), upcoming event calendar, expected post-event swing (historical-vol proxy for IV) |
| **Volume & Volatility** | VMA, RVOL, ATR, Beta (vs Nifty 50), annualized Historical Volatility, Accumulation/Distribution divergence detection, India VIX correlation |
| **News & Sentiment** | Google News + Yahoo Finance RSS aggregation, TextBlob sentiment tagging (Positive/Negative/Neutral) |
| **Technical Engine** | RSI, MACD, EMA 20/50/200, Bollinger Bands, Classic Pivot Points, Supertrend — computed across 15m/1h/Daily/Weekly with a consensus matrix |
| **Projections** | Monte Carlo (GBM) simulation + ATR-based scenario corridor (Bullish/Base/Bearish), event-aware volatility widening |
| **💰 Live Paper Trading** | ₹1,00,000 virtual capital, MARKET + LIMIT orders (limit orders fill automatically as live prices cross), live bid/ask-aware execution, approximate real Indian brokerage/STT/GST/stamp-duty charges, Square Off All, live equity curve |
| **🤖 AI Stock Screener** | Rule-based composite ranking AND the trained ML model shown side by side, with per-stock reasoning |
| **Upcoming Results & Estimates** | Analyst-consensus EPS, revenue, and derived net-profit estimates per stock, plus sector-level growth expectations |
| **Valuation-Earnings Mismatch Screener** | Flags rich-PE/weak-growth stocks (correction risk), cheap-PE/strong-growth stocks the market hasn't re-rated, and earnings beats/misses that produced little to no price reaction |
| **UI** | Modern dark-themed Streamlit dashboard with interactive Plotly charts, organized into 5 tabs |

---

## 1. Prerequisites

- Python 3.10+
- A [Zerodha Kite Connect](https://kite.trade) developer account (₹2000/month subscription for API access) — **optional**, the app runs in Demo Mode on delayed `yfinance` data without it
- Internet access (for Kite API, yfinance, and RSS news feeds)

## 2. Installation

```bash
# 1. Clone / copy this project folder, then create a virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies (includes transformers + torch for ML news
#    sentiment -- see note below if you'd rather skip that heavy install)
pip install -r requirements.txt
```

**Optional lighter install**: `transformers` + `torch` (for FinBERT ML news sentiment) are the two heaviest dependencies in `requirements.txt` -- several hundred MB combined, plus a one-time model download from Hugging Face Hub on first use. If you'd rather skip this, just remove those two lines before running `pip install -r requirements.txt` (or `pip uninstall transformers torch` after). **The app runs perfectly fine without them** -- ML news sentiment automatically falls back to the existing TextBlob-based scoring, clearly labeled as a fallback in the UI so you always know which one actually ran.

## 3. Zerodha Kite Connect Setup (for live data)

1. Register an app at [developers.kite.trade](https://developers.kite.trade) to obtain your `api_key` and `api_secret`.
2. Set your app's **Redirect URL** to any URL you control (e.g. `http://localhost:8501` if you just want to copy the `request_token` manually from the browser's address bar after redirect).
3. Launch the app (`streamlit run app.py`) and open the **🔐 Kite Connect Authentication** panel in the sidebar.
4. Enter your `api_key` / `api_secret`, click the generated login link, complete the Zerodha login + 2FA flow in your browser.
5. Zerodha will redirect you to your Redirect URL with a `request_token=...` query parameter — copy that token back into the sidebar and click **Generate Access Token**.
6. The app now pulls **live** data for the rest of the session. Kite access tokens expire daily (~6 AM IST) and must be regenerated each trading day — this is a Kite Connect platform limitation, not a bug.

> **Running without Kite credentials:** the app works immediately in **Demo Mode**, using `yfinance`'s free (delayed ~15 min) data for quotes, historical candles, and Beta/VIX calculations. This is useful for development, demos, and non-trading-hours browsing.

## 4. Important production-readiness notes

This project is **decision-support / paper-trading software, not a production brokerage system**.

- **Live prices:** Kite Connect is the authoritative live source when authenticated. `yfinance` is a fallback and can be delayed/stale; the UI labels the source.
- **Index membership:** Nifty 50 and Sensex 30 are maintained snapshots and carry a verification date. They are not silently treated as live index feeds.
- **F&O lot sizes:** option orders require the current lot size from Kite's NFO instrument dump. Stale hard-coded lot sizes are not accepted for option orders.
- **Trading charges:** paper-trading charges use a dated Zerodha schedule snapshot. They are estimates, not a regulatory/tax ledger.
- **Paper database:** SQLite is suitable for local/single-instance paper trading. Streamlit Cloud/local ephemeral storage is not a durable multi-region database. For a serious deployment, set `PAPER_TRADING_DB_PATH` to a durable database service or replace the persistence layer with PostgreSQL.
- **Guest identity:** the URL guest key is an account selector, not authentication. Anyone with the URL can access that guest paper account. Do not use this mechanism for real money or private user data. A real deployment should use OAuth/Streamlit authentication and bind the account to the authenticated subject.
- **ML validation:** the RandomForest validation uses purged chronological folds so training labels cannot overlap the test period. The reported result is still historical validation, not a guarantee of future performance.
- **Macro events:** the app no longer invents RBI/FOMC/CPI dates using arbitrary recurrence intervals. Only explicitly dated events are shown.

## 5. Run the App

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (typically `http://localhost:8501`).

---

## 6. New Feature Details

### 🎯 Decision Snapshot (Tab 1, top of page)
One glanceable card per stock: a big colored **STRONG BUY / BUY / HOLD / SELL / STRONG SELL** badge, a combined 0-100 score, and illustrative ATR-based entry/stop-loss/target levels -- so you can act on the dashboard's signals without reading every section. It blends four things this app already computes:
- **Trained ML price model probability** (40% weight, see below) -- excluded from the blend (weight redistributed to the rest) until you've trained the model at least once in the AI Screener tab.
- **Rule-based composite score** (25% weight, see AI Screener below) -- computed on the currently selected Chart Timeframe, so it genuinely changes when you switch timeframes.
- **Multi-timeframe technical consensus** (20% weight) -- how many of 15m/1h/Daily/Weekly are trending bullish.
- **ML news sentiment** (15% weight, see below) -- FinBERT when available, TextBlob fallback otherwise.

This is a **convenience summary of existing signals, not a fifth independent model**, and the stop-loss/target are mechanical ATR multiples (1.5x / 2.5x) based on the selected timeframe's ATR, not a trade recommendation. Always size and manage risk yourself -- this is decision-support, not investment advice.

### 🧠 Trained ML Price Model (inside the AI Stock Screener tab)
A **genuinely trained** scikit-learn `RandomForestClassifier` (200 decision trees), fit on this app's own historical technical data pooled across whatever universe you last scanned -- a real "black box" in the technical sense (its combined vote isn't reducible to a simple readable formula), as opposed to the transparent rule-based score next to it.

**What it predicts:** the probability that a stock rises more than `config.SETTINGS.ML_BULLISH_RETURN_THRESHOLD_PCT` (default 1.5%) over the next `ML_FORWARD_HORIZON_DAYS` (default 5) trading days, based on RSI, MACD, EMA spreads, Bollinger %B, ATR%, RVOL, historical volatility, and 5/10/20-day momentum. **Deliberately pinned to Daily data regardless of the sidebar's Chart Timeframe** -- feeding it 15m/1h-computed indicators would be statistically invalid (a distribution the model never trained on), so unlike the rule score, this component intentionally does not change when you switch timeframes. The Monte Carlo projection (Section 1) is Daily-pinned for the same reason.

**Honesty, by design, not just by disclaimer:**
- Evaluated with a **chronological (not shuffled) train/test split** -- the reported accuracy is a genuine walk-forward check, not leakage from the future.
- The UI always shows **holdout accuracy, precision, recall, AUC, AND the naive majority-class baseline together**, so a good-looking accuracy number can be judged in context. If the model doesn't beat the naive baseline on a given scan, the UI says so explicitly with a warning.
- Short-horizon stock direction is close to a coin flip in efficient markets -- don't expect (and don't be sold on) a model that reliably beats that.
- Auto-retrains every `ML_MODEL_CACHE_TTL` seconds (default 24h) on whatever fresh data is available, so it stays current for long-running use; a "Train / Retrain Model Now" button forces an immediate refresh.
- Needs `config.SETTINGS.ML_MIN_TRAINING_ROWS` (default 1000) pooled rows before it will train at all -- scan a reasonably sized universe (Combined or a full index) for it to have enough data.
- **Past accuracy does not guarantee future performance. This is a statistical, backtested tool -- not investment advice.**

### 📰 ML News Sentiment (Decision Snapshot + Section 4)
Genuine ML classification of live news headlines via **FinBERT** (`ProsusAI/finbert`), a BERT model actually fine-tuned on financial text -- as opposed to `news_sentiment.py`'s lexicon-based TextBlob scoring (which is still shown alongside it for comparison).

- **Requires the optional `transformers` + `torch` packages** (see Installation below) -- a genuinely heavy dependency with a one-time model download from Hugging Face Hub on first use. **Without them, the app runs perfectly fine** and automatically falls back to the TextBlob score instead, with the method (`finbert` vs `textblob_fallback`) always shown explicitly in the UI so you're never misled about which one actually ran.
- Aggregates headline-level sentiment into one 0-100 score + verdict, **weighted by recency** (an exponential half-life, default 12h, so a fresh headline matters more than a week-old one) -- verified this weighting actually shifts the aggregate score when tested with mocked headline timing.
- Shows the 3 most-impactful headlines (confidence × recency) as transparent evidence for the score, the same "show your reasoning" pattern used elsewhere in the app.
- **Scoped to the single selected stock** (Decision Snapshot / Section 4), not the full-universe AI Screener -- running BERT inference over dozens of headlines for every stock in a 100+ stock scan would be far too slow for an interactive scan.
- **Testing caveat**: this sandbox's network doesn't reach Hugging Face Hub, so the actual FinBERT download/inference couldn't be end-to-end verified during development -- only the aggregation/scoring logic (tested with mocked model outputs matching FinBERT's real output format) and the graceful-fallback path (tested for real, since `transformers` genuinely isn't installed here). It follows the standard `transformers.pipeline("sentiment-analysis", model=...)` API and should work correctly with internet access in your environment.

### 💰 Live Paper Trading (Tab 2)
- Starts with a virtual **₹1,00,000**, persisted in a local SQLite file (`paper_trading.db`) so your positions survive app restarts -- built for long-term, ongoing use.
- **MARKET and LIMIT orders.** Market fills instantly at the price you confirm (defaulting to the live Ask for buys / Bid for sells, when Kite market depth is available). Limit orders sit **Pending** and fill automatically once the live price crosses your limit -- checked on every page render, including autorefresh ticks, so leave autorefresh on (sidebar) for limit orders to trigger promptly. This is polling-based, not true tick-by-tick matching: a fill happens next time the app checks, not the exact instant the price crosses.
- **Approximate real Indian brokerage/STT/exchange/SEBI/GST/stamp-duty charges** are applied to every fill (see `config.CHARGE_RATES` and the in-app "Simulated Charges Assumptions" expander) so paper P&L reflects real trading friction, not a frictionless fantasy. These are illustrative representative rates, not a live regulatory feed.
- **Live bid/ask** shown alongside LTP for both equity and options (from Kite market depth when authenticated).
- **Square Off All** closes every open position at current live prices in one click.
- **Live equity curve** chart of total portfolio value, with a new point recorded every render.
- Supports **equity** (any Nifty 50 / Sensex 30 stock) and **options** on **the full NSE F&O universe**: 6 index derivatives (NIFTY, BANKNIFTY, FINNIFTY, MIDCPNIFTY, SENSEX, BANKEX) plus 200+ F&O-eligible stocks (`config.FNO_STOCKS`), selectable via an Index/Stock toggle in the Options order form. **Options require a live Kite Connect session** -- `yfinance` has no NSE F&O data.
  - The F&O stock list is a **compiled snapshot, not a live NSE eligibility feed** -- NSE reviews F&O eligibility quarterly, so this list can drift over time. If a listed stock has since lost F&O eligibility, the live option-chain fetch (sourced from Kite's own instrument dump) simply comes back empty for it; the UI handles that gracefully. Cross-check nseindia.com if exact current eligibility matters.
  - Index spot prices are fetched via a dedicated Kite quote lookup (`config.FNO_INDICES`), with a yfinance fallback for demo-mode display (option chains themselves still require live Kite).
- **Long-only in this version**: a SELL can only reduce/close an existing position -- no short-selling or option-writing yet.
- **Real exchange lot sizes** are fetched live from Kite's NFO instrument dump for every order (the same source real brokers use) -- `config.APPROX_LOT_SIZES` is only a last-resort fallback (with a visible warning) if the live lookup fails.

### 🤖 AI Stock Screener (Tab 3)
Now shows **two engines side by side** on the same ranked table:
- **Rule Score**: a transparent, hand-crafted weighted formula (trend 30% + momentum 25% + volume interest 15% + volatility risk 15% + RSI positioning 15%), fully readable -- click "Inspect Individual Stock Reasoning" to see the plain-English reasons and component breakdown behind any stock's score.
- **ML Verdict / Bullish Probability**: output of the trained model described above, plus its full backtested metrics and a feature-importance chart, all shown *before* any prediction so you can calibrate how much to trust it.

Click **Run Screener** to scan (loops over every stock in the selected universe; can take 30-90s depending on data source) -- this also supplies the pooled historical data the ML model trains on.

### 📅 Upcoming Results & Estimates (Tab 4)
- Pulls **sell-side analyst consensus estimates** via Yahoo Finance: next earnings date, EPS estimate, revenue estimate, and their expected growth %.
- **Net Profit is derived** (EPS estimate × shares outstanding) since it isn't directly published by the data source -- labeled "(derived)" throughout.
- Sector Expectations panel aggregates average expected EPS/revenue growth by sector.
- Coverage varies by stock; smaller/less-analyst-covered names may show partial data.
- Click **Fetch Upcoming Estimates for Universe** to populate (loops over the universe, similar timing to the screener).

### 🔍 Valuation-Earnings Mismatch Screener (Tab 5)
Finds stocks where price hasn't caught up with fundamentals, using four rules:
1. **Overvalued: Rich PE, Weak Earnings Growth** -- PE well above sector peers (computed fresh each scan, not a fixed number) while forward EPS growth is weak/negative.
2. **Undervalued: Cheap PE, Strong Growth, Underreacted** -- PE well below sector peers with strong forward EPS growth, and the stock barely moved around its last earnings report.
3. **Earnings Beat, Muted Price Reaction** -- a strong EPS beat that the stock didn't react to.
4. **Earnings Miss, No Selloff (Complacency Risk)** -- a bad EPS miss the stock shrugged off.

A stock can trigger multiple flags at once (shown joined with `|`) -- that's a stronger signal. All thresholds are documented in-app under "Methodology & thresholds" and in `modules/valuation_mismatch.py`. EPS surprise % is computed directly from Reported EPS vs. EPS Estimate (not from yfinance's own surprise-% field, whose units have changed across versions). **Sector-relative PE** requires at least 2 successfully-scanned stocks in that sector during the run; smaller samples are noisier. Click **Scan Universe for Mismatches** to run (loops over the universe fetching PE, earnings surprise, and price-reaction data per stock -- expect 1-2 minutes).

## 7. Project Structure

```
nifty_analyzer/
├── app.py                    # Streamlit entrypoint — page layout & orchestration (4 tabs)
├── config.py                 # Nifty 50 / Sensex 30 constituents, sectors, settings
├── requirements.txt
├── paper_trading.db          # SQLite ledger (auto-created on first run, gitignore this)
├── .streamlit/config.toml    # Dark theme config
└── modules/
    ├── kite_client.py        # Kite Connect auth, session mgmt, retry/backoff wrapper
    ├── data_fetcher.py       # Unified data layer (Kite live + yfinance fallback), cached
    ├── indicators.py         # RSI, MACD, EMA, Bollinger, Pivot Points, Supertrend, ATR
    ├── volatility.py         # VMA, RVOL, Beta, Historical Volatility, A/D line
    ├── events.py             # Event reaction analyzer + upcoming event calendar
    ├── news_sentiment.py     # RSS aggregation (Google News/Yahoo) + TextBlob sentiment
    ├── projections.py        # Monte Carlo (GBM) + ATR scenario corridor generator
    ├── ai_model.py            # Trained scikit-learn RandomForest classifier + honest backtest metrics
    ├── news_ml.py             # FinBERT-based ML news sentiment, with TextBlob fallback
    ├── decision_engine.py     # Combines ML model + rule score + MTF consensus + news ML into one verdict
    ├── paper_trading.py       # SQLite-backed live-style trading engine (charges, limit orders, equity curve)
    ├── options_chain.py      # Live NFO option-chain retrieval via Kite instrument dump
    ├── ai_screener.py        # Rule-based composite stock ranking engine
    ├── earnings_estimates.py # Analyst EPS/revenue estimates + sector expectations
    ├── valuation_mismatch.py # PE-vs-sector / earnings-growth / price-reaction mismatch screener
    ├── dashboard_extra.py    # UI renderers for Paper Trading / Screener / Estimates / Mismatch tabs
    ├── time_utils.py         # Shared tz-naive timestamp normalization helpers
    └── ui_helpers.py         # Plotly chart builders, INR/number formatting
```

## 8. Error Handling & Resilience Notes

- **Kite rate limits / network errors**: `kite_client.py` wraps every API call with exponential-backoff retries (3 attempts) and raises a clean `KiteClientError` surfaced via `st.error` rather than crashing the app.
- **Expired/invalid access tokens**: detected immediately (not retried) and the user is prompted to re-authenticate.
- **Missing event/news data**: every fetch function in `events.py` / `news_sentiment.py` degrades gracefully to an empty result with an in-UI caption rather than raising, so one flaky data source never blocks the rest of the dashboard.
- **Missing historical data**: `data_fetcher.py` automatically falls back from Kite → yfinance; if both fail, the app shows a clear on-screen error instead of a stack trace.

## 9. Known Limitations (honestly documented, not hidden)

These were audited via direct code search, not guessed. Two are things this
build environment genuinely could not verify end-to-end (no network access
to Hugging Face Hub or Telegram's API from the sandbox this was built in) --
flagged explicitly rather than claimed as "done":

- **No real-time tick-by-tick streaming.** The whole app is POLL-based
  (`streamlit-autorefresh`, min interval 5s), not push-based. Prices,
  LIMIT-order fills, and SL/Target triggers only update as of the next
  poll, not the instant a price actually crosses. A real fix means running
  Kite's `KiteTicker` WebSocket client on a background thread with a
  thread-safe queue feeding into Streamlit's session state -- a genuine
  architecture change (thread lifecycle across Streamlit reruns is easy to
  get subtly wrong), and one that needs a **live Kite session to test**,
  which wasn't available while building this. Not implemented rather than
  shipped unverified.
- **FinBERT news-sentiment inference was never actually exercised.** This
  sandbox has no network route to `huggingface.co`, so only the TextBlob
  fallback path and the aggregation/labeling logic (via mocks) were
  tested -- real FinBERT model loading and inference have not been run
  end-to-end. `modules/news_ml.py`'s exception handling is defensive
  enough that a failed load should degrade to TextBlob cleanly, but that's
  inference from code reading, not a verified test.
- **Alerts (Telegram) send logic is unit-tested via mocks only** -- same
  root cause: no network route to `api.telegram.org` from this sandbox.
  Message formatting, trigger conditions, and retry/error handling are
  tested; an actual live send to a real bot has not been.
- **Backtesting** is available for the rule-based score and uses next-day-open execution, but it uses the current universe rather than reconstructing historical index membership, so survivorship bias remains.
- **VaR** is delta-normal with a simplified sector-block correlation model
  (see `risk_engine.compute_var` docstring) -- not a fitted covariance
  matrix. Margin (`margin_engine.py`) is a payoff-scan approximation, not
  real exchange SPAN.
- **`config.FNO_STOCKS`** is a manually-maintained snapshot (see
  `FNO_STOCKS_LAST_VERIFIED`), not a live feed from NSE -- can drift as
  NSE reviews F&O eligibility quarterly.

## 10. Extending the App

Ideas for further hardening toward a full production deployment:
- Replace the small explicitly-dated macro calendar with a maintained official-source feed for RBI/Fed/Budget/CPI dates, with source timestamps and validation.
- Persist Kite access tokens securely (e.g. encrypted at rest) instead of in Streamlit session state, if deploying multi-user.
- Add a scheduled background job (e.g. APScheduler) to pre-warm caches for the full Nifty 50 + Sensex 30 universe before market open.
- Address the items in Section 8 above, roughly in order of value: real-time streaming, then a rule-based-strategy backtester, then a live-refreshing F&O universe feed.
- **Trained ML model**: try LightGBM/XGBoost as a third ensemble member, add options-implied-vol skew and news-sentiment-score as features, persist/version trained models to disk instead of only the in-memory `st.cache_resource`.
- **Estimates**: pull a paid fundamentals feed for more complete Indian-stock analyst coverage than Yahoo Finance offers.


## 11. Disclaimer

This tool is for **informational and educational purposes only** and does not
constitute investment advice. All projections (Monte Carlo, ATR corridors,
expected event moves) are statistical estimates derived from historical data
and carry no guarantee of future accuracy. Always do your own research or
consult a SEBI-registered investment advisor before trading.

## Server-side daily P&L scheduler

Run `server_scheduler.py` as a separate process from Streamlit. It targets **15:35 Asia/Kolkata** on weekdays and has catch-up behavior if the process starts after the target time. It confirms that the NSE has a current NIFTY daily bar before writing a close row, so weekends/market holidays are skipped when the market-data source reports no session.

### Windows
Run `run_eod_scheduler.bat` as a background service or configure Windows Task Scheduler to start it at boot. The scheduler itself stays alive and handles the daily time.

### Linux / VPS / Docker
Run `./run_eod_scheduler.sh` under systemd/supervisor, or keep the process alive in the same service environment as Streamlit. Use the same `PAPER_TRADING_DB_PATH` for both processes.

### Important data-quality rule
Equity positions are valued from the latest daily close returned by yfinance. Option positions use the latest contract mark persisted by the application. If an option mark is older than `EOD_OPTION_MARK_MAX_AGE_MINUTES` (default 45 minutes), the row is still stored but is labelled `stale`; if no mark exists it is labelled `incomplete`. The application never presents those degraded marks as live closes.

For a broker-grade exact option closing price, provide a server-side Kite data feed and extend the scheduler's option-mark provider. Do not copy a user's browser access token into the database.
