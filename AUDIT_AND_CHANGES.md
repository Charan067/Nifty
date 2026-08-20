# Deep Audit & Hardening Notes

Audit date: 20-Aug-2026

## What was checked

- Parsed/compiled every Python source file.
- Added 9 automated tests covering indicator initialization, timezone conversion,
  Monte Carlo shape/anchoring, event-volatility units, index-universe size,
  source integrity, and removal of unsafe legacy behavior.
- Trained the RandomForest path on a synthetic multi-symbol dataset to verify
  the purged walk-forward validation code executes and produces metrics.
- Cross-checked the current Nifty 50/Sensex 30 snapshot against current public
  index/ETF materials and updated the constituent lists.
- Cross-checked the paper-trading fee snapshot against Zerodha's published
  charges page on 20-Aug-2026.

## Important correctness fixes

1. **Supertrend initialization bug**
   - The old implementation could become permanently bearish because its first
     ATR-valid row inherited NaN final bands.
   - It now starts at the first valid ATR observation and leaves the warm-up
     period unavailable.

2. **RSI false neutrality during warm-up**
   - The old implementation filled insufficient-history values with 50.
   - It now leaves warm-up values NaN and handles true zero-gain/zero-loss
     windows explicitly.

3. **ML label leakage**
   - Forward-return labels use future prices, so ordinary TimeSeriesSplit can
     leak test-period prices through the last training labels.
   - Validation now purges training rows whose label horizon overlaps the test
     window. The final model still trains only on observations whose labels are
     fully known.

4. **ML baseline**
   - The naive baseline is now measured per validation fold instead of using
     the full pooled dataset, making the comparison consistent with CV metrics.

5. **Decision Snapshot missing-data handling**
   - A completely unavailable multi-timeframe component no longer contributes a
     fake neutral 50/100 score.

6. **Monte Carlo drift**
   - Historical `mu` is a mean log-return. The old code subtracted
     0.5*sigma^2 again, biasing the simulated median downward. The simulation
     now uses the empirical log-return mean directly.

7. **Event volatility units**
   - A multi-session event move was being divided directly by annualized HV,
     mixing units. The event move is now annualized before the ratio is formed.

8. **Timezone correctness**
   - Timezone-aware timestamps are converted to Asia/Kolkata before tz info is
     removed. This avoids silently shifting UTC timestamps into the wrong
     Indian market date/time.

9. **Kite historical request window**
   - Historical API dates are now generated in Asia/Kolkata rather than relying
     on the deployment server's timezone.

10. **Paper-trading charges**
    - Equity-delivery STT is now charged on both buy and sell.
    - Option sell-side STT is updated to 0.15% of premium.
    - Option brokerage is ₹20/order.
    - Option transaction charges are updated to 0.03553% of premium.
    - GST now includes brokerage + SEBI + transaction charges.
    - These are a dated Zerodha schedule snapshot, not a permanent regulatory
      truth.

11. **Option lot-size safety**
    - Stale hard-coded lot sizes are no longer silently used for option orders.
    - Option orders require the current lot size from the live Kite NFO
      instrument dump.

12. **Guest account takeover**
    - The custom Trader ID field was removed. A user-entered ID could select
      another user's paper account.
    - Guest URL IDs are explicitly described as account selectors, not
      authentication. Real deployments should use OAuth/Streamlit auth and a
      durable database.

13. **SQLite robustness**
    - Database connections now use a timeout and WAL mode to reduce lock errors
      during concurrent Streamlit activity.
    - `PAPER_TRADING_DB_PATH` can be overridden with an environment variable.

14. **Macro-event integrity**
    - Arbitrary recurrence arithmetic for RBI/Fed/CPI/VIX dates was removed.
    - Only explicitly dated macro events are shown. Unknown schedules are not
      fabricated.

15. **Backtest honesty**
    - The rule backtest is explicitly marked as a current-universe backtest.
      Historical Nifty/Sensex membership is not reconstructed, so survivorship
      bias remains.

16. **Documentation/model mismatch**
    - Removed stale claims that the model was a two-model ensemble or used ~300
      trees. The actual implementation is a 200-tree RandomForest.

## Current data verification

- Nifty 50: current snapshot updated to 50 constituents, including TMPV,
  ETERNAL, BEL, INDIGO, JIOFIN and MAXHEALTH.
- Sensex 30: updated to the 30-stock basket reflected in the Aug-2026 HDFC
  Sensex ETF creation basket.
- Index membership is still a maintained snapshot, not a live membership API.
  Nifty's official rebalance schedule is semi-annual, so the next scheduled
  review can change the list.

## External references used for the audit

- NSE Indices — Nifty 50: https://www.niftyindices.com/indices/equity/broad-based-indices/nifty--50
- NSE Indices — rebalance schedule:
  https://www.niftyindices.com/resources/index-rebalancing-schedule
- BSE Indices — BSE SENSEX: https://www.bseindices.com/indices-details/code/16/
- HDFC AMC — BSE Sensex ETF basket:
  https://www.hdfcfund.com/rebalancing/sensex/hdfc-bse-sensex-etf
- Zerodha charges: https://zerodha.com/charges/
- Federal Reserve 2026 FOMC calendar:
  https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm

## What is still NOT production-safe

- Guest mode is not authentication.
- SQLite on Streamlit Cloud is not durable multi-instance storage.
- KiteTicker/WebSocket streaming is not implemented; prices and triggers are
  polling based.
- F&O eligibility is still a manually maintained snapshot; the live option
  chain itself comes from Kite's instrument dump when authenticated.
- FinBERT and Telegram live network delivery still need an end-to-end test in
  a real internet-enabled deployment.
- VaR and option margin are explicitly approximations, not broker/exchange
  margin engines.
- Yahoo Finance estimates/news data are third-party data and can be incomplete,
  delayed, or changed upstream.

The application should therefore be treated as a hardened analytics and paper-
trading system. Before connecting it to real-money execution, add authenticated
user identity, durable transactional storage, live streaming, broker-order
reconciliation, audit logs, and a broker/exchange-authoritative fee/margin
service.

## v5 user-account and broker UI hardening
- Added mandatory username/password authentication before the dashboard is rendered.
- Passwords use salted PBKDF2-HMAC-SHA256 (310,000 iterations); plaintext passwords are never stored.
- Removed URL/guest-ID account selection from the active application path. The authenticated username is the paper-account key.
- Added broker-style Paper Trading header, account summary, total margin required, margin availability indicator, and pre-trade option-write margin preview.
- Added observed end-of-day P&L history. The app records portfolio snapshots and derives one closing value per observed day; it never invents a close for a day when the application was not running.
- Execution remains the authority for margin checks; the UI margin figures are informational and the same margin engine is used for option-write preflight.
