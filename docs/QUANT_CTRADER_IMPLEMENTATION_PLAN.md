# BreakingBadV3 Quant + Deriv cTrader Implementation Plan

**Status:** Architecture proposal / implementation baseline  
**Target branch:** quant-ctrader-foundation  
**Execution mode:** Deriv cTrader demo only  
**Initial instruments:** XAUUSD, EURUSD, GBPUSD, USDJPY  
**Signal approach:** Hybrid (transparent rule-based candidates + ML evaluation)

## 1. Repository audit and integration decision

The current repository is an established Python trading application, not a blank project. It contains:
- Existing IQ Option binary-options workflows and strategy evaluation in strategies.py, ml_utils.py, nn_utils.py, iqclient.py, and related runners.
- IQ Option Forex/CFD MCP integration in clients/forex_mcp_client.py and forex_mcp_client.py.
- Existing Forex margin strategy work in smart_trail_forex_bot.py and the strategies/ package (CRT, ICT, supply/demand, trendline and news engines).
- Telegram control surfaces in telegram_bot.py, bot/telegram_controller.py, and related bot modules.
- Existing SQLite trade persistence in trade_database.py, telemetry and trade-ledger components, plus Google Sheets logging.
- Docker/Railway deployment configuration.

**Critical distinction:** the current Forex MCP client is an IQ Option integration. It is not a Deriv cTrader adapter. The existing code must not be relabeled as cTrader connectivity. The new cTrader subsystem must use the official cTrader Open API with Deriv cTrader account authorization.

**Integration rule:** add a separate quant/ package and a separately configurable cTrader runtime. Do not replace the existing IQ Option entry points, shared database tables, or Telegram handlers in the first implementation. Reuse only broker-neutral utilities after reviewing their contracts and tests.

## 2. V1 scope

- Instruments: XAUUSD, EURUSD, GBPUSD, USDJPY (broker symbol names must be discovered from the authorized cTrader account; do not assume aliases).
- Engines: scalping (M1/M5), intraday (M15/H1), swing (H4/D1).
- Strategy families: trend/momentum, breakout, mean reversion. Statistical arbitrage and event-driven execution are later research extensions, not V1 promises.
- Signal generation: rule-based candidate proposals, feature-based ML meta-label evaluation when a valid trained model is available.
- Execution: demo account only; default runtime is shadow mode until data, risk and order lifecycle checks pass.
- Interfaces: existing Telegram controller and website may consume the quant API/events, but must not contain strategy or broker logic.

## 3. Proposed package boundary

quant/
  config/                 # typed settings, symbols, timeframe and risk profiles
  domain/                 # Candle, Quote, FeatureVector, CandidateSignal, TradeIntent
  data/
    ctrader/               # Open API auth, symbol catalogue, candles, quotes, subscriptions
    validation.py          # gap, duplicate, stale and outlier checks
    resampling.py          # closed-bar aggregation; no look-ahead
    repository.py          # market-data persistence interfaces
  features/                # returns, ATR, trend, momentum, volatility, session, spread
  regimes/                 # transparent regime classification
  strategies/
    base.py
    scalping/
    intraday/
    swing/
  labeling/                # triple-barrier labels and event/vertical barriers
  models/
    meta_labeler.py        # model interface, calibration, versioning and inference
    validation.py          # purged/embargoed and walk-forward evaluation
  signals/
    aggregator.py
    evaluator.py
    schemas.py
  risk/
    portfolio.py           # account-wide exposure and drawdown controls
    sizing.py              # risk-based sizing using broker contract specifications
    circuit_breakers.py
  execution/
    base.py
    ctrader.py              # order placement, modify/cancel/close, reconciliation
    idempotency.py
  monitoring/               # health, metrics, audit events
  services/                 # orchestration and application services
  api/                      # FastAPI endpoints and event stream
  telegram/                 # thin adapter to existing Telegram controller
  db/                       # SQLAlchemy models and migrations
  tests/

Keep the current root-level application files intact. Avoid moving files during V1; large refactors add risk and make rollback difficult.

## 4. Data contracts and pipeline

### Candle contract
Each candle must include canonical instrument ID, timeframe, UTC open time, OHLC, tick volume if supplied, source, completion flag and ingestion time. Preserve broker-native values and metadata. A bar is eligible for closed-bar strategies only after the provider confirms its close; never infer a completed candle from a partially formed bar.

### Quote contract
Store bid, ask, provider timestamp and local receive timestamp. Calculate spread from bid/ask. Reject stale quotes and never substitute mid-price for executable bid/ask when calculating entry costs.

### Data quality controls
- UTC internally; convert only at presentation boundaries.
- Deduplicate by instrument/timeframe/open timestamp.
- Detect missing bars, non-monotonic timestamps, impossible OHLC relationships and stale quotes.
- Do not silently forward-fill missing OHLC candles.
- Persist raw provider data before feature transformation.
- Build higher timeframes from validated lower-timeframe data only when alignment and session rules are explicit; prefer broker-native candles where available.
- Include source and data-quality flags in every feature snapshot.

### Initial timeframes
Subscribe to M1 as the base feed where available; request or construct M5, M15, H1, H4 and D1 with verified boundaries. Engine decisions run on closed bars. Intrabar stop management uses live quotes/position updates, not unfinished-bar signals.

## 5. Strategy and signal contracts

Each engine owns its own strategy state and emits a broker-neutral CandidateSignal. A candidate is not an order.

Required fields:
- signal ID, created-at UTC, expiry/valid-until, instrument, engine, strategy and strategy version;
- timeframe, direction, entry type and reference price;
- stop and target proposal, invalidation condition and intended holding horizon;
- feature snapshot ID, regime label, rationale and source data timestamps;
- model ID/version and calibrated probability when inference is available;
- estimated spread, commission, slippage assumptions and expected net value;
- status and rejection/approval reasons.

Use BUY/SELL for spot/CFD direction, not binary-options CALL/PUT. A missing model must not be represented as 0.5 confidence or silently bypassed. Configure explicit policies: rule-only shadow candidates can be recorded, but automated execution requires the configured evaluation gate.

### Initial strategy hypotheses (not claims of profitability)
- Scalping: short-horizon momentum continuation and range expansion; strict spread/ATR and quote-staleness filters.
- Intraday: session-aware trend pullbacks and confirmed range breakouts.
- Swing: higher-timeframe trend continuation and statistically defined mean-reversion candidates.
- Avoid stacking correlated variants that all express the same underlying exposure.

## 6. López de Prado methodology integration

Implement these as research components with explicit tests, not as decorative labels:
1. Triple Barrier Method: profit-taking, stop-loss and vertical/time barriers; labels account for side, entry timing and transaction costs.
2. Meta-labeling: primary strategy supplies side; secondary classifier estimates whether the candidate meets the defined success criterion.
3. Purged K-fold / embargo and walk-forward validation: prevent overlapping label horizons from leaking across folds.
4. Sample uniqueness/weighting for overlapping events where appropriate.
5. Probability calibration (e.g. sigmoid or isotonic, selected using training-only validation).
6. Feature importance/stability and drift monitoring; do not retrain automatically on unreviewed live outcomes.

The model's probability is an estimate for a precisely defined label and horizon, not a universal probability of profit. Record model training window, feature schema, label definition, calibration method and artifact hash.

## 7. Expected-value and portfolio risk gates

For each candidate calculate expected net PnL using calibrated outcome probabilities, payoff distribution, spread, commission, financing where relevant and conservative slippage. Reject when expected value is non-positive, costs are unavailable/unreliable, quote is stale, stop distance is invalid, or model/data version is incompatible.

The central risk manager evaluates all four instruments and all three engines together:
- maximum risk per trade and aggregate open risk;
- symbol, currency and correlated-position concentration;
- daily loss and peak-to-trough drawdown circuit breakers;
- maximum concurrent positions and order rate;
- margin/free-margin checks using broker contract specifications;
- duplicate-signal and duplicate-order prevention;
- kill switch, pause-new-entries and close-all controls with authorization.

Do not hardcode lot sizes, pip values, tick sizes, contract sizes, leverage or minimum stop distances. Discover and validate symbol metadata from cTrader. Risk sizing must use the instrument's actual contract specification and account currency conversion.

## 8. Execution lifecycle

Use a broker adapter interface so strategy and risk code do not depend on cTrader message classes. The cTrader adapter owns OAuth token handling, account selection, symbol mapping, connection health, request throttling and API error translation.

Order lifecycle:
1. Risk manager approves a TradeIntent with a unique idempotency key.
2. Execution service verifies demo account identity and current quote/metadata.
3. Submit order and persist request/correlation IDs.
4. Confirm broker acknowledgement and actual fill/partial-fill details.
5. Reconcile broker positions and local state after reconnects.
6. Manage stop/target changes and close requests with confirmation.
7. Record realized PnL, fees, swap/financing and exit reason from broker-confirmed records.

**Hard safety invariant:** live-account execution is disabled in V1. The application must fail closed if account environment cannot be positively identified as demo. No secrets or OAuth tokens in source control or logs.

## 9. Persistence

Use a separate quant schema/database initially; do not overload the existing SQLite binary-options trades table. PostgreSQL is the target for concurrent services. Core entities:
- instruments and broker symbol metadata;
- raw candles and quotes (or partitioned Parquet/object storage for high-volume history);
- feature snapshots and regime classifications;
- candidate signals and signal decisions;
- model versions and evaluation runs;
- trade intents, orders, fills and positions;
- risk snapshots, circuit-breaker events and audit logs.

All records use UTC timestamps, immutable event history where practical, unique IDs and explicit strategy/model versions. Keep secrets in environment/secret management, not database rows.

## 10. Telegram and web integration

Telegram is a thin authenticated control/notification client. Add quant-specific commands through a separate router or adapter; avoid placing quant calculations in telegram_bot.py or the large existing bot/telegram_controller.py.

Initial commands:
- /quant_status, /quant_scan, /analyze XAUUSD
- /signals, /positions, /risk, /performance
- /pause_entries, /resume_entries (admin-only; audited)
- /approve <signal_id> only if a later approval workflow is enabled.

The web dashboard consumes the same FastAPI service and event stream. It must not implement independent signal logic. Both interfaces show signal rationale, status, model version, costs, rejection reasons and demo-account status.

## 11. Deployment and configuration

Initially run the quant runtime as a separate process/container from the existing IQ Option unified bot. Add a dedicated Docker Compose/service definition after local tests. Use separate environment variables and credentials, for example:
- CTRADER_CLIENT_ID, CTRADER_CLIENT_SECRET
- CTRADER_ACCESS_TOKEN, CTRADER_REFRESH_TOKEN (secret store only)
- CTRADER_ACCOUNT_ID, CTRADER_ENV=demo
- QUANT_DATABASE_URL
- QUANT_EXECUTION_ENABLED=false by default
- QUANT_SYMBOLS=XAUUSD,EURUSD,GBPUSD,USDJPY

Never commit populated environment files. Add secret scanning and a sanitized .env.quant.example containing placeholders only. Rotate credentials already committed to the repository and clean repository history where feasible.

## 12. Test and release gates

1. Unit tests for candle validation, resampling, features, signal schema, labels, sizing and risk gates.
2. Contract tests for cTrader symbol metadata, quote/candle parsing and order lifecycle using recorded fixtures.
3. Integration tests against cTrader demo only.
4. Failure tests: expired OAuth token, disconnect, stale quote, duplicate order, partial fill, rejected order, missing stop, database outage and restart reconciliation.
5. Shadow run: record signals without orders; compare candidate outcomes to barrier labels.
6. Demo execution: small configured risk, hard account/environment assertion, kill switch and daily limits.
7. Live trading is out of scope until separate explicit approval and documented release criteria.

A strategy/model is not promoted because of a high in-sample win rate. Promotion requires out-of-sample evidence, realistic transaction costs, stability across regimes, calibration checks and risk review.

## 13. Implementation sequence

**Milestone 0 — Safety and repository hygiene**
- Rotate exposed credentials, replace tracked secrets with placeholders, add secret scanning.
- Confirm current main branch and establish protected feature branch.
- Add quant package skeleton and independent config.

**Milestone 1 — cTrader connectivity and data**
- OAuth/account discovery and strict demo-account assertion.
- Discover broker symbol names and contract specifications.
- Fetch and persist candles/quotes; validate timestamps and closed bars.
- No order placement in this milestone.

**Milestone 2 — Shared features and regime service**
- Feature computation with deterministic tests.
- Regime baseline and data-quality observability.

**Milestone 3 — Three candidate-signal engines**
- Independent scalping, intraday and swing configurations.
- Common candidate schema, deduplication and rejection logging.
- Shadow mode only.

**Milestone 4 — Labels, ML evaluation and portfolio risk**
- Triple-barrier event labels and purged/embargo validation.
- Meta-labeler behind a model-availability gate.
- Expected-value calculation and portfolio-level exposure controls.

**Milestone 5 — Demo execution**
- Order lifecycle, reconciliation, stop/target management and audit trail.
- Telegram commands and web read-only analytics integration.

**Milestone 6 — Operational hardening**
- Monitoring, alerts, backup/restore, deployment automation and documented recovery.
- Evaluate each engine/instrument/timeframe separately and jointly.

## 14. Definition of V1 done

V1 is complete when the system can continuously collect and validate demo-account market data for the four selected instruments, run all three independent engines, produce traceable candidate signals, evaluate them through documented hybrid gates, enforce portfolio risk, and (after shadow-stage acceptance) execute and reconcile demo orders. Telegram and the web dashboard display the same canonical state. Existing IQ Option workflows continue to function unchanged.
