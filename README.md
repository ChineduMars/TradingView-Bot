# Trading Bot

Headless, event-driven algorithmic trading bot using **MetaTrader 5 + Exness**.
Implements a full multi-timeframe price action framework across **6 asset classes**:
Forex, Metals, Crypto, Stock Indices, Oil — all driven by **CS V2 (price-action based currency strength)**.

---

## Architecture

```
Layer 1 — Directive    : directives/trading_bot_core.md
Layer 2 — Orchestration: Agent.md (AI agent)
Layer 3 — Execution    : execution/bot/*.py
```

---

## Project Structure

```
Trading_Bot/
├── .env                              # Credentials & config (never commit)
├── .gitignore
├── requirements.txt
├── Agent.md                          # Agent operating instructions
├── README.md
├── Start.md                          # Quick-start guide
├── Start.bat                         # Double-click to start the bot
├── TV_Framework_Indicator.pine       # TradingView visual indicator (Market State, CS V2, Liquidity levels)
├── TV_Framework_Strategy.pine        # TradingView backtesting strategy & webhook alert engine
├── entry_models_explained.md         # Detailed mathematical definitions of M1-M7
│
├── directives/
│   └── trading_bot_core.md           # Full SOP — strategy, CS V2, entry models
│
├── execution/
│   └── bot/
│       ├── config.py                 # All config, .env loading, symbol map
│       ├── main.py                   # Entry point + polling loop
│       ├── stream_handler.py         # Bar detection → full strategy pipeline
│       ├── trader.py                 # MT5 order execution (market + limit orders)
│       ├── trade_logger.py           # Trade logging to CSV for ML training
│       ├── utils.py                  # Logging setup + Discord/Telegram alerts
│       ├── model.py                  # ML model load + predict (confidence filter)
│       └── strategy/
│           ├── market_state.py       # Market state engine (trend/consol/CoF/FVG)
│           ├── signal_engine.py      # Entry models M1–M7
│           ├── pullback_classifier.py# Trade context + TP rules
│           ├── position_manager.py   # Max 2 positions per currency per bias TF
│           ├── session.py            # Per-asset-class session candle engine
│           └── currency_strength_v2.py  # CS V2 — sole currency strength engine
│
├── scripts/
│   ├── check_symbols.py
│   ├── train_model.py                # Train XGBoost on trade_log.csv
│   └── train_dummy_model.py
│
└── data/
    ├── cs_bias_history.json          # CS V2 bias history (hierarchical monthly)
    ├── model.pkl                     # Trained ML model (auto-updated daily)
    └── trade_log.csv                 # All trades with full context for ML training
```

---

## TradingView Integration

The framework includes a fully 1-to-1 matching implementation in Pine Script for visual analysis and webhook automation.

- **`TV_Framework_Indicator.pine`**: A comprehensive overlay indicator providing real-time market state analysis, asset-class specific session candles, the CS V2 score tables, and visual representations of all liquidity runs, levels, and FVGs.
- **`TV_Framework_Strategy.pine`**: A robust backtesting strategy running the exact same entry models (M1-M7) and context classifications as the Python bot. It includes built-in automated webhook alerts structured for TradersPost, 3Commas, or custom JSON.

**How to use:** Paste the contents of these `.pine` files into the TradingView Pine Editor and add them to your chart. 
- You can configure visual settings and timeframe alignments directly in the script inputs.
- To receive real-time notifications for live sweeps of HTF liquidity, add an alert on the Indicator using the **"Any alert() function call"** condition with a frequency of **Once Per Bar**.

---

## Currency Strength Engine V2

CS V2 is the **only** CS engine. The old WLS/Kalman engine is permanently retired.

### Scoring Table

| State | Base gets | Quote gets |
|-------|-----------|------------|
| TREND_BUY (close > prev high) | +2.0 | -2.0 |
| CONSOL_INCLINED_BUY (HH+HL) | +1.0 | 0.0 |
| CONSOLIDATION bull close | +0.5 | 0.0 |
| CONSOLIDATION (doji) | 0.0 | 0.0 |
| CONSOLIDATION bear close | 0.0 | +0.5 |
| CONSOL_INCLINED_SELL (LL+LH) | 0.0 | +1.0 |
| TREND_SELL (close < prev low) | -2.0 | +2.0 |

Scores accumulate with cancellation — AUD getting 4 TREND_BUYs = +8 total.
EUR getting EURCHF TREND_BUY (+2) and EURAUD TREND_SELL (-2) → net 0.

### Asset Class Rules

| Class | Scored as | Tradeable when |
|-------|-----------|----------------|
| Forex | All 28 crosses, currencies vs each other | Avg score diff >= 1.5 between two currencies |
| Metals | Each XxxUSD candle only (XAUUSD etc.) | Net score >= +1.0 (bullish) or <= -1.0 (bearish) |
| Crypto | Each XxxUSD candle only (BTCUSD etc.) | Net score >= +1.0 or <= -1.0 |
| Oil | USOIL, UKOIL candle (symbol as-is) | TREND_BUY or TREND_SELL only — consolidation = skip |
| Indices | US500, US30, UK100, GER40 (symbol as-is) | TREND_BUY or TREND_SELL only — consolidation = skip |

### Cascading Gate (forex)
1. **D1 snapshot** → builds daily tradeable pairs (master gate)
2. **H4 snapshot** → narrows to pairs already in D1 gate
3. **H1 snapshot** → narrows to pairs already in H4 gate

A pair NOT in the daily list can never be traded at H4 or H1.

### cs_bias_history.json
Monthly hierarchical file: `month → weeks → days → 4H_candles → 1H_candles`
Each level stores: snapshot data + tradeable_forex + tradeable_metals + tradeable_crypto + tradeable_oil + tradeable_indices.
Keeps current + previous month. Rotates monthly.

---

## Trading Framework

### Timeframe Alignment Stack
5 alignments run simultaneously. M15→M1 is permanently retired.

| Bias TF | Entry TF | Context |
|---------|----------|---------|
| MN1 | D1 | Monthly → Daily |
| W1 | H4 | Weekly → 4H |
| D1 | H1 | Daily → 1H |
| H4 | M15 | 4H → 15M |
| H1 | M5 | 1H → 5M |

### Entry Models

| Model | Trigger | Scope | TP |
|-------|---------|-------|----|
| M1-A | Liq-run bias TF → consolidation breakout entry TF | All | classifier |
| M1-B | Liq-run bias TF → confirmed CoF entry TF | All | classifier |
| M2-A | Liq-run candle B → limit at 61.8%, expires candle C close | All | classifier |
| M2-B | Liq-run candle B at/past 61.8% → market order candle C | All | classifier |
| M3 | Session liq-run failure (candle 3 reverses candles 1+2) | D1→H1 | classifier |
| M4 | Candle 3 runs candle 2 liquidity → 15M turn | H4→M15 | classifier |
| M5 | Candles 1+2 consolidation → touches extreme → turn | H4→M15 | classifier |
| M6 | Currency-wide momentum across majority of pairs | D1→H1, W1→H4 | classifier |
| M7 | ≥61.8% retracement (no liq-run) → turn on entry TF | H4→M15, D1→H1, W1→H4 | 2R |

### Trade Context & TP Rules

| Context | TP |
|---------|-----|
| TREND_CONTINUATION | 3.5R |
| PULLBACK_MONTHLY | 3.0R |
| PULLBACK_WEEKLY | 3.0R |
| PULLBACK_DAILY | 2.0R (requires 4H confirmation first) |
| CONSOLIDATION_TRADE | prev day high/low |
| M7 | 2.0R always |

---

## Session Candle Schedules

| Asset Class | Candle 1 | Candle 2 | Candle 3 | Candle 4 |
|------------|----------|----------|----------|----------|
| Forex | 5PM NY | 9PM NY | 1AM NY | 5AM NY |
| Metals / Indices / Oil | 6PM NY | 10PM NY | 2AM NY | 6AM NY |
| Crypto | 8PM NY | 12AM NY | 4AM NY | 8AM NY |

---

## Running the Bot

```
.venv\Scripts\python.exe execution/bot/main.py
```
Or double-click `Start.bat`. See `Start.md` for full checklist.

---

## Key Parameters (.env)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MT5_LOGIN` | — | Exness account number |
| `MT5_PASSWORD` | — | Exness password |
| `MT5_SERVER` | — | e.g. `Exness-MT5Trial9` |
| `MT5_SYMBOLS` | EURUSD,GBPUSD | Base symbols (CS V2 adds more dynamically) |
| `TRADE_LOT_SIZE` | 0.01 | Default lot size |
| `SIGNAL_THRESHOLD` | 0.70 | Min confidence to execute |
| `MAGIC_NUMBER` | 20240001 | Unique ID for bot orders |
| `POLL_INTERVAL_SECONDS` | 5.0 | Polling frequency |
| `MAX_SLIPPAGE` | 10 | Max slippage in points |

---

## Symbol Map

| Asset Class | Canonical | Exness Demo |
|-------------|-----------|-------------|
| Forex | EURUSD, GBPJPY, AUDCAD... | EURUSDm, GBPJPYm... |
| Metals | XAUUSD, XAGUSD, XCUUSD | XAUUSDm, XAGUSDm... |
| Crypto | BTCUSD, ETHUSD, XRPUSD | BTCUSDm, ETHUSDm... |
| Indices | US500, US30, UK100, GER40 | US500m, US30m... |
| Oil | USOIL, UKOIL | USOILm, UKOILm |

To switch brokers: update only `SYMBOL_MAP` in `config.py`.

---

## Notifications (optional)

Fill in `.env`:
- `DISCORD_WEBHOOK_URL` — Discord channel webhook
- `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID` — Telegram bot
#   T r a d i n g V i e w - B o t  
 