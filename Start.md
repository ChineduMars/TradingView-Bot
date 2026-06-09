# How to Start the Trading Bot

## Prerequisites
1. MT5 terminal must be **open and logged in** to your Exness demo account
   - Login: `436133663` | Server: `Exness-MT5Trial9`
2. AutoTrading must be **enabled** in MT5 (green button in toolbar)
3. `.env` file must be configured with your credentials

---

## Start Command

**Option 1 — Double-click:**
```
Start.bat
```

**Option 2 — Manual:**
```
.venv\Scripts\python.exe execution/bot/main.py
```

---

## Stop Command

Press `CTRL+C` in the terminal, or:
```powershell
Get-Process python | Stop-Process -Force
```

---

## What the bot does on startup

1. Validates `.env` config
2. Connects to MT5 and logs in
3. Adds all symbols to Market Watch
4. Seeds historical OHLC bars for all timeframes per symbol
5. Computes initial CS V2 snapshots for all 5 timeframes (MN1, W1, D1, H4, H1)
   using the last 2 completed bars at each timeframe — written to `data/cs_bias_history.json`
6. Builds daily tradeable pair list from D1 snapshot (cascading gate)
7. Seeds per-asset-class session engines (forex 5PM NY / metals 6PM NY / crypto 8PM NY)
8. Cancels any stale M2 limit orders from previous sessions
9. Enters polling loop — checks for new bars every 5 seconds across all timeframes

---

## Active Alignments (5 simultaneous)

| Bias TF | Entry TF | Models active |
|---------|----------|---------------|
| MN1 | D1 | M1, M2 |
| W1 | H4 | M1, M2, M6, M7 |
| D1 | H1 | M1, M2, M3, M6, M7 |
| H4 | M15 | M1, M2, M4, M5, M7 |
| H1 | M5 | M1, M2 |

**M15→M1 is permanently retired.**

---

## CS V2 Bias Engine

CS V2 is the **only** currency strength engine. Scoring per pair candle:

| State | Base | Quote |
|-------|------|-------|
| TREND_BUY | +2.0 | -2.0 |
| CONSOL_INCLINED_BUY | +1.0 | 0.0 |
| CONSOLIDATION bull close | +0.5 | 0.0 |
| CONSOLIDATION (doji) | 0.0 | 0.0 |
| CONSOLIDATION bear close | 0.0 | +0.5 |
| CONSOL_INCLINED_SELL | 0.0 | +1.0 |
| TREND_SELL | -2.0 | +2.0 |

**Asset class rules:**
- **Forex**: 8 currencies vs each other, all 28 crosses
- **Metals**: XAUUSD, XAGUSD etc. — XxxUSD only, never crosses with non-USD
- **Crypto**: BTCUSD, ETHUSD etc. — XxxUSD only, never crosses with non-USD
- **Oil**: USOIL, UKOIL — TREND_BUY or TREND_SELL only, consolidation = skip
- **Indices**: US500, US30, UK100, GER40 — TREND_BUY or TREND_SELL only

**Cascading gate (forex):**
- D1 daily gate → master list of tradeable forex pairs
- H4 → subset of D1 list only
- H1 → subset of H4 list only
- A pair not in D1 list cannot be traded at H4 or H1

---

## Entry Models Summary

| Model | What triggers it |
|-------|----------------|
| M1-A | Liq-run on bias TF + consolidation breakout on entry TF |
| M1-B | Liq-run on bias TF + CoF confirmed on entry TF |
| M2-A | Liq-run candle B → limit at 61.8%, expires when candle C closes |
| M2-B | Liq-run candle B already at 61.8% → market order |
| M3 | Session candles 1+2 same direction, candle 3 reverses → fail entry |
| M4 | Session candle 3 runs candle 2's liquidity → 15M turn |
| M5 | Candles 1+2 consolidating → price touches extreme → turns after gate |
| M6 | Currency-wide momentum (majority of currency's pairs confirm) |
| M7 | ≥61.8% retracement (no liq-run) → turn on entry TF |

---

## Session Candle Times (NY time)

| Asset | C1 | C2 | C3 | C4 |
|-------|----|----|----|----|
| Forex | 5PM | 9PM | 1AM | 5AM |
| Metals/Indices/Oil | 6PM | 10PM | 2AM | 6AM |
| Crypto | 8PM | 12AM | 4AM | 8AM |

---

## TP Rules

| Context | TP |
|---------|-----|
| Trend Continuation | 3.5R |
| Monthly/Weekly Pullback | 3.0R |
| Daily Pullback | 2.0R (needs 4H confirmation first) |
| Consolidation Trade | prev day high/low |
| M7 | 2.0R always |

---

## Key Files

| File | Purpose |
|------|---------|
| `bot.log` | Real-time log of all signals, states, and trades |
| `data/cs_bias_history.json` | CS V2 bias history — month → weeks → days → 4H → 1H |
| `data/trade_log.csv` | All trades with full context for ML training |
| `data/model.pkl` | Trained ML model (auto-updated daily, not active yet) |
| `.env` | All configuration |
| `execution/bot/config.py` | Symbol map + strategy constants |
| `execution/bot/strategy/currency_strength_v2.py` | CS V2 engine |

---

## Monitoring Trades

```
CS V2 [D1] @ 2026-06-02 | AUD(1.6) > GBP(1.3) > USD(0.7) > EUR(0.4) > CAD(0.1) > NZD(-0.6) > CHF(-0.7) > JPY(-0.7)
  Strong: ['AUD', 'GBP'] | Weak: ['NZD', 'CHF', 'JPY'] | Forex tradeable (7): ['AUDCHF', 'AUDJPY', 'AUDNZD', 'GBPCHF', 'GBPJPY', 'GBPNZD', 'AUDCAD']

TRADE [D1→H1] | BUY AUDJPY @ ~114.75 | M1-A | stop=113.95 | ctx=TREND_CONTINUATION | TP=3.5R
TRADE [H4→M15] | SELL XAUUSD @ ~3290.50 | M7-A | stop=3300.20 | ctx=PULLBACK_DAILY | TP=2.0R
```

---

## Troubleshooting

**No trades firing:**
- Check `bot.log` SIGNAL lines — `conf=0.00` means conditions not met
- Verify CS V2 has a D1 snapshot (check `data/cs_bias_history.json`)
- Ensure AutoTrading is enabled in MT5

**Symbol not found:**
- Run `scripts/check_symbols.py`
- Update `SYMBOL_MAP` in `config.py`

**MT5 login fails:**
- MT5 terminal must be open before starting
- Verify `.env` credentials match your Exness account

**cs_bias_history.json missing:**
- Bot creates it automatically on first startup
- Run `.tmp/run_cs_snapshot.py` manually to pre-populate if needed
