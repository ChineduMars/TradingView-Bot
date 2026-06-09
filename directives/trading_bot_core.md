# Directive: Trading Bot Core Pipeline

## Goal
Run a headless, event-driven demo trading bot using MetaTrader 5 (MT5)
connected to an Exness demo account. Implements a full multi-timeframe
price action framework across 6 asset classes with CS V2 bias engine
and ML trade logging.

## Broker
**Exness** via **MetaTrader 5** desktop terminal.
- Account: Demo — Login `436133663`, Server `Exness-MT5Trial9`
- MT5 terminal must be open and logged in before the bot starts.

## Steps to Run
1. Open MT5, log in, enable AutoTrading
2. Double-click `Start.bat` OR run: `.venv\Scripts\python.exe execution/bot/main.py`
3. Monitor `bot.log` — stop with CTRL+C

---

## Currency Strength Engine V2 (CS V2)

CS V2 is the **ONLY** currency strength engine. No fallback. No old WLS/Kalman engine.

### Scoring System (per pair candle vs previous candle)

| State | Base gets | Quote gets |
|-------|-----------|------------|
| TREND_BUY (close > prev high) | +2.0 | -2.0 |
| CONSOL_INCLINED_BUY (HH+HL structural) | +1.0 | 0.0 |
| CONSOLIDATION bull close (close > open) | +0.5 | 0.0 |
| CONSOLIDATION (doji) | 0.0 | 0.0 |
| CONSOLIDATION bear close (close < open) | 0.0 | +0.5 |
| CONSOL_INCLINED_SELL (LL+LH structural) | 0.0 | +1.0 |
| TREND_SELL (close < prev low) | -2.0 | +2.0 |

Special overrides:
- Tight consolidation (< 70 pips range): both = 0.0
- At consolidation extreme (wide range, price at boundary): both = 0.0
- Liquidity run (wick beyond extreme, close back inside): use close direction

Scores accumulate across ALL pairs per currency. Cancellations happen naturally:
EUR +2 from EURCHF TREND_BUY and EUR -2 from EURAUD TREND_SELL → EUR net 0.

**Thresholds:**
- Strong: avg score >= +1.0
- Weak: avg score <= -0.5
- Confused: between -0.5 and +1.0

### Asset Classes (handled separately)

**Forex** — 8 currencies (EUR, GBP, AUD, NZD, USD, CAD, CHF, JPY)
- All 28 crosses scored against each other
- Canonical pair notation only (AUDJPY not JPYAUD)
- Tradeable pairs where avg score diff >= 1.5 between two currencies

**Metals** — XAU, XAG, XPT, XPD, XCU
- Each scored via its own XxxUSD candle ONLY (e.g. XAUUSD)
- Never crossed against non-USD currencies
- Tradeable if net score >= +1.0 (bullish) or <= -1.0 (bearish)

**Crypto** — BTC, ETH, XRP, LTC, SOL, BNB, LINK, AAVE
- Each scored via its own XxxUSD candle ONLY
- Tradeable if net score >= +1.0 or <= -1.0

**Oil** — USOIL, UKOIL
- Symbol exactly as broker (no USD suffix)
- Only tradeable if candle is TREND_BUY or TREND_SELL
- Any consolidation state = skip for the day

**Indices** — US500, US30, UK100, GER40
- Symbol exactly as broker (no USD suffix)
- Only tradeable if candle is TREND_BUY or TREND_SELL
- Any consolidation state = skip for the day

### Timeframe Snapshots

Snapshots computed at each candle open using the last 2 COMPLETED bars:

| Timeframe | Computed at | Bars used |
|-----------|-------------|-----------|
| MN1 | Month open | Previous month's candle vs month before it |
| W1 | Week open | Previous week's candle vs week before it |
| D1 | Day open | Yesterday's candle vs day before yesterday |
| H4 | Each 4H candle open (6 per day) | Last 2 completed 4H candles |
| H1 | Each 1H candle open | Last 2 completed 1H candles |

### Cascading Timeframe Gate (forex)

**D1 → daily gate (master)**
- D1 snapshot builds the daily tradeable pairs list
- This is the master gate — no pair outside this list can be traded at any lower TF

**H4 → subset of daily gate**
- H4 snapshot only selects pairs already in the D1 daily gate
- A pair not in D1 list CANNOT appear in H4 trades

**H1 → subset of H4 gate**
- H1 snapshot only selects pairs already in the H4 gate
- Narrows further from H4

For metals/crypto: each timeframe independently assesses bias (no cascading gate —
each instrument is scored on its own candle at each TF).
For oil/indices: TREND_BUY/TREND_SELL at each timeframe independently.

### Confusion Resolution (authority chain: MN1 → W1 → D1 → H4 → H1)

When a currency/asset is in the confused zone at a given TF:

**4H confused → checks:**
1. Previous 4H biases within the current day (up to 6 4H candles)
2. D1 liquidity level — how far is price from yesterday's high/low? At 78.6%?
3. D1 consolidation extreme — is the daily in consolidation and 4H reaching the boundary?
4. D1 bias (authority above 4H)

**D1 confused → checks:**
1. Previous D1 biases within the current week
2. W1 liquidity level — 78.6% of last week's range?
3. W1 consolidation extreme
4. W1 bias (authority above D1)

**W1 confused → checks:**
1. Previous W1 biases within the current month
2. MN1 liquidity level — 78.6% of last month's range?
3. MN1 consolidation extreme
4. MN1 bias (authority above W1)

### cs_bias_history.json Structure

Hierarchical monthly file — keeps current + previous month:

```
"2026-06" (month)
  ├── monthly_snapshot          ← MN1 snapshot
  ├── tradeable_forex/metals/crypto/oil/indices
  └── weeks/
        └── "2026-W23"
              ├── weekly_snapshot         ← W1 snapshot
              ├── tradeable_forex/...
              └── days/
                    └── "2026-06-03"
                          ├── daily_snapshot          ← D1 snapshot
                          ├── tradeable_forex/...
                          └── 4H_candles/
                                └── "2026-06-03T09:00"
                                      ├── snapshot         ← H4 snapshot
                                      ├── tradeable_forex/...
                                      └── 1H_candles/
                                            └── "2026-06-03T10:00"
                                                  ├── snapshot    ← H1 snapshot
                                                  └── tradeable_forex/...
```

Hierarchy keys use the time the snapshot was **computed** (NOW), not the bar's timestamp.
The bar's own timestamp is stored inside the snapshot dict.

---

## Bias Precedence Hierarchy

When multiple signals conflict, this order always wins (top = highest authority):

1. **Monthly Liquidity** — if monthly liq level is reached, weekly bias defers to it
2. **Weekly Liquidity** — if weekly liq level is reached, daily bias defers to it
3. **Daily Liquidity** — if daily liq level is reached, 4H bias defers to it
4. **Currency Strength Ranking** — CS V2 snapshot determines pair selection
5. **Higher Timeframe State** — bias TF market state (trend/consol/inclined)
6. **Lower Timeframe State** — entry TF state
7. **Entry Conditions** — M1–M7 triggers

Example: yesterday closes bullish but weekly liquidity is reached or run →
weekly has priority over daily → look for sells using Weekly→4H alignment.

---

## Liquidity Levels

**Bearish environment — liquidity level is:**
- High of the previous bearish candle, OR
- High of the previous candle showing CONSOL_INCLINED_SELL

**Bullish environment — liquidity level is:**
- Low of the previous bullish candle, OR
- Low of the previous candle showing CONSOL_INCLINED_BUY

Consolidation highs and lows are also liquidity levels.

---

## Market States (full definitions)

### 1. TREND
- **TREND_BUY**: current candle closes above previous candle high
- **TREND_SELL**: current candle closes below previous candle low

### 2. CONSOLIDATION (undefined)
- Candle neither closes above prior high nor below prior low
- Consolidation high = active upper boundary
- Consolidation low = active lower boundary
- If price wicks beyond a boundary but fails to close beyond it → consolidation remains valid, wick becomes the new boundary

### 3. CONSOLIDATION_INCLINED_BUY
- Market stays inside consolidation
- Internal candles repeatedly make higher highs AND higher lows (HH+HL)
- Close above prev candle high but still within the wider consolidation range

### 4. CONSOLIDATION_INCLINED_SELL
- Market stays inside consolidation
- Internal candles repeatedly make lower lows AND lower highs (LL+LH)
- Close below prev candle low but still within the wider consolidation range

### 5. LIQUIDITY RUN
- **Bullish**: market trades below expected bullish liquidity level (sweeps lows) before continuing upward — wick below, close above
- **Bearish**: market trades above expected bearish liquidity level (sweeps highs) before continuing downward — wick above, close below

### 6. CHANGE OF FLOW (CoF)
- Immediate directional change without consolidation
- **Bullish CoF**: a candle closes below the bullish candle low (against the trend)
- **Bearish CoF**: a candle closes above the bearish candle high (against the trend)

### 7. CHANGE OF FLOW CONFIRMATION
CoF requires confirmation before entry:
- **Bullish confirmation**: next candle closes above CoF candle, OR next candle creates bullish FVG
- **Bearish confirmation**: next candle closes below CoF candle, OR next candle creates bearish FVG
- FVG detection runs BEFORE CoF confirmation check each bar — same-bar FVG counts

### 8. FAIR VALUE GAP (FVG)
- **Bullish FVG**: Low of candle C > High of candle A (gap in price)
- **Bearish FVG**: High of candle C < Low of candle A

---

## Core Truths

**Core Truth 1 — Retracement before continuation:**
When market is trending, consolidation inclined to buy, or consolidation inclined to sell:
expect the next candle to retrace at least toward the 50% level of the previous candle before continuation.

**Core Truth 2 — Asia session determines London focus:**
The 4H candles at 5PM, 9PM, 1AM, 5AM (NY time) are the key session candles.
Pre-London analysis begins at 1AM NY. The 1AM and 5AM candles set the London direction.

---

## The Fractal Rule

The same logic applies identically at every timeframe alignment:
- Trend, Pullback, Consolidation, Consolidation Inclined to Buy/Sell
- Liquidity Run, Change of Flow, Fair Value Gap
- Liquidity Levels and Entry Logic

The higher timeframe provides **bias**. The lower timeframe provides **execution**.
All 5 active alignments run simultaneously.

## Timeframe Alignment Stack

```
MN1 → D1    Monthly  → Daily
 W1 → H4    Weekly   → 4H
 D1 → H1    Daily    → 1H
 H4 → M15   4H       → 15M
 H1 → M5    1H       → 5M
```

**M15→M1 alignment is permanently retired.**

## Entry Models

| Model | Trigger | Alignments | TP |
|-------|---------|------------|----|
| M1-A | Liq-run on bias TF → consolidation breakout on entry TF | All | classifier |
| M1-B | Liq-run on bias TF → CoF confirmed on entry TF | All | classifier |
| M2-A | Liq-run candle B → limit order at 61.8%, expires candle C close | All | classifier |
| M2-B | Liq-run candle B closes at/past 61.8% → market order on candle C | All | classifier |
| M3 | Session candles 1+2 same direction, candle 3 reverses but fails → entry | D1→H1 | classifier |
| M4 | Session candle 3 runs candle 2's liquidity → 15M consolidation/CoF turn | H4→M15 | classifier |
| M5 | Candles 1+2 consolidating → price touches consolidation extreme → turn | H4→M15 | classifier |
| M6 | Currency-wide momentum across majority of a currency's pairs | D1→H1, W1→H4 | classifier |
| M7 | Price retraces ≥61.8% of prev bias candle (no liq-run needed) → turn | H4→M15, D1→H1, W1→H4 | 2R fixed |

## M1/M2 Two-Window Pattern
- **Window 0** (live intra-bar): bias TF candle actively sweeping a liq level right now
- **Window 1** (closed candle B): liq-run bar closed and back inside range
- **Window 2** (candle C): liq-run was the previous bias bar — still valid

## M2 Specifics
- Candles A, B, C all on BIAS TF
- Candle B must have run candle A's liquidity (wick beyond extreme, close back)
- M2-A: B closes away from 61.8% → limit order at 61.8%, expires when candle C closes
- M2-B: B closes at/past 61.8% → market order on candle C open
- Order fingerprinted — prevents re-entry after expiry

## M3 — Liquidity Run Failure (D1→H1)
- Daily bias = bearish
- Asia session: 5PM sells, 9PM sells
- 1AM becomes bullish BUT does not reach 9PM candle high
- Liquidity run fails → expect 5AM to sell
- Entry: sell immediately | Stop: high of 9PM candle

## M4 — 4H Trend Continuation (H4→M15)
- Daily bias bullish, 5PM bullish, 9PM bullish
- 1AM runs liquidity on 9PM candle then returns to trend
- Entry: 15M consolidation/CoF in trend direction

## M5 — 4H Consolidation Entry (H4→M15)
- Daily bias bullish, 5PM consolidates, 9PM consolidates
- 1AM also consolidates → buy near consolidation low on 15M
- Exception: if 1AM closes below consolidation → shift to D1→H1 alignment

## M6 — Currency-Wide Momentum (D1→H1, W1→H4, forex only)
- CS V2 identifies weakest/strongest currency for the day
- Majority of that currency's pairs (≥4 of eligible) confirm same direction simultaneously
- Exclude pairs where the other currency is also weak (they consolidate against each other)
- Priority 1: find pair with liq-run on weak currency's side → consolidation breakout or CoF entry
- Priority 2: no liq-run → strongest vs weakest pair → CoF entry
- Both paths use the same two-window rule (window 1 = liq-run bar, window 2 = next bar)

## M7 — Retracement Entry (H4→M15, D1→H1, W1→H4)
- No liq-run required — pure Fibonacci retracement
- Minimum retracement: 61.8% of previous bias TF candle range (can be deeper: 78.6%, 100%)
- Forex: requires clear CS rank gap between base and quote (strong vs weak, stricter filter)
- Metals/Crypto/Indices/Oil: no CS filter — trade as it comes
- Entry A: consolidation forms on entry TF → closes beyond boundary in bias direction | Stop: consol boundary
- Entry B: confirmed CoF on entry TF | Stop: CoF candle high (SELL) or low (BUY)
- TP: always 2R, regardless of trade context

## Trade Context & TP Rules

| Context | TP |
|---------|-----|
| TREND_CONTINUATION | 3.5R |
| PULLBACK_MONTHLY | 3.0R |
| PULLBACK_WEEKLY | 3.0R |
| PULLBACK_DAILY | 2.0R (requires 4H confirmation first) |
| CONSOLIDATION_TRADE | prev day high/low |
| FLOW_CHANGE | 2.0R |
| M7 override | 2.0R (always, regardless of context) |

## Pullback Rules
- Monthly/Weekly/Daily pullbacks → tradeable
- 4H/1H/15M pullbacks → NOT traded (UNDEFINED context → blocked)
- 1H and 15M bias trades must align with 4H direction
- Daily pullback: must wait for 4H to confirm trend direction first

## Position Limits
- Max 2 open positions per currency/instrument per bias TF
- Forex: base AND quote currency both count toward their respective limits
- Indices/Oil/Metals/Crypto: per instrument name

## HTF Liquidity Override
- Any higher TF with an active liq-run → blocks ALL lower TF entries
- 78.6% zone: price within 78.6% of a higher TF's range approaching a liq level → block that direction

---

## Session Candle Schedules

| Asset Class | Candle 1 | Candle 2 | Candle 3 | Candle 4 |
|------------|----------|----------|----------|----------|
| Forex | 5PM NY | 9PM NY | 1AM NY | 5AM NY |
| Metals / Indices / Oil | 6PM NY | 10PM NY | 2AM NY | 6AM NY |
| Crypto | 8PM NY | 12AM NY | 4AM NY | 8AM NY |

M3/M4/M5 use position-based candle access — works for all asset classes.
M5 time gate: 3 hours after candle 3 opens (forex: 1AM→4AM, metals: 2AM→5AM, crypto: 4AM→7AM).

---

## Data Flow

```
MT5 Terminal
    └── Polling loop (5s)                           [main.py]
            ├── check_filled_limit_orders()
            ├── update_live_liq_runs()
            ├── check_closed_positions()
            ├── maybe_train_ml_model()
            ├── Refresh forex pairs (every 60 loops, via CS V2 D1 snapshot)
            └── on_new_bar(symbol, tf, bar)          [stream_handler.py]
                    ├── MarketStateAnalyser.update()
                    ├── Cancel expired M2 limit orders
                    ├── Update session engine (H4 bars)
                    ├── CS V2 snapshot (bias TF bars — ALL asset classes)
                    └── _evaluate_alignment()
                            ├── HTF liquidity override check
                            ├── CS V2 signal (forex: avg score diff; metals/crypto: net score)
                            ├── HTF bias (bias TF state)
                            ├── PullbackClassifier → trade context + TP
                            ├── 4H alignment check (for 1H/15M bias trades)
                            ├── M1 → M7 (in priority order)
                            └── execute_trade() / place_limit_order()
```

---

## ML Training (automatic, background)

- Every trade logged to `data/trade_log.csv` with full context + outcome
- `check_closed_positions()` labels WIN/LOSS from MT5 deal history every loop
- `maybe_train_ml_model()` trains XGBoost once daily if 20+ closed trades exist
- Model saves to `data/model.pkl` — NOT active as entry filter yet
- Activate when 200+ closed trades and ROC-AUC > 0.60

---

## Self-Anneal Log

| Date | Change |
|------|--------|
| 2026-05-30 | Initial build — Alpaca → OANDA → MT5/Exness |
| 2026-05-31 | Full strategy: 6 TF alignments, M1–M5, CS engine |
| 2026-05-31 | Metals/Crypto/Indices/Commodities CS engines added |
| 2026-05-31 | Pullback classifier, position manager, trade logger |
| 2026-06-01 | M1: two-window liq-run (candle B + candle C) + live intra-bar window 0 |
| 2026-06-01 | M2: candle B liq-run verification, M2-A/M2-B (limit vs market) |
| 2026-06-01 | M4 rewritten: candle 3 must run candle 2 liquidity |
| 2026-06-01 | M5: CoF as alternative to consolidation turn |
| 2026-06-01 | M6: currency-wide momentum (D1→H1, W1→H4) |
| 2026-06-01 | M7: retracement entry ≥61.8%, 2R TP |
| 2026-06-01 | Session engine: per-asset-class schedules |
| 2026-06-01 | Position manager: per-instrument limits for non-forex |
| 2026-06-01 | M2 fills logged with actual fill price |
| 2026-06-01 | check_closed_positions: WIN/LOSS labels from MT5 deals |
| 2026-06-01 | Daily ML training: XGBoost, silent background |
| 2026-06-02 | TP rules: Monthly/Weekly 3.0R, Daily 2.0R, M7 2.0R fixed |
| 2026-06-02 | All entry model confidences standardised to 0.80 |
| 2026-06-03 | OLD CS engine (WLS/Kalman) fully removed — CS V2 only |
| 2026-06-03 | CS V2: asymmetric net scoring (TREND_BUY: base+2 quote-2) |
| 2026-06-03 | CS V2: separate asset class scoring (forex/metals/crypto/oil/indices) |
| 2026-06-03 | CS V2: cascading gate D1→H4→H1 for forex pair selection |
| 2026-06-03 | CS V2: hierarchical monthly JSON (month→weeks→days→4H→1H) |
| 2026-06-03 | M15→M1 alignment permanently retired |
| 2026-06-03 | Oil/Indices: TREND_BUY/TREND_SELL only — all consolidation = skip |
| 2026-06-03 | Metals/Crypto: XxxUSD only — no crosses with non-USD currencies |
