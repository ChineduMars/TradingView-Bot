# Currency Strength Engine V2 — Full Technical Reference

> **File:** `execution/bot/strategy/currency_strength_v2.py`  
> **Called from:** `main.py`, `stream_handler.py`, `signal_engine.py`

---

## Table of Contents

1. [Core Philosophy](#1-core-philosophy)
2. [The Candle Classifier](#2-the-candle-classifier)
3. [The Net Scoring System (Forex)](#3-the-net-scoring-system-forex)
4. [Tradeable Pairs Selection](#4-tradeable-pairs-selection)
5. [The Cascading Gate](#5-the-cascading-gate-d1--h4--h1)
6. [Non-Forex Asset Classes](#6-non-forex-asset-classes)
7. [Timeframes and Snapshot Cadence](#7-timeframes-and-snapshot-cadence)
8. [Confusion Resolution](#8-confusion-resolution)
9. [How the Signal Engine Uses CS](#9-how-the-signal-engine-uses-cs)
10. [Persistence — cs_bias_history.json](#10-persistence--cs_bias_historyjson)
11. [Full Data Flow Summary](#11-full-data-flow-summary)

---

## 1. Core Philosophy

This is a **pure price-action currency strength system** — no RSI, no moving averages, no indicators of any kind.

Every currency is scored by how the candles of its pairs behave relative to the previous candle. The question being answered for each pair is simple:

> *Did the current candle close above or below the previous candle's range, and by how much?*

The answers accumulate across all pairs. A currency that consistently closes above previous highs across multiple pairs will score high. One that consistently closes below previous lows will score low. Everything in between falls on a gradient.

**Key design principles:**
- Scores are **net** — a currency gains points on strong pairs and loses points on weak pairs, so the cancellations are built in naturally
- No averaging across time — only the **current candle vs the previous candle** matters
- All 8 major forex currencies are scored against each other using **all 28 crosses**, ensuring no currency escapes a weak reading
- Non-forex assets (metals, crypto, oil, indices) are scored independently via their USD pairs

---

## 2. The Candle Classifier

**Function:** `classify_pair_candle(curr_open, curr_high, curr_low, curr_close, prev_high, prev_low, consol_high, consol_low, pip_size)`

This is the foundation of everything. For every pair, the current closed candle is compared against the previous candle and assigned one of 7 states. Each state awards points to the base currency and/or quote currency.

### 2.1 The 7 States and Their Point Awards

| State | Condition | Base Gets | Quote Gets |
|---|---|:---:|:---:|
| `TREND_BUY` | close > prev high | **+2.0** | **−2.0** |
| `CONSOL_INCLINED_BUY` | higher high AND higher low (HH+HL) | **+1.0** | 0.0 |
| `CONSOLIDATION_BULL_CLOSE` | inside range, close > open | **+0.5** | 0.0 |
| `CONSOLIDATION` | inside range, doji (close = open) | 0.0 | 0.0 |
| `CONSOLIDATION_BEAR_CLOSE` | inside range, close < open | 0.0 | **+0.5** |
| `CONSOL_INCLINED_SELL` | lower low AND lower high (LL+LH) | 0.0 | **+1.0** |
| `TREND_SELL` | close < prev low | **−2.0** | **+2.0** |

### 2.2 Why the Scores Are Asymmetric

Notice that `TREND_BUY` and `TREND_SELL` are the **only states** where a currency loses points (negative score). All consolidation states award zero to the losing side — not a negative. This is intentional:

- Trending candles are high-conviction moves that punish the losing currency
- Consolidation candles represent uncertainty — the losing side just doesn't gain anything, rather than being penalised
- This means scores skew more negative only when a currency is genuinely losing trend battles, not just failing to win consolidation skirmishes

### 2.3 Special Override Rules

Two conditions zero out both scores regardless of candle direction:

**Tight Consolidation (< 70 pips)**
```
consolidation_range < MIN_CONSOL_PIPS (70)
→ base = 0.0, quote = 0.0
→ Label: TIGHT_CONSOLIDATION
```
This is a noise filter. If the consolidation range is tiny, the structural read is unreliable.

**At Consolidation Extreme**
```
current candle's high >= consol_high  OR  current candle's low <= consol_low
→ base = 0.0, quote = 0.0
→ Label: AT_CONSOL_EXTREME
```
Price is testing the boundary of a known consolidation — the outcome is uncertain so no points are awarded.

### 2.4 Liquidity Run Classification

A liquidity run is a candle that wicks beyond the previous extreme but closes back inside. These are classified by **close direction**, not by the wick:

```
Wick below prev_low but close > prev_low:
  → bullish close: CONSOL_INCLINED_BUY  (base +1.0, quote 0.0)
  → bearish close: CONSOL_INCLINED_SELL (base 0.0, quote +1.0)
  → doji close:    CONSOLIDATION        (both 0.0)

Wick above prev_high but close < prev_high:
  → same close-direction logic as above
```

This captures the reversal intent of the candle rather than the wick direction.

### 2.5 Pip Size by Instrument

The pip size is used for the consolidation range calculation:

| Instrument | Pip Size |
|---|---|
| JPY pairs | 0.01 |
| Indices, crypto, large-value assets | 1.0 |
| All other forex pairs | 0.0001 |

---

## 3. The Net Scoring System (Forex)

### 3.1 The 28-Pair Matrix

The 8 major currencies are: `EUR, GBP, AUD, NZD, USD, CAD, CHF, JPY`

Every combination of two currencies forms a pair. That's C(8,2) = **28 pairs** total. All 28 are scored every time a snapshot is computed.

Each currency starts at 0.0 and accumulates points from every pair it appears in:

```
EURUSD  TREND_BUY   → EUR += +2.0,  USD += −2.0
EURGBP  TREND_BUY   → EUR += +2.0,  GBP += −2.0
EURJPY  TREND_SELL  → EUR += −2.0,  JPY += +2.0
EURCHF  CONSOL_INC_BUY → EUR += +1.0,  CHF += 0.0
```

### 3.2 Net Cancellation in Practice

Because a currency appears on both sides of different pairs, scores cancel naturally:

```
EUR example:
  EURUSD TREND_BUY   → EUR +2.0
  EURGBP TREND_BUY   → EUR +2.0
  EURJPY TREND_BUY   → EUR +2.0
  EURCHF CONSOL_INC_BUY → EUR +1.0
  EURCAD TREND_SELL  → EUR −2.0
  EURAUD TREND_SELL  → EUR −2.0
  EURNZD CONSOLID    → EUR  0.0
                       ────────
  EUR total = +3.0  over 7 pairs → avg = +0.43
```

In this case EUR scores +0.43 average — it's in the "confused" zone, not clearly strong despite winning 3 trend battles, because it lost 2.

### 3.3 The Average Score — The Real Metric

Raw totals are scaled by the number of pairs each currency appeared in:

```python
avg_score = total_score / pair_count
```

This normalises the score to a per-pair basis, roughly ranging from **−2.0 to +2.0**.

### 3.4 Strength Classification Thresholds

| Condition | Label |
|---|:---:|
| avg >= +1.0 | **Strong** |
| −0.5 < avg < +1.0 | **Confused** |
| avg <= −0.5 | **Weak** |

**Default promotions** (failsafe):
- If no currency crosses the +1.0 threshold, the **highest-ranked** currency is promoted to Strong
- If no currency crosses the −0.5 threshold, the **lowest-ranked** currency is labelled Weak

This ensures there is always at least one strong and one weak currency in the snapshot, even during flat market conditions.

### 3.5 The Ranking

All 8 currencies are sorted by avg score (highest → lowest). The final ranking looks like:

```
AUD(+1.8) > EUR(+1.2) > GBP(+0.6) > NZD(+0.3) > USD(−0.1) > CAD(−0.5) > CHF(−0.8) > JPY(−1.4)
```

This ranking drives everything downstream — which pairs get traded, in which direction, and which ones are blocked.

### 3.6 The raw_scores Dictionary

For every currency, the snapshot stores:
```python
{
  "EUR": {"total": 8.5, "pairs": 7, "avg": 1.21},
  "GBP": {"total": 4.2, "pairs": 7, "avg": 0.60},
  ...
}
```

This is what `get_pair_signal()` and the signal engine query directly.

---

## 4. Tradeable Pairs Selection

### 4.1 The Minimum Differential Rule

A forex pair only makes the tradeable list when the two currencies have a **score gap of at least 1.3** in average:

```python
abs(fx_avg[currency_A] - fx_avg[currency_B]) >= 1.3
```

This filters out pairs where both currencies are confused or similarly scored — there's no clear directional edge.

### 4.2 Notation Ordering

When forming the pair symbol, the engine follows standard forex notation order:

```
EUR > GBP > AUD > NZD > USD > CAD > CHF > JPY
```

Whichever currency ranks higher in this list becomes the base. So if AUD is stronger than JPY, the pair is `AUDJPY` not `JPYAUD`.

### 4.3 Sorting by Conviction

Pairs are sorted by differential size — **strongest separation first**. A pair with a 2.8 gap appears before one with a 1.4 gap. This prioritisation flows through to which pairs the bot focuses on most.

### 4.4 Worked Example

```
Ranking: AUD(+1.8) > EUR(+1.2) > USD(−0.1) > JPY(−1.4)

AUD vs JPY: diff = 1.8 − (−1.4) = 3.2 ✓ → AUDJPY (BUY AUD)
EUR vs JPY: diff = 1.2 − (−1.4) = 2.6 ✓ → EURJPY (BUY EUR)
AUD vs USD: diff = 1.8 − (−0.1) = 1.9 ✓ → AUDUSD (BUY AUD)
EUR vs USD: diff = 1.2 − (−0.1) = 1.3 ✓ → EURUSD (BUY EUR) ← just makes the cut
EUR vs AUD: diff = 1.8 − 1.2     = 0.6 ✗ → not tradeable (too close)
```

---

## 5. The Cascading Gate (D1 → H4 → H1)

This is the multi-timeframe alignment filter. It enforces that shorter timeframe trades must align with the higher timeframe bias.

### 5.1 How the Gate Works

```
D1 snapshot computed
  → Produces daily_tradeable list (e.g. [AUDJPY, EURJPY, AUDUSD])
  → Stored as self._daily_tradeable

H4 snapshot computed
  → Calculates its own _pairs_above_diff() candidates
  → Filters: only pairs ALSO in daily_tradeable survive
  → Result stored as self._4h_tradeable

H1 snapshot computed
  → Calculates its own _pairs_above_diff() candidates
  → Filters: only pairs ALSO in _4h_tradeable survive
  → Returns final H1 tradeable list
```

### 5.2 The Effect

A pair trading on H1 must have been in the H4 list, which must have been in the D1 list. If the D1 snapshot says GBPUSD is not tradeable, it **cannot appear** in any H4 or H1 list that day, even if the hourly score separation is large.

This prevents intraday signals from fighting the daily bias.

### 5.3 Independent Gates (No Cascading)

`MN1` and `W1` operate independently. They don't feed into the D1/H4/H1 cascade. They produce their own tradeable lists used for higher-timeframe bias analysis and trade context classification.

### 5.4 Fallback Behaviour

If no D1 snapshot exists when H4 is computed (e.g. bot just started), the H4 falls back to its own independent `_pairs_above_diff()` — the cascade fails gracefully rather than blocking all trades.

---

## 6. Non-Forex Asset Classes

Non-forex assets each have simpler scoring — they are only ever evaluated against USD, not crossed with each other.

### 6.1 Metals: XAU, XAG, XPT, XPD, XCU

Symbols evaluated: `XAUUSD, XAGUSD, XPTUSD, XPDUSD, XCUUSD`

```python
b_score, q_score, label = classify_pair_candle(XAUUSD candle)

b_score >= +1.0  → bias = "bullish"  → tradeable (long XAU)
b_score <= −1.0  → bias = "bearish"  → tradeable (short XAU)
−1.0 < b_score < +1.0 → bias = "skip" → not tradeable
```

Here `b_score` is the net score of the metal (base) against USD (quote). Positive means gold is outperforming USD, negative means gold is underperforming.

### 6.2 Crypto: BTC, ETH, XRP, LTC, SOL, BNB, LINK, AAVE

Symbols evaluated: `BTCUSD, ETHUSD, XRPUSD`, etc.

Exact same scoring logic as metals — `b_score >= 1.0` for bullish, `<= −1.0` for bearish.

### 6.3 Oil: USOIL, UKOIL

Stricter rule — **only TREND_BUY or TREND_SELL labels** qualify:

```python
label == "TREND_BUY"  → bias = "bullish" → tradeable
label == "TREND_SELL" → bias = "bearish" → tradeable
anything else         → bias = "skip"
```

Oil only gets a signal on clear trend closes. Consolidation or inclined states are not enough.

### 6.4 Indices: US500, US30, UK100, GER40

Same strict TREND_BUY / TREND_SELL only rule as oil. Indices are not traded in consolidation.

### 6.5 Why the Difference?

Forex has 28 pairs to average across, so a +0.5 consolidation close across multiple pairs can add up to a meaningful signal. A single-instrument asset (oil, indices) scoring 0.5 on a consolidation close carries no conviction — hence the stricter filter.

---

## 7. Timeframes and Snapshot Cadence

A "snapshot" is a complete re-score of all currencies and assets using the most recently closed bars at that timeframe.

| Timeframe | Trigger | Cadence | Purpose |
|---|---|---|---|
| MN1 | Month open | Once per month | Macro bias |
| W1 | Week open | Once per week | Macro–mid bias |
| D1 | Day open | Once per day | Daily gate (master) |
| H4 | Each 4H candle open | 6× per day (00, 04, 08, 12, 16, 20 UTC) | Intraday gate |
| H1 | Each hour open | 24× per day | Entry filter |

Each snapshot is **independently computed** from raw bars — it does not inherit or average from the previous snapshot.

### 7.1 Startup Seeding

On bot startup, `main.py` checks `has_snapshot_for_period()` for each timeframe. If a snapshot already exists in `cs_bias_history.json` for the current period, it skips recomputing. This prevents wiping out a valid D1 snapshot with a restart mid-day.

If no snapshot exists for that period, it computes one fresh from the seeded bar history.

### 7.2 What "Current vs Previous Candle" Means at Each TF

| TF | "Current" bar | "Previous" bar |
|---|---|---|
| MN1 | This month's candle so far | Last month's completed candle |
| W1 | This week's candle so far | Last week's completed candle |
| D1 | Yesterday's completed candle | The day before yesterday |
| H4 | The most recently closed 4H bar | The 4H bar before that |
| H1 | The most recently closed 1H bar | The 1H bar before that |

---

## 8. Confusion Resolution

When a currency's average score falls in the confused zone (−0.5 < avg < +1.0), the system has a three-step resolution chain.

**Function:** `resolve_bias(timeframe, currency, htf_liq_high, htf_liq_low, current_price, htf_consol_high, htf_consol_low)`

### 8.1 Step 1 — Recent History Vote

Look at the last **6 snapshots** for this timeframe:

```python
bull_count = number of snapshots where this currency was in strong_group
bear_count = number of snapshots where this currency was in weak_group

bull_count >= 4  → resolve "bullish"  (majority of recent reads were bullish)
bear_count >= 4  → resolve "bearish"  (majority of recent reads were bearish)
```

This leverages persistence — if a currency has been consistently strong all day, a single confused read doesn't flip the bias.

### 8.2 Step 2 — HTF Liquidity Proximity (78.6% Level)

If current price and the HTF range are provided:

```
HTF range = htf_liq_high − htf_liq_low

Level 78.6% from high = htf_liq_high − range × 0.786
Level 78.6% from low  = htf_liq_low  + range × 0.786

current_price <= level_from_high  → resolve "bullish"
  (price is near the bottom of HTF range, 78.6% of the way down — expect bounce)

current_price >= level_from_low   → resolve "bearish"
  (price is near the top of HTF range, 78.6% of the way up — expect turn)
```

The 78.6% level is a Fibonacci retracement level and represents the last defence zone before a full reversal.

### 8.3 Step 3 — HTF Consolidation Extreme

If the HTF consolidation boundaries are provided:

```
current_price >= htf_consol_high × 0.999  → resolve "bearish"
  (price is at the top of a known consolidation zone — expect rejection)

current_price <= htf_consol_low × 1.001   → resolve "bullish"
  (price is at the bottom of a known consolidation zone — expect support)
```

### 8.4 Failure Case

If none of the three steps resolve the bias:

```
return "neutral", "Cannot resolve — insufficient context"
```

A neutral resolution blocks any trade that depends on that currency having a clear directional bias.

### 8.5 The Authority Chain

Confusion resolution uses a top-down authority chain:

```
MN1 (highest authority)
 └─ W1  confused? → check MN1 range/consolidation
     └─ D1  confused? → check W1 range/consolidation
         └─ H4  confused? → check D1 range/consolidation
             └─ H1  confused? → check H4 range/consolidation
```

A confused H4 reads the D1 level context. A confused D1 reads the W1 context. This prevents lower timeframes from contradicting the macro picture.

---

## 9. How the Signal Engine Uses CS

**File:** `execution/bot/strategy/signal_engine.py`

### 9.1 The CS Signal Call

```python
def _cs_signal(self, symbol, cs_engine, bias_tf):
    base  = symbol[:3]   # e.g. "EUR"
    quote = symbol[3:6]  # e.g. "USD"
    return cs_engine.get_pair_signal(base, quote, bias_tf)
```

### 9.2 Inside `get_pair_signal()`

```python
base_avg  = raw_scores[base]["avg"]
quote_avg = raw_scores[quote]["avg"]
diff = base_avg - quote_avg

diff >= +1.3  → return  1  (BUY — base is stronger)
diff <= −1.3  → return −1  (SELL — quote is stronger)
else          → return  0  (no clear separation — no trade)
```

The threshold here mirrors the tradeable pairs selection threshold (1.3). Consistent logic end-to-end.

### 9.3 Where CS Fits in the Decision Tree

The signal engine runs the following checks **in order** before issuing a trade signal:

```
1. HTF liquidity override? (any higher TF has active liq-run → block)
2. CS signal — is there a clear directional edge? (cs_signal != 0)
3. HTF bias — is the price-action market state bullish or bearish?
4. Entry TF state — consolidation, inclined, or trending?
5. Trade context — trend continuation, pullback, or consolidation?
6. 4H alignment check (for H1 and M15 bias trades)
7. 78.6% liquidity zone block (pullback trades only)
8. Entry model selection (M1 through M7)
```

CS is **Step 2** — it's an early gate. If the currency strength doesn't confirm a direction, the bot stops evaluating before getting to entry models.

### 9.4 Non-Forex Assets in the Signal Engine

For metals, crypto, oil, and indices, the signal engine checks the bias dictionaries directly:

```python
for bias_dict in (metals_bias, crypto_bias, oil_bias, index_bias):
    if "XAUUSD" in bias_dict:
        bias = bias_dict["XAUUSD"]["bias"]
        return 1 if bias == "bullish" else -1 if bias == "bearish" else 0
```

These bypass the avg_score comparison since there's only one instrument per asset — the bias label is the signal.

### 9.5 Tradeable Symbol Gating

Before even calling `evaluate()`, the stream handler checks `is_symbol_tradeable_for_bias(symbol, bias_tf)`. If the symbol is not in the tradeable list for that timeframe (i.e. it failed the cascading gate), the signal engine is never called for it. CS acts as both a scoring system and a pre-filter.

---

## 10. Persistence — cs_bias_history.json

**File:** `data/cs_bias_history.json`

Every computed snapshot is saved to disk in a hierarchical monthly JSON structure. This serves two purposes:
1. **Confusion resolution** — the vote history needs to persist across bot restarts
2. **Startup recovery** — the bot doesn't need to recompute snapshots it already has

### 10.1 JSON Structure

```json
{
  "2026-06": {
    "monthly_snapshot": { ... },
    "tradeable_forex": ["AUDJPY", "EURJPY"],
    "tradeable_metals": ["XAUUSD"],
    "tradeable_crypto": [],
    "tradeable_oil": ["USOIL"],
    "tradeable_indices": [],
    "weeks": {
      "2026-W23": {
        "weekly_snapshot": { ... },
        "tradeable_forex": ["AUDJPY"],
        "days": {
          "2026-06-08": {
            "daily_snapshot": { ... },
            "tradeable_forex": ["AUDJPY", "EURJPY"],
            "4H_candles": {
              "2026-06-08T08:00": {
                "snapshot": { ... },
                "tradeable_forex": ["AUDJPY"],
                "1H_candles": {
                  "2026-06-08T09:00": {
                    "snapshot": { ... },
                    "tradeable_forex": ["AUDJPY"]
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}
```

### 10.2 Each Snapshot Dict Contains

```json
{
  "timeframe": "D1",
  "timestamp": "2026-06-08T00:01:23.456789+00:00",
  "scores":     { "EUR": 8.5, "GBP": 4.2, "AUD": 12.6, ... },
  "ranking":    ["AUD", "EUR", "GBP", "NZD", "USD", "CAD", "CHF", "JPY"],
  "strong_group": ["AUD", "EUR"],
  "weak_group":   ["JPY", "CHF"],
  "confused":     ["GBP", "NZD", "USD", "CAD"],
  "raw_scores": {
    "AUD": {"total": 12.6, "pairs": 7, "avg": 1.80},
    "JPY": {"total": -9.8, "pairs": 7, "avg": -1.40}
  },
  "tradeable_pairs": ["AUDJPY", "EURJPY", "AUDUSD"],
  "metals_bias": { "XAUUSD": {"bias": "bullish", "label": "TREND_BUY", "net": 2.0} },
  "crypto_bias": {},
  "oil_bias":    { "USOIL": {"bias": "bullish", "label": "TREND_BUY"} },
  "index_bias":  {}
}
```

### 10.3 Hierarchy Key Rules

All hierarchy keys (month, week, day, 4H slot) use **the time the snapshot was computed** (UTC), not the bar's own timestamp. The bar's timestamp is recorded inside the snapshot dict itself.

- Month key: `"2026-06"`
- Week key: `"2026-W23"` (ISO week)
- Day key: `"2026-06-08"`
- 4H candle key: `"2026-06-08T08:00"` (Exness UTC boundaries: 00, 04, 08, 12, 16, 20)
- 1H candle key: `"2026-06-08T09:00"`

### 10.4 Retention Policy

Only the **current and previous month** are kept. When a new month's data is written, any months older than the previous one are pruned. This keeps the file small without losing the recent history needed for confusion resolution.

### 10.5 Old Format Detection

On load, the engine detects if the file is in the old flat format (top-level keys were timeframe strings like `"D1"`, `"H4"`). If detected, the file is deleted and the engine rebuilds from live bars. This is a one-time migration step.

---

## 11. Full Data Flow Summary

```
MT5 (bar data)
      │
      ▼
main.py — fetch_bars() for all 28 forex pairs + metals + crypto + oil + indices
      │
      ▼
stream_handler._compute_v2_snapshot(timeframe, timestamp)
      │
      ▼
CurrencyStrengthEngineV2.compute_snapshot(timeframe, timestamp, pair_bars, consol_states)
      │
      ├─► For each forex pair (28 total):
      │       classify_pair_candle(curr, prev, consol boundaries)
      │         → (base_score, quote_score, label)
      │       Accumulate into fx_scores[base] and fx_scores[quote]
      │
      ├─► Compute avg_score per currency (total / pair_count)
      ├─► Sort into ranking (strongest → weakest)
      ├─► Classify: strong (avg >= 1.0) / weak (avg <= -0.5) / confused
      │
      ├─► For each metal (XAUUSD etc.):
      │       classify_pair_candle → b_score
      │       b_score >= 1.0 → bullish | <= -1.0 → bearish | else → skip
      │
      ├─► For each crypto (BTCUSD etc.):
      │       same as metals
      │
      ├─► For oil / indices:
      │       classify_pair_candle → label
      │       label == TREND_BUY/SELL only → tradeable
      │
      ├─► _build_forex_tradeable(timeframe, fx_avg)
      │       pairs where |avg_A - avg_B| >= 1.3
      │       → apply cascading gate (H4 ⊆ D1, H1 ⊆ H4)
      │
      ▼
CSSnapshot (stored in self._snapshots[timeframe])
      │
      ├─► _add_to_history() — flat list for resolve_bias()
      └─► _save_hierarchy() — write to cs_bias_history.json
      │
      ▼
signal_engine.evaluate(symbol, bias_tf, entry_tf, ...)
      │
      ├─► _cs_signal() → get_pair_signal(base, quote, bias_tf)
      │       diff = base_avg - quote_avg
      │       >= 1.3 → BUY | <= -1.3 → SELL | else → 0 (no trade)
      │
      └─► TradeSignal(direction, entry_model, stop_loss, tp_r, ...)
```

---

## Quick Reference — Scoring Constants

```python
# Trend states (both currencies get scored)
BASE_TREND_BUY    = +2.0;  QUOTE_TREND_BUY    = -2.0
BASE_TREND_SELL   = -2.0;  QUOTE_TREND_SELL   = +2.0

# Consolidation inclined (only the winning side scores)
BASE_INC_BUY      = +1.0;  QUOTE_INC_BUY      =  0.0
BASE_INC_SELL     =  0.0;  QUOTE_INC_SELL     = +1.0

# Consolidation close (weak directional signal)
BASE_BULL_CLOSE   = +0.5;  QUOTE_BULL_CLOSE   =  0.0
BASE_BEAR_CLOSE   =  0.0;  QUOTE_BEAR_CLOSE   = +0.5

# Neutral (no information)
BASE_NEUTRAL      =  0.0;  QUOTE_NEUTRAL      =  0.0

# Thresholds
MIN_CONSOL_PIPS   = 70        # below this = tight consolidation → zero score
TRADEABLE_MIN_DIFF = 1.3      # minimum avg score gap to consider a pair tradeable
STRONG_THRESHOLD  = +1.0      # avg score to qualify as "Strong"
WEAK_THRESHOLD    = -0.5      # avg score to qualify as "Weak"
```

---

*Generated from source: `execution/bot/strategy/currency_strength_v2.py`, `execution/bot/main.py`, `execution/bot/strategy/signal_engine.py`, `execution/bot/strategy/market_state.py`*
