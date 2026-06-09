# Entry Models — Full Technical Reference (M1 to M7)

> **Primary file:** `execution/bot/strategy/signal_engine.py`  
> **Supporting files:** `market_state.py`, `session.py`, `pullback_classifier.py`, `stream_handler.py`

---

## Table of Contents

1. [Pre-Trade Gates](#1-pre-trade-gates)
2. [Trade Context and TP Rules](#2-trade-context-and-tp-rules)
3. [M1 — Liquidity Run Entry (FRACTAL)](#3-m1--liquidity-run-entry-fractal)
4. [M2 — Post Liquidity Run Retracement (FRACTAL)](#4-m2--post-liquidity-run-retracement-fractal)
5. [M3 — Liquidity Run Failure (Session-Based)](#5-m3--liquidity-run-failure-session-based)
6. [M4 — 4H Trend Continuation (Session-Based)](#6-m4--4h-trend-continuation-session-based)
7. [M5 — 4H Consolidation Entry (Session-Based)](#7-m5--4h-consolidation-entry-session-based)
8. [M6 — Currency-Wide Momentum Entry (Forex Only)](#8-m6--currency-wide-momentum-entry-forex-only)
9. [M7 — Retracement Entry (No Liq-Run Required)](#9-m7--retracement-entry-no-liq-run-required)
10. [Model Priority and Evaluation Order](#10-model-priority-and-evaluation-order)
11. [Stop Loss Logic Summary](#11-stop-loss-logic-summary)
12. [Key Shared Concepts](#12-key-shared-concepts)

---

## 1. Pre-Trade Gates

Before any model is evaluated, seven gates run in sequence inside `evaluate()`. Any gate that fails returns a zero-direction `TradeSignal` immediately — no model runs after a failed gate.

### Gate 1 — HTF Liquidity Override

**Function:** `_htf_liquidity_override(bias_tf, all_states)`

Scans every timeframe above the current `bias_tf` in this order:
```
MN1 → W1 → D1 → H4 → H1 → M15 → M5 → M1
```

Two blocking conditions, checked for every higher TF:

**Condition 1 — Active closed liq-run:**
```
state.liquidity_run == True  →  block all models
```
This is set when a completed candle wicked beyond the previous extreme and closed back — a confirmed liq-run on that higher TF. Direction doesn't matter. Any higher TF with an active liq-run blocks everything.

**Condition 2 — Price within 78.6% of HTF range (directional):**
Only checked when `current_price`, `all_bars`, and `signal_direction` are passed.
```
HTF range   = prev_bar.high - prev_bar.low
level_786_from_high = htf_high - range × 0.786
level_786_from_low  = htf_low  + range × 0.786

SELL blocked: current_price <= level_786_from_high
  (price is near the bottom of HTF range — selling into bullish liq zone)

BUY blocked:  current_price >= level_786_from_low
  (price is near the top of HTF range — buying into bearish liq zone)
```

If any higher TF triggers either condition, the TF name is returned and the gate fails.

---

### Gate 2 — Currency Strength Signal

**Function:** `_cs_signal(symbol, cs_engine, bias_tf)`

Queries the CS V2 engine for the current bias TF snapshot:
```
diff = base_avg_score - quote_avg_score

diff >= +1.3  →  cs_signal =  1  (BUY — base stronger)
diff <= -1.3  →  cs_signal = -1  (SELL — quote stronger)
else          →  cs_signal =  0  (no clear separation)
```

The CS signal feeds into direction confirmation but does not block by itself at gate level — it's used downstream by M6 and M7 internally.

---

### Gate 3 — HTF Bias

**Function:** `_htf_bias(bias_state)`

The bias TF price-action state must be directional:
```
TREND_BUY or CONSOLIDATION_INCLINED_BUY   →  "bullish"
TREND_SELL or CONSOLIDATION_INCLINED_SELL →  "bearish"
CONSOLIDATION or UNDEFINED                →  "neutral"  → blocked
```

Plain consolidation on the bias TF = no trade.

---

### Gate 4 — Trade Context (PullbackClassifier)

**Function:** `PullbackClassifier.classify(symbol, bias_tf, entry_tf, all_states, all_bars)`

Walks all timeframes above `bias_tf` looking for a higher TF trending in the opposite direction to the bias. Result is one of:

| Context | Meaning |
|---|---|
| `TREND_CONTINUATION` | All relevant TFs aligned — clean trend trade |
| `PULLBACK_MONTHLY` | Monthly bullish, bias TF selling (or vice versa) |
| `PULLBACK_WEEKLY` | Weekly bullish, bias TF selling |
| `PULLBACK_DAILY` | Daily bullish, bias TF selling |
| `FLOW_CHANGE` | Key level broken — 2+ entry TF closes beyond it |
| `CONSOLIDATION_TRADE` | Bias TF is inclined consolidation (not trending) |
| `UNDEFINED` | Non-tradeable pullback (4H, 1H, 15M) or no data |

`UNDEFINED` blocks all models. Non-tradeable pullbacks (4H pullback, 1H pullback, 15M pullback) also return `UNDEFINED`.

**Key level integrity check:** A pullback is "intact" as long as price has not reached 78.6% of the higher TF's most recently closed candle range. Once price goes that deep, the pullback is no longer tradeable — the higher TF trend is about to resume. The classifier checks this using `_is_key_level_intact()`.

**Flow change detection:** `_is_flow_changed()` counts consecutive entry TF bar closes beyond the higher TF key level. If 2 or more consecutive closes are beyond it, the context becomes `FLOW_CHANGE`.

---

### Gate 5 — Daily Pullback Extra Gate

If context is `PULLBACK_DAILY`:
```
H4 state must exist AND H4 bias must NOT be "neutral"
```
Can't trade a daily pullback until the 4H has confirmed its trend direction in the same direction as the trade.

---

### Gate 6 — 4H Alignment (For M15 and H1 Bias)

If `bias_tf` is `"M15"` or `"H1"`:
```
H4 state must exist
H4 bias must be "neutral" OR same direction as htf_bias
If H4 disagrees with htf_bias → blocked
```

Prevents lower-timeframe alignments from fighting the 4H.

---

### Gate 7 — 78.6% Pullback Block (Pullback Contexts Only)

Only applies when context is `PULLBACK_MONTHLY`, `PULLBACK_WEEKLY`, or `PULLBACK_DAILY`.

Direction is reversed — in a pullback, the entry TF is moving **against** the higher TF. So the relevant liq zone is in the direction of that entry TF move:
```
Bullish HTF pullback → entry TF selling → pullback_direction = -1
Bearish HTF pullback → entry TF buying  → pullback_direction = +1
```

Calls `_htf_liquidity_override()` again with `current_price`, `all_bars`, and `pullback_direction`. If blocked:
- Tries M7 as a fallback. If M7 produces a valid signal, that fires instead.
- If M7 also fails, the entire evaluation is blocked.

---

## 2. Trade Context and TP Rules

The `PullbackClassifier` determines what kind of trade this is and what TP multiple to use.

### TP Rules Table

| Context | TP Multiple |
|---|:---:|
| `TREND_CONTINUATION` | **3.5R** |
| `PULLBACK_MONTHLY` | **3.0R** |
| `PULLBACK_WEEKLY` | **3.0R** |
| `PULLBACK_DAILY` | **2.0R** |
| `FLOW_CHANGE` | **2.0R** |
| `CONSOLIDATION_TRADE` | calculated from prev day high/low |
| `UNDEFINED` | blocked (never reaches TP) |

For `CONSOLIDATION_TRADE`, the TP is not an R multiple — it's a price target just above or below the previous day's high/low. The actual R value is calculated by dividing that distance by the risk, so the R adapts to where price is.

### What "Pullback" Means

A pullback is when the **entry timeframe** is trending toward the **bias timeframe's key level** (previous candle's high or low). It is NOT a reversal. The higher TF trend is still intact — the lower TF is just moving against it temporarily.

Examples:
- Monthly bullish, Weekly/Daily selling toward previous month's low = `PULLBACK_MONTHLY`
- Weekly bullish, Daily/4H selling toward previous week's low = `PULLBACK_WEEKLY`
- Daily bullish, 4H selling toward yesterday's low = `PULLBACK_DAILY`

4H pullback (H1 selling toward previous H4 low), 1H pullback, 15M pullback — these are NOT traded. They return `UNDEFINED` and are blocked.

---

## 3. M1 — Liquidity Run Entry (FRACTAL)

**Function:** `_model1()`  
**Alignments:** All 6 — MN1→D1, W1→H4, D1→H1, H4→M15, H1→M5, M15→M1  
**Order in evaluate():** First model checked

### Concept

The bias TF has run or is running liquidity. Either:
- The live bias TF candle is currently sweeping beyond the previous extreme (still open), OR
- The previous bias TF candle closed with a confirmed liq-run (already done)

M1 waits for the **entry TF** to confirm the reversal before entering.

---

### The Three Windows

#### Window 0 — Live Liq-Run (Real-Time)

The bias TF candle is still forming and has already wicked beyond the previous candle's extreme. Detected by `bias_state.live_liq_run == True`, set by `MarketStateAnalyser.update_live_candle()` which runs every poll cycle.

```
Bullish: bias_state.live_liq_run == True AND live_liq_run_direction == 1
  (live candle wicked below prev_low while bias is bullish)

Bearish: bias_state.live_liq_run == True AND live_liq_run_direction == -1
  (live candle wicked above prev_high while bias is bearish)
```

This triggers every poll cycle (every few seconds) as long as the live candle keeps wicking. As soon as the candle closes, this flag resets.

#### Window 2 — Post-Close Liq-Run

Candle B on the bias TF has already closed with a confirmed liq-run (wick beyond + close back). The stream handler sets `_m1_window2_active[(symbol, bias_tf)] = True` when that bar close is processed.

M1 then fires on every **entry TF bar close** during candle C's lifespan. `window2_active=True` is passed to `_model1()`. The flag is cleared by the stream handler when candle C closes on the bias TF.

#### Window 1 — Removed

Was redundant with Window 2. No longer exists in the codebase.

---

### Trigger A — Consolidation Breakout

Entry TF must already be in consolidation. Price then breaks beyond the consolidation boundary in the bias direction.

**Bearish setup:**
```
entry_state.state == CONSOLIDATION or CONSOLIDATION_INCLINED_SELL
AND entry_state.consol_low is not None
AND current_price < entry_state.consol_low
→ SELL signal
```

**Bullish setup:**
```
entry_state.state == CONSOLIDATION or CONSOLIDATION_INCLINED_BUY
AND entry_state.consol_high is not None
AND current_price > entry_state.consol_high
→ BUY signal
```

**Stop:** `_find_swing_stop()` on the entry TF.
- For SELL: find the most recent swing HIGH (candle whose high > both neighbors). Falls back to the highest high of the last 20 bars.
- For BUY: find the most recent swing LOW (candle whose low < both neighbors). Falls back to the lowest low of the last 20 bars.
- Fallback if no bars: `entry_state.consol_high` (sell) or `entry_state.consol_low` (buy).

---

### Trigger B — Confirmed Change of Flow

No consolidation required. The entry TF shows a direct direction change (CoF) already confirmed.

**Bearish setup:**
```
entry_state.change_of_flow == ChangeOfFlow.BEARISH
AND entry_state.cof_confirmed == True
→ SELL signal
```

**Bullish setup:**
```
entry_state.change_of_flow == ChangeOfFlow.BULLISH
AND entry_state.cof_confirmed == True
→ BUY signal
```

**Stop:** Same `_find_swing_stop()` on entry TF. Fallback = `bias_state.liq_run_candle_high` (sell) or `bias_state.liq_run_candle_low` (buy) — the extreme of the liq-run candle on the bias TF.

**Confidence:** 0.80 on both triggers.

---

### Restart Recovery

When the bot restarts while a liq-run is already in progress on the current live bias TF candle, the stream handler checks `should_arm_m1_restart_recovery()`. If conditions are valid, `_m1_restart_recovery_active[(symbol, bias_tf)]` is set.

`evaluate_m1_restart_recovery()` is called on every entry TF close. It calls `_model1(window2_active=True)` — same triggers, same stops. Reason string prefixed with `"M1 restart recovery:"`.

**Period check for restart recovery:** The liq-run timestamp must be within the current period:
- H4/D1/H1 bias TF → same calendar day (UTC)
- W1 bias TF → same ISO week
- MN1 bias TF → same month

---

## 4. M2 — Post Liquidity Run Retracement (FRACTAL)

**Function:** `_model2()`  
**Alignments:** All 6  
**Order in evaluate():** Second model checked  
**Entry type:** Market order (M2-B) or Limit order (M2-A)

### Concept

Candle B on the bias TF just closed as a confirmed liq-run. Instead of waiting for the entry TF to structure a consolidation or CoF (which M1 does), M2 enters based purely on **where candle B's close sits relative to 61.8% of candle B's range**. It's a faster, more aggressive entry.

---

### Critical Guard

```python
if not called_from_bias_tf:
    return TradeSignal()
```

M2 **only fires from the bias TF bar close path**. `called_from_bias_tf=True` must be explicitly passed from `stream_handler._evaluate_alignment()`. This ensures M2 is evaluated exactly once — the moment candle B closes. It never fires from the live polling loop or entry TF bar closes.

---

### Verification: Is Candle B a Genuine Liq-Run?

The last two closed bias TF bars are used: `candle_b = bias_bars[-1]`, `candle_a = bias_bars[-2]`.

```
Bullish: candle_b.low < candle_a.low  AND  candle_b.close > candle_a.low
  (B wicked below A's low but closed back above it)

Bearish: candle_b.high > candle_a.high  AND  candle_b.close < candle_a.high
  (B wicked above A's high but closed back below it)
```

Also requires `bias_state.liq_run_candle_high` and `liq_run_candle_low` to be set. If either check fails, M2 returns nothing.

---

### The 61.8% Level

Calculated from candle B's full range (`liq_run_candle_high - liq_run_candle_low`):

```
liq_rng = liq_high - liq_low

Bullish (B wicked down, closed back up):
  level_618 = liq_high - liq_rng × 0.618
  (61.8% of the way DOWN from B's high — approaching the swept low)

Bearish (B wicked up, closed back down):
  level_618 = liq_low + liq_rng × 0.618
  (61.8% of the way UP from B's low — approaching the swept high)
```

---

### Sub-variant M2-B — Market Order

Candle B's close is **already at or past** the 61.8% level:

```
Bullish: b_close <= level_618
  → BUY market order immediately at B's close price

Bearish: b_close >= level_618
  → SELL market order immediately at B's close price
```

This fires the instant candle B closes. No waiting for candle C.

---

### Sub-variant M2-A — Limit Order

Candle B's close has **not yet reached** 61.8%:

```
Bullish: b_close > level_618
  → Place LIMIT BUY at level_618
  → Candle C is now live — limit lives during C's lifespan

Bearish: b_close < level_618
  → Place LIMIT SELL at level_618
  → Expires when candle C closes
```

The limit order is placed at candle B's close and cancelled when candle C closes (the next bias TF bar opens). The stream handler manages this expiry.

---

### Stop Loss

```
BUY:  stop = liq_low  (candle B's absolute low — the wick extreme)
SELL: stop = liq_high (candle B's absolute high — the wick extreme)
```

The stop is the very bottom of the liq-run wick (buy) or very top (sell). Tight stop relative to the trade entry.

**Confidence:** 0.80. **TP:** From PullbackClassifier context.

---

## 5. M3 — Liquidity Run Failure (Session-Based)

**Function:** `_model3()`  
**Alignments:** H4→M15, D1→H1, W1→H4, MN1→D1 (any alignment with session candles)  
**Entry type:** Market order at C3's close — no entry TF involved  
**Called from:** `evaluate_m3()` → called directly by stream handler on bias TF bar close

### Concept

C1 and C2 are both trending in the bias direction (Asia session trending). C3 attempts to reverse — it tries to run C2's liquidity from the opposite direction — but fails. It doesn't reach C2's extreme. It closes back inside C2's range. The trend resumes. Enter at C3's close.

This is a **pure bias TF entry**. No entry TF is involved. `entry_tf = bias_tf` in the returned signal.

---

### Session Candle Definitions (Exness UTC)

| Position | UTC Open | Label | Role |
|:---:|:---:|:---:|---|
| C1 | 00:00 | Asia open | Sets bias direction for the day |
| C2 | 04:00 | Asia mid | Extends/confirms C1 direction |
| C3 | 08:00 | Pre-London | Attempts reversal — should fail |
| C4 | 12:00 | London open | Execution candle |

These are position-based in the code (`session.get_candle(1/2/3)`) so changing the broker in `config.py` updates the times automatically.

---

### Failure Conditions

The `session.check_liq_run_failure()` method validates these before M3 even runs:

**Bearish failure → SELL:**
```
C1.is_bearish  (C1 close < C1 open)
AND C2.is_bearish  (C2 close < C2 open)
AND C3.is_bullish  (C3 close > C3 open — the attempted reversal)
AND C3.high < C2.high   (C3 failed to reach C2's high — the stop cluster)
AND C3.close > C2.low   (C3 closed back inside C2's range — genuine failure)
AND htf_bias == "bearish"
```

C3 tried to rally and hit stops above C2's high, but didn't make it there. It closed back inside C2's range. Bears held. Sell now.

**Bullish failure → BUY:**
```
C1.is_bullish
AND C2.is_bullish
AND C3.is_bearish  (the attempted reversal)
AND C3.low > C2.low    (C3 failed to reach C2's low — the stop cluster)
AND C3.close < C2.high (C3 closed back inside C2's range)
AND htf_bias == "bullish"
```

---

### Stop Loss

```
Bearish: stop = C2.high  (the level C3 tried but failed to reach)
Bullish: stop = C2.low
```

The stop is placed exactly where C3 was "supposed to go" but didn't. If the market eventually reaches that level, the trade thesis is wrong.

**Entry:** Market order at C3's close price (the bias TF bar close).  
**TP:** From PullbackClassifier context.

### Path Through Code

`evaluate_m3()` is called directly from `stream_handler.on_new_bar()` when a new bias TF bar closes, before `evaluate()` is called. It runs independently of the main model evaluation chain. The HTF override is NOT checked here — M3 is considered high priority.

---

## 6. M4 — 4H Trend Continuation (Session-Based)

**Function:** `_model4()`  
**Alignment:** H4→M15 ONLY  
**Order in evaluate():** Third model checked (after M1 and M2)

### Concept

The Asia session (C1 + C2) trends consistently in the bias direction. C3 (the pre-London H4 bar) runs C2's liquidity — it sweeps below C2's low (bullish) or above C2's high (bearish) and closes back. This sweep is the "load" for the London continuation. Enter on the M15 once it confirms the turn.

This is the most structured session setup in the system. It requires the full Asia setup to be in place before C3 is even evaluated.

---

### The Two Windows

#### Window 0 — C3 is Live

C3 is the currently forming H4 bar. It has already wicked beyond C2's extreme during its lifespan. `bias_state.live_liq_run == True` with matching direction.

```
Bullish: live_liq_run_direction == 1  (live C3 wicked below C2.low)
Bearish: live_liq_run_direction == -1 (live C3 wicked above C2.high)
```

Entry triggers fire on M15 closes during C3's lifespan.

#### Window 2 — C3 Already Closed

C3 is now the most recently closed H4 bar (`bias_bars[-1]`). C4 is now live.

Verification uses a timestamp match: the stored `bias_state.liq_run_bar_time` must match the timestamp of `bias_bars[-1]` within 60 seconds (nanosecond precision):

```python
ts_match = abs(pd.Timestamp(c3_ts).value - pd.Timestamp(liq_bar_time).value) < 60_000_000_000
```

Then C3's actual liq-run is re-verified against C2:
```
Bullish: c3.low < c2.low AND c3.close > c2.low
Bearish: c3.high > c2.high AND c3.close < c2.high
```

Window 2 expires naturally when C4 closes — `bias_bars[-1]` shifts to C4, the timestamp no longer matches C3, and `liq_run_active` stays False.

---

### C1 and C2 Direction Requirement

Beyond the liq-run being active, both session candles must confirm:

```
Bullish: c1.is_bullish AND c2.is_bullish   (both close > open)
Bearish: c1.is_bearish AND c2.is_bearish
```

A single consolidation candle in C1 or C2 disqualifies M4 for that session. This is the strictest session filter in the system.

---

### Entry Triggers on M15

**Trigger A — Consolidation Breakout:**

```
Bullish:
  entry_state.state in (CONSOLIDATION, CONSOLIDATION_INCLINED_BUY)
  AND entry_state.consol_high is not None
  AND current_price > entry_state.consol_high
  → BUY
  Stop: _find_swing_stop(all_bars, "M15", direction=1, fallback=consol_low)

Bearish:
  entry_state.state in (CONSOLIDATION, CONSOLIDATION_INCLINED_SELL)
  AND entry_state.consol_low is not None
  AND current_price < entry_state.consol_low
  → SELL
  Stop: _find_swing_stop(all_bars, "M15", direction=-1, fallback=consol_high)
```

**Trigger B — Confirmed CoF:**

```
Bullish:
  entry_state.change_of_flow == BULLISH AND cof_confirmed == True
  → BUY
  Stop: bias_state.liq_run_candle_low (C3's low)
  Sanity: if stop >= current_price → stop = current_price × 0.999

Bearish:
  entry_state.change_of_flow == BEARISH AND cof_confirmed == True
  → SELL
  Stop: bias_state.liq_run_candle_high (C3's high)
  Sanity: if stop <= current_price → stop = current_price × 1.001
```

If neither trigger fires, M4 logs `"M4 WATCHING"` and returns nothing. It re-evaluates on the next M15 bar close.

---

### Restart Recovery

`evaluate_m4_restart_recovery()` — handles the case where the bot restarted after C3 already closed with a liq-run. The stream handler `_m4_restart_recovery_active[(symbol, "H4")]` flag is set on startup if:
1. C3 already ran C2's liquidity (confirmed from seeded bars)
2. The M15 turn opportunity was not already missed

Same `_model4()` call. Reason prefixed with `"M4 restart recovery:"`.

**Confidence:** 0.80.

---

## 7. M5 — 4H Consolidation Entry (Session-Based)

**Function:** `_model5()`  
**Alignment:** H4→M15 ONLY  
**Order in evaluate():** Fourth model checked

### Concept

The entire H4 session is consolidating. No trending C1, C2, or C3 candles. The H4 market state engine has built up a consolidation range (`consol_low` / `consol_high`) across multiple bars. M5 trades the **touch of the H4 consolidation boundary on the M15** — expecting either a rejection (close back inside) or a confirmed turn.

This is a mean-reversion setup at the H4 level, entered on M15 confirmation.

---

### Setup Requirements

1. **H4 bias state must NOT be TREND_BUY or TREND_SELL or UNDEFINED.**  
   Acceptable states: `CONSOLIDATION`, `CONSOLIDATION_INCLINED_BUY`, `CONSOLIDATION_INCLINED_SELL`.  
   If H4 is trending, M5 is invalid — use M4 instead.

2. **H4 consolidation boundaries must exist:**  
   `bias_state.consol_low is not None AND bias_state.consol_high is not None`

3. **C1 and C2 session candles must exist** (used for the M5_SHIFT exception check).

---

### The M5_SHIFT Exception

If C3 closes beyond the H4 consolidation boundary, the range has been broken. M5 is not valid. The model returns a special signal telling the stream handler to switch alignments:

```
Bullish bias + C3 is bearish + C3.close < bias_state.consol_low:
  → direction=0, entry_model="M5_SHIFT", bias_tf="D1", entry_tf="H1"

Bearish bias + C3 is bullish + C3.close > bias_state.consol_high:
  → direction=0, entry_model="M5_SHIFT", bias_tf="D1", entry_tf="H1"
```

The stream handler reads `entry_model == "M5_SHIFT"` and begins monitoring the D1→H1 alignment for that symbol instead of H4→M15.

---

### Windows and Time Gate

**Window 0 — C3 is Live (with 3-hour gate):**

Entry is only allowed 3 hours after C3 opens. On Exness: C3 opens at 08:00 UTC, so entry only allowed from 11:00 UTC onward.

```python
_gate_hour = (_c3_hour + 3) % 24
after_gate = now_utc_hour >= _gate_hour
```

Before 11:00 UTC → `after_gate = False` → M5 returns nothing. This prevents entering too early in C3's lifespan before the setup matures.

**Window 2 — C3 Already Closed:**

C3 closed as a consolidation bar. C4 is now live. `window2_active=True` passed from stream handler. No time gate — it has already passed by definition. Window expires when C4 closes.

---

### Entry Triggers on M15

The triggers use the **H4 consolidation boundaries** (not M15 boundaries):

**BUY setup — M15 touched H4 consol_low:**
```
last_bar["low"] <= h4_consol_low   (M15 wicked to/below the H4 floor)

Trigger A: last_bar["close"] > h4_consol_low
  (M15 closed back above — rejection wick off H4 support)
  → BUY market order

Trigger B: entry_state.change_of_flow == BULLISH AND cof_confirmed == True
  (M15 CoF confirmed after touching the level)
  → BUY market order
```

**SELL setup — M15 touched H4 consol_high:**
```
last_bar["high"] >= h4_consol_high  (M15 wicked to/above the H4 ceiling)

Trigger A: last_bar["close"] < h4_consol_high
  (M15 closed back below — rejection wick off H4 resistance)
  → SELL market order

Trigger B: entry_state.change_of_flow == BEARISH AND cof_confirmed == True
  → SELL market order
```

**Stop:** `_find_swing_stop()` on M15. Fallback = `h4_consol_low` (buy) or `h4_consol_high` (sell).

---

### TP Logic for M5

When context is `CONSOLIDATION_TRADE`:
```
BUY:  dist_to_prev_high = abs(prev_day.high + buffer - current_price)
      tp_r = dist_to_prev_high / risk

SELL: dist_to_prev_low = abs(current_price - (prev_day.low - buffer))
      tp_r = dist_to_prev_low / risk

buffer = current_price × 0.0001  (~1 pip)
Fallback: tp_r = 1.5
```

For other contexts: standard TP from PullbackClassifier.

**Confidence:** 0.80.

---

## 8. M6 — Currency-Wide Momentum Entry (Forex Only)

**Function:** `_model6()`  
**Alignments:** D1→H1 and W1→H4 ONLY  
**Order in evaluate():** Fifth model checked

### Concept

M6 doesn't look at a single pair. It scans the entire 8-currency forex universe to detect when a currency is **weak across the board** — the majority of its pairs are all confirming the same weakness simultaneously on the current entry TF bar. This is a broad macro momentum signal with a high conviction threshold.

---

### Step 1 — Across-Board Weakness Detection

Uses the CS V2 snapshot for the current bias TF:

```python
snapshot = cs_engine.get_snapshot(bias_tf)
strong_group = snapshot.strong_group   # avg >= +1.0
weak_group   = snapshot.weak_group     # avg <= -0.5
```

For each currency in `weak_group`, count how many of its eligible pairs confirm weakness on the current entry TF bar:

```
For each weak_cur in weak_group:
  For each other_cur in all 8 currencies (skip other weak currencies):

    If other_cur is base (notation rank lower than weak_cur):
      pair = f"{other_cur}{weak_cur}"
      confirmation = pair bar is BULLISH (close > open)
      (pair going up = quote/weak currency losing)

    If weak_cur is base (notation rank lower than other_cur):
      pair = f"{weak_cur}{other_cur}"
      confirmation = pair bar is BEARISH (close < open)
      (pair going down = base/weak currency losing)

    Count confirmations
```

**Threshold:**
```
required = min(4, total_eligible - 1)
needs at least 3 eligible pairs

if total_eligible >= 3 AND confirmations >= required:
  weak_cur qualifies
```

The weak currency with the highest confirmation count becomes `best_weak_cur`. The top of `strong_group` becomes `best_strong_cur`.

---

### Step 2 — Path 1: Liq-Run Pair (Priority)

Scan all pairs involving `best_weak_cur` against non-weak currencies for a live liq-run on the bias TF:

```python
if pair_state.live_liq_run:
    direction == 1 and live_liq_run_direction == 1  →  liq_run found (BUY)
    direction == -1 and live_liq_run_direction == -1 →  liq_run found (SELL)
```

This is **Window 0 only**. No Window 1 or Window 2 for M6's liq-run path. Once the bias TF candle closes, that specific liq-run opportunity is gone.

If a liq-run pair is found, entry triggers on the entry TF:

**Trigger A — Consolidation Breakout:**
```
BUY: entry TF in consolidation, broke above consol_high
  → BUY
  Stop: liq_run_candle_low of that pair; fallback consol_low
  Sanity: if stop >= current_price → stop = current_price × 0.999

SELL: entry TF in consolidation, broke below consol_low
  → SELL
  Stop: liq_run_candle_high of that pair; fallback consol_high
  Sanity: if stop <= current_price → stop = current_price × 1.001
```

**Trigger B — Confirmed CoF:**
```
BUY:  change_of_flow == BULLISH AND cof_confirmed → BUY
      Stop: liq_run_candle_low

SELL: change_of_flow == BEARISH AND cof_confirmed → SELL
      Stop: liq_run_candle_high
```

---

### Step 2 — Path 2: No Liq-Run (CoF Only Fallback)

If no pair has an active live liq-run, fall back to the strongest vs weakest pair:

```
nr_s = notation rank of best_strong_cur
nr_w = notation rank of best_weak_cur

if nr_s < nr_w:   strong is base → BUY (strong vs weak)
else:             weak is base   → SELL (strong vs weak)
```

**Only Trigger B applies here** (confirmed CoF required — no consolidation breakout fallback):
```
BUY:  CoF BULLISH confirmed → BUY
      Stop: bias_state.liq_run_candle_low; fallback current_price × 0.999

SELL: CoF BEARISH confirmed → SELL
      Stop: bias_state.liq_run_candle_high; fallback current_price × 1.001
```

**Confidence:** 0.80. **TP:** From PullbackClassifier context.

---

## 9. M7 — Retracement Entry (No Liq-Run Required)

**Function:** `_model7()`  
**Alignments:** H4→M15, D1→H1, W1→H4  
**Order in evaluate():** Last model checked  
**Also triggered as:** Fallback when Gate 7 (78.6% pullback block) fires  
**TP:** Always 2R — hardcoded, does not use PullbackClassifier

### Concept

The simplest structural model. No liq-run required. No session candles required. No across-board currency check. Price simply needs to **pull back at least 61.8% into the most recently closed bias TF candle's range**, then show a turn on the entry TF. Clean and mechanical.

M7 also acts as a fallback — when a pullback trade is blocked by the 78.6% zone (Gate 7), the engine tries M7 first. If M7 fires, it supersedes the block.

---

### Step 1 — Bias TF Must Be Trending

`htf_bias` must be "bullish" or "bearish". Neutral = return nothing immediately.

---

### Step 2 — 61.8% Retracement Check

Uses `bias_bars[-1]` — the most recently closed bias TF candle:

```
pb_range = pb_high - pb_low

level_618  = pb_low  + pb_range × 0.618   (61.8% from low — used for bearish check)
level_382  = pb_high - pb_range × 0.618   (61.8% from high — used for bullish check)
```

The check is performed on **scoped entry TF bars** — only bars that opened AFTER the current live bias candle opened. This measures how far price has moved within the current live bias TF candle, not historical bars.

```python
live_bias_open = prev_bias_timestamp + TF_DELTA[bias_tf]

scoped_bars = [bar for bar in entry_bars if bar.timestamp >= live_bias_open]

live_bias_high = max(bar.high for bar in scoped_bars)
live_bias_low  = min(bar.low  for bar in scoped_bars)
```

**Bearish bias (trend down, pullback up into the candle):**
```
Required: live_bias_high >= level_618
(price pulled back at least 61.8% of the way up from the candle's low)
If live_bias_high < level_618 → return nothing
```

**Bullish bias (trend up, pullback down into the candle):**
```
Required: live_bias_low <= level_382
(price pulled back at least 61.8% of the way down from the candle's high)
If live_bias_low > level_382 → return nothing
```

Deeper retracements (78.6%, 100%) are all valid — the rule is `>=` 61.8%, not exactly 61.8%. Once the level is reached, M7 logs `"M7 WATCHING"` and starts checking for an entry trigger.

---

### Entry Triggers on Entry TF

**Trigger A — Consolidation Breakout:**

```
Bearish:
  entry_state in (CONSOLIDATION, CONSOLIDATION_INCLINED_SELL)
  AND consol_low is not None AND consol_high is not None
  AND current_price < entry_state.consol_low
  → SELL
  Stop: entry_state.consol_high  (top of the consolidation range)

Bullish:
  entry_state in (CONSOLIDATION, CONSOLIDATION_INCLINED_BUY)
  AND consol_high is not None AND consol_low is not None
  AND current_price > entry_state.consol_high
  → BUY
  Stop: entry_state.consol_low  (bottom of the consolidation range)
```

**Trigger B — Confirmed CoF:**

```
Bearish:
  change_of_flow == BEARISH AND cof_confirmed == True
  AND entry_state.cof_candle_high is not None
  → SELL
  Stop: entry_state.cof_candle_high  (the swing high that formed)
  Sanity: if stop <= current_price → stop = current_price × 1.001

Bullish:
  change_of_flow == BULLISH AND cof_confirmed == True
  AND entry_state.cof_candle_low is not None
  → BUY
  Stop: entry_state.cof_candle_low  (the swing low that formed)
  Sanity: if stop >= current_price → stop = current_price × 0.999
```

**TP:** Always 2R. Not from PullbackClassifier.  
**Confidence:** 0.80.

---

### M7 Restart Recovery

`evaluate_m7_restart_recovery()` — handles restart after the live bias candle already reached 61.8% retracement. The stream handler arms `_m7_restart_recovery_active` on startup if conditions are met.

Same `_model7()` call. Context must not be `UNDEFINED` (checked before calling). Reason prefixed with `"M7 restart recovery:"`.

---

## 10. Model Priority and Evaluation Order

Within `evaluate()`, models are tried in strict sequence. The **first model that returns a non-zero direction wins** and is returned immediately:

```
Gates 1–7  (any failure → return zero signal)
      │
      ▼
   1. M1  ←── Liq-run entry (Window 0 or Window 2)
      │        All alignments
      │
   2. M2  ←── Post liq-run retracement (ONLY on bias TF bar close)
      │        All alignments
      │
   3. M4  ←── 4H trend continuation (H4→M15 only)
      │        Skippable via skip_models set
      │
   4. M5  ←── 4H consolidation (H4→M15 only)
      │
   5. M6  ←── Currency-wide momentum (D1→H1 and W1→H4 only)
      │
   6. M7  ←── Retracement, no liq-run (H4→M15, D1→H1, W1→H4 only)
      │        Always 2R TP
      │
   (no signal)  →  "No valid entry"
```

**M3** is not in this chain. It runs separately via `evaluate_m3()` called directly by the stream handler on every bias TF bar close.

**M7 as fallback** — When Gate 7 fires (78.6% pullback block), before returning a blocked signal the engine tries M7 directly:
```python
if liq_zone_block:
    if "M7" not in skip_models and (bias_tf, entry_tf) in SESSION_MODEL_ALIGNMENTS["M7"]:
        m7 = self._model7(...)
        if m7.direction != 0:
            m7.tp_r = 2.0
            return m7   # M7 overrides the pullback block
    return TradeSignal(direction=0, reason="Pullback blocked: ...")
```

---

## 11. Stop Loss Logic Summary

### `_find_swing_stop()` — The Core Stop Function

Used by M1, M4 for Trigger A stops.

```
Scan the last min(20, len(bars)) entry TF bars from right to left (newest first):

For BUY stop (swing LOW):
  Find bar[i] where bar[i].low < bar[i-1].low AND bar[i].low < bar[i+1].low
  → genuine valley — use this as stop
  Fallback: min(bar.low for bar in recent)
  Final fallback: provided fallback value

For SELL stop (swing HIGH):
  Find bar[i] where bar[i].high > bar[i-1].high AND bar[i].high > bar[i+1].high
  → genuine peak — use this as stop
  Fallback: max(bar.high for bar in recent)
  Final fallback: provided fallback value
```

### Model Stop Summary

| Model | Trigger | Stop Location |
|---|---|---|
| M1 | Trigger A (consol breakout) | Swing high/low on entry TF (last 20 bars) |
| M1 | Trigger B (CoF) | Swing high/low on entry TF; fallback = liq-run candle extreme on bias TF |
| M2 | M2-A and M2-B | Candle B's absolute low (BUY) or absolute high (SELL) |
| M3 | Both directions | C2.high (bearish) or C2.low (bullish) |
| M4 | Trigger A (consol breakout) | Swing high/low on M15; fallback = consol boundary |
| M4 | Trigger B (CoF) | C3's low (BUY) or C3's high (SELL); fallback = price × 0.999/1.001 |
| M5 | Trigger A and B | Swing high/low on M15; fallback = H4 consol boundary |
| M6 | Path 1 Trigger A | Liq-run candle extreme of the specific triggered pair |
| M6 | Path 1 Trigger B | Liq-run candle extreme of the specific triggered pair |
| M6 | Path 2 (CoF only) | `bias_state.liq_run_candle_low/high`; fallback = price × 0.999/1.001 |
| M7 | Trigger A (consol breakout) | `entry_state.consol_high` (SELL) or `consol_low` (BUY) |
| M7 | Trigger B (CoF) | `entry_state.cof_candle_high` (SELL) or `cof_candle_low` (BUY) |

---

## 12. Key Shared Concepts

### Change of Flow (CoF)

Set in `MarketStateAnalyser._update_change_of_flow()` when a bar closes against the prior trend state:

```
Bullish trend → bar closes below prev candle's low   → CoF = BEARISH, cof_confirmed = False
Bearish trend → bar closes above prev candle's high  → CoF = BULLISH, cof_confirmed = False
```

Confirmed in `_update_cof_confirmation()` on the **next bar** when either:
1. Current bar closes beyond the CoF candle's extreme (close < CoF candle low for bearish, close > CoF candle high for bullish)
2. An FVG exists in the CoF direction (fair value gap created by the CoF candle)

M1-B, M4-B, M5-B, M6 Path 1+2, M7-B all require `cof_confirmed == True`. An unconfirmed CoF never triggers an entry.

---

### Live Liq-Run vs Closed Liq-Run

**Closed liq-run** (`state.liquidity_run`) — set during `MarketStateAnalyser.update()` when a completed bar passes the wick+close-back test on the OHLC data. This is for Window 2.

**Live liq-run** (`state.live_liq_run`) — set during `MarketStateAnalyser.update_live_candle()` called every poll cycle with the still-forming candle's current high/low. Does NOT require the candle to close back — just that price wicked beyond the level. This is for Window 0.

The distinction matters: Window 0 fires while the candle is still moving; Window 2 fires after it has closed with proof.

---

### Session Candles (C1–C4)

`SessionEngine` maps H4 bars by UTC open hour using `config.H4_SESSION_UTC`:

```python
# Exness
H4_SESSION_UTC = [0, 4, 8, 12]   # C1=00:00, C2=04:00, C3=08:00, C4=12:00

# To migrate to Pepperstone — change config only:
H4_SESSION_UTC = [21, 1, 5, 9]   # C1=21:00, C2=01:00, C3=05:00, C4=09:00
```

All session logic uses `session.get_candle(1/2/3/4)` positionally. No hardcoded time strings in M3/M4/M5 — migrating brokers requires only a config change.

`is_bullish` and `is_bearish` are calculated as `close > open` and `close < open` at candle creation (`SessionCandle.__post_init__`).

---

### Trade Signal Output

Every model returns a `TradeSignal` dataclass:

```python
@dataclass
class TradeSignal:
    direction:     int    # 1=BUY, -1=SELL, 0=no signal
    entry_model:   str    # "M1", "M2", "M3", ... "M7"
    stop_loss:     float  # stop loss price
    reason:        str    # human-readable explanation
    confidence:    float  # always 0.80 for valid signals
    bias_tf:       str    # e.g. "H4"
    entry_tf:      str    # e.g. "M15"
    trade_context: str    # from TradeContext enum
    tp_r:          float  # R multiple for take profit
    limit_price:   float  # 0.0 = market order; >0 = limit order price
    is_limit:      bool   # True = M2-A limit order
```

All models produce `direction=0` signals (no trade) on failure rather than raising exceptions. This allows the evaluation chain to fall through cleanly to the next model.

---

### Alignment Pairs and Timeframe Scope

The active alignments define which bias and entry TF combinations are monitored simultaneously:

```
MN1 → D1    (Monthly bias, Daily entry)
W1  → H4    (Weekly bias, 4H entry)
D1  → H1    (Daily bias, 1H entry)
H4  → M15   (4H bias, 15M entry)
H1  → M5    (1H bias, 5M entry)
M15 → M1    (15M bias, 1M entry)
```

Each pair runs all applicable models independently. A signal on `D1→H1` does not prevent a signal on `H4→M15` — they are evaluated and traded separately.

Session models (M3/M4/M5) only apply to the H4 bias timeframe pairings. Fractal models (M1/M2) apply to all pairings.

---

*Generated from source: `execution/bot/strategy/signal_engine.py`, `execution/bot/strategy/market_state.py`, `execution/bot/strategy/session.py`, `execution/bot/strategy/pullback_classifier.py`, `execution/bot/main.py`*
