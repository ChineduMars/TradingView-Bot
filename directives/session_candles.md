# Session Candle Framework

## Overview

The trading day is built around 4H candles anchored to **5PM New York time**.
Each candle has a specific name, role, and relationship to the entry models.
Understanding which candle is which — and what it means — is the foundation
of M3, M4, and M5.

This note documents the **Pepperstone version** where the broker prints a new
daily candle at **5PM New York** and the 4H candles follow from there.

---

## The 6 Daily Candles (Pepperstone — 5PM NY anchor)

When the daily candle opens at 5PM NY, six 4H candles fill that day:

| Candle Name | NY Time | Role |
|-------------|---------|------|
| **5PM candle** | 5:00 PM NY | First candle of the day. Asia pre-open. NY session is closing. |
| **9PM candle** | 9:00 PM NY | Asia mid-session. Tokyo fully active. |
| **1AM candle** | 1:00 AM NY | Pre-London. Frankfurt open. The critical pivot candle. |
| **5AM candle** | 5:00 AM NY | London open. Primary execution window. |
| **9AM candle** | 9:00 AM NY | New York open. Secondary execution window. |
| **1PM candle** | 1:00 PM NY | NY mid-session / London close. |

The **4PM candle** is sometimes referenced as the close of the NY session
(the last full hour before the new 5PM daily candle opens).

---

## What Each Candle Means and Does

### 5PM Candle — "First Asia Candle"

The daily candle just opened. New York is in its last hour of trading.
Asia (Sydney, then Tokyo) is about to open.

This candle sets the **overnight directional intent**.

- If it sells (bearish): Asia is likely to continue selling into the 9PM candle
- If it buys (bullish): Asia is likely to continue buying
- If it consolidates: no clear overnight direction yet — wait for 9PM

**Used in M3, M4, M5 as the first reference candle.**

---

### 9PM Candle — "Second Asia Candle"

Tokyo is fully open. This is the heart of the Asian session.

This candle **confirms or denies** what the 5PM candle started.

- 5PM bullish + 9PM bullish = strong Asia trend, London likely to continue
- 5PM sells + 9PM sells = strong Asia sell pressure, London likely to continue
- 5PM one direction + 9PM reverses = mixed session — 1AM candle becomes critical

**The 9PM candle's HIGH or LOW is the key liquidity level for M3 and M4.**

In M3 (Liquidity Run Failure):
> The 1AM candle must NOT reach the 9PM candle's high (bearish setup) or low
> (bullish setup). If it tries and fails, the liquidity run fails → 5AM executes
> in the original direction. The **stop is placed at the 9PM candle's high/low**.

In M4 (Trend Continuation):
> The 1AM candle is expected to RUN the 9PM candle's liquidity (sweep its high
> or low), then return back into the trend. This is the setup trigger.

---

### 1AM Candle — "The Pivot Candle"

Frankfurt opens. London is 1 hour away.

This is **the most important candle in the session framework**. Everything
in M3, M4, and M5 pivots on what this candle does relative to the 9PM candle.

There are three scenarios:

**Scenario A — 1AM continues trend (M4 candidate)**
The 1AM candle runs the 9PM candle's liquidity (sweeps its high or low),
then closes back in the direction of the 5PM and 9PM candles.
→ This is the M4 setup. London is using the liquidity run to continue the trend.
→ Execute on 15 minutes as 1AM plays out.

**Scenario B — 1AM reverses but fails (M3 candidate)**
The 1AM candle becomes bullish against a bearish 5PM+9PM, OR bearish against
a bullish 5PM+9PM — but does NOT reach the 9PM candle's extreme.
→ The reversal attempt has failed. The liquidity run has failed.
→ This is the M3 setup. Expect 5AM to continue the original 5PM+9PM direction.
→ Entry: sell/buy at M3 trigger. Stop: 9PM candle high/low.

**Scenario C — 1AM consolidates (M5 candidate)**
5PM consolidated. 9PM consolidated. 1AM also consolidates.
The market is coiling. Range is building.
→ This is the M5 setup. The consolidation will break at some point.
→ Buy near consolidation low (bullish daily bias) or sell near consolidation high.
→ Execute on 15 minutes. Time gate: do not enter until 3 hours after 1AM opens
  (that puts you into the London session window).

**Scenario D — 1AM fully reverses (no trade)**
The 1AM candle fully reverses AND reaches/exceeds the 9PM candle's extreme.
→ This is not a session model setup. The market has changed character.
→ Wait for the daily→1H alignment to resolve.

---

### 5AM Candle — "London Open / Execution Candle"

London is fully open. This is the highest-volume candle of the day.

**M3 execution**: If 1AM failed its reversal, 5AM should continue the
5PM+9PM direction. Enter at the 5AM open or first 15M confirmation.

**M4 execution**: After 1AM ran 9PM liquidity and returned, 5AM is where
the trend continuation accelerates. Look for 15M CoF or consolidation
breakout at the 5AM open.

**M5 execution**: The 3-hour gate from 1AM expires around 4AM NY —
right before 5AM opens. The 15M setup at the edge of the consolidation
should be fully formed by now. Enter as 5AM opens or within the first
15M candles of 5AM.

---

### 9AM Candle — "New York Open"

New York opens during this candle. Second high-volume window of the day.

If London didn't give a clean setup, 9AM sometimes provides a second chance
on M3/M4/M5 style setups — but now you're using the **5AM candle** as your
reference instead of the 9PM candle. The same logic applies fractally:

- Did 5AM + 9AM trend the same direction? → M4 candidate off 9AM
- Did 9AM reverse 5AM but fail to reach 5AM extreme? → M3 candidate off 9AM
- Did 5AM + 9AM both consolidate? → M5 candidate off 9AM

---

### 1PM Candle — "London Close / NY Afternoon"

London closes during this candle. NY afternoon session.

Lower volume. Setups here are lower quality. Not a primary execution window.
Useful for context and bias confirmation only.

---

### 4PM Candle — "Pre-NY Close"

The last 4H candle before the new 5PM daily candle opens.

This candle represents end-of-day positioning. Not used in session models.
Its close directly feeds into the next day's 5PM candle setup.

---

## Summary: Which Candle Does What in Each Model

| Model | 5PM | 9PM | 1AM | 5AM |
|-------|-----|-----|-----|-----|
| **M3** | Sets direction | Confirms direction. Its HIGH/LOW is the key level. | Reverses but FAILS to reach 9PM extreme → trigger | Continues 5PM+9PM direction. **Entry here.** Stop = 9PM H/L |
| **M4** | Sets direction | Confirms direction. Its HIGH/LOW is the liquidity target. | RUNS 9PM liquidity (sweeps it), then returns to trend | Trend resumes. **Execute on 15M here.** |
| **M5** | Consolidates | Also consolidates | Also consolidates (coiling) | **Execute on 15M here.** Buy/sell near consolidation extreme. Time gate: 3hrs after 1AM |

---

## The Critical Insight

**The 9PM candle is always the reference level.**

In M3: the 9PM high/low is the level the 1AM candle must NOT reach
  → if it reaches it, M3 is invalidated.

In M4: the 9PM high/low is the level the 1AM candle MUST reach and sweep
  → if it doesn't sweep it, M4 is not set up.

This is why the 9PM candle is so important — its extreme defines whether
you have an M3 (failure) or M4 (continuation via liquidity run) setup.

---

## Exness Temporary Mapping

Exness anchors their daily candle at **00:00 UTC** (not 5PM NY).
Their H4 candle boundaries: **00:00, 04:00, 08:00, 12:00, 16:00, 20:00 UTC**.

The 20:00 UTC H4 candle opens at 4PM NY — it belongs to the **previous** Exness daily.
It cannot be used as the "5PM candle" without borrowing across a day boundary.

**Exness mapping (summer, UTC-4):**

| Framework Name | Exness H4 UTC | NY Time |
|----------------|--------------|---------|
| "5PM candle" equivalent | 00:00 UTC | 8:00 PM NY prev day |
| "9PM candle" equivalent | 04:00 UTC | 12:00 AM NY midnight |
| "1AM candle" equivalent | 08:00 UTC | 4:00 AM NY |
| "5AM candle" equivalent | 12:00 UTC | 8:00 AM NY |
| "9AM candle" equivalent | 16:00 UTC | 12:00 PM NY |
| "1PM candle" equivalent | 20:00 UTC (next day!) | 4:00 PM NY |

The M3/M4/M5 logic is **identical** — the candle names just refer to different
clock times on Exness. The 9PM candle's high/low is still the reference level,
it just happens to be the 04:00 UTC candle on Exness.

**When migrating to Pepperstone:**
Update `H4_SESSION_CANDLES_UTC` in `config.py` from `[0, 4, 8, 12]`
to `[21, 1, 5, 9]` (summer) or `[22, 2, 6, 10]` (winter).
No other changes needed.
