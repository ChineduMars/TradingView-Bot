"""
signal_engine.py
----------------
Master Signal Engine — implements the full Trading Framework decision tree.

Entry models:
  M1 — Liquidity Run Entry       → FRACTAL (all alignments)
  M2 — Post Liquidity Run Entry  → FRACTAL (all alignments)
  M3 — Liquidity Run Failure     → SESSION-BASED: D1→H1 only
  M4 — 4H Trend Continuation     → SESSION-BASED: H4→M15 only
  M5 — 4H Consolidation Entry    → SESSION-BASED: H4→M15 only

Trade context (from PullbackClassifier):
  TREND_CONTINUATION  → TP 3.5R
  PULLBACK_MONTHLY    → TP 2.5R
  PULLBACK_WEEKLY     → TP 2.5R
  PULLBACK_DAILY      → TP 2.5R (must wait for 4H to confirm)
  CONSOLIDATION_TRADE → TP = prev day high/low (tp_r=0.0)
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd

from execution.bot.strategy.market_state import (
    MarketState, ChangeOfFlow, TimeframeState
)
from execution.bot.strategy.currency_strength_v2 import CurrencyStrengthEngineV2
from execution.bot.strategy.session import SessionEngine
from execution.bot.strategy.pullback_classifier import (
    PullbackClassifier, TradeContext, TP_RULES
)

logger = logging.getLogger(__name__)

TF_ORDER = ["MN1", "W1", "D1", "H4", "H1", "M15", "M5", "M1"]

TF_DELTAS = {
    "W1":  pd.Timedelta(weeks=1),
    "D1":  pd.Timedelta(days=1),
    "H4":  pd.Timedelta(hours=4),
    "H1":  pd.Timedelta(hours=1),
    "M15": pd.Timedelta(minutes=15),
    "M5":  pd.Timedelta(minutes=5),
    "M1":  pd.Timedelta(minutes=1),
}

SESSION_MODEL_ALIGNMENTS = {
    "M4": [("H4", "M15")],
    "M5": [("H4", "M15")],
    "M6": [("D1", "H1"), ("W1", "H4")],
    "M7": [("H4", "M15"), ("D1", "H1"), ("W1", "H4")],
}


# ── Signal output ─────────────────────────────────────────────────────────────

@dataclass
class TradeSignal:
    direction:     int   = 0
    entry_model:   str   = ""
    stop_loss:     float = 0.0
    reason:        str   = ""
    confidence:    float = 0.0
    bias_tf:       str   = ""
    entry_tf:      str   = ""
    trade_context: str   = "UNDEFINED"
    tp_r:          float = 3.0
    limit_price:   float = 0.0    # 0.0 = market order; >0 = limit order at this price
    is_limit:      bool  = False  # True = place limit order, not market


# ── Signal Engine ─────────────────────────────────────────────────────────────

class SignalEngine:

    def __init__(self):
        self._pullback_classifier = PullbackClassifier()

    def evaluate(
        self,
        symbol:              str,
        bias_tf:             str,
        entry_tf:            str,
        all_states:          Dict[str, TimeframeState],
        all_bars:            Dict[str, list],
        cs_engine:           CurrencyStrengthEngineV2,
        session:             SessionEngine,
        current_price:       float,
        current_time:        pd.Timestamp,
        called_from_bias_tf: bool = False,
        skip_models:         Optional[Set[str]] = None,
    ) -> TradeSignal:

        bias_state  = all_states.get(bias_tf,  TimeframeState())
        entry_state = all_states.get(entry_tf, TimeframeState())
        skip_models = skip_models or set()

        # ── STEP 1–3: HTF liquidity override (active liq-run check) ─────
        # Direction-independent — blocks if any HTF has an active liq-run
        override_tf = self._htf_liquidity_override(bias_tf, all_states)
        if override_tf:
            return TradeSignal(
                direction  = 0,
                reason     = f"HTF liquidity override ({override_tf})",
                bias_tf    = bias_tf,
                entry_tf   = entry_tf,
            )

        # ── STEP 4: Currency Strength ─────────────────────────────────────
        cs_signal = self._cs_signal(symbol, cs_engine, bias_tf)

        # ── STEP 5: HTF bias ──────────────────────────────────────────────
        htf_bias = self._htf_bias(bias_state)

        # ── STEP 6: Entry TF state ────────────────────────────────────────
        etf_state = entry_state.state

        # ── STEP 6b: Classify trade context ──────────────────────────────
        trade_context = self._pullback_classifier.classify(
            symbol, bias_tf, entry_tf, all_states, all_bars
        )

        # Daily pullback: must wait for 4H to confirm trend direction
        if trade_context == TradeContext.PULLBACK_DAILY:
            h4_state = all_states.get("H4")
            if h4_state is None or self._htf_bias(h4_state) == "neutral":
                return TradeSignal(
                    direction     = 0,
                    reason        = "Daily pullback: waiting for 4H to confirm trend",
                    bias_tf       = bias_tf,
                    entry_tf      = entry_tf,
                    trade_context = trade_context.value,
                )

        # ── 4H alignment requirement for 1H and 15M bias trades ─────────
        # 15M bias trade: 4H must be in same direction
        # 1H bias trade:  4H must be in same direction
        if bias_tf in ("M15", "H1") and htf_bias != "neutral":
            h4_state = all_states.get("H4")
            if h4_state is not None:
                h4_bias = self._htf_bias(h4_state)
                if h4_bias != "neutral" and h4_bias != htf_bias:
                    return TradeSignal(
                        direction     = 0,
                        reason        = (
                            f"{bias_tf} bias is {htf_bias} but 4H is {h4_bias} "
                            f"— must align before entry"
                        ),
                        bias_tf       = bias_tf,
                        entry_tf      = entry_tf,
                        trade_context = trade_context.value,
                    )

        # Block non-tradeable pullbacks and undefined context
        if trade_context == TradeContext.UNDEFINED:
            return TradeSignal(
                direction     = 0,
                reason        = "Non-tradeable pullback or undefined context — blocked",
                bias_tf       = bias_tf,
                entry_tf      = entry_tf,
                trade_context = trade_context.value,
            )

        # ── 78.6% HTF liquidity zone block (pullback trades only) ────────
        # When in a pullback context, the entry TF is moving TOWARD a HTF
        # liquidity level. If price is already within the 78.6% danger zone
        # of that HTF level, block the trade — we expect a reversal there.
        # Does NOT apply to trend continuation or consolidation trades.
        _PULLBACK_CONTEXTS = (
            TradeContext.PULLBACK_MONTHLY,
            TradeContext.PULLBACK_WEEKLY,
            TradeContext.PULLBACK_DAILY,
        )
        if trade_context in _PULLBACK_CONTEXTS and htf_bias != "neutral":
            # Direction of the entry TF trade (against the higher TF bias)
            # Bullish HTF pullback → entry TF selling downward
            # Bearish HTF pullback → entry TF buying upward
            pullback_direction = -1 if htf_bias == "bullish" else 1
            liq_zone_block = self._htf_liquidity_override(
                bias_tf, all_states,
                current_price, all_bars, pullback_direction
            )
            if liq_zone_block:
                if "M7" not in skip_models and (bias_tf, entry_tf) in SESSION_MODEL_ALIGNMENTS["M7"]:
                    m7 = self._model7(
                        htf_bias, bias_state, entry_state,
                        current_price, all_bars, bias_tf, entry_tf, cs_engine
                    )
                    if m7.direction != 0:
                        m7.bias_tf       = bias_tf
                        m7.entry_tf      = entry_tf
                        m7.trade_context = trade_context.value
                        m7.tp_r          = 2.0
                        return m7
                return TradeSignal(
                    direction     = 0,
                    reason        = (
                        f"Pullback blocked: price within 78.6% of "
                        f"{liq_zone_block} liquidity zone"
                    ),
                    bias_tf       = bias_tf,
                    entry_tf      = entry_tf,
                    trade_context = trade_context.value,
                )

        # Get TP R multiple
        tp_r = self._pullback_classifier.get_tp_r(trade_context, entry_state)

        logger.debug(
            f"[{symbol}|{bias_tf}→{entry_tf}] "
            f"HTF={htf_bias} | ETF={etf_state.value} | "
            f"CS={cs_signal} | Context={trade_context.value} | TP={tp_r}R"
        )

        # ── STEP 7: Entry model selection ─────────────────────────────────

        # M1: Liquidity Run Entry — Window 0 (live liq-run) only from evaluate()
        # Window 2 is triggered from stream_handler on entry TF bar closes
        m1 = self._model1(htf_bias, bias_state, entry_state, current_price,
                          all_bars, bias_tf, entry_tf)
        if m1.direction != 0:
            m1.bias_tf, m1.entry_tf = bias_tf, entry_tf
            m1.trade_context = trade_context.value
            m1.tp_r = tp_r
            return m1

        # M2: Post Liquidity Run Retracement — FRACTAL
        # Only fires when called from the bias TF bar close path (candle B just closed).
        # called_from_bias_tf is passed through from _evaluate_alignment.
        m2 = self._model2(htf_bias, bias_state, entry_state, current_price,
                          all_bars, bias_tf,
                          called_from_bias_tf=called_from_bias_tf)
        if m2.direction != 0:
            m2.bias_tf, m2.entry_tf = bias_tf, entry_tf
            m2.trade_context = trade_context.value
            m2.tp_r = tp_r
            return m2

        # M4: 4H Trend Continuation — H4→M15 only
        if "M4" not in skip_models and (bias_tf, entry_tf) in SESSION_MODEL_ALIGNMENTS["M4"]:
            m4 = self._model4(htf_bias, session, bias_state, entry_state,
                              current_price, all_bars, bias_tf, entry_tf)
            if m4.direction != 0:
                m4.bias_tf, m4.entry_tf = bias_tf, entry_tf
                m4.trade_context = trade_context.value
                m4.tp_r = tp_r
                return m4

        # M5: 4H Consolidation Entry — H4→M15 only
        if (bias_tf, entry_tf) in SESSION_MODEL_ALIGNMENTS["M5"]:
            m5 = self._model5(
                htf_bias, session, bias_state, entry_state, current_price,
                all_states, bias_tf, entry_tf, all_bars
            )
            if m5.direction != 0:
                m5.bias_tf, m5.entry_tf = bias_tf, entry_tf
                m5.trade_context = trade_context.value
                if trade_context == TradeContext.CONSOLIDATION_TRADE:
                    # TP = just above/below previous day's high/low
                    d1_bars = all_bars.get("D1", [])
                    if len(d1_bars) >= 2:
                        prev_day = d1_bars[-2]
                        buffer   = current_price * 0.0001
                        if m5.direction == 1:
                            m5.tp_r = 0.0  # signal to use price level
                            # Store TP price in stop_loss field temporarily — handled in trader
                            # Actually pass via a special tp_price field isn't available
                            # Use a large R that approximates the level
                            dist_to_prev_high = abs(float(prev_day["high"]) + buffer - current_price)
                            risk = abs(current_price - m5.stop_loss)
                            m5.tp_r = round(dist_to_prev_high / risk, 1) if risk > 0 else 1.5
                        else:
                            dist_to_prev_low = abs(current_price - (float(prev_day["low"]) - buffer))
                            risk = abs(m5.stop_loss - current_price)
                            m5.tp_r = round(dist_to_prev_low / risk, 1) if risk > 0 else 1.5
                    else:
                        m5.tp_r = 1.5  # fallback for consolidation
                else:
                    m5.tp_r = tp_r
                return m5

        # M6: Currency-Wide Momentum Entry — D1→H1 and W1→H4 (forex only)
        if (bias_tf, entry_tf) in SESSION_MODEL_ALIGNMENTS["M6"]:
            m6 = self._model6(
                htf_bias, bias_state, entry_state,
                current_price, all_bars, all_states,
                bias_tf, entry_tf, cs_engine
            )
            if m6.direction != 0:
                m6.bias_tf, m6.entry_tf = bias_tf, entry_tf
                m6.trade_context = trade_context.value
                m6.tp_r = tp_r
                return m6

        # M7: Retracement Entry (no liq-run required) — H4→M15, D1→H1, W1→H4
        if "M7" not in skip_models and (bias_tf, entry_tf) in SESSION_MODEL_ALIGNMENTS["M7"]:
            m7 = self._model7(
                htf_bias, bias_state, entry_state,
                current_price, all_bars, bias_tf, entry_tf, cs_engine
            )
            if m7.direction != 0:
                m7.bias_tf, m7.entry_tf = bias_tf, entry_tf
                m7.trade_context = trade_context.value
                m7.tp_r = 2.0   # M7 always uses 2R TP
                return m7

        return TradeSignal(
            direction     = 0,
            reason        = "No valid entry",
            bias_tf       = bias_tf,
            entry_tf      = entry_tf,
            trade_context = trade_context.value,
        )

    def _find_swing_stop(
        self,
        all_bars:  dict,
        entry_tf:  str,
        direction: int,
        fallback:  float,
        lookback:  int = 20,
    ) -> float:
        """
        Find the actual swing stop on the entry TF.

        Swing low (BUY stop): the last candle whose low is lower than
          both its left neighbor and right neighbor — a genuine valley.
          This is the lowest point before the turn/consolidation breakout.

        Swing high (SELL stop): the last candle whose high is higher than
          both neighbors — a genuine peak before the turn.

        Falls back to simple lowest/highest if no swing point found,
        then to `fallback` if no bars available.
        """
        bars = all_bars.get(entry_tf, [])
        if len(bars) < 3:
            return fallback

        recent = bars[-min(lookback, len(bars)):]

        if direction == 1:
            # BUY stop: find the most recent swing LOW
            # Scan from right to left (most recent first)
            for i in range(len(recent) - 2, 0, -1):
                curr_low  = float(recent[i]["low"])
                left_low  = float(recent[i-1]["low"])
                right_low = float(recent[i+1]["low"])
                if curr_low < left_low and curr_low < right_low:
                    # Found a swing low — this is our stop
                    return curr_low
            # No swing found — use lowest low of recent bars
            lowest = min(float(b["low"]) for b in recent)
            return lowest if lowest < fallback else fallback

        else:
            # SELL stop: find the most recent swing HIGH
            for i in range(len(recent) - 2, 0, -1):
                curr_high  = float(recent[i]["high"])
                left_high  = float(recent[i-1]["high"])
                right_high = float(recent[i+1]["high"])
                if curr_high > left_high and curr_high > right_high:
                    return curr_high
            highest = max(float(b["high"]) for b in recent)
            return highest if highest > fallback else fallback

    def _htf_liquidity_override(
        self,
        current_bias_tf: str,
        all_states:      Dict[str, TimeframeState],
        current_price:   float = 0.0,
        all_bars:        Dict[str, list] = None,
        signal_direction: int = 0,
    ) -> Optional[str]:
        """
        Returns the overriding TF name if any higher TF is blocking the trade.

        Two blocking conditions:
        1. Active liq-run on a higher TF (original rule)
        2. Price is within the 78.6% danger zone approaching a higher TF's
           liquidity level — too close to a HTF level to trade in that direction
        """
        try:
            idx = TF_ORDER.index(current_bias_tf)
        except ValueError:
            return None

        for tf in TF_ORDER[:idx]:
            state = all_states.get(tf)
            if state is None:
                continue

            # ── Condition 1: Active liq-run on this higher TF ─────────────
            if state.liquidity_run:
                return tf

            # ── Condition 2: Price within 78.6% of HTF liquidity level ───
            # Only check if we have price + bars and a trade direction
            if (current_price > 0 and all_bars is not None
                    and signal_direction != 0):
                bars = all_bars.get(tf, [])
                if len(bars) < 2:
                    continue

                prev_bar  = bars[-2]
                htf_high  = float(prev_bar["high"])
                htf_low   = float(prev_bar["low"])
                htf_range = htf_high - htf_low

                if htf_range <= 0:
                    continue

                # 78.6% level approaching the bullish liquidity (low side)
                # = 78.6% of the way DOWN from high toward low
                # Block SELL trades when price is at or below this level
                level_786_from_high = htf_high - htf_range * 0.786

                # 78.6% level approaching the bearish liquidity (high side)
                # = 78.6% of the way UP from low toward high
                # Block BUY trades when price is at or above this level
                level_786_from_low  = htf_low + htf_range * 0.786

                # Selling into HTF bullish liquidity zone (approaching daily low)
                if signal_direction == -1 and current_price <= level_786_from_high:
                    logger.debug(
                        f"HTF liq zone block: SELL blocked — price={current_price:.5f} "
                        f"within 78.6% of {tf} liq low={htf_low:.5f} "
                        f"(zone={level_786_from_high:.5f})"
                    )
                    return tf

                # Buying into HTF bearish liquidity zone (approaching daily high)
                if signal_direction == 1 and current_price >= level_786_from_low:
                    logger.debug(
                        f"HTF liq zone block: BUY blocked — price={current_price:.5f} "
                        f"within 78.6% of {tf} liq high={htf_high:.5f} "
                        f"(zone={level_786_from_low:.5f})"
                    )
                    return tf

        return None

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _cs_signal(
        self,
        symbol:    str,
        cs_engine: CurrencyStrengthEngineV2,
        bias_tf:   str = "D1",
    ) -> int:
        """
        Get CS V2 directional signal for a symbol.
        Uses the price-action based snapshot for the given bias_tf.
        """
        sym = symbol.upper()
        if len(sym) >= 6:
            base  = sym[:3]
            quote = sym[3:6]
            return cs_engine.get_pair_signal(base, quote, bias_tf)
        # Single-currency assets vs USD (e.g. USOIL, US500)
        base = sym[:-3] if sym.endswith("USD") else sym
        return cs_engine.get_pair_signal(base, "USD", bias_tf)

    def _htf_bias(self, bias_state: TimeframeState) -> str:
        s = bias_state.state
        if s in (MarketState.TREND_BUY, MarketState.CONSOLIDATION_INCLINED_BUY):
            return "bullish"
        if s in (MarketState.TREND_SELL, MarketState.CONSOLIDATION_INCLINED_SELL):
            return "bearish"
        return "neutral"

    def evaluate_m3(
        self,
        symbol:        str,
        bias_tf:       str,
        all_states:    Dict[str, TimeframeState],
        all_bars:      Dict[str, list],
        cs_engine,
        session:       SessionEngine,
        current_price: float,
    ) -> TradeSignal:
        """
        Evaluate M3 (Liquidity Run Failure) on a bias TF bar close.

        Called directly from stream_handler when a new bias TF bar closes
        (i.e. C3 just closed). No entry TF involved — entry is a market order
        at C3's close price.

        Applies to all alignments that have session candles:
          H4→M15 : C3 = 08:00 UTC H4 bar
          D1→H1  : C3 = yesterday's D1 bar (3rd consecutive directional day)
          W1→H4  : C3 = 3rd consecutive weekly candle
          MN1→D1 : C3 = 3rd consecutive monthly candle
        """
        bias_state = all_states.get(bias_tf, TimeframeState())
        htf_bias   = self._htf_bias(bias_state)

        # HTF bias must be strictly bullish or bearish — no neutral
        if htf_bias == "neutral":
            return TradeSignal(direction=0, reason="M3: HTF bias neutral",
                               bias_tf=bias_tf)

        # Trade context for TP — use bias TF state only
        # No entry TF state needed since M3 is a direct bias TF entry
        from execution.bot.strategy.pullback_classifier import TradeContext
        trade_context = self._pullback_classifier.classify(
            symbol, bias_tf, bias_tf, all_states, all_bars
        )
        # Force TREND_CONTINUATION context for M3 — it's a trend continuation trade
        # (C1+C2 trending, C3 failed reversal = trend resumes)
        tp_r = self._pullback_classifier.get_tp_r(trade_context, bias_state)

        signal = self._model3(htf_bias, session, current_price)

        if signal.direction != 0:
            signal.bias_tf       = bias_tf
            signal.entry_tf      = bias_tf   # entry is on bias TF itself
            signal.trade_context = trade_context.value
            signal.tp_r          = tp_r

        return signal

    def evaluate_m4_restart_recovery(
        self,
        symbol:        str,
        bias_tf:       str,
        entry_tf:      str,
        all_states:    Dict[str, TimeframeState],
        all_bars:      Dict[str, list],
        cs_engine,
        session:       SessionEngine,
        current_price: float,
        current_time:  pd.Timestamp,
    ) -> TradeSignal:
        """
        Evaluate M4 after startup discovers that C3 already ran C2 liquidity.

        This is separate from normal M4 discovery. The setup is armed by
        StreamHandler only if the M15 turn was not already missed.
        """
        if bias_tf != "H4" or entry_tf != "M15":
            return TradeSignal(direction=0, reason="M4 recovery: not H4→M15",
                               bias_tf=bias_tf, entry_tf=entry_tf)

        bias_state  = all_states.get(bias_tf,  TimeframeState())
        entry_state = all_states.get(entry_tf, TimeframeState())

        override_tf = self._htf_liquidity_override(bias_tf, all_states)
        if override_tf:
            return TradeSignal(
                direction = 0,
                reason    = f"M4 recovery blocked: HTF liq override ({override_tf})",
                bias_tf   = bias_tf,
                entry_tf  = entry_tf,
            )

        htf_bias = self._htf_bias(bias_state)
        if htf_bias == "neutral":
            return TradeSignal(direction=0, reason="M4 recovery: HTF bias neutral",
                               bias_tf=bias_tf, entry_tf=entry_tf)

        trade_context = self._pullback_classifier.classify(
            symbol, bias_tf, entry_tf, all_states, all_bars
        )
        tp_r = self._pullback_classifier.get_tp_r(trade_context, entry_state)

        m4 = self._model4(
            htf_bias      = htf_bias,
            session       = session,
            bias_state    = bias_state,
            entry_state   = entry_state,
            current_price = current_price,
            all_bars      = all_bars,
            bias_tf       = bias_tf,
            entry_tf      = entry_tf,
        )

        if m4.direction != 0:
            m4.bias_tf       = bias_tf
            m4.entry_tf      = entry_tf
            m4.trade_context = trade_context.value
            m4.tp_r          = tp_r
            m4.reason        = f"M4 restart recovery: {m4.reason}"

        return m4

    def evaluate_m7_restart_recovery(
        self,
        symbol:        str,
        bias_tf:       str,
        entry_tf:      str,
        all_states:    Dict[str, TimeframeState],
        all_bars:      Dict[str, list],
        cs_engine,
        session:       SessionEngine,
        current_price: float,
        current_time:  pd.Timestamp,
    ) -> TradeSignal:
        """
        Evaluate M7 after startup discovers that the live bias candle already
        reached the 61.8% retracement level.
        """
        if (bias_tf, entry_tf) not in SESSION_MODEL_ALIGNMENTS["M7"]:
            return TradeSignal(direction=0, reason="M7 recovery: invalid alignment",
                               bias_tf=bias_tf, entry_tf=entry_tf)

        bias_state  = all_states.get(bias_tf,  TimeframeState())
        entry_state = all_states.get(entry_tf, TimeframeState())

        override_tf = self._htf_liquidity_override(bias_tf, all_states)
        if override_tf:
            return TradeSignal(
                direction = 0,
                reason    = f"M7 recovery blocked: HTF liq override ({override_tf})",
                bias_tf   = bias_tf,
                entry_tf  = entry_tf,
            )

        htf_bias = self._htf_bias(bias_state)
        if htf_bias == "neutral":
            return TradeSignal(direction=0, reason="M7 recovery: HTF bias neutral",
                               bias_tf=bias_tf, entry_tf=entry_tf)

        trade_context = self._pullback_classifier.classify(
            symbol, bias_tf, entry_tf, all_states, all_bars
        )
        if trade_context == TradeContext.UNDEFINED:
            return TradeSignal(
                direction     = 0,
                reason        = "M7 recovery: undefined context",
                bias_tf       = bias_tf,
                entry_tf      = entry_tf,
                trade_context = trade_context.value,
            )

        m7 = self._model7(
            htf_bias      = htf_bias,
            bias_state    = bias_state,
            entry_state   = entry_state,
            current_price = current_price,
            all_bars      = all_bars,
            bias_tf       = bias_tf,
            entry_tf      = entry_tf,
            cs_engine     = cs_engine,
        )

        if m7.direction != 0:
            m7.bias_tf       = bias_tf
            m7.entry_tf      = entry_tf
            m7.trade_context = trade_context.value
            m7.tp_r          = 2.0
            m7.reason        = f"M7 restart recovery: {m7.reason}"

        return m7

    def evaluate_m5_window2(
        self,
        symbol:        str,
        bias_tf:       str,
        entry_tf:      str,
        all_states:    Dict[str, TimeframeState],
        all_bars:      Dict[str, list],
        cs_engine,
        session:       SessionEngine,
        current_price: float,
        current_time:  pd.Timestamp,
    ) -> TradeSignal:
        """
        Evaluate M5 Window 2 on an entry TF bar close.
        M5 is H4→M15 ONLY — returns no signal for any other alignment.
        """
        # Hard alignment guard — M5 is exclusively H4→M15
        if bias_tf != "H4" or entry_tf != "M15":
            return TradeSignal(direction=0, reason="M5 W2: not H4→M15 alignment",
                               bias_tf=bias_tf, entry_tf=entry_tf)
        bias_state  = all_states.get(bias_tf,  TimeframeState())
        entry_state = all_states.get(entry_tf, TimeframeState())

        # HTF override
        override_tf = self._htf_liquidity_override(bias_tf, all_states)
        if override_tf:
            return TradeSignal(
                direction=0,
                reason=f"M5 W2 blocked: HTF liq override ({override_tf})",
                bias_tf=bias_tf, entry_tf=entry_tf,
            )

        htf_bias = self._htf_bias(bias_state)
        if htf_bias == "neutral":
            return TradeSignal(direction=0, reason="M5 W2: HTF bias neutral",
                               bias_tf=bias_tf, entry_tf=entry_tf)

        trade_context = self._pullback_classifier.classify(
            symbol, bias_tf, entry_tf, all_states, all_bars
        )
        tp_r = self._pullback_classifier.get_tp_r(trade_context, entry_state)

        m5 = self._model5(
            htf_bias       = htf_bias,
            session        = session,
            bias_state     = bias_state,
            entry_state    = entry_state,
            current_price  = current_price,
            all_states     = all_states,
            bias_tf        = bias_tf,
            entry_tf       = entry_tf,
            all_bars       = all_bars,
            window2_active = True,
        )

        if m5.direction != 0:
            m5.bias_tf       = bias_tf
            m5.entry_tf      = entry_tf
            m5.trade_context = trade_context.value
            m5.tp_r          = tp_r

        return m5

    def evaluate_m1_window2(
        self,
        symbol:        str,
        bias_tf:       str,
        entry_tf:      str,
        all_states:    Dict[str, TimeframeState],
        all_bars:      Dict[str, list],
        cs_engine,
        session,
        current_price: float,
        current_time:  pd.Timestamp,
    ) -> TradeSignal:
        """
        Evaluate M1 Window 2 on an entry TF bar close.

        Called by stream_handler when _m1_window2_active[(symbol, bias_tf)]
        is True and a new entry TF bar closes.

        Candle C on the bias TF is still live — this fires on every entry TF
        bar close during candle C's lifespan. Runs the same HTF checks and
        bias evaluation as the normal evaluate() path, but forces window2_active.
        """
        bias_state  = all_states.get(bias_tf,  TimeframeState())
        entry_state = all_states.get(entry_tf, TimeframeState())

        # HTF liquidity override still applies
        override_tf = self._htf_liquidity_override(bias_tf, all_states)
        if override_tf:
            return TradeSignal(
                direction = 0,
                reason    = f"M1 W2 blocked: HTF liq override ({override_tf})",
                bias_tf   = bias_tf,
                entry_tf  = entry_tf,
            )

        htf_bias = self._htf_bias(bias_state)
        if htf_bias == "neutral":
            return TradeSignal(direction=0, reason="M1 W2: HTF bias neutral",
                               bias_tf=bias_tf, entry_tf=entry_tf)

        # Trade context for TP
        trade_context = self._pullback_classifier.classify(
            symbol, bias_tf, entry_tf, all_states, all_bars
        )
        tp_r = self._pullback_classifier.get_tp_r(trade_context, entry_state)

        m1 = self._model1(
            htf_bias       = htf_bias,
            bias_state     = bias_state,
            entry_state    = entry_state,
            current_price  = current_price,
            all_bars       = all_bars,
            bias_tf        = bias_tf,
            entry_tf       = entry_tf,
            window2_active = True,
        )

        if m1.direction != 0:
            m1.bias_tf       = bias_tf
            m1.entry_tf      = entry_tf
            m1.trade_context = trade_context.value
            m1.tp_r          = tp_r

        return m1

    # ── Entry Model 1: Liquidity Run Entry (FRACTAL) ──────────────────────────

    def evaluate_m1_restart_recovery(
        self,
        symbol:        str,
        bias_tf:       str,
        entry_tf:      str,
        all_states:    Dict[str, TimeframeState],
        all_bars:      Dict[str, list],
        cs_engine,
        session,
        current_price: float,
        current_time:  pd.Timestamp,
    ) -> TradeSignal:
        """
        Evaluate M1 after startup discovers that the current live bias candle
        already swept liquidity before the restart.

        This is separate from Window 0 and Window 2. It reuses the same M1
        entry triggers, but the active flag is managed by
        StreamHandler._m1_restart_recovery_active.
        """
        bias_state  = all_states.get(bias_tf,  TimeframeState())
        entry_state = all_states.get(entry_tf, TimeframeState())

        override_tf = self._htf_liquidity_override(bias_tf, all_states)
        if override_tf:
            return TradeSignal(
                direction = 0,
                reason    = f"M1 restart recovery blocked: HTF liq override ({override_tf})",
                bias_tf   = bias_tf,
                entry_tf  = entry_tf,
            )

        htf_bias = self._htf_bias(bias_state)
        if htf_bias == "neutral":
            return TradeSignal(direction=0, reason="M1 restart recovery: HTF bias neutral",
                               bias_tf=bias_tf, entry_tf=entry_tf)

        trade_context = self._pullback_classifier.classify(
            symbol, bias_tf, entry_tf, all_states, all_bars
        )
        tp_r = self._pullback_classifier.get_tp_r(trade_context, entry_state)

        m1 = self._model1(
            htf_bias       = htf_bias,
            bias_state     = bias_state,
            entry_state    = entry_state,
            current_price  = current_price,
            all_bars       = all_bars,
            bias_tf        = bias_tf,
            entry_tf       = entry_tf,
            window2_active = True,
        )

        if m1.direction != 0:
            m1.bias_tf       = bias_tf
            m1.entry_tf      = entry_tf
            m1.trade_context = trade_context.value
            m1.tp_r          = tp_r
            m1.reason        = f"M1 restart recovery: {m1.reason}"

        return m1

    def _model1(
        self,
        htf_bias:      str,
        bias_state:    TimeframeState,
        entry_state:   TimeframeState,
        current_price: float,
        all_bars:      dict,
        bias_tf:       str,
        entry_tf:      str = "",
        window2_active: bool = False,
    ) -> TradeSignal:
        """
        Two triggers — valid in Window 0 and Window 2:

        Window 0: bias TF candle is LIVE and currently sweeping liquidity
                  (bias_state.live_liq_run == True)
        Window 2: candle B closed with a confirmed liq-run, candle C is now
                  LIVE on the bias TF. Fired on every entry TF bar close while
                  candle C is forming. window2_active flag is set/cleared by
                  stream_handler.
        Window 1: REMOVED — redundant.

        Trigger A: Entry TF consolidates → closes beyond consolidation boundary
                   Stop: actual swing high/low on entry TF
        Trigger B: Entry TF shows confirmed CoF in bias direction
                   Stop: actual swing high/low on entry TF,
                         fallback = bias TF liq-run candle extreme
        """
        liq_run_active = False

        # Window 0: LIVE intra-bar liq-run on bias TF
        if bias_state.live_liq_run:
            if htf_bias == "bullish" and bias_state.live_liq_run_direction == 1:
                liq_run_active = True
            elif htf_bias == "bearish" and bias_state.live_liq_run_direction == -1:
                liq_run_active = True

        # Window 2: candle B closed with liq-run, candle C is live
        # Flag is managed by stream_handler — checked on entry TF bar closes
        if not liq_run_active and window2_active:
            liq_run_active = True

        if not liq_run_active:
            return TradeSignal()

        # ── Trigger A: Consolidation breakout on entry TF ─────────────────
        # Stop = actual swing low/high on entry TF — lowest low of recent bars
        # before the breakout (not just consol_low from state engine).
        if htf_bias == "bearish":
            if entry_state.state in (
                MarketState.CONSOLIDATION,
                MarketState.CONSOLIDATION_INCLINED_SELL,
            ):
                if (entry_state.consol_low is not None
                        and current_price < entry_state.consol_low):
                    # Find actual swing HIGH on entry TF (highest high of recent bars)
                    stop = self._find_swing_stop(
                        all_bars, entry_tf, direction=-1,
                        fallback=entry_state.consol_high or (current_price * 1.001)
                    )
                    return TradeSignal(
                        direction   = -1,
                        entry_model = "M1",
                        stop_loss   = stop,
                        reason      = (
                            f"M1-A: Bias bearish | liq-run on bias TF | "
                            f"broke below consol low={entry_state.consol_low:.5f} | "
                            f"stop=swing_high={stop:.5f}"
                        ),
                        confidence  = 0.80,
                    )

        if htf_bias == "bullish":
            if entry_state.state in (
                MarketState.CONSOLIDATION,
                MarketState.CONSOLIDATION_INCLINED_BUY,
            ):
                if (entry_state.consol_high is not None
                        and current_price > entry_state.consol_high):
                    # Find actual swing LOW on entry TF (lowest low of recent bars)
                    stop = self._find_swing_stop(
                        all_bars, entry_tf, direction=1,
                        fallback=entry_state.consol_low or (current_price * 0.999)
                    )
                    return TradeSignal(
                        direction   = 1,
                        entry_model = "M1",
                        stop_loss   = stop,
                        reason      = (
                            f"M1-A: Bias bullish | liq-run on bias TF | "
                            f"broke above consol high={entry_state.consol_high:.5f} | "
                            f"stop=swing_low={stop:.5f}"
                        ),
                        confidence  = 0.80,
                    )

        # ── Trigger B: Confirmed CoF on entry TF (no consolidation) ──────
        # Stop = actual swing high/low on entry TF — found by scanning recent
        # bars for the genuine peak/valley (could be CoF candle or candle before it)
        if (htf_bias == "bearish"
                and entry_state.change_of_flow == ChangeOfFlow.BEARISH
                and entry_state.cof_confirmed):
            stop = self._find_swing_stop(
                all_bars, entry_tf, direction=-1,
                fallback=bias_state.liq_run_candle_high or (current_price * 1.001)
            )
            return TradeSignal(
                direction   = -1,
                entry_model = "M1",
                stop_loss   = stop,
                reason      = (
                    f"M1-B: Bias bearish | liq-run on bias TF | "
                    f"CoF BEARISH confirmed | stop=swing_high={stop:.5f}"
                ),
                confidence  = 0.80,
            )

        if (htf_bias == "bullish"
                and entry_state.change_of_flow == ChangeOfFlow.BULLISH
                and entry_state.cof_confirmed):
            stop = self._find_swing_stop(
                all_bars, entry_tf, direction=1,
                fallback=bias_state.liq_run_candle_low or (current_price * 0.999)
            )
            return TradeSignal(
                direction   = 1,
                entry_model = "M1",
                stop_loss   = stop,
                reason      = (
                    f"M1-B: Bias bullish | liq-run on bias TF | "
                    f"CoF BULLISH confirmed | stop=swing_low={stop:.5f}"
                ),
                confidence  = 0.80,
            )

        return TradeSignal()

    # ── Entry Model 2: Post Liquidity Run Retracement (FRACTAL) ──────────────

    def _model2(
        self,
        htf_bias:           str,
        bias_state:         TimeframeState,
        entry_state:        TimeframeState,
        current_price:      float,
        all_bars:           dict,
        bias_tf:            str,
        called_from_bias_tf: bool = False,
    ) -> TradeSignal:
        """
        FRACTAL — applies at every alignment.

        IMPORTANT: M2 must ONLY be evaluated when candle B just closed on the
        bias TF. Pass called_from_bias_tf=True only from the bias TF on_new_bar
        path. All other call sites return immediately with no signal.

        Candle A, B, C on the BIAS timeframe:
          Candle A: previous bar before the liq-run
          Candle B: liq-run candle — just closed (bias_bars[-1])
          Candle C: now live (not yet in bias_bars)

        M2-B: candle B's close is already at/past 61.8% → market order immediately
        M2-A: candle B's close is away from 61.8% → limit order at 61.8%
              limit order lives during candle C's life
              cancelled when candle C closes (next bias TF bar opens)

        Stop: candle B's low (BUY) or candle B's high (SELL)
        """
        # Guard: only fire from bias TF bar close path
        if not called_from_bias_tf:
            return TradeSignal()
        bias_bars = all_bars.get(bias_tf, [])
        if len(bias_bars) < 2:
            return TradeSignal()

        # Candle B = the bar that just closed (bias_bars[-1])
        # Candle A = the bar before that (bias_bars[-2])
        candle_b = bias_bars[-1]
        candle_a = bias_bars[-2]

        b_high  = float(candle_b["high"])
        b_low   = float(candle_b["low"])
        b_close = float(candle_b["close"])
        a_high  = float(candle_a["high"])
        a_low   = float(candle_a["low"])

        liq_high = bias_state.liq_run_candle_high
        liq_low  = bias_state.liq_run_candle_low

        if not liq_high or not liq_low:
            return TradeSignal()

        # ── Verify candle B was a genuine liq-run ─────────────────────────
        if htf_bias == "bullish":
            b_is_liq_run = (b_low < a_low) and (b_close > a_low)
        else:
            b_is_liq_run = (b_high > a_high) and (b_close < a_high)

        if not b_is_liq_run:
            return TradeSignal()

        # ── 61.8% level from candle B's full range ────────────────────────
        liq_rng = liq_high - liq_low
        if liq_rng <= 0:
            return TradeSignal()

        if htf_bias == "bullish":
            # Bullish liq-run: B wicked DOWN, closed back UP
            # 61.8% = 61.8% of the way DOWN from B's high
            level_618 = liq_high - liq_rng * 0.618

            if b_close <= level_618:
                # M2-B: candle B closed at/below 61.8% — already at the level
                # Enter market BUY immediately (candle B just closed)
                return TradeSignal(
                    direction   = 1,
                    entry_model = "M2",
                    stop_loss   = liq_low,
                    limit_price = 0.0,
                    is_limit    = False,
                    reason      = (
                        f"M2-B: BUY market — candle B closed at/below 61.8% "
                        f"({b_close:.5f} <= {level_618:.5f}) | stop={liq_low:.5f}"
                    ),
                    confidence  = 0.80,
                )
            else:
                # M2-A: candle B closed above 61.8%
                # Place limit BUY at 61.8% — candle C is now live
                return TradeSignal(
                    direction   = 1,
                    entry_model = "M2",
                    stop_loss   = liq_low,
                    limit_price = level_618,
                    is_limit    = True,
                    reason      = (
                        f"M2-A: LIMIT BUY at 61.8% ({level_618:.5f}) | "
                        f"stop={liq_low:.5f} | expires when candle C closes"
                    ),
                    confidence  = 0.80,
                )

        if htf_bias == "bearish":
            # Bearish liq-run: B wicked UP, closed back DOWN
            # 61.8% = 61.8% of the way UP from B's low
            level_618 = liq_low + liq_rng * 0.618

            if b_close >= level_618:
                # M2-B: candle B closed at/above 61.8% — already at the level
                # Enter market SELL immediately
                return TradeSignal(
                    direction   = -1,
                    entry_model = "M2",
                    stop_loss   = liq_high,
                    limit_price = 0.0,
                    is_limit    = False,
                    reason      = (
                        f"M2-B: SELL market — candle B closed at/above 61.8% "
                        f"({b_close:.5f} >= {level_618:.5f}) | stop={liq_high:.5f}"
                    ),
                    confidence  = 0.80,
                )
            else:
                # M2-A: candle B closed below 61.8%
                # Place limit SELL at 61.8% — candle C is now live
                return TradeSignal(
                    direction   = -1,
                    entry_model = "M2",
                    stop_loss   = liq_high,
                    limit_price = level_618,
                    is_limit    = True,
                    reason      = (
                        f"M2-A: LIMIT SELL at 61.8% ({level_618:.5f}) | "
                        f"stop={liq_high:.5f} | expires when candle C closes"
                    ),
                    confidence  = 0.80,
                )

        return TradeSignal()

    # ── Entry Model 3: Liquidity Run Failure (D1→H1 only) ────────────────────

    def _model3(
        self, htf_bias: str, session: SessionEngine, current_price: float
    ) -> TradeSignal:
        """
        Liquidity Run Failure — fires on any alignment that has session candles.

        Entry: market order immediately at C3 close (the failed reversal candle).
        No entry TF involved — the bias TF C3 close IS the entry.

        Conditions:
          Bearish: HTF bias == "bearish" AND session liq-run failure (bearish pattern)
          Bullish: HTF bias == "bullish" AND session liq-run failure (bullish pattern)

        C3 validation (built into check_liq_run_failure):
          Bearish: C3.high < C2.high AND C3.close > C2.low
          Bullish: C3.low > C2.low AND C3.close < C2.high

        Stop:
          Bearish: C2.high (the level C3 failed to reach)
          Bullish: C2.low
        """
        if not session.check_liq_run_failure():
            return TradeSignal()

        stop = session.get_liq_run_failure_stop()
        if stop is None:
            return TradeSignal()

        c1 = session.get_candle(1)
        c2 = session.get_candle(2)
        c3 = session.get_candle(3)
        if not all([c1, c2, c3]):
            return TradeSignal()

        # Bearish: HTF bias must be strictly bearish
        if c1.is_bearish and c2.is_bearish and c3.is_bullish:
            if htf_bias == "bearish":
                return TradeSignal(
                    direction   = -1,
                    entry_model = "M3",
                    stop_loss   = stop,   # C2.high
                    reason      = (
                        f"M3: Bearish liq-run failure SELL | "
                        f"C3.high={c3.high:.5f} < C2.high={c2.high:.5f} | "
                        f"C3.close={c3.close:.5f} > C2.low={c2.low:.5f} | "
                        f"stop=C2.high={stop:.5f}"
                    ),
                    confidence  = 0.80,
                )

        # Bullish: HTF bias must be strictly bullish
        if c1.is_bullish and c2.is_bullish and c3.is_bearish:
            if htf_bias == "bullish":
                return TradeSignal(
                    direction   = 1,
                    entry_model = "M3",
                    stop_loss   = stop,   # C2.low
                    reason      = (
                        f"M3: Bullish liq-run failure BUY | "
                        f"C3.low={c3.low:.5f} > C2.low={c2.low:.5f} | "
                        f"C3.close={c3.close:.5f} < C2.high={c2.high:.5f} | "
                        f"stop=C2.low={stop:.5f}"
                    ),
                    confidence  = 0.80,
                )

        return TradeSignal()

    # ── Entry Model 4: 4H Trend Continuation (H4→M15 only) ──────────────────

    def _model4(
        self,
        htf_bias:      str,
        session:       SessionEngine,
        bias_state:    TimeframeState,
        entry_state:   TimeframeState,
        current_price: float,
        all_bars:      dict,
        bias_tf:       str,
        entry_tf:      str = "",
    ) -> TradeSignal:
        """
        SESSION-BASED — H4→M15 only.

        Setup:
          Daily bias bullish/bearish
          Candle 1 (5PM/6PM/8PM) + Candle 2 (9PM/10PM/12AM) both in bias direction
          Candle 3 (1AM/2AM/4AM) runs Candle 2's liquidity and closes back

        Entry window (two bars — same pattern as M1/M2):
          Window 1: Candle 3 is the CURRENT H4 bar AND ran candle 2's liquidity
          Window 2: Candle 3 was the PREVIOUS H4 bar (liq_run_candle matches prev bar)
                    → entry valid during Candle 4 (5AM/6AM/8AM) if not yet triggered

        Entry triggers on 15M entry TF:
          A: Consolidation forms then closes beyond boundary in bias direction
          B: CoF confirmed in bias direction

        Stop: liq-run candle's low (BUY) or high (SELL) — the 1AM candle extreme
        """
        c1 = session.get_candle(1)
        c2 = session.get_candle(2)
        if not all([c1, c2]):
            return TradeSignal()

        # ── Determine active window ───────────────────────────────────────
        liq_run_active = False

        # Window 0: LIVE — C3 is currently sweeping C2's liquidity (intra-bar)
        if bias_state.live_liq_run:
            if htf_bias == "bullish" and bias_state.live_liq_run_direction == 1:
                liq_run_active = True
            elif htf_bias == "bearish" and bias_state.live_liq_run_direction == -1:
                liq_run_active = True

        # Window 2: C3 closed with confirmed liq-run, C4 is now live.
        # bias_bars[-1] = C3 (last closed H4 bar = the liq-run candle)
        # bias_bars[-2] = C2 (bar before C3)
        # Expires naturally when C4 closes (bias_bars[-1] shifts to C4).
        if not liq_run_active:
            bias_bars = all_bars.get(bias_tf, [])
            if len(bias_bars) >= 2:
                candle_c3 = bias_bars[-1]   # C3 — last closed bias bar
                candle_c2 = bias_bars[-2]   # C2 — bar before C3

                liq_high     = bias_state.liq_run_candle_high
                liq_low      = bias_state.liq_run_candle_low
                liq_bar_time = bias_state.liq_run_bar_time

                if liq_high and liq_low and liq_bar_time is not None:
                    c3_ts    = candle_c3.get("timestamp")
                    ts_match = False
                    if c3_ts is not None:
                        try:
                            import pandas as _pd
                            ts_match = abs(_pd.Timestamp(c3_ts).value
                                           - _pd.Timestamp(liq_bar_time).value) < 60_000_000_000
                        except Exception:
                            pass
                    if ts_match:
                        # Confirm C3 actually ran C2's liquidity and closed back
                        if htf_bias == "bullish":
                            c3_ran = (float(candle_c3["low"])   < float(candle_c2["low"])
                                      and float(candle_c3["close"]) > float(candle_c2["low"]))
                        else:
                            c3_ran = (float(candle_c3["high"])  > float(candle_c2["high"])
                                      and float(candle_c3["close"]) < float(candle_c2["high"]))
                        if c3_ran:
                            liq_run_active = True

        if not liq_run_active:
            return TradeSignal()

        # Also require c1 and c2 to be in bias direction
        if htf_bias == "bullish" and not (c1.is_bullish and c2.is_bullish):
            return TradeSignal()
        if htf_bias == "bearish" and not (c1.is_bearish and c2.is_bearish):
            return TradeSignal()

        # Stop = liq-run candle extreme (c3 or previous bar) — used for CoF trigger
        stop_buy  = bias_state.liq_run_candle_low
        stop_sell = bias_state.liq_run_candle_high

        # ── Bullish triggers ──────────────────────────────────────────────
        if htf_bias == "bullish":
            # Trigger A: 15M consolidation breakout above consolidation high
            # Stop = swing LOW on entry TF (actual lowest low before the turn)
            if (entry_state.state in (
                    MarketState.CONSOLIDATION,
                    MarketState.CONSOLIDATION_INCLINED_BUY)
                    and entry_state.consol_high is not None
                    and current_price > entry_state.consol_high):
                stop = self._find_swing_stop(
                    all_bars, entry_tf, direction=1,
                    fallback=entry_state.consol_low or (current_price * 0.999)
                )
                return TradeSignal(
                    direction   = 1,
                    entry_model = "M4",
                    stop_loss   = stop,
                    reason      = (
                        f"M4: 4H trend continuation BUY | 1AM ran 9PM liq | "
                        f"15M broke above consol={entry_state.consol_high:.5f} | "
                        f"stop=swing_low={stop:.5f}"
                    ),
                    confidence  = 0.80,
                )
            # Trigger B: 15M CoF bullish confirmed
            # Stop = liq-run candle LOW on bias TF (the swept extreme)
            if (entry_state.change_of_flow == ChangeOfFlow.BULLISH
                    and entry_state.cof_confirmed):
                stop = stop_buy
                if stop is None or stop >= current_price:
                    stop = current_price * 0.999
                return TradeSignal(
                    direction   = 1,
                    entry_model = "M4",
                    stop_loss   = stop,
                    reason      = "M4: 4H trend continuation BUY | 1AM ran 9PM liq | CoF bullish confirmed",
                    confidence  = 0.80,
                )

        # ── Bearish triggers ──────────────────────────────────────────────
        if htf_bias == "bearish":
            # Trigger A: 15M consolidation breakout below consolidation low
            # Stop = swing HIGH on entry TF (actual highest high before the turn)
            if (entry_state.state in (
                    MarketState.CONSOLIDATION,
                    MarketState.CONSOLIDATION_INCLINED_SELL)
                    and entry_state.consol_low is not None
                    and current_price < entry_state.consol_low):
                stop = self._find_swing_stop(
                    all_bars, entry_tf, direction=-1,
                    fallback=entry_state.consol_high or (current_price * 1.001)
                )
                return TradeSignal(
                    direction   = -1,
                    entry_model = "M4",
                    stop_loss   = stop,
                    reason      = (
                        f"M4: 4H trend continuation SELL | 1AM ran 9PM liq | "
                        f"15M broke below consol={entry_state.consol_low:.5f} | "
                        f"stop=swing_high={stop:.5f}"
                    ),
                    confidence  = 0.80,
                )
            # Trigger B: 15M CoF bearish confirmed
            # Stop = liq-run candle HIGH on bias TF
            if (entry_state.change_of_flow == ChangeOfFlow.BEARISH
                    and entry_state.cof_confirmed):
                stop = stop_sell
                if stop is None or stop <= current_price:
                    stop = current_price * 1.001
                return TradeSignal(
                    direction   = -1,
                    entry_model = "M4",
                    stop_loss   = stop,
                    reason      = "M4: 4H trend continuation SELL | 1AM ran 9PM liq | CoF bearish confirmed",
                    confidence  = 0.80,
                )

        # No trigger yet — log watching status
        logger.info(
            f"M4 WATCHING [{bias_tf}→{entry_tf}] | "
            f"liq-run active | {htf_bias} | "
            f"entry_state={entry_state.state.value} | "
            f"price={current_price:.5f} | waiting for 15M consolidation breakout or CoF"
        )
        return TradeSignal()

    # ── Entry Model 5: 4H Consolidation Entry (H4→M15 only) ─────────────────

    def _model5(
        self,
        htf_bias:      str,
        session:       SessionEngine,
        bias_state:    TimeframeState,
        entry_state:   TimeframeState,
        current_price: float,
        all_states:    Dict[str, TimeframeState],
        bias_tf:       str,
        entry_tf:      str,
        all_bars:      Dict[str, list],
        window2_active: bool = False,
    ) -> TradeSignal:
        """
        SESSION-BASED — H4→M15 only.

        Setup:
          C1 (H4) consolidates — any consolidation type (not TREND_BUY/SELL)
          C2 (H4) consolidates — same
          C3 (H4) consolidates — live (Window 0) or just closed (arms Window 2)

        Consolidation boundaries: H4 bias_state.consol_low / consol_high
        (NOT entry TF — the range is the H4 range built by C1+C2+C3)

        Windows:
          Window 0: C3 is live, past 3-hour gate (11:00 UTC on Exness)
          Window 2: C3 closed as consolidation, C4 is now live
                    window2_active flag set by stream_handler
                    Expires when C4 closes or trade executes

        Entry triggers on 15M:
          Price wicks to/beyond H4 consol_low (BUY) or consol_high (SELL)
          Trigger A: 15M close back inside the H4 boundary
          Trigger B: CoF confirmed on 15M after touching the boundary

        Stop: swing low/high on 15M
        TP:   from PullbackClassifier

        Exception: C3 closes beyond H4 consolidation → M5_SHIFT to D1→H1
        """
        if bias_tf != "H4" or entry_tf != "M15":
            return TradeSignal()

        c1 = session.get_candle(1)
        c2 = session.get_candle(2)
        c3 = session.get_candle(3)
        if not all([c1, c2]):
            return TradeSignal()

        # ── C1 and C2 must be any consolidation type (not trending) ──────
        # Session candle is_bullish/is_bearish checks close vs open direction,
        # not whether it broke the prior extreme. We consider C1/C2 as
        # consolidating if the H4 bias state is any consolidation type —
        # CONSOLIDATION, CONSOLIDATION_INCLINED_BUY, or CONSOLIDATION_INCLINED_SELL.
        # If the bias TF is currently in TREND_BUY or TREND_SELL, M5 is invalid.
        if bias_state.state in (MarketState.TREND_BUY, MarketState.TREND_SELL,
                                 MarketState.UNDEFINED):
            return TradeSignal()

        # ── H4 consolidation boundaries must exist ────────────────────────
        if bias_state.consol_low is None or bias_state.consol_high is None:
            return TradeSignal()

        # ── Exception: C3 closed beyond H4 consolidation → shift to D1→H1 ─
        if c3 is not None:
            if (htf_bias == "bullish"
                    and c3.is_bearish
                    and c3.close < bias_state.consol_low):
                return TradeSignal(
                    direction   = 0,
                    entry_model = "M5_SHIFT",
                    reason      = "M5 Exception: C3 closed below H4 consol_low — shift to D1→H1",
                    confidence  = 0.80,
                    bias_tf     = "D1",
                    entry_tf    = "H1",
                )
            if (htf_bias == "bearish"
                    and c3.is_bullish
                    and c3.close > bias_state.consol_high):
                return TradeSignal(
                    direction   = 0,
                    entry_model = "M5_SHIFT",
                    reason      = "M5 Exception: C3 closed above H4 consol_high — shift to D1→H1",
                    confidence  = 0.80,
                    bias_tf     = "D1",
                    entry_tf    = "H1",
                )

        # ── Time gate (Window 0 only) ─────────────────────────────────────
        # Entry allowed only 3 hours after C3 opens (11:00 UTC on Exness).
        # Window 2 (C3 already closed, C4 live) has no time restriction —
        # gate already passed by definition.
        if not window2_active:
            try:
                now_utc_hour = pd.Timestamp.now(tz="UTC").hour
                _c3_hour  = (
                    session._session_hours[2]
                    if hasattr(session, '_session_hours') and len(session._session_hours) >= 3
                    else 8
                )
                _gate_hour = (_c3_hour + 3) % 24
                if _c3_hour < _gate_hour:
                    after_gate = now_utc_hour >= _gate_hour
                else:
                    after_gate = now_utc_hour >= _gate_hour or now_utc_hour < _c3_hour
            except Exception:
                after_gate = True
            if not after_gate:
                return TradeSignal()

        # ── Entry triggers — using H4 consolidation boundaries ────────────
        entry_bars = all_bars.get(entry_tf, [])
        if not entry_bars:
            return TradeSignal()
        last_bar = entry_bars[-1]

        h4_consol_low  = bias_state.consol_low
        h4_consol_high = bias_state.consol_high

        # ── BUY: 15M price wicked to/below H4 consol_low and turned up ───
        if htf_bias == "bullish":
            touched_low = float(last_bar["low"]) <= h4_consol_low
            if touched_low:
                stop = self._find_swing_stop(
                    all_bars, entry_tf, direction=1,
                    fallback=h4_consol_low
                )
                # Trigger A: 15M closed back above H4 consol_low
                if float(last_bar["close"]) > h4_consol_low:
                    return TradeSignal(
                        direction   = 1,
                        entry_model = "M5",
                        stop_loss   = stop,
                        reason      = (
                            f"M5: H4 consol BUY | 15M touched H4 low "
                            f"({h4_consol_low:.5f}) and closed back up | "
                            f"stop=swing_low={stop:.5f}"
                        ),
                        confidence  = 0.80,
                    )
                # Trigger B: CoF bullish confirmed after touching H4 consol_low
                if (entry_state.change_of_flow == ChangeOfFlow.BULLISH
                        and entry_state.cof_confirmed):
                    return TradeSignal(
                        direction   = 1,
                        entry_model = "M5",
                        stop_loss   = stop,
                        reason      = (
                            f"M5: H4 consol BUY | 15M touched H4 low "
                            f"({h4_consol_low:.5f}), CoF bullish confirmed | "
                            f"stop=swing_low={stop:.5f}"
                        ),
                        confidence  = 0.80,
                    )

        # ── SELL: 15M price wicked to/above H4 consol_high and turned down
        if htf_bias == "bearish":
            touched_high = float(last_bar["high"]) >= h4_consol_high
            if touched_high:
                stop = self._find_swing_stop(
                    all_bars, entry_tf, direction=-1,
                    fallback=h4_consol_high
                )
                # Trigger A: 15M closed back below H4 consol_high
                if float(last_bar["close"]) < h4_consol_high:
                    return TradeSignal(
                        direction   = -1,
                        entry_model = "M5",
                        stop_loss   = stop,
                        reason      = (
                            f"M5: H4 consol SELL | 15M touched H4 high "
                            f"({h4_consol_high:.5f}) and closed back down | "
                            f"stop=swing_high={stop:.5f}"
                        ),
                        confidence  = 0.80,
                    )
                # Trigger B: CoF bearish confirmed after touching H4 consol_high
                if (entry_state.change_of_flow == ChangeOfFlow.BEARISH
                        and entry_state.cof_confirmed):
                    return TradeSignal(
                        direction   = -1,
                        entry_model = "M5",
                        stop_loss   = stop,
                        reason      = (
                            f"M5: H4 consol SELL | 15M touched H4 high "
                            f"({h4_consol_high:.5f}), CoF bearish confirmed | "
                            f"stop=swing_high={stop:.5f}"
                        ),
                        confidence  = 0.80,
                    )

        return TradeSignal()


    # ── Entry Model 6: Currency-Wide Momentum Entry ───────────────────────────

    def _model6(
        self,
        htf_bias:      str,
        bias_state:    TimeframeState,
        entry_state:   TimeframeState,
        current_price: float,
        all_bars:      Dict[str, list],
        all_states:    Dict[str, TimeframeState],
        bias_tf:       str,
        entry_tf:      str,
        cs_engine:     CurrencyStrengthEngineV2,
    ) -> TradeSignal:
        """
        FOREX ONLY — D1→H1 and W1→H4.

        Detects when a currency becomes weak (or strong) ACROSS THE BOARD:
        the majority of that currency's pairs close confirming weakness on the
        same entry TF bar simultaneously.

        Uses CS V2 raw scores to determine strong/weak groups.
        """
        NOTATION     = ["EUR", "GBP", "AUD", "NZD", "USD", "CAD", "CHF", "JPY"]
        ALL_CURRENCIES = NOTATION  # forex majors

        # ── Get CS V2 strong/weak groups for this bias_tf ─────────────────
        snapshot = cs_engine.get_snapshot(bias_tf)
        if snapshot is None:
            return TradeSignal()

        strong_group = snapshot.strong_group if snapshot.strong_group else []
        weak_group   = snapshot.weak_group   if snapshot.weak_group   else []
        if not strong_group or not weak_group:
            return TradeSignal()

        # ── Across-board detection ────────────────────────────────────────
        # For each weak currency, count how many of its pairs confirm weakness
        # on the current entry TF bar. Skip pairs where the other currency is
        # also weak (they consolidate against each other).
        best_weak_cur       = None
        best_strong_cur     = strong_group[0] if strong_group else None
        best_confirm_count  = 0
        min_confirmations   = 4   # majority threshold

        for weak_cur in weak_group:
            confirmations   = 0
            total_eligible  = 0

            for other_cur in ALL_CURRENCIES:
                if other_cur == weak_cur or other_cur in weak_group:
                    continue

                nr_w = NOTATION.index(weak_cur)  if weak_cur  in NOTATION else 99
                nr_o = NOTATION.index(other_cur) if other_cur in NOTATION else 99

                if nr_o < nr_w:
                    # other is base, weak is quote → pair UP = weak currency weakening
                    pair = f"{other_cur}{weak_cur}"
                    bars = all_bars.get(pair, [])
                    if bars:
                        total_eligible += 1
                        b = bars[-1]
                        if float(b["close"]) > float(b["open"]):  # bullish = pair up
                            confirmations += 1
                else:
                    # weak is base → pair DOWN = weak currency weakening
                    pair = f"{weak_cur}{other_cur}"
                    bars = all_bars.get(pair, [])
                    if bars:
                        total_eligible += 1
                        b = bars[-1]
                        if float(b["close"]) < float(b["open"]):  # bearish = pair down
                            confirmations += 1

            threshold = min(min_confirmations, max(1, total_eligible - 1))
            if total_eligible >= 3 and confirmations >= threshold:
                if confirmations > best_confirm_count:
                    best_confirm_count = confirmations
                    best_weak_cur = weak_cur

        if best_weak_cur is None:
            return TradeSignal()

        # ── Priority 1: Find pair with LIVE liq-run on bias TF ───────────
        # Window 0 only — the bias TF candle is currently live and sweeping
        # liquidity on a specific pair. That same candle is expected to turn
        # and continue in the original direction during its own lifespan.
        # No Window 1 or Window 2 — once the bias TF candle closes, M6
        # liq-run opportunity for that candle is gone.
        liq_run_pair:  Optional[str]             = None
        liq_run_dir:   int                       = 0
        liq_run_state: Optional[TimeframeState]  = None

        for other_cur in ALL_CURRENCIES:
            if other_cur == best_weak_cur or other_cur in weak_group:
                continue

            nr_w = NOTATION.index(best_weak_cur) if best_weak_cur in NOTATION else 99
            nr_o = NOTATION.index(other_cur)     if other_cur     in NOTATION else 99

            if nr_o < nr_w:
                pair      = f"{other_cur}{best_weak_cur}"
                direction = 1    # BUY: weak is quote, weakening → pair goes up
            else:
                pair      = f"{best_weak_cur}{other_cur}"
                direction = -1   # SELL: weak is base, weakening → pair goes down

            pair_state = all_states.get(pair)
            if pair_state is None:
                continue

            # Window 0: bias TF candle is LIVE and currently sweeping liquidity
            if pair_state.live_liq_run:
                if direction == 1 and pair_state.live_liq_run_direction == 1:
                    liq_run_pair, liq_run_dir, liq_run_state = pair, 1, pair_state
                    break
                if direction == -1 and pair_state.live_liq_run_direction == -1:
                    liq_run_pair, liq_run_dir, liq_run_state = pair, -1, pair_state
                    break

        # ── Path 1: Liq-run pair → consolidation breakout or CoF ─────────
        if liq_run_pair and liq_run_state:
            stop_buy  = liq_run_state.liq_run_candle_low
            stop_sell = liq_run_state.liq_run_candle_high

            if liq_run_dir == 1:   # BUY
                # Trigger A: entry TF consolidation broke above
                if (entry_state.state in (
                        MarketState.CONSOLIDATION,
                        MarketState.CONSOLIDATION_INCLINED_BUY)
                        and entry_state.consol_high is not None
                        and current_price > entry_state.consol_high):
                    stop = stop_buy or entry_state.consol_low or (current_price * 0.999)
                    if stop >= current_price:
                        stop = current_price * 0.999
                    return TradeSignal(
                        direction   = 1,
                        entry_model = "M6",
                        stop_loss   = stop,
                        reason      = (
                            f"M6: {best_weak_cur} weak across board | "
                            f"liq-run on {liq_run_pair} | "
                            f"broke above consol={entry_state.consol_high:.5f}"
                        ),
                        confidence  = 0.80,
                    )
                # Trigger B: CoF bullish confirmed
                if (entry_state.change_of_flow == ChangeOfFlow.BULLISH
                        and entry_state.cof_confirmed):
                    stop = stop_buy or (current_price * 0.999)
                    if stop >= current_price:
                        stop = current_price * 0.999
                    return TradeSignal(
                        direction   = 1,
                        entry_model = "M6",
                        stop_loss   = stop,
                        reason      = (
                            f"M6: {best_weak_cur} weak across board | "
                            f"liq-run on {liq_run_pair} | CoF bullish confirmed"
                        ),
                        confidence  = 0.80,
                    )

            else:   # liq_run_dir == -1 → SELL
                # Trigger A: entry TF consolidation broke below
                if (entry_state.state in (
                        MarketState.CONSOLIDATION,
                        MarketState.CONSOLIDATION_INCLINED_SELL)
                        and entry_state.consol_low is not None
                        and current_price < entry_state.consol_low):
                    stop = stop_sell or entry_state.consol_high or (current_price * 1.001)
                    if stop <= current_price:
                        stop = current_price * 1.001
                    return TradeSignal(
                        direction   = -1,
                        entry_model = "M6",
                        stop_loss   = stop,
                        reason      = (
                            f"M6: {best_weak_cur} weak across board | "
                            f"liq-run on {liq_run_pair} | "
                            f"broke below consol={entry_state.consol_low:.5f}"
                        ),
                        confidence  = 0.80,
                    )
                # Trigger B: CoF bearish confirmed
                if (entry_state.change_of_flow == ChangeOfFlow.BEARISH
                        and entry_state.cof_confirmed):
                    stop = stop_sell or (current_price * 1.001)
                    if stop <= current_price:
                        stop = current_price * 1.001
                    return TradeSignal(
                        direction   = -1,
                        entry_model = "M6",
                        stop_loss   = stop,
                        reason      = (
                            f"M6: {best_weak_cur} weak across board | "
                            f"liq-run on {liq_run_pair} | CoF bearish confirmed"
                        ),
                        confidence  = 0.80,
                    )

        # ── Path 2: No liq-run → strongest vs weakest, CoF entry ─────────
        if best_strong_cur and best_weak_cur:
            nr_s = NOTATION.index(best_strong_cur) if best_strong_cur in NOTATION else 99
            nr_w = NOTATION.index(best_weak_cur)   if best_weak_cur   in NOTATION else 99

            if nr_s < nr_w:
                direction = 1    # strong is base, BUY
            else:
                direction = -1   # weak is base, SELL

            if direction == 1:
                if (entry_state.change_of_flow == ChangeOfFlow.BULLISH
                        and entry_state.cof_confirmed):
                    stop = bias_state.liq_run_candle_low or (current_price * 0.999)
                    if stop >= current_price:
                        stop = current_price * 0.999
                    return TradeSignal(
                        direction   = 1,
                        entry_model = "M6",
                        stop_loss   = stop,
                        reason      = (
                            f"M6: {best_strong_cur} strong vs {best_weak_cur} weak | "
                            f"CoF bullish confirmed"
                        ),
                        confidence  = 0.80,
                    )
            else:
                if (entry_state.change_of_flow == ChangeOfFlow.BEARISH
                        and entry_state.cof_confirmed):
                    stop = bias_state.liq_run_candle_high or (current_price * 1.001)
                    if stop <= current_price:
                        stop = current_price * 1.001
                    return TradeSignal(
                        direction   = -1,
                        entry_model = "M6",
                        stop_loss   = stop,
                        reason      = (
                            f"M6: {best_strong_cur} strong vs {best_weak_cur} weak | "
                            f"CoF bearish confirmed"
                        ),
                        confidence  = 0.80,
                    )

        return TradeSignal()

    # ── Entry Model 7: Retracement Entry (no liq-run required) ───────────────

    def _model7(
        self,
        htf_bias:      str,
        bias_state:    TimeframeState,
        entry_state:   TimeframeState,
        current_price: float,
        all_bars:      Dict[str, list],
        bias_tf:       str,
        entry_tf:      str,
        cs_engine:     CurrencyStrengthEngineV2,
    ) -> TradeSignal:
        """
        H4→M15, D1→H1, W1→H4.

        A retracement-based entry that does NOT require a liquidity run.
        Price simply needs to pull back at least 61.8% of the previous
        bias TF candle's range, then turn on the entry TF.

        Rules:
          1. Bias TF trending (bullish or bearish)
          2. Price has retraced at least 61.8% into the previous bias candle
             (can go deeper to 78.6%, 100% — all valid as long as ≥61.8%)
          3. Forex: pair must have a clear CS rank gap (strong vs weak)
             Other assets: no CS filter — trade as it comes
          4. Entry TF shows a turn:
             A) Consolidation breakout in bias direction
                Stop = consolidation high (SELL) or low (BUY)
             B) Confirmed CoF in bias direction
                Stop = CoF candle high (SELL) or low (BUY) — the swing high/low
          5. Market order, TP = 2R (always)
        """
        # ── Require bias TF to be trending ───────────────────────────────
        if htf_bias == "neutral":
            return TradeSignal()

        # ── Get most recently closed bias TF candle ──────────────────────
        bias_bars = all_bars.get(bias_tf, [])
        if len(bias_bars) < 1:
            return TradeSignal()

        prev_bias = bias_bars[-1]   # most recently closed bias TF candle
        pb_high   = float(prev_bias["high"])
        pb_low    = float(prev_bias["low"])
        pb_range  = pb_high - pb_low

        if pb_range <= 0:
            return TradeSignal()

        # ── Check 61.8% retracement reached ──────────────────────────────
        # Bearish: trend was down, price is now pulling back UP into the candle.
        # Must reach at least 61.8% of the way UP from the candle's low.
        # Bullish: trend was up, price is now pulling back DOWN into the candle.
        # Must reach at least 61.8% of the way DOWN from the candle's high.

        level_618 = pb_low  + pb_range * 0.618  # 61.8% from low upward
        level_382 = pb_high - pb_range * 0.618  # 61.8% from high downward

        entry_bars = all_bars.get(entry_tf, [])
        if not entry_bars:
            return TradeSignal()

        live_bias_open = None
        prev_bias_ts = prev_bias.get("timestamp")
        bias_delta = TF_DELTAS.get(bias_tf)
        if prev_bias_ts is not None and bias_delta is not None:
            try:
                live_bias_open = pd.Timestamp(prev_bias_ts) + bias_delta
                if live_bias_open.tzinfo is None:
                    live_bias_open = live_bias_open.tz_localize("UTC")
            except Exception:
                live_bias_open = None

        scoped_entry_bars = entry_bars
        if live_bias_open is not None:
            scoped_entry_bars = []
            for bar in entry_bars:
                try:
                    ts = pd.Timestamp(bar["timestamp"])
                    if ts.tzinfo is None:
                        ts = ts.tz_localize("UTC")
                    if ts >= live_bias_open:
                        scoped_entry_bars.append(bar)
                except Exception:
                    continue
            if not scoped_entry_bars:
                scoped_entry_bars = entry_bars[-1:]

        live_bias_high = max(float(bar["high"]) for bar in scoped_entry_bars)
        live_bias_low  = min(float(bar["low"]) for bar in scoped_entry_bars)

        if htf_bias == "bearish":
            if live_bias_high < level_618:
                return TradeSignal()   # live bias candle has not pulled back deep enough

        elif htf_bias == "bullish":
            if live_bias_low > level_382:
                return TradeSignal()   # live bias candle has not pulled back deep enough

        # ── CS gate already enforced by _evaluate_alignment ──────────────
        # CS V2 tradeable list ensures only strong-vs-weak pairs reach here.
        # No additional CS check needed inside _model7.

        # ── M7 watching log — 61.8% reached, looking for turn ────────────
        if htf_bias == "bearish":
            logger.info(
                f"M7 WATCHING [{bias_tf}→{entry_tf}] | "
                f"BEARISH retracement ≥61.8% reached | "
                f"61.8%_level={level_618:.5f} | price={current_price:.5f} | "
                f"entry_state={entry_state.state.value} | waiting for turn on entry TF"
            )
        elif htf_bias == "bullish":
            logger.info(
                f"M7 WATCHING [{bias_tf}→{entry_tf}] | "
                f"BULLISH retracement ≥61.8% reached | "
                f"61.8%_level={level_382:.5f} | price={current_price:.5f} | "
                f"entry_state={entry_state.state.value} | waiting for turn on entry TF"
            )

        # ── Entry TF turn detection ───────────────────────────────────────

        if htf_bias == "bearish":
            # Trigger A: consolidation breakout below consolidation low
            if (entry_state.state in (
                    MarketState.CONSOLIDATION,
                    MarketState.CONSOLIDATION_INCLINED_SELL)
                    and entry_state.consol_low  is not None
                    and entry_state.consol_high is not None
                    and current_price < entry_state.consol_low):
                stop = entry_state.consol_high   # top of consolidation
                return TradeSignal(
                    direction   = -1,
                    entry_model = "M7",
                    stop_loss   = stop,
                    reason      = (
                        f"M7-A: Bearish retracement ≥61.8% | "
                        f"broke below consol low={entry_state.consol_low:.5f} | "
                        f"stop=consol_high={stop:.5f}"
                    ),
                    confidence  = 0.80,
                )

            # Trigger B: CoF bearish confirmed (swing high formed)
            if (entry_state.change_of_flow == ChangeOfFlow.BEARISH
                    and entry_state.cof_confirmed
                    and entry_state.cof_candle_high is not None):
                stop = entry_state.cof_candle_high   # swing high
                if stop <= current_price:
                    stop = current_price * 1.001
                return TradeSignal(
                    direction   = -1,
                    entry_model = "M7",
                    stop_loss   = stop,
                    reason      = (
                        f"M7-B: Bearish retracement ≥61.8% | "
                        f"CoF bearish confirmed | "
                        f"stop=swing_high={stop:.5f}"
                    ),
                    confidence  = 0.80,
                )

        elif htf_bias == "bullish":
            # Trigger A: consolidation breakout above consolidation high
            if (entry_state.state in (
                    MarketState.CONSOLIDATION,
                    MarketState.CONSOLIDATION_INCLINED_BUY)
                    and entry_state.consol_high is not None
                    and entry_state.consol_low  is not None
                    and current_price > entry_state.consol_high):
                stop = entry_state.consol_low   # bottom of consolidation
                return TradeSignal(
                    direction   = 1,
                    entry_model = "M7",
                    stop_loss   = stop,
                    reason      = (
                        f"M7-A: Bullish retracement ≥61.8% | "
                        f"broke above consol high={entry_state.consol_high:.5f} | "
                        f"stop=consol_low={stop:.5f}"
                    ),
                    confidence  = 0.80,
                )

            # Trigger B: CoF bullish confirmed (swing low formed)
            if (entry_state.change_of_flow == ChangeOfFlow.BULLISH
                    and entry_state.cof_confirmed
                    and entry_state.cof_candle_low is not None):
                stop = entry_state.cof_candle_low   # swing low
                if stop >= current_price:
                    stop = current_price * 0.999
                return TradeSignal(
                    direction   = 1,
                    entry_model = "M7",
                    stop_loss   = stop,
                    reason      = (
                        f"M7-B: Bullish retracement ≥61.8% | "
                        f"CoF bullish confirmed | "
                        f"stop=swing_low={stop:.5f}"
                    ),
                    confidence  = 0.80,
                )

        return TradeSignal()
