"""
pullback_classifier.py
----------------------
Classifies every trade as TREND_CONTINUATION or a specific PULLBACK level.

PULLBACK DEFINITION:
  A pullback is the ENTRY TIMEFRAME of the next lower alignment trending
  toward the BIAS TIMEFRAME's key level (previous candle's low/high).

  Monthly pullback = Weekly trend heading toward previous month's low/high
  Weekly pullback  = Daily trend heading toward previous week's low/high
  Daily pullback   = 4H trend heading toward previous day's low/high
  4H pullback      = 1H trend heading toward previous 4H low/high  (not traded)
  1H pullback      = 15M trend heading toward previous 1H low/high (not traded)
  15M pullback     = 1M trend heading toward previous 15M low/high (not traded)

KEY LEVEL INTEGRITY:
  As long as the higher TF's previous candle low (bullish) or high (bearish)
  is intact → we are in a pullback.

  Flow change detection:
  - 2 consecutive lower TF closes BEYOND the key level → flow has changed
  - e.g. Weekly bullish: 2 daily closes below previous week's low → weekly flow changed

TRADEABLE PULLBACKS:
  Monthly pullback → trade all lower TF bearish trends → TP 2.5R
  Weekly pullback  → trade all lower TF bearish trends → TP 2.5R
  Daily pullback   → trade 4H/1H/15M bearish trends   → TP 2.5R
                     (must wait for 4H to confirm TREND_SELL first)

NOT TRADED:
  4H pullback, 1H pullback, 15M pullback

TP RULES:
  TREND_CONTINUATION → 3R to 4R
  Any PULLBACK       → 2.5R
  CONSOLIDATION_INCLINED → just above/below previous day's high/low
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import pandas as pd

from execution.bot.strategy.market_state import MarketState, TimeframeState

logger = logging.getLogger(__name__)


# ── Enums ─────────────────────────────────────────────────────────────────────

class TradeContext(Enum):
    TREND_CONTINUATION  = "TREND_CONTINUATION"   # all relevant TFs aligned
    PULLBACK_MONTHLY    = "PULLBACK_MONTHLY"      # monthly bullish, weekly/daily selling
    PULLBACK_WEEKLY     = "PULLBACK_WEEKLY"       # weekly bullish, daily/4H selling
    PULLBACK_DAILY      = "PULLBACK_DAILY"        # daily bullish, 4H selling
    FLOW_CHANGE         = "FLOW_CHANGE"           # key level broken, trend may have changed
    CONSOLIDATION_TRADE = "CONSOLIDATION_TRADE"   # inclined consolidation trade
    UNDEFINED           = "UNDEFINED"


# ── TP rules per context ──────────────────────────────────────────────────────

TP_RULES: Dict[TradeContext, float] = {
    TradeContext.TREND_CONTINUATION:  3.5,
    TradeContext.PULLBACK_MONTHLY:    3.0,
    TradeContext.PULLBACK_WEEKLY:     3.0,
    TradeContext.PULLBACK_DAILY:      2.0,
    TradeContext.FLOW_CHANGE:         2.0,
    TradeContext.CONSOLIDATION_TRADE: 0.0,
    TradeContext.UNDEFINED:           3.0,
}


# ── Key level tracker ─────────────────────────────────────────────────────────

@dataclass
class KeyLevel:
    """Tracks the key level (prev candle high/low) for a timeframe."""
    timeframe:      str
    level_price:    float
    level_type:     str    # "low" (bullish) or "high" (bearish)
    candle_open:    Optional[pd.Timestamp] = None
    breaks_count:   int = 0   # consecutive closes beyond level


class PullbackClassifier:
    """
    Classifies the trade context for a given symbol and alignment pair.

    Usage:
        classifier = PullbackClassifier()
        context = classifier.classify(symbol, bias_tf, entry_tf, all_states, all_bars)
        tp_r = classifier.get_tp_r(context, entry_state)
    """

    # Timeframe order from highest to lowest
    TF_ORDER = ["MN1", "W1", "D1", "H4", "H1", "M15", "M5", "M1"]

    # Alignment pairs: bias_tf → entry_tf
    ALIGNMENTS = {
        "MN1": "D1",
        "W1":  "H4",
        "D1":  "H1",
        "H4":  "M15",
        "H1":  "M5",
        "M15": "M1",
    }

    # Pullbacks we actually trade (higher TF → lower TF that constitutes the pullback)
    TRADEABLE_PULLBACKS = {
        "MN1": TradeContext.PULLBACK_MONTHLY,
        "W1":  TradeContext.PULLBACK_WEEKLY,
        "D1":  TradeContext.PULLBACK_DAILY,
    }

    # Flow change: how many consecutive lower TF closes beyond key level
    FLOW_CHANGE_THRESHOLD = 2

    def __init__(self):
        # Track key levels per symbol per timeframe
        self._key_levels: Dict[str, Dict[str, KeyLevel]] = {}
        # Track consecutive closes beyond key level
        self._break_counts: Dict[str, Dict[str, int]] = {}

    def classify(
        self,
        symbol:     str,
        bias_tf:    str,
        entry_tf:   str,
        all_states: Dict[str, TimeframeState],
        all_bars:   Dict[str, list],
    ) -> TradeContext:
        """
        Classify the trade context for this alignment pair.

        Parameters
        ----------
        symbol     : canonical pair e.g. "EURUSD"
        bias_tf    : bias timeframe e.g. "H4"
        entry_tf   : entry timeframe e.g. "M15"
        all_states : {tf: TimeframeState} for all active timeframes
        all_bars   : {tf: list of bar dicts} for all active timeframes

        Returns
        -------
        TradeContext enum value
        """
        bias_state = all_states.get(bias_tf)
        if bias_state is None:
            return TradeContext.UNDEFINED

        bias_direction = self._get_direction(bias_state)
        if bias_direction == 0:
            # Bias TF is in plain consolidation — check if inclined
            if bias_state.state in (
                MarketState.CONSOLIDATION_INCLINED_BUY,
                MarketState.CONSOLIDATION_INCLINED_SELL,
            ):
                return TradeContext.CONSOLIDATION_TRADE
            return TradeContext.UNDEFINED

        # ── Check all higher TFs for pullback context ─────────────────────
        try:
            bias_idx = self.TF_ORDER.index(bias_tf)
        except ValueError:
            return TradeContext.UNDEFINED

        # Walk up from bias_tf to find if we're in a pullback
        for higher_tf in reversed(self.TF_ORDER[:bias_idx]):
            higher_state = all_states.get(higher_tf)
            if higher_state is None:
                continue

            higher_direction = self._get_direction(higher_state)
            if higher_direction == 0:
                continue  # higher TF neutral — skip

            # Check if bias TF is moving AGAINST the higher TF
            if higher_direction != bias_direction:
                # Bias TF is moving against higher TF → potential pullback
                # Check if higher TF key level is still intact
                if self._is_key_level_intact(symbol, higher_tf, higher_direction, all_bars):
                    pullback_context = self.TRADEABLE_PULLBACKS.get(higher_tf)
                    if pullback_context:
                        # This is a tradeable pullback (Monthly/Weekly/Daily)
                        logger.debug(
                            f"[{symbol}|{bias_tf}→{entry_tf}] "
                            f"{pullback_context.value}: "
                            f"{higher_tf} {'+' if higher_direction==1 else '-'} "
                            f"but {bias_tf} {'+' if bias_direction==1 else '-'}"
                        )
                        return pullback_context
                    else:
                        # Non-tradeable pullback (4H, 1H, 15M)
                        # Do NOT trade this — return UNDEFINED to block the trade
                        logger.debug(
                            f"[{symbol}|{bias_tf}→{entry_tf}] "
                            f"Non-tradeable pullback against {higher_tf} — blocked"
                        )
                        return TradeContext.UNDEFINED
                else:
                    # Key level broken — check flow change
                    if self._is_flow_changed(symbol, higher_tf, higher_direction, all_bars):
                        return TradeContext.FLOW_CHANGE

        # No pullback detected — trend continuation
        return TradeContext.TREND_CONTINUATION

    def _get_direction(self, state: TimeframeState) -> int:
        """1=bullish, -1=bearish, 0=neutral."""
        s = state.state
        if s in (MarketState.TREND_BUY, MarketState.CONSOLIDATION_INCLINED_BUY):
            return 1
        if s in (MarketState.TREND_SELL, MarketState.CONSOLIDATION_INCLINED_SELL):
            return -1
        return 0

    def _is_key_level_intact(
        self,
        symbol:    str,
        tf:        str,
        direction: int,
        all_bars:  Dict[str, list],
    ) -> bool:
        """
        Check if the pullback is still tradeable against the higher TF trend.

        A pullback trade is allowed as long as price has NOT reached the 78.6%
        retracement of the most recently closed higher TF candle's range.

        Once price reaches the 78.6% level, we are too close to the key
        liquidity level (yesterday's low for bullish, yesterday's high for bearish).
        At that point we stop trading against the higher TF trend — we expect
        the trend to resume from here.

        Bullish higher TF (direction=1):
          yesterday's range = yesterday_high - yesterday_low
          level_786 = yesterday_high - range × 0.786
          Intact (tradeable) = current entry TF price > level_786
          Broken = current price <= level_786 (too deep, trend about to resume)

        Bearish higher TF (direction=-1):
          level_786 = yesterday_low + range × 0.786
          Intact (tradeable) = current entry TF price < level_786
          Broken = current price >= level_786 (too deep, trend about to resume)
        """
        higher_bars = all_bars.get(tf, [])
        if len(higher_bars) < 1:
            return True  # not enough data — assume intact

        # Use the most recently closed higher TF bar to define the range
        key_bar   = higher_bars[-1]
        bar_high  = float(key_bar["high"])
        bar_low   = float(key_bar["low"])
        bar_range = bar_high - bar_low

        if bar_range <= 0:
            return True  # no range — assume intact

        # 78.6% level
        if direction == 1:
            level_786 = bar_high - bar_range * 0.786  # 78.6% down from yesterday's high
        else:
            level_786 = bar_low + bar_range * 0.786   # 78.6% up from yesterday's low

        # Check current price using the entry TF's most recent close
        entry_tf = self.ALIGNMENTS.get(tf)
        if entry_tf is None:
            return True

        entry_bars = all_bars.get(entry_tf, [])
        if not entry_bars:
            return True

        curr_price = float(entry_bars[-1]["close"])

        if direction == 1:
            # Bullish: pullback is heading DOWN. Tradeable while above 78.6% level.
            return curr_price > level_786
        else:
            # Bearish: pullback is heading UP. Tradeable while below 78.6% level.
            return curr_price < level_786

    def _is_flow_changed(
        self,
        symbol:    str,
        tf:        str,
        direction: int,
        all_bars:  Dict[str, list],
    ) -> bool:
        """
        Flow change = 2 consecutive lower TF closes beyond the key level.
        Uses the entry TF bars (one level below tf) to count closes.
        """
        # Get the entry TF for this bias TF
        entry_tf = self.ALIGNMENTS.get(tf)
        if entry_tf is None:
            return False

        bars = all_bars.get(entry_tf, [])
        if len(bars) < self.FLOW_CHANGE_THRESHOLD:
            return False

        # Get the key level from the most recently closed higher TF bar
        bias_bars = all_bars.get(tf, [])
        if len(bias_bars) < 1:
            return False

        key_bar   = bias_bars[-1]   # most recently closed higher TF bar (e.g. yesterday)
        key_level = float(key_bar["low"]) if direction == 1 else float(key_bar["high"])

        # Count consecutive closes beyond key level in entry TF
        consecutive = 0
        for bar in reversed(bars[-self.FLOW_CHANGE_THRESHOLD:]):
            close = float(bar["close"])
            if direction == 1 and close < key_level:
                consecutive += 1
            elif direction == -1 and close > key_level:
                consecutive += 1
            else:
                break

        return consecutive >= self.FLOW_CHANGE_THRESHOLD

    def get_tp_r(
        self,
        context:     TradeContext,
        entry_state: TimeframeState,
        prev_day_bars: Optional[list] = None,
    ) -> float:
        """
        Return the take profit R multiple for this trade context.

        CONSOLIDATION_TRADE: returns 0.0 — caller must use prev day high/low as TP
        All others: returns the R multiple from TP_RULES
        """
        return TP_RULES.get(context, 3.0)

    def get_consolidation_tp(
        self,
        direction:     int,
        prev_day_bars: list,
        entry_price:   float,
    ) -> float:
        """
        For consolidation inclined trades:
        TP = just above previous day's high (BUY) or just below previous day's low (SELL).

        Uses a small buffer (1 pip equivalent) beyond the level.
        """
        if not prev_day_bars:
            return 0.0

        prev_day = prev_day_bars[-1]
        buffer   = abs(entry_price) * 0.0001   # ~1 pip buffer

        if direction == 1:
            return float(prev_day["high"]) + buffer   # just above prev day high
        else:
            return float(prev_day["low"]) - buffer    # just below prev day low

    def is_pullback_tradeable(self, context: TradeContext) -> bool:
        """Returns True if this pullback context is one we trade."""
        return context in (
            TradeContext.PULLBACK_MONTHLY,
            TradeContext.PULLBACK_WEEKLY,
            TradeContext.PULLBACK_DAILY,
        )

    def requires_4h_confirmation(self, context: TradeContext) -> bool:
        """
        Daily pullback requires 4H to confirm TREND_SELL before entering.
        Monthly/Weekly pullbacks can trade from any lower TF trend.
        """
        return context == TradeContext.PULLBACK_DAILY
