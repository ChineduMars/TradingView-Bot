"""
market_state.py
---------------
Market State Engine — corrected implementation based on PDF specification.

KEY CORRECTIONS from PDF:
  1. Consolidation start: high = trending candle's high (candle B),
     low = first non-trending candle's low (candle C) — NOT both from n1
  2. Liquidity run: ONLY valid when state is TREND_BUY/SELL or
     CONSOLIDATION_INCLINED_BUY/SELL — NOT from any bullish/bearish candle
  3. Liquidity run entry: enter at candle B close (the wick+turn candle)
     — no need to wait for candle C
  4. Consolidation inclined: second candle must not wick near first candle's
     opposite extreme (confirms directional intent inside consolidation)

States:
  TREND_BUY                   — close > prev high
  TREND_SELL                  — close < prev low
  CONSOLIDATION               — neither above high nor below low
  CONSOLIDATION_INCLINED_BUY  — inside consolidation, internal candles trending up
  CONSOLIDATION_INCLINED_SELL — inside consolidation, internal candles trending down
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


# ── Enums ─────────────────────────────────────────────────────────────────────

class MarketState(Enum):
    UNDEFINED                   = "UNDEFINED"
    TREND_BUY                   = "TREND_BUY"
    TREND_SELL                  = "TREND_SELL"
    CONSOLIDATION               = "CONSOLIDATION"
    CONSOLIDATION_INCLINED_BUY  = "CONSOLIDATION_INCLINED_BUY"
    CONSOLIDATION_INCLINED_SELL = "CONSOLIDATION_INCLINED_SELL"


class ChangeOfFlow(Enum):
    NONE    = "NONE"
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class LiquidityLevel:
    price:      float
    level_type: str   # "bullish" or "bearish"
    source:     str   # "trend_low", "trend_high", "inclined_buy_low", "inclined_sell_high"
    timestamp:  Optional[pd.Timestamp] = None
    swept:      bool = False


@dataclass
class FVG:
    fvg_type:  str
    high:      float
    low:       float
    timestamp: Optional[pd.Timestamp] = None
    filled:    bool = False


@dataclass
class TimeframeState:
    state:              MarketState  = MarketState.UNDEFINED
    change_of_flow:     ChangeOfFlow = ChangeOfFlow.NONE
    cof_confirmed:      bool         = False
    cof_candle_high:    Optional[float] = None
    cof_candle_low:     Optional[float] = None

    # Consolidation boundaries
    # HIGH = high of the last trending candle (candle B in spec)
    # LOW  = low of the first non-trending candle (candle C in spec)
    consol_high:               Optional[float] = None
    consol_low:                Optional[float] = None
    consol_incline_count_buy:  int = 0
    consol_incline_count_sell: int = 0

    # Liquidity levels — only from trending/inclined candles
    liquidity_levels:    List[LiquidityLevel] = field(default_factory=list)

    # Liquidity run — detected on the CURRENT candle (candle B)
    # Enter at candle B close — no need to wait for candle C
    liquidity_run:       bool = False
    liq_run_candle_high: Optional[float] = None
    liq_run_candle_low:  Optional[float] = None
    liq_run_direction:   int = 0   # 1=bullish run (buy), -1=bearish run (sell)
    liq_run_bar_time:    Optional[object] = None   # timestamp of the liq-run candle

    # Intra-bar liq-run — detected on the LIVE (still-forming) bias TF candle
    # Set when live candle has wicked beyond prev candle extreme but NOT yet closed back
    # Used by M1 to start watching entry TF immediately
    live_liq_run:          bool = False
    live_liq_run_direction: int = 0   # 1=bullish sweep, -1=bearish sweep

    # FVGs
    fvgs: List[FVG] = field(default_factory=list)

    # Retracement levels (Core Truth #1)
    fifty_pct:           Optional[float] = None
    sixty_one_eight:     Optional[float] = None
    seventy_eight_six:   Optional[float] = None

    # Last bar reference
    last_bar_high:  Optional[float] = None
    last_bar_low:   Optional[float] = None
    last_bar_close: Optional[float] = None
    last_bar_open:  Optional[float] = None

    # The last trending candle (used for consolidation boundary)
    last_trend_candle_high: Optional[float] = None
    last_trend_candle_low:  Optional[float] = None


# ── Market State Analyser ─────────────────────────────────────────────────────

class MarketStateAnalyser:
    """
    Processes OHLC bars and maintains market state for a single timeframe.
    Fractal — same logic at every timeframe.
    """

    # Minimum consecutive inclined candles before state changes
    INCLINE_THRESHOLD = 2

    def __init__(self, timeframe_label: str = ""):
        self.tf    = timeframe_label
        self.state = TimeframeState()

    def update(self, bars: pd.DataFrame) -> TimeframeState:
        if len(bars) < 3:
            return self.state

        n  = bars.iloc[-1]   # current (just closed) — candle C in spec
        n1 = bars.iloc[-2]   # previous — candle B in spec
        n2 = bars.iloc[-3]   # two bars ago — candle A in spec

        # Reset liquidity run each bar (it's a per-bar detection)
        self.state.liquidity_run     = False
        self.state.liq_run_direction = 0

        self._update_market_state(n, n1, n2)
        self._update_consolidation_incline(n, n1)
        self._update_liquidity_levels(n1)
        self._update_liquidity_run(n, n1)
        self._update_change_of_flow(n, n1)
        self._update_fvg(n2, n1, n)           # FVG before CoF confirmation
        self._update_cof_confirmation(n, n1)   # so FVG from this bar can confirm CoF
        self._update_retracement_levels(n1)

        self.state.last_bar_high  = float(n["high"])
        self.state.last_bar_low   = float(n["low"])
        self.state.last_bar_close = float(n["close"])
        self.state.last_bar_open  = float(n["open"])

        logger.debug(
            f"[{self.tf}] {self.state.state.value} | "
            f"LiqRun={self.state.liquidity_run}({self.state.liq_run_direction}) | "
            f"CoF={self.state.change_of_flow.value}"
        )
        return self.state

    # ── Market State ──────────────────────────────────────────────────────────

    def _update_market_state(
        self, n: pd.Series, n1: pd.Series, n2: pd.Series
    ) -> None:
        close     = float(n["close"])
        prev_high = float(n1["high"])
        prev_low  = float(n1["low"])
        current   = self.state.state

        # ── TREND_BUY: close above previous candle's high ─────────────────
        if close > prev_high:
            if current != MarketState.TREND_BUY:
                logger.debug(f"[{self.tf}] → TREND_BUY")
            self.state.state = MarketState.TREND_BUY
            # Store this trending candle for consolidation boundary
            self.state.last_trend_candle_high = float(n["high"])
            self.state.last_trend_candle_low  = float(n["low"])
            self._reset_consolidation()
            return

        # ── TREND_SELL: close below previous candle's low ─────────────────
        if close < prev_low:
            if current != MarketState.TREND_SELL:
                logger.debug(f"[{self.tf}] → TREND_SELL")
            self.state.state = MarketState.TREND_SELL
            self.state.last_trend_candle_high = float(n["high"])
            self.state.last_trend_candle_low  = float(n["low"])
            self._reset_consolidation()
            return

        # ── CONSOLIDATION: neither above high nor below low ───────────────
        if current in (MarketState.TREND_BUY, MarketState.TREND_SELL, MarketState.UNDEFINED):
            bar_high = float(n["high"])
            bar_low  = float(n["low"])

            # Check if structurally inclined before defaulting to plain consolidation
            # CONSOLIDATION_INCLINED_BUY: higher high AND higher low vs previous candle
            if bar_high > float(n1["high"]) and bar_low > float(n1["low"]):
                if current in (MarketState.TREND_BUY, MarketState.UNDEFINED):
                    logger.debug(f"[{self.tf}] → CONSOLIDATION_INCLINED_BUY (structural: HH+HL)")
                    self.state.state = MarketState.CONSOLIDATION_INCLINED_BUY
                    # consol_high: take the higher of current vs existing
                    self.state.consol_high = max(bar_high,
                                                 self.state.consol_high or bar_high)
                    # consol_low: preserve existing low if already set (never raise it)
                    if self.state.consol_low is None:
                        self.state.consol_low = bar_low
                    # else: keep existing consol_low — it's the floor of the consolidation
                    self.state.consol_incline_count_buy  = 1
                    self.state.consol_incline_count_sell = 0
                    return

            # CONSOLIDATION_INCLINED_SELL: lower low AND lower high vs previous candle
            elif bar_low < float(n1["low"]) and bar_high < float(n1["high"]):
                if current in (MarketState.TREND_SELL, MarketState.UNDEFINED):
                    logger.debug(f"[{self.tf}] → CONSOLIDATION_INCLINED_SELL (structural: LL+LH)")
                    self.state.state = MarketState.CONSOLIDATION_INCLINED_SELL
                    # consol_low: take the lower of current vs existing
                    self.state.consol_low = min(bar_low,
                                                self.state.consol_low or bar_low)
                    # consol_high: preserve existing high if already set (never lower it)
                    if self.state.consol_high is None:
                        self.state.consol_high = bar_high
                    self.state.consol_incline_count_buy  = 0
                    self.state.consol_incline_count_sell = 1
                    return

            # Plain consolidation — no structural incline
            logger.debug(f"[{self.tf}] → CONSOLIDATION (new)")
            self.state.state = MarketState.CONSOLIDATION

            # Consolidation HIGH = high of the LAST TRENDING candle (n1 = candle B)
            # Consolidation LOW  = low of THIS candle (n = candle C, first non-trending)
            self.state.consol_high = float(n1["high"])  # candle B high
            self.state.consol_low  = float(n["low"])    # candle C low
            self.state.consol_incline_count_buy  = 0
            self.state.consol_incline_count_sell = 0
            return

        # ── Consolidation boundary management ─────────────────────────────
        # Wick beyond boundary but no close beyond → update boundary
        if self.state.state in (
            MarketState.CONSOLIDATION,
            MarketState.CONSOLIDATION_INCLINED_BUY,
            MarketState.CONSOLIDATION_INCLINED_SELL,
        ):
            bar_high = float(n["high"])
            bar_low  = float(n["low"])

            if self.state.consol_high is not None and bar_high > self.state.consol_high:
                if close <= self.state.consol_high:
                    self.state.consol_high = bar_high  # wick extends high boundary

            if self.state.consol_low is not None and bar_low < self.state.consol_low:
                if close >= self.state.consol_low:
                    self.state.consol_low = bar_low    # wick extends low boundary

    def _reset_consolidation(self) -> None:
        self.state.consol_high               = None
        self.state.consol_low                = None
        self.state.consol_incline_count_buy  = 0
        self.state.consol_incline_count_sell = 0

    # ── Consolidation Incline ─────────────────────────────────────────────────

    def _update_consolidation_incline(self, n: pd.Series, n1: pd.Series) -> None:
        """
        Detects CONSOLIDATION_INCLINED_BUY / SELL based on STRUCTURE not close direction.

        INCLINED_BUY condition (single candle sufficient):
          - High > previous candle's high (higher high)
          - Low  > previous candle's low  (higher low)
          → Close direction (bullish/bearish body) is irrelevant
          → Structure preserved = still inclined to buy

        INCLINED_SELL condition:
          - Low  < previous candle's low  (lower low)
          - High < previous candle's high (lower high)
          → Close direction irrelevant

        Applies when already in any consolidation state.
        Also applies when transitioning from TREND states (handled in _update_market_state).
        """
        if self.state.state not in (
            MarketState.CONSOLIDATION,
            MarketState.CONSOLIDATION_INCLINED_BUY,
            MarketState.CONSOLIDATION_INCLINED_SELL,
        ):
            return

        high      = float(n["high"])
        low       = float(n["low"])
        prev_high = float(n1["high"])
        prev_low  = float(n1["low"])

        # Must still be inside consolidation boundaries (close check)
        close = float(n["close"])
        if self.state.consol_high and close > self.state.consol_high:
            return
        if self.state.consol_low and close < self.state.consol_low:
            return

        # Inclined to Buy: higher high AND higher low (structural)
        if high > prev_high and low > prev_low:
            self.state.consol_incline_count_buy  += 1
            self.state.consol_incline_count_sell  = 0

        # Inclined to Sell: lower low AND lower high (structural)
        elif low < prev_low and high < prev_high:
            self.state.consol_incline_count_sell += 1
            self.state.consol_incline_count_buy   = 0

        else:
            # Neither — reset both counts (mixed structure)
            self.state.consol_incline_count_buy  = 0
            self.state.consol_incline_count_sell = 0

        # Single candle is sufficient to establish incline (threshold = 1)
        if self.state.consol_incline_count_buy >= 1:
            if self.state.state != MarketState.CONSOLIDATION_INCLINED_BUY:
                logger.debug(f"[{self.tf}] → CONSOLIDATION_INCLINED_BUY (HH+HL)")
            self.state.state = MarketState.CONSOLIDATION_INCLINED_BUY

        elif self.state.consol_incline_count_sell >= 1:
            if self.state.state != MarketState.CONSOLIDATION_INCLINED_SELL:
                logger.debug(f"[{self.tf}] → CONSOLIDATION_INCLINED_SELL (LL+LH)")
            self.state.state = MarketState.CONSOLIDATION_INCLINED_SELL

    # ── Liquidity Levels ──────────────────────────────────────────────────────

    def _update_liquidity_levels(self, n1: pd.Series) -> None:
        """
        CORRECTED per PDF:
        Liquidity levels ONLY come from trending or inclined candles.
        NOT from every bullish/bearish candle.

        Bullish liquidity level = LOW of a TREND_BUY or CONSOLIDATION_INCLINED_BUY candle
        Bearish liquidity level = HIGH of a TREND_SELL or CONSOLIDATION_INCLINED_SELL candle
        """
        ts = n1.get("timestamp", None)

        # Only add liquidity levels when in trending or inclined states
        if self.state.state in (MarketState.TREND_BUY, MarketState.CONSOLIDATION_INCLINED_BUY):
            # Bullish liquidity: low of this trending/inclined candle
            self.state.liquidity_levels.append(LiquidityLevel(
                price      = float(n1["low"]),
                level_type = "bullish",
                source     = "trend_low" if self.state.state == MarketState.TREND_BUY
                             else "inclined_buy_low",
                timestamp  = ts,
            ))

        elif self.state.state in (MarketState.TREND_SELL, MarketState.CONSOLIDATION_INCLINED_SELL):
            # Bearish liquidity: high of this trending/inclined candle
            self.state.liquidity_levels.append(LiquidityLevel(
                price      = float(n1["high"]),
                level_type = "bearish",
                source     = "trend_high" if self.state.state == MarketState.TREND_SELL
                             else "inclined_sell_high",
                timestamp  = ts,
            ))

        # Keep last 20 levels
        self.state.liquidity_levels = self.state.liquidity_levels[-20:]

    # ── Liquidity Run ─────────────────────────────────────────────────────────

    def _update_liquidity_run(self, n: pd.Series, n1: pd.Series) -> None:
        """
        Liquidity run ONLY valid when state is TREND or CONSOLIDATION_INCLINED.

        Bullish liq run (buy mode):
          We are in TREND_BUY or CONSOLIDATION_INCLINED_BUY
          Current candle (n) wicks BELOW previous candle's low (n1.low)
          BUT closes BACK ABOVE n1.low
          → Enter BUY at this candle's close (candle B in spec)

        Bearish liq run (sell mode):
          We are in TREND_SELL or CONSOLIDATION_INCLINED_SELL
          Current candle (n) wicks ABOVE previous candle's high (n1.high)
          BUT closes BACK BELOW n1.high
          → Enter SELL at this candle's close (candle B in spec)
        """
        close     = float(n["close"])
        low       = float(n["low"])
        high      = float(n["high"])
        prev_high = float(n1["high"])
        prev_low  = float(n1["low"])

        # Bullish liquidity run
        if self.state.state in (
            MarketState.TREND_BUY,
            MarketState.CONSOLIDATION_INCLINED_BUY,
        ):
            if low < prev_low and close > prev_low:
                self.state.liquidity_run       = True
                self.state.liq_run_direction   = 1   # BUY
                self.state.liq_run_candle_high = float(n["high"])
                self.state.liq_run_candle_low  = float(n["low"])
                self.state.liq_run_bar_time    = n.get("timestamp", None)
                logger.debug(
                    f"[{self.tf}] BULLISH LiqRun: wick below {prev_low:.5f}, "
                    f"close={close:.5f} — BUY at close"
                )
                # Mark the swept liquidity level
                for lvl in self.state.liquidity_levels:
                    if not lvl.swept and lvl.level_type == "bullish" and abs(lvl.price - prev_low) < prev_low * 0.001:
                        lvl.swept = True

        # Bearish liquidity run
        elif self.state.state in (
            MarketState.TREND_SELL,
            MarketState.CONSOLIDATION_INCLINED_SELL,
        ):
            if high > prev_high and close < prev_high:
                self.state.liquidity_run       = True
                self.state.liq_run_direction   = -1  # SELL
                self.state.liq_run_candle_high = float(n["high"])
                self.state.liq_run_candle_low  = float(n["low"])
                self.state.liq_run_bar_time    = n.get("timestamp", None)
                logger.debug(
                    f"[{self.tf}] BEARISH LiqRun: wick above {prev_high:.5f}, "
                    f"close={close:.5f} — SELL at close"
                )
                for lvl in self.state.liquidity_levels:
                    if not lvl.swept and lvl.level_type == "bearish" and abs(lvl.price - prev_high) < prev_high * 0.001:
                        lvl.swept = True

    # ── Change of Flow ────────────────────────────────────────────────────────

    def _update_change_of_flow(self, n: pd.Series, n1: pd.Series) -> None:
        """
        CoF per PDF: immediate direction change without consolidation.
        Close below previous bullish candle low (or inclined buy candle low) → bearish CoF
        Close above previous bearish candle low (or inclined sell candle high) → bullish CoF
        """
        close      = float(n["close"])
        prev_high  = float(n1["high"])
        prev_low   = float(n1["low"])
        prev_state = self.state.state

        if (prev_state in (MarketState.TREND_BUY, MarketState.CONSOLIDATION_INCLINED_BUY)
                and close < prev_low):
            logger.debug(f"[{self.tf}] CoF → BEARISH")
            self.state.change_of_flow  = ChangeOfFlow.BEARISH
            self.state.cof_confirmed   = False
            self.state.cof_candle_high = float(n["high"])
            self.state.cof_candle_low  = float(n["low"])

        elif (prev_state in (MarketState.TREND_SELL, MarketState.CONSOLIDATION_INCLINED_SELL)
                and close > prev_high):
            logger.debug(f"[{self.tf}] CoF → BULLISH")
            self.state.change_of_flow  = ChangeOfFlow.BULLISH
            self.state.cof_confirmed   = False
            self.state.cof_candle_high = float(n["high"])
            self.state.cof_candle_low  = float(n["low"])

    def _update_cof_confirmation(self, n: pd.Series, n1: pd.Series) -> None:
        """
        Confirm CoF on the bar AFTER the CoF candle.

        CoF is set when bar n1 (previous bar) closes against the prior trend.
        Confirmation is when the CURRENT bar n:
          A. Closes beyond the CoF candle (n1) extreme — i.e. close < n1.low (bearish)
             or close > n1.high (bullish)
          B. OR creates an FVG in the CoF direction
        """
        if self.state.change_of_flow == ChangeOfFlow.NONE:
            return
        if self.state.cof_confirmed:
            return
        if self.state.cof_candle_high is None or self.state.cof_candle_low is None:
            return

        close       = float(n["close"])
        recent_fvgs = [f for f in self.state.fvgs if not f.filled]

        if self.state.change_of_flow == ChangeOfFlow.BEARISH:
            bearish_fvg = any(f.fvg_type == "bearish" for f in recent_fvgs)
            # Confirmed: current bar closes below CoF candle's low OR bearish FVG exists
            if close < self.state.cof_candle_low or bearish_fvg:
                logger.debug(f"[{self.tf}] CoF BEARISH confirmed")
                self.state.cof_confirmed = True

        elif self.state.change_of_flow == ChangeOfFlow.BULLISH:
            bullish_fvg = any(f.fvg_type == "bullish" for f in recent_fvgs)
            # Confirmed: current bar closes above CoF candle's high OR bullish FVG exists
            if close > self.state.cof_candle_high or bullish_fvg:
                logger.debug(f"[{self.tf}] CoF BULLISH confirmed")
                self.state.cof_confirmed = True

    # ── Fair Value Gap ────────────────────────────────────────────────────────

    def _update_fvg(self, a: pd.Series, b: pd.Series, c: pd.Series) -> None:
        """Bullish FVG: low(C) > high(A). Bearish FVG: high(C) < low(A)."""
        high_a = float(a["high"])
        low_a  = float(a["low"])
        high_c = float(c["high"])
        low_c  = float(c["low"])
        ts     = c.get("timestamp", None)

        if low_c > high_a:
            self.state.fvgs.append(FVG(fvg_type="bullish", high=low_c, low=high_a, timestamp=ts))
            logger.debug(f"[{self.tf}] Bullish FVG: {high_a:.5f}→{low_c:.5f}")
        elif high_c < low_a:
            self.state.fvgs.append(FVG(fvg_type="bearish", high=low_a, low=high_c, timestamp=ts))
            logger.debug(f"[{self.tf}] Bearish FVG: {high_c:.5f}→{low_a:.5f}")

        self.state.fvgs = self.state.fvgs[-10:]

        close = float(c["close"])
        for fvg in self.state.fvgs:
            if not fvg.filled:
                if fvg.fvg_type == "bullish" and close < fvg.low:
                    fvg.filled = True
                elif fvg.fvg_type == "bearish" and close > fvg.high:
                    fvg.filled = True

    # ── Retracement Levels (Core Truth #1) ───────────────────────────────────

    def _update_retracement_levels(self, n1: pd.Series) -> None:
        """50%, 61.8%, 78.6% of previous candle — valid when trending or inclined."""
        if self.state.state not in (
            MarketState.TREND_BUY,
            MarketState.TREND_SELL,
            MarketState.CONSOLIDATION_INCLINED_BUY,
            MarketState.CONSOLIDATION_INCLINED_SELL,
        ):
            self.state.fifty_pct         = None
            self.state.sixty_one_eight   = None
            self.state.seventy_eight_six = None
            return

        high = float(n1["high"])
        low  = float(n1["low"])
        rng  = high - low

        if self.state.state in (MarketState.TREND_BUY, MarketState.CONSOLIDATION_INCLINED_BUY):
            self.state.fifty_pct         = high - rng * 0.500
            self.state.sixty_one_eight   = high - rng * 0.618
            self.state.seventy_eight_six = high - rng * 0.786
        else:
            self.state.fifty_pct         = low + rng * 0.500
            self.state.sixty_one_eight   = low + rng * 0.618
            self.state.seventy_eight_six = low + rng * 0.786

    def update_live_candle(self, live_high: float, live_low: float) -> None:
        """
        Check the currently-forming (live) bias TF candle for an intra-bar
        liquidity run — used by M1 to start watching the entry TF immediately
        while the bias TF candle is still forming.

        Does NOT require the candle to have closed back — just checks if price
        has wicked beyond the previous candle's extreme while still in trend state.

        Called from the polling loop every cycle with the live candle's current H/L.
        """
        # Reset live flag each call — recalculated every poll cycle
        self.state.live_liq_run          = False
        self.state.live_liq_run_direction = 0

        if self.state.last_bar_high is None or self.state.last_bar_low is None:
            return

        prev_high = self.state.last_bar_high
        prev_low  = self.state.last_bar_low

        # Bullish intra-bar liq-run: live candle has wicked below prev bar's low
        if self.state.state in (
            MarketState.TREND_BUY,
            MarketState.CONSOLIDATION_INCLINED_BUY,
        ):
            if live_low < prev_low:
                self.state.live_liq_run          = True
                self.state.live_liq_run_direction = 1
                logger.debug(
                    f"[{self.tf}] LIVE BULLISH LIQ-RUN | "
                    f"live_low={live_low:.5f} < prev_low={prev_low:.5f}"
                )

        # Bearish intra-bar liq-run: live candle has wicked above prev bar's high
        elif self.state.state in (
            MarketState.TREND_SELL,
            MarketState.CONSOLIDATION_INCLINED_SELL,
        ):
            if live_high > prev_high:
                self.state.live_liq_run          = True
                self.state.live_liq_run_direction = -1
                logger.debug(
                    f"[{self.tf}] LIVE BEARISH LIQ-RUN | "
                    f"live_high={live_high:.5f} > prev_high={prev_high:.5f}"
                )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def get_active_fvgs(self, fvg_type: str = None) -> List[FVG]:
        fvgs = [f for f in self.state.fvgs if not f.filled]
        if fvg_type:
            fvgs = [f for f in fvgs if f.fvg_type == fvg_type]
        return fvgs

    def get_nearest_liquidity(self, level_type: str) -> Optional[LiquidityLevel]:
        levels = [l for l in self.state.liquidity_levels
                  if l.level_type == level_type and not l.swept]
        return levels[-1] if levels else None
