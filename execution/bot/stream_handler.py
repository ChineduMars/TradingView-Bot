"""
stream_handler.py
-----------------
Orchestrates the full strategy pipeline across ALL timeframe alignments.

Architecture:
  - Each symbol has a MarketStateAnalyser per timeframe (not just bias+entry).
  - On each new bar for a given timeframe, ALL alignment pairs that use that
    timeframe as their entry TF are evaluated.
  - Higher timeframe states cascade down: Monthly → Weekly → Daily → 4H → 1H → 15M
  - The signal engine receives the full alignment stack and picks the highest-
    priority valid entry model.

Currency Strength: CurrencyStrengthEngineV2 (price-action based) is the ONLY
CS engine. No fallback. All assets (forex, metals, crypto, indices, commodities)
use CS V2 for bias determination vs USD.

Alignment stack (all run simultaneously):
  MN1 → D1    Monthly bias  → Daily entry
  W1  → H4    Weekly bias   → 4H entry
  D1  → H1    Daily bias    → 1H entry
  H4  → M15   4H bias       → 15M entry
  H1  → M5    1H bias       → 5M entry
"""

import logging
from collections import deque
from typing import Dict, List, Optional, Tuple

import pandas as pd

from execution.bot import config
from execution.bot.trader import Trader
from execution.bot.utils import send_alert
from execution.bot.trade_logger import TradeLogger
from execution.bot.strategy.position_manager import PositionManager
from execution.bot.strategy.market_state import (
    MarketStateAnalyser, TimeframeState, MarketState, ChangeOfFlow
)
from execution.bot.strategy.currency_strength_v2 import CurrencyStrengthEngineV2
from execution.bot.strategy.session import SessionEngine
from execution.bot.strategy.signal_engine import SignalEngine, TradeSignal

logger = logging.getLogger(__name__)


class StreamHandler:
    def __init__(self, trader: Trader):
        self.trader = trader

        # ── Bar history: symbol → timeframe → deque ───────────────────────
        # For forex + metals: symbols are dynamic (built from CS rankings)
        # For crypto/indices: symbols are fixed from config
        self._bars: Dict[str, Dict[str, deque]] = {}
        self._last_bar_time: Dict[str, Dict[str, pd.Timestamp]] = {}
        self._analysers: Dict[str, Dict[str, MarketStateAnalyser]] = {}

        # Initialise with configured symbols + fixed indices + fixed commodities
        for sym in config.SYMBOLS:
            self._init_symbol(sym)

        # Indices are always monitored (fixed set, bias-only)
        for sym in config.INDICES_SYMBOLS:
            self._init_symbol(sym)

        # Commodities are always monitored (fixed set, bias-only)
        for sym in config.COMMODITIES_SYMBOLS:
            self._init_symbol(sym)

        # ── Currency Strength Engine V2 (price-action based — ALL assets) ─
        # This is the ONLY CS engine. No fallback. Used for forex, metals,
        # crypto, indices, and commodities (all scored vs USD).
        self._cs_engine_v2 = CurrencyStrengthEngineV2()
        # Track last V2 snapshot time per timeframe
        self._last_v2_snapshot_time: Dict[str, pd.Timestamp] = {}

        # ── ML confidence filter ──────────────────────────────────────────
        # Model trains daily from trade_log.csv but does NOT filter signals yet.
        # Once enough closed trades accumulate (200+), review model performance
        # and activate filtering by wiring predict() into _evaluate_alignment.
        # For now: rules-only entry, ML trains silently in background.
        self._ml_model = None  # not active yet
        self._last_ml_train_date: Optional[str] = None  # tracks last training date

        # ── Session Engine (per asset class) ──────────────────────────────
        # Each asset class has different 4H candle start times.
        # We keep one engine per asset class, not per symbol.
        from execution.bot.strategy.session import get_asset_class
        self._session_engines: Dict[str, "SessionEngine"] = {}
        for ac in ["forex", "metals", "commodities", "indices", "crypto"]:
            self._session_engines[ac] = SessionEngine(asset_class=ac)

        # Default session engine (forex) for backward compat
        self._session = self._session_engines["forex"]

        # ── Signal Engine ─────────────────────────────────────────────────
        self._signal_engine = SignalEngine()

        # ── Trade Logger ──────────────────────────────────────────────────
        self._trade_logger = TradeLogger()

        # ── Position Manager ──────────────────────────────────────────────
        self._position_manager = PositionManager()

        # ── Pending M2 limit orders ───────────────────────────────────────
        # {ticket: {"symbol": str, "bias_tf": str, "entry_tf": str, "bar_time": Timestamp}}
        # Cancelled when the candle they were placed on closes
        self._pending_m2_orders: Dict[int, dict] = {}

        # Track which liq-run events have already had an M2 placed
        # Key: (symbol, bias_tf, liq_run_high, liq_run_low) → True
        # Prevents re-placing M2 on the next bias TF candle after cancellation
        self._m2_liq_run_seen: Dict[tuple, bool] = {}

        # ── M1 Window 2 active flags ──────────────────────────────────────
        # Key: (symbol, bias_tf) → True when candle B closed with a liq-run
        # and candle C is now the live bias TF candle.
        # Cleared when: candle C closes on bias TF, OR a M1 trade executes.
        # One entry per liq-run event — flag clears immediately on trade.
        self._m1_window2_active: Dict[tuple, bool] = {}

        # ── M1 restart recovery active flags ──────────────────────────────
        # Separate from Window 0 and Window 2. Set on startup when the current
        # live bias candle has already swept liquidity before the restart.
        # Cleared when the live bias candle closes, a recovery trade executes,
        # or the recovered entry is judged stale.
        self._m1_restart_recovery_active: Dict[tuple, dict] = {}
        self._m1_restart_recovery_blocked: Dict[tuple, str] = {}

        # ── M4 restart recovery active flags ──────────────────────────────
        # H4→M15 only. Set on startup when C3 already ran C2 liquidity before
        # the restart and the M15 turn has not already been missed.
        self._m4_restart_recovery_active: Dict[tuple, dict] = {}
        self._m4_restart_recovery_blocked: Dict[tuple, str] = {}

        # ── M5 Window 2 active flags ──────────────────────────────────────
        # Key: (symbol, bias_tf) → True when C3 closed as consolidation
        # and C4 is now the live bias TF candle.
        # Cleared when: C4 closes, OR a M5 trade executes.
        # M7 restart recovery: current live bias candle has already reached
        # the 61.8% retracement level, but the entry TF turn is still fresh.
        self._m7_restart_recovery_active: Dict[tuple, dict] = {}
        self._m7_restart_recovery_blocked: Dict[tuple, str] = {}

        self._m5_window2_active: Dict[tuple, bool] = {}

        # Log active alignments
        alignment_str = " | ".join(
            f"{b}→{e}" for b, e in config.ACTIVE_ALIGNMENTS
        )
        logger.info(
            f"StreamHandler ready | symbols={config.SYMBOLS}\n"
            f"  Active alignments: {alignment_str}\n"
            f"  Lowest entry TF  : {config.LOWEST_ENTRY_TF}\n"
            f"  Poll interval    : {config.POLL_INTERVAL_SECONDS}s"
        )

    def _init_symbol(self, symbol: str) -> None:
        """Initialise bar history and analysers for a new symbol."""
        if symbol in self._bars:
            return  # already initialised
        self._bars[symbol] = {
            tf: deque(maxlen=config.FEATURE_WINDOW)
            for tf in config.REQUIRED_TIMEFRAMES
        }
        self._last_bar_time[symbol] = {}
        self._analysers[symbol] = {
            tf: MarketStateAnalyser(timeframe_label=f"{symbol}_{tf}")
            for tf in config.REQUIRED_TIMEFRAMES
        }
        logger.debug(f"Initialised symbol: {symbol}")

    # ── Seeding ───────────────────────────────────────────────────────────────

    def seed_bars(self, symbol: str, timeframe: str, historical_bars: list) -> None:
        """
        Seed bar history for a specific symbol + timeframe on startup.
        Also runs initial market state analysis.
        """
        if symbol not in self._bars or timeframe not in self._bars[symbol]:
            return

        for bar in historical_bars:
            self._bars[symbol][timeframe].append(bar)

        if historical_bars:
            self._last_bar_time[symbol][timeframe] = pd.Timestamp(
                historical_bars[-1]["timestamp"]
            )
            # Run initial state analysis
            df = self._to_df(list(self._bars[symbol][timeframe]))
            if len(df) >= 3:
                self._analysers[symbol][timeframe].update(df)

            logger.info(
                f"{symbol} [{timeframe}]: Seeded {len(historical_bars)} bars. "
                f"State={self._analysers[symbol][timeframe].state.state.value}"
            )

    def seed_session_bars(self, bars_4h: list, asset_class: str = "forex") -> None:
        """Seed 4H session candles on startup for a specific asset class."""
        df = self._to_df(bars_4h)
        engine = self._session_engines.get(asset_class, self._session_engines["forex"])
        engine.update(df)
        logger.info(f"Session candles seeded: {engine.summary()}")

    def add_forex_symbols(self, symbols: List[str], seeder_fn) -> List[str]:
        """
        Dynamically add forex symbols generated from CS rankings.
        Initialises bar history and seeds historical bars for each new symbol.

        Parameters
        ----------
        symbols    : List of canonical pair strings e.g. ["EURJPY", "GBPCAD"]
        seeder_fn  : Callable(symbol, tf) → list of bar dicts
                     (fetch_bars from main.py)

        Returns
        -------
        List of successfully added symbols.
        """
        added = []
        for sym in symbols:
            if sym not in self._bars:
                self._init_symbol(sym)
                # Seed historical bars for all required timeframes
                for tf in config.REQUIRED_TIMEFRAMES:
                    bars = seeder_fn(sym, tf)
                    if bars:
                        self.seed_bars(sym, tf, bars)
                added.append(sym)
                logger.info(f"Added forex symbol: {sym}")
        return added

    def get_active_symbols(self) -> List[str]:
        """Return all currently monitored symbols."""
        return list(self._bars.keys())

    def _add_m6_cross_pair_context(
        self,
        all_states: Dict[str, TimeframeState],
        all_bars:   Dict[str, list],
        bias_tf:    str,
        entry_tf:   str,
    ) -> Tuple[Dict[str, TimeframeState], Dict[str, list]]:
        """
        Overlay M6's cross-pair view onto the normal timeframe-keyed context.

        Most models expect:
          all_states["D1"], all_bars["H1"], ...

        M6 additionally expects:
          all_states["EURUSD"] = EURUSD bias-TF state, for live liq-run checks
          all_bars["EURUSD"]   = EURUSD entry-TF bars, for majority momentum

        Keep both shapes in the same dicts so existing model code can stay
        unchanged and only M6 consumes the pair keys.
        """
        if (bias_tf, entry_tf) not in (("D1", "H1"), ("W1", "H4")):
            return all_states, all_bars

        m6_states = dict(all_states)
        m6_bars = dict(all_bars)

        for pair in config.FOREX_ALL_PAIRS:
            pair_analysers = self._analysers.get(pair, {})
            pair_bars = self._bars.get(pair, {})

            analyser = pair_analysers.get(bias_tf)
            if analyser is not None:
                m6_states[pair] = analyser.state

            bars = pair_bars.get(entry_tf)
            if bars:
                m6_bars[pair] = list(bars)

        return m6_states, m6_bars

    def update_forex_pairs(self, new_symbols: List[str], seeder_fn) -> None:
        """
        Refresh the forex pair list when CS rankings change.
        Adds new pairs, logs removed ones (keeps their history for now).
        """
        current = set(self.get_active_symbols())
        new_set = set(new_symbols)

        to_add = new_set - current
        if to_add:
            self.add_forex_symbols(list(to_add), seeder_fn)

        to_remove = current - new_set - set(config.SYMBOLS)  # keep fixed symbols
        if to_remove:
            logger.info(
                f"Forex pairs no longer in CS valid set (keeping history): {to_remove}"
            )

    def add_metals_symbols(self, symbols: List[str], seeder_fn) -> List[str]:
        """
        Dynamically add metals symbols generated from CS rankings.
        Same pattern as add_forex_symbols.
        """
        added = []
        for sym in symbols:
            if sym not in self._bars:
                self._init_symbol(sym)
                for tf in config.REQUIRED_TIMEFRAMES:
                    bars = seeder_fn(sym, tf)
                    if bars:
                        self.seed_bars(sym, tf, bars)
                added.append(sym)
                logger.info(f"Added metals symbol: {sym}")
        return added

    def update_metals_pairs(self, new_symbols: List[str], seeder_fn) -> None:
        """Refresh the metals pair list when CS rankings change."""
        current = set(self.get_active_symbols())
        new_set = set(new_symbols)
        to_add  = new_set - current
        if to_add:
            self.add_metals_symbols(list(to_add), seeder_fn)
        to_remove = current - new_set - set(config.SYMBOLS)
        if to_remove:
            logger.info(
                f"Metals pairs no longer in CS valid set (keeping history): {to_remove}"
            )

    def add_crypto_symbols(self, symbols: List[str], seeder_fn) -> List[str]:
        """
        Dynamically add crypto symbols generated from CS rankings.
        Same pattern as add_forex_symbols and add_metals_symbols.
        """
        added = []
        for sym in symbols:
            if sym not in self._bars:
                self._init_symbol(sym)
                for tf in config.REQUIRED_TIMEFRAMES:
                    bars = seeder_fn(sym, tf)
                    if bars:
                        self.seed_bars(sym, tf, bars)
                added.append(sym)
                logger.info(f"Added crypto symbol: {sym}")
        return added

    def update_crypto_pairs(self, new_symbols: List[str], seeder_fn) -> None:
        """Refresh the crypto pair list when CS rankings change."""
        current = set(self.get_active_symbols())
        new_set = set(new_symbols)
        to_add  = new_set - current
        if to_add:
            self.add_crypto_symbols(list(to_add), seeder_fn)
        to_remove = current - new_set - set(config.SYMBOLS)
        if to_remove:
            logger.info(
                f"Crypto pairs no longer in CS valid set (keeping history): {to_remove}"
            )

    # ── Live updates ──────────────────────────────────────────────────────────

    def on_new_bar(self, symbol: str, timeframe: str, bar: dict) -> None:
        """
        Called by main.py when a new completed bar is detected for any timeframe.
        Updates state for that timeframe, then evaluates all alignment pairs
        where this timeframe is the entry TF.
        """
        if symbol not in self._bars or timeframe not in self._bars[symbol]:
            return

        bar_time  = pd.Timestamp(bar["timestamp"])
        last_seen = self._last_bar_time[symbol].get(timeframe)

        if last_seen is not None and bar_time <= last_seen:
            return  # Already processed

        # Store bar and update state
        self._bars[symbol][timeframe].append(bar)
        self._last_bar_time[symbol][timeframe] = bar_time

        df = self._to_df(list(self._bars[symbol][timeframe]))
        if len(df) >= 3:
            self._analysers[symbol][timeframe].update(df)

        logger.debug(
            f"NEW BAR [{timeframe}] | {symbol} | {bar_time} | "
            f"C={bar['close']:.5f} | "
            f"state={self._analysers[symbol][timeframe].state.state.value}"
        )

        # Update open trade TP tracking with latest close price
        current_price = float(bar["close"])
        for pos in self.trader.get_all_positions():
            if pos.get("canonical") == symbol:
                self._trade_logger.update_open_trade(pos["ticket"], current_price)

        # Cancel any pending M2 limit orders for this symbol+bias_tf.
        # M2 limit orders expire when the BIAS TF candle C closes —
        # i.e. the first new bias TF bar AFTER the bar where the order was placed.
        # We cancel when we see a new bias TF bar whose timestamp is AFTER
        # the bar_time recorded when the order was placed.
        to_cancel = [
            ticket for ticket, info in self._pending_m2_orders.items()
            if (info["symbol"] == symbol
                and info["bias_tf"] == timeframe
                and bar_time > info["bar_time"])  # new bar after placement bar = candle C closed
        ]
        for ticket in to_cancel:
            logger.info(
                f"M2 limit order expired (bias TF [{timeframe}] candle C closed) | "
                f"{symbol} | ticket={ticket}"
            )
            self.trader.cancel_order(ticket)
            self._pending_m2_orders.pop(ticket, None)

        # If a new liq-run is detected on this bias TF, clear old M2 fingerprints
        # ONLY if the fingerprint is from a DIFFERENT liq-run (different bar).
        # Do NOT clear fingerprints from the current candle — this prevents
        # re-placing the same M2 when liquidity_run fires multiple times
        # on the same bar (e.g. re-processing) or after MT5 rejects an order.
        analyser = self._analysers.get(symbol, {}).get(timeframe)
        if analyser and analyser.state.liquidity_run and analyser.state.liq_run_bar_time:
            # Only clear fingerprints from bars BEFORE the current liq-run bar
            cur_liq_ts = analyser.state.liq_run_bar_time
            stale_keys = []
            for k in list(self._m2_liq_run_seen.keys()):
                if k[0] == symbol and k[1] == timeframe:
                    # Check if this fingerprint is from a different (older) liq-run
                    # by comparing the stored limit price vs current liq-run candle
                    # If liq-run candle is genuinely new (different timestamp), clear it
                    stored_limit = k[2]   # round(signal.limit_price, 6)
                    cur_high = analyser.state.liq_run_candle_high or 0.0
                    cur_low  = analyser.state.liq_run_candle_low  or 0.0
                    # New liq-run → different candle → 61.8% level will differ
                    # Rough check: if limit price is outside current liq-run range, it's stale
                    if cur_high > 0 and cur_low > 0:
                        if stored_limit < cur_low or stored_limit > cur_high:
                            stale_keys.append(k)
            for k in stale_keys:
                del self._m2_liq_run_seen[k]

        # Update session engine if this is a 4H bar — use asset-class-specific engine
        if timeframe == "H4":
            from execution.bot.strategy.session import get_asset_class
            ac = get_asset_class(symbol)
            self._session_engines[ac].update(df.tail(1))
            # Keep default forex session in sync if this is a forex symbol
            if ac == "forex":
                self._session = self._session_engines["forex"]

        # ── M1 Window 2: arm/expire on bias TF bar closes ────────────────
        # When a bias TF bar closes with a liq-run → arm Window 2 for candle C.
        # When the NEXT bias TF bar closes → candle C has closed → expire.
        bias_tfs = [b for b, e in config.ACTIVE_ALIGNMENTS]
        if timeframe in bias_tfs:
            key      = (symbol, timeframe)
            analyser = self._analysers.get(symbol, {}).get(timeframe)

            if analyser is not None:
                # If Window 2 was already armed from the previous bias bar → expire it
                # (a new bias TF bar just closed = candle C has closed)
                if self._m1_window2_active.get(key):
                    logger.debug(
                        f"M1 W2 expired (candle C closed) | {symbol} [{timeframe}]"
                    )
                    self._m1_window2_active.pop(key, None)

                if self._m1_restart_recovery_active.get(key):
                    logger.debug(
                        f"M1 restart recovery expired (bias candle closed) | "
                        f"{symbol} [{timeframe}]"
                    )
                    self._m1_restart_recovery_active.pop(key, None)
                self._m1_restart_recovery_blocked.pop(key, None)

                if timeframe == "H4":
                    if self._m4_restart_recovery_active.get(key):
                        logger.debug(
                            f"M4 restart recovery expired (H4 candle closed) | {symbol}"
                        )
                        self._m4_restart_recovery_active.pop(key, None)
                    self._m4_restart_recovery_blocked.pop(key, None)

                if self._m7_restart_recovery_active.get(key):
                    logger.debug(
                        f"M7 restart recovery expired (bias candle closed) | "
                        f"{symbol} [{timeframe}]"
                    )
                    self._m7_restart_recovery_active.pop(key, None)
                self._m7_restart_recovery_blocked.pop(key, None)

                # Arm Window 2 if this bar closed with a confirmed liq-run
                # Also evaluate M2 immediately — candle B just closed, candle C is now live
                if analyser.state.liquidity_run:
                    # ── Arm M1 Window 2 ───────────────────────────────────
                    self._m1_window2_active[key] = True
                    logger.info(
                        f"M1 W2 armed | {symbol} [{timeframe}] | "
                        f"Candle B liq-run confirmed — watching entry TF during candle C"
                    )

                    # ── Evaluate M2 immediately ───────────────────────────
                    # Candle B just closed with liq-run. Candle C is now live.
                    # M2-B → market order if B already at 61.8%
                    # M2-A → limit order placed now, expires when candle C closes
                    for _bias_tf, _entry_tf in config.ACTIVE_ALIGNMENTS:
                        if _bias_tf == timeframe:
                            self._evaluate_alignment(
                                symbol, _bias_tf, _entry_tf, bar,
                                called_from_bias_tf=True
                            )

                # ── Evaluate M3 on every bias TF bar close ────────────────
                # M3 checks if C1+C2 were directional and C3 (this bar) failed
                # to reach C2's extreme — if so, enter immediately at C3 close.
                self._evaluate_m3(symbol, timeframe, bar)

                # ── M5 Window 2: arm/expire ───────────────────────────────
                # M5 is H4→M15 ONLY. Only arm when timeframe == "H4".
                m5_key = (symbol, timeframe)
                if self._m5_window2_active.get(m5_key):
                    logger.debug(
                        f"M5 W2 expired (C4 closed) | {symbol} [{timeframe}]"
                    )
                    self._m5_window2_active.pop(m5_key, None)

                # Arm if this H4 bar closed as consolidation (M5 is H4 only)
                if timeframe == "H4" and analyser.state.state in (
                    MarketState.CONSOLIDATION,
                    MarketState.CONSOLIDATION_INCLINED_BUY,
                    MarketState.CONSOLIDATION_INCLINED_SELL,
                ):
                    # Confirm C1 and C2 also consolidated (session candles present)
                    from execution.bot.strategy.session import get_asset_class
                    ac     = get_asset_class(symbol)
                    sess   = self._session_engines.get(ac, self._session_engines["forex"])
                    c1     = sess.get_candle(1)
                    c2     = sess.get_candle(2)
                    if c1 and c2:
                        self._m5_window2_active[m5_key] = True
                        logger.info(
                            f"M5 W2 armed | {symbol} [{timeframe}] | "
                            f"C3 closed as consolidation — watching 15M during C4"
                        )

        # ── CS V2 snapshot at each bias TF candle open (all assets) ────────
        # Compute price-action based CS snapshot at the open of each bias TF.
        # All assets use CS V2 scored vs USD.
        bias_timeframes = [b for b, e in config.ACTIVE_ALIGNMENTS]
        if timeframe in bias_timeframes:
            last_v2 = self._last_v2_snapshot_time.get(timeframe)
            if last_v2 is None or bar_time > last_v2:
                self._compute_v2_snapshot(timeframe, bar_time)

        # ── Evaluate alignments where this TF is the ENTRY TF ────────────
        for bias_tf, entry_tf in config.ACTIVE_ALIGNMENTS:
            if entry_tf == timeframe:
                self._evaluate_alignment(symbol, bias_tf, entry_tf, bar)

                # ── M1 Window 2: check on every entry TF bar close ────────
                # While candle C is live on the bias TF, check M1 triggers
                # on each entry TF bar that closes during that window.
                w2_key = (symbol, bias_tf)
                if self._m1_window2_active.get(w2_key):
                    self._evaluate_m1_window2(symbol, bias_tf, entry_tf, bar)

                recovery_key = (symbol, bias_tf)
                if self._m1_restart_recovery_active.get(recovery_key):
                    self._evaluate_m1_restart_recovery(symbol, bias_tf, entry_tf, bar)

                m4_recovery_key = (symbol, bias_tf)
                if (bias_tf, entry_tf) == ("H4", "M15") and self._m4_restart_recovery_active.get(m4_recovery_key):
                    self._evaluate_m4_restart_recovery(symbol, bias_tf, entry_tf, bar)

                # ── M2 limit order status log ─────────────────────────────
                # If a pending M2 limit order exists for this symbol+bias_tf,
                # log its status on every entry TF bar close so you can see
                # the bot is watching for the 61.8% fill.
                m7_recovery_key = (symbol, bias_tf)
                if self._m7_restart_recovery_active.get(m7_recovery_key):
                    self._evaluate_m7_restart_recovery(symbol, bias_tf, entry_tf, bar)

                pending_m2 = [
                    (t, info) for t, info in self._pending_m2_orders.items()
                    if info["symbol"] == symbol and info["bias_tf"] == bias_tf
                ]
                for ticket, info in pending_m2:
                    sig = info.get("signal")
                    if sig:
                        logger.info(
                            f"M2 LIMIT LIVE [{bias_tf}->{entry_tf}] | {symbol} | "
                            f"{'BUY' if sig.direction==1 else 'SELL'} | "
                            f"limit={sig.limit_price:.5f} | "
                            f"current={float(bar['close']):.5f} | "
                            f"ticket={ticket} | waiting for fill"
                        )

                # ── M5 Window 2: check on every entry TF bar close ────────
                # While C4 is live on H4, check M5 15M triggers.
                m5_key = (symbol, bias_tf)
                if self._m5_window2_active.get(m5_key):
                    self._evaluate_m5_window2(symbol, bias_tf, entry_tf, bar)

    def _evaluate_alignment(
        self,
        symbol:              str,
        bias_tf:             str,
        entry_tf:            str,
        latest_bar:          dict,
        called_from_bias_tf: bool = False,
    ) -> None:
        """Run the full signal pipeline for one bias→entry alignment pair."""
        current_price = float(latest_bar["close"])
        current_time  = pd.Timestamp(latest_bar["timestamp"])

        # ── CS V2 Tradeable Gate ──────────────────────────────────────────
        # Each bias TF has its own independent tradeable list.
        # The bot ONLY evaluates setups on symbols in that list.
        # Cascading gate (D1→H4→H1) is already baked into the V2 engine —
        # H4 and H1 lists are already subsets of D1.
        # MN1 and W1 are independent (their own monthly/weekly lists).
        if not self._cs_engine_v2.is_symbol_tradeable_for_bias(symbol, bias_tf):
            logger.debug(
                f"GATE BLOCKED [{bias_tf}->{entry_tf}] | {symbol} "
                f"not in {bias_tf} tradeable list — skipping"
            )
            return

        all_states = {
            tf: self._analysers[symbol][tf].state
            for tf in config.REQUIRED_TIMEFRAMES
            if tf in self._analysers.get(symbol, {})
        }

        all_bars = {
            tf: list(self._bars[symbol][tf])
            for tf in config.REQUIRED_TIMEFRAMES
            if tf in self._bars.get(symbol, {})
        }

        if (bias_tf, entry_tf) in (("D1", "H1"), ("W1", "H4")):
            all_states, all_bars = self._add_m6_cross_pair_context(
                all_states = all_states,
                all_bars   = all_bars,
                bias_tf    = bias_tf,
                entry_tf   = entry_tf,
            )

        bias_state  = all_states.get(bias_tf,  TimeframeState())
        entry_state = all_states.get(entry_tf, TimeframeState())

        recovery_key = (symbol, bias_tf)
        blocked_recovery = self._m1_restart_recovery_blocked.get(recovery_key)
        if blocked_recovery and bias_state.live_liq_run:
            bias_state.live_liq_run = False
            bias_state.live_liq_run_direction = 0
            logger.debug(
                f"M1 restart recovery suppressed stale W0 | "
                f"{symbol} [{bias_tf}->{entry_tf}] | {blocked_recovery}"
            )

        skip_models = set()
        m4_key = (symbol, bias_tf)
        if (bias_tf, entry_tf) == ("H4", "M15"):
            if (self._m4_restart_recovery_active.get(m4_key)
                    or self._m4_restart_recovery_blocked.get(m4_key)):
                skip_models.add("M4")
        if (bias_tf, entry_tf) in (("H4", "M15"), ("D1", "H1"), ("W1", "H4")):
            m7_key = (symbol, bias_tf)
            if (self._m7_restart_recovery_active.get(m7_key)
                    or self._m7_restart_recovery_blocked.get(m7_key)):
                skip_models.add("M7")

        base = symbol[:3].upper()
        sym5 = symbol[:5].upper()
        sym6 = symbol[:6].upper()
        sym_upper = symbol.upper()

        # Strip trailing USD for asset class lookup
        sym_no_usd = sym_upper[:-3] if sym_upper.endswith("USD") else sym_upper

        # CS V2 is the only engine — covers all asset classes
        active_cs = self._cs_engine_v2

        # Session engine — select by asset class
        if base in config.CRYPTO_CS_ASSETS:
            active_session = self._session_engines["crypto"]
        elif base in config.METALS_CS_ASSETS or sym5 in config.METALS_CS_ASSETS:
            active_session = self._session_engines["metals"]
        elif sym_no_usd in config.COMMODITIES_SYMBOLS or sym_upper in config.COMMODITIES_SYMBOLS:
            active_session = self._session_engines["commodities"]
        elif (sym_no_usd in config.INDICES_CS_ASSETS
              or base in config.INDICES_CS_ASSETS
              or sym5 in config.INDICES_CS_ASSETS
              or sym6 in config.INDICES_CS_ASSETS):
            active_session = self._session_engines["indices"]
        else:
            active_session = self._session_engines["forex"]

        signal: TradeSignal = self._signal_engine.evaluate(
            symbol               = symbol,
            bias_tf              = bias_tf,
            entry_tf             = entry_tf,
            all_states           = all_states,
            all_bars             = all_bars,
            cs_engine            = active_cs,
            session              = active_session,
            current_price        = current_price,
            current_time         = current_time,
            called_from_bias_tf  = called_from_bias_tf,
            skip_models          = skip_models,
        )

        # M5 exception: shift to D1→H1
        if signal.entry_model == "M5_SHIFT":
            logger.info(f"[{symbol}] M5 exception: shifting to D1→H1")
            if "D1" in all_states and "H1" in all_states:
                shifted_states, shifted_bars = self._add_m6_cross_pair_context(
                    all_states = all_states,
                    all_bars   = all_bars,
                    bias_tf    = "D1",
                    entry_tf   = "H1",
                )
                signal = self._signal_engine.evaluate(
                    symbol             = symbol,
                    bias_tf            = "D1",
                    entry_tf           = "H1",
                    all_states         = shifted_states,
                    all_bars           = shifted_bars,
                    cs_engine          = active_cs,
                    session            = active_session,
                    current_price      = current_price,
                    current_time       = current_time,
                )
            else:
                return

        signal_map = {1: "BUY", -1: "SELL", 0: "HOLD"}
        logger.info(
            f"SIGNAL [{bias_tf}->{entry_tf}] | {symbol} | "
            f"{signal_map.get(signal.direction, '?')} "
            f"| model={signal.entry_model or '-'} "
            f"| conf={signal.confidence:.2f} "
            f"| close={current_price:.5f} "
            f"| bias={bias_state.state.value} "
            f"| entry={entry_state.state.value} "
            f"| ctx={signal.trade_context} "
            f"| TP={signal.tp_r}R"
        )

        # ── M1 Window 0 watching log ──────────────────────────────────────
        # When the bias TF live candle is actively sweeping liquidity (Window 0)
        # and no entry trigger has fired yet — log that we are monitoring.
        if signal.direction == 0 and bias_state.live_liq_run:
            direction_str = "BEARISH" if bias_state.live_liq_run_direction == -1 else "BULLISH"
            logger.info(
                f"M1 W0 WATCHING [{bias_tf}->{entry_tf}] | {symbol} | "
                f"{direction_str} live liq-run active | "
                f"entry_state={entry_state.state.value} | "
                f"price={current_price:.5f} | waiting for entry trigger"
            )

        self._log_cs_ranking(symbol, active_cs)

        if signal.direction != 0:
            logger.info(f"  [{bias_tf}->{entry_tf}] {signal.reason}")
            logger.info(f"  [{bias_tf}->{entry_tf}] Stop={signal.stop_loss:.5f}")

        if signal.direction != 0 and signal.entry_model == "M1":
            self._m1_restart_recovery_active.pop((symbol, bias_tf), None)
            self._m1_restart_recovery_blocked.pop((symbol, bias_tf), None)

        # Confidence gate
        if signal.confidence < config.SIGNAL_THRESHOLD:
            return

        # Position limit check
        if signal.direction != 0:
            allowed, limit_reason = self._position_manager.can_open(symbol, bias_tf)
            if not allowed:
                logger.info(f"  Position limit [{bias_tf}]: {limit_reason}")
                return

        # Execute
        if signal.direction != 0:
            if signal.is_limit and signal.entry_model == "M2":
                # Build a fingerprint for this liq-run event using the
                # 61.8% limit price as a proxy (derived from liq-run candle H/L).
                # This prevents re-placing the same M2 after candle C expires
                # and a new bias TF candle opens with the same liq-run still active.
                liq_fingerprint = (
                    symbol,
                    bias_tf,
                    round(signal.limit_price, 6),
                    round(signal.stop_loss,   6),
                )

                # Block if this exact liq-run setup was already attempted
                if self._m2_liq_run_seen.get(liq_fingerprint):
                    logger.debug(
                        f"M2 liq-run already attempted for {symbol} [{bias_tf}] "
                        f"@ {signal.limit_price:.5f} — skipping (setup expired)"
                    )
                    return

                # Block if a limit order is already live for this symbol+bias_tf
                already_pending = any(
                    info["symbol"] == symbol and info["bias_tf"] == bias_tf
                    for info in self._pending_m2_orders.values()
                )
                if already_pending:
                    logger.debug(
                        f"M2 limit already pending for {symbol} [{bias_tf}] — skipping"
                    )
                    return

                # Place limit order at 61.8% level
                ticket = self.trader.place_limit_order(
                    symbol      = symbol,
                    signal      = signal.direction,
                    limit_price = signal.limit_price,
                    stop_loss   = signal.stop_loss,
                    tp_r        = signal.tp_r,
                )
                if ticket:
                    self._pending_m2_orders[ticket] = {
                        "symbol":      symbol,
                        "bias_tf":     bias_tf,    # cancel when THIS TF bar closes
                        "entry_tf":    entry_tf,
                        "bar_time":    current_time,
                        "fingerprint": liq_fingerprint,
                        # Stored for trade logger on fill
                        "signal":      signal,
                        "bias_state":  bias_state,
                        "entry_state": entry_state,
                        "cs_engine":   active_cs,
                    }
                    # Mark this liq-run as seen so it won't be re-placed
                    self._m2_liq_run_seen[liq_fingerprint] = True
                    # Prune old fingerprints (keep last 200)
                    if len(self._m2_liq_run_seen) > 200:
                        oldest = next(iter(self._m2_liq_run_seen))
                        del self._m2_liq_run_seen[oldest]

                    msg = (
                        f"M2 LIMIT [{bias_tf}->{entry_tf}] | "
                        f"{'BUY' if signal.direction==1 else 'SELL'} {symbol} "
                        f"@ {signal.limit_price:.5f} | "
                        f"stop={signal.stop_loss:.5f} | TP={signal.tp_r}R | "
                        f"ticket={ticket} (expires next {bias_tf} bar)"
                    )
                    logger.info(msg)
                    send_alert(msg, discord_url=config.DISCORD_WEBHOOK_URL,
                               telegram_token=config.TELEGRAM_BOT_TOKEN,
                               telegram_chat_id=config.TELEGRAM_CHAT_ID)
            else:
                # Market order
                executed = self.trader.execute_trade(
                    symbol    = symbol,
                    signal    = signal.direction,
                    stop_loss = signal.stop_loss,
                    tp_r      = signal.tp_r,
                )
                if executed:
                    pos = self.trader.get_position(symbol)
                    mt5_ticket = pos["ticket"] if pos else 0

                    if mt5_ticket:
                        self._position_manager.register_open(symbol, bias_tf, mt5_ticket)

                    self._trade_logger.log_signal(
                        symbol       = symbol,
                        bias_tf      = bias_tf,
                        entry_tf     = entry_tf,
                        signal       = signal,
                        bias_state   = bias_state,
                        entry_state  = entry_state,
                        cs_engine    = active_cs,
                        session      = self._session,
                        entry_price  = current_price,
                        stop_loss    = signal.stop_loss,
                        lot_size     = config.TRADE_LOT_SIZE,
                        mt5_ticket   = mt5_ticket,
                    )

                    msg = (
                        f"TRADE [{bias_tf}->{entry_tf}] | "
                        f"{'BUY' if signal.direction==1 else 'SELL'} {symbol} "
                        f"@ ~{current_price:.5f} | {signal.entry_model} | "
                        f"stop={signal.stop_loss:.5f} | "
                        f"ctx={signal.trade_context} | TP={signal.tp_r}R"
                    )
                    logger.info(msg)
                    send_alert(msg, discord_url=config.DISCORD_WEBHOOK_URL,
                               telegram_token=config.TELEGRAM_BOT_TOKEN,
                               telegram_chat_id=config.TELEGRAM_CHAT_ID)

    def _evaluate_m1_window2(
        self,
        symbol:     str,
        bias_tf:    str,
        entry_tf:   str,
        latest_bar: dict,
    ) -> None:
        """
        Evaluate M1 Window 2 on an entry TF bar close.

        Called every time a new entry TF bar closes while
        _m1_window2_active[(symbol, bias_tf)] is True —
        meaning candle B has closed with a liq-run and candle C
        is currently live on the bias TF.

        If M1 fires a trade → clear the Window 2 flag immediately
        (one trade per liq-run event).
        """
        w2_key = (symbol, bias_tf)

        if symbol not in self._bars or entry_tf not in self._bars[symbol]:
            return

        current_price = float(latest_bar["close"])
        current_time  = pd.Timestamp(latest_bar["timestamp"])

        all_states = {
            tf: self._analysers[symbol][tf].state
            for tf in config.REQUIRED_TIMEFRAMES
            if tf in self._analysers.get(symbol, {})
        }
        all_bars = {
            tf: list(self._bars[symbol][tf])
            for tf in config.REQUIRED_TIMEFRAMES
            if tf in self._bars.get(symbol, {})
        }

        # CS V2 gate — symbol must be tradeable for this bias TF
        if not self._cs_engine_v2.is_symbol_tradeable_for_bias(symbol, bias_tf):
            return

        # Determine session engine
        sym_upper  = symbol.upper()
        base       = sym_upper[:3]
        sym5       = sym_upper[:5]
        sym6       = sym_upper[:6]
        sym_no_usd = sym_upper[:-3] if sym_upper.endswith("USD") else sym_upper

        if base in config.CRYPTO_CS_ASSETS:
            active_session = self._session_engines["crypto"]
        elif base in config.METALS_CS_ASSETS or sym5 in config.METALS_CS_ASSETS:
            active_session = self._session_engines["metals"]
        elif sym_no_usd in config.COMMODITIES_SYMBOLS or sym_upper in config.COMMODITIES_SYMBOLS:
            active_session = self._session_engines["commodities"]
        elif (sym_no_usd in config.INDICES_CS_ASSETS
              or base in config.INDICES_CS_ASSETS
              or sym5 in config.INDICES_CS_ASSETS
              or sym6 in config.INDICES_CS_ASSETS):
            active_session = self._session_engines["indices"]
        else:
            active_session = self._session_engines["forex"]

        # Evaluate M1 Window 2
        signal: TradeSignal = self._signal_engine.evaluate_m1_window2(
            symbol        = symbol,
            bias_tf       = bias_tf,
            entry_tf      = entry_tf,
            all_states    = all_states,
            all_bars      = all_bars,
            cs_engine     = self._cs_engine_v2,
            session       = active_session,
            current_price = current_price,
            current_time  = current_time,
        )

        if signal.direction == 0:
            # No trigger yet — log at INFO so monitoring is visible
            entry_state = all_states.get(entry_tf, TimeframeState())
            logger.info(
                f"M1 W2 WATCHING [{bias_tf}->{entry_tf}] | {symbol} | "
                f"entry_state={entry_state.state.value} | "
                f"price={current_price:.5f} | waiting for entry trigger"
            )
            return

        # ── M1 W2 fired — clear flag immediately (one trade per liq-run) ──
        self._m1_window2_active.pop(w2_key, None)
        logger.info(
            f"M1 W2 SIGNAL | {symbol} [{bias_tf}->{entry_tf}] | "
            f"{'BUY' if signal.direction==1 else 'SELL'} | "
            f"model={signal.entry_model} | conf={signal.confidence:.2f} | "
            f"stop={signal.stop_loss:.5f} | TP={signal.tp_r}R"
        )

        if signal.confidence < config.SIGNAL_THRESHOLD:
            return

        allowed, limit_reason = self._position_manager.can_open(symbol, bias_tf)
        if not allowed:
            logger.info(f"  M1 W2 position limit [{bias_tf}]: {limit_reason}")
            return

        executed = self.trader.execute_trade(
            symbol    = symbol,
            signal    = signal.direction,
            stop_loss = signal.stop_loss,
            tp_r      = signal.tp_r,
        )
        if executed:
            pos        = self.trader.get_position(symbol)
            mt5_ticket = pos["ticket"] if pos else 0

            if mt5_ticket:
                self._position_manager.register_open(symbol, bias_tf, mt5_ticket)

            self._trade_logger.log_signal(
                symbol       = symbol,
                bias_tf      = bias_tf,
                entry_tf     = entry_tf,
                signal       = signal,
                bias_state   = all_states.get(bias_tf,  TimeframeState()),
                entry_state  = all_states.get(entry_tf, TimeframeState()),
                cs_engine    = self._cs_engine_v2,
                session      = active_session,
                entry_price  = current_price,
                stop_loss    = signal.stop_loss,
                lot_size     = config.TRADE_LOT_SIZE,
                mt5_ticket   = mt5_ticket,
            )

            msg = (
                f"TRADE M1-W2 [{bias_tf}->{entry_tf}] | "
                f"{'BUY' if signal.direction==1 else 'SELL'} {symbol} "
                f"@ ~{current_price:.5f} | {signal.entry_model} | "
                f"stop={signal.stop_loss:.5f} | "
                f"ctx={signal.trade_context} | TP={signal.tp_r}R"
            )
            logger.info(msg)
            send_alert(msg, discord_url=config.DISCORD_WEBHOOK_URL,
                       telegram_token=config.TELEGRAM_BOT_TOKEN,
                       telegram_chat_id=config.TELEGRAM_CHAT_ID)

    def should_arm_m1_restart_recovery(
        self,
        symbol:   str,
        bias_tf:  str,
        entry_tf: str,
        direction: int,
        live:     dict,
        prev_bar: dict,
    ) -> Tuple[bool, str]:
        """
        Return whether restart recovery should watch future entry TF closes.

        This intentionally avoids chasing. If the entry TF already confirms the
        M1 turn at startup, the setup is considered missed and is not armed.
        """
        if not self._cs_engine_v2.is_symbol_tradeable_for_bias(symbol, bias_tf):
            return False, "symbol not tradeable for bias TF"

        entry_analyser = self._analysers.get(symbol, {}).get(entry_tf)
        if entry_analyser is None:
            return False, "entry analyser missing"

        entry_state = entry_analyser.state
        entry_bars = list(self._bars.get(symbol, {}).get(entry_tf, []))
        if not entry_bars:
            return False, "entry bars missing"

        last_entry = entry_bars[-1]
        last_close = float(last_entry["close"])

        if direction == 1:
            if entry_state.change_of_flow == ChangeOfFlow.BULLISH and entry_state.cof_confirmed:
                return False, "bullish CoF already confirmed before recovery"
            if entry_state.state == MarketState.TREND_BUY:
                return False, "entry TF already trending bullish"
            if entry_state.consol_high is not None and last_close > entry_state.consol_high:
                return False, "entry TF already broke above consolidation"
        else:
            if entry_state.change_of_flow == ChangeOfFlow.BEARISH and entry_state.cof_confirmed:
                return False, "bearish CoF already confirmed before recovery"
            if entry_state.state == MarketState.TREND_SELL:
                return False, "entry TF already trending bearish"
            if entry_state.consol_low is not None and last_close < entry_state.consol_low:
                return False, "entry TF already broke below consolidation"

        # Extra stale check: if completed entry bars inside the current live
        # bias candle already swept and then trended away, treat it as missed.
        live_ts = live.get("timestamp")
        if live_ts is not None:
            try:
                live_open = pd.Timestamp(live_ts)
                if live_open.tzinfo is None:
                    live_open = live_open.tz_localize("UTC")
                scoped = [
                    b for b in entry_bars
                    if pd.Timestamp(b["timestamp"]) >= live_open
                ]
            except Exception:
                scoped = entry_bars
        else:
            scoped = entry_bars

        sweep_seen = False
        prev_entry = None
        prev_high = float(prev_bar["high"])
        prev_low = float(prev_bar["low"])

        for bar in scoped:
            high = float(bar["high"])
            low = float(bar["low"])
            close = float(bar["close"])

            if not sweep_seen:
                sweep_seen = low <= prev_low if direction == 1 else high >= prev_high

            if sweep_seen and prev_entry is not None:
                if direction == 1 and close > float(prev_entry["high"]):
                    return False, "entry TF already moved bullish after sweep"
                if direction == -1 and close < float(prev_entry["low"]):
                    return False, "entry TF already moved bearish after sweep"

            prev_entry = bar

        return True, "fresh recovery setup"

    def _evaluate_m1_restart_recovery(
        self,
        symbol:     str,
        bias_tf:    str,
        entry_tf:   str,
        latest_bar: dict,
    ) -> None:
        """Evaluate the dedicated M1 restart recovery path on entry TF closes."""
        recovery_key = (symbol, bias_tf)

        if symbol not in self._bars or entry_tf not in self._bars[symbol]:
            return

        current_price = float(latest_bar["close"])
        current_time  = pd.Timestamp(latest_bar["timestamp"])

        all_states = {
            tf: self._analysers[symbol][tf].state
            for tf in config.REQUIRED_TIMEFRAMES
            if tf in self._analysers.get(symbol, {})
        }
        all_bars = {
            tf: list(self._bars[symbol][tf])
            for tf in config.REQUIRED_TIMEFRAMES
            if tf in self._bars.get(symbol, {})
        }

        if not self._cs_engine_v2.is_symbol_tradeable_for_bias(symbol, bias_tf):
            self._m1_restart_recovery_active.pop(recovery_key, None)
            return

        sym_upper  = symbol.upper()
        base       = sym_upper[:3]
        sym5       = sym_upper[:5]
        sym6       = sym_upper[:6]
        sym_no_usd = sym_upper[:-3] if sym_upper.endswith("USD") else sym_upper

        if base in config.CRYPTO_CS_ASSETS:
            active_session = self._session_engines["crypto"]
        elif base in config.METALS_CS_ASSETS or sym5 in config.METALS_CS_ASSETS:
            active_session = self._session_engines["metals"]
        elif sym_no_usd in config.COMMODITIES_SYMBOLS or sym_upper in config.COMMODITIES_SYMBOLS:
            active_session = self._session_engines["commodities"]
        elif (sym_no_usd in config.INDICES_CS_ASSETS
              or base in config.INDICES_CS_ASSETS
              or sym5 in config.INDICES_CS_ASSETS
              or sym6 in config.INDICES_CS_ASSETS):
            active_session = self._session_engines["indices"]
        else:
            active_session = self._session_engines["forex"]

        signal: TradeSignal = self._signal_engine.evaluate_m1_restart_recovery(
            symbol        = symbol,
            bias_tf       = bias_tf,
            entry_tf      = entry_tf,
            all_states    = all_states,
            all_bars      = all_bars,
            cs_engine     = self._cs_engine_v2,
            session       = active_session,
            current_price = current_price,
            current_time  = current_time,
        )

        if signal.direction == 0:
            entry_state = all_states.get(entry_tf, TimeframeState())
            logger.info(
                f"M1 RECOVERY WATCHING [{bias_tf}->{entry_tf}] | {symbol} | "
                f"entry_state={entry_state.state.value} | "
                f"price={current_price:.5f} | waiting for entry trigger"
            )
            return

        self._m1_restart_recovery_active.pop(recovery_key, None)
        logger.info(
            f"M1 RECOVERY SIGNAL | {symbol} [{bias_tf}->{entry_tf}] | "
            f"{'BUY' if signal.direction==1 else 'SELL'} | "
            f"model={signal.entry_model} | conf={signal.confidence:.2f} | "
            f"stop={signal.stop_loss:.5f} | TP={signal.tp_r}R"
        )

        if signal.confidence < config.SIGNAL_THRESHOLD:
            return

        allowed, limit_reason = self._position_manager.can_open(symbol, bias_tf)
        if not allowed:
            logger.info(f"  M1 recovery position limit [{bias_tf}]: {limit_reason}")
            return

        executed = self.trader.execute_trade(
            symbol    = symbol,
            signal    = signal.direction,
            stop_loss = signal.stop_loss,
            tp_r      = signal.tp_r,
        )
        if executed:
            pos        = self.trader.get_position(symbol)
            mt5_ticket = pos["ticket"] if pos else 0

            if mt5_ticket:
                self._position_manager.register_open(symbol, bias_tf, mt5_ticket)

            self._trade_logger.log_signal(
                symbol       = symbol,
                bias_tf      = bias_tf,
                entry_tf     = entry_tf,
                signal       = signal,
                bias_state   = all_states.get(bias_tf,  TimeframeState()),
                entry_state  = all_states.get(entry_tf, TimeframeState()),
                cs_engine    = self._cs_engine_v2,
                session      = active_session,
                entry_price  = current_price,
                stop_loss    = signal.stop_loss,
                lot_size     = config.TRADE_LOT_SIZE,
                mt5_ticket   = mt5_ticket,
            )

            msg = (
                f"TRADE M1-RECOVERY [{bias_tf}->{entry_tf}] | "
                f"{'BUY' if signal.direction==1 else 'SELL'} {symbol} "
                f"@ ~{current_price:.5f} | {signal.entry_model} | "
                f"stop={signal.stop_loss:.5f} | "
                f"ctx={signal.trade_context} | TP={signal.tp_r}R"
            )
            logger.info(msg)
            send_alert(msg, discord_url=config.DISCORD_WEBHOOK_URL,
                       telegram_token=config.TELEGRAM_BOT_TOKEN,
                       telegram_chat_id=config.TELEGRAM_CHAT_ID)

    def should_arm_m4_restart_recovery(
        self,
        symbol:        str,
        direction:     int,
        live_open:     Optional[pd.Timestamp],
    ) -> Tuple[bool, str]:
        """
        Return whether M4 restart recovery should watch future M15 closes.

        If M15 has already turned in the M4 direction, this returns False so
        the bot does not chase a setup that happened while it was offline.
        """
        bias_tf = "H4"
        entry_tf = "M15"

        if not self._cs_engine_v2.is_symbol_tradeable_for_bias(symbol, bias_tf):
            return False, "symbol not tradeable for H4 bias"

        entry_analyser = self._analysers.get(symbol, {}).get(entry_tf)
        if entry_analyser is None:
            return False, "M15 analyser missing"

        entry_state = entry_analyser.state
        entry_bars = list(self._bars.get(symbol, {}).get(entry_tf, []))
        if not entry_bars:
            return False, "M15 bars missing"

        last_close = float(entry_bars[-1]["close"])

        if direction == 1:
            if entry_state.change_of_flow == ChangeOfFlow.BULLISH and entry_state.cof_confirmed:
                return False, "M15 bullish CoF already confirmed before recovery"
            if entry_state.state == MarketState.TREND_BUY:
                return False, "M15 already trending bullish"
            if entry_state.consol_high is not None and last_close > entry_state.consol_high:
                return False, "M15 already broke above consolidation"
        else:
            if entry_state.change_of_flow == ChangeOfFlow.BEARISH and entry_state.cof_confirmed:
                return False, "M15 bearish CoF already confirmed before recovery"
            if entry_state.state == MarketState.TREND_SELL:
                return False, "M15 already trending bearish"
            if entry_state.consol_low is not None and last_close < entry_state.consol_low:
                return False, "M15 already broke below consolidation"

        scoped = entry_bars
        if live_open is not None:
            try:
                live_open = pd.Timestamp(live_open)
                if live_open.tzinfo is None:
                    live_open = live_open.tz_localize("UTC")
                scoped = [
                    b for b in entry_bars
                    if pd.Timestamp(b["timestamp"]) >= live_open
                ]
            except Exception:
                scoped = entry_bars

        prev_entry = None
        for bar in scoped:
            close = float(bar["close"])
            if prev_entry is not None:
                if direction == 1 and close > float(prev_entry["high"]):
                    return False, "M15 already moved bullish during recovery window"
                if direction == -1 and close < float(prev_entry["low"]):
                    return False, "M15 already moved bearish during recovery window"
            prev_entry = bar

        return True, "fresh M4 recovery setup"

    def _evaluate_m4_restart_recovery(
        self,
        symbol:   str,
        bias_tf:  str,
        entry_tf: str,
        latest_bar: dict,
    ) -> None:
        """Evaluate the dedicated M4 restart recovery path on M15 closes."""
        if bias_tf != "H4" or entry_tf != "M15":
            return

        recovery_key = (symbol, bias_tf)

        current_price = float(latest_bar["close"])
        current_time = pd.Timestamp(latest_bar["timestamp"])

        all_states = {
            tf: self._analysers[symbol][tf].state
            for tf in config.REQUIRED_TIMEFRAMES
            if tf in self._analysers.get(symbol, {})
        }
        all_bars = {
            tf: list(self._bars[symbol][tf])
            for tf in config.REQUIRED_TIMEFRAMES
            if tf in self._bars.get(symbol, {})
        }

        if not self._cs_engine_v2.is_symbol_tradeable_for_bias(symbol, bias_tf):
            self._m4_restart_recovery_active.pop(recovery_key, None)
            return

        from execution.bot.strategy.session import get_asset_class
        ac = get_asset_class(symbol)
        active_session = self._session_engines.get(ac, self._session_engines["forex"])

        signal: TradeSignal = self._signal_engine.evaluate_m4_restart_recovery(
            symbol        = symbol,
            bias_tf       = bias_tf,
            entry_tf      = entry_tf,
            all_states    = all_states,
            all_bars      = all_bars,
            cs_engine     = self._cs_engine_v2,
            session       = active_session,
            current_price = current_price,
            current_time  = current_time,
        )

        if signal.direction == 0:
            entry_state = all_states.get(entry_tf, TimeframeState())
            logger.info(
                f"M4 RECOVERY WATCHING [{bias_tf}->{entry_tf}] | {symbol} | "
                f"entry_state={entry_state.state.value} | "
                f"price={current_price:.5f} | waiting for M15 turn"
            )
            return

        self._m4_restart_recovery_active.pop(recovery_key, None)
        logger.info(
            f"M4 RECOVERY SIGNAL | {symbol} [{bias_tf}->{entry_tf}] | "
            f"{'BUY' if signal.direction==1 else 'SELL'} | "
            f"model={signal.entry_model} | conf={signal.confidence:.2f} | "
            f"stop={signal.stop_loss:.5f} | TP={signal.tp_r}R"
        )

        if signal.confidence < config.SIGNAL_THRESHOLD:
            return

        allowed, limit_reason = self._position_manager.can_open(symbol, bias_tf)
        if not allowed:
            logger.info(f"  M4 recovery position limit [{bias_tf}]: {limit_reason}")
            return

        executed = self.trader.execute_trade(
            symbol    = symbol,
            signal    = signal.direction,
            stop_loss = signal.stop_loss,
            tp_r      = signal.tp_r,
        )
        if executed:
            pos = self.trader.get_position(symbol)
            mt5_ticket = pos["ticket"] if pos else 0

            if mt5_ticket:
                self._position_manager.register_open(symbol, bias_tf, mt5_ticket)

            self._trade_logger.log_signal(
                symbol       = symbol,
                bias_tf      = bias_tf,
                entry_tf     = entry_tf,
                signal       = signal,
                bias_state   = all_states.get(bias_tf, TimeframeState()),
                entry_state  = all_states.get(entry_tf, TimeframeState()),
                cs_engine    = self._cs_engine_v2,
                session      = active_session,
                entry_price  = current_price,
                stop_loss    = signal.stop_loss,
                lot_size     = config.TRADE_LOT_SIZE,
                mt5_ticket   = mt5_ticket,
            )

            msg = (
                f"TRADE M4-RECOVERY [{bias_tf}->{entry_tf}] | "
                f"{'BUY' if signal.direction==1 else 'SELL'} {symbol} "
                f"@ ~{current_price:.5f} | {signal.entry_model} | "
                f"stop={signal.stop_loss:.5f} | "
                f"ctx={signal.trade_context} | TP={signal.tp_r}R"
            )
            logger.info(msg)
            send_alert(msg, discord_url=config.DISCORD_WEBHOOK_URL,
                       telegram_token=config.TELEGRAM_BOT_TOKEN,
                       telegram_chat_id=config.TELEGRAM_CHAT_ID)

    def should_arm_m7_restart_recovery(
        self,
        symbol:    str,
        bias_tf:   str,
        entry_tf:  str,
        direction: int,
        live_open: Optional[pd.Timestamp],
    ) -> Tuple[bool, str]:
        """Return whether M7 restart recovery should watch future entry TF closes."""
        if (bias_tf, entry_tf) not in (("H4", "M15"), ("D1", "H1"), ("W1", "H4")):
            return False, "M7 recovery alignment invalid"

        if not self._cs_engine_v2.is_symbol_tradeable_for_bias(symbol, bias_tf):
            return False, "symbol not tradeable for bias TF"

        entry_analyser = self._analysers.get(symbol, {}).get(entry_tf)
        if entry_analyser is None:
            return False, "entry analyser missing"

        entry_state = entry_analyser.state
        entry_bars = list(self._bars.get(symbol, {}).get(entry_tf, []))
        if not entry_bars:
            return False, "entry bars missing"

        last_close = float(entry_bars[-1]["close"])

        if direction == 1:
            if entry_state.change_of_flow == ChangeOfFlow.BULLISH and entry_state.cof_confirmed:
                return False, "bullish CoF already confirmed before recovery"
            if entry_state.state == MarketState.TREND_BUY:
                return False, "entry TF already trending bullish"
            if entry_state.consol_high is not None and last_close > entry_state.consol_high:
                return False, "entry TF already broke above consolidation"
        else:
            if entry_state.change_of_flow == ChangeOfFlow.BEARISH and entry_state.cof_confirmed:
                return False, "bearish CoF already confirmed before recovery"
            if entry_state.state == MarketState.TREND_SELL:
                return False, "entry TF already trending bearish"
            if entry_state.consol_low is not None and last_close < entry_state.consol_low:
                return False, "entry TF already broke below consolidation"

        scoped = entry_bars
        if live_open is not None:
            try:
                live_open = pd.Timestamp(live_open)
                if live_open.tzinfo is None:
                    live_open = live_open.tz_localize("UTC")
                scoped = [
                    b for b in entry_bars
                    if pd.Timestamp(b["timestamp"]) >= live_open
                ]
            except Exception:
                scoped = entry_bars

        prev_entry = None
        for bar in scoped:
            close = float(bar["close"])
            if prev_entry is not None:
                if direction == 1 and close > float(prev_entry["high"]):
                    return False, "entry TF already moved bullish during recovery window"
                if direction == -1 and close < float(prev_entry["low"]):
                    return False, "entry TF already moved bearish during recovery window"
            prev_entry = bar

        return True, "fresh M7 recovery setup"

    def _evaluate_m7_restart_recovery(
        self,
        symbol:   str,
        bias_tf:  str,
        entry_tf: str,
        latest_bar: dict,
    ) -> None:
        """Evaluate the dedicated M7 restart recovery path on entry TF closes."""
        if (bias_tf, entry_tf) not in (("H4", "M15"), ("D1", "H1"), ("W1", "H4")):
            return

        recovery_key = (symbol, bias_tf)

        if symbol not in self._bars or entry_tf not in self._bars[symbol]:
            return

        current_price = float(latest_bar["close"])
        current_time = pd.Timestamp(latest_bar["timestamp"])

        all_states = {
            tf: self._analysers[symbol][tf].state
            for tf in config.REQUIRED_TIMEFRAMES
            if tf in self._analysers.get(symbol, {})
        }
        all_bars = {
            tf: list(self._bars[symbol][tf])
            for tf in config.REQUIRED_TIMEFRAMES
            if tf in self._bars.get(symbol, {})
        }

        if not self._cs_engine_v2.is_symbol_tradeable_for_bias(symbol, bias_tf):
            self._m7_restart_recovery_active.pop(recovery_key, None)
            return

        from execution.bot.strategy.session import get_asset_class
        ac = get_asset_class(symbol)
        active_session = self._session_engines.get(ac, self._session_engines["forex"])

        signal: TradeSignal = self._signal_engine.evaluate_m7_restart_recovery(
            symbol        = symbol,
            bias_tf       = bias_tf,
            entry_tf      = entry_tf,
            all_states    = all_states,
            all_bars      = all_bars,
            cs_engine     = self._cs_engine_v2,
            session       = active_session,
            current_price = current_price,
            current_time  = current_time,
        )

        if signal.direction == 0:
            entry_state = all_states.get(entry_tf, TimeframeState())
            logger.info(
                f"M7 RECOVERY WATCHING [{bias_tf}->{entry_tf}] | {symbol} | "
                f"entry_state={entry_state.state.value} | "
                f"price={current_price:.5f} | waiting for entry TF turn"
            )
            return

        self._m7_restart_recovery_active.pop(recovery_key, None)
        self._m7_restart_recovery_blocked.pop(recovery_key, None)
        logger.info(
            f"M7 RECOVERY SIGNAL | {symbol} [{bias_tf}->{entry_tf}] | "
            f"{'BUY' if signal.direction==1 else 'SELL'} | "
            f"conf={signal.confidence:.2f} | stop={signal.stop_loss:.5f} | TP={signal.tp_r}R"
        )

        if signal.confidence < config.SIGNAL_THRESHOLD:
            return

        allowed, limit_reason = self._position_manager.can_open(symbol, bias_tf)
        if not allowed:
            logger.info(f"  M7 recovery position limit [{bias_tf}]: {limit_reason}")
            return

        executed = self.trader.execute_trade(
            symbol    = symbol,
            signal    = signal.direction,
            stop_loss = signal.stop_loss,
            tp_r      = signal.tp_r,
        )
        if executed:
            pos = self.trader.get_position(symbol)
            mt5_ticket = pos["ticket"] if pos else 0

            if mt5_ticket:
                self._position_manager.register_open(symbol, bias_tf, mt5_ticket)

            self._trade_logger.log_signal(
                symbol       = symbol,
                bias_tf      = bias_tf,
                entry_tf     = entry_tf,
                signal       = signal,
                bias_state   = all_states.get(bias_tf, TimeframeState()),
                entry_state  = all_states.get(entry_tf, TimeframeState()),
                cs_engine    = self._cs_engine_v2,
                session      = active_session,
                entry_price  = current_price,
                stop_loss    = signal.stop_loss,
                lot_size     = config.TRADE_LOT_SIZE,
                mt5_ticket   = mt5_ticket,
            )

            msg = (
                f"TRADE M7-RECOVERY [{bias_tf}->{entry_tf}] | "
                f"{'BUY' if signal.direction==1 else 'SELL'} {symbol} "
                f"@ ~{current_price:.5f} | M7 | "
                f"stop={signal.stop_loss:.5f} | ctx={signal.trade_context} | TP={signal.tp_r}R"
            )
            logger.info(msg)
            send_alert(msg, discord_url=config.DISCORD_WEBHOOK_URL,
                       telegram_token=config.TELEGRAM_BOT_TOKEN,
                       telegram_chat_id=config.TELEGRAM_CHAT_ID)

    def _evaluate_m5_window2(
        self,
        symbol:   str,
        bias_tf:  str,
        entry_tf: str,
        bar:      dict,
    ) -> None:
        """
        Evaluate M5 Window 2 on an entry TF bar close.
        M5 is H4→M15 ONLY — hard blocked for any other alignment.
        """
        # M5 is exclusively H4→M15
        if bias_tf != "H4" or entry_tf != "M15":
            return
        m5_key = (symbol, bias_tf)

        if symbol not in self._bars or entry_tf not in self._bars[symbol]:
            return

        current_price = float(bar["close"])
        current_time  = pd.Timestamp(bar["timestamp"])

        # CS V2 gate
        if not self._cs_engine_v2.is_symbol_tradeable_for_bias(symbol, bias_tf):
            return

        all_states = {
            tf: self._analysers[symbol][tf].state
            for tf in config.REQUIRED_TIMEFRAMES
            if tf in self._analysers.get(symbol, {})
        }
        all_bars = {
            tf: list(self._bars[symbol][tf])
            for tf in config.REQUIRED_TIMEFRAMES
            if tf in self._bars.get(symbol, {})
        }

        # Session engine
        sym_upper  = symbol.upper()
        base       = sym_upper[:3]
        sym5       = sym_upper[:5]
        sym6       = sym_upper[:6]
        sym_no_usd = sym_upper[:-3] if sym_upper.endswith("USD") else sym_upper

        if base in config.CRYPTO_CS_ASSETS:
            active_session = self._session_engines["crypto"]
        elif base in config.METALS_CS_ASSETS or sym5 in config.METALS_CS_ASSETS:
            active_session = self._session_engines["metals"]
        elif sym_no_usd in config.COMMODITIES_SYMBOLS or sym_upper in config.COMMODITIES_SYMBOLS:
            active_session = self._session_engines["commodities"]
        elif (sym_no_usd in config.INDICES_CS_ASSETS
              or base in config.INDICES_CS_ASSETS
              or sym5 in config.INDICES_CS_ASSETS
              or sym6 in config.INDICES_CS_ASSETS):
            active_session = self._session_engines["indices"]
        else:
            active_session = self._session_engines["forex"]

        signal: TradeSignal = self._signal_engine.evaluate_m5_window2(
            symbol        = symbol,
            bias_tf       = bias_tf,
            entry_tf      = entry_tf,
            all_states    = all_states,
            all_bars      = all_bars,
            cs_engine     = self._cs_engine_v2,
            session       = active_session,
            current_price = current_price,
            current_time  = current_time,
        )

        if signal.direction == 0:
            # Check for M5_SHIFT — C4 may have shifted context
            if signal.entry_model == "M5_SHIFT":
                logger.info(f"[{symbol}] M5 W2 shift to D1→H1")
                self._m5_window2_active.pop(m5_key, None)
                if "D1" in all_states and "H1" in all_states:
                    self._evaluate_alignment(symbol, "D1", "H1", bar)
            else:
                # No trigger yet — log watching status
                entry_state = all_states.get(entry_tf, TimeframeState())
                bias_state  = all_states.get(bias_tf,  TimeframeState())
                logger.info(
                    f"M5 W2 WATCHING [{bias_tf}->{entry_tf}] | {symbol} | "
                    f"H4 consol_low={bias_state.consol_low} "
                    f"consol_high={bias_state.consol_high} | "
                    f"entry_state={entry_state.state.value} | "
                    f"price={current_price:.5f} | waiting for touch at extreme"
                )
            return

        # ── M5 W2 fired — clear flag immediately ─────────────────────────
        self._m5_window2_active.pop(m5_key, None)
        logger.info(
            f"M5 W2 SIGNAL | {symbol} [{bias_tf}->{entry_tf}] | "
            f"{'BUY' if signal.direction==1 else 'SELL'} | "
            f"stop={signal.stop_loss:.5f} | TP={signal.tp_r}R"
        )

        if signal.confidence < config.SIGNAL_THRESHOLD:
            return

        allowed, limit_reason = self._position_manager.can_open(symbol, bias_tf)
        if not allowed:
            logger.info(f"  M5 W2 position limit [{bias_tf}]: {limit_reason}")
            return

        executed = self.trader.execute_trade(
            symbol    = symbol,
            signal    = signal.direction,
            stop_loss = signal.stop_loss,
            tp_r      = signal.tp_r,
        )
        if executed:
            pos        = self.trader.get_position(symbol)
            mt5_ticket = pos["ticket"] if pos else 0

            if mt5_ticket:
                self._position_manager.register_open(symbol, bias_tf, mt5_ticket)

            self._trade_logger.log_signal(
                symbol       = symbol,
                bias_tf      = bias_tf,
                entry_tf     = entry_tf,
                signal       = signal,
                bias_state   = all_states.get(bias_tf,  TimeframeState()),
                entry_state  = all_states.get(entry_tf, TimeframeState()),
                cs_engine    = self._cs_engine_v2,
                session      = active_session,
                entry_price  = current_price,
                stop_loss    = signal.stop_loss,
                lot_size     = config.TRADE_LOT_SIZE,
                mt5_ticket   = mt5_ticket,
            )

            msg = (
                f"TRADE M5-W2 [{bias_tf}->{entry_tf}] | "
                f"{'BUY' if signal.direction==1 else 'SELL'} {symbol} "
                f"@ ~{current_price:.5f} | M5 | "
                f"stop={signal.stop_loss:.5f} | TP={signal.tp_r}R"
            )
            logger.info(msg)
            send_alert(msg, discord_url=config.DISCORD_WEBHOOK_URL,
                       telegram_token=config.TELEGRAM_BOT_TOKEN,
                       telegram_chat_id=config.TELEGRAM_CHAT_ID)

    def _evaluate_m3(
        self,
        symbol:   str,
        bias_tf:  str,
        bar:      dict,
    ) -> None:
        """
        Evaluate M3 (Liquidity Run Failure) on a bias TF bar close.

        C3 just closed. If C1+C2 were directional and C3 failed to reach
        C2's extreme but closed inside C2's range → enter immediately.

        Entry: market order at C3 close price (bar["close"])
        Stop:  C2 high (bearish) or C2 low (bullish)
        TP:    from PullbackClassifier
        """
        if symbol not in self._bars or bias_tf not in self._bars[symbol]:
            return

        current_price = float(bar["close"])
        current_time  = pd.Timestamp(bar["timestamp"])

        # CS V2 gate
        if not self._cs_engine_v2.is_symbol_tradeable_for_bias(symbol, bias_tf):
            logger.debug(f"M3 GATE BLOCKED | {symbol} [{bias_tf}] not in tradeable list")
            return

        all_states = {
            tf: self._analysers[symbol][tf].state
            for tf in config.REQUIRED_TIMEFRAMES
            if tf in self._analysers.get(symbol, {})
        }
        all_bars = {
            tf: list(self._bars[symbol][tf])
            for tf in config.REQUIRED_TIMEFRAMES
            if tf in self._bars.get(symbol, {})
        }

        # Session engine for this symbol's asset class
        sym_upper  = symbol.upper()
        base       = sym_upper[:3]
        sym5       = sym_upper[:5]
        sym6       = sym_upper[:6]
        sym_no_usd = sym_upper[:-3] if sym_upper.endswith("USD") else sym_upper

        if base in config.CRYPTO_CS_ASSETS:
            active_session = self._session_engines["crypto"]
        elif base in config.METALS_CS_ASSETS or sym5 in config.METALS_CS_ASSETS:
            active_session = self._session_engines["metals"]
        elif sym_no_usd in config.COMMODITIES_SYMBOLS or sym_upper in config.COMMODITIES_SYMBOLS:
            active_session = self._session_engines["commodities"]
        elif (sym_no_usd in config.INDICES_CS_ASSETS
              or base in config.INDICES_CS_ASSETS
              or sym5 in config.INDICES_CS_ASSETS
              or sym6 in config.INDICES_CS_ASSETS):
            active_session = self._session_engines["indices"]
        else:
            active_session = self._session_engines["forex"]

        signal: TradeSignal = self._signal_engine.evaluate_m3(
            symbol        = symbol,
            bias_tf       = bias_tf,
            all_states    = all_states,
            all_bars      = all_bars,
            cs_engine     = self._cs_engine_v2,
            session       = active_session,
            current_price = current_price,
        )

        if signal.direction == 0:
            return

        logger.info(
            f"M3 SIGNAL | {symbol} [{bias_tf}] | "
            f"{'BUY' if signal.direction==1 else 'SELL'} | "
            f"stop={signal.stop_loss:.5f} | TP={signal.tp_r}R | "
            f"{signal.reason}"
        )

        if signal.confidence < config.SIGNAL_THRESHOLD:
            return

        # Find which entry TF pairs with this bias TF for position manager
        entry_tf = next(
            (e for b, e in config.ACTIVE_ALIGNMENTS if b == bias_tf),
            bias_tf
        )

        allowed, limit_reason = self._position_manager.can_open(symbol, bias_tf)
        if not allowed:
            logger.info(f"  M3 position limit [{bias_tf}]: {limit_reason}")
            return

        executed = self.trader.execute_trade(
            symbol    = symbol,
            signal    = signal.direction,
            stop_loss = signal.stop_loss,
            tp_r      = signal.tp_r,
        )
        if executed:
            pos        = self.trader.get_position(symbol)
            mt5_ticket = pos["ticket"] if pos else 0

            if mt5_ticket:
                self._position_manager.register_open(symbol, bias_tf, mt5_ticket)

            bias_state  = all_states.get(bias_tf,  TimeframeState())
            entry_state = all_states.get(entry_tf, TimeframeState())

            self._trade_logger.log_signal(
                symbol       = symbol,
                bias_tf      = bias_tf,
                entry_tf     = entry_tf,
                signal       = signal,
                bias_state   = bias_state,
                entry_state  = entry_state,
                cs_engine    = self._cs_engine_v2,
                session      = active_session,
                entry_price  = current_price,
                stop_loss    = signal.stop_loss,
                lot_size     = config.TRADE_LOT_SIZE,
                mt5_ticket   = mt5_ticket,
            )

            msg = (
                f"TRADE M3 [{bias_tf}] | "
                f"{'BUY' if signal.direction==1 else 'SELL'} {symbol} "
                f"@ ~{current_price:.5f} | M3 | "
                f"stop={signal.stop_loss:.5f} | TP={signal.tp_r}R"
            )
            logger.info(msg)
            send_alert(msg, discord_url=config.DISCORD_WEBHOOK_URL,
                       telegram_token=config.TELEGRAM_BOT_TOKEN,
                       telegram_chat_id=config.TELEGRAM_CHAT_ID)

    def _compute_v2_snapshot(self, timeframe: str, bar_time: pd.Timestamp) -> None:
        """
        Compute a CS V2 snapshot for the given timeframe.
        Uses the last 2 completed bars of every tracked symbol.

        Skips computation if a snapshot already exists for this period —
        e.g. D1 snapshot already written today, H4 already written this slot.
        This prevents overwriting on bot restarts.
        """
        # ── Guard: skip if this period already has a snapshot ─────────────
        if self._cs_engine_v2.has_snapshot_for_period(timeframe):
            logger.debug(
                f"CS V2 [{timeframe}]: snapshot already exists for this period — skipping recompute"
            )
            return
        from execution.bot.strategy.currency_strength_v2 import (
            FOREX_CURRENCIES, METALS_ASSETS, CRYPTO_ASSETS, OIL_SYMBOLS, INDEX_SYMBOLS
        )
        pair_bars = {}
        for sym in self.get_active_symbols():
            bars = list(self._bars.get(sym, {}).get(timeframe, []))
            if len(bars) >= 2:
                pair_bars[sym] = pd.DataFrame(bars[-2:])

        if not pair_bars:
            return

        # Get consolidation states from market state analysers (forex pairs only)
        consol_states = {}
        for sym in pair_bars:
            analyser = self._analysers.get(sym, {}).get(timeframe)
            if analyser and analyser.state:
                consol_states[sym] = {
                    "consol_high": analyser.state.consol_high,
                    "consol_low":  analyser.state.consol_low,
                }

        snapshot = self._cs_engine_v2.compute_snapshot(
            timeframe     = timeframe,
            timestamp     = bar_time,
            pair_bars     = pair_bars,
            consol_states = consol_states,
        )

        if snapshot:
            self._last_v2_snapshot_time[timeframe] = bar_time
            logger.info(
                f"CS V2 [{timeframe}] Strong={snapshot.strong_group} "
                f"Weak={snapshot.weak_group} "
                f"Forex tradeable={len(snapshot.tradeable_pairs)} | "
                f"Metals={snapshot.tradeable_metals} | "
                f"Crypto={snapshot.tradeable_crypto} | "
                f"Oil={snapshot.tradeable_oil} | "
                f"Indices={snapshot.tradeable_indices}"
            )

    def update_live_liq_runs(self, live_candle_fn) -> None:
        """
        Update intra-bar liq-run flags for all symbols on all bias TFs.
        Called every polling loop with live (forming) candle H/L data.

        Parameters
        ----------
        live_candle_fn : callable(symbol, tf) → {"high": float, "low": float} or None
        """
        bias_tfs = [b for b, e in config.ACTIVE_ALIGNMENTS]

        for symbol in self.get_active_symbols():
            if symbol not in self._analysers:
                continue
            for bias_tf in bias_tfs:
                if bias_tf not in self._analysers[symbol]:
                    continue
                live = live_candle_fn(symbol, bias_tf)
                if live:
                    self._analysers[symbol][bias_tf].update_live_candle(
                        live_high = live["high"],
                        live_low  = live["low"],
                    )

    def check_closed_positions(self) -> None:
        """
        Poll MT5 deal history to detect positions that have closed since
        the last check. Calls trade_logger.close_trade() for each one so
        the CSV gets labeled training data (WIN/LOSS) and TP tracking is
        finalised.

        Called every polling loop from main.py.
        """
        import MetaTrader5 as mt5
        from datetime import timedelta

        # Only check if we have open tickets being tracked
        if not self._trade_logger._open_tickets:
            return

        # Fetch deals from the last 7 days (covers any open trade)
        now   = pd.Timestamp.now(tz="UTC")
        since = now - pd.Timedelta(days=7)

        deals = mt5.history_deals_get(
            since.to_pydatetime(),
            now.to_pydatetime(),
        )
        if deals is None or len(deals) == 0:
            return

        # Build a map of position_id → closing deal
        # MT5 deals: DEAL_ENTRY_IN=0 (open), DEAL_ENTRY_OUT=1 (close)
        DEAL_ENTRY_OUT = 1
        closed_deals: dict = {}
        for deal in deals:
            if deal.magic == self.trader.magic and deal.entry == DEAL_ENTRY_OUT:
                # position_id links the closing deal back to the opening order
                closed_deals[deal.position_id] = deal

        if not closed_deals:
            return

        # Match against our tracked open tickets
        # MT5 ticket from order_send = position ticket = position_id in deals
        for ticket, trade_id in list(self._trade_logger._open_tickets.items()):
            if ticket in closed_deals:
                deal = closed_deals[ticket]
                close_price = float(deal.price)
                pnl_usd     = float(deal.profit)

                # Estimate hold_bars from timestamps (rough — bars not tracked)
                rec = self._trade_logger._records.get(trade_id)
                hold_bars = 0
                if rec and rec.timestamp:
                    try:
                        open_ts  = pd.Timestamp(rec.timestamp)
                        close_ts = pd.Timestamp(deal.time, unit="s", tz="UTC")
                        hold_bars = max(1, int((close_ts - open_ts).total_seconds() / 60))
                    except Exception:
                        hold_bars = 0

                self._trade_logger.close_trade(
                    mt5_ticket  = ticket,
                    close_price = close_price,
                    pnl_usd     = pnl_usd,
                    hold_bars   = hold_bars,
                )
                # Also release from position manager
                self._position_manager.register_close(ticket)

    def check_filled_limit_orders(self) -> None:
        """
        Check if any pending M2 limit orders have been filled.
        Called from the polling loop to detect fills and register positions.
        """
        if not self._pending_m2_orders:
            return

        # Get current pending orders from MT5
        pending_tickets = {o["ticket"] for o in self.trader.get_pending_orders()}

        # Find orders that were pending but are no longer (filled or cancelled)
        filled = [
            (ticket, info)
            for ticket, info in list(self._pending_m2_orders.items())
            if ticket not in pending_tickets
        ]

        for ticket, info in filled:
            symbol  = info["symbol"]
            bias_tf = info["bias_tf"]

            # Check if it became a position (filled) vs just cancelled
            pos = self.trader.get_position(symbol)
            if pos and pos["ticket"] != ticket:
                # A new position exists — the limit was filled
                mt5_ticket   = pos["ticket"]
                fill_price   = pos.get("price_open", info.get("signal").limit_price
                               if info.get("signal") else 0.0)

                self._position_manager.register_open(symbol, bias_tf, mt5_ticket)

                # Log the filled limit order to trade_log.csv
                sig         = info.get("signal")
                bias_state  = info.get("bias_state")
                entry_state = info.get("entry_state")
                cs_engine   = info.get("cs_engine")

                if sig and bias_state and entry_state and cs_engine:
                    # Use actual fill price
                    entry_price = float(fill_price) if fill_price else sig.limit_price
                    from execution.bot.strategy.session import get_asset_class
                    ac = get_asset_class(symbol)
                    active_session = self._session_engines.get(ac, self._session)
                    self._trade_logger.log_signal(
                        symbol       = symbol,
                        bias_tf      = bias_tf,
                        entry_tf     = info["entry_tf"],
                        signal       = sig,
                        bias_state   = bias_state,
                        entry_state  = entry_state,
                        cs_engine    = cs_engine,
                        session      = active_session,
                        entry_price  = entry_price,
                        stop_loss    = sig.stop_loss,
                        lot_size     = config.TRADE_LOT_SIZE,
                        mt5_ticket   = mt5_ticket,
                    )

                logger.info(
                    f"M2 LIMIT FILLED | {symbol} [{bias_tf}] | "
                    f"original_ticket={ticket} | position_ticket={mt5_ticket} | "
                    f"fill_price={fill_price:.5f}"
                )

            self._pending_m2_orders.pop(ticket, None)

    def maybe_train_ml_model(self) -> None:
        """
        Train the ML model if it hasn't been trained today.
        Called from the polling loop — runs once per day automatically.

        Training is silent and non-blocking:
          - Reads trade_log.csv
          - Skips if fewer than 20 closed trades (not enough data yet)
          - Trains XGBoost on closed trades
          - Saves model.pkl and model_report.txt
          - Logs a summary

        The trained model is NOT used for filtering yet — that's a manual
        decision once you have 200+ trades and have reviewed the report.
        """
        import subprocess
        import sys
        from pathlib import Path

        today = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
        if self._last_ml_train_date == today:
            return  # already trained today

        self._last_ml_train_date = today

        # Check if there's enough data to bother
        trade_log = Path(__file__).resolve().parents[2] / "data" / "trade_log.csv"
        if not trade_log.exists():
            return

        try:
            df = pd.read_csv(trade_log)
            closed = df[df["label"].isin([0, 1])]
            n_closed = len(closed)
        except Exception:
            return

        if n_closed < 20:
            logger.info(
                f"ML daily training skipped — only {n_closed} closed trades "
                f"(need 20+ to train, 200+ to trust)"
            )
            return

        logger.info(
            f"ML daily training starting — {n_closed} closed trades available..."
        )

        try:
            script = Path(__file__).resolve().parents[2] / "scripts" / "train_model.py"
            result = subprocess.run(
                [sys.executable, str(script)],
                capture_output = True,
                text           = True,
                timeout        = 120,   # 2 min max
            )
            if result.returncode == 0:
                logger.info(
                    f"ML daily training complete | {n_closed} trades | "
                    f"model saved to data/model.pkl"
                )
                # Log last few lines of output (contains CV score)
                output_lines = result.stdout.strip().split("\n")
                for line in output_lines[-8:]:
                    if line.strip():
                        logger.info(f"  ML: {line}")
            else:
                logger.warning(
                    f"ML training failed (returncode={result.returncode}): "
                    f"{result.stderr[-500:] if result.stderr else 'no stderr'}"
                )
        except subprocess.TimeoutExpired:
            logger.warning("ML training timed out after 2 minutes — skipped")
        except Exception as e:
            logger.warning(f"ML training error: {e}")

    def _log_cs_ranking(self, symbol: str, cs_engine) -> None:
        """Log the current CS V2 ranking for the given symbol's timeframes."""
        try:
            # Log the D1 snapshot (daily rankings — most relevant)
            snapshot = self._cs_engine_v2.get_snapshot("D1")
            if snapshot:
                logger.info(
                    f"  CS V2 [D1] Strong: {snapshot.strong_group} | "
                    f"Weak: {snapshot.weak_group} | "
                    f"Confused: {snapshot.confused}"
                )
            else:
                logger.debug("  CS V2: no D1 snapshot yet")
        except Exception:
            pass  # CS ranking log is non-critical

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _to_df(bars: list) -> pd.DataFrame:
        if not bars:
            return pd.DataFrame()
        df = pd.DataFrame(bars)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values("timestamp").reset_index(drop=True)
        for col in ["open", "high", "low", "close", "volume"]:
            if col in df.columns:
                df[col] = df[col].astype(float)
        return df

    def get_state(self, symbol: str, timeframe: str) -> Optional[TimeframeState]:
        """Return current state for a symbol+timeframe (for debugging)."""
        try:
            return self._analysers[symbol][timeframe].state
        except KeyError:
            return None

    def print_alignment_summary(self, symbol: str) -> None:
        """Log a full alignment stack summary for a symbol."""
        logger.info(f"── Alignment Stack: {symbol} ──")
        for bias_tf, entry_tf in config.ACTIVE_ALIGNMENTS:
            b_state = self._analysers[symbol].get(bias_tf)
            e_state = self._analysers[symbol].get(entry_tf)
            b_val = b_state.state.state.value if b_state else "?"
            e_val = e_state.state.state.value if e_state else "?"
            logger.info(f"  {bias_tf:>4} [{b_val:<30}] → {entry_tf:>4} [{e_val}]")

