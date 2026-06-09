"""
main.py
-------
Entry point — multi-timeframe polling loop.

Polls ALL timeframes required by the active alignment stack.
On each new bar for any timeframe, the stream handler evaluates
every alignment pair that uses that timeframe as its entry TF.

Active alignments (all 6 run simultaneously):
  MN1 → D1    Monthly  → Daily
  W1  → H4    Weekly   → 4H
  D1  → H1    Daily    → 1H
  H4  → M15   4H       → 15M
  H1  → M5    1H       → 5M
  M15 → M1    15M      → 1M

Startup sequence:
1. Validate config
2. Set up logging
3. Connect to MT5
4. Validate + add symbols to Market Watch
5. Initialize Trader + StreamHandler
6. Seed all timeframe bars per symbol
7. Seed CS price history
8. Seed session candles
9. Enter polling loop (checks all TFs every POLL_INTERVAL_SECONDS)
10. Graceful shutdown
"""

import logging
import signal
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import MetaTrader5 as mt5
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from execution.bot import config
from execution.bot.trader import Trader
from execution.bot.stream_handler import StreamHandler
from execution.bot.utils import setup_logging, send_alert

logger = logging.getLogger(__name__)

# ── MT5 timeframe map ─────────────────────────────────────────────────────────
TIMEFRAME_MAP = {
    "M1":  mt5.TIMEFRAME_M1,
    "M5":  mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15,
    "M30": mt5.TIMEFRAME_M30,
    "H1":  mt5.TIMEFRAME_H1,
    "H4":  mt5.TIMEFRAME_H4,
    "D1":  mt5.TIMEFRAME_D1,
    "W1":  mt5.TIMEFRAME_W1,
    "MN1": mt5.TIMEFRAME_MN1,
}

_running = True


# ── MT5 helpers ───────────────────────────────────────────────────────────────

def connect_mt5() -> bool:
    if not mt5.initialize():
        logger.error(f"MT5 initialize() failed: {mt5.last_error()}")
        return False
    if config.MT5_LOGIN and config.MT5_PASSWORD and config.MT5_SERVER:
        ok = mt5.login(
            login    = config.MT5_LOGIN,
            password = config.MT5_PASSWORD,
            server   = config.MT5_SERVER,
        )
        if not ok:
            logger.error(f"MT5 login failed: {mt5.last_error()}")
            mt5.shutdown()
            return False
        logger.info(
            f"MT5 logged in | account={config.MT5_LOGIN} | server={config.MT5_SERVER}"
        )
    return True


def ensure_symbol_visible(canonical: str) -> bool:
    broker_sym = config.to_broker_symbol(canonical)
    info = mt5.symbol_info(broker_sym)
    if info is None:
        logger.error(f"Symbol '{broker_sym}' not found in MT5.")
        return False
    if not info.visible:
        if not mt5.symbol_select(broker_sym, True):
            logger.error(f"Failed to add '{broker_sym}' to Market Watch.")
            return False
        logger.info(f"'{broker_sym}' added to Market Watch.")
    return True


def fetch_bars(canonical: str, tf_str: str, count: int) -> list:
    """Fetch last `count` completed bars for a symbol+timeframe."""
    tf_int = TIMEFRAME_MAP.get(tf_str)
    if tf_int is None:
        logger.error(f"Unknown timeframe: {tf_str}")
        return []
    broker_sym = config.to_broker_symbol(canonical)
    rates = mt5.copy_rates_from_pos(broker_sym, tf_int, 0, count + 1)
    if rates is None or len(rates) == 0:
        logger.warning(f"{canonical} [{tf_str}]: No bars returned.")
        return []
    df = pd.DataFrame(rates)
    df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.rename(columns={"tick_volume": "volume"})
    df = df.iloc[:-1]  # drop the currently forming bar
    return df[["timestamp", "open", "high", "low", "close", "volume"]].to_dict("records")


def get_latest_bar(canonical: str, tf_str: str) -> Optional[dict]:
    """Fetch only the most recently completed bar."""
    tf_int = TIMEFRAME_MAP.get(tf_str)
    if tf_int is None:
        return None
    broker_sym = config.to_broker_symbol(canonical)
    rates = mt5.copy_rates_from_pos(broker_sym, tf_int, 1, 1)
    if rates is None or len(rates) == 0:
        return None
    r = rates[0]
    return {
        "timestamp": pd.Timestamp(r["time"], unit="s", tz="UTC"),
        "open":      float(r["open"]),
        "high":      float(r["high"]),
        "low":       float(r["low"]),
        "close":     float(r["close"]),
        "volume":    float(r["tick_volume"]),
    }


def get_live_candle(canonical: str, tf_str: str) -> Optional[dict]:
    """
    Fetch the currently-forming (live) candle's high/low.
    Uses offset=0 which returns the bar currently being built.
    Used to detect intra-bar liq-runs for M1.
    """
    tf_int = TIMEFRAME_MAP.get(tf_str)
    if tf_int is None:
        return None
    broker_sym = config.to_broker_symbol(canonical)
    rates = mt5.copy_rates_from_pos(broker_sym, tf_int, 0, 1)
    if rates is None or len(rates) == 0:
        return None
    r = rates[0]
    return {
        "timestamp": pd.Timestamp(r["time"], unit="s", tz="UTC"),
        "high": float(r["high"]),
        "low":  float(r["low"]),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    global _running

    # ── 1. Validate config ────────────────────────────────────────────────
    try:
        config.validate()
    except EnvironmentError as e:
        print(f"[CONFIG ERROR] {e}")
        sys.exit(1)

    # ── 2. Logging ────────────────────────────────────────────────────────
    setup_logging(config.LOG_FILE)
    logger.info("=" * 60)
    logger.info("Trading Bot starting up (MT5 / Exness)")
    logger.info(f"Server      : {config.MT5_SERVER}")
    logger.info(f"Symbols     : {config.SYMBOLS}")
    logger.info(f"Lot size    : {config.TRADE_LOT_SIZE}")
    logger.info(f"Threshold   : {config.SIGNAL_THRESHOLD}")
    logger.info(f"Poll every  : {config.POLL_INTERVAL_SECONDS}s")
    logger.info("Active alignments:")
    for bias_tf, entry_tf in config.ACTIVE_ALIGNMENTS:
        logger.info(f"  {bias_tf:>4} (bias) → {entry_tf:>4} (entry)")
    logger.info("=" * 60)

    # ── 3. Connect to MT5 ─────────────────────────────────────────────────
    if not connect_mt5():
        logger.error("Could not connect to MT5 terminal.")
        sys.exit(1)

    # ── 4. Validate symbols ───────────────────────────────────────────────
    valid_symbols = []
    for sym in config.SYMBOLS:
        if ensure_symbol_visible(sym):
            valid_symbols.append(sym)
        else:
            logger.warning(f"Skipping '{sym}' — not available.")

    # Ensure crypto symbols are visible (best-effort)
    crypto_cs_available = []
    for pair in config.CRYPTO_SYMBOLS:
        broker_sym = config.to_broker_symbol(pair)
        info = mt5.symbol_info(broker_sym)
        if info is not None:
            if not info.visible:
                mt5.symbol_select(broker_sym, True)
            crypto_cs_available.append(pair)
        else:
            logger.debug(f"Crypto symbol '{broker_sym}' not available — skipping.")
    if crypto_cs_available:
        logger.info(f"Crypto symbols available: {crypto_cs_available}")

    # Ensure metals symbols are visible (best-effort)
    metals_cs_available = []
    for pair in config.METALS_SYMBOLS:
        broker_sym = config.to_broker_symbol(pair)
        info = mt5.symbol_info(broker_sym)
        if info is not None:
            if not info.visible:
                mt5.symbol_select(broker_sym, True)
            metals_cs_available.append(pair)
        else:
            logger.debug(f"Metals symbol '{broker_sym}' not available — skipping.")
    if metals_cs_available:
        logger.info(f"Metals symbols available: {metals_cs_available}")

    # Ensure indices are visible in Market Watch (fixed set)
    indices_available = []
    for sym in config.INDICES_SYMBOLS:
        broker_sym = config.to_broker_symbol(sym)
        info = mt5.symbol_info(broker_sym)
        if info is not None:
            if not info.visible:
                mt5.symbol_select(broker_sym, True)
            indices_available.append(sym)
        else:
            logger.debug(f"Index '{broker_sym}' not available — skipping.")
    if indices_available:
        logger.info(f"Indices available: {indices_available}")

    # Ensure commodities are visible in Market Watch (fixed set)
    commodities_available = []
    for sym in config.COMMODITIES_SYMBOLS:
        broker_sym = config.to_broker_symbol(sym)
        info = mt5.symbol_info(broker_sym)
        if info is not None:
            if not info.visible:
                mt5.symbol_select(broker_sym, True)
            commodities_available.append(sym)
        else:
            logger.debug(f"Commodity '{broker_sym}' not available — skipping.")
    if commodities_available:
        logger.info(f"Commodities available: {commodities_available}")

    if not valid_symbols:
        logger.error("No valid symbols. Exiting.")
        mt5.shutdown()
        sys.exit(1)

    # ── 5. Initialize Trader + StreamHandler ──────────────────────────────
    trader  = Trader(
        magic    = config.MAGIC_NUMBER,
        lot_size = config.TRADE_LOT_SIZE,
        slippage = config.MAX_SLIPPAGE,
    )
    handler = StreamHandler(trader=trader)

    acct = trader.get_account_summary()
    if acct:
        logger.info(
            f"Account | login={acct['login']} | "
            f"balance={acct['balance']:,.2f} {acct['currency']} | "
            f"equity={acct['equity']:,.2f} | "
            f"free_margin={acct['free_margin']:,.2f} | "
            f"leverage=1:{acct['leverage']}"
        )

    # ── 7. Seed bar history and trigger initial CS V2 snapshots ──────────
    # CS V2 computes snapshots from OHLC bar data directly — no separate
    # price history seeding needed. Just seed bars and let on_new_bar
    # trigger _compute_v2_snapshot on the first new candle per timeframe.
    #
    # For initial snapshots on startup, we manually trigger them here
    # after bars are seeded for all symbols.

    def _fetch_bars_for_seeder(sym: str, tf: str) -> list:
        return fetch_bars(sym, tf, config.FEATURE_WINDOW)

    # Seed forex base symbols
    for sym in valid_symbols:
        for tf in config.REQUIRED_TIMEFRAMES:
            bars = fetch_bars(sym, tf, config.FEATURE_WINDOW)
            if bars:
                handler.seed_bars(sym, tf, bars)
            else:
                logger.warning(f"{sym} [{tf}]: No historical bars — will warm up live.")
        # Seed forex session engine (use first valid forex symbol)
        h4_bars = fetch_bars(sym, "H4", 50)
        if h4_bars:
            handler.seed_session_bars(h4_bars, asset_class="forex")
        break  # only need to seed session once

    # Seed indices bar history
    for sym in indices_available:
        for tf in config.REQUIRED_TIMEFRAMES:
            bars = fetch_bars(sym, tf, config.FEATURE_WINDOW)
            if bars:
                handler.seed_bars(sym, tf, bars)
            else:
                logger.warning(f"{sym} [{tf}]: No historical bars.")
    if indices_available:
        h4_idx = fetch_bars(indices_available[0], "H4", 50)
        if h4_idx:
            handler.seed_session_bars(h4_idx, asset_class="indices")
            logger.info(f"Indices session engine seeded from {indices_available[0]}")

    # Seed commodities bar history
    for sym in commodities_available:
        for tf in config.REQUIRED_TIMEFRAMES:
            bars = fetch_bars(sym, tf, config.FEATURE_WINDOW)
            if bars:
                handler.seed_bars(sym, tf, bars)
            else:
                logger.warning(f"{sym} [{tf}]: No historical bars.")
    if commodities_available:
        h4_com = fetch_bars(commodities_available[0], "H4", 50)
        if h4_com:
            handler.seed_session_bars(h4_com, asset_class="commodities")
            logger.info(f"Commodities session engine seeded from {commodities_available[0]}")

    # Seed metals bar history
    valid_metals_pairs = []
    for sym in metals_cs_available:
        if sym not in handler.get_active_symbols():
            handler._init_symbol(sym)
        for tf in config.REQUIRED_TIMEFRAMES:
            bars = fetch_bars(sym, tf, config.FEATURE_WINDOW)
            if bars:
                handler.seed_bars(sym, tf, bars)
        valid_metals_pairs.append(sym)
    if valid_metals_pairs:
        h4_metals = fetch_bars(valid_metals_pairs[0], "H4", 50)
        if h4_metals:
            handler.seed_session_bars(h4_metals, asset_class="metals")
            logger.info(f"Metals session engine seeded from {valid_metals_pairs[0]}")
        logger.info(f"Metals symbols seeded: {valid_metals_pairs}")

    # ── Seed ALL 28 forex pairs before computing CS V2 snapshots ─────────
    # CS V2 needs all 28 pairs to score all 8 currencies correctly.
    # Without all pairs, most currencies show 0 pairs scored and 0 avg.
    logger.info("Seeding all forex pairs for CS V2 scoring...")
    all_forex_available = []
    for sym in config.FOREX_ALL_PAIRS:
        if ensure_symbol_visible(sym):
            if sym not in handler.get_active_symbols():
                handler._init_symbol(sym)
            for tf in config.REQUIRED_TIMEFRAMES:
                bars = fetch_bars(sym, tf, config.FEATURE_WINDOW)
                if bars:
                    handler.seed_bars(sym, tf, bars)
            all_forex_available.append(sym)
        else:
            logger.debug(f"Forex pair '{sym}' not available — skipping.")
    logger.info(f"All forex pairs seeded: {len(all_forex_available)}/28")

    # Seed crypto bar history
    valid_crypto_pairs = []
    for sym in crypto_cs_available:
        if sym not in handler.get_active_symbols():
            handler._init_symbol(sym)
        for tf in config.REQUIRED_TIMEFRAMES:
            bars = fetch_bars(sym, tf, config.FEATURE_WINDOW)
            if bars:
                handler.seed_bars(sym, tf, bars)
        valid_crypto_pairs.append(sym)
    if valid_crypto_pairs:
        h4_crypto = fetch_bars(valid_crypto_pairs[0], "H4", 50)
        if h4_crypto:
            handler.seed_session_bars(h4_crypto, asset_class="crypto")
            logger.info(f"Crypto session engine seeded from {valid_crypto_pairs[0]}")
        logger.info(f"Crypto symbols seeded: {valid_crypto_pairs}")

    # ── 7b. Initial CS V2 snapshots ───────────────────────────────────────
    # On startup, compute a V2 snapshot for each bias timeframe ONLY if
    # that period does not already have a snapshot in cs_bias_history.json.
    # This prevents overwriting existing data when the bot restarts mid-day.
    #
    # Rules:
    #   MN1 → compute only if this month has no monthly_snapshot
    #   W1  → compute only if this week has no weekly_snapshot
    #   D1  → compute only if today has no daily_snapshot
    #   H4  → compute only if the current 4H slot has no snapshot
    #   H1  → compute only if the current 1H slot has no snapshot
    import pandas as _pd
    for bias_tf, _ in config.ACTIVE_ALIGNMENTS:
        now_utc = _pd.Timestamp.now(tz="UTC")
        if handler._cs_engine_v2.has_snapshot_for_period(bias_tf):
            logger.info(f"CS V2 [{bias_tf}]: snapshot already exists for this period — skipping startup recompute")
        else:
            handler._compute_v2_snapshot(bias_tf, now_utc)
            logger.info(f"CS V2 [{bias_tf}]: computed fresh startup snapshot")

    # Build initial forex pair list from CS V2 D1 snapshot
    v2_d1_snapshot = handler._cs_engine_v2.get_snapshot("D1")
    if v2_d1_snapshot:
        forex_pairs = config.get_forex_symbols_to_monitor(handler._cs_engine_v2, bias_tf="D1")
        logger.info(
            f"CS V2 D1 Strong={v2_d1_snapshot.strong_group} "
            f"Weak={v2_d1_snapshot.weak_group} "
            f"Pairs to monitor ({len(forex_pairs)}): {forex_pairs}"
        )
        valid_forex_pairs = [p for p in forex_pairs if ensure_symbol_visible(p)]
        if valid_forex_pairs:
            added = handler.add_forex_symbols(valid_forex_pairs, _fetch_bars_for_seeder)
            logger.info(f"Forex pairs added to monitor: {added}")
    else:
        # No D1 snapshot yet — seed base symbols only
        logger.info("CS V2: No D1 snapshot on startup — monitoring base symbols only.")

    # ── 7c. Restore M1 Window 2 flags from seeded bar history ────────────
    # Two checks run here on startup:
    #
    # CHECK 1 — Window 2 (closed liq-run candle):
    #   If the most recently closed bias TF bar was a liq-run (candle B),
    #   arm Window 2 so the bot immediately watches the entry TF (candle C live).
    #
    # CHECK 2 — Today's liq-run (restart recovery):
    #   If ANY liq-run happened on the bias TF during the current period
    #   (today for D1/H4, this week for W1, this month for MN1),
    #   AND the entry TF setup is still valid (not yet triggered),
    #   arm Window 2 so the bot resumes watching from where it left off.
    #   This handles restarts after internet drops or manual stops.
    #
    # Neither check changes Window 0 (live sweep detection via update_live_liq_runs).

    logger.info("Checking for active liq-run windows from seeded history...")
    armed_count = 0
    now_utc = _pd.Timestamp.now(tz="UTC")

    from execution.bot.strategy.market_state import MarketState, ChangeOfFlow

    for sym in handler.get_active_symbols():
        for bias_tf, entry_tf in config.ACTIVE_ALIGNMENTS:
            bias_analyser  = handler._analysers.get(sym, {}).get(bias_tf)
            entry_analyser = handler._analysers.get(sym, {}).get(entry_tf)
            if bias_analyser is None or entry_analyser is None:
                continue

            bias_state  = bias_analyser.state
            entry_state = entry_analyser.state
            key = (sym, bias_tf)

            if key in handler._m1_window2_active:
                continue  # already armed

            liq_bar_time = bias_state.liq_run_bar_time
            if liq_bar_time is None:
                continue

            liq_ts = _pd.Timestamp(liq_bar_time)
            if liq_ts.tzinfo is None:
                liq_ts = liq_ts.tz_localize("UTC")

            # ── Period check per bias TF ──────────────────────────────────
            # Determine if the liq-run is still relevant (within current period)
            in_period = False
            if bias_tf in ("H4", "D1", "H1"):
                # Same calendar day (UTC)
                in_period = liq_ts.date() == now_utc.date()
            elif bias_tf == "W1":
                # Same ISO week
                in_period = (liq_ts.isocalendar()[:2] == now_utc.isocalendar()[:2])
            elif bias_tf == "MN1":
                # Same month
                in_period = (liq_ts.year == now_utc.year and liq_ts.month == now_utc.month)
            else:
                in_period = liq_ts.date() == now_utc.date()

            if not in_period:
                continue

            # ── Entry TF validity check ───────────────────────────────────
            # Determine HTF bias direction from bias state
            if bias_state.state in (MarketState.TREND_BUY,
                                     MarketState.CONSOLIDATION_INCLINED_BUY):
                htf_dir = "bullish"
            elif bias_state.state in (MarketState.TREND_SELL,
                                       MarketState.CONSOLIDATION_INCLINED_SELL):
                htf_dir = "bearish"
            else:
                continue  # bias not clear, skip

            # Check entry TF — is setup still actionable?
            if htf_dir == "bearish":
                setup_valid = (
                    # Still in consolidation — waiting for breakout below consol_low
                    entry_state.state in (
                        MarketState.CONSOLIDATION,
                        MarketState.CONSOLIDATION_INCLINED_SELL,
                        MarketState.CONSOLIDATION_INCLINED_BUY,
                    )
                    # OR CoF bearish detected but not yet confirmed
                    or (entry_state.change_of_flow == ChangeOfFlow.BEARISH
                        and not entry_state.cof_confirmed)
                )
            else:  # bullish
                setup_valid = (
                    entry_state.state in (
                        MarketState.CONSOLIDATION,
                        MarketState.CONSOLIDATION_INCLINED_BUY,
                        MarketState.CONSOLIDATION_INCLINED_SELL,
                    )
                    or (entry_state.change_of_flow == ChangeOfFlow.BULLISH
                        and not entry_state.cof_confirmed)
                )

            if setup_valid:
                handler._m1_window2_active[key] = True
                armed_count += 1
                logger.info(
                    f"M1 W2 restored (today's liq-run) | {sym} [{bias_tf}→{entry_tf}] | "
                    f"liq-run={str(liq_ts)[:19]} UTC | "
                    f"entry_state={entry_state.state.value} | {htf_dir}"
                )
    if armed_count:
        logger.info(f"M1 Window 2: {armed_count} flag(s) restored from seeded history")
    else:
        logger.info("M1 Window 2: no active liq-run windows found in seeded history")

    # ── 7d. Prime live liq-run flags before polling loop starts ──────────
    # update_live_liq_runs normally runs every 5 seconds inside the loop.
    # Call it once here on startup so live_liq_run is populated immediately
    # — no 5-second delay before M1 Window 0 can detect an active sweep.
    logger.info("Priming live liq-run flags from current live candles...")
    handler.update_live_liq_runs(get_live_candle)
    logger.info("Live liq-run flags primed.")

    # ── 7e. Restart recovery — detect if live candle ran liquidity ────────
    # On restart, the in-memory live_liq_run flag is lost. We recover by:
    # 1. Fetching the current live candle's high/low from MT5
    # 2. Comparing against the last completed bar's high/low
    # 3. If the live candle has already run the liquidity level (even if
    #    price has since come back), check the entry TF state
    # 4. If the entry opportunity has not already been missed, arm the
    #    dedicated M1 restart recovery watcher.
    #
    # Fractal: applies to H4, D1, W1, MN1 bias timeframes identically.
    #   H4  → live H4 candle ran prev H4 high/low → check M15
    #   D1  → live D1 candle ran yesterday's high/low → check H1
    #   W1  → live W1 candle ran last week's high/low → check H4
    #   MN1 → live MN1 candle ran last month's high/low → check D1

    logger.info("Checking restart recovery: live candle vs previous bar liquidity...")
    recovery_count = 0

    for sym in handler.get_active_symbols():
        for bias_tf, entry_tf in config.ACTIVE_ALIGNMENTS:
            key = (sym, bias_tf)
            if handler._m1_window2_active.get(key):
                continue  # already armed by closed-candle Window 2 recovery
            if handler._m1_restart_recovery_active.get(key):
                continue

            # Get bias TF market state
            bias_analyser = handler._analysers.get(sym, {}).get(bias_tf)
            if bias_analyser is None:
                continue
            bias_state = bias_analyser.state

            # Determine direction from bias TF state
            if bias_state.state in (MarketState.TREND_SELL,
                                     MarketState.CONSOLIDATION_INCLINED_SELL):
                direction = "bearish"
            elif bias_state.state in (MarketState.TREND_BUY,
                                       MarketState.CONSOLIDATION_INCLINED_BUY):
                direction = "bullish"
            else:
                continue  # no clear bias — skip

            # Get last completed bias TF bar (the liquidity level)
            bias_bars = list(handler._bars.get(sym, {}).get(bias_tf, []))
            if not bias_bars:
                continue
            prev_bar = bias_bars[-1]

            # Get current live bias TF candle from MT5
            live = get_live_candle(sym, bias_tf)
            if live is None:
                continue

            # Check if live candle has run the liquidity level
            # Using >= to catch cases where price exactly touched the level
            if direction == "bearish":
                ran_liq = live["high"] >= float(prev_bar["high"])
                direction_int = -1
            else:
                ran_liq = live["low"] <= float(prev_bar["low"])
                direction_int = 1

            if not ran_liq:
                continue

            should_arm, recovery_reason = handler.should_arm_m1_restart_recovery(
                symbol    = sym,
                bias_tf   = bias_tf,
                entry_tf  = entry_tf,
                direction = direction_int,
                live      = live,
                prev_bar  = prev_bar,
            )

            if should_arm:
                entry_state = handler._analysers[sym][entry_tf].state
                handler._m1_restart_recovery_active[key] = {
                    "symbol":       sym,
                    "bias_tf":      bias_tf,
                    "entry_tf":     entry_tf,
                    "direction":    direction_int,
                    "live_open":    live.get("timestamp"),
                    "liq_level":    float(prev_bar["high"] if direction_int == -1 else prev_bar["low"]),
                    "armed_reason": recovery_reason,
                }
                recovery_count += 1
                logger.info(
                    f"M1 RESTART RECOVERY | {sym} [{bias_tf}→{entry_tf}] | "
                    f"{direction} | live ran prev bar liquidity | "
                    f"live_high={live['high']:.5f} prev_high={float(prev_bar['high']):.5f} | "
                    f"live_low={live['low']:.5f} prev_low={float(prev_bar['low']):.5f} | "
                    f"entry_state={entry_state.state.value} | armed"
                )
            else:
                if "already" in recovery_reason:
                    handler._m1_restart_recovery_blocked[key] = recovery_reason
                logger.info(
                    f"M1 RESTART RECOVERY SKIPPED | {sym} [{bias_tf}→{entry_tf}] | "
                    f"{direction} | {recovery_reason}"
                )

    if recovery_count:
        logger.info(f"M1 restart recovery: {recovery_count} flag(s) armed from live candle check")
    else:
        logger.info("M1 restart recovery: no active live liq-run setups found")

    # ── 7f. M4 restart recovery — rediscover C3/C4 session liquidity ───────
    # M4 is H4→M15 only. If the bot restarts after C3 has already run C2
    # liquidity, recover the setup and keep watching M15 for the turn. If M15
    # already turned and moved while the bot was offline, block this H4 candle
    # so the bot does not chase the completed setup.
    if ("H4", "M15") in config.ACTIVE_ALIGNMENTS:
        from execution.bot.strategy.session import get_asset_class

        logger.info("Checking M4 restart recovery: C3/C4 session liquidity...")
        m4_recovery_count = 0

        for sym in handler.get_active_symbols():
            key = (sym, "H4")
            if handler._m4_restart_recovery_active.get(key):
                continue
            if handler._m4_restart_recovery_blocked.get(key):
                continue
            if not handler._cs_engine_v2.is_symbol_tradeable_for_bias(sym, "H4"):
                continue

            bias_analyser = handler._analysers.get(sym, {}).get("H4")
            entry_analyser = handler._analysers.get(sym, {}).get("M15")
            if bias_analyser is None or entry_analyser is None:
                continue

            bias_state = bias_analyser.state
            if bias_state.state in (MarketState.TREND_BUY,
                                     MarketState.CONSOLIDATION_INCLINED_BUY):
                direction = "bullish"
                direction_int = 1
            elif bias_state.state in (MarketState.TREND_SELL,
                                       MarketState.CONSOLIDATION_INCLINED_SELL):
                direction = "bearish"
                direction_int = -1
            else:
                continue

            asset_class = get_asset_class(sym)
            session = handler._session_engines.get(
                asset_class, handler._session_engines["forex"]
            )
            session_hours = getattr(session, "_session_hours", config.H4_SESSION_UTC)
            if len(session_hours) < 4:
                continue

            c1 = session.get_candle(1)
            c2 = session.get_candle(2)
            c3 = session.get_candle(3)
            if c1 is None or c2 is None:
                continue

            if direction_int == 1:
                session_aligned = c1.is_bullish and c2.is_bullish
            else:
                session_aligned = c1.is_bearish and c2.is_bearish
            if not session_aligned:
                continue

            live = get_live_candle(sym, "H4")
            if live is None or live.get("timestamp") is None:
                continue

            live_open = pd.Timestamp(live["timestamp"])
            if live_open.tzinfo is None:
                live_open = live_open.tz_localize("UTC")
            live_hour = live_open.hour
            c3_hour = session_hours[2]
            c4_hour = session_hours[3]

            ran_liq = False
            window = ""
            recovery_start = live_open
            if live_hour == c3_hour:
                if direction_int == 1:
                    ran_liq = live["low"] <= float(c2.low)
                else:
                    ran_liq = live["high"] >= float(c2.high)
                window = "C3 live"

                if ran_liq:
                    bias_state.live_liq_run = True
                    bias_state.live_liq_run_direction = direction_int
                    bias_state.liq_run_direction = direction_int
                    bias_state.liq_run_bar_time = live_open
                    bias_state.liq_run_candle_high = float(live["high"])
                    bias_state.liq_run_candle_low = float(live["low"])

            elif live_hour == c4_hour and c3 is not None:
                if direction_int == 1:
                    ran_liq = c3.low <= c2.low and c3.close > c2.low
                else:
                    ran_liq = c3.high >= c2.high and c3.close < c2.high
                window = "C4 live after C3 sweep"
                recovery_start = pd.Timestamp(c3.timestamp)
                if recovery_start.tzinfo is None:
                    recovery_start = recovery_start.tz_localize("UTC")

                if ran_liq:
                    bias_state.liquidity_run = True
                    bias_state.liq_run_direction = direction_int
                    bias_state.liq_run_bar_time = pd.Timestamp(c3.timestamp)
                    bias_state.liq_run_candle_high = float(c3.high)
                    bias_state.liq_run_candle_low = float(c3.low)
            else:
                continue

            if not ran_liq:
                continue

            should_arm, recovery_reason = handler.should_arm_m4_restart_recovery(
                symbol    = sym,
                direction = direction_int,
                live_open = recovery_start,
            )

            if should_arm:
                entry_state = entry_analyser.state
                handler._m4_restart_recovery_active[key] = {
                    "symbol":       sym,
                    "bias_tf":      "H4",
                    "entry_tf":     "M15",
                    "direction":    direction_int,
                    "live_open":    live_open,
                    "recovery_start": recovery_start,
                    "window":       window,
                    "armed_reason": recovery_reason,
                }
                m4_recovery_count += 1
                logger.info(
                    f"M4 RESTART RECOVERY | {sym} [H4→M15] | "
                    f"{direction} | {window} ran C2 liquidity | "
                    f"C2_high={float(c2.high):.5f} C2_low={float(c2.low):.5f} | "
                    f"entry_state={entry_state.state.value} | armed"
                )
            else:
                if "already" in recovery_reason:
                    handler._m4_restart_recovery_blocked[key] = recovery_reason
                logger.info(
                    f"M4 RESTART RECOVERY SKIPPED | {sym} [H4→M15] | "
                    f"{direction} | {window} | {recovery_reason}"
                )

        if m4_recovery_count:
            logger.info(f"M4 restart recovery: {m4_recovery_count} flag(s) armed from session check")
        else:
            logger.info("M4 restart recovery: no active C3/C4 liq-run setups found")

    # ── 7g. M7 restart recovery — rediscover live-bias 61.8% touch ───────
    logger.info("Checking M7 restart recovery: live bias candle vs 61.8% retracement...")
    m7_recovery_count = 0
    m7_alignments = {
        ("H4", "M15"),
        ("D1", "H1"),
        ("W1", "H4"),
    }

    for sym in handler.get_active_symbols():
        for bias_tf, entry_tf in config.ACTIVE_ALIGNMENTS:
            if (bias_tf, entry_tf) not in m7_alignments:
                continue

            key = (sym, bias_tf)
            if handler._m7_restart_recovery_active.get(key):
                continue
            if handler._m7_restart_recovery_blocked.get(key):
                continue
            if not handler._cs_engine_v2.is_symbol_tradeable_for_bias(sym, bias_tf):
                continue

            bias_analyser = handler._analysers.get(sym, {}).get(bias_tf)
            entry_analyser = handler._analysers.get(sym, {}).get(entry_tf)
            if bias_analyser is None or entry_analyser is None:
                continue

            bias_state = bias_analyser.state
            if bias_state.state in (MarketState.TREND_BUY,
                                     MarketState.CONSOLIDATION_INCLINED_BUY):
                direction = "bullish"
                direction_int = 1
            elif bias_state.state in (MarketState.TREND_SELL,
                                       MarketState.CONSOLIDATION_INCLINED_SELL):
                direction = "bearish"
                direction_int = -1
            else:
                continue

            bias_bars = list(handler._bars.get(sym, {}).get(bias_tf, []))
            if not bias_bars:
                continue
            prev_bias = bias_bars[-1]
            pb_high = float(prev_bias["high"])
            pb_low = float(prev_bias["low"])
            pb_range = pb_high - pb_low
            if pb_range <= 0:
                continue

            level_618 = pb_low + pb_range * 0.618
            level_382 = pb_high - pb_range * 0.618

            live = get_live_candle(sym, bias_tf)
            if live is None or live.get("timestamp") is None:
                continue

            if direction_int == 1:
                reached = float(live["low"]) <= level_382
                retracement_level = level_382
            else:
                reached = float(live["high"]) >= level_618
                retracement_level = level_618

            if not reached:
                continue

            live_open = pd.Timestamp(live["timestamp"])
            if live_open.tzinfo is None:
                live_open = live_open.tz_localize("UTC")

            should_arm, recovery_reason = handler.should_arm_m7_restart_recovery(
                symbol    = sym,
                bias_tf   = bias_tf,
                entry_tf  = entry_tf,
                direction = direction_int,
                live_open = live_open,
            )

            if should_arm:
                entry_state = entry_analyser.state
                handler._m7_restart_recovery_active[key] = {
                    "symbol":       sym,
                    "bias_tf":      bias_tf,
                    "entry_tf":     entry_tf,
                    "direction":    direction_int,
                    "live_open":    live_open,
                    "level":        retracement_level,
                    "armed_reason": recovery_reason,
                }
                m7_recovery_count += 1
                logger.info(
                    f"M7 RESTART RECOVERY | {sym} [{bias_tf}->{entry_tf}] | "
                    f"{direction} | live bias reached 61.8% | "
                    f"level={retracement_level:.5f} | "
                    f"live_high={float(live['high']):.5f} live_low={float(live['low']):.5f} | "
                    f"entry_state={entry_state.state.value} | armed"
                )
            else:
                if "already" in recovery_reason:
                    handler._m7_restart_recovery_blocked[key] = recovery_reason
                logger.info(
                    f"M7 RESTART RECOVERY SKIPPED | {sym} [{bias_tf}->{entry_tf}] | "
                    f"{direction} | {recovery_reason}"
                )

    if m7_recovery_count:
        logger.info(f"M7 restart recovery: {m7_recovery_count} flag(s) armed from live bias check")
    else:
        logger.info("M7 restart recovery: no active 61.8% retracement setups found")

    # ── 8. Track last bar times per symbol per timeframe ──────────────────
    # {symbol: {timeframe: last_seen_timestamp}}
    _all_fixed = (
        list(valid_symbols)
        + list(indices_available)
        + list(commodities_available)
        + list(valid_metals_pairs)
        + list(valid_crypto_pairs)
    )
    last_seen: Dict[str, Dict[str, pd.Timestamp]] = {
        sym: {} for sym in _all_fixed
    }
    _min_ts = pd.Timestamp.min.tz_localize("UTC")

    for sym in _all_fixed:
        for tf in config.REQUIRED_TIMEFRAMES:
            bar = get_latest_bar(sym, tf)
            if bar:
                last_seen[sym][tf] = pd.Timestamp(bar["timestamp"])
            else:
                last_seen[sym][tf] = _min_ts

    # ── 9. Graceful shutdown ──────────────────────────────────────────────
    def shutdown(signum, frame):
        global _running
        logger.info("Shutdown signal received.")
        _running = False
        send_alert(
            "Trading bot shutting down.",
            discord_url      = config.DISCORD_WEBHOOK_URL,
            telegram_token   = config.TELEGRAM_BOT_TOKEN,
            telegram_chat_id = config.TELEGRAM_CHAT_ID,
        )

    signal.signal(signal.SIGINT,  shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # ── 10. Start ─────────────────────────────────────────────────────────
    alignment_str = ", ".join(f"{b}→{e}" for b, e in config.ACTIVE_ALIGNMENTS)
    send_alert(
        f"Trading bot started | {', '.join(valid_symbols)} | {alignment_str}",
        discord_url      = config.DISCORD_WEBHOOK_URL,
        telegram_token   = config.TELEGRAM_BOT_TOKEN,
        telegram_chat_id = config.TELEGRAM_CHAT_ID,
    )
    logger.info("Polling loop started. Press CTRL+C to stop.")

    # ── Cancel any stale M2 limit orders from previous sessions ──────────
    stale_orders = trader.get_pending_orders()
    if stale_orders:
        logger.info(f"Cancelling {len(stale_orders)} stale pending order(s) from previous session...")
        for order in stale_orders:
            if trader.cancel_order(order["ticket"]):
                logger.info(f"Cancelled stale order: {order['symbol']} ticket={order['ticket']}")
            else:
                logger.warning(f"Could not cancel stale order: ticket={order['ticket']}")

    loop_count = 0  # track iterations for periodic tasks

    # ── 11. Polling loop ──────────────────────────────────────────────────
    while _running:
        loop_start = time.time()
        loop_count += 1

        # ── Check if any M2 limit orders got filled ───────────────────────
        handler.check_filled_limit_orders()

        # ── Update intra-bar liq-run flags (for M1 live detection) ───────
        handler.update_live_liq_runs(get_live_candle)

        # ── Check if any open positions have closed (for ML labeling) ─────
        handler.check_closed_positions()

        # ── Daily ML training (silent background, rules still drive entries) ─
        handler.maybe_train_ml_model()

        # ── Refresh forex pairs every 60 loops (~5 min at 5s poll) ───────
        if loop_count % 60 == 0:
            # Use CS V2 D1 snapshot for pair selection
            v2_snap = handler._cs_engine_v2.get_snapshot("D1")
            if v2_snap is not None:
                new_forex_pairs = config.get_forex_symbols_to_monitor(
                    handler._cs_engine_v2, bias_tf="D1"
                )
                valid_new = [p for p in new_forex_pairs if ensure_symbol_visible(p)]
                if valid_new:
                    handler.update_forex_pairs(valid_new, _fetch_bars_for_seeder)
                logger.info(
                    f"CS V2 D1 refresh: Strong={v2_snap.strong_group} "
                    f"Weak={v2_snap.weak_group}"
                )

        for sym in handler.get_active_symbols():
            for tf in config.REQUIRED_TIMEFRAMES:
                try:
                    bar = get_latest_bar(sym, tf)
                    if bar is None:
                        continue

                    bar_time = pd.Timestamp(bar["timestamp"])
                    # Use setdefault so dynamically added symbols work
                    sym_times = last_seen.setdefault(sym, {})
                    if bar_time > sym_times.get(tf, _min_ts):
                        sym_times[tf] = bar_time
                        handler.on_new_bar(sym, tf, bar)

                except Exception as e:
                    logger.error(
                        f"{sym} [{tf}]: Error in polling loop: {e}",
                        exc_info=True,
                    )

        elapsed    = time.time() - loop_start
        sleep_time = max(0.0, config.POLL_INTERVAL_SECONDS - elapsed)
        time.sleep(sleep_time)

    logger.info("Shutting down MT5.")
    mt5.shutdown()
    logger.info("Bot stopped.")


if __name__ == "__main__":
    main()
