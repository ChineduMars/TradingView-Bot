"""
session.py
----------
Session Engine — tracks the 4 key H4 session candles used in M3, M4, M5.

Exness H4 boundaries (UTC): 00:00, 04:00, 08:00, 12:00, 16:00, 20:00
All asset classes use the same 4H times on Exness.

The 4 session candles used in entry models:
  C1 = 00:00 UTC  (Asia open)
  C2 = 04:00 UTC  (Asia mid)
  C3 = 08:00 UTC  (Pre-London)
  C4 = 12:00 UTC  (London open / execution)

NOTE: When migrating to Pepperstone, update H4_SESSION_UTC in config.py.
Pepperstone uses [21, 1, 5, 9] UTC (winter) or [21, 1, 5, 9] UTC (summer).
No other code changes needed.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ── Session schedule — reads from config (single source of truth) ─────────────
# Exness: H4_SESSION_UTC = [0, 4, 8, 12] in config.py
# Pepperstone: change config.H4_SESSION_UTC to [21, 1, 5, 9] — nothing else needed.
try:
    import sys
    from pathlib import Path
    _root = Path(__file__).resolve().parents[3]
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))
    from execution.bot.config import H4_SESSION_UTC
except ImportError:
    H4_SESSION_UTC = [0, 4, 8, 12]   # Exness default

H4_SESSION_LABELS = {h: f"C{i+1}" for i, h in enumerate(H4_SESSION_UTC)}

SESSION_SCHEDULES = {
    "forex":       (H4_SESSION_UTC, H4_SESSION_LABELS),
    "metals":      (H4_SESSION_UTC, H4_SESSION_LABELS),
    "commodities": (H4_SESSION_UTC, H4_SESSION_LABELS),
    "indices":     (H4_SESSION_UTC, H4_SESSION_LABELS),
    "crypto":      (H4_SESSION_UTC, H4_SESSION_LABELS),
}

DEFAULT_SESSION_HOURS  = H4_SESSION_UTC
DEFAULT_SESSION_LABELS = H4_SESSION_LABELS


def get_session_schedule(asset_class: str):
    """Return (hours, labels) for the given asset class."""
    return SESSION_SCHEDULES.get(asset_class.lower(),
                                 (DEFAULT_SESSION_HOURS, DEFAULT_SESSION_LABELS))


def get_asset_class(symbol: str) -> str:
    """
    Determine the asset class of a symbol for session schedule selection.
    Mirrors the logic in stream_handler._evaluate_alignment.
    """
    sym = symbol.upper()
    sym_no_usd = sym[:-3] if sym.endswith("USD") else sym

    # Crypto
    _CRYPTO = {"BTC", "ETH", "SOL", "BNB", "XRP", "LTC", "LINK", "AAVE",
               "ADA", "DOT", "DOGE", "MATIC"}
    if sym[:3] in _CRYPTO:
        return "crypto"

    # Metals
    _METALS = {"XAU", "XAG", "XPT", "XPD", "XCU"}
    if sym[:3] in _METALS or sym[:5] in _METALS:
        return "metals"

    # Commodities
    _COMMODITIES = {"USOIL", "UKOIL"}
    if sym_no_usd in _COMMODITIES or sym in _COMMODITIES:
        return "commodities"

    # Indices
    _INDICES = {"US500", "US30", "UK100", "GER40", "NAS100",
                "AUS200", "HK50", "STOXX50"}
    if sym_no_usd in _INDICES:
        return "indices"

    return "forex"


@dataclass
class SessionCandle:
    label:     str
    open:      float
    high:      float
    low:       float
    close:     float
    timestamp: pd.Timestamp
    is_bullish:       bool = False
    is_bearish:       bool = False
    is_consolidation: bool = False

    def __post_init__(self):
        self.is_bullish       = self.close > self.open
        self.is_bearish       = self.close < self.open
        self.is_consolidation = not self.is_bullish and not self.is_bearish


class SessionEngine:
    """
    Tracks the last 4 session candles for a given asset class.

    The candle labels differ by asset class but the logic is identical:
      - Candle 1 (e.g. 5PM / 6PM / 8PM) = Asia open
      - Candle 2 (e.g. 9PM / 10PM / 12AM) = Asia mid
      - Candle 3 (e.g. 1AM / 2AM / 4AM) = Pre-London
      - Candle 4 (e.g. 5AM / 6AM / 8AM) = London open

    Usage:
        engine = SessionEngine(asset_class="forex")
        engine.update(bars_4h_df)
        c1 = engine.get_candle(1)   # first candle of day
        c2 = engine.get_candle(2)   # second candle
    """

    def __init__(self, asset_class: str = "forex"):
        self._asset_class = asset_class.lower()
        hours, labels = get_session_schedule(self._asset_class)
        self._session_hours:  List[int]       = hours
        self._session_labels: Dict[int, str]  = labels

        # Ordered label list: [label1, label2, label3, label4]
        self._label_order = [labels[h] for h in hours]

        # Candle storage keyed by label
        self._candles: Dict[str, Optional[SessionCandle]] = {
            lbl: None for lbl in self._label_order
        }

    # ── Update ────────────────────────────────────────────────────────────────

    def update(self, bars_4h: pd.DataFrame) -> None:
        """
        Process 4H bars and extract session candles.

        Parameters
        ----------
        bars_4h : DataFrame with columns: timestamp, open, high, low, close
                  Timestamps must be timezone-aware (UTC).
        """
        if bars_4h.empty:
            return

        for _, row in bars_4h.iterrows():
            ts_utc = pd.Timestamp(row["timestamp"])
            if ts_utc.tzinfo is None:
                ts_utc = ts_utc.tz_localize("UTC")

            # Use UTC hour directly — no timezone conversion needed
            hour = ts_utc.hour

            if hour in self._session_hours:
                label = self._session_labels[hour]
                candle = SessionCandle(
                    label     = label,
                    open      = float(row["open"]),
                    high      = float(row["high"]),
                    low       = float(row["low"]),
                    close     = float(row["close"]),
                    timestamp = ts_utc,
                )
                self._candles[label] = candle
                logger.debug(
                    f"Session candle [{label}] @ {ts_utc}: "
                    f"O={candle.open:.5f} H={candle.high:.5f} "
                    f"L={candle.low:.5f} C={candle.close:.5f} "
                    f"{'BULL' if candle.is_bullish else 'BEAR' if candle.is_bearish else 'CONSOL'}"
                )

    # ── Accessors ─────────────────────────────────────────────────────────────

    def get(self, label: str) -> Optional[SessionCandle]:
        """
        Get a session candle by label: 'C1', 'C2', 'C3', 'C4'
        """
        return self._candles.get(label)

    def get_candle(self, position: int) -> Optional[SessionCandle]:
        """
        Get a session candle by position (1-indexed):
          1 = first candle of the day (Asia open)
          2 = second candle (Asia mid)
          3 = third candle (Pre-London)
          4 = fourth candle (London open)

        This is asset-class-agnostic — use this in entry models
        instead of hardcoded labels like '5PM'.
        """
        if 1 <= position <= len(self._label_order):
            label = self._label_order[position - 1]
            return self._candles.get(label)
        return None

    def get_label(self, position: int) -> Optional[str]:
        """Return the label for a given position (1-indexed)."""
        if 1 <= position <= len(self._label_order):
            return self._label_order[position - 1]
        return None

    def get_asset_class(self) -> str:
        return self._asset_class

    # ── Session analysis ──────────────────────────────────────────────────────

    def get_asia_bias(self) -> Optional[str]:
        """
        Determine Asia session bias from candles 1 + 2.
        Returns 'bullish', 'bearish', 'consolidation', or None.
        """
        c1 = self.get_candle(1)
        c2 = self.get_candle(2)

        if not c1 or not c2:
            return None

        bull_count = sum([c1.is_bullish, c2.is_bullish])
        bear_count = sum([c1.is_bearish, c2.is_bearish])

        if bull_count >= 2:
            return "bullish"
        if bear_count >= 2:
            return "bearish"
        return "consolidation"

    def is_pre_london(self, current_time_utc: pd.Timestamp) -> bool:
        """
        Returns True if current UTC time is in the C3→C4 window.
        On Exness: C3=08:00 UTC, C4=12:00 UTC → pre-London = 08:00–12:00 UTC.
        """
        if current_time_utc.tzinfo is None:
            current_time_utc = current_time_utc.tz_localize("UTC")
        h = current_time_utc.hour

        if len(self._session_hours) >= 4:
            h3 = self._session_hours[2]
            h4 = self._session_hours[3]
            if h3 < h4:
                return h3 <= h < h4
            else:
                # Wraps midnight
                return h >= h3 or h < h4
        return False

    def check_liq_run_failure(self) -> bool:
        """
        Entry Model 3: Liquidity Run Failure.

        Uses position-based candles (1, 2, 3) — works for all alignments.

        Bearish failure (SELL setup):
          C1 bearish AND C2 bearish AND C3 bullish
          AND C3.high < C2.high  (failed to reach C2's liquidity)
          AND C3.close > C2.low  (closed back inside C2's range — genuine failed reversal)

        Bullish failure (BUY setup):
          C1 bullish AND C2 bullish AND C3 bearish
          AND C3.low > C2.low   (failed to reach C2's liquidity)
          AND C3.close < C2.high (closed back inside C2's range)
        """
        c1 = self.get_candle(1)
        c2 = self.get_candle(2)
        c3 = self.get_candle(3)

        if not all([c1, c2, c3]):
            return False

        # Bearish failure
        if c1.is_bearish and c2.is_bearish and c3.is_bullish:
            if c3.high < c2.high and c3.close > c2.low:
                logger.debug("Session: Bearish Liq Run Failure — C3 failed to reach C2.high and closed inside C2 range")
                return True

        # Bullish failure
        if c1.is_bullish and c2.is_bullish and c3.is_bearish:
            if c3.low > c2.low and c3.close < c2.high:
                logger.debug("Session: Bullish Liq Run Failure — C3 failed to reach C2.low and closed inside C2 range")
                return True

        return False

    def get_liq_run_failure_stop(self) -> Optional[float]:
        """
        Return the stop level for a liquidity run failure trade.
        Bearish: stop = high of candle 2
        Bullish: stop = low of candle 2
        """
        c1 = self.get_candle(1)
        c2 = self.get_candle(2)

        if not all([c1, c2]):
            return None

        if c1.is_bearish and c2.is_bearish:
            return c2.high
        if c1.is_bullish and c2.is_bullish:
            return c2.low
        return None

    def summary(self) -> str:
        parts = []
        for lbl in self._label_order:
            c = self._candles.get(lbl)
            if c:
                d = "BULL" if c.is_bullish else "BEAR" if c.is_bearish else "CONSOL"
                parts.append(f"{lbl}:{d}")
            else:
                parts.append(f"{lbl}:?")
        return " | ".join(parts)
