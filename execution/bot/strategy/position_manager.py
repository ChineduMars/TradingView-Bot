"""
position_manager.py
-------------------
Manages position limits per currency/instrument per bias timeframe.

Rule: Max 2 open positions per currency (or instrument) per bias timeframe.

For forex: limit applies per currency (base AND quote both count)
  e.g. AUD is strongest on 15M bias → max 2 of its 7 pairs open at 15M bias

For indices/commodities: limit applies per instrument
  e.g. max 2 positions on UK100 at M15 bias

A "currency" is involved in a trade if it appears as base OR quote.
e.g. AUDUSD trade → AUD count +1, USD count +1 for that bias TF.
"""

import logging
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

MAX_POSITIONS_PER_CURRENCY_PER_BIAS = 2

# Instruments that are traded as standalone (not currency pairs)
# For these, the position limit is per instrument, not per currency
_STANDALONE_INSTRUMENTS = {
    # Indices
    "US500", "US30", "UK100", "GER40", "NAS100", "AUS200", "HK50", "STOXX50",
    # Commodities
    "USOIL", "UKOIL",
    # Metals (vs USD only)
    "XAU", "XAG", "XPT", "XPD", "XCU",
    # Crypto (vs USD only)
    "BTC", "ETH", "SOL", "BNB", "XRP", "LTC", "LINK", "AAVE",
}


def _get_keys(symbol: str) -> List[str]:
    """
    Get the position limit keys for a symbol.

    For forex pairs (EURUSD, GBPJPY etc.): returns [base, quote]
      → both currencies count toward their respective limits

    For standalone instruments (UK100USD, XAUUSD, BTCUSD, USOIL etc.):
      returns [instrument_name]
      → only the instrument itself counts
    """
    sym = symbol.upper()

    # Commodities with no USD suffix
    if sym in ("USOIL", "UKOIL"):
        return [sym]

    # Strip USD suffix to get base name
    base_name = sym[:-3] if sym.endswith("USD") else sym

    # Check if it's a standalone instrument
    if base_name in _STANDALONE_INSTRUMENTS:
        return [base_name]

    # Standard forex pair: split at 3
    if len(sym) >= 6:
        return [sym[:3], sym[3:6]]

    return [sym]


class PositionManager:
    """
    Tracks open positions per currency/instrument per bias timeframe.
    Enforces the 2-position limit.
    """

    def __init__(self):
        # {bias_tf: {currency_or_instrument: count}}
        self._counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        # {ticket: (symbol, bias_tf)}
        self._ticket_map: Dict[int, Tuple[str, str]] = {}

    def can_open(self, symbol: str, bias_tf: str) -> Tuple[bool, str]:
        """
        Check if a new position can be opened for this symbol at this bias TF.
        Returns (allowed, reason).
        """
        keys = _get_keys(symbol)

        for key in keys:
            count = self._counts[bias_tf][key]
            if count >= MAX_POSITIONS_PER_CURRENCY_PER_BIAS:
                reason = (
                    f"{key} already has {count} open positions "
                    f"at {bias_tf} bias (max {MAX_POSITIONS_PER_CURRENCY_PER_BIAS})"
                )
                logger.debug(f"Position limit: {reason}")
                return False, reason

        return True, ""

    def register_open(self, symbol: str, bias_tf: str, ticket: int) -> None:
        """Register a newly opened position."""
        keys = _get_keys(symbol)
        for key in keys:
            self._counts[bias_tf][key] += 1
        self._ticket_map[ticket] = (symbol, bias_tf)

        logger.debug(
            f"Position opened: {symbol} [{bias_tf}] ticket={ticket} | "
            + " ".join(f"{k}={self._counts[bias_tf][k]}" for k in keys)
        )

    def register_close(self, ticket: int) -> None:
        """Register a closed position."""
        if ticket not in self._ticket_map:
            return

        symbol, bias_tf = self._ticket_map.pop(ticket)
        keys = _get_keys(symbol)
        for key in keys:
            self._counts[bias_tf][key] = max(0, self._counts[bias_tf][key] - 1)

        logger.debug(
            f"Position closed: {symbol} [{bias_tf}] ticket={ticket} | "
            + " ".join(f"{k}={self._counts[bias_tf][k]}" for k in keys)
        )

    def sync_from_mt5(self, open_positions: list) -> None:
        """
        Sync position counts from MT5 open positions on startup.
        """
        self._counts.clear()
        self._ticket_map.clear()

        for pos in open_positions:
            symbol  = pos.get("canonical", pos.get("symbol", ""))
            bias_tf = pos.get("bias_tf", "")
            ticket  = pos.get("ticket", 0)
            if symbol and bias_tf and ticket:
                self.register_open(symbol, bias_tf, ticket)

    def get_counts(self, bias_tf: str) -> Dict[str, int]:
        """Return position counts for a bias timeframe."""
        return dict(self._counts.get(bias_tf, {}))

    def get_summary(self) -> str:
        """Return a summary of all open position counts."""
        lines = []
        for bias_tf, instruments in self._counts.items():
            active = {c: n for c, n in instruments.items() if n > 0}
            if active:
                lines.append(f"  {bias_tf}: {active}")
        return "\n".join(lines) if lines else "  No open positions"
