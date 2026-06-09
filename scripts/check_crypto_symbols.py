"""
check_crypto_symbols.py
-----------------------
Probes all known crypto symbol name patterns on the current Exness demo account.
Run this with MT5 terminal open to see what's available.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

import os
import MetaTrader5 as mt5

login    = int(os.getenv("MT5_LOGIN", "0"))
password = os.getenv("MT5_PASSWORD", "")
server   = os.getenv("MT5_SERVER", "")

if not mt5.initialize():
    print(f"MT5 initialize failed: {mt5.last_error()}")
    sys.exit(1)

if not mt5.login(login=login, password=password, server=server):
    print(f"MT5 login failed: {mt5.last_error()}")
    mt5.shutdown()
    sys.exit(1)

print(f"Connected: account={login}\n")

# All known crypto assets — probe with and without 'm' suffix
CRYPTO_BASES = [
    "BTC", "ETH", "SOL", "BNB", "XRP", "LTC",
    "ADA", "DOT", "DOGE", "AVAX", "MATIC", "LINK",
    "UNI", "ATOM", "TRX", "ETC", "XLM", "ALGO",
    "VET", "FIL", "THETA", "AAVE", "MKR", "COMP",
    "SUSHI", "SNX", "YFI", "CRV", "BAL", "ZEC",
    "DASH", "XMR", "NEO", "EOS", "IOTA", "ONT",
    "NEAR", "FTM", "SAND", "MANA", "AXS", "ENJ",
    "CHZ", "HOT", "ZIL", "ICX", "WAVES", "QTUM",
]

QUOTE = "USD"
SUFFIXES = ["m", ""]   # Exness demo uses 'm' suffix

print(f"{'Symbol':<20} {'Available':<10} {'Bid':<14} {'Ask':<14} {'Spread'}")
print("-" * 65)

found = []
for base in CRYPTO_BASES:
    for suffix in SUFFIXES:
        sym = f"{base}{QUOTE}{suffix}"
        info = mt5.symbol_info(sym)
        if info is not None:
            tick = mt5.symbol_info_tick(sym)
            bid  = f"{tick.bid:.4f}" if tick and tick.bid > 0 else "no tick"
            ask  = f"{tick.ask:.4f}" if tick and tick.ask > 0 else "no tick"
            spread = f"{info.spread}" if tick else "-"
            print(f"{sym:<20} {'YES':<10} {bid:<14} {ask:<14} {spread}")
            found.append(sym)
            break  # found with this suffix, skip the other
    else:
        # Neither suffix worked — try USDT quote
        sym_usdt = f"{base}USDT"
        info = mt5.symbol_info(sym_usdt)
        if info is not None:
            tick = mt5.symbol_info_tick(sym_usdt)
            bid  = f"{tick.bid:.4f}" if tick and tick.bid > 0 else "no tick"
            ask  = f"{tick.ask:.4f}" if tick and tick.ask > 0 else "no tick"
            print(f"{sym_usdt:<20} {'YES':<10} {bid:<14} {ask:<14}")
            found.append(sym_usdt)

print(f"\nTotal found: {len(found)}")
print(f"Available: {found}")

mt5.shutdown()
