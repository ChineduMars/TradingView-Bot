"""
check_symbols.py
----------------
Connects to MT5 and probes specific crypto symbol names common on Exness.
Faster than fetching the full symbol list.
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

# Common Exness crypto symbol name patterns to probe
candidates = [
    # Standard
    "BTCUSD", "ETHUSD", "XRPUSD", "LTCUSD", "SOLUSD", "BNBUSD",
    # With 'm' suffix (Exness demo standard)
    "BTCUSDm", "ETHUSDm", "XRPUSDm", "LTCUSDm", "SOLUSDm", "BNBUSDm",
    # With 'c' suffix (some Exness crypto accounts)
    "BTCUSDc", "ETHUSDc",
    # Crypto vs USD pairs
    "BTCUSDT", "ETHUSDT",
    # Alternative formats
    "BTC/USD", "ETH/USD",
]

print(f"{'Symbol':<20} {'Available':<12} {'Bid':<12} {'Ask'}")
print("-" * 55)

found = []
for name in candidates:
    info = mt5.symbol_info(name)
    if info is not None:
        tick = mt5.symbol_info_tick(name)
        bid = f"{tick.bid:.2f}" if tick else "N/A"
        ask = f"{tick.ask:.2f}" if tick else "N/A"
        print(f"{name:<20} {'YES':<12} {bid:<12} {ask}")
        found.append(name)
    else:
        print(f"{name:<20} {'no':<12}")

print(f"\nAvailable crypto symbols: {found}")
mt5.shutdown()
