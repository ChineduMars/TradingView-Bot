"""
check_metals_symbols.py
-----------------------
Probes all known metals/commodities symbol patterns on the Exness demo account.
Run with MT5 terminal open.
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

# All known metals and commodities — probe with and without 'm' suffix
METALS = [
    # Precious metals
    ("XAU", "USD", "Gold"),
    ("XAG", "USD", "Silver"),
    ("XPT", "USD", "Platinum"),
    ("XPD", "USD", "Palladium"),
    ("XCU", "USD", "Copper"),
    ("XRH", "USD", "Rhodium"),
    ("XIR", "USD", "Iridium"),
    ("XRU", "USD", "Ruthenium"),
    # Energy (often grouped with metals on MT5)
    ("BCO", "USD", "Brent Crude Oil"),
    ("WTI", "USD", "WTI Crude Oil"),
    ("XNG", "USD", "Natural Gas"),
    ("XBR", "USD", "Brent (alt)"),
    ("USOIL", "", "US Oil"),
    ("UKOIL", "", "UK Oil"),
    ("NGAS",  "", "Natural Gas (alt)"),
]

SUFFIXES = ["m", ""]

print(f"{'Symbol':<22} {'Name':<20} {'Available':<10} {'Bid':<14} {'Ask'}")
print("-" * 75)

found = []
for base, quote, name in METALS:
    sym_found = False
    for suffix in SUFFIXES:
        sym = f"{base}{quote}{suffix}" if quote else f"{base}{suffix}"
        info = mt5.symbol_info(sym)
        if info is not None:
            tick = mt5.symbol_info_tick(sym)
            bid  = f"{tick.bid:.4f}" if tick and tick.bid > 0 else "no tick"
            ask  = f"{tick.ask:.4f}" if tick and tick.ask > 0 else "no tick"
            print(f"{sym:<22} {name:<20} {'YES':<10} {bid:<14} {ask}")
            found.append((sym, base, name))
            sym_found = True
            break
    if not sym_found:
        print(f"{base+quote:<22} {name:<20} {'no':<10}")

print(f"\nTotal found: {len(found)}")
print(f"Available: {[s[0] for s in found]}")

mt5.shutdown()
