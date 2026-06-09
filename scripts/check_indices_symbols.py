"""
check_indices_symbols.py
------------------------
Probes all known stock index symbol patterns on the Exness demo account.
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

# All known stock indices — probe with and without 'm' suffix
INDICES = [
    # US Indices
    ("US500",   "S&P 500"),
    ("US30",    "Dow Jones"),
    ("NAS100",  "Nasdaq 100"),
    ("US2000",  "Russell 2000"),
    ("VIX",     "Volatility Index"),
    # European Indices
    ("UK100",   "FTSE 100"),
    ("GER40",   "DAX 40"),
    ("FRA40",   "CAC 40"),
    ("ESP35",   "IBEX 35"),
    ("EU50",    "Euro Stoxx 50"),
    ("SWI20",   "SMI 20"),
    ("NED25",   "AEX 25"),
    ("ITA40",   "FTSE MIB"),
    ("GER30",   "DAX 30 (old)"),
    # Asian Indices
    ("JPN225",  "Nikkei 225"),
    ("AUS200",  "ASX 200"),
    ("HK50",    "Hang Seng 50"),
    ("CHN50",   "China A50"),
    ("SING30",  "Singapore STI"),
    ("INDIA50", "Nifty 50"),
    # Other
    ("SA40",    "South Africa 40"),
    ("STOXX50", "Euro Stoxx 50 (alt)"),
]

SUFFIXES = ["m", ""]

print(f"{'Symbol':<22} {'Name':<25} {'Available':<10} {'Bid':<14} {'Ask'}")
print("-" * 80)

found = []
for base, name in INDICES:
    sym_found = False
    for suffix in SUFFIXES:
        sym = f"{base}{suffix}"
        info = mt5.symbol_info(sym)
        if info is not None:
            tick = mt5.symbol_info_tick(sym)
            bid  = f"{tick.bid:.2f}" if tick and tick.bid > 0 else "no tick"
            ask  = f"{tick.ask:.2f}" if tick and tick.ask > 0 else "no tick"
            print(f"{sym:<22} {name:<25} {'YES':<10} {bid:<14} {ask}")
            found.append((sym, base, name))
            sym_found = True
            break
    if not sym_found:
        print(f"{base:<22} {name:<25} {'no':<10}")

print(f"\nTotal found: {len(found)}")
print(f"Available: {[s[0] for s in found]}")

mt5.shutdown()
