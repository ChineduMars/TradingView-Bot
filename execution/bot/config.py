"""
config.py
---------
Loads all configuration from .env and defines bot-wide constants.

Broker : Exness (via MetaTrader 5 terminal)
Mode   : Demo account (forward testing)

TIMEFRAME ALIGNMENT (fractal — all 5 pairs run simultaneously)
--------------------------------------------------------------
  MONTHLY  (MN1) → DAILY  (D1)    Macro bias
  WEEKLY   (W1)  → 4H    (H4)    Swing bias
  DAILY    (D1)  → 1H    (H1)    Intraday bias
  4H       (H4)  → 15M   (M15)   Session bias
  1H       (H1)  → 5M    (M5)    Micro bias

NOTE: M15→M1 retired. CS V2 is the only currency strength engine.

BROKER PORTABILITY
------------------
To switch brokers: only update SYMBOL_MAP below.
"""

import os
from pathlib import Path
from typing import List, Tuple
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")

# ── MT5 / Exness credentials ─────────────────────────────────────────────────
MT5_LOGIN    = int(os.getenv("MT5_LOGIN", "0"))
MT5_PASSWORD = os.getenv("MT5_PASSWORD", "")
MT5_SERVER   = os.getenv("MT5_SERVER", "")

# ── Canonical → Broker symbol map ────────────────────────────────────────────
SYMBOL_MAP: dict[str, str] = {
    # Forex
    "EURUSD": "EURUSDm", "GBPUSD": "GBPUSDm", "USDJPY": "USDJPYm",
    "AUDUSD": "AUDUSDm", "USDCAD": "USDCADm", "USDCHF": "USDCHFm",
    "NZDUSD": "NZDUSDm",
    # Forex cross pairs
    "EURJPY": "EURJPYm", "EURGBP": "EURGBPm", "EURCAD": "EURCADm",
    "EURCHF": "EURCHFm", "EURAUD": "EURAUDm", "EURNZD": "EURNZDm",
    "GBPJPY": "GBPJPYm", "GBPCAD": "GBPCADm", "GBPCHF": "GBPCHFm",
    "GBPAUD": "GBPAUDm", "GBPNZD": "GBPNZDm",
    "AUDJPY": "AUDJPYm", "AUDCAD": "AUDCADm", "AUDCHF": "AUDCHFm",
    "AUDNZD": "AUDNZDm",
    "NZDJPY": "NZDJPYm", "NZDCAD": "NZDCADm", "NZDCHF": "NZDCHFm",
    "CADJPY": "CADJPYm", "CADCHF": "CADCHFm", "CHFJPY": "CHFJPYm",
    # Metals (vs USD only)
    "XAUUSD": "XAUUSDm", "XAGUSD": "XAGUSDm", "XPTUSD": "XPTUSDm",
    "XPDUSD": "XPDUSDm", "XCUUSD": "XCUUSDm",
    # Commodities (bias-only)
    "USOIL":  "USOILm",  "UKOIL":  "UKOILm",
    # Indices (bias-only)
    "US500":  "US500m",  "US30":   "US30m",
    "UK100":  "UK100m",  "GER40":  "GER40m",
    # Crypto (vs USD only)
    "BTCUSD": "BTCUSDm", "ETHUSD": "ETHUSDm", "XRPUSD": "XRPUSDm",
    "LTCUSD": "LTCUSDm", "SOLUSD": "SOLUSDm", "BNBUSD": "BNBUSDm",
    "LINKUSD":"LINKUSDm","AAVEUSD":"AAVEUSDm",
}

def to_broker_symbol(canonical: str) -> str:
    return SYMBOL_MAP.get(canonical, canonical)

def to_canonical_symbol(broker_symbol: str) -> str:
    reverse = {v: k for k, v in SYMBOL_MAP.items()}
    return reverse.get(broker_symbol, broker_symbol)

def get_forex_symbols_to_monitor(cs_engine_v2, bias_tf: str = "D1") -> List[str]:
    """Get forex tradeable pairs from CS V2 snapshot for the given bias_tf."""
    pairs = cs_engine_v2.get_tradeable_pairs(bias_tf)
    symbols = []
    for base, quote, signal in pairs:
        sym = f"{base}{quote}"
        if sym not in symbols:
            symbols.append(sym)
    return symbols

# ── Base symbols (CS V2 computes all pairs dynamically) ──────────────────────
SYMBOLS = os.getenv("MT5_SYMBOLS", "EURUSD,GBPUSD").split(",")

# ── All forex pairs (for CS V2 to score) ─────────────────────────────────────
FOREX_ALL_PAIRS = [
    "EURUSD","GBPUSD","AUDUSD","NZDUSD","USDJPY","USDCHF","USDCAD",
    "EURJPY","EURGBP","EURCAD","EURCHF","EURAUD","EURNZD",
    "GBPJPY","GBPCAD","GBPCHF","GBPAUD","GBPNZD",
    "AUDJPY","AUDCAD","AUDCHF","AUDNZD",
    "NZDJPY","NZDCAD","NZDCHF",
    "CADJPY","CADCHF","CHFJPY",
]

# ── Metals — scored vs USD ────────────────────────────────────────────────────
METALS_SYMBOLS  = ["XAUUSD", "XAGUSD", "XPTUSD", "XPDUSD", "XCUUSD"]
METALS_CS_ASSETS = ["XAU", "XAG", "XPT", "XPD", "XCU"]  # kept for asset class detection

# ── Commodities ───────────────────────────────────────────────────────────────
COMMODITIES_SYMBOLS = ["USOIL", "UKOIL"]

# ── Indices ───────────────────────────────────────────────────────────────────
INDICES_SYMBOLS   = ["US500", "US30", "UK100", "GER40"]
INDICES_CS_ASSETS = INDICES_SYMBOLS   # for asset class detection

# ── Crypto — scored vs USD ────────────────────────────────────────────────────
CRYPTO_SYMBOLS   = ["BTCUSD", "ETHUSD", "XRPUSD", "LTCUSD", "SOLUSD",
                    "BNBUSD", "LINKUSD", "AAVEUSD"]
CRYPTO_CS_ASSETS = ["BTC", "ETH", "XRP", "LTC", "SOL", "BNB", "LINK", "AAVE"]

# ── Timeframe Alignment Stack ─────────────────────────────────────────────────
ALL_ALIGNMENTS: List[Tuple[str, str]] = [
    ("MN1", "D1"),   # Monthly  → Daily
    ("W1",  "H4"),   # Weekly   → 4H
    ("D1",  "H1"),   # Daily    → 1H
    ("H4",  "M15"),  # 4H       → 15M
    ("H1",  "M5"),   # 1H       → 5M
    # M15→M1 retired
]

def _parse_active_alignments() -> List[Tuple[str, str]]:
    raw = os.getenv("ACTIVE_ALIGNMENTS", "")
    if not raw.strip():
        return ALL_ALIGNMENTS
    result = []
    for pair in raw.split(","):
        pair = pair.strip()
        if ":" in pair:
            bias, entry = pair.split(":", 1)
            result.append((bias.strip(), entry.strip()))
    return result if result else ALL_ALIGNMENTS

ACTIVE_ALIGNMENTS: List[Tuple[str, str]] = _parse_active_alignments()

def _all_timeframes() -> List[str]:
    tfs = set()
    for bias_tf, entry_tf in ACTIVE_ALIGNMENTS:
        tfs.add(bias_tf)
        tfs.add(entry_tf)
    return list(tfs)

REQUIRED_TIMEFRAMES: List[str] = _all_timeframes()

_ENTRY_TF_ORDER = ["M1", "M5", "M15", "M30", "H1", "H4", "D1", "W1", "MN1"]
def _lowest_entry_tf() -> str:
    entry_tfs = [e for _, e in ACTIVE_ALIGNMENTS]
    for tf in _ENTRY_TF_ORDER:
        if tf in entry_tfs:
            return tf
    return "M5"

LOWEST_ENTRY_TF: str = _lowest_entry_tf()
SESSION_TIMEFRAME = "H4"

# ── Risk / Position sizing ────────────────────────────────────────────────────
TRADE_LOT_SIZE = float(os.getenv("TRADE_LOT_SIZE", "0.01"))
MAGIC_NUMBER   = int(os.getenv("MAGIC_NUMBER", "20240001"))
MAX_SLIPPAGE   = int(os.getenv("MAX_SLIPPAGE", "10"))
SIGNAL_THRESHOLD = float(os.getenv("SIGNAL_THRESHOLD", "0.70"))

# ── H4 Session Candle Times (UTC) ────────────────────────────────────────────
# Exness H4 boundaries: 00:00, 04:00, 08:00, 12:00, 16:00, 20:00 UTC
# All asset classes use the same times on Exness.
# C1=00:00 | C2=04:00 | C3=08:00 | C4=12:00
# To migrate to Pepperstone: change to [21, 1, 5, 9] (summer UTC-4)
H4_SESSION_UTC    = [0, 4, 8, 12]           # C1, C2, C3, C4
H4_BOUNDARIES_UTC = [0, 4, 8, 12, 16, 20]   # all 6 H4 candles in a day

# ── Feature / history window ──────────────────────────────────────────────────
FEATURE_WINDOW = 100

# ── Poll interval ─────────────────────────────────────────────────────────────
_DEFAULT_POLL = {"M1": 1.0, "M5": 5.0, "M15": 15.0, "M30": 30.0,
                 "H1": 60.0, "H4": 240.0, "D1": 3600.0}
POLL_INTERVAL_SECONDS = float(
    os.getenv("POLL_INTERVAL_SECONDS",
              str(_DEFAULT_POLL.get(LOWEST_ENTRY_TF, 5.0)))
)

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_FILE = ROOT_DIR / "bot.log"

# ── Notifications ─────────────────────────────────────────────────────────────
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "")
TELEGRAM_BOT_TOKEN  = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID    = os.getenv("TELEGRAM_CHAT_ID", "")

# ── Model path ────────────────────────────────────────────────────────────────
MODEL_PATH = ROOT_DIR / "data" / "model.pkl"

# ── Validation ────────────────────────────────────────────────────────────────
def validate():
    missing = []
    if not MT5_LOGIN:   missing.append("MT5_LOGIN")
    if not MT5_PASSWORD:missing.append("MT5_PASSWORD")
    if not MT5_SERVER:  missing.append("MT5_SERVER")
    if missing:
        raise EnvironmentError(
            f"Missing required environment variables: {', '.join(missing)}\n"
            f"Please fill in your .env file at: {ROOT_DIR / '.env'}"
        )
