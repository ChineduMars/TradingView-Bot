"""
currency_strength_v2.py
-----------------------
Currency Strength Engine V2 — pure price-action scoring.

SCORING SYSTEM (per pair candle vs previous candle):
  State                  Base gets   Quote gets
  ─────────────────────  ──────────  ──────────
  TREND_BUY              +2.0        0.0
  CONSOL_INCLINED_BUY    +1.0        0.0
  CONSOLIDATION_BULL     +0.5        0.0
  CONSOLIDATION (doji)    0.0        0.0
  CONSOLIDATION_BEAR      0.0       +0.5
  CONSOL_INCLINED_SELL    0.0       +1.0
  TREND_SELL              0.0       +2.0

Special overrides:
  Tight consolidation (<70 pips)            : both 0.0
  At consolidation extreme (wide range)     : both 0.0
  Liquidity run (wick beyond, close back)   : use close direction

Scores accumulate across ALL pairs — higher total = stronger.
No averaging. The raw total is the strength.

Strong  : total >= +1.0 per pair on average (total / pair_count >= 1.0)
Weak    : total / pair_count <= -0.0 (net negative or zero — needs refinement)
Confused: between those thresholds

ASSET CLASSES (handled separately):
  Forex   : 8 currencies, all crosses. Rank by accumulated score.
            → tradeable pairs from clear separation between currencies
  Metals  : XAU, XAG, XPT, XPD, XCU — each scored via XxxUSD candle only
            → tradeable XxxUSD if score >= 1.0 or score signals clear direction
  Crypto  : BTC, ETH, XRP etc. — each scored via XxxUSD candle only
            → tradeable XxxUSD if clear bias
  Oil     : USOIL, UKOIL — TREND_BUY or TREND_SELL only, skip otherwise
  Indices : US500, US30, UK100, GER40 — TREND_BUY or TREND_SELL only

TIMEFRAME SNAPSHOTS:
  MN1 : at month open (previous month's candle vs the one before)
  W1  : at week open (previous week's candle vs the one before)
  D1  : at day open (yesterday's candle vs the day before)
  H4  : at each 4H candle open (6 per day)
  H1  : at each 1H candle open

CASCADING GATE (forex):
  D1  → master gate (daily tradeable pairs)
  H4  → subset of D1 gate
  H1  → subset of H4 gate
  A pair not in D1 list CANNOT appear in H4 or H1.

CONFUSION RESOLUTION (authority chain: MN1 → W1 → D1 → H4 → H1):
  4H confused  → check previous 4H biases in day + D1 liq level + D1 consol extreme
  D1 confused  → check previous D1 biases in week + W1 liq level + W1 consol extreme
  W1 confused  → check previous W1 biases in month + MN1 liq level + MN1 consol extreme

cs_bias_history.json — hierarchical monthly structure:
  month → weeks → days → 4H_candles → 1H_candles
  Separate per-asset-class data at every level.
  Keeps current + previous month. Rotates monthly.
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]
BIAS_HISTORY_FILE = ROOT / "data" / "cs_bias_history.json"

# ── Scoring constants ─────────────────────────────────────────────────────────
# NET contributions — scores can be positive OR negative.
# A currency gains points when it's on the winning side of a pair candle,
# and LOSES points when it's on the losing side. Cancellations happen naturally:
# EUR +2 from EURCHF TREND_BUY and EUR -2 from EURAUD TREND_SELL = EUR net 0.
#
# State              Base gets   Quote gets
# ─────────────────  ──────────  ──────────
# TREND_BUY            +2.0        -2.0
# CONSOL_INC_BUY       +1.0         0.0
# CONSOL_BULL_CLOSE    +0.5         0.0
# CONSOLIDATION         0.0         0.0
# CONSOL_BEAR_CLOSE     0.0        +0.5
# CONSOL_INC_SELL       0.0        +1.0
# TREND_SELL           -2.0        +2.0

BASE_TREND_BUY    =  2.0;  QUOTE_TREND_BUY    = -2.0
BASE_INC_BUY      =  1.0;  QUOTE_INC_BUY      =  0.0
BASE_BULL_CLOSE   =  0.5;  QUOTE_BULL_CLOSE   =  0.0
BASE_NEUTRAL      =  0.0;  QUOTE_NEUTRAL      =  0.0
BASE_BEAR_CLOSE   =  0.0;  QUOTE_BEAR_CLOSE   =  0.5
BASE_INC_SELL     =  0.0;  QUOTE_INC_SELL     =  1.0
BASE_TREND_SELL   = -2.0;  QUOTE_TREND_SELL   =  2.0

# Minimum consolidation range (pips) to award inclined scores
MIN_CONSOL_PIPS = 70

# Standard forex notation order
NOTATION_ORDER   = ["EUR", "GBP", "AUD", "NZD", "USD", "CAD", "CHF", "JPY"]
FOREX_CURRENCIES = ["EUR", "GBP", "AUD", "NZD", "USD", "CAD", "CHF", "JPY"]

# Non-forex asset definitions
METALS_ASSETS  = ["XAU", "XAG", "XPT", "XPD", "XCU"]
CRYPTO_ASSETS  = ["BTC", "ETH", "XRP", "LTC", "SOL", "BNB", "LINK", "AAVE"]
OIL_SYMBOLS    = ["USOIL", "UKOIL"]
INDEX_SYMBOLS  = ["US500", "US30", "UK100", "GER40"]


@dataclass
class CurrencyScore:
    currency:   str
    score:      float = 0.0
    pair_count: int   = 0
    avg_score:  float = 0.0
    rank:       int   = 0


@dataclass
class CSSnapshot:
    timeframe:    str
    timestamp:    str                    # ISO format

    # ── Forex ──────────────────────────────────────────────────────────────
    scores:       Dict[str, float]       # {currency: total_score}
    ranking:      List[str]              # forex currencies strongest → weakest
    strong_group: List[str]              # avg >= +1.0
    weak_group:   List[str]              # avg <= -0.5
    confused:     List[str]              # -0.5 < avg < +1.0
    raw_scores:   Dict[str, Dict]        # {currency: {total, pairs, avg}}
    tradeable_pairs: List[str] = field(default_factory=list)  # forex pairs gate

    # ── Non-forex asset biases ─────────────────────────────────────────────
    # Each key is a canonical symbol (XAUUSD, BTCUSD, USOIL, US500 etc.)
    # Value is {"bias": "bullish"|"bearish"|"skip", "label": str, "avg": float}
    metals_bias:  Dict[str, Dict] = field(default_factory=dict)
    crypto_bias:  Dict[str, Dict] = field(default_factory=dict)
    oil_bias:     Dict[str, Dict] = field(default_factory=dict)
    index_bias:   Dict[str, Dict] = field(default_factory=dict)

    # ── Tradeable lists per class ──────────────────────────────────────────
    # Metals/crypto: XxxUSD symbols with clear bias (bullish or bearish)
    tradeable_metals:  List[str] = field(default_factory=list)
    tradeable_crypto:  List[str] = field(default_factory=list)
    # Oil/indices: symbol only if TREND_BUY or TREND_SELL
    tradeable_oil:     List[str] = field(default_factory=list)
    tradeable_indices: List[str] = field(default_factory=list)


# ── Pair candle classifier ─────────────────────────────────────────────────────

def _get_pip_size(pair: str) -> float:
    """Return pip size. JPY pairs = 0.01, indices/crypto = 1.0, others = 0.0001."""
    p = pair.upper()
    if "JPY" in p:
        return 0.01
    if any(x in p for x in INDEX_SYMBOLS + CRYPTO_ASSETS + ["SOL", "BNB", "BTC", "ETH"]):
        return 1.0
    return 0.0001


def classify_pair_candle(
    curr_open:   float,
    curr_high:   float,
    curr_low:    float,
    curr_close:  float,
    prev_high:   float,
    prev_low:    float,
    consol_high: Optional[float],
    consol_low:  Optional[float],
    pip_size:    float,
) -> Tuple[float, float, str]:
    """
    Classify the current candle vs the previous candle.

    Returns (base_gets, quote_gets, label).
    Both values are always >= 0. Higher value = that side earned more points.

    Scoring table:
      TREND_BUY           base=2.0, quote=0.0
      CONSOL_INCLINED_BUY base=1.0, quote=0.0
      CONSOLIDATION_BULL  base=0.5, quote=0.0
      CONSOLIDATION       base=0.0, quote=0.0
      CONSOLIDATION_BEAR  base=0.0, quote=0.5
      CONSOL_INCLINED_SELL base=0.0, quote=1.0
      TREND_SELL          base=0.0, quote=2.0
    """
    # ── TREND_BUY: close above previous high ─────────────────────────────
    if curr_close > prev_high:
        return BASE_TREND_BUY, QUOTE_TREND_BUY, "TREND_BUY"

    # ── TREND_SELL: close below previous low ─────────────────────────────
    if curr_close < prev_low:
        return BASE_TREND_SELL, QUOTE_TREND_SELL, "TREND_SELL"

    # ── Inside the previous range ─────────────────────────────────────────
    is_hh_hl = (curr_high > prev_high) and (curr_low > prev_low)
    is_ll_lh = (curr_low  < prev_low)  and (curr_high < prev_high)

    # ── Consolidation context ──────────────────────────────────────────────
    if consol_high is not None and consol_low is not None:
        rng_pips = (consol_high - consol_low) / pip_size
        if rng_pips < MIN_CONSOL_PIPS:
            return BASE_NEUTRAL, QUOTE_NEUTRAL, "TIGHT_CONSOLIDATION"
        if curr_high >= consol_high or curr_low <= consol_low:
            return BASE_NEUTRAL, QUOTE_NEUTRAL, "AT_CONSOL_EXTREME"

    # ── Structural incline ─────────────────────────────────────────────────
    if is_hh_hl:
        return BASE_INC_BUY, QUOTE_INC_BUY, "CONSOL_INCLINED_BUY"
    if is_ll_lh:
        return BASE_INC_SELL, QUOTE_INC_SELL, "CONSOL_INCLINED_SELL"

    # ── Liquidity run: wick beyond extreme, close back inside ─────────────
    bullish_liq = (curr_low  < prev_low)   and (curr_close > prev_low)
    bearish_liq = (curr_high > prev_high)  and (curr_close < prev_high)

    if bullish_liq or bearish_liq:
        if curr_close > curr_open:
            return BASE_INC_BUY, QUOTE_INC_BUY, "LIQ_RUN_BULLISH"
        elif curr_close < curr_open:
            return BASE_INC_SELL, QUOTE_INC_SELL, "LIQ_RUN_BEARISH"
        else:
            return BASE_NEUTRAL, QUOTE_NEUTRAL, "LIQ_RUN_NEUTRAL"

    # ── Plain inside candle — close direction ──────────────────────────────
    if curr_close > curr_open:
        return BASE_BULL_CLOSE, QUOTE_BULL_CLOSE, "CONSOLIDATION_BULL_CLOSE"
    elif curr_close < curr_open:
        return BASE_BEAR_CLOSE, QUOTE_BEAR_CLOSE, "CONSOLIDATION_BEAR_CLOSE"
    else:
        return BASE_NEUTRAL, QUOTE_NEUTRAL, "CONSOLIDATION"


# ── Hierarchy helpers ─────────────────────────────────────────────────────────

def _iso_week_key(dt: datetime) -> str:
    """Return ISO week key e.g. '2026-W23'."""
    iso = dt.isocalendar()
    return f"{iso[0]}-W{iso[1]:02d}"


def _4h_candle_key(dt: datetime) -> str:
    """
    Return the key for the 4H candle that contains dt.
    Exness H4 boundaries (UTC): 00:00, 04:00, 08:00, 12:00, 16:00, 20:00
    Uses UTC hour directly — no timezone conversion.
    """
    import datetime as _dt
    hour = dt.hour
    # Exness 4H boundaries in UTC
    boundaries = [0, 4, 8, 12, 16, 20]
    # Find the most recent boundary at or before current UTC hour
    best = 20  # fallback: 20:00 is the last boundary of the day
    for b in boundaries:
        if b <= hour:
            best = b
    d = dt.replace(hour=best, minute=0, second=0, microsecond=0)
    return d.strftime("%Y-%m-%dT%H:00")


def _month_key(dt: datetime) -> str:
    return dt.strftime("%Y-%m")


def _day_key(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d")


# ── Main Engine ───────────────────────────────────────────────────────────────

class CurrencyStrengthEngineV2:
    """
    Currency Strength Engine V2 — price-action based, all asset classes.

    Evaluates each pair's last candle vs the previous candle using
    classify_pair_candle(), accumulates per-currency scores, then ranks.

    ALL assets are scored vs USD:
      - Forex pairs : standard base/quote scoring
      - XxxUSD pairs: the Xxx asset is the "base", USD is the "quote"
      - Non-USD forex crosses: standard scoring (e.g. EURJPY → EUR vs JPY)

    Cascading gate (Daily → 4H → 1H):
      - D1 snapshot produces the daily tradeable_pairs list
      - H4 snapshot only promotes pairs already in that day's tradeable_pairs
      - H1 snapshot only promotes pairs already in that day's 4H tradeable_pairs

    History persisted to data/cs_bias_history.json in monthly hierarchy:
      month → weeks → days → 4H_candles → 1H_candles
    """

    def __init__(self):
        # Latest snapshot per timeframe (for fast in-memory lookup)
        self._snapshots: Dict[str, CSSnapshot] = {}
        # Flat history per TF (for resolve_bias lookups)
        self._bias_history: Dict[str, List[CSSnapshot]] = {
            tf: [] for tf in ["MN1", "W1", "D1", "H4", "H1"]
        }
        # Full hierarchical history (what gets saved to JSON)
        self._hierarchy: dict = {}
        # Per-bias-TF tradeable lists (each TF has its own gate)
        # MN1 and W1 are independent. D1 gates H4 and H1 (cascading).
        self._tradeable_by_tf: Dict[str, Dict[str, List[str]]] = {
            tf: {"forex": [], "metals": [], "crypto": [], "oil": [], "indices": []}
            for tf in ["MN1", "W1", "D1", "H4", "H1"]
        }
        # Cascading intraday gate helpers
        self._daily_tradeable: List[str] = []   # set by D1, used to gate H4
        self._4h_tradeable:    List[str] = []   # set by H4, used to gate H1

        self._load_history()

    # ── Snapshot computation ──────────────────────────────────────────────────

    def compute_snapshot(
        self,
        timeframe:     str,
        timestamp:     pd.Timestamp,
        pair_bars:     Dict[str, pd.DataFrame],
        consol_states: Optional[Dict[str, dict]] = None,
    ) -> Optional[CSSnapshot]:
        """
        Compute a CS snapshot for the given timeframe.

        Each asset class is processed independently:
          - Forex      : 8 currencies crossed against each other
          - Metals     : each metal scored via its XxxUSD candle only
          - Crypto     : each coin scored via its XxxUSD candle only
          - Oil        : TREND_BUY / TREND_SELL gate only
          - Indices    : TREND_BUY / TREND_SELL gate only
        """
        cs = consol_states or {}

        # ── Forex scoring ──────────────────────────────────────────────────
        fx_scores: Dict[str, float] = {c: 0.0 for c in FOREX_CURRENCIES}
        fx_pairs:  Dict[str, int]   = {c: 0   for c in FOREX_CURRENCIES}

        for pair, df in pair_bars.items():
            if len(df) < 2:
                continue
            pu = pair.upper()
            base  = pu[:3] if len(pu) >= 6 else None
            quote = pu[3:6] if len(pu) >= 6 else None
            if base not in FOREX_CURRENCIES or quote not in FOREX_CURRENCIES:
                continue

            curr, prev = df.iloc[-1], df.iloc[-2]
            pip = _get_pip_size(pair)
            c   = cs.get(pair, {})
            b_score, q_score, label = classify_pair_candle(
                float(curr["open"]), float(curr["high"]),
                float(curr["low"]),  float(curr["close"]),
                float(prev["high"]), float(prev["low"]),
                c.get("consol_high"), c.get("consol_low"), pip,
            )
            fx_scores[base]  += b_score
            fx_scores[quote] += q_score
            fx_pairs[base]   += 1
            fx_pairs[quote]  += 1
            logger.debug(f"[{timeframe}] {pair}: {label} | {base}+{b_score} {quote}+{q_score}")

        # Avg score per pair for each currency.
        # With net scoring: strong currencies have positive avg, weak have negative.
        # Strong: avg >= +1.0  (net winning — more pairs trending for them than against)
        # Weak:   avg <= -0.5  (net losing)
        # Confused: between -0.5 and +1.0
        fx_avg: Dict[str, float] = {
            c: fx_scores[c] / fx_pairs[c] if fx_pairs[c] > 0 else 0.0
            for c in FOREX_CURRENCIES
        }
        ranked   = sorted(fx_avg.items(), key=lambda x: x[1], reverse=True)
        ranking  = [c for c, _ in ranked]
        strong   = [c for c, s in ranked if s >= 1.0]
        weak     = [c for c, s in ranked if s <= -0.5]
        confused = [c for c, s in ranked if -0.5 < s < 1.0]
        if not strong:
            strong = ranking[:1]
        if not weak and len(ranking) > 1:
            weak = ranking[-1:]

        raw_scores = {
            c: {"total": fx_scores[c], "pairs": fx_pairs[c], "avg": fx_avg[c]}
            for c in FOREX_CURRENCIES
        }

        # ── Metals scoring (vs USD only) ───────────────────────────────────
        metals_bias: Dict[str, Dict] = {}
        tradeable_metals: List[str]  = []
        for asset in METALS_ASSETS:
            sym = f"{asset}USD"
            df  = pair_bars.get(sym)
            if df is None or len(df) < 2:
                continue
            curr, prev = df.iloc[-1], df.iloc[-2]
            pip = _get_pip_size(sym)
            c   = cs.get(sym, {})
            b_score, q_score, label = classify_pair_candle(
                float(curr["open"]), float(curr["high"]),
                float(curr["low"]),  float(curr["close"]),
                float(prev["high"]), float(prev["low"]),
                c.get("consol_high"), c.get("consol_low"), pip,
            )
            # b_score is the net contribution for the asset (base of XxxUSD)
            # Positive = asset bullish vs USD | Negative = asset bearish vs USD
            if b_score >= 1.0:
                bias = "bullish"
                tradeable_metals.append(sym)
            elif b_score <= -1.0:
                bias = "bearish"
                tradeable_metals.append(sym)
            else:
                bias = "skip"
            metals_bias[sym] = {"bias": bias, "label": label, "net": b_score}

        # ── Crypto scoring (vs USD only) ───────────────────────────────────
        crypto_bias: Dict[str, Dict] = {}
        tradeable_crypto: List[str]  = []
        for asset in CRYPTO_ASSETS:
            sym = f"{asset}USD"
            df  = pair_bars.get(sym)
            if df is None or len(df) < 2:
                continue
            curr, prev = df.iloc[-1], df.iloc[-2]
            pip = _get_pip_size(sym)
            c   = cs.get(sym, {})
            b_score, q_score, label = classify_pair_candle(
                float(curr["open"]), float(curr["high"]),
                float(curr["low"]),  float(curr["close"]),
                float(prev["high"]), float(prev["low"]),
                c.get("consol_high"), c.get("consol_low"), pip,
            )
            if b_score >= 1.0:
                bias = "bullish"
                tradeable_crypto.append(sym)
            elif b_score <= -1.0:
                bias = "bearish"
                tradeable_crypto.append(sym)
            else:
                bias = "skip"
            crypto_bias[sym] = {"bias": bias, "label": label, "net": b_score}

        # ── Oil — TREND_BUY / TREND_SELL only ─────────────────────────────
        oil_bias: Dict[str, Dict] = {}
        tradeable_oil: List[str]  = []
        for sym in OIL_SYMBOLS:
            df = pair_bars.get(sym)
            if df is None or len(df) < 2:
                continue
            curr, prev = df.iloc[-1], df.iloc[-2]
            pip = _get_pip_size(sym)
            c   = cs.get(sym, {})
            b_score, q_score, label = classify_pair_candle(
                float(curr["open"]), float(curr["high"]),
                float(curr["low"]),  float(curr["close"]),
                float(prev["high"]), float(prev["low"]),
                c.get("consol_high"), c.get("consol_low"), pip,
            )
            if label in ("TREND_BUY", "TREND_SELL"):
                bias = "bullish" if label == "TREND_BUY" else "bearish"
                tradeable_oil.append(sym)
            else:
                bias = "skip"
            oil_bias[sym] = {"bias": bias, "label": label}

        # ── Indices — TREND_BUY / TREND_SELL only ─────────────────────────
        index_bias: Dict[str, Dict] = {}
        tradeable_indices: List[str] = []
        for sym in INDEX_SYMBOLS:
            df = pair_bars.get(sym)
            if df is None or len(df) < 2:
                continue
            curr, prev = df.iloc[-1], df.iloc[-2]
            pip = _get_pip_size(sym)
            c   = cs.get(sym, {})
            b_score, q_score, label = classify_pair_candle(
                float(curr["open"]), float(curr["high"]),
                float(curr["low"]),  float(curr["close"]),
                float(prev["high"]), float(prev["low"]),
                c.get("consol_high"), c.get("consol_low"), pip,
            )
            if label in ("TREND_BUY", "TREND_SELL"):
                bias = "bullish" if label == "TREND_BUY" else "bearish"
                tradeable_indices.append(sym)
            else:
                bias = "skip"
            index_bias[sym] = {"bias": bias, "label": label}

        # ── Build forex tradeable pairs (cascading gate) ───────────────────
        tradeable_forex = self._build_forex_tradeable(
            timeframe, fx_avg
        )

        snapshot = CSSnapshot(
            timeframe         = timeframe,
            timestamp         = datetime.now(timezone.utc).isoformat(),
            scores            = fx_scores,
            ranking           = ranking,
            strong_group      = strong,
            weak_group        = weak,
            confused          = confused,
            raw_scores        = raw_scores,
            tradeable_pairs   = tradeable_forex,
            metals_bias       = metals_bias,
            crypto_bias       = crypto_bias,
            oil_bias          = oil_bias,
            index_bias        = index_bias,
            tradeable_metals  = tradeable_metals,
            tradeable_crypto  = tradeable_crypto,
            tradeable_oil     = tradeable_oil,
            tradeable_indices = tradeable_indices,
        )

        self._snapshots[timeframe] = snapshot
        self._add_to_history(timeframe, snapshot)
        self._save_hierarchy(timeframe, snapshot, timestamp.to_pydatetime())

        # ── Store per-TF tradeable lists ───────────────────────────────────
        if timeframe in self._tradeable_by_tf:
            self._tradeable_by_tf[timeframe] = {
                "forex":   tradeable_forex,
                "metals":  tradeable_metals,
                "crypto":  tradeable_crypto,
                "oil":     tradeable_oil,
                "indices": tradeable_indices,
            }

        # ── Log summary ────────────────────────────────────────────────────
        score_str = " > ".join(f"{c}({fx_avg[c]:.1f})" for c in ranking)
        logger.info(
            f"CS V2 [{timeframe}] @ {timestamp.date()}\n"
            f"  Forex  : {score_str}\n"
            f"  Strong : {strong} | Weak: {weak} | Confused: {confused}\n"
            f"  Forex tradeable ({len(tradeable_forex)}): {tradeable_forex}\n"
            f"  Metals : {metals_bias}\n"
            f"  Crypto : { {k: v['bias'] for k,v in crypto_bias.items()} }\n"
            f"  Oil    : { {k: v['bias'] for k,v in oil_bias.items()} }\n"
            f"  Indices: { {k: v['bias'] for k,v in index_bias.items()} }"
        )
        return snapshot

    # ── Cascading gate logic ──────────────────────────────────────────────────

    def _build_forex_tradeable(
        self,
        timeframe:   str,
        fx_avg:      Dict[str, float],
        min_diff:    float = 1.3,
    ) -> List[str]:
        """
        Build forex tradeable pairs applying the cascading gate.

        With net scoring (scores range from roughly -2 to +2 per pair avg):
        - Strong currencies have positive avg (e.g. AUD +1.8)
        - Weak currencies have negative avg (e.g. JPY -1.2)
        - min_diff=1.5 means a pair is tradeable when one currency's avg
          is at least 1.5 higher than the other (e.g. AUD=1.8, JPY=-1.2 → diff=3.0)

        D1  → master daily gate
        H4  → subset of D1
        H1  → subset of H4
        MN1/W1 → no gate
        """
        notation_rank = {c: i for i, c in enumerate(NOTATION_ORDER)}

        def _pairs_above_diff() -> List[str]:
            results = []
            seen = set()
            for i, c1 in enumerate(FOREX_CURRENCIES):
                for c2 in FOREX_CURRENCIES[i+1:]:
                    d = abs(fx_avg[c1] - fx_avg[c2])
                    if d < min_diff:
                        continue
                    nr1 = notation_rank.get(c1, 99)
                    nr2 = notation_rank.get(c2, 99)
                    base, quote = (c1, c2) if nr1 < nr2 else (c2, c1)
                    sym = f"{base}{quote}"
                    if sym not in seen:
                        seen.add(sym)
                        results.append((sym, d))
            results.sort(key=lambda x: x[1], reverse=True)
            return [s for s, _ in results]

        if timeframe in ("MN1", "W1"):
            # Macro — independent gate, no cascading
            return _pairs_above_diff()

        if timeframe == "D1":
            pairs = _pairs_above_diff()
            self._daily_tradeable = pairs   # seeds H4 gate
            return pairs

        if timeframe == "H4":
            if not self._daily_tradeable:
                pairs = _pairs_above_diff()
                self._4h_tradeable = pairs
                return pairs
            candidates = _pairs_above_diff()
            pairs = [p for p in candidates if p in self._daily_tradeable]
            self._4h_tradeable = pairs      # seeds H1 gate
            return pairs

        if timeframe == "H1":
            gate = self._4h_tradeable or self._daily_tradeable or _pairs_above_diff()
            candidates = _pairs_above_diff()
            return [p for p in candidates if p in gate]

        return _pairs_above_diff()

    # ── Confusion resolution ──────────────────────────────────────────────────

    def resolve_bias(
        self,
        timeframe:       str,
        currency:        str,
        htf_liq_high:    Optional[float] = None,
        htf_liq_low:     Optional[float] = None,
        current_price:   Optional[float] = None,
        htf_consol_high: Optional[float] = None,
        htf_consol_low:  Optional[float] = None,
    ) -> Tuple[str, str]:
        """
        Resolve a confused currency bias.

        Resolution order:
          1. Previous period history of this TF (majority vote over last 6)
          2. HTF liquidity proximity (78.6% level)
          3. HTF consolidation extreme

        Returns (bias, reason) — bias is "bullish", "bearish", or "neutral"
        """
        history = self._bias_history.get(timeframe, [])
        recent  = history[-6:]

        bull_count = sum(1 for s in recent if currency in s.strong_group)
        bear_count = sum(1 for s in recent if currency in s.weak_group)

        if bull_count >= 4:
            return "bullish", f"Recent {timeframe} history: {bull_count}/6 bullish"
        if bear_count >= 4:
            return "bearish", f"Recent {timeframe} history: {bear_count}/6 bearish"

        # ── HTF liquidity proximity ────────────────────────────────────────
        if htf_liq_high and htf_liq_low and current_price:
            rng = htf_liq_high - htf_liq_low
            if rng > 0:
                l786_from_high = htf_liq_high - rng * 0.786
                l786_from_low  = htf_liq_low  + rng * 0.786
                if current_price <= l786_from_high:
                    return "bullish", "At 78.6% of HTF range — near HTF low, expect bounce"
                if current_price >= l786_from_low:
                    return "bearish", "At 78.6% of HTF range — near HTF high, expect turn"

        # ── HTF consolidation extreme ──────────────────────────────────────
        if htf_consol_high and htf_consol_low and current_price:
            if current_price >= htf_consol_high * 0.999:
                return "bearish", "At HTF consolidation high — expect bearish turn"
            if current_price <= htf_consol_low * 1.001:
                return "bullish", "At HTF consolidation low — expect bullish turn"

        return "neutral", "Cannot resolve — insufficient context"

    # ── Accessors ─────────────────────────────────────────────────────────────

    def get_snapshot(self, timeframe: str) -> Optional[CSSnapshot]:
        return self._snapshots.get(timeframe)

    def get_ranking(self, timeframe: str) -> Optional[List[str]]:
        s = self._snapshots.get(timeframe)
        return s.ranking if s else None

    def get_strong_weak(self, timeframe: str) -> Tuple[List[str], List[str]]:
        s = self._snapshots.get(timeframe)
        if s is None:
            return [], []
        return s.strong_group, s.weak_group

    def get_pair_signal(
        self,
        base:      str,
        quote:     str,
        timeframe: str,
    ) -> int:
        """
        Directional signal for a pair at a given timeframe.
         1 = BUY  (base has higher avg score than quote — base is stronger)
        -1 = SELL (quote has higher avg score than base — quote is stronger)
         0 = no clear separation (diff < 0.75)

        For forex: both currencies are in raw_scores.
        For metals/crypto vs USD: check metals_bias / crypto_bias directly.
        For oil/indices: check oil_bias / index_bias.
        """
        s = self._snapshots.get(timeframe)
        if s is None:
            return 0

        sym = f"{base}{quote}".upper()

        # ── Non-forex assets vs USD ────────────────────────────────────────
        for bias_dict in (s.metals_bias, s.crypto_bias, s.oil_bias, s.index_bias):
            asset_sym = f"{base}USD".upper()
            if asset_sym in bias_dict:
                bias = bias_dict[asset_sym]["bias"]
                if bias == "bullish":  return 1
                if bias == "bearish":  return -1
                return 0

        # ── Forex ──────────────────────────────────────────────────────────
        base_avg  = s.raw_scores.get(base,  {}).get("avg", 0.0)
        quote_avg = s.raw_scores.get(quote, {}).get("avg", 0.0)
        diff = base_avg - quote_avg
        if diff >= 1.3:
            return 1
        if diff <= -1.3:
            return -1
        return 0

    def get_tradeable_pairs(
        self,
        timeframe: str,
        min_diff:  float = 1.3,
    ) -> List[Tuple[str, str, int]]:
        """
        Return FOREX tradeable pairs as (base, quote, signal) tuples.
        Applies the cascading gate automatically (D1 → H4 → H1).

        For metals/crypto/oil/indices use get_tradeable_by_class().
        """
        s = self._snapshots.get(timeframe)
        if s is None:
            return []
        notation_rank = {c: i for i, c in enumerate(NOTATION_ORDER)}
        result = []
        for sym in s.tradeable_pairs:
            if len(sym) != 6:
                continue
            base  = sym[:3]
            quote = sym[3:6]
            if base not in FOREX_CURRENCIES or quote not in FOREX_CURRENCIES:
                continue
            base_avg  = s.raw_scores.get(base,  {}).get("avg", 0.0)
            quote_avg = s.raw_scores.get(quote, {}).get("avg", 0.0)
            signal = 1 if base_avg > quote_avg else -1
            result.append((base, quote, signal))
        return result

    def get_tradeable_for_bias_tf(self, bias_tf: str) -> Dict[str, List[str]]:
        """
        Return the tradeable symbol lists for a given bias timeframe.

        Each bias TF has its own independent gate:
          MN1 → monthly tradeable list (independent)
          W1  → weekly tradeable list  (independent)
          D1  → daily tradeable list   (master intraday gate)
          H4  → subset of D1 list      (cascading gate)
          H1  → subset of H4 list      (cascading gate)

        Returns dict with keys: forex, metals, crypto, oil, indices
        """
        return dict(self._tradeable_by_tf.get(bias_tf, {
            "forex": [], "metals": [], "crypto": [], "oil": [], "indices": []
        }))

    def is_symbol_tradeable_for_bias(self, symbol: str, bias_tf: str) -> bool:
        """
        Check if a symbol is tradeable for a given bias timeframe.
        Checks all asset class lists for the bias TF.
        """
        gate = self._tradeable_by_tf.get(bias_tf, {})
        sym  = symbol.upper()
        for lst in gate.values():
            if sym in lst:
                return True
        return False
        """
        Return tradeable symbols per asset class for the given timeframe.

        Returns:
          {
            "forex":   ["EURUSD", "GBPJPY", ...],   # cascading gate applied
            "metals":  ["XAUUSD", "XAGUSD"],         # bullish or bearish bias
            "crypto":  ["BTCUSD"],                   # bullish or bearish bias
            "oil":     ["USOIL"],                    # trending only
            "indices": ["US500", "GER40"],           # trending only
          }
        """
        s = self._snapshots.get(timeframe)
        if s is None:
            return {"forex": [], "metals": [], "crypto": [], "oil": [], "indices": []}
        return {
            "forex":   list(s.tradeable_pairs),
            "metals":  list(s.tradeable_metals),
            "crypto":  list(s.tradeable_crypto),
            "oil":     list(s.tradeable_oil),
            "indices": list(s.tradeable_indices),
        }

    def get_asset_bias(self, symbol: str, timeframe: str) -> str:
        """
        Get the bias for a non-forex asset (metals, crypto, oil, indices).
        Returns "bullish", "bearish", or "skip".
        """
        s = self._snapshots.get(timeframe)
        if s is None:
            return "skip"
        sym = symbol.upper()
        for bias_dict in (s.metals_bias, s.crypto_bias, s.oil_bias, s.index_bias):
            if sym in bias_dict:
                return bias_dict[sym].get("bias", "skip")
        return "skip"

    def get_daily_tradeable(self) -> List[str]:
        """Return today's daily gate list (set by last D1 snapshot)."""
        return list(self._daily_tradeable)

    def get_4h_tradeable(self) -> List[str]:
        """Return current 4H gate list (subset of daily)."""
        return list(self._4h_tradeable)

    def is_pair_tradeable(self, symbol: str, timeframe: str) -> bool:
        """
        Check if a symbol is tradeable at the given timeframe.
        Respects the cascading gate (D1 → H4 → H1).
        """
        s = self._snapshots.get(timeframe)
        if s is None:
            return False
        return symbol.upper() in s.tradeable_pairs

    def has_snapshot_for_period(self, timeframe: str) -> bool:
        """
        Check if a snapshot already exists for the current period of this timeframe.

        MN1 → current month already has monthly_snapshot
        W1  → current week already has weekly_snapshot
        D1  → today already has daily_snapshot
        H4  → current 4H slot already has a snapshot
        H1  → current 1H slot already has a snapshot

        Used on startup and in stream_handler to avoid overwriting existing snapshots.
        """
        try:
            from pathlib import Path as _Path
            import json as _json
            hf = BIAS_HISTORY_FILE
            if not hf.exists():
                return False

            with open(hf) as f:
                try:
                    data = _json.load(f)
                except (Exception,):
                    return False  # empty or corrupt file

            now       = datetime.now(timezone.utc)
            month_key = _month_key(now)
            week_key  = _iso_week_key(now)
            day_key   = _day_key(now)

            month = data.get(month_key, {})

            if timeframe == "MN1":
                return "monthly_snapshot" in month

            if timeframe == "W1":
                week = month.get("weeks", {}).get(week_key, {})
                return "weekly_snapshot" in week

            if timeframe == "D1":
                week = month.get("weeks", {}).get(week_key, {})
                day  = week.get("days", {}).get(day_key, {})
                return "daily_snapshot" in day

            if timeframe == "H4":
                h4_key = _4h_candle_key(now)
                week = month.get("weeks", {}).get(week_key, {})
                day  = week.get("days", {}).get(day_key, {})
                candle = day.get("4H_candles", {}).get(h4_key, {})
                return "snapshot" in candle

            if timeframe == "H1":
                h4_key = _4h_candle_key(now)
                h1_key = now.strftime("%Y-%m-%dT%H:00")
                week = month.get("weeks", {}).get(week_key, {})
                day  = week.get("days", {}).get(day_key, {})
                candle = day.get("4H_candles", {}).get(h4_key, {})
                return h1_key in candle.get("1H_candles", {})

        except Exception:
            pass
        return False
        """Return last n snapshots for a timeframe."""
        return self._bias_history.get(timeframe, [])[-n:]

    # ── Persistence — hierarchical monthly JSON ───────────────────────────────

    def _add_to_history(self, timeframe: str, snapshot: CSSnapshot) -> None:
        """Add to flat history list (used by resolve_bias)."""
        if timeframe not in self._bias_history:
            self._bias_history[timeframe] = []
        self._bias_history[timeframe].append(snapshot)
        # Keep last 200 per TF for resolve_bias lookups
        if len(self._bias_history[timeframe]) > 200:
            self._bias_history[timeframe] = self._bias_history[timeframe][-200:]

    def _save_hierarchy(
        self,
        timeframe: str,
        snapshot:  CSSnapshot,
        dt:        datetime,
    ) -> None:
        """
        Write the snapshot into the hierarchical JSON structure.

        Key rule: hierarchy keys (month, week, day, 4H slot) are based on
        NOW (when the snapshot is computed), NOT the bar's own timestamp.
        The bar timestamp is already stored inside the snapshot dict.

        Structure:
          month → monthly_snapshot          (MN1)
          month → weeks → week → weekly_snapshot   (W1)
          month → weeks → week → days → day → daily_snapshot  (D1)
          ... → day → 4H_candles → candle_key → snapshot       (H4)
          ... → candle_key → 1H_candles → h1_key → snapshot    (H1)
        """
        try:
            BIAS_HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)

            if BIAS_HISTORY_FILE.exists():
                try:
                    with open(BIAS_HISTORY_FILE) as f:
                        data = json.load(f)
                except (json.JSONDecodeError, ValueError):
                    data = {}  # empty or corrupt file — start fresh
            else:
                data = {}

            # ── Use NOW for all hierarchy keys ─────────────────────────────
            now       = datetime.now(timezone.utc)
            month_key = _month_key(now)
            week_key  = _iso_week_key(now)
            day_key   = _day_key(now)

            # Ensure month exists
            if month_key not in data:
                data[month_key] = {"weeks": {}}

            month = data[month_key]

            # Prune: keep current + previous month only
            all_months = sorted(data.keys())
            if len(all_months) > 2:
                for old in all_months[:-2]:
                    del data[old]

            snap_dict = _snapshot_to_dict(snapshot)

            # ── MN1: monthly_snapshot at top of month ──────────────────────
            if timeframe == "MN1":
                # Rebuild month dict with snapshot first, then weeks
                existing_weeks = month.get("weeks", {})
                data[month_key] = {
                    "monthly_snapshot":  snap_dict,
                    "tradeable_forex":   snapshot.tradeable_pairs,
                    "tradeable_metals":  snapshot.tradeable_metals,
                    "tradeable_crypto":  snapshot.tradeable_crypto,
                    "tradeable_oil":     snapshot.tradeable_oil,
                    "tradeable_indices": snapshot.tradeable_indices,
                    "weeks":             existing_weeks,
                }
                month = data[month_key]

            # ── W1: weekly_snapshot at top of week ─────────────────────────
            elif timeframe == "W1":
                weeks = month.setdefault("weeks", {})
                existing_days = weeks.get(week_key, {}).get("days", {})
                weeks[week_key] = {
                    "weekly_snapshot":   snap_dict,
                    "tradeable_forex":   snapshot.tradeable_pairs,
                    "tradeable_metals":  snapshot.tradeable_metals,
                    "tradeable_crypto":  snapshot.tradeable_crypto,
                    "tradeable_oil":     snapshot.tradeable_oil,
                    "tradeable_indices": snapshot.tradeable_indices,
                    "days":              existing_days,
                }

            # ── D1: daily_snapshot first, then 4H_candles ──────────────────
            elif timeframe == "D1":
                weeks = month.setdefault("weeks", {})
                week  = weeks.setdefault(week_key, {})
                days  = week.setdefault("days", {})
                existing_4h = days.get(day_key, {}).get("4H_candles", {})
                days[day_key] = {
                    "daily_snapshot":    snap_dict,
                    "tradeable_forex":   snapshot.tradeable_pairs,
                    "tradeable_metals":  snapshot.tradeable_metals,
                    "tradeable_crypto":  snapshot.tradeable_crypto,
                    "tradeable_oil":     snapshot.tradeable_oil,
                    "tradeable_indices": snapshot.tradeable_indices,
                    "4H_candles":        existing_4h,
                }

            # ── H4: snapshot first, then 1H_candles ────────────────────────
            elif timeframe == "H4":
                candle_key = _4h_candle_key(now)
                weeks = month.setdefault("weeks", {})
                week  = weeks.setdefault(week_key, {})
                days  = week.setdefault("days", {})
                day   = days.setdefault(day_key, {})
                candles_4h = day.setdefault("4H_candles", {})
                existing_1h = candles_4h.get(candle_key, {}).get("1H_candles", {})
                candles_4h[candle_key] = {
                    "snapshot":          snap_dict,
                    "tradeable_forex":   snapshot.tradeable_pairs,
                    "tradeable_metals":  snapshot.tradeable_metals,
                    "tradeable_crypto":  snapshot.tradeable_crypto,
                    "tradeable_oil":     snapshot.tradeable_oil,
                    "tradeable_indices": snapshot.tradeable_indices,
                    "1H_candles":        existing_1h,
                }

            # ── H1: snapshot inside the current 4H candle's 1H_candles ─────
            elif timeframe == "H1":
                candle_key_4h = _4h_candle_key(now)
                h1_key        = now.strftime("%Y-%m-%dT%H:00")
                weeks = month.setdefault("weeks", {})
                week  = weeks.setdefault(week_key, {})
                days  = week.setdefault("days", {})
                day   = days.setdefault(day_key, {})
                candles_4h = day.setdefault("4H_candles", {})
                candle     = candles_4h.setdefault(candle_key_4h, {"1H_candles": {}})
                h1_candles = candle.setdefault("1H_candles", {})
                h1_candles[h1_key] = {
                    "snapshot":          snap_dict,
                    "tradeable_forex":   snapshot.tradeable_pairs,
                    "tradeable_metals":  snapshot.tradeable_metals,
                    "tradeable_crypto":  snapshot.tradeable_crypto,
                    "tradeable_oil":     snapshot.tradeable_oil,
                    "tradeable_indices": snapshot.tradeable_indices,
                }

            with open(BIAS_HISTORY_FILE, "w") as f:
                json.dump(data, f, indent=2)

        except Exception as e:
            logger.warning(f"CS hierarchy save failed: {e}")

    def _load_history(self) -> None:
        """
        Load history from JSON on startup.
        Restores flat history (for resolve_bias) and latest snapshot per TF.
        Handles both the new hierarchical format and the old flat format
        gracefully — old files are silently discarded.
        """
        if not BIAS_HISTORY_FILE.exists():
            return
        try:
            with open(BIAS_HISTORY_FILE) as f:
                try:
                    data = json.load(f)
                except (json.JSONDecodeError, ValueError):
                    logger.info("CS history: empty or corrupt file — starting fresh")
                    return

            # ── Old flat format detection ──────────────────────────────────
            # Old format: {"D1": [{timeframe, timestamp, ...}, ...], "H4": [...]}
            # New format: {"2026-06": {"weeks": {...}}}
            # Detect old format: top-level keys are timeframe strings
            TF_KEYS = {"MN1", "W1", "D1", "H4", "H1", "M15", "M5", "M1"}
            if data and all(k in TF_KEYS for k in data.keys()):
                logger.info(
                    "CS history: old flat format detected — discarding, "
                    "will rebuild from live bars."
                )
                BIAS_HISTORY_FILE.unlink(missing_ok=True)
                return

            self._hierarchy = data

            # Walk the hierarchy and rebuild flat lists
            for month_data in data.values():
                # Monthly snapshot
                if "monthly_snapshot" in month_data:
                    s = _dict_to_snapshot(month_data["monthly_snapshot"])
                    if s:
                        self._bias_history.setdefault("MN1", []).append(s)
                        self._snapshots["MN1"] = s
                        self._tradeable_by_tf["MN1"] = {
                            "forex":   month_data.get("tradeable_forex", []),
                            "metals":  month_data.get("tradeable_metals", []),
                            "crypto":  month_data.get("tradeable_crypto", []),
                            "oil":     month_data.get("tradeable_oil", []),
                            "indices": month_data.get("tradeable_indices", []),
                        }

                for week_key, week_data in month_data.get("weeks", {}).items():
                    # Weekly snapshot
                    if "weekly_snapshot" in week_data:
                        s = _dict_to_snapshot(week_data["weekly_snapshot"])
                        if s:
                            self._bias_history.setdefault("W1", []).append(s)
                            self._snapshots["W1"] = s
                            self._tradeable_by_tf["W1"] = {
                                "forex":   week_data.get("tradeable_forex", []),
                                "metals":  week_data.get("tradeable_metals", []),
                                "crypto":  week_data.get("tradeable_crypto", []),
                                "oil":     week_data.get("tradeable_oil", []),
                                "indices": week_data.get("tradeable_indices", []),
                            }

                    for day_key, day_data in week_data.get("days", {}).items():
                        # Daily snapshot
                        if "daily_snapshot" in day_data:
                            s = _dict_to_snapshot(day_data["daily_snapshot"])
                            if s:
                                self._bias_history.setdefault("D1", []).append(s)
                                self._snapshots["D1"] = s
                                self._daily_tradeable = day_data.get(
                                    "tradeable_forex",
                                    day_data.get("tradeable_pairs", [])
                                )
                                self._tradeable_by_tf["D1"] = {
                                    "forex":   day_data.get("tradeable_forex", []),
                                    "metals":  day_data.get("tradeable_metals", []),
                                    "crypto":  day_data.get("tradeable_crypto", []),
                                    "oil":     day_data.get("tradeable_oil", []),
                                    "indices": day_data.get("tradeable_indices", []),
                                }

                        for ck, candle_data in day_data.get("4H_candles", {}).items():
                            # 4H snapshot
                            if "snapshot" in candle_data:
                                s = _dict_to_snapshot(candle_data["snapshot"])
                                if s:
                                    self._bias_history.setdefault("H4", []).append(s)
                                    self._snapshots["H4"] = s
                                    self._4h_tradeable = candle_data.get(
                                        "tradeable_forex",
                                        candle_data.get("tradeable_from_daily", [])
                                    )
                                    self._tradeable_by_tf["H4"] = {
                                        "forex":   candle_data.get("tradeable_forex", []),
                                        "metals":  candle_data.get("tradeable_metals", []),
                                        "crypto":  candle_data.get("tradeable_crypto", []),
                                        "oil":     candle_data.get("tradeable_oil", []),
                                        "indices": candle_data.get("tradeable_indices", []),
                                    }

                            for hk, h1_data in candle_data.get("1H_candles", {}).items():
                                # 1H snapshot
                                if "snapshot" in h1_data:
                                    s = _dict_to_snapshot(h1_data["snapshot"])
                                    if s:
                                        self._bias_history.setdefault("H1", []).append(s)
                                        self._snapshots["H1"] = s
                                        self._tradeable_by_tf["H1"] = {
                                            "forex":   h1_data.get("tradeable_forex", []),
                                            "metals":  h1_data.get("tradeable_metals", []),
                                            "crypto":  h1_data.get("tradeable_crypto", []),
                                            "oil":     h1_data.get("tradeable_oil", []),
                                            "indices": h1_data.get("tradeable_indices", []),
                                        }

            # Sort all flat histories by timestamp
            for tf in self._bias_history:
                self._bias_history[tf].sort(key=lambda s: s.timestamp)

            logger.info(
                f"CS history loaded from {BIAS_HISTORY_FILE} | "
                + " | ".join(
                    f"{tf}: {len(v)}" for tf, v in self._bias_history.items() if v
                )
            )

        except Exception as e:
            logger.warning(f"CS history load failed: {e}")


# ── Module-level helpers ──────────────────────────────────────────────────────

def _resolve_base_quote(pair_upper: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Resolve base and quote from a canonical pair symbol.

    Handles:
    - Standard 6-char forex (EURUSD, GBPJPY etc.)
    - Metals: XAUUSD, XAGUSD, XPTUSD etc. → (XAU, USD)
    - Crypto: BTCUSD, ETHUSD etc. → (BTC, USD)
    - Oil: USOIL, UKOIL → (USOIL, USD)
    - Indices: US500, US30, UK100, GER40 → (US500, USD) etc.

    Metals/crypto/oil/indices are ALWAYS vs USD, never crossed with anything else.
    """
    # ── Metals ──────────────────────────────────────────────────────────────
    for asset in METALS_ASSETS:
        if pair_upper == f"{asset}USD":
            return asset, "USD"

    # ── Crypto ──────────────────────────────────────────────────────────────
    for asset in CRYPTO_ASSETS:
        if pair_upper == f"{asset}USD":
            return asset, "USD"

    # ── Oil (exact symbol match) ────────────────────────────────────────────
    if pair_upper in OIL_SYMBOLS:
        return pair_upper, "USD"

    # ── Indices (exact symbol match) ────────────────────────────────────────
    if pair_upper in INDEX_SYMBOLS:
        return pair_upper, "USD"

    # ── Standard 6-char forex ───────────────────────────────────────────────
    if len(pair_upper) >= 6:
        base  = pair_upper[:3]
        quote = pair_upper[3:6]
        if base in FOREX_CURRENCIES and quote in FOREX_CURRENCIES:
            return base, quote

    return None, None


def _snapshot_to_dict(s: CSSnapshot) -> dict:
    """Serialise a CSSnapshot to a plain dict for JSON storage."""
    return {
        "timeframe":         s.timeframe,
        "timestamp":         s.timestamp,
        "scores":            s.scores,
        "ranking":           s.ranking,
        "strong_group":      s.strong_group,
        "weak_group":        s.weak_group,
        "confused":          s.confused,
        "raw_scores":        s.raw_scores,
        "tradeable_pairs":   s.tradeable_pairs,
        "metals_bias":       s.metals_bias,
        "crypto_bias":       s.crypto_bias,
        "oil_bias":          s.oil_bias,
        "index_bias":        s.index_bias,
        "tradeable_metals":  s.tradeable_metals,
        "tradeable_crypto":  s.tradeable_crypto,
        "tradeable_oil":     s.tradeable_oil,
        "tradeable_indices": s.tradeable_indices,
    }


def _dict_to_snapshot(d: dict) -> Optional[CSSnapshot]:
    """Deserialise a plain dict back to a CSSnapshot."""
    try:
        return CSSnapshot(
            timeframe         = d["timeframe"],
            timestamp         = d["timestamp"],
            scores            = d.get("scores", {}),
            ranking           = d.get("ranking", []),
            strong_group      = d.get("strong_group", []),
            weak_group        = d.get("weak_group", []),
            confused          = d.get("confused", []),
            raw_scores        = d.get("raw_scores", {}),
            tradeable_pairs   = d.get("tradeable_pairs", []),
            metals_bias       = d.get("metals_bias", {}),
            crypto_bias       = d.get("crypto_bias", {}),
            oil_bias          = d.get("oil_bias", {}),
            index_bias        = d.get("index_bias", {}),
            tradeable_metals  = d.get("tradeable_metals", []),
            tradeable_crypto  = d.get("tradeable_crypto", []),
            tradeable_oil     = d.get("tradeable_oil", []),
            tradeable_indices = d.get("tradeable_indices", []),
        )
    except Exception:
        return None
