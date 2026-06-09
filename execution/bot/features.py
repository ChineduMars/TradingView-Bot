"""
features.py
-----------
Converts a rolling window of raw bars into a feature DataFrame
using the 'ta' library (Python 3.14 compatible replacement for pandas-ta).

Same indicators as before: RSI, EMA, MACD, Bollinger Bands, ATR.
Output column names are kept identical so model.pkl alignment is unaffected.
"""

import logging
from collections import deque
from typing import Optional

import numpy as np
import pandas as pd
import ta

logger = logging.getLogger(__name__)

# ── Indicator parameters ──────────────────────────────────────────────────────
RSI_PERIOD   = 14
EMA_FAST     = 9
EMA_SLOW     = 21
MACD_FAST    = 12
MACD_SLOW    = 26
MACD_SIGNAL  = 9
BB_PERIOD    = 20
BB_STD       = 2.0
ATR_PERIOD   = 14

# Minimum bars needed before any indicator is valid
MIN_BARS = max(RSI_PERIOD, MACD_SLOW, BB_PERIOD) + 5


def generate_features(symbol: str, bar_deque: deque) -> Optional[pd.DataFrame]:
    """
    Build a single-row feature DataFrame from a rolling window of bars.

    Parameters
    ----------
    symbol    : Instrument name (for logging only)
    bar_deque : deque of bar dicts — keys: timestamp, open, high, low, close, volume

    Returns
    -------
    Single-row pd.DataFrame of features, or None if not enough data.
    """
    if len(bar_deque) < MIN_BARS:
        logger.debug(f"{symbol}: Only {len(bar_deque)} bars, need {MIN_BARS}. Waiting...")
        return None

    # ── Build OHLCV DataFrame ─────────────────────────────────────────────
    df = pd.DataFrame(list(bar_deque))
    df = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = df.astype({
        "open": float, "high": float,
        "low": float, "close": float, "volume": float
    })

    close  = df["close"]
    high   = df["high"]
    low    = df["low"]
    volume = df["volume"]

    # ── RSI ───────────────────────────────────────────────────────────────
    df[f"RSI_{RSI_PERIOD}"] = ta.momentum.RSIIndicator(
        close=close, window=RSI_PERIOD
    ).rsi()

    # ── EMA fast & slow ───────────────────────────────────────────────────
    df[f"EMA_{EMA_FAST}"] = ta.trend.EMAIndicator(
        close=close, window=EMA_FAST
    ).ema_indicator()

    df[f"EMA_{EMA_SLOW}"] = ta.trend.EMAIndicator(
        close=close, window=EMA_SLOW
    ).ema_indicator()

    # ── MACD ──────────────────────────────────────────────────────────────
    macd_obj = ta.trend.MACD(
        close=close,
        window_fast=MACD_FAST,
        window_slow=MACD_SLOW,
        window_sign=MACD_SIGNAL,
    )
    df[f"MACD_{MACD_FAST}_{MACD_SLOW}_{MACD_SIGNAL}"]  = macd_obj.macd()
    df[f"MACDh_{MACD_FAST}_{MACD_SLOW}_{MACD_SIGNAL}"] = macd_obj.macd_diff()
    df[f"MACDs_{MACD_FAST}_{MACD_SLOW}_{MACD_SIGNAL}"] = macd_obj.macd_signal()

    # ── Bollinger Bands ───────────────────────────────────────────────────
    bb_obj = ta.volatility.BollingerBands(
        close=close, window=BB_PERIOD, window_dev=BB_STD
    )
    bb_key = f"{BB_PERIOD}_{BB_STD}"
    df[f"BBL_{bb_key}"] = bb_obj.bollinger_lband()
    df[f"BBM_{bb_key}"] = bb_obj.bollinger_mavg()
    df[f"BBU_{bb_key}"] = bb_obj.bollinger_hband()
    df[f"BBB_{bb_key}"] = bb_obj.bollinger_wband()   # bandwidth
    df[f"BBP_{bb_key}"] = bb_obj.bollinger_pband()   # percent band

    # ── ATR ───────────────────────────────────────────────────────────────
    df[f"ATRr_{ATR_PERIOD}"] = ta.volatility.AverageTrueRange(
        high=high, low=low, close=close, window=ATR_PERIOD
    ).average_true_range()

    # ── Derived features ──────────────────────────────────────────────────
    df["ema_cross"]     = df[f"EMA_{EMA_FAST}"] - df[f"EMA_{EMA_SLOW}"]

    band_width          = df[f"BBU_{bb_key}"] - df[f"BBL_{bb_key}"]
    df["bb_position"]   = (close - df[f"BBL_{bb_key}"]) / band_width.replace(0, np.nan)

    vol_mean            = volume.mean()
    vol_std             = volume.std() + 1e-9
    df["volume_zscore"] = (volume - vol_mean) / vol_std

    # ── Extract latest completed row ──────────────────────────────────────
    latest = df.iloc[[-1]].copy()
    latest = latest.drop(columns=["timestamp"], errors="ignore")
    latest = latest.dropna(axis=1, how="all")

    if latest.isnull().values.any():
        nan_cols = latest.columns[latest.isnull().any()].tolist()
        logger.debug(f"{symbol}: NaN in features {nan_cols}, skipping.")
        return None

    logger.debug(f"{symbol}: Features OK — {len(latest.columns)} columns")
    return latest
