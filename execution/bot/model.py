"""
model.py
--------
ML model loading and prediction.

Role:
  The price action framework (M1-M5 entry models) generates trade signals.
  This model acts as a CONFIDENCE FILTER — it scores each signal before
  execution and blocks low-probability setups.

  Input  : trade context features (bias TF, entry model, market states,
           CS rankings, session, trade type etc.)
  Target : probability of WIN (1) vs LOSS (0)

  The model does NOT generate signals — it filters them.

Supported model types:
  - XGBoostClassifier (primary — trained by scripts/train_model.py)
  - sklearn Pipeline with RandomForest (legacy dummy model)
  - Any sklearn-compatible model with predict_proba()

Signal output:
   1  = BUY  (confidence >= threshold)
  -1  = SELL (confidence >= threshold)
   0  = HOLD (below threshold or no model)
"""

import logging
import warnings
from pathlib import Path
from typing import Optional, Tuple

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def load_model(path: Path):
    """Load a serialised model from disk. Returns None if not found."""
    path = Path(path)
    if not path.exists():
        logger.warning(
            f"Model file not found: {path} — running without ML filter.\n"
            "Train a model with: .venv\\Scripts\\python.exe scripts/train_model.py"
        )
        return None

    model = joblib.load(path)
    logger.info(f"Model loaded from {path} — type: {type(model).__name__}")
    return model


def predict(
    model,
    feature_df: pd.DataFrame,
    threshold: float = 0.70,
    direction: int = 0,
) -> Tuple[int, float]:
    """
    Score a trade signal using the ML model.

    Parameters
    ----------
    model      : XGBoost or sklearn-compatible model
    feature_df : Single-row DataFrame of trade context features
    threshold  : Min WIN probability to allow the trade
    direction  : Intended trade direction (1=BUY, -1=SELL) from signal engine

    Returns
    -------
    (signal, confidence)
        signal     : direction if confidence >= threshold, else 0 (blocked)
        confidence : float 0–1 (probability of WIN)
    """
    if model is None:
        # No model — pass all signals through with neutral confidence
        return direction, 0.75

    if direction == 0:
        return 0, 0.0

    try:
        X = feature_df.reset_index(drop=True)

        # Align features to what the model was trained on
        X = _align_features(model, X)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            if hasattr(model, "predict_proba"):
                proba   = model.predict_proba(X)[0]
                classes = list(model.classes_)

                # Get probability of WIN (class 1)
                if 1 in classes:
                    win_prob = float(proba[classes.index(1)])
                else:
                    win_prob = float(np.max(proba))

                confidence = win_prob

                if confidence < threshold:
                    logger.debug(
                        f"ML filter blocked signal (WIN prob={confidence:.2f} < {threshold})"
                    )
                    return 0, confidence

                return direction, confidence

            else:
                # No probability — just use the raw prediction
                pred = int(model.predict(X)[0])
                return (direction if pred == 1 else 0), 1.0

    except Exception as e:
        logger.error(f"ML prediction error: {e}", exc_info=True)
        # On error, pass the signal through (don't block due to model failure)
        return direction, 0.75


def build_feature_row(
    symbol:        str,
    bias_tf:       str,
    entry_tf:      str,
    trade_type:    str,
    entry_model:   str,
    confidence:    float,
    bias_state:    str,
    entry_state:   str,
    cs_engine_type: str,
    cs_base_rank:  int,
    cs_quote_rank: int,
    cs_rank_diff:  int,
    cof_active:    bool,
    cof_confirmed: bool,
    liq_run:       bool,
    fvg_present:   bool,
    session_5pm:   str,
    session_9pm:   str,
    session_1am:   str,
    risk_pips:     float,
    is_pre_london: bool,
) -> pd.DataFrame:
    """
    Build a single-row feature DataFrame for ML prediction.

    This mirrors the columns in trade_log.csv that the model was trained on.
    Called by signal_engine before executing a trade.

    Categorical features are passed as strings — the model handles encoding
    internally via XGBoost's native categorical support or label encoding
    applied during training (stored in feature_names_in_).
    """
    # Encode categoricals as integers using a stable hash
    # (matches the LabelEncoder behaviour from train_model.py for known values)
    def _encode(val: str) -> int:
        _map = {
            # bias_tf / entry_tf
            "MN1": 0, "W1": 1, "D1": 2, "H4": 3, "H1": 4, "M15": 5, "M5": 6, "M1": 7,
            # trade_type
            "TREND": 0, "PULLBACK": 1,
            # entry_model
            "M1-A": 0, "M1-B": 1, "M2": 2, "M3": 3, "M4": 4, "M5": 5,
            # market states
            "TREND_BUY": 0, "TREND_SELL": 1,
            "CONSOLIDATION": 2, "CONSOLIDATION_INCLINED_BUY": 3,
            "CONSOLIDATION_INCLINED_SELL": 4, "UNDEFINED": 5,
            # cs_engine_type
            "forex": 0, "metals": 1, "crypto": 2, "indices": 3, "commodities": 4,
            # session
            "BULL": 0, "BEAR": 1, "CONSOL": 2, "?": 3,
        }
        return _map.get(str(val), -1)

    row = {
        "bias_tf":          _encode(bias_tf),
        "entry_tf":         _encode(entry_tf),
        "trade_type":       _encode(trade_type),
        "entry_model":      _encode(entry_model),
        "bias_state":       _encode(bias_state),
        "entry_state":      _encode(entry_state),
        "cs_engine_type":   _encode(cs_engine_type),
        "session_5pm":      _encode(session_5pm),
        "session_9pm":      _encode(session_9pm),
        "session_1am":      _encode(session_1am),
        "confidence":       float(confidence),
        "cs_base_rank":     int(cs_base_rank),
        "cs_quote_rank":    int(cs_quote_rank),
        "cs_rank_diff":     int(cs_rank_diff),
        "risk_pips":        float(risk_pips),
        "cof_active":       int(cof_active),
        "cof_confirmed":    int(cof_confirmed),
        "liq_run":          int(liq_run),
        "fvg_present":      int(fvg_present),
        "is_pre_london":    int(is_pre_london),
    }
    return pd.DataFrame([row])


def _align_features(model, feature_df: pd.DataFrame) -> pd.DataFrame:
    """
    Align feature_df columns to match what the model was trained on.
    Fills missing columns with 0, drops extra columns.
    """
    # Get expected feature names from model
    expected = None
    if hasattr(model, "feature_names_in_"):
        expected = list(model.feature_names_in_)
    elif hasattr(model, "get_booster"):
        try:
            expected = model.get_booster().feature_names
        except Exception:
            pass

    if expected is None:
        return feature_df  # can't align — pass through

    row = {}
    for col in expected:
        if col in feature_df.columns:
            row[col] = float(feature_df[col].iloc[0])
        else:
            row[col] = 0.0

    return pd.DataFrame([row], columns=expected)
