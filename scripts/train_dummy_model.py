"""
train_dummy_model.py
--------------------
Generates a dummy RandomForestClassifier trained on random data
and saves it to data/model.pkl.

Purpose: lets the bot run immediately without real training data.
The model produces random signals — fine for pipeline/connectivity testing.

Usage:
    python scripts/train_dummy_model.py

Replace data/model.pkl with a real trained model when ready.
"""

import sys
from pathlib import Path

# ── Ensure project root is on path ───────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ── Feature columns must match what features.py generates ────────────────────
# If you add/remove indicators in features.py, update this list too.
FEATURE_COLUMNS = [
    "open", "high", "low", "close", "volume",
    "RSI_14",
    "EMA_9",
    "EMA_21",
    "MACD_12_26_9",
    "MACDh_12_26_9",
    "MACDs_12_26_9",
    "BBL_20_2.0",
    "BBM_20_2.0",
    "BBU_20_2.0",
    "BBB_20_2.0",
    "BBP_20_2.0",
    "ATRr_14",
    "ema_cross",
    "bb_position",
    "volume_zscore",
]

N_SAMPLES  = 2000
CLASSES    = [-1, 0, 1]   # sell, hold, buy
OUTPUT_PATH = ROOT / "data" / "model.pkl"


def main():
    n_features = len(FEATURE_COLUMNS)
    print(f"Generating dummy training data ({N_SAMPLES} samples, {n_features} features)...")

    np.random.seed(42)
    X = np.random.randn(N_SAMPLES, n_features)
    y = np.random.choice(CLASSES, size=N_SAMPLES, p=[0.3, 0.4, 0.3])

    counts = dict(zip(*np.unique(y, return_counts=True)))
    print(f"Class distribution: {counts}")

    # Pipeline: scaler + classifier
    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42,
        class_weight="balanced",
    )
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    clf),
    ])
    model.fit(X, y)

    # Attach feature names to the classifier step so align_features() works
    model["clf"].feature_names_in_ = np.array(FEATURE_COLUMNS)

    # Save
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUTPUT_PATH)

    print(f"\nDummy model saved → {OUTPUT_PATH}")
    print("The bot can now run. Replace this model with a real one when ready.")


if __name__ == "__main__":
    main()
