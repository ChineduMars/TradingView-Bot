"""
train_model.py
--------------
Train an XGBoost classifier on trade_log.csv to predict trade outcomes.

Role of the ML model:
  The price action framework (M1-M5 entry models) generates trade signals.
  The ML model acts as a CONFIDENCE FILTER — it scores each signal before
  execution and blocks low-probability setups.

  Input  : trade context features (bias TF, entry model, market states,
           CS rankings, session, trade type etc.)
  Target : label (1=WIN, 0=LOSS)

  The model does NOT generate signals — it filters them.

Usage:
    .venv\Scripts\python.exe scripts/train_model.py

Output:
    data/model.pkl  — trained XGBoost pipeline (replaces dummy model)
    data/model_report.txt — feature importance + performance metrics

Requirements:
    At least 50 closed trades in data/trade_log.csv before training is useful.
    More trades = better model. Aim for 200+ before trusting it in production.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

TRADE_LOG  = ROOT / "data" / "trade_log.csv"
MODEL_OUT  = ROOT / "data" / "model.pkl"
REPORT_OUT = ROOT / "data" / "model_report.txt"

# ── Feature columns used for training ────────────────────────────────────────
# These are all available in trade_log.csv after trades close.
# Categorical columns are label-encoded before training.

CATEGORICAL_FEATURES = [
    "bias_tf",          # MN1, W1, D1, H4, H1, M15
    "entry_tf",         # D1, H4, H1, M15, M5, M1
    "trade_type",       # TREND, PULLBACK
    "entry_model",      # M1-A, M1-B, M2, M3, M4, M5
    "bias_state",       # TREND_BUY, TREND_SELL, CONSOLIDATION etc.
    "entry_state",
    "cs_engine_type",   # forex, metals, crypto, indices, commodities
    "session_5pm",      # BULL, BEAR, CONSOL, ?
    "session_9pm",
    "session_1am",
]

NUMERIC_FEATURES = [
    "confidence",       # signal engine confidence score
    "cs_base_rank",     # CS rank of base currency/asset
    "cs_quote_rank",    # CS rank of quote currency/asset
    "cs_rank_diff",     # absolute rank difference
    "risk_pips",        # stop distance in pips
    "cof_active",       # bool → 0/1
    "cof_confirmed",
    "liq_run",
    "fvg_present",
    "is_pre_london",
]

TARGET = "label"   # 1=WIN, 0=LOSS


def load_and_prepare(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Only use closed trades (label 0 or 1)
    df = df[df[TARGET].isin([0, 1])].copy()

    if len(df) == 0:
        raise ValueError(
            "No closed trades found in trade_log.csv.\n"
            "The bot needs to run and close trades before training is possible.\n"
            f"Current rows: {pd.read_csv(path).shape[0]} (all OPEN)"
        )

    print(f"Loaded {len(df)} closed trades.")
    print(f"  WIN : {(df[TARGET]==1).sum()} ({(df[TARGET]==1).mean()*100:.1f}%)")
    print(f"  LOSS: {(df[TARGET]==0).sum()} ({(df[TARGET]==0).mean()*100:.1f}%)")

    # Encode categorical features
    encoders = {}
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str).fillna("unknown"))
            encoders[col] = le
        else:
            df[col] = 0

    # Ensure numeric features exist and are numeric
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        else:
            df[col] = 0

    return df, encoders


def build_features(df: pd.DataFrame) -> tuple:
    all_features = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    available    = [f for f in all_features if f in df.columns]
    X = df[available].values.astype(float)
    y = df[TARGET].values.astype(int)
    return X, y, available


def train(df: pd.DataFrame, feature_cols: list) -> XGBClassifier:
    X, y, _ = build_features(df)

    model = XGBClassifier(
        n_estimators      = 300,
        max_depth         = 4,
        learning_rate     = 0.05,
        subsample         = 0.8,
        colsample_bytree  = 0.8,
        min_child_weight  = 5,     # prevents overfitting on small datasets
        scale_pos_weight  = (y == 0).sum() / max((y == 1).sum(), 1),  # handle imbalance
        use_label_encoder = False,
        eval_metric       = "logloss",
        random_state      = 42,
        n_jobs            = -1,
    )

    # Cross-validation to estimate real performance
    if len(df) >= 50:
        cv = StratifiedKFold(n_splits=min(5, len(df) // 10), shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
        print(f"\nCross-validation ROC-AUC: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
        print(f"  Fold scores: {[f'{s:.3f}' for s in cv_scores]}")
    else:
        print(f"\nWarning: only {len(df)} trades — CV skipped. Need 50+ for reliable estimates.")

    # Train on full dataset
    model.fit(X, y)
    model.feature_names_in_ = np.array(feature_cols)

    return model


def generate_report(model, df, feature_cols, encoders) -> str:
    X, y, _ = build_features(df)
    y_pred  = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]

    lines = []
    lines.append("=" * 60)
    lines.append("TRADING BOT ML MODEL REPORT")
    lines.append("=" * 60)
    lines.append(f"\nTraining data: {len(df)} closed trades")
    lines.append(f"  WIN : {(y==1).sum()} ({(y==1).mean()*100:.1f}%)")
    lines.append(f"  LOSS: {(y==0).sum()} ({(y==0).mean()*100:.1f}%)")

    lines.append("\n── Classification Report ──")
    lines.append(classification_report(y, y_pred, target_names=["LOSS", "WIN"]))

    try:
        auc = roc_auc_score(y, y_proba)
        lines.append(f"ROC-AUC (train): {auc:.3f}")
        lines.append("  (Note: train AUC is optimistic — use CV score for real estimate)")
    except Exception:
        pass

    lines.append("\n── Feature Importance (top 15) ──")
    importances = model.feature_importances_
    feat_imp = sorted(
        zip(feature_cols, importances),
        key=lambda x: x[1], reverse=True
    )
    for feat, imp in feat_imp[:15]:
        bar = "█" * int(imp * 50)
        lines.append(f"  {feat:<25} {imp:.4f}  {bar}")

    lines.append("\n── Performance by Alignment ──")
    df2 = df.copy()
    df2["alignment"] = df2["bias_tf"].astype(str) + "→" + df2["entry_tf"].astype(str)
    for align in df2["alignment"].unique():
        sub = df2[df2["alignment"] == align]
        wr  = (sub[TARGET] == 1).mean() * 100
        lines.append(f"  {align:<12} {len(sub):>4} trades  WR={wr:.1f}%")

    lines.append("\n── Performance by Trade Type ──")
    for tt in df2["trade_type"].unique():
        sub = df2[df2["trade_type"] == tt]
        wr  = (sub[TARGET] == 1).mean() * 100
        lines.append(f"  {tt:<20} {len(sub):>4} trades  WR={wr:.1f}%")

    lines.append("\n── Performance by Entry Model ──")
    for em in df2["entry_model"].unique():
        sub = df2[df2["entry_model"] == em]
        wr  = (sub[TARGET] == 1).mean() * 100
        lines.append(f"  {em:<10} {len(sub):>4} trades  WR={wr:.1f}%")

    lines.append("\n── TP Level Analysis ──")
    lines.append("  % of trades reaching each R level:")
    tp_cols = {
        "2R":   "reached_2r",
        "2.5R": "reached_2_5r",
        "3R":   "reached_3r",
        "3.5R": "reached_3_5r",
        "4R":   "reached_4r",
        "5R":   "reached_5r",
        "6R":   "reached_6r",
        "7R":   "reached_7r",
    }
    for label, col in tp_cols.items():
        if col in df2.columns:
            pct = df2[col].mean() * 100
            bar = "█" * int(pct / 5)
            lines.append(f"  {label:<6} {pct:>5.1f}%  {bar}")

    lines.append("\n── Optimal TP by Trade Type ──")
    for tt_enc in df2["trade_type"].unique():
        sub = df2[df2["trade_type"] == tt_enc]
        best_tp = None
        best_pct = 0
        for label, col in tp_cols.items():
            if col in sub.columns:
                pct = sub[col].mean() * 100
                if pct >= 50 and float(label.replace("R","")) > best_pct:
                    best_pct = float(label.replace("R",""))
                    best_tp  = label
        lines.append(f"  {tt_enc:<20} → Best TP where ≥50% reach: {best_tp or 'N/A'}")

    return "\n".join(lines)


def main():
    if not TRADE_LOG.exists():
        print(f"ERROR: {TRADE_LOG} not found. Run the bot first to collect trades.")
        sys.exit(1)

    print("Loading trade log...")
    df, encoders = load_and_prepare(TRADE_LOG)

    if len(df) < 20:
        print(
            f"\nWARNING: Only {len(df)} closed trades. Model will not be reliable.\n"
            "Skipping training — run again when more trades have closed."
        )
        sys.exit(0)

    X, y, feature_cols = build_features(df)
    print(f"\nFeatures used ({len(feature_cols)}): {feature_cols}")

    print("\nTraining XGBoost model...")
    model = train(df, feature_cols)

    # Save model
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_OUT)
    print(f"\nModel saved → {MODEL_OUT}")

    # Generate and save report
    report = generate_report(model, df, feature_cols, encoders)
    print("\n" + report)
    REPORT_OUT.write_text(report)
    print(f"\nReport saved → {REPORT_OUT}")

    print("\nDone. Restart the bot to use the new model.")
    print("The model acts as a confidence filter — it scores signals before execution.")
    print(f"Current SIGNAL_THRESHOLD in .env controls the cutoff (default: 0.70)")


if __name__ == "__main__":
    main()
