"""
train_model.py  —  ATMOS Air Quality ML Training Script
=========================================================
PURPOSE  : One-time offline training. Run this whenever you have
           a new dataset or want to retrain with updated thresholds.

INPUT    : General_report_log.csv
           Expected columns (case-insensitive):
             Timestamp, Time(s), CO, AIR, SMOKE,
             CO_LVL, AIR_LVL, SMOKE_LVL, STATUS

OUTPUT   : model.pkl          — trained RandomForest classifier
           model_meta.json    — accuracy, feature importance, class names
                                (loaded by ATMOS.py at startup)

USAGE    :
    pip install scikit-learn joblib pandas numpy
    python train_model.py
    python train_model.py --csv path/to/other.csv
    python train_model.py --model GradientBoosting
    python train_model.py --csv data.csv --model RandomForest --test-size 0.25

ARCHITECTURE (two-phase):
    Phase 1 (this script) — heavy training, runs once, saves model.pkl
    Phase 2 (ATMOS.py)    — loads model.pkl, does fast inference only
"""

import os
import sys
import json
import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy  as np
import pandas as pd
import joblib

from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing   import LabelEncoder
from sklearn.metrics         import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score
)
from sklearn.pipeline        import Pipeline
from sklearn.preprocessing   import StandardScaler

# ================================================================
# CONFIGURATION  (can be overridden with CLI args)
# ================================================================
DEFAULT_CSV        = "General_report_log.csv"
DEFAULT_MODEL_TYPE = "RandomForest"   # "RandomForest" | "GradientBoosting"
DEFAULT_TEST_SIZE  = 0.20
MODEL_PKL          = "model.pkl"
MODEL_META_JSON    = "model_meta.json"

# Base sensor feature columns and target mapping
BASE_FEATURE_COLS = ["CO", "AIR", "SMOKE"]
TARGET_COL        = "STATUS"

# ================================================================
# CLI
# ================================================================
def parse_args():
    p = argparse.ArgumentParser(
        description="ATMOS ML Training Script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    p.add_argument("--csv",        default=DEFAULT_CSV,
                   help=f"Path to training CSV (default: {DEFAULT_CSV})")
    p.add_argument("--model",      default=DEFAULT_MODEL_TYPE,
                   choices=["RandomForest", "GradientBoosting"],
                   help="Model type (default: RandomForest)")
    p.add_argument("--test-size",  default=DEFAULT_TEST_SIZE, type=float,
                   help="Fraction of data held out for testing (default: 0.20)")
    p.add_argument("--n-estimators", default=200, type=int,
                   help="Number of trees / estimators (default: 200)")
    p.add_argument("--output-pkl",  default=MODEL_PKL,
                   help=f"Output model file (default: {MODEL_PKL})")
    p.add_argument("--output-meta", default=MODEL_META_JSON,
                   help=f"Output meta JSON (default: {MODEL_META_JSON})")
    return p.parse_args()

# ================================================================
# STEP 1 — LOAD & VALIDATE CSV
# ================================================================
def load_csv(path):
    print(f"\n{'='*60}")
    print(f"  ATMOS  ML  TRAINING  PIPELINE")
    print(f"{'='*60}")
    print(f"\n[1/6] Loading dataset: {path}")

    if not os.path.exists(path):
        print(f"\n  ERROR: File not found: {path}")
        print(f"  Make sure General_report_log.csv is in the same folder.")
        sys.exit(1)

    df = pd.read_csv(path)

    # Clean up whitespace formatting from raw columns
    df.columns = [c.strip().upper().replace(" ", "_") for c in df.columns]

    # Map target variables safely
    col_map = {}
    for col in df.columns:
        if "CO" in col and "AIR" not in col and "LVL" not in col: col_map[col] = "CO"
        if "AIR" in col and "LVL" not in col:                       col_map[col] = "AIR"
        if "SMOKE" in col and "LVL" not in col:                     col_map[col] = "SMOKE"
        if "STATUS" in col:                                         col_map[col] = "STATUS"
        if "TIME(S)" in col or col == "TIME":                       col_map[col] = "TIME_S"

    df = df.rename(columns=col_map)

    # Check for basic required properties
    missing = [c for c in BASE_FEATURE_COLS + [TARGET_COL, "TIME_S"] if c not in df.columns]
    if missing:
        print(f"\n  ERROR: Missing required columns: {missing}")
        sys.exit(1)

    # Parse Hour, Minute, and Second out of Timestamp. Year, Month, and Date are strictly removed.
    timestamp_col = [c for c in df.columns if "TIMESTAMP" in c]
    if timestamp_col:
        print("  [INFO] Extracting HOUR, MINUTE, and SECOND. Year, Month, and Date completely eliminated.")
        dt_series = pd.to_datetime(df[timestamp_col[0]], errors="coerce")
        df["HOUR"]   = dt_series.dt.hour
        df["MINUTE"] = dt_series.dt.minute
        df["SECOND"] = dt_series.dt.second
        df.drop(columns=[timestamp_col[0]], inplace=True)
    else:
        # Fallback parameters if target Timestamp series is missing
        df["HOUR"]   = 0
        df["MINUTE"] = 0
        df["SECOND"] = 0

    print(f"  Total rows loaded : {len(df):,}")
    return df

# ================================================================
# STEP 2 — CLEAN & PREPROCESS
# ================================================================
def preprocess(df):
    print(f"\n[2/6] Preprocessing data ...")
    initial_rows = len(df)

    active_numeric = BASE_FEATURE_COLS + ["TIME_S", "HOUR", "MINUTE", "SECOND"]
    
    # Drop rows where critical components are completely missing
    df.dropna(subset=active_numeric + [TARGET_COL], inplace=True)

    for col in active_numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.dropna(subset=active_numeric, inplace=True)

    df[TARGET_COL] = df[TARGET_COL].astype(str).str.strip().str.upper()

    # Retain strictly valid system status markers
    valid_classes = {"SAFE", "MODE", "WARNING", "DANGER"}
    before = len(df)
    df = df[df[TARGET_COL].isin(valid_classes)]
    dropped_class = before - len(df)
    if dropped_class:
        print(f"  Dropped {dropped_class} rows with unknown STATUS values")

    # Outlier clipping step (beyond 3× IQR per sensor)
    for col in BASE_FEATURE_COLS:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        lo, hi = Q1 - 3 * IQR, Q3 + 3 * IQR
        n_clip = ((df[col] < lo) | (df[col] > hi)).sum()
        if n_clip:
            df[col] = df[col].clip(lo, hi)
            print(f"  Clipped {n_clip} outliers in {col}")

    dropped_total = initial_rows - len(df)
    print(f"  Rows after cleaning : {len(df):,}  ({dropped_total} dropped)")

    # Class distribution visual report matrix
    print(f"\n  Class distribution:")
    dist = df[TARGET_COL].value_counts()
    for cls, cnt in dist.items():
        bar = "#" * int(cnt / dist.max() * 30)
        pct = cnt / len(df) * 100
        print(f"    {cls:<10} {cnt:>5,}  {bar}  ({pct:.1f}%)")

    return df

# ================================================================
# STEP 3 — FEATURE ENGINEERING
# ================================================================
def engineer_features(df):
    print(f"\n[3/6] Engineering features ...")
    df = df.copy()

    # Risk factor formula
    df["RISK_INDEX"] = (
        df["CO"]    / 200.0 * 0.45 +
        df["AIR"]   / 2000.0 * 0.30 +
        df["SMOKE"] / 1000.0 * 0.25
    ).clip(0, 1)

    # Geometric matrix variations
    df["CO_AIR"]    = df["CO"]    * df["AIR"]    / 1e5
    df["CO_SMOKE"]  = df["CO"]    * df["SMOKE"]  / 1e4
    df["AIR_SMOKE"] = df["AIR"]   * df["SMOKE"]  / 1e5

    # Threshold binary parameters
    df["CO_OVER"]    = (df["CO"]    >= 200.0).astype(int)
    df["AIR_OVER"]   = (df["AIR"]   >= 2000.0).astype(int)
    df["SMOKE_OVER"] = (df["SMOKE"] >= 1000.0).astype(int)

    # Master feature vector list containing strictly Hour, Minute, Second, and Time(s)
    feature_cols = [
        "CO", "AIR", "SMOKE",
        "TIME_S", "HOUR", "MINUTE", "SECOND",  # Exact isolated timeframe elements
        "RISK_INDEX",
        "CO_AIR", "CO_SMOKE", "AIR_SMOKE",
        "CO_OVER", "AIR_OVER", "SMOKE_OVER"
    ]

    print(f"  Features used : {feature_cols}")
    return df, feature_cols

# ================================================================
# STEP 4 — TRAIN / TEST SPLIT
# ================================================================
def split_data(df, feature_cols, target_col, test_size):
    print(f"\n[4/6] Splitting data (test size = {test_size:.0%}) ...")

    X = df[feature_cols].values
    y = df[target_col].values

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=test_size, random_state=42, stratify=y_enc
    )

    print(f"  Train samples  : {len(X_train):,}")
    print(f"  Test samples   : {len(X_test):,}")
    print(f"  Classes        : {list(le.classes_)}")

    return X_train, X_test, y_train, y_test, le

# ================================================================
# STEP 5 — BUILD & TRAIN MODEL
# ================================================================
def build_model(model_type, n_estimators):
    if model_type == "RandomForest":
        return RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=12,
            min_samples_split=4,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    else:
        return GradientBoostingClassifier(
            n_estimators=n_estimators,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.85,
            random_state=42,
        )

def train(clf, X_train, y_train, le, feature_cols):
    print(f"\n[5/6] Training {type(clf).__name__} ({clf.n_estimators} estimators) ...")

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    clf),
    ])
    pipe.fit(X_train, y_train)
    print(f"  Training complete.")
    
    print(f"  Running 5-fold cross-validation ...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cvs = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
    print(f"  CV F1-macro: {cvs.mean():.4f} +/- {cvs.std():.4f}")

    return pipe

# ================================================================
# STEP 6 — EVALUATE & SAVE
# ================================================================
def evaluate_and_save(pipe, X_test, y_test, le, feature_cols,
                      model_type, output_pkl, output_meta):
    print(f"\n[6/6] Evaluating on held-out test set ...")

    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")

    print(f"\n  Test Accuracy  : {acc:.4f} ({acc*100:.1f}%)")
    print(f"  F1-macro       : {f1_macro:.4f}")
    print(f"\n  Detailed classification report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_, digits=4))

    inner_clf = pipe.named_steps["clf"]
    if hasattr(inner_clf, "feature_importances_"):
        print(f"  Feature importances:")
        importances = inner_clf.feature_importances_
        for name, imp in sorted(zip(feature_cols, importances), key=lambda x: -x[1]):
            bar = "#" * int(imp * 40)
            print(f"    {name:<14}  {imp:.4f}  {bar}")
    else:
        importances = None

    # Save operational binary engine model
    joblib.dump(pipe, output_pkl)
    print(f"\n  Saved model  : {output_pkl}")

    # Build operational analytics profile mappings without calendar datetime context
    fi_map = {}
    if importances is not None:
        for i, name in enumerate(feature_cols):
            fi_map[name] = float(importances[i])

    meta = {
        "model_type"        : model_type,
        "accuracy"          : round(float(acc), 4),
        "f1_macro"          : round(float(f1_macro), 4),
        "classes"           : list(le.classes_),
        "feature_cols"      : feature_cols,
        "feature_importance": fi_map,
        "trained_on_rows"   : int(len(X_test) / DEFAULT_TEST_SIZE),
        "trained_at"        : pd.Timestamp.now().isoformat(),
    }

    with open(output_meta, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  Saved meta   : {output_meta}")
    return meta

# ================================================================
# MAIN ENTRYPOINT
# ================================================================
def main():
    args = parse_args()
    df = load_csv(args.csv)
    df = preprocess(df)

    if len(df) < 50:
        print(f"\n  ERROR: Only {len(df)} usable data instances verified. Retraining canceled.")
        sys.exit(1)

    # Check all classes present
    present = set(df[TARGET_COL].unique())
    needed  = {"SAFE", "MODE", "WARNING", "DANGER"}
    lacking = needed - present
    if lacking:
        print(f"\n  WARNING: Classes missing from dataset: {lacking}")
        print(f"  The model will not be able to predict these classes.")
        print(f"  Run more sensor data to capture all 4 levels, then retrain.")

    df, feature_cols = engineer_features(df)
    
    # FIXED: Restored 'le' variable directly into multi-variable unpacking sequence line
    X_train, X_test, y_train, y_test, le = split_data(df, feature_cols, TARGET_COL, args.test_size)

    clf = build_model(args.model, args.n_estimators)
    pipe = train(clf, X_train, y_train, le, feature_cols)

    meta = evaluate_and_save(pipe, X_test, y_test, le, feature_cols, args.model, args.output_pkl, args.output_meta)
    
    print(f"\n{'='*60}")
    print(f"  TRAINING COMPLETE")
    print(f"  Model    : {args.model}")
    print(f"  Accuracy : {meta['accuracy']*100:.1f}%")
    print(f"  F1-macro : {meta['f1_macro']*100:.1f}%")
    print(f"  Output   : {args.output_pkl}  +  {args.output_meta}")
    print(f"\n  Next step: run ATMOS.py — it will auto-load {args.output_pkl}")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    main()