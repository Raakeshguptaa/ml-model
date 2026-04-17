"""
models/train.py
---------------
Training pipeline for hospital patient arrival forecasting model.
Uses scikit-learn (RandomForest + XGBoost) ensemble for 7-day ahead predictions.
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
import warnings
from typing import Dict, Tuple

warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.preprocessing import load_data, build_daily_features, get_feature_columns, SPECIALITY_COLUMNS

# Model save paths
MODEL_DIR = "models/saved"
os.makedirs(MODEL_DIR, exist_ok=True)

ENSEMBLE_MODEL_PATH = os.path.join(MODEL_DIR, "ensemble_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
HOSP_MAP_PATH = os.path.join(MODEL_DIR, "hospital_mapping.pkl")
FEATURE_COLS_PATH = os.path.join(MODEL_DIR, "feature_columns.pkl")
TRAIN_STATS_PATH = os.path.join(MODEL_DIR, "train_stats.pkl")


def train_model(data_path: str = "data/full_data.csv", test_size: float = 0.2, val_size: float = 0.1) -> Dict:
    """
    Complete training pipeline:
    1. Load and preprocess data
    2. Engineer features
    3. Train ensemble model (RF + XGB + GB)
    4. Evaluate on test set
    5. Save artifacts
    """
    print("=" * 80)
    print("🏥 HOSPITAL PATIENT FORECASTING - TRAINING PIPELINE")
    print("=" * 80)

    # ── Step 1: Load and preprocess data ────────────────────────────────────
    print("\n📊 Loading data...")
    if not os.path.exists(data_path):
        print(f"❌ Data file not found: {data_path}")
        return {"status": "error", "message": f"Data file not found: {data_path}"}

    df = load_data(data_path)
    print(f"✓ Loaded {len(df):,} hourly records from {df['HOSP_ID'].nunique()} hospitals")

    # ── Step 2: Build daily features ────────────────────────────────────────
    print("\n🔧 Building daily features and engineering features...")
    daily_features, hosp_map = build_daily_features(df)
    print(f"✓ Built {len(daily_features):,} daily records")
    print(f"✓ Hospitals in dataset: {list(hosp_map.keys())}")

    # ── Step 3: Prepare features and target ─────────────────────────────────
    print("\n🎯 Preparing features and target variable...")
    feature_cols = get_feature_columns()

    # Remove rows with NaN in lag features
    daily_features = daily_features.dropna(subset=feature_cols)
    print(f"✓ After removing NaN rows: {len(daily_features):,} samples")

    X = daily_features[feature_cols].copy()
    y = daily_features["patients"].copy()

    print(f"  - Features shape: {X.shape}")
    print(f"  - Target shape: {y.shape}")
    print(f"  - Feature columns: {len(feature_cols)}")

    # ── Step 4: Split data (train / val / test) ────────────────────────────
    print("\n✂️  Splitting data (train 70% / val 10% / test 20%)...")
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    val_split_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_split_ratio, random_state=42
    )

    print(f"  - Train: {len(X_train):,} samples")
    print(f"  - Val:   {len(X_val):,} samples")
    print(f"  - Test:  {len(X_test):,} samples")

    # ── Step 5: Scale features ─────────────────────────────────────────────
    print("\n📈 Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    print(f"✓ Scaler fitted on training data")

    # ── Step 6: Train ensemble models ──────────────────────────────────────
    print("\n🤖 Training ensemble models...")

    # Random Forest
    print("  [1/3] Training Random Forest...")
    rf_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    rf_model.fit(X_train_scaled, y_train)
    rf_pred_val = rf_model.predict(X_val_scaled)
    rf_mae = mean_absolute_error(y_val, rf_pred_val)
    print(f"     Random Forest Val MAE: {rf_mae:.2f} patients")

    # XGBoost
    print("  [2/3] Training XGBoost...")
    xgb_model = XGBRegressor(
        n_estimators=100,
        max_depth=7,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
        n_jobs=-1
    )
    xgb_model.fit(X_train_scaled, y_train, eval_set=[(X_val_scaled, y_val)], verbose=False)
    xgb_pred_val = xgb_model.predict(X_val_scaled)
    xgb_mae = mean_absolute_error(y_val, xgb_pred_val)
    print(f"     XGBoost Val MAE: {xgb_mae:.2f} patients")

    # Gradient Boosting
    print("  [3/3] Training Gradient Boosting...")
    gb_model = GradientBoostingRegressor(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        random_state=42,
        verbose=0
    )
    gb_model.fit(X_train_scaled, y_train)
    gb_pred_val = gb_model.predict(X_val_scaled)
    gb_mae = mean_absolute_error(y_val, gb_pred_val)
    print(f"     Gradient Boosting Val MAE: {gb_mae:.2f} patients")

    # ── Step 7: Ensemble (averaging) ───────────────────────────────────────
    print("\n🎲 Creating ensemble (average of RF + XGB + GB)...")
    ensemble_pred_val = (rf_pred_val + xgb_pred_val + gb_pred_val) / 3
    ensemble_mae_val = mean_absolute_error(y_val, ensemble_pred_val)
    print(f"  Ensemble Val MAE: {ensemble_mae_val:.2f} patients")

    # ── Step 8: Evaluate on test set ────────────────────────────────────────
    print("\n📋 Evaluating on TEST SET...")
    rf_pred_test = rf_model.predict(X_test_scaled)
    xgb_pred_test = xgb_model.predict(X_test_scaled)
    gb_pred_test = gb_model.predict(X_test_scaled)
    ensemble_pred_test = (rf_pred_test + xgb_pred_test + gb_pred_test) / 3

    ensemble_mae_test = mean_absolute_error(y_test, ensemble_pred_test)
    ensemble_rmse_test = np.sqrt(mean_squared_error(y_test, ensemble_pred_test))
    ensemble_r2_test = r2_score(y_test, ensemble_pred_test)

    print(f"\n  ╔════════════════════════════════════╗")
    print(f"  ║  ENSEMBLE MODEL - TEST METRICS     ║")
    print(f"  ╠════════════════════════════════════╣")
    print(f"  ║  MAE (Mean Absolute Error):  {ensemble_mae_test:8.2f} patients ║")
    print(f"  ║  RMSE:                       {ensemble_rmse_test:8.2f} patients ║")
    print(f"  ║  R² Score:                   {ensemble_r2_test:8.4f}         ║")
    print(f"  ╚════════════════════════════════════╝")

    # ── Step 9: Save artifacts ─────────────────────────────────────────────
    print("\n💾 Saving model artifacts...")

    # Wrap models in a dict for easier management
    ensemble_models = {
        "rf_model": rf_model,
        "xgb_model": xgb_model,
        "gb_model": gb_model,
        "scaler": scaler,
        "hosp_map": hosp_map,
        "feature_cols": feature_cols,
        "metrics": {
            "mae": ensemble_mae_test,
            "rmse": ensemble_rmse_test,
            "r2": ensemble_r2_test,
            "train_samples": len(X_train),
            "test_samples": len(X_test),
        }
    }

    joblib.dump(ensemble_models, ENSEMBLE_MODEL_PATH)
    print(f"  ✓ Saved ensemble model to: {ENSEMBLE_MODEL_PATH}")

    # Save individual artifacts for reference
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(hosp_map, HOSP_MAP_PATH)
    joblib.dump(feature_cols, FEATURE_COLS_PATH)
    joblib.dump(ensemble_models["metrics"], TRAIN_STATS_PATH)

    print(f"  ✓ Saved scaler to: {SCALER_PATH}")
    print(f"  ✓ Saved hospital mapping to: {HOSP_MAP_PATH}")
    print(f"  ✓ Saved feature columns to: {FEATURE_COLS_PATH}")
    print(f"  ✓ Saved training stats to: {TRAIN_STATS_PATH}")

    print("\n" + "=" * 80)
    print("✅ TRAINING COMPLETE!")
    print("=" * 80)

    return {
        "status": "success",
        "metrics": ensemble_models["metrics"],
        "model_path": ENSEMBLE_MODEL_PATH,
        "num_features": len(feature_cols),
        "hospitals": list(hosp_map.keys()),
    }


if __name__ == "__main__":
    result = train_model()
    print(f"\n📌 Training Result: {result}")
