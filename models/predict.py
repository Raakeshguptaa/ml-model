"""
models/predict.py
-----------------
Load trained ensemble model and generate 7-day forecasts.
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.preprocessing import load_data, build_daily_features, estimate_resources

# Model artifact paths
MODEL_DIR = "models/saved"
ENSEMBLE_MODEL_PATH = os.path.join(MODEL_DIR, "ensemble_model.pkl")

# Global variables for loaded models
ensemble_models = None
hosp_map = None
feature_cols = None
scaler = None

def load_artifacts():
    """Load trained ensemble model and artifacts."""
    global ensemble_models, hosp_map, feature_cols, scaler
    
    if not os.path.exists(ENSEMBLE_MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {ENSEMBLE_MODEL_PATH}. "
            f"Please run training first: python -m models.train"
        )
    
    ensemble_models = joblib.load(ENSEMBLE_MODEL_PATH)
    hosp_map = ensemble_models["hosp_map"]
    feature_cols = ensemble_models["feature_cols"]
    scaler = ensemble_models["scaler"]
    
    return True

def is_model_loaded() -> bool:
    """Check if model is loaded."""
    return ensemble_models is not None

def list_hospitals() -> List[str]:
    """Return list of hospitals in the model."""
    if not is_model_loaded():
        try:
            load_artifacts()
        except FileNotFoundError:
            return []
    
    if hosp_map is None:
        return []
    return list(hosp_map.keys())

def model_info() -> Dict:
    """Return information about the loaded model."""
    if not is_model_loaded():
        try:
            load_artifacts()
        except FileNotFoundError:
            return {"status": "not_loaded", "message": "Model artifacts not found"}
    
    if ensemble_models is None or feature_cols is None:
        return {"status": "not_loaded"}
    
    metrics = ensemble_models.get("metrics", {})
    return {
        "model": "Ensemble (RandomForest + XGBoost + GradientBoosting)",
        "status": "loaded",
        "num_features": len(feature_cols) if feature_cols else 0,
        "hospitals": list(hosp_map.keys()) if hosp_map else [],
        "metrics": {
            "mae": f"{metrics.get('mae', 'N/A'):.2f}" if isinstance(metrics.get('mae'), (int, float)) else "N/A",
            "rmse": f"{metrics.get('rmse', 'N/A'):.2f}" if isinstance(metrics.get('rmse'), (int, float)) else "N/A",
            "r2": f"{metrics.get('r2', 'N/A'):.4f}" if isinstance(metrics.get('r2'), (int, float)) else "N/A",
        }
    }

def reload_artifacts():
    """Reload all model artifacts from disk."""
    global ensemble_models, hosp_map, feature_cols, scaler
    ensemble_models = None
    hosp_map = None
    feature_cols = None
    scaler = None
    
    load_artifacts()
    return {"status": "reloaded"}


def forecast_7days(hosp_id: str, data_path: str = "data/full_data.csv") -> List[Dict]:
    """
    Generate 7-day patient arrival forecast for a hospital.
    
    Args:
        hosp_id: Hospital ID (e.g., "MEDANTA01")
        data_path: Path to the CSV data file
    
    Returns:
        List of 7 forecasts with predictions and resource requirements
    """
    if not is_model_loaded():
        load_artifacts()
    
    if hosp_map is None:
        raise RuntimeError("Model not properly loaded")
    
    if hosp_id not in hosp_map:
        raise ValueError(f"Hospital {hosp_id} not found. Available: {list(hosp_map.keys())}")
    
    # Load and process data
    df = load_data(data_path)
    df = df[df["HOSP_ID"] == hosp_id].copy()
    
    if len(df) == 0:
        raise ValueError(f"No data found for hospital {hosp_id}")
    
    daily_features, _ = build_daily_features(df)
    daily_features = daily_features.sort_values("date").reset_index(drop=True)
    
    # Determine forecast start date (day after last known data)
    last_date = daily_features["date"].max()
    forecast_start = last_date + timedelta(days=1)
    
    # Get last row to use for feature generation (with lag info)
    last_row = daily_features.iloc[-1].copy()
    
    if ensemble_models is None or feature_cols is None or scaler is None:
        raise RuntimeError("Model components not properly loaded")
    
    # Generate 7-day forecast
    forecasts = []
    current_date = forecast_start
    
    for day_offset in range(7):
        forecast_date = current_date + timedelta(days=day_offset)
        
        # Create feature vector for this day
        # For simplicity, we use the last known values and generate cyclical features
        feat_row = {}
        
        # Cyclical and calendar features
        feat_row["dayofweek"] = forecast_date.dayofweek
        feat_row["is_weekend"] = 1 if forecast_date.dayofweek >= 5 else 0
        feat_row["month"] = forecast_date.month
        feat_row["quarter"] = (forecast_date.month - 1) // 3 + 1
        feat_row["dayofyear"] = forecast_date.timetuple().tm_yday
        feat_row["weekofyear"] = forecast_date.isocalendar()[1]
        feat_row["year"] = forecast_date.year
        
        # Cyclical encoding
        feat_row["dow_sin"] = np.sin(2 * np.pi * feat_row["dayofweek"] / 7)
        feat_row["dow_cos"] = np.cos(2 * np.pi * feat_row["dayofweek"] / 7)
        feat_row["month_sin"] = np.sin(2 * np.pi * feat_row["month"] / 12)
        feat_row["month_cos"] = np.cos(2 * np.pi * feat_row["month"] / 12)
        feat_row["hour_sin"] = np.sin(2 * np.pi * feat_row["dayofyear"] / 365)
        feat_row["hour_cos"] = np.cos(2 * np.pi * feat_row["dayofyear"] / 365)
        
        # Environmental features (use recent averages)
        feat_row["humidity"] = last_row.get("humidity", 50)
        feat_row["temperature"] = last_row.get("temperature", 25)
        feat_row["aqi"] = last_row.get("aqi", 100)
        feat_row["rainfall"] = 0
        feat_row["holiday"] = 0
        feat_row["revisit"] = last_row.get("revisit", 0)
        feat_row["lagged"] = last_row.get("lagged", 0)
        
        # Environmental interactions
        feat_row["heat_humidity"] = feat_row["temperature"] * feat_row["humidity"] / 100
        feat_row["aqi_rainfall"] = feat_row["aqi"] * (1 + feat_row["rainfall"])
        feat_row["hot_dry"] = 1 if (feat_row["temperature"] > 35 and feat_row["humidity"] < 40) else 0
        
        # Lag features (use rolling average from recent days)
        window = min(7, len(daily_features))
        recent_patients = daily_features.tail(window)["patients"].values
        
        feat_row["patients_lag1"] = recent_patients[-1] if len(recent_patients) >= 1 else 0
        feat_row["patients_lag3"] = recent_patients[-3] if len(recent_patients) >= 3 else np.mean(recent_patients)
        feat_row["patients_lag7"] = recent_patients[-7] if len(recent_patients) >= 7 else np.mean(recent_patients)
        feat_row["patients_lag14"] = np.mean(recent_patients)
        
        # Rolling stats
        feat_row["patients_roll_mean7"] = np.mean(recent_patients)
        feat_row["patients_roll_std7"] = np.std(recent_patients)
        feat_row["patients_roll_max7"] = np.max(recent_patients)
        feat_row["patients_roll_mean14"] = np.mean(recent_patients)
        feat_row["patients_roll_std14"] = np.std(recent_patients)
        feat_row["patients_roll_max14"] = np.max(recent_patients)
        
        # Hospital encoding
        feat_row["hosp_enc"] = hosp_map[hosp_id]
        
        # Speciality features (proportions from recent data)
        for spec_col in ["Cardiology", "Dermatology", "ENT", "General Medicine", 
                        "Neurology", "Orthopedics", "Pediatrics"]:
            feat_row[spec_col] = last_row.get(spec_col, 0)
        
        # Build feature vector in correct order
        X_pred = np.array([feat_row[col] for col in feature_cols]).reshape(1, -1)
        X_pred_scaled = scaler.transform(X_pred)
        
        # Ensemble prediction
        pred_rf = ensemble_models["rf_model"].predict(X_pred_scaled)[0]
        pred_xgb = ensemble_models["xgb_model"].predict(X_pred_scaled)[0]
        pred_gb = ensemble_models["gb_model"].predict(X_pred_scaled)[0]
        
        predicted_patients = max(0, (pred_rf + pred_xgb + pred_gb) / 3)
        
        # Estimate resources
        resources = estimate_resources(predicted_patients)
        
        forecasts.append({
            "date": forecast_date.strftime("%Y-%m-%d"),
            "day_of_week": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][feat_row["dayofweek"]],
            "predicted_patients": round(predicted_patients, 1),
            "resources": resources
        })
    
    return forecasts