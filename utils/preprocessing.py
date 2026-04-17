"""
utils/preprocessing.py
-----------------------
Data loading, cleaning, and feature engineering for hospital patient forecasting.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")


# ── Resource ratios per patient (configurable) ──────────────────────────────
RESOURCE_RATIOS = {
    "doctors_per_patient":      0.05,   # 1 doctor per 20 patients
    "oxygen_cylinders":         0.10,   # 10 % of patients need O2
    "masks":                    1.20,   # 1.2 masks per patient
    "icu_ventilators":          0.03,   # 3 % of patients need ICU/vent
    "paracetamol_strips":       0.80,   # 0.8 strips per patient
    "ppe_kits":                 0.15,   # 15 % of staff interactions need PPE
}

SPECIALITY_COLUMNS = [
    "Cardiology", "Dermatology", "ENT",
    "General Medicine", "Neurology", "Orthopedics", "Pediatrics"
]


# ── Loading ──────────────────────────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    """Load raw CSV and return a clean DataFrame."""
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip()
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)
    df = df.sort_values(["HOSP_ID", "date", "hour"]).reset_index(drop=True)
    return df


# ── Feature engineering ──────────────────────────────────────────────────────

def build_daily_features(df: pd.DataFrame) -> tuple:
    """
    Aggregate hourly rows to daily level per hospital and engineer
    all features needed for the 7-day forecasting model.
    Returns: (daily_features_df, hospital_mapping_dict)
    """
    # Daily aggregation
    agg = (
        df.groupby(["HOSP_ID", "date"])
        .agg(
            patients      = ("patients",    "sum"),
            visits        = ("visits",      "sum"),
            humidity      = ("humidity",    "mean"),
            temperature   = ("temperature", "mean"),
            aqi           = ("aqi",         "mean"),
            rainfall      = ("rainfall",    "sum"),
            holiday       = ("holiday",     "max"),
            revisit       = ("revisit",     "sum"),
            lagged        = ("lagged",      "sum"),
        )
        .reset_index()
    )

    # Speciality mix – proportion of visits per speciality per day
    spec_daily = (
        df.groupby(["HOSP_ID", "date", "speciality"])["visits"]
        .sum()
        .unstack(fill_value=0)
        .reset_index()
    )
    for col in SPECIALITY_COLUMNS:
        if col not in spec_daily.columns:
            spec_daily[col] = 0
    spec_daily = spec_daily[["HOSP_ID", "date"] + SPECIALITY_COLUMNS]

    agg = agg.merge(spec_daily, on=["HOSP_ID", "date"], how="left")

    # Calendar features
    agg["dayofweek"]    = agg["date"].dt.dayofweek        # 0=Mon … 6=Sun
    agg["is_weekend"]   = (agg["dayofweek"] >= 5).astype(int)
    agg["month"]        = agg["date"].dt.month
    agg["quarter"]      = agg["date"].dt.quarter
    agg["dayofyear"]    = agg["date"].dt.dayofyear
    agg["weekofyear"]   = agg["date"].dt.isocalendar().week.astype(int)
    agg["year"]         = agg["date"].dt.year

    # Cyclical encoding (sin/cos) for periodic features
    agg["dow_sin"]      = np.sin(2 * np.pi * agg["dayofweek"] / 7)
    agg["dow_cos"]      = np.cos(2 * np.pi * agg["dayofweek"] / 7)
    agg["month_sin"]    = np.sin(2 * np.pi * agg["month"] / 12)
    agg["month_cos"]    = np.cos(2 * np.pi * agg["month"] / 12)
    agg["hour_sin"]     = np.sin(2 * np.pi * agg["dayofyear"] / 365)
    agg["hour_cos"]     = np.cos(2 * np.pi * agg["dayofyear"] / 365)

    # Lag features (per hospital) – previous 1, 7, 14 days
    agg = agg.sort_values(["HOSP_ID", "date"])
    for lag in [1, 3, 7, 14]:
        agg[f"patients_lag{lag}"] = (
            agg.groupby("HOSP_ID")["patients"]
            .shift(lag)
        )

    # Rolling stats (7-day and 14-day window)
    for window in [7, 14]:
        agg[f"patients_roll_mean{window}"] = (
            agg.groupby("HOSP_ID")["patients"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        )
        agg[f"patients_roll_std{window}"] = (
            agg.groupby("HOSP_ID")["patients"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).std())
        )
        agg[f"patients_roll_max{window}"] = (
            agg.groupby("HOSP_ID")["patients"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).max())
        )

    # Environmental interaction features
    agg["heat_humidity"]  = agg["temperature"] * agg["humidity"] / 100
    agg["aqi_rainfall"]   = agg["aqi"] * (1 + agg["rainfall"])
    agg["hot_dry"]        = ((agg["temperature"] > 35) & (agg["humidity"] < 40)).astype(int)

    # Hospital ID encoding (label)
    hosp_map = {h: i for i, h in enumerate(sorted(agg["HOSP_ID"].unique()))}
    agg["hosp_enc"] = agg["HOSP_ID"].map(hosp_map)

    return agg, hosp_map


def get_feature_columns() -> list:
    """Return the ordered list of feature columns used by the model."""
    base = [
        "humidity", "temperature", "aqi", "rainfall",
        "holiday", "revisit", "lagged",
        "dayofweek", "is_weekend", "month", "quarter",
        "dayofyear", "weekofyear",
        "dow_sin", "dow_cos", "month_sin", "month_cos",
        "hour_sin", "hour_cos",
        "patients_lag1", "patients_lag3", "patients_lag7", "patients_lag14",
        "patients_roll_mean7", "patients_roll_std7", "patients_roll_max7",
        "patients_roll_mean14", "patients_roll_std14", "patients_roll_max14",
        "heat_humidity", "aqi_rainfall", "hot_dry",
        "hosp_enc",
    ] + SPECIALITY_COLUMNS
    return base


# ── Resource estimation ──────────────────────────────────────────────────────

def estimate_resources(daily_patients: float) -> dict:
    """Return resource requirements for a given daily patient count."""
    p = max(0, daily_patients)
    return {
        "doctors":           round(p * RESOURCE_RATIOS["doctors_per_patient"]),
        "oxygen_cylinders":  round(p * RESOURCE_RATIOS["oxygen_cylinders"]),
        "masks":             round(p * RESOURCE_RATIOS["masks"]),
        "icu_ventilators":   round(p * RESOURCE_RATIOS["icu_ventilators"]),
        "paracetamol_strips":round(p * RESOURCE_RATIOS["paracetamol_strips"]),
        "ppe_kits":          round(p * RESOURCE_RATIOS["ppe_kits"]),
    }