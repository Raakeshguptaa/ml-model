"""
tests/test_model.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
import pytest
from utils.preprocessing import (
    load_data, build_daily_features, get_feature_columns, estimate_resources
)


def test_load_data():
    df = load_data("data/sample_data.csv")
    assert "patients" in df.columns
    assert "date" in df.columns
    assert len(df) > 0


def test_build_daily_features():
    df = load_data("data/sample_data.csv")
    daily, hosp_map = build_daily_features(df)
    assert "patients" in daily.columns
    assert "dayofweek" in daily.columns
    assert "patients_lag1" in daily.columns
    assert len(hosp_map) > 0


def test_feature_columns_present():
    df = load_data("data/sample_data.csv")
    daily, _ = build_daily_features(df)
    feat_cols = get_feature_columns()
    missing = [c for c in feat_cols if c not in daily.columns]
    assert missing == [], f"Missing feature columns: {missing}"


def test_estimate_resources():
    res = estimate_resources(200)
    assert res["doctors"] == 10
    assert res["masks"] == 240
    assert res["icu_ventilators"] == 6
    assert res["oxygen_cylinders"] == 20


def test_estimate_resources_zero():
    res = estimate_resources(0)
    for v in res.values():
        assert v == 0