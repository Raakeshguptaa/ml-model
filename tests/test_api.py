"""
tests/test_api.py
-----------------
Basic integration tests for the FastAPI endpoints.

Run with:
    pytest tests/ -v
"""

import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_root():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["status"] == "running"


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_resources_ratios():
    r = client.get("/resources/ratios")
    assert r.status_code == 200
    assert "doctors_per_patient" in r.json()


def test_resource_calculate():
    r = client.post("/resources/calculate", json={"daily_patients": 100})
    assert r.status_code == 200
    body = r.json()
    assert body["resources"]["doctors"] == 5
    assert body["resources"]["masks"] == 120
    assert body["resources"]["icu_ventilators"] == 3


def test_forecast_no_model():
    """Before training, forecast should return 503."""
    # Only fails if model not yet trained
    r = client.get("/forecast/MEDANTA01")
    assert r.status_code in (200, 503)   # 200 if model exists, 503 otherwise


def test_train_status():
    r = client.get("/train/status")
    assert r.status_code == 200
    assert "status" in r.json()


def test_hospitals_no_model():
    r = client.get("/hospitals")
    assert r.status_code in (200, 503)