"""
api/main.py
-----------
FastAPI application exposing hospital patient forecasting endpoints.

Run with:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

import os
import sys
import io
import json
import threading
from datetime import datetime
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.predict import forecast_7days, list_hospitals, model_info, reload_artifacts, load_artifacts
from models.train import train_model
from utils.preprocessing import estimate_resources, RESOURCE_RATIOS

# ── App setup ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="🏥 Hospital Patient Forecast API",
    description=(
        "Predict patient arrivals for the next 7 days and get "
        "resource/inventory recommendations (doctors, O2 cylinders, masks, "
        "ICU ventilators, paracetamol, PPE kits)."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Pydantic schemas ─────────────────────────────────────────────────────────

class EnvironmentDay(BaseModel):
    humidity:    float = Field(default=65.0,  ge=0, le=100,   description="Relative humidity (%)")
    temperature: float = Field(default=28.0,  ge=-10, le=60,  description="Temperature (°C)")
    aqi:         float = Field(default=150.0, ge=0,            description="Air Quality Index")
    rainfall:    float = Field(default=0.0,   ge=0,            description="Rainfall (mm)")
    holiday:     int   = Field(default=0,     ge=0, le=1,      description="Public holiday flag")

class ForecastRequest(BaseModel):
    hosp_id: str = Field(description="Hospital ID")

class ResourceRequest(BaseModel):
    daily_patients: float = Field(description="Expected number of daily patients")

class TrainRequest(BaseModel):
    data_path:  str = Field(default="data/sample_data.csv", description="Path to CSV training data")
    output_dir: str = Field(default="models/saved",         description="Directory to save artefacts")


# ── Training state ────────────────────────────────────────────────────────────
_training_status = {"status": "idle", "started_at": None, "finished_at": None, "error": None}
_lock = threading.Lock()


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    return {
        "service": "Hospital Patient Forecast API",
        "version": "1.0.0",
        "status":  "running",
        "docs":    "/docs",
    }


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


# ── Forecast endpoint ────────────────────────────────────────────────────────

@app.post("/forecast", tags=["Forecast"], summary="7-Day Patient Forecast")
def forecast(req: ForecastRequest):
    """
    Generate a 7-day daily patient count forecast for a hospital.

    Returns daily predictions with:
    - Predicted patient count
    - Resource requirements per day (doctors, O2, masks, ICU vents, paracetamol, PPE)
    - 7-day totals for bulk procurement planning
    """
    try:
        result = forecast_7days(hosp_id=req.hosp_id)
        return JSONResponse(content=result)

    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Model artefacts not found. Please train the model first via POST /train."
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecast error: {str(e)}")


# ── Quick forecast (GET) ─────────────────────────────────────────────────────

@app.get("/forecast/{hosp_id}", tags=["Forecast"], summary="Quick 7-Day Forecast (GET)")
def forecast_get(hosp_id: str):
    """GET shortcut — generates 7-day forecast from latest data."""
    try:
        result = forecast_7days(hosp_id=hosp_id)
        return JSONResponse(content=result)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model artefacts not found. Train first.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Resource calculator ──────────────────────────────────────────────────────

@app.post("/resources/calculate", tags=["Resources"], summary="Calculate Resources for N Patients")
def calculate_resources(req: ResourceRequest):
    """
    Given an expected daily patient count, return the recommended
    resource quantities for each inventory item.
    """
    resources = estimate_resources(req.daily_patients)
    return {
        "daily_patients":    req.daily_patients,
        "resources":         resources,
        "ratios_used":       RESOURCE_RATIOS,
    }


@app.get("/resources/ratios", tags=["Resources"], summary="Get Resource Ratio Config")
def get_resource_ratios():
    """Return the current resource-per-patient ratios used for estimation."""
    return RESOURCE_RATIOS


# ── Hospitals list ────────────────────────────────────────────────────────────

@app.get("/hospitals", tags=["Info"], summary="List Known Hospitals")
def get_hospitals():
    """Return all hospital IDs available in the trained model."""
    try:
        hospitals = list_hospitals()
        return {"hospitals": hospitals, "count": len(hospitals)}
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model artefacts not found. Train first.")


# ── Model info ────────────────────────────────────────────────────────────────

@app.get("/model/info", tags=["Info"], summary="Model Metadata & Metrics")
def get_model_info():
    """Return training metadata and evaluation metrics."""
    try:
        info = model_info()
        return info
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model artefacts not found. Train first.")


# ── Training endpoints ────────────────────────────────────────────────────────

@app.post("/train", tags=["Training"], summary="Trigger Model Retraining")
def trigger_training(req: TrainRequest, background_tasks: BackgroundTasks):
    """
    Kick off model retraining in the background.
    Poll GET /train/status to check progress.
    """
    with _lock:
        if _training_status["status"] == "running":
            return JSONResponse(
                status_code=409,
                content={"detail": "Training already in progress."}
            )
        _training_status.update({
            "status": "running",
            "started_at": datetime.utcnow().isoformat(),
            "finished_at": None,
            "error": None,
        })

    def _train_job():
        try:
            train_model(req.data_path)
            load_artifacts()
            with _lock:
                _training_status.update({
                    "status": "completed",
                    "finished_at": datetime.utcnow().isoformat(),
                })
        except Exception as exc:
            with _lock:
                _training_status.update({
                    "status": "failed",
                    "error": str(exc),
                    "finished_at": datetime.utcnow().isoformat(),
                })

    background_tasks.add_task(_train_job)
    return {"message": "Training started", "status": "running"}


@app.get("/train/status", tags=["Training"], summary="Training Job Status")
def training_status():
    """Check the status of the last training run."""
    return _training_status


# ── Upload & train from file ──────────────────────────────────────────────────

@app.post("/train/upload", tags=["Training"], summary="Upload CSV & Retrain")
async def upload_and_train(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="CSV data file"),
):
    """Upload a CSV data file and start retraining immediately."""
    save_path = os.path.join("data", f"uploaded_{file.filename}")
    os.makedirs("data", exist_ok=True)

    contents = await file.read()
    with open(save_path, "wb") as f:
        f.write(contents)

    # Trigger training
    with _lock:
        _training_status.update({
            "status": "running",
            "started_at": datetime.utcnow().isoformat(),
            "finished_at": None,
            "error": None,
        })

    def _train_job():
        try:
            train_model(save_path)
            load_artifacts()
            with _lock:
                _training_status.update({
                    "status": "completed",
                    "finished_at": datetime.utcnow().isoformat(),
                })
        except Exception as exc:
            with _lock:
                _training_status.update({
                    "status": "failed",
                    "error": str(exc),
                    "finished_at": datetime.utcnow().isoformat(),
                })

    background_tasks.add_task(_train_job)
    return {
        "message": f"File '{file.filename}' uploaded and training started.",
        "saved_to": save_path,
    }