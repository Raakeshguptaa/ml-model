# 🏥 Hospital Patient Forecast System

Predict daily patient arrivals for the **next 7 days** per hospital and automatically generate **resource/inventory recommendations** using ensemble machine learning.

**Key Use Case**: Hospital resource planning — manage doctors, oxygen cylinders, masks, ICU ventilators, paracetamol, and PPE kits based on predicted patient volumes.

---

## 📋 Features

| Feature | Details |
|---------|---------|
| **Forecast horizon** | 7 days ahead (daily granularity) |
| **ML models** | RandomForest · XGBoost · GradientBoosting (Ensemble) |
| **Resource estimation** | Doctors · O₂ Cylinders · Masks · ICU Ventilators · Paracetamol · PPE Kits |
| **API** | FastAPI with interactive Swagger UI (/docs) |
| **Deployment** | Docker / docker-compose included |
| **Features** | Lag features · Rolling statistics · Cyclical encoding · Environmental factors |

---

## 🗂️ Project Structure

```
hospital_forecast/
├── data/
│   ├── full_data.csv                    # Training data (438K rows)
│   └── sample_data.csv                  # Quick test data
├── models/
│   ├── __init__.py
│   ├── train.py                         # Training pipeline
│   ├── predict.py                       # Inference & forecasting
│   └── saved/                           # Model artifacts (auto-created)
│       ├── ensemble_model.pkl           # Trained ensemble
│       ├── scaler.pkl                   # Feature scaler
│       ├── hospital_mapping.pkl         # Hospital ID encoding
│       ├── feature_columns.pkl          # Feature order
│       └── train_stats.pkl              # Training metrics
├── api/
│   ├── __init__.py
│   └── main.py                          # FastAPI application (all endpoints)
├── utils/
│   ├── __init__.py
│   └── preprocessing.py                 # Feature engineering & resource ratios
├── scripts/
│   └── generate_data.py                 # Synthetic data generator
├── tests/
│   ├── test_api.py                      # API integration tests
│   └── test_model.py                    # Model pipeline tests
├── run_training.py                      # Standalone training script
├── run_api.py                           # Standalone API server script
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Data

Use your hospital data in CSV format with columns:
```
HOSP_ID, date, hour, patients, visits, speciality, humidity, temperature, aqi, rainfall, holiday, revisit, lagged
```

Place the file at `data/full_data.csv`.

### 3. Train the Model

```bash
# Option A: Using standalone script
python run_training.py --data_path data/full_data.csv

# Option B: Using Python directly
from models.train import train_model
result = train_model(data_path="data/full_data.csv")
print(result)
```

### 4. Start the API

```bash
# Option A: Using standalone script
python run_api.py --host 0.0.0.0 --port 8000

# Option B: Using uvicorn directly
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

API will be available at: **http://localhost:8000/docs**

---

## 📡 API Endpoints

### 1. **Forecast Endpoints**

#### POST /forecast
Generate 7-day forecast for a hospital.

```bash
curl -X POST "http://localhost:8000/forecast" \
  -H "Content-Type: application/json" \
  -d '{"hosp_id": "MEDANTA01", "start_date": "2025-04-18"}'
```

Response:
```json
[
  {
    "date": "2025-04-18",
    "day_of_week": "Friday",
    "predicted_patients": 125.5,
    "resources": {
      "doctors": 6,
      "oxygen_cylinders": 13,
      "masks": 151,
      "icu_ventilators": 4,
      "paracetamol_strips": 100,
      "ppe_kits": 19
    }
  },
  ...
]
```

#### GET /forecast/{hosp_id}
Quick forecast (no start date override).

```bash
curl "http://localhost:8000/forecast/MEDANTA01"
```

---

### 2. **Resource Calculation**

#### POST /resources/calculate
Calculate resources for a given patient count.

```bash
curl -X POST "http://localhost:8000/resources/calculate" \
  -H "Content-Type: application/json" \
  -d '{"daily_patients": 150}'
```

Response:
```json
{
  "daily_patients": 150,
  "resources": {
    "doctors": 7,
    "oxygen_cylinders": 15,
    "masks": 180,
    "icu_ventilators": 4,
    "paracetamol_strips": 120,
    "ppe_kits": 22
  },
  "ratios_used": {
    "doctors_per_patient": 0.05,
    "oxygen_cylinders": 0.1,
    ...
  }
}
```

#### GET /resources/ratios
Get current resource-per-patient ratios.

---

### 3. **Model Information**

#### GET /model/info
Get model metadata and evaluation metrics.

```bash
curl "http://localhost:8000/model/info"
```

#### GET /hospitals
List all hospitals in the trained model.

```bash
curl "http://localhost:8000/hospitals"
```

---

### 4. **Training Endpoints**

#### POST /train
Trigger model retraining (background task).

```bash
curl -X POST "http://localhost:8000/train" \
  -H "Content-Type: application/json" \
  -d '{"data_path": "data/full_data.csv"}'
```

#### GET /train/status
Check training status.

```bash
curl "http://localhost:8000/train/status"
```

#### POST /train/upload
Upload CSV file and start retraining.

```bash
curl -X POST "http://localhost:8000/train/upload" \
  -F "file=@data/full_data.csv"
```

---

### 5. **Health Checks**

#### GET /health
Server health check.

```bash
curl "http://localhost:8000/health"
```

---

## 🤖 Machine Learning Details

### Ensemble Architecture
- **RandomForest**: 100 trees, max_depth=15
- **XGBoost**: 100 estimators, max_depth=7
- **GradientBoosting**: 100 estimators, max_depth=5
- **Final Prediction**: Average of all three models

### Features (40+ total)

| Category | Features |
|----------|----------|
| **Temporal** | day_of_week, is_weekend, month, quarter, dayofyear, weekofyear |
| **Cyclical** | dow_sin, dow_cos, month_sin, month_cos, hour_sin, hour_cos |
| **Environmental** | humidity, temperature, aqi, rainfall, holiday |
| **Lag features** | patients_lag1, patients_lag3, patients_lag7, patients_lag14 |
| **Rolling stats** | patients_roll_mean7/14, patients_roll_std7/14, patients_roll_max7/14 |
| **Interactions** | heat_humidity, aqi_rainfall, hot_dry |
| **Speciality mix** | Cardiology, Dermatology, ENT, General Medicine, Neurology, Orthopedics, Pediatrics |
| **Hospital ID** | hosp_enc (encoded hospital identifier) |

### Resource Estimation Ratios

```python
{
    "doctors_per_patient": 0.05,        # 1 doctor per 20 patients
    "oxygen_cylinders": 0.10,           # 10% of patients need O2
    "masks": 1.20,                      # 1.2 masks per patient
    "icu_ventilators": 0.03,            # 3% need ICU/ventilator
    "paracetamol_strips": 0.80,         # 0.8 strips per patient
    "ppe_kits": 0.15,                   # 15% PPE interactions
}
```

These ratios are adjustable in [utils/preprocessing.py](utils/preprocessing.py).

---

## 🧪 Testing

### Run All Tests
```bash
pytest tests/ -v
```

### Run Specific Test
```bash
pytest tests/test_api.py::test_health -v
pytest tests/test_model.py::test_estimate_resources -v
```

---

## 🐳 Docker Deployment

### Build Image
```bash
docker build -t hospital-forecast:latest .
```

### Run Container
```bash
docker run -p 8000:8000 -v $(pwd)/data:/app/data hospital-forecast:latest
```

### Using Docker Compose
```bash
docker-compose up --build
```

API will be available at: **http://localhost:8000**

---

## 📊 Data Format

### Input CSV
```csv
HOSP_ID,date,hour,patients,visits,speciality,humidity,temperature,aqi,rainfall,holiday,revisit,lagged
MEDANTA01,01-01-2021,0,30,33,General Medicine,88.34,29.83,353,12.31,0,0,33
MEDANTA01,01-01-2021,1,32,38,Orthopedics,30.4,14.02,210,0.1,0,0,31
...
```

**Columns**:
- `HOSP_ID`: Hospital identifier
- `date`: Date (DD-MM-YYYY)
- `hour`: Hour of day (0-23)
- `patients`: Number of patients
- `visits`: Number of visits
- `speciality`: Medical speciality
- `humidity`: Relative humidity (%)
- `temperature`: Temperature (°C)
- `aqi`: Air Quality Index
- `rainfall`: Rainfall (mm)
- `holiday`: Public holiday flag (0/1)
- `revisit`: Revisit flag (0/1)
- `lagged`: Lagged value

---

## 📈 Example Workflow

```python
# 1. Train model
from models.train import train_model
result = train_model("data/full_data.csv")
print(f"MAE: {result['metrics']['mae']:.2f}")

# 2. Make forecast
from models.predict import forecast_7days
forecast = forecast_7days(hosp_id="MEDANTA01")

for day in forecast:
    print(f"{day['date']} ({day['day_of_week']}): "
          f"{day['predicted_patients']} patients, "
          f"{day['resources']['doctors']} doctors needed")

# 3. Get resource totals
total_patients = sum(d['predicted_patients'] for d in forecast)
total_doctors = sum(d['resources']['doctors'] for d in forecast)
print(f"7-day total: {total_patients} patients, {total_doctors} doctor-days")
```

---

## ⚙️ Configuration

### Environment Variables (Optional)
```bash
export FORECAST_DATA_PATH="data/full_data.csv"
export MODEL_DIR="models/saved"
export API_HOST="0.0.0.0"
export API_PORT="8000"
```

### Modify Resource Ratios
Edit [utils/preprocessing.py](utils/preprocessing.py):
```python
RESOURCE_RATIOS = {
    "doctors_per_patient": 0.05,           # Adjust as needed
    "oxygen_cylinders": 0.10,
    # ... other ratios
}
```

---

## 🛠️ Troubleshooting

### Model not found error
**Solution**: Train the model first:
```bash
python run_training.py --data_path data/full_data.csv
```

### ModuleNotFoundError
**Solution**: Install requirements:
```bash
pip install -r requirements.txt
```

### Port already in use
**Solution**: Use a different port:
```bash
python run_api.py --port 9000
```

### Out of memory during training
**Solution**: Use a sample of your data:
```bash
# Reduce rows in data/full_data.csv or
python run_training.py --data_path data/sample_data.csv
```

---

## 📝 License

This project is provided as-is for hospital resource planning purposes.

---

## 👥 Support

For issues or questions, please check the [API documentation](http://localhost:8000/docs) or review the test files for usage examples.

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. (Optional) Generate a large synthetic dataset

```bash
python scripts/generate_data.py --rows 438000 --output data/full_data.csv
```

### 3. Train the model

```bash
# Using sample data (fast demo)
python -m models.train --data data/sample_data.csv

# Using full dataset
python -m models.train --data data/full_data.csv
```

### 4. Start the API server

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000/docs** for interactive Swagger UI.

---

## 🐳 Docker

```bash
# Build & run
docker-compose up --build

# Trigger training via API after container starts
curl -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{"data_path": "data/sample_data.csv", "output_dir": "models/saved"}'
```

---

## 📡 API Endpoints

### `GET /forecast/{hosp_id}` — Quick 7-day forecast

```bash
curl http://localhost:8000/forecast/MEDANTA01
```

### `POST /forecast` — Forecast with environment overrides

```bash
curl -X POST http://localhost:8000/forecast \
  -H "Content-Type: application/json" \
  -d '{
    "hosp_id": "MEDANTA01",
    "start_date": "2025-04-01",
    "env_overrides": [
      {"humidity": 80, "temperature": 38, "aqi": 250, "rainfall": 0, "holiday": 0},
      {"humidity": 75, "temperature": 36, "aqi": 200, "rainfall": 5, "holiday": 0},
      {"humidity": 70, "temperature": 34, "aqi": 180, "rainfall": 0, "holiday": 1},
      {"humidity": 65, "temperature": 32, "aqi": 160, "rainfall": 0, "holiday": 0},
      {"humidity": 60, "temperature": 30, "aqi": 140, "rainfall": 0, "holiday": 0},
      {"humidity": 55, "temperature": 28, "aqi": 120, "rainfall": 0, "holiday": 0},
      {"humidity": 50, "temperature": 26, "aqi": 100, "rainfall": 0, "holiday": 0}
    ]
  }'
```

**Sample response:**
```json
{
  "hospital": "MEDANTA01",
  "forecast_start": "2025-04-01",
  "forecast_end": "2025-04-07",
  "model_used": "ensemble",
  "model_mape": 8.42,
  "total_7day_patients": 1456,
  "total_7day_resources": {
    "doctors": 73,
    "oxygen_cylinders": 146,
    "masks": 1747,
    "icu_ventilators": 44,
    "paracetamol_strips": 1165,
    "ppe_kits": 218
  },
  "daily_forecast": [
    {
      "date": "2025-04-01",
      "day": "Tuesday",
      "predicted_patients": 198,
      "confidence_low": 181,
      "confidence_high": 215,
      "resources": {
        "doctors": 10,
        "oxygen_cylinders": 20,
        "masks": 238,
        "icu_ventilators": 6,
        "paracetamol_strips": 158,
        "ppe_kits": 30
      }
    }
  ]
}
```

### `POST /resources/calculate` — Standalone resource calculator

```bash
curl -X POST http://localhost:8000/resources/calculate \
  -H "Content-Type: application/json" \
  -d '{"daily_patients": 300}'
```

### `GET /hospitals` — List all known hospitals
### `GET /model/info` — Training metadata & metrics
### `POST /train` — Trigger background retraining
### `GET /train/status` — Poll training progress
### `POST /train/upload` — Upload CSV + retrain

---

## 📊 Feature Engineering

| Category | Features |
|----------|---------|
| **Calendar** | day-of-week, is_weekend, month, quarter, week-of-year |
| **Cyclical** | sin/cos encoding of DoW, month, day-of-year |
| **Lag features** | patients at t-1, t-3, t-7, t-14 |
| **Rolling stats** | 7-day & 14-day mean / std / max |
| **Environmental** | humidity, temperature, AQI, rainfall, heat×humidity, hot-dry flag |
| **Speciality mix** | Proportion of visits per department |
| **Hospital** | Label-encoded hospital ID |

---

## 🧮 Resource Ratios

These ratios are configurable in `utils/preprocessing.py`:

| Resource | Ratio per patient |
|----------|-----------------|
| Doctors | 0.05 (1 per 20 pts) |
| O₂ Cylinders | 0.10 (10%) |
| Masks | 1.20 |
| ICU Ventilators | 0.03 (3%) |
| Paracetamol strips | 0.80 |
| PPE Kits | 0.15 |

---

## 🧪 Tests

```bash
pytest tests/ -v
```

---

## 📌 Data Schema

```
HOSP_ID, date (DD-MM-YYYY), hour (0-23), patients, visits,
speciality, humidity, temperature, aqi, rainfall,
holiday (0/1), revisit (0/1), lagged
```