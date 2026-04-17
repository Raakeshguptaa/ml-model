FROM python:3.11-slim

WORKDIR /app

# System deps for LightGBM / XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 gcc g++ && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-create directories
RUN mkdir -p data models/saved

EXPOSE 8000

# Default: start API (model must be pre-trained or triggered via /train endpoint)
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]