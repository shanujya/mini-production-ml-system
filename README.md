# Mini production ML system — Telco customer churn

BITS Pilani Digital — M.Sc. programme, ML Model Engineering, Graded Assignment 1.

End-to-end churn scoring: leak-free preprocessing, LightGBM with class-weighted loss, FastAPI + batch CLI, latency/throughput profiling, and PSI/KS drift helpers.

Student: Shanujya Mishra (`2025EM1200039`).

Replace this placeholder after you push:

**Public repository:** `https://github.com/shanujya/mini-production-ml-system`

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train (downloads Telco CSV on first run)

```bash
python src/train.py
```

Artifacts land in `artifacts/churn_pipeline.joblib` and `artifacts/metadata.json`. Figures go to `reports/`.

## Online API

```bash
PYTHONPATH=. uvicorn serving.app:app --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl -s http://127.0.0.1:8000/health
```

Predict:

```bash
curl -s http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "customerID": "0001-TEST",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85
  }'
```

Malformed payloads (wrong types, extra fields, negative charges) return HTTP 422.

## Batch scoring

```bash
python serving/predict_batch.py \
  --input data/raw/Telco-Customer-Churn.csv \
  --output outputs/scored.csv \
  --drift-report outputs/drift.json
```

## Profiling

```bash
python serving/benchmark.py
```

Writes `reports/benchmark.json` with API p50/p95/p99 (ms) and batch records/sec.

## Tests

```bash
pytest -q
```

## Docker

```bash
docker build -t telco-churn-api .
docker run --rm -p 8000:8000 telco-churn-api
```

Train on the host first so `artifacts/` exists in the image context.

## Layout

```
mini-production-ml-system/
  README.md
  requirements.txt
  Dockerfile
  data/fetch_telco.py
  artifacts/                 # joblib pipeline + metadata
  src/data_pipeline.py       # ingestion, cleaning, leak-free split
  src/train.py
  src/evaluate.py
  serving/app.py             # FastAPI /health /predict
  serving/schemas.py
  serving/predict_batch.py
  serving/benchmark.py
  monitoring/drift.py        # PSI / KS
  tests/
  reports/                   # figures used in the PDF
```
