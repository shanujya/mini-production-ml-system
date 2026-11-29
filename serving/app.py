"""FastAPI online scoring service."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serving.inference import load_artifacts, records_to_frame, score_frame  # noqa: E402
from serving.schemas import ChurnFeatures, HealthResponse, PredictResponse  # noqa: E402

@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="Telco Churn Scoring API",
    version="1.0.0",
    description="Leak-free LightGBM churn scorer with heuristic fallback.",
    lifespan=lifespan,
)

_REQUESTS = {"count": 0, "errors": 0, "latencies_ms": []}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        _, metadata = load_artifacts()
        return HealthResponse(status="ok", model_loaded=True, threshold=float(metadata["threshold"]))
    except Exception:
        return HealthResponse(status="degraded", model_loaded=False, threshold=None)


@app.post("/predict", response_model=PredictResponse)
def predict(payload: ChurnFeatures) -> PredictResponse:
    t0 = time.perf_counter()
    _REQUESTS["count"] += 1
    try:
        df = records_to_frame([payload.model_dump()])
        scored = score_frame(df).iloc[0]
        return PredictResponse(
            customerID=None if pd_na(scored["customerID"]) else str(scored["customerID"]),
            churn_probability=float(scored["churn_probability"]),
            churn_prediction=int(scored["churn_prediction"]),
            decision_threshold=float(scored["decision_threshold"]),
            model_used=scored["model_used"],
            fallback_reason=scored["fallback_reason"],
        )
    except Exception as exc:  # noqa: BLE001
        _REQUESTS["errors"] += 1
        raise HTTPException(status_code=500, detail={"error": "scoring_failed", "message": str(exc)}) from exc
    finally:
        _REQUESTS["latencies_ms"].append((time.perf_counter() - t0) * 1000)
        _REQUESTS["latencies_ms"] = _REQUESTS["latencies_ms"][-5000:]


@app.get("/metrics")
def metrics() -> dict:
    xs = _REQUESTS["latencies_ms"]
    n = len(xs)
    def pct(p: float) -> float | None:
        if not xs:
            return None
        s = sorted(xs)
        idx = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
        return s[idx]

    return {
        "requests": _REQUESTS["count"],
        "errors": _REQUESTS["errors"],
        "error_rate": (_REQUESTS["errors"] / _REQUESTS["count"]) if _REQUESTS["count"] else 0.0,
        "latency_ms": {
            "n": n,
            "p50": pct(0.50),
            "p95": pct(0.95),
            "p99": pct(0.99),
        },
    }


def pd_na(value) -> bool:
    return value is None or (isinstance(value, float) and value != value) or str(value) == "nan"
