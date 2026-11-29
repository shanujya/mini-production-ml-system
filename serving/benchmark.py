#!/usr/bin/env python3
"""Empirical API latency percentiles and batch throughput."""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import RAW_CSV, REPORTS_DIR  # noqa: E402
from src.data_pipeline import load_raw  # noqa: E402
from serving.app import app  # noqa: E402
from serving.inference import records_to_frame, score_frame  # noqa: E402
from src.config import FEATURE_COLUMNS, ID_COL  # noqa: E402


def percentile(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    return float(np.percentile(xs, p))


def payload_from_row(row: pd.Series) -> dict:
    data = {}
    for col in [ID_COL, *FEATURE_COLUMNS]:
        if col in row.index and pd.notna(row[col]):
            val = row[col]
            if col in {"tenure", "MonthlyCharges", "TotalCharges"}:
                data[col] = float(val)
            elif col == "SeniorCitizen":
                data[col] = int(val)
            else:
                data[col] = val if not isinstance(val, (np.integer,)) else int(val)
                if col != ID_COL:
                    data[col] = str(data[col])
            if col == ID_COL:
                data[col] = str(val)
    return data


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_raw().head(400)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200, health.text

    # Warm-up
    sample = payload_from_row(df.iloc[0])
    for _ in range(10):
        client.post("/predict", json=sample)

    latencies = []
    n_ok = 0
    for i in range(300):
        body = payload_from_row(df.iloc[i % len(df)])
        t0 = time.perf_counter()
        resp = client.post("/predict", json=body)
        latencies.append((time.perf_counter() - t0) * 1000)
        if resp.status_code == 200:
            n_ok += 1

    t0 = time.perf_counter()
    batch_n = min(len(df), 400)
    scored = score_frame(records_to_frame(df.head(batch_n)))
    batch_elapsed = time.perf_counter() - t0
    rps = batch_n / batch_elapsed

    malformed = client.post("/predict", json={"tenure": "not-a-number", "MonthlyCharges": -5})
    extra_field = client.post("/predict", json={**sample, "unexpected_col": 1})

    report = {
        "api": {
            "n_requests": len(latencies),
            "n_ok": n_ok,
            "p50_ms": percentile(latencies, 50),
            "p95_ms": percentile(latencies, 95),
            "p99_ms": percentile(latencies, 99),
            "mean_ms": float(statistics.fmean(latencies)),
            "malformed_status": malformed.status_code,
            "extra_field_status": extra_field.status_code,
            "health": health.json(),
        },
        "batch": {
            "n_records": batch_n,
            "seconds": batch_elapsed,
            "records_per_sec": rps,
            "n_predictions": int(len(scored)),
        },
    }
    out = REPORTS_DIR / "benchmark.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("Wrote", out)


if __name__ == "__main__":
    main()
