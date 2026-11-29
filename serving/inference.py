"""Load serialized artifacts and score rows with a heuristic fallback."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import joblib
import pandas as pd

from src.config import FEATURE_COLUMNS, ID_COL, METADATA_PATH, PIPELINE_PATH
from src.data_pipeline import clean_frame
from src.evaluate import heuristic_scores


@lru_cache(maxsize=1)
def load_artifacts() -> tuple[Any, dict]:
    pipeline = joblib.load(PIPELINE_PATH)
    metadata = json.loads(METADATA_PATH.read_text())
    return pipeline, metadata


def records_to_frame(records: list[dict] | pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(records) if not isinstance(records, pd.DataFrame) else records.copy()
    return clean_frame(df)


def heuristic_probability(X: pd.DataFrame, metadata: dict) -> list[float]:
    flags = heuristic_scores(X)
    prior = float(metadata.get("class_prior_churn", 0.26))
    high = float(metadata.get("heuristic", {}).get("fallback_probability_if_rule_fires", 0.75))
    return [high if f >= 0.5 else prior for f in flags]


def score_frame(df: pd.DataFrame) -> pd.DataFrame:
    pipeline, metadata = load_artifacts()
    threshold = float(metadata["threshold"])
    X = df.reindex(columns=FEATURE_COLUMNS)
    ids = df[ID_COL] if ID_COL in df.columns else pd.Series([None] * len(df))

    try:
        proba = pipeline.predict_proba(X)[:, 1]
        model_used = ["lightgbm"] * len(df)
        reasons = [None] * len(df)
    except Exception as exc:  # noqa: BLE001 — degrade to heuristic
        proba = heuristic_probability(X, metadata)
        model_used = ["heuristic_fallback"] * len(df)
        reasons = [str(exc)] * len(df)

    out = pd.DataFrame(
        {
            "customerID": ids.to_numpy(),
            "churn_probability": proba,
            "churn_prediction": (pd.Series(proba) >= threshold).astype(int),
            "decision_threshold": threshold,
            "model_used": model_used,
            "fallback_reason": reasons,
        }
    )
    return out
