"""Ingestion, cleaning, and leak-free stratified splits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    ID_COL,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    RAW_CSV,
    TARGET_COL,
    TEST_SIZE,
    VAL_SIZE,
)


def fetch_if_missing(raw_csv: Path = RAW_CSV) -> Path:
    if not raw_csv.exists():
        from data.fetch_telco import fetch

        fetch(raw_csv)
    return raw_csv


def load_raw(raw_csv: Path = RAW_CSV) -> pd.DataFrame:
    fetch_if_missing(raw_csv)
    return pd.read_csv(raw_csv)


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if TARGET_COL in out.columns:
        out[TARGET_COL] = (
            out[TARGET_COL]
            .astype(str)
            .str.strip()
            .map({"Yes": 1, "No": 0, "1": 1, "0": 0})
        )
        if out[TARGET_COL].isna().any():
            raise ValueError("Target column contains values other than Yes/No.")
        out[TARGET_COL] = out[TARGET_COL].astype(int)

    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    out["SeniorCitizen"] = pd.to_numeric(out["SeniorCitizen"], errors="coerce")
    out["tenure"] = pd.to_numeric(out["tenure"], errors="coerce")
    out["MonthlyCharges"] = pd.to_numeric(out["MonthlyCharges"], errors="coerce")

    for col in CATEGORICAL_FEATURES:
        if col in out.columns:
            as_str = out[col].astype("string")
            as_str = as_str.mask(as_str.isin(["", "nan", "None", "<NA>"]))
            # sklearn imputers expect np.nan on object columns, not pandas NA
            out[col] = as_str.astype(object).where(as_str.notna(), np.nan)
    return out


def split_frames(
    df: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 70/15/15 split. No shuffle across labels beyond sklearn split.

    Telco is a cross-sectional snapshot (no event timestamp), so a time-cutoff
    split is not identifiable. Tenure is retained as a feature, not a time index.
    """
    y = df[TARGET_COL]
    train_val, test = train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=random_state,
    )
    val_ratio = VAL_SIZE / (1.0 - TEST_SIZE)
    train, val = train_test_split(
        train_val,
        test_size=val_ratio,
        stratify=train_val[TARGET_COL],
        random_state=random_state,
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series | None]:
    X = df.reindex(columns=FEATURE_COLUMNS)
    y = df[TARGET_COL] if TARGET_COL in df.columns else None
    return X, y


def dump_train_baseline(train: pd.DataFrame, path: Path, n_bins: int = 10) -> None:
    """Persist training histograms for PSI / KS at serving time."""
    payload: dict = {"numeric": {}, "categorical": {}, "n_bins": n_bins}
    for col in NUMERIC_FEATURES:
        series = pd.to_numeric(train[col], errors="coerce").dropna()
        hist, bin_edges = np.histogram(series.to_numpy(), bins=n_bins)
        props = (hist / hist.sum()).tolist() if hist.sum() else []
        sample = series.sample(n=min(500, len(series)), random_state=RANDOM_STATE)
        payload["numeric"][col] = {
            "bin_edges": bin_edges.tolist(),
            "proportions": props,
            "sample": sample.tolist(),
            "mean": float(series.mean()) if len(series) else None,
            "std": float(series.std(ddof=0)) if len(series) else None,
        }
    for col in CATEGORICAL_FEATURES:
        vc = train[col].astype("string").value_counts(dropna=False, normalize=True)
        payload["categorical"][col] = {str(k): float(v) for k, v in vc.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def align_inference_frame(records: pd.DataFrame) -> pd.DataFrame:
    """Map arbitrary incoming columns onto the training feature schema."""
    out = records.copy()
    if "TotalCharges" in out.columns:
        out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    return clean_frame(out).reindex(columns=[c for c in [ID_COL, TARGET_COL] if c in out.columns] + FEATURE_COLUMNS)
