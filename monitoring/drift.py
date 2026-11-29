"""Population Stability Index and Kolmogorov-Smirnov helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TRAIN_BASELINE_PATH

PSI_STABLE = 0.10
PSI_SHIFT = 0.20
EPS = 1e-6


def load_baseline(path: Path = TRAIN_BASELINE_PATH) -> dict:
    return json.loads(path.read_text())


def psi_from_proportions(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    e = e / e.sum()
    a = a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def numeric_psi(sample: pd.Series, bin_edges: list[float], expected_props: list[float]) -> float:
    values = pd.to_numeric(sample, errors="coerce").dropna().to_numpy()
    if len(values) == 0:
        return float("nan")
    hist, _ = np.histogram(values, bins=np.asarray(bin_edges))
    actual = hist / hist.sum() if hist.sum() else np.zeros_like(hist, dtype=float)
    return psi_from_proportions(np.asarray(expected_props), actual)


def categorical_psi(sample: pd.Series, expected: dict[str, float]) -> float:
    actual_vc = sample.astype("string").value_counts(dropna=False, normalize=True)
    keys = sorted(set(expected) | {str(k) for k in actual_vc.index})
    exp = np.array([expected.get(k, 0.0) for k in keys], dtype=float)
    act = np.array([float(actual_vc.get(k, 0.0)) for k in keys], dtype=float)
    return psi_from_proportions(exp, act)


def interpret_psi(value: float) -> str:
    if np.isnan(value):
        return "unknown"
    if value < PSI_STABLE:
        return "stable"
    if value < PSI_SHIFT:
        return "moderate_shift"
    return "significant_shift"


def score_frame(df: pd.DataFrame, baseline: dict | None = None) -> dict:
    baseline = baseline or load_baseline()
    report: dict = {"numeric": {}, "categorical": {}, "alerts": []}
    for col in NUMERIC_FEATURES:
        spec = baseline["numeric"][col]
        psi = numeric_psi(df[col], spec["bin_edges"], spec["proportions"])
        ks = None
        values = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy()
        ref = np.asarray(spec["sample"], dtype=float)
        if len(values) and len(ref):
            ks_stat, ks_p = ks_2samp(ref, values)
            ks = {"statistic": float(ks_stat), "pvalue": float(ks_p)}
        entry = {"psi": psi, "psi_flag": interpret_psi(psi), "ks": ks}
        report["numeric"][col] = entry
        if interpret_psi(psi) == "significant_shift" or (ks and ks["pvalue"] < 0.01 and ks["statistic"] > 0.15):
            report["alerts"].append(col)
    for col in CATEGORICAL_FEATURES:
        if col not in df.columns:
            continue
        psi = categorical_psi(df[col], baseline["categorical"][col])
        report["categorical"][col] = {"psi": psi, "psi_flag": interpret_psi(psi)}
        if interpret_psi(psi) == "significant_shift":
            report["alerts"].append(col)
    report["retrain_recommended"] = len(report["alerts"]) > 0
    return report
