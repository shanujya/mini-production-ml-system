#!/usr/bin/env python3
"""Fit baseline + LightGBM, tune threshold, export joblib artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    ID_COL,
    METADATA_PATH,
    NUMERIC_FEATURES,
    PIPELINE_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
    TRAIN_BASELINE_PATH,
)
from src.data_pipeline import (  # noqa: E402
    build_preprocessor,
    clean_frame,
    dump_train_baseline,
    load_raw,
    split_frames,
    xy,
)
from src.evaluate import (  # noqa: E402
    classification_metrics,
    heuristic_scores,
    save_architecture_diagram,
    save_confusion,
    save_pr_curve,
    save_roc_curve,
    tune_threshold,
    write_metrics_json,
)


def _fit_model(estimator, X_train, y_train) -> Pipeline:
    pipe = Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("model", estimator),
        ]
    )
    pipe.fit(X_train, y_train)
    return pipe


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    df = clean_frame(raw)
    train, val, test = split_frames(df)
    dump_train_baseline(train, TRAIN_BASELINE_PATH)

    X_train, y_train = xy(train)
    X_val, y_val = xy(val)
    X_test, y_test = xy(test)

    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    scale_pos_weight = neg / max(pos, 1)

    dummy = DummyClassifier(strategy="prior", random_state=RANDOM_STATE)
    dummy.fit(X_train, y_train)

    logreg = _fit_model(
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        X_train,
        y_train,
    )
    lgbm = _fit_model(
        LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            verbose=-1,
        ),
        X_train,
        y_train,
    )

    dummy_proba = dummy.predict_proba(X_val)[:, 1]
    heur_proba = heuristic_scores(X_val)
    logreg_proba = logreg.predict_proba(X_val)[:, 1]
    lgbm_val = lgbm.predict_proba(X_val)[:, 1]
    threshold = tune_threshold(y_val, lgbm_val)

    val_metrics = {
        "dummy_prior": classification_metrics(y_val, dummy_proba, 0.5),
        "heuristic_rule": classification_metrics(y_val, heur_proba, 0.5),
        "logreg_balanced": classification_metrics(y_val, logreg_proba, 0.5),
        "lightgbm": classification_metrics(y_val, lgbm_val, threshold),
    }

    dummy_test = dummy.predict_proba(X_test)[:, 1]
    heur_test = heuristic_scores(X_test)
    logreg_test = logreg.predict_proba(X_test)[:, 1]
    lgbm_test = lgbm.predict_proba(X_test)[:, 1]
    test_metrics = {
        "dummy_prior": classification_metrics(y_test, dummy_test, 0.5),
        "heuristic_rule": classification_metrics(y_test, heur_test, 0.5),
        "logreg_balanced": classification_metrics(y_test, logreg_test, 0.5),
        "lightgbm": classification_metrics(y_test, lgbm_test, threshold),
    }

    joblib.dump(lgbm, PIPELINE_PATH)

    class_prior = float(y_train.mean())
    metadata = {
        "model_name": "LGBMClassifier",
        "threshold": threshold,
        "scale_pos_weight": scale_pos_weight,
        "class_prior_churn": class_prior,
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "n_test": int(len(test)),
        "churn_rate_train": class_prior,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "id_col": ID_COL,
        "heuristic": {
            "rule": "Contract == Month-to-month AND tenure <= 6",
            "fallback_probability_if_rule_fires": 0.75,
            "fallback_probability_otherwise": class_prior,
        },
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "split": {
            "strategy": "stratified 70/15/15",
            "random_state": RANDOM_STATE,
            "justification": "IBM Telco is a cross-sectional snapshot without an event timestamp.",
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, default=str))
    write_metrics_json(metadata, REPORTS_DIR / "metrics.json")

    save_pr_curve(y_test, lgbm_test, REPORTS_DIR / "pr_curve.png", "LightGBM precision-recall (test)")
    save_roc_curve(y_test, lgbm_test, REPORTS_DIR / "roc_curve.png", "LightGBM ROC (test)")
    save_confusion(
        test_metrics["lightgbm"]["confusion_matrix"],
        REPORTS_DIR / "confusion_matrix.png",
        "LightGBM confusion matrix (test)",
    )
    save_architecture_diagram(REPORTS_DIR / "architecture.png")

    print("Train/val/test sizes:", len(train), len(val), len(test))
    print("scale_pos_weight:", round(scale_pos_weight, 3), "threshold:", threshold)
    print("Validation LightGBM:", {k: val_metrics["lightgbm"][k] for k in ("pr_auc", "f1_macro", "recall_churn")})
    print("Test LightGBM:", {k: test_metrics["lightgbm"][k] for k in ("pr_auc", "f1_macro", "recall_churn")})
    print("Wrote", PIPELINE_PATH)


if __name__ == "__main__":
    main()
