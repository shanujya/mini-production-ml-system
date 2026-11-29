"""Metric calculations and report figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import REPORTS_DIR


def recall_at_precision(y_true, y_proba, min_precision: float = 0.50) -> float:
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    eligible = recall[precision >= min_precision]
    return float(eligible.max()) if len(eligible) else 0.0


def classification_metrics(y_true, y_proba, threshold: float) -> dict:
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    y_true = np.asarray(y_true)
    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_churn": float(f1_score(y_true, y_pred, pos_label=1)),
        "precision_churn": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_churn": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_at_precision_0.50": recall_at_precision(y_true, y_proba, 0.50),
        "accuracy": float((y_pred == y_true).mean()),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, output_dict=True),
    }


def tune_threshold(y_true, y_proba, grid: np.ndarray | None = None) -> float:
    """Pick the probability cutoff that maximises macro-F1 on validation."""
    if grid is None:
        grid = np.linspace(0.05, 0.95, 91)
    best_t, best_s = 0.5, -1.0
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    for t in grid:
        s = f1_score(y_true, (y_proba >= t).astype(int), average="macro")
        if s > best_s:
            best_s, best_t = s, float(t)
    return best_t


def save_pr_curve(y_true, y_proba, path: Path, title: str) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    ax.plot(recall, precision, color="#1f4e79", lw=2, label=f"PR-AUC = {ap:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_roc_curve(y_true, y_proba, path: Path, title: str) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    ax.plot(fpr, tpr, color="#1f4e79", lw=2, label=f"ROC-AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], ls="--", color="gray")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_confusion(cm: list[list[int]], path: Path, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Retain", "Churn"])
    ax.set_yticks([0, 1], labels=["Retain", "Churn"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_architecture_diagram(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    boxes = [
        (0.2, 1.2, 1.8, 1.4, "Raw Telco\nCSV"),
        (2.2, 1.2, 1.9, 1.4, "Leak-free\npreprocess"),
        (4.3, 1.2, 1.9, 1.4, "LightGBM\n+ threshold"),
        (6.4, 2.05, 1.9, 1.2, "FastAPI\n/predict"),
        (6.4, 0.35, 1.9, 1.2, "Batch CLI\nCSV in/out"),
        (8.5, 1.2, 1.8, 1.4, "Logs, PSI/KS\nfallback"),
    ]
    for x, y, w, h, text in boxes:
        ax.add_patch(
            plt.Rectangle((x, y), w, h, fill=True, facecolor="#d6e6f5", edgecolor="#1f4e79", lw=1.5)
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)
    ax.annotate("", xy=(2.2, 1.9), xytext=(2.0, 1.9), arrowprops=dict(arrowstyle="->", color="#1f4e79"))
    ax.annotate("", xy=(4.3, 1.9), xytext=(4.1, 1.9), arrowprops=dict(arrowstyle="->", color="#1f4e79"))
    ax.annotate("", xy=(6.4, 2.65), xytext=(6.2, 2.1), arrowprops=dict(arrowstyle="->", color="#1f4e79"))
    ax.annotate("", xy=(6.4, 0.95), xytext=(6.2, 1.7), arrowprops=dict(arrowstyle="->", color="#1f4e79"))
    ax.annotate("", xy=(8.5, 2.5), xytext=(8.3, 2.65), arrowprops=dict(arrowstyle="->", color="#1f4e79"))
    ax.annotate("", xy=(8.5, 1.4), xytext=(8.3, 0.95), arrowprops=dict(arrowstyle="->", color="#1f4e79"))
    ax.set_title("Mini production churn system")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_metrics_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))


def heuristic_scores(X: pd.DataFrame) -> np.ndarray:
    """Interpretable rule: month-to-month contract and short tenure."""
    contract = X["Contract"].astype("string").fillna("")
    tenure = pd.to_numeric(X["tenure"], errors="coerce").fillna(99)
    return ((contract == "Month-to-month") & (tenure <= 6)).astype(float).to_numpy()
