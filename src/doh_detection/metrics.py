"""Threshold selection and per-family classification metrics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def threshold_at_max_fpr(benign_scores: np.ndarray, max_fpr: float = 0.01) -> float:
    """Choose a strict score threshold allowing at most max_fpr on benign data."""
    scores = np.asarray(benign_scores, dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Calibration scores must be one-dimensional and finite")
    if not len(scores):
        raise ValueError("Cannot calibrate threshold without benign validation scores")
    if not 0 < max_fpr < 1:
        raise ValueError("max_fpr must be strictly between 0 and 1")
    allowed_false_positives = math.floor(max_fpr * len(scores))
    descending = np.sort(scores)[::-1]
    # Predictions use score > threshold. The (allowed + 1)th largest benign score
    # caps false positives even when many samples tie at the boundary.
    return float(descending[allowed_false_positives])


def percentile_thresholds(
    benign_scores: np.ndarray,
    percentiles: tuple[float, ...] = (95, 97.5, 99, 99.5),
) -> dict[str, float]:
    scores = np.asarray(benign_scores, dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Calibration scores must be one-dimensional and finite")
    if not len(scores):
        raise ValueError("Cannot calculate thresholds without benign validation scores")
    return {
        f"validation_p{percentile:g}": float(np.quantile(scores, percentile / 100, method="higher"))
        for percentile in percentiles
    }


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    if y_true.ndim != 1 or scores.ndim != 1 or len(y_true) != len(scores) or not len(y_true):
        raise ValueError("Labels and scores must be nonempty aligned vectors")
    if not np.isin(y_true,[0,1]).all() or not np.isfinite(scores).all() or not np.isfinite(threshold):
        raise ValueError("Invalid labels, scores, or threshold")
    y_true = y_true.astype(np.uint8)
    predicted = scores > threshold
    metrics = {
        "rows": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "false_positive_rate": float(np.mean(predicted[y_true == 0])) if np.any(y_true == 0) else None,
        "true_negative_rate": float(np.mean(~predicted[y_true == 0])) if np.any(y_true == 0) else None,
        "true_positive_rate": float(np.mean(predicted[y_true == 1])) if np.any(y_true == 1) else None,
        "roc_auc": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else None,
        "pr_auc": float(average_precision_score(y_true, scores)) if np.any(y_true == 1) else None,
    }
    return metrics


def per_family_metrics(frame: pd.DataFrame, scores: np.ndarray, threshold: float) -> dict:
    frame = frame.reset_index(drop=True)
    scores = np.asarray(scores, dtype=float)
    result = {"overall": binary_metrics(frame["binary_label"].to_numpy(), scores, threshold)}
    benign_mask = frame["binary_label"].eq(0).to_numpy()
    benign_scores = scores[benign_mask]
    families: dict[str, dict] = {}
    for family, family_frame in frame.groupby("family", sort=True):
        positions = family_frame.index.to_numpy()
        local_scores = scores[positions]
        if family_frame["binary_label"].eq(1).all():
            labels = np.concatenate([np.zeros(len(benign_scores), dtype=np.uint8),
                                     np.ones(len(local_scores), dtype=np.uint8)])
            comparison_scores = np.concatenate([benign_scores, local_scores])
            row = binary_metrics(labels, comparison_scores, threshold)
            row["flows"] = int(len(local_scores))
            row["mean_anomaly_score"] = float(np.mean(local_scores))
        else:
            row = {
                "flows": int(len(local_scores)),
                "false_positive_rate": float(np.mean(local_scores > threshold)),
                "mean_anomaly_score": float(np.mean(local_scores)),
            }
        families[str(family)] = row
    result["by_family"] = families
    return result
