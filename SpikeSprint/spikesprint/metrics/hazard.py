from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _binary_rates(
    labels: np.ndarray, scores: np.ndarray, threshold: float
) -> tuple[float, float]:
    predicted = scores >= threshold
    positive = labels == 1
    negative = ~positive
    recall = float(predicted[positive].mean()) if positive.any() else float("nan")
    fpr = float(predicted[negative].mean()) if negative.any() else float("nan")
    return recall, fpr


def calibrate_threshold(
    labels,
    scores,
    *,
    target_recall: float | None = None,
    target_fpr: float | None = None,
) -> dict[str, float]:
    """Choose a validation-only operating point with deterministic ties."""

    if (target_recall is None) == (target_fpr is None):
        raise ValueError("set exactly one of target_recall or target_fpr")
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.shape != scores.shape or labels.ndim != 1:
        raise ValueError("labels and scores must be equally sized vectors")
    if labels.size == 0:
        raise ValueError("labels and scores cannot be empty")
    # Finite sentinels keep exported JSON standards-compliant while retaining
    # the all-negative and all-positive operating points.
    upper = np.nextafter(scores.max(), np.inf)
    lower = np.nextafter(scores.min(), -np.inf)
    candidates = np.r_[upper, np.unique(scores)[::-1], lower]
    rows = []
    for threshold in candidates:
        recall, fpr = _binary_rates(labels, scores, float(threshold))
        rows.append((float(threshold), recall, fpr))
    if target_recall is not None:
        feasible = [row for row in rows if row[1] >= target_recall]
        selected = min(feasible, key=lambda row: (row[2], -row[0]))
    else:
        feasible = [row for row in rows if row[2] <= float(target_fpr)]
        selected = max(feasible, key=lambda row: (row[1], row[0]))
    return {"threshold": selected[0], "recall": selected[1], "fpr": selected[2]}


def classification_metrics(labels, scores, threshold: float) -> dict[str, float]:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    recall, fpr = _binary_rates(labels, scores, threshold)
    return {
        "ap": float(average_precision_score(labels, scores)),
        "auc": float(roc_auc_score(labels, scores)),
        "hazard_recall": recall,
        "fpr": fpr,
    }


def ttc_metrics(target, prediction) -> dict[str, float]:
    target = np.asarray(target, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if target.shape != prediction.shape:
        raise ValueError("target and prediction shapes differ")
    error = prediction - target
    result = {
        "mae_s": float(np.abs(error).mean()),
        "rmse_s": float(np.sqrt(np.square(error).mean())),
    }
    for boundary in (1.0, 2.0):
        actual = target < boundary
        predicted = prediction < boundary
        result[f"recall_ttc_lt_{boundary:g}s"] = (
            float(predicted[actual].mean()) if actual.any() else float("nan")
        )
        safe = ~actual
        result[f"fpr_ttc_ge_{boundary:g}s"] = (
            float(predicted[safe].mean()) if safe.any() else float("nan")
        )
    return result
