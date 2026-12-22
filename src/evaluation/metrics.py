"""Binary classification metrics for PneumoSense."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.metrics import roc_curve


@dataclass(frozen=True)
class BinaryMetrics:
    accuracy: float
    precision: float
    recall: float
    sensitivity: float
    specificity: float
    f1_score: float
    roc_auc: float
    confusion_matrix: list[list[int]]


def find_optimal_threshold(labels, probabilities) -> tuple[float, float]:
    """Return the Youden-J threshold clamped to PneumoSense's safe range."""
    true = np.asarray(labels).reshape(-1)
    scores = np.asarray(probabilities).reshape(-1)
    if true.size == 0 or scores.size != true.size:
        raise ValueError("Labels and probability scores must be aligned")
    if np.unique(true).size != 2:
        raise ValueError("Threshold calibration requires both binary classes")
    false_positive, true_positive, thresholds = roc_curve(true, scores)
    youden = true_positive - false_positive
    best_index = int(np.argmax(youden))
    threshold = float(np.clip(thresholds[best_index], 0.30, 0.70))
    return threshold, float(youden[best_index])


def calculate_binary_metrics(labels, probabilities, threshold: float = 0.5):
    """Calculate test-split metrics; raise rather than fabricate partial scores."""
    true = np.asarray(labels).reshape(-1)
    scores = np.asarray(probabilities).reshape(-1)
    if true.size == 0 or scores.size != true.size:
        raise ValueError("Labels and probability scores must be non-empty and aligned")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between zero and one")
    if np.unique(true).size != 2:
        raise ValueError("ROC-AUC and binary specificity require both classes")

    predicted = (scores >= threshold).astype(np.int64)
    matrix = confusion_matrix(true, predicted, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    return BinaryMetrics(
        accuracy=float(accuracy_score(true, predicted)),
        precision=float(precision_score(true, predicted, zero_division=0)),
        recall=float(recall_score(true, predicted, zero_division=0)),
        sensitivity=float(sensitivity),
        specificity=float(specificity),
        f1_score=float(f1_score(true, predicted, zero_division=0)),
        roc_auc=float(roc_auc_score(true, scores)),
        confusion_matrix=matrix.astype(int).tolist(),
    )