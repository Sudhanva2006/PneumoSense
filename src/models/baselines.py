"""SVM and Random Forest baseline classifiers."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC


def make_svm(seed: int = 42):
    base = SVC(
        kernel="rbf",
        probability=False,
        random_state=seed,
        class_weight="balanced",
    )
    return CalibratedClassifierCV(base, method="sigmoid", cv=2)


def make_random_forest(seed: int = 42):
    return RandomForestClassifier(
        n_estimators=300,
        random_state=seed,
        class_weight="balanced",
    )
