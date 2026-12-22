"""Train and evaluate the calibrated 4-model PneumoSense acoustic ensemble."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import calculate_binary_metrics, find_optimal_threshold
from src.models.train import load_feature_matrix, train_mlp
from src.run_experiments import indices_for_subjects, split_cv_validation_subjects

ENSEMBLE_WEIGHTS = {
    "svc": 3.0,
    "et": 3.0,
    "rf": 1.0,
    "mlp": 1.0,
}


def train_and_save_ensemble(project_root: str | Path = PROJECT_ROOT) -> dict:
    project_root = Path(project_root)
    feature_dir = project_root / "processed" / "features"
    artifact_dir = project_root / "artifacts"
    log_dir = project_root / "experiments" / "training_logs"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    hc, labels, subjects = load_feature_matrix(feature_dir, "handcrafted")
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    oof_probs = np.zeros(len(labels), dtype=np.float64)
    fold_aucs: list[float] = []

    for fold, (tr, te) in enumerate(sgkf.split(hc, labels, subjects)):
        fold_scaler = StandardScaler()
        X_tr = fold_scaler.fit_transform(hc[tr])
        X_te = fold_scaler.transform(hc[te])

        svc = SVC(
            C=0.8,
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=42,
        )
        svc.fit(X_tr, labels[tr])

        et = ExtraTreesClassifier(
            n_estimators=500,
            max_depth=8,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
        )
        et.fit(X_tr, labels[tr])

        rf = RandomForestClassifier(
            n_estimators=400,
            max_depth=8,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
        )
        rf.fit(X_tr, labels[tr])

        tr_subjs = set(subjects[tr])
        _, val_subjs = split_cv_validation_subjects(
            subjects, labels, tr_subjs, seed=42 + fold
        )
        val_idx = indices_for_subjects(subjects, val_subjs)
        fit_idx = indices_for_subjects(
            subjects, set(str(s) for s in tr_subjs) - set(val_subjs)
        )
        mlp, mlp_sc, _, _ = train_mlp(
            hc,
            labels,
            fit_idx,
            val_idx,
            feature_configuration="handcrafted",
            seed=42 + fold,
            epochs=120,
            patience=15,
            return_threshold=True,
        )
        mlp.eval()
        with torch.inference_mode():
            p_mlp = mlp(
                torch.as_tensor(mlp_sc.transform(hc[te]), dtype=torch.float32)
            ).numpy()

        p_svc = svc.predict_proba(X_te)[:, 1]
        p_et = et.predict_proba(X_te)[:, 1]
        p_rf = rf.predict_proba(X_te)[:, 1]

        w_tot = sum(ENSEMBLE_WEIGHTS.values())
        prob = (
            ENSEMBLE_WEIGHTS["svc"] * p_svc
            + ENSEMBLE_WEIGHTS["et"] * p_et
            + ENSEMBLE_WEIGHTS["rf"] * p_rf
            + ENSEMBLE_WEIGHTS["mlp"] * p_mlp
        ) / w_tot
        oof_probs[te] = prob
        fold_metrics = calculate_binary_metrics(labels[te], prob, threshold=0.5)
        fold_aucs.append(fold_metrics.roc_auc)

    oof_threshold, _ = find_optimal_threshold(labels, oof_probs)
    oof_metrics = calculate_binary_metrics(labels, oof_probs, threshold=oof_threshold)

    # Fit full-cohort sklearn ensemble components (paired with saved PneumoSenseMLP)
    full_scaler = StandardScaler()
    X_all = full_scaler.fit_transform(hc)

    full_svc = SVC(
        C=0.8,
        kernel="rbf",
        probability=True,
        class_weight="balanced",
        random_state=42,
    )
    full_svc.fit(X_all, labels)

    full_et = ExtraTreesClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    )
    full_et.fit(X_all, labels)

    full_rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=8,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    )
    full_rf.fit(X_all, labels)

    summary = {
        "ensemble_architecture": "Weighted Soft-Vote (RBF-SVM + ExtraTrees + RandomForest + PyTorch MLP [64,32])",
        "weights": ENSEMBLE_WEIGHTS,
        "subjects_total": int(len(labels)),
        "mean_fold_roc_auc": round(float(np.mean(fold_aucs)), 4),
        "oof_roc_auc": round(float(oof_metrics.roc_auc), 4),
        "oof_calibrated_threshold": round(float(oof_threshold), 4),
        "oof_accuracy": round(float(oof_metrics.accuracy), 4),
        "oof_sensitivity": round(float(oof_metrics.sensitivity), 4),
        "oof_specificity": round(float(oof_metrics.specificity), 4),
        "oof_f1_score": round(float(oof_metrics.f1_score), 4),
    }

    bundle = {
        "scaler": full_scaler,
        "svc": full_svc,
        "et": full_et,
        "rf": full_rf,
        "weights": ENSEMBLE_WEIGHTS,
        "oof_threshold": float(oof_threshold),
        "summary": summary,
    }
    joblib.dump(bundle, artifact_dir / "pneumosense_ensemble.joblib")
    (log_dir / "ensemble_benchmark.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(train_and_save_ensemble(PROJECT_ROOT), indent=2))
