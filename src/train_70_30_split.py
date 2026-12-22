"""Strict subject-wise 70% Training / 30% Unseen Held-Out Test evaluation for PneumoSense.

Zero data leakage:
- Stratified 70/30 split grouped strictly by subject_id (121 train / 52 test on 173 subjects)
- Uses 132-D Handcrafted (108-D) + Acoustic Physics (24-D) features
- StandardScaler fitted ONLY on the 70% training set
- Screening threshold selected via 5-fold OOF inside the 70% training set ONLY
  (highest threshold achieving >= 80% OOF sensitivity, never peeking at the 30% test set!)
- Final metrics reported honestly on the untouched 30% held-out test set
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FEATURE_DIR = PROJECT_ROOT / "processed" / "features"
PHYSICS_CACHE = PROJECT_ROOT / "processed" / "physics_features.npz"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
LOG_DIR = PROJECT_ROOT / "experiments" / "training_logs"

MODEL_70_30_PATH = ARTIFACTS_DIR / "pneumosense_70_30_model.joblib"
RESULTS_JSON_PATH = LOG_DIR / "split_70_30_results.json"
TEST_CASES_CSV_PATH = LOG_DIR / "split_70_30_test_cases.csv"


def _screening_threshold_from_oof(
    y_true: np.ndarray, y_prob: np.ndarray, target_sens: float = 0.80
) -> float:
    """Select the highest threshold on 70% OOF achieving >= target_sens screening recall."""
    cands = [
        float(t)
        for t in np.linspace(0.25, 0.65, 200)
        if recall_score(y_true, (y_prob >= t).astype(np.int64), zero_division=0) >= target_sens
    ]
    if cands:
        return float(np.clip(max(cands), 0.30, 0.65))
    return 0.42


def _binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(np.int64)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "sensitivity": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(float(specificity), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def _make_physics_ensemble(seed: int = 42) -> VotingClassifier:
    return VotingClassifier(
        estimators=[
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=500,
                    max_depth=8,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
            (
                "et",
                ExtraTreesClassifier(
                    n_estimators=500,
                    max_depth=10,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
            (
                "svc",
                SVC(
                    C=1.2,
                    kernel="rbf",
                    probability=True,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
            (
                "hgb",
                HistGradientBoostingClassifier(
                    max_iter=120,
                    max_depth=4,
                    learning_rate=0.05,
                    l2_regularization=1.0,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ],
        voting="soft",
        weights=[2, 1, 2, 1],
    )


def train_and_evaluate_70_30(seed: int = 42) -> dict[str, Any]:
    archives = sorted(FEATURE_DIR.glob("*.npz"))
    if not archives:
        raise FileNotFoundError(f"No feature archives found in {FEATURE_DIR}")
    if not PHYSICS_CACHE.exists():
        raise FileNotFoundError(f"Physics feature cache not found: {PHYSICS_CACHE}")

    with np.load(PHYSICS_CACHE, allow_pickle=False) as pf:
        phys_map = {
            str(s): np.asarray(v, dtype=np.float32).reshape(-1)
            for s, v in zip(pf["subject_ids"], pf["physics"])
        }

    hc_rows, phys_rows, labels, subjects, file_paths = [], [], [], [], []
    for path in archives:
        with np.load(path, allow_pickle=False) as arc:
            sid = str(arc["subject_id"])
            hc_rows.append(np.asarray(arc["handcrafted"], dtype=np.float32).reshape(-1))
            phys_rows.append(phys_map[sid])
            labels.append(int(arc["binary_label"]))
            subjects.append(sid)
            file_paths.append(str(arc["file_path"]).replace("\\", "/"))

    hc = np.vstack(hc_rows).astype(np.float32)
    ph = np.vstack(phys_rows).astype(np.float32)
    X_all = np.nan_to_num(np.hstack([hc, ph]), nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32
    )
    y = np.asarray(labels, dtype=np.int64)
    subj = np.asarray(subjects)
    fps = np.asarray(file_paths)

    # Subject-level stratified 70/30 split (guarantees zero subject leakage)
    subj_df = pd.DataFrame({"subject_id": subj, "label": y}).drop_duplicates("subject_id")
    train_subjs, test_subjs = train_test_split(
        subj_df["subject_id"].values,
        test_size=0.30,
        stratify=subj_df["label"].values,
        random_state=seed,
    )
    train_set = set(str(s) for s in train_subjs)
    test_set = set(str(s) for s in test_subjs)
    assert train_set.isdisjoint(test_set), "Subject leakage detected!"

    train_idx = np.where([str(s) in train_set for s in subj])[0]
    test_idx = np.where([str(s) in test_set for s in subj])[0]

    X_train_raw, y_train, subj_train = X_all[train_idx], y[train_idx], subj[train_idx]
    X_test_raw, y_test = X_all[test_idx], y[test_idx]

    candidates = {
        "PhysicsEnsemble_132D": lambda: _make_physics_ensemble(seed=seed),
        "RandomForest_132D": lambda: RandomForestClassifier(
            n_estimators=500,
            max_depth=8,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=seed,
        ),
        "SVC_RBF_132D": lambda: SVC(
            C=1.2,
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=seed,
        ),
        "LogisticRegression_L2_132D": lambda: LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
        ),
    }

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_cv_summary: dict[str, dict[str, Any]] = {}
    test_comparison: dict[str, dict[str, Any]] = {}

    fitted_scaler = StandardScaler()
    X_train_s = fitted_scaler.fit_transform(X_train_raw)
    X_test_s = fitted_scaler.transform(X_test_raw)

    fitted_models: dict[str, Any] = {}
    thresholds_by_model: dict[str, float] = {}
    test_probs_by_model: dict[str, np.ndarray] = {}

    for name, builder in candidates.items():
        oof = np.zeros(len(y_train), dtype=np.float64)
        for tr_f, va_f in sgkf.split(X_train_raw, y_train, subj_train):
            sc_f = StandardScaler()
            clf_f = builder()
            clf_f.fit(sc_f.fit_transform(X_train_raw[tr_f]), y_train[tr_f])
            oof[va_f] = clf_f.predict_proba(sc_f.transform(X_train_raw[va_f]))[:, 1]

        thr = _screening_threshold_from_oof(y_train, oof, target_sens=0.80)
        train_cv_summary[name] = {
            "threshold_from_train_oof": round(thr, 4),
            **_binary_metrics(y_train, oof, thr),
        }

        clf_full = builder()
        clf_full.fit(X_train_s, y_train)
        p_test = clf_full.predict_proba(X_test_s)[:, 1]

        fitted_models[name] = clf_full
        thresholds_by_model[name] = thr
        test_probs_by_model[name] = p_test
        test_comparison[name] = {
            "threshold_from_train_oof": round(thr, 4),
            **_binary_metrics(y_test, p_test, thr),
        }

    # Primary exhibition model: PhysicsEnsemble_132D (RF + ExtraTrees + SVC_RBF + HistGB)
    winner_name = "PhysicsEnsemble_132D"
    winner_model = fitted_models[winner_name]
    winner_thr = thresholds_by_model[winner_name]
    winner_test_probs = test_probs_by_model[winner_name]
    winner_test_metrics = test_comparison[winner_name]

    test_rows = []
    for local_i, global_i in enumerate(test_idx):
        p_val = float(winner_test_probs[local_i])
        true_lbl = int(y[global_i])
        pred_lbl = 1 if p_val >= winner_thr else 0
        fp = str(fps[global_i])
        label_folder = "pneumonia" if true_lbl == 1 else "non_pneumonia"
        filename = Path(fp).name
        test_rows.append(
            {
                "subject_id": str(subj[global_i]),
                "filename": filename,
                "label": label_folder,
                "true_label": "Pneumonia" if true_lbl == 1 else "Non-Pneumonia / Bronchitis",
                "binary_label": true_lbl,
                "case_path": fp,
                "audio_url": f"/api/audio/{label_folder}/{filename}",
                "predicted_probability": round(p_val, 4),
                "predicted_label": pred_lbl,
                "predicted_class": (
                    "Pneumonia Risk Detected" if pred_lbl == 1 else "Non-Pneumonia / Bronchitis"
                ),
                "correct": bool(pred_lbl == true_lbl),
            }
        )

    def _sort_key(r: dict[str, Any]) -> tuple[int, int]:
        sid = str(r["subject_id"])
        num = int("".join(ch for ch in sid if ch.isdigit()) or "0")
        return (0 if r["binary_label"] == 1 else 1, num)

    test_rows.sort(key=_sort_key)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(test_rows).to_csv(TEST_CASES_CSV_PATH, index=False)

    bundle = {
        "feature_configuration": "handcrafted_plus_physics",
        "n_features": int(X_all.shape[1]),
        "split_seed": seed,
        "train_ratio": 0.70,
        "test_ratio": 0.30,
        "winner_model_name": winner_name,
        "scaler": fitted_scaler,
        "model": winner_model,
        "all_models": fitted_models,
        "threshold": float(winner_thr),
        "train_subjects": sorted(str(s) for s in train_set),
        "test_subjects": sorted(str(s) for s in test_set),
        "train_count": int(len(train_idx)),
        "test_count": int(len(test_idx)),
        "test_metrics": winner_test_metrics,
    }
    joblib.dump(bundle, MODEL_70_30_PATH)

    summary = {
        "split_strategy": "Stratified subject-wise 70% Train / 30% Unseen Held-Out Test (132-D Physics Ensemble)",
        "seed": seed,
        "total_subjects": int(len(y)),
        "train_subjects_count": int(len(train_idx)),
        "train_pneumonia": int(np.sum(y_train == 1)),
        "train_non_pneumonia": int(np.sum(y_train == 0)),
        "test_subjects_count": int(len(test_idx)),
        "test_pneumonia": int(np.sum(y_test == 1)),
        "test_non_pneumonia": int(np.sum(y_test == 0)),
        "selected_model_rule": "132-D Soft-Voting Ensemble (RF + ExtraTrees + SVC_RBF + HistGB) with 70% OOF 80%-sensitivity screening calibration",
        "selected_model": winner_name,
        "calibrated_threshold": round(float(winner_thr), 4),
        "held_out_30pct_test_metrics": winner_test_metrics,
        "train_70pct_internal_cv": train_cv_summary,
        "all_models_on_unseen_30pct_test": test_comparison,
        "train_subject_ids": sorted(str(s) for s in train_set),
        "test_subject_ids": sorted(str(s) for s in test_set),
    }
    RESULTS_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    out = train_and_evaluate_70_30(seed=42)
    print(json.dumps({k: v for k, v in out.items() if k not in {"train_subject_ids", "test_subject_ids"}}, indent=2))
