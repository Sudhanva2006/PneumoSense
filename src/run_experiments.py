"""PneumoSense subject-wise cross-validation and limited-data benchmarks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import calculate_binary_metrics
from src.evaluation.visualizations import (
    save_confusion_matrix,
    save_learning_curves,
    save_metrics_benchmark,
    save_roc_curve,
    save_training_history,
)
from src.models.baselines import make_random_forest, make_svm
from src.models.train import (
    load_feature_matrix,
    save_training_artifacts,
    train_mlp,
)


FEATURE_CONFIGURATIONS = ("handcrafted", "vggish", "combined")
TRAINING_PROPORTIONS = (0.10, 0.25, 0.50, 1.00)
LEARNING_SEEDS = tuple(range(10))


def indices_for_subjects(subject_ids, selected_subjects) -> np.ndarray:
    selected = set(str(subject) for subject in selected_subjects)
    return np.asarray(
        [index for index, subject in enumerate(subject_ids) if str(subject) in selected],
        dtype=np.int64,
    )


def split_subjects_for_fold(subject_ids, labels, train_subject_ids, seed):
    unique = pd.DataFrame(
        {"subject_id": subject_ids, "label": labels}
    ).drop_duplicates("subject_id")
    selected = unique["subject_id"].isin(train_subject_ids)
    frame = unique[selected]
    subjects = frame["subject_id"].to_numpy()
    subject_labels = frame["label"].to_numpy()
    rng = np.random.default_rng(seed)
    validation_subjects = []
    for label in (0, 1):
        candidates = subjects[subject_labels == label]
        count = max(1, int(round(len(candidates) * 0.15)))
        chosen = rng.choice(candidates, size=count, replace=False)
        validation_subjects.extend(str(subject) for subject in chosen)
    validation_set = set(validation_subjects)
    train_set = set(str(subject) for subject in subjects) - validation_set
    if not train_set or not validation_set:
        raise RuntimeError("Subject-wise validation split is empty")
    return train_set, validation_set


def subsample_training_subjects(subject_ids, labels, train_subject_ids, proportion, seed):
    frame = pd.DataFrame(
        {"subject_id": subject_ids, "label": labels}
    ).drop_duplicates("subject_id")
    frame = frame[frame["subject_id"].isin(train_subject_ids)]
    rng = np.random.default_rng(seed)
    selected = set()
    for label in (0, 1):
        candidates = frame.loc[frame["label"] == label, "subject_id"].to_numpy()
        if candidates.size == 0:
            continue
        count = max(1, int(round(candidates.size * proportion)))
        count = min(count, candidates.size)
        chosen = rng.choice(candidates, size=count, replace=False)
        selected.update(str(subject) for subject in chosen)
    return selected


def metric_row(labels, probabilities, threshold, **metadata):
    metrics = calculate_binary_metrics(labels, probabilities, threshold=threshold)
    return {
        **metadata,
        "threshold": float(threshold),
        "accuracy": metrics.accuracy,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "sensitivity": metrics.sensitivity,
        "specificity": metrics.specificity,
        "f1_score": metrics.f1_score,
        "roc_auc": metrics.roc_auc,
        "confusion_matrix": json.dumps(metrics.confusion_matrix),
    }


def aggregate_cv_rows(rows):
    frame = pd.DataFrame(rows)
    return (
        frame.groupby(["feature_configuration", "classifier"], as_index=False)
        .agg(
            {
                "accuracy": "mean",
                "precision": "mean",
                "recall": "mean",
                "sensitivity": "mean",
                "specificity": "mean",
                "f1_score": "mean",
                "roc_auc": "mean",
            }
        )
    )


def run_experiments(project_root: str | Path) -> dict:
    project_root = Path(project_root)
    feature_dir = project_root / "processed" / "features"
    log_dir = project_root / "experiments" / "training_logs"
    plot_dir = project_root / "experiments" / "plots"
    log_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    try:
        combined, labels, subjects = load_feature_matrix(feature_dir, "combined")
    except ValueError as exc:
        report = {
            "status": "blocked",
            "reason": str(exc),
            "experiments_run": 0,
            "metrics_generated": False,
        }
        (log_dir / "experiment_status.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )
        return report

    cv_rows = []
    learning_rows = []
    best_mlp = None
    best_scaler = None
    best_history = None
    best_feature_configuration = None
    best_threshold = 0.50
    best_mean_auc = float("-inf")

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    for feature_configuration in FEATURE_CONFIGURATIONS:
        features, labels, subjects = load_feature_matrix(feature_dir, feature_configuration)
        fold_metrics = []
        for fold, (train_indices, test_indices) in enumerate(
            sgkf.split(features, labels, subjects)
        ):
            train_subject_ids = set(subjects[train_indices])
            validation_subject_ids, validation_ids = split_cv_validation_subjects(
                subjects,
                labels,
                train_subject_ids,
                seed=42 + fold,
            )
            validation_indices = indices_for_subjects(subjects, validation_ids)
            training_ids = set(str(subject) for subject in train_subject_ids) - set(validation_ids)
            train_indices = indices_for_subjects(subjects, training_ids)
            mlp, scaler, history, threshold = train_mlp(
                features,
                labels,
                train_indices,
                validation_indices,
                feature_configuration=feature_configuration,
                seed=42 + fold,
                epochs=120,
                patience=15,
                return_threshold=True,
            )
            test_features = scaler.transform(features[test_indices])
            mlp.eval()
            with torch.inference_mode():
                probabilities = mlp(
                    torch.as_tensor(test_features, dtype=torch.float32)
                ).numpy()
            row = metric_row(
                labels[test_indices],
                probabilities,
                threshold,
                feature_configuration=feature_configuration,
                classifier="MLP",
                fold=fold,
            )
            cv_rows.append(row)
            fold_metrics.append(row)

            fold_auc = row["roc_auc"]
            if fold_auc > best_mean_auc:
                best_mean_auc = fold_auc
                best_mlp = mlp
                best_scaler = scaler
                best_history = history
                best_feature_configuration = feature_configuration
                best_threshold = threshold

            save_training_history(
                history,
                plot_dir / f"{feature_configuration}_mlp_fold{fold + 1}_history.png",
            )

        for baseline_name, baseline_factory in (
            ("SVM", make_svm),
            ("RandomForest", make_random_forest),
        ):
            for fold, (train_indices, test_indices) in enumerate(
                sgkf.split(features, labels, subjects)
            ):
                train_subject_ids = set(subjects[train_indices])
                _, validation_ids = split_cv_validation_subjects(
                    subjects,
                    labels,
                    train_subject_ids,
                    seed=42 + fold,
                )
                training_ids = set(str(subject) for subject in train_subject_ids) - set(validation_ids)
                train_indices = indices_for_subjects(subjects, training_ids)
                scaler = StandardScaler()
                train_scaled = scaler.fit_transform(features[train_indices])
                test_scaled = scaler.transform(features[test_indices])
                classifier = baseline_factory()
                classifier.fit(train_scaled, labels[train_indices])
                probabilities = classifier.predict_proba(test_scaled)[:, 1]
                cv_rows.append(
                    metric_row(
                        labels[test_indices],
                        probabilities,
                        0.50,
                        feature_configuration=feature_configuration,
                        classifier=baseline_name,
                        fold=fold,
                    )
                )

    combined_features, combined_labels, combined_subjects = load_feature_matrix(
        feature_dir,
        "combined",
    )
    handcrafted_features, _, _ = load_feature_matrix(feature_dir, "handcrafted")

    for seed in LEARNING_SEEDS:
        for fold, (test_train_indices, test_indices) in enumerate(
            sgkf.split(combined_features, combined_labels, combined_subjects)
        ):
            del test_train_indices
            test_subject_ids = set(combined_subjects[test_indices])
            train_subject_ids = set(combined_subjects) - test_subject_ids

            train_subject_ids, validation_subject_ids = split_subjects_for_fold(
                combined_subjects,
                combined_labels,
                train_subject_ids,
                seed=seed + fold,
            )

            for proportion in TRAINING_PROPORTIONS:
                sampled_subject_ids = subsample_training_subjects(
                    combined_subjects,
                    combined_labels,
                    train_subject_ids,
                    proportion,
                    seed=seed,
                )
                train_indices = indices_for_subjects(combined_subjects, sampled_subject_ids)
                validation_indices = indices_for_subjects(
                    combined_subjects,
                    validation_subject_ids,
                )

                scaler = StandardScaler()
                train_scaled = scaler.fit_transform(handcrafted_features[train_indices])
                validation_scaled = scaler.transform(handcrafted_features[validation_indices])
                test_scaled = scaler.transform(handcrafted_features[test_indices])
                svm = make_svm(seed=seed)
                svm.fit(train_scaled, combined_labels[train_indices])
                svm_probabilities = svm.predict_proba(test_scaled)[:, 1]
                learning_rows.append(
                    metric_row(
                        combined_labels[test_indices],
                        svm_probabilities,
                        0.50,
                        seed=seed,
                        fold=fold,
                        training_proportion=proportion,
                        regime="Acoustic_Baseline_SVM",
                    )
                )

                mlp_configurations = (
                    ("VGGish_MLP_Unaugmented", False),
                    ("VGGish_MLP_SpecAugment", True),
                )
                for regime, spec_augment in mlp_configurations:
                    mlp, mlp_scaler, _, threshold = train_mlp(
                        combined_features,
                        combined_labels,
                        train_indices,
                        validation_indices,
                        feature_configuration="combined",
                        seed=seed,
                        epochs=50,
                        patience=8,
                        spec_augment=spec_augment,
                        return_threshold=True,
                    )
                    mlp_test = mlp_scaler.transform(combined_features[test_indices])
                    mlp.eval()
                    with torch.inference_mode():
                        probabilities = mlp(
                            torch.as_tensor(mlp_test, dtype=torch.float32)
                        ).numpy()
                    learning_rows.append(
                        metric_row(
                            combined_labels[test_indices],
                            probabilities,
                            threshold,
                            seed=seed,
                            fold=fold,
                            training_proportion=proportion,
                            regime=regime,
                        )
                    )

    learning_frame = pd.DataFrame(learning_rows)
    learning_frame.to_csv(log_dir / "learning_curve_results.csv", index=False)

    cv_summary = aggregate_cv_rows(cv_rows)
    learning_summary = (
        learning_frame.loc[learning_frame["training_proportion"] == 1.00]
        .groupby("regime", as_index=False)
        .agg(
            {
                "accuracy": "mean",
                "precision": "mean",
                "recall": "mean",
                "sensitivity": "mean",
                "specificity": "mean",
                "f1_score": "mean",
                "roc_auc": "mean",
            }
        )
    )
    learning_summary.insert(
        0,
        "feature_configuration",
        learning_summary["regime"].map(
            {
                "Acoustic_Baseline_SVM": "handcrafted",
                "VGGish_MLP_Unaugmented": "combined",
                "VGGish_MLP_SpecAugment": "combined",
            }
        ),
    )
    learning_summary.insert(1, "classifier", learning_summary.pop("regime"))

    cv_output = cv_summary.copy()
    cv_output["evaluation"] = "5-fold_subject_wise_cv"
    learning_output = learning_summary.copy()
    learning_output["evaluation"] = "100_percent_multi_seed"
    summary = pd.concat([cv_output, learning_output], ignore_index=True, sort=False)
    summary.to_csv(log_dir / "experiment_results.csv", index=False)

    if best_mlp is None or best_scaler is None or best_history is None:
        raise RuntimeError("No trained MLP artifact was produced")
    save_training_artifacts(
        project_root,
        best_mlp,
        best_scaler,
        best_feature_configuration,
        best_history,
        threshold=best_threshold,
    )

    save_learning_curves(
        learning_rows,
        plot_dir / "learning_curves_auc.png",
    )
    save_metrics_benchmark(
        learning_rows,
        plot_dir / "metrics_benchmark.png",
    )

    report = {
        "status": "completed",
        "experiments_run": len(cv_rows) + len(learning_rows),
        "metrics_generated": True,
        "calibrated_threshold": best_threshold,
        "best_feature_configuration": best_feature_configuration,
    }
    (log_dir / "experiment_status.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report


def split_cv_validation_subjects(subject_ids, labels, train_subject_ids, seed):
    frame = pd.DataFrame(
        {"subject_id": subject_ids, "label": labels}
    ).drop_duplicates("subject_id")
    frame = frame[frame["subject_id"].isin(train_subject_ids)]
    rng = np.random.default_rng(seed)
    selected = set()
    for label in (0, 1):
        candidates = frame.loc[frame["label"] == label, "subject_id"].to_numpy()
        count = max(1, int(round(len(candidates) * 0.15)))
        count = min(count, len(candidates))
        chosen = rng.choice(candidates, size=count, replace=False)
        selected.update(str(subject) for subject in chosen)
    return selected, selected


if __name__ == "__main__":
    print(json.dumps(run_experiments(PROJECT_ROOT), indent=2))
