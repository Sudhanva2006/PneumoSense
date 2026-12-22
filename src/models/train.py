"""Train and reproduce the PneumoSense PyTorch MLP."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .mlp import FEATURE_DIMENSIONS, PneumoSenseMLP


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_optimal_threshold(labels, probabilities) -> tuple[float, float]:
    """Find a clamped Youden-J threshold for validation probabilities."""
    true = np.asarray(labels).reshape(-1)
    scores = np.asarray(probabilities).reshape(-1)
    if true.size == 0 or scores.size != true.size:
        raise ValueError("Threshold labels and probabilities must be aligned")
    if np.unique(true).size != 2:
        raise ValueError("Threshold calibration requires both binary classes")
    false_positive, true_positive, thresholds = roc_curve(true, scores)
    youden = true_positive - false_positive
    threshold = float(thresholds[int(np.argmax(youden))])
    threshold = float(np.clip(threshold, 0.30, 0.70))
    return threshold, float(np.max(youden))


def load_feature_matrix(feature_dir: str | Path, feature_configuration: str):
    feature_dir = Path(feature_dir)
    feature_rows = []
    labels = []
    subject_ids = []

    for archive_path in sorted(feature_dir.glob("*.npz")):
        with np.load(archive_path, allow_pickle=False) as archive:
            if feature_configuration not in archive:
                raise KeyError(
                    f"{feature_configuration} is absent from {archive_path.name}"
                )
            features = np.asarray(
                archive[feature_configuration], dtype=np.float32
            ).reshape(-1)
            expected = FEATURE_DIMENSIONS[feature_configuration]
            if features.size != expected:
                raise ValueError(
                    f"{archive_path.name}: expected {expected} features, got {features.size}"
                )
            feature_rows.append(features)
            labels.append(int(archive["binary_label"]))
            subject_ids.append(str(archive["subject_id"]))

    if not feature_rows:
        raise ValueError(f"No NPZ feature archives found in {feature_dir}")

    labels_array = np.asarray(labels, dtype=np.int64)
    if np.unique(labels_array).size != 2:
        raise ValueError(
            "Binary MLP training requires both Pneumonia and Non-Pneumonia "
            f"subjects; observed labels: {np.unique(labels_array).tolist()}"
        )
    return (
        np.vstack(feature_rows).astype(np.float32),
        labels_array,
        np.asarray(subject_ids),
    )


def subject_wise_split(
    features,
    labels,
    subject_ids,
    *,
    seed: int = 42,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
):
    del features
    if not 0 < train_ratio < 1 or not 0 < validation_ratio < 1:
        raise ValueError("train_ratio and validation_ratio must be between zero and one")
    if train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio plus validation_ratio must be below one")

    subject_frame = pd.DataFrame(
        {"subject_id": subject_ids, "label": labels}
    ).drop_duplicates("subject_id")
    if subject_frame["label"].nunique() != 2:
        raise ValueError("Subject-wise splitting requires both binary classes")

    subject_subjects = subject_frame["subject_id"].to_numpy()
    subject_labels = subject_frame["label"].to_numpy()
    test_size = 1.0 - train_ratio - validation_ratio

    train_validation_subjects, test_subjects = train_test_split(
        subject_subjects,
        test_size=test_size,
        random_state=seed,
        stratify=subject_labels,
    )
    test_set = set(test_subjects)

    train_validation_mask = subject_frame["subject_id"].isin(train_validation_subjects)
    train_validation_frame = subject_frame[train_validation_mask]
    remaining_validation_fraction = validation_ratio / (train_ratio + validation_ratio)
    train_subjects, validation_subjects = train_test_split(
        train_validation_frame["subject_id"].to_numpy(),
        test_size=remaining_validation_fraction,
        random_state=seed,
        stratify=train_validation_frame["label"].to_numpy(),
    )

    subject_to_indices = {}
    for index, subject_id in enumerate(subject_ids):
        subject_to_indices.setdefault(str(subject_id), []).append(index)

    def indices_for(subject_list):
        return np.asarray(
            sorted(
                index
                for subject_id in subject_list
                for index in subject_to_indices[str(subject_id)]
            ),
            dtype=np.int64,
        )

    train_indices = indices_for(train_subjects)
    validation_indices = indices_for(validation_subjects)
    test_indices = indices_for(test_set)
    if set(train_indices) & set(validation_indices):
        raise RuntimeError("Train and validation subjects overlap")
    if set(train_indices) & set(test_indices):
        raise RuntimeError("Train and test subjects overlap")
    if set(validation_indices) & set(test_indices):
        raise RuntimeError("Validation and test subjects overlap")
    return train_indices, validation_indices, test_indices


def train_mlp(
    features,
    labels,
    train_indices,
    validation_indices,
    *,
    feature_configuration: str,
    seed: int = 42,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    epochs: int = 200,
    patience: int = 20,
    weight_decay: float = 1e-3,
    spec_augment: bool = False,
    return_threshold: bool = False,
):
    set_seed(seed)
    if len(train_indices) == 0 or len(validation_indices) == 0:
        raise ValueError("Training and validation splits must be non-empty")

    scaler = StandardScaler()
    train_features = scaler.fit_transform(features[train_indices])
    validation_features = scaler.transform(features[validation_indices])
    train_labels = labels[train_indices].astype(np.float32)
    validation_labels = labels[validation_indices].astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PneumoSenseMLP(FEATURE_DIMENSIONS[feature_configuration]).to(device)
    criterion = nn.BCELoss(reduction="none")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    num_positive = int(np.sum(train_labels))
    num_negative = int(train_labels.size - num_positive)
    pos_weight = num_negative / max(num_positive, 1)
    sample_weights = np.where(
        train_labels == 1.0,
        pos_weight,
        1.0,
    ).astype(np.float32)
    train_loader = DataLoader(
        TensorDataset(
            torch.as_tensor(train_features, dtype=torch.float32),
            torch.as_tensor(train_labels, dtype=torch.float32),
            torch.as_tensor(sample_weights, dtype=torch.float32),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    validation_tensor = torch.as_tensor(validation_features, dtype=torch.float32)
    validation_label_tensor = torch.as_tensor(validation_labels, dtype=torch.float32)

    history = []
    best_validation_loss = float("inf")
    stale_epochs = 0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(epochs):
        model.train()
        train_loss_total = 0.0
        train_correct = 0
        train_count = 0
        for batch_features, batch_labels, batch_weights in train_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            batch_weights = batch_weights.to(device)
            if spec_augment:
                augmented = batch_features.clone()
                for row in range(augmented.size(0)):
                    if torch.rand(1).item() < 0.75:
                        dimension = augmented.size(1)
                        block_size = max(1, int(dimension * torch.empty(1).uniform_(0.05, 0.20).item()))
                        start = int(torch.randint(0, max(1, dimension - block_size + 1), (1,)).item())
                        augmented[row, start:start + block_size] = 0.0
                augmented = augmented + torch.randn_like(augmented) * 0.02
                batch_features = augmented
            optimizer.zero_grad(set_to_none=True)
            probabilities = model(batch_features)
            loss = torch.mean(
                criterion(probabilities, batch_labels) * batch_weights
            )
            loss.backward()
            optimizer.step()
            train_loss_total += float(loss.item()) * batch_labels.size(0)
            train_correct += int(
                ((probabilities.detach() >= 0.5).float() == batch_labels).sum().item()
            )
            train_count += batch_labels.size(0)

        model.eval()
        with torch.inference_mode():
            validation_probabilities = model(validation_tensor.to(device)).cpu()
            validation_loss = float(
                torch.mean(
                    criterion(validation_probabilities, validation_label_tensor)
                ).item()
            )
            validation_correct = int(
                (
                    (validation_probabilities >= 0.5).numpy()
                    == validation_labels
                ).sum()
            )

        train_loss = train_loss_total / train_count
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "train_accuracy": train_correct / train_count,
                "validation_accuracy": validation_correct / len(validation_indices),
            }
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        validation_probabilities = model(
            validation_tensor
        ).numpy()
    threshold, _ = find_optimal_threshold(
        validation_labels,
        validation_probabilities,
    )
    if return_threshold:
        return model.cpu(), scaler, history, threshold
    return model.cpu(), scaler, history


def save_training_artifacts(
    project_root: str | Path,
    model,
    scaler,
    feature_configuration: str,
    history,
    threshold: float = 0.50,
) -> None:
    project_root = Path(project_root)
    artifact_dir = project_root / "artifacts"
    log_dir = project_root / "experiments" / "training_logs"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    threshold = float(np.clip(threshold, 0.30, 0.70))

    torch.save(model.state_dict(), artifact_dir / "pneumosense_mlp.pt")
    joblib.dump(scaler, artifact_dir / "pneumosense_scaler.joblib")
    (artifact_dir / "pneumosense_config.json").write_text(
        json.dumps(
            {
                "feature_configuration": feature_configuration,
                "input_dimensions": FEATURE_DIMENSIONS[feature_configuration],
                "model_type": "PneumoSenseMLP",
                "output": "binary_probability",
                "threshold": threshold,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    pd.DataFrame(history).to_csv(
        log_dir / "mlp_training_history.csv",
        index=False,
    )