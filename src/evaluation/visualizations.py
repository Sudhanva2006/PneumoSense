"""Matplotlib visualizations for real PneumoSense evaluation outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve


def save_training_history(history, output_path: str | Path) -> Path:
    if not history:
        raise ValueError("Training history is empty")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Training")
    axes[0].plot(epochs, [row["validation_loss"] for row in history], label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, [row["train_accuracy"] for row in history], label="Training")
    axes[1].plot(epochs, [row["validation_accuracy"] for row in history], label="Validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_confusion_matrix(matrix, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.asarray(matrix)
    fig, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], ["Non-Pneumonia", "Pneumonia"])
    axis.set_yticks([0, 1], ["Non-Pneumonia", "Pneumonia"])
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_roc_curve(labels, probabilities, output_path: str | Path) -> Path:
    labels = np.asarray(labels).reshape(-1)
    probabilities = np.asarray(probabilities).reshape(-1)
    if np.unique(labels).size != 2:
        raise ValueError("ROC curve requires both binary classes")
    false_positive, true_positive, _ = roc_curve(labels, probabilities)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(5, 4))
    axis.plot(false_positive, true_positive, label="PneumoSense")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
    axis.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curve")
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_comparison_bar(
    labels,
    values,
    title: str,
    y_label: str,
    output_path: str | Path,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.bar(labels, values, color="#4CA3A3")
    axis.set_title(title)
    axis.set_ylabel(y_label)
    axis.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_learning_curves(
    learning_results,
    output_path: str | Path,
) -> Path:
    import pandas as pd

    frame = pd.DataFrame(learning_results)
    proportions = (0.10, 0.25, 0.50, 1.00)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(9, 5.5), dpi=300)
    for regime, group in frame.groupby("regime"):
        means = []
        stds = []
        for proportion in proportions:
            values = group.loc[
                group["training_proportion"] == proportion,
                "roc_auc",
            ].dropna()
            means.append(float(values.mean()) if len(values) else 0.0)
            stds.append(float(values.std(ddof=1)) if len(values) > 1 else 0.0)
        means = np.asarray(means)
        stds = np.asarray(stds)
        axis.plot(
            np.asarray(proportions) * 100,
            means,
            marker="o",
            linewidth=2,
            label=regime,
        )
        axis.fill_between(
            np.asarray(proportions) * 100,
            np.maximum(means - stds, 0),
            np.minimum(means + stds, 1),
            alpha=0.18,
        )
    axis.set_xticks([10, 25, 50, 100])
    axis.set_xlabel("Training Data (%)")
    axis.set_ylabel("ROC-AUC")
    axis.set_ylim(0, 1)
    axis.set_title("Limited-Data Learning Curves")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def save_metrics_benchmark(
    learning_results,
    output_path: str | Path,
) -> Path:
    import pandas as pd

    frame = pd.DataFrame(learning_results)
    frame = frame.loc[frame["training_proportion"] == 1.00]
    metrics = ("accuracy", "sensitivity", "specificity", "f1_score", "roc_auc")
    labels = ("Accuracy", "Sensitivity", "Specificity", "F1-Score", "ROC-AUC")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    regimes = list(frame["regime"].drop_duplicates())
    x = np.arange(len(labels))
    width = 0.8 / max(len(regimes), 1)
    fig, axis = plt.subplots(figsize=(10, 6), dpi=300)
    for index, regime in enumerate(regimes):
        values = [
            float(frame.loc[frame["regime"] == regime, metric].mean())
            for metric in metrics
        ]
        axis.bar(
            x + (index - (len(regimes) - 1) / 2) * width,
            values,
            width,
            label=regime,
        )
    axis.set_xticks(x, labels)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.set_title("100% Training Data Benchmark")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path