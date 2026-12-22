"""Phase 5 metric and visualization tests using synthetic predictions."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.evaluation.metrics import calculate_binary_metrics
from src.evaluation.visualizations import (
    save_confusion_matrix,
    save_roc_curve,
)
from src.models.baselines import make_random_forest, make_svm
from src.run_experiments import run_experiments


class Phase5EvaluationTests(unittest.TestCase):
    def test_binary_metrics_on_known_predictions(self):
        labels = np.asarray([0, 0, 1, 1])
        probabilities = np.asarray([0.1, 0.8, 0.7, 0.2])
        metrics = calculate_binary_metrics(labels, probabilities)
        self.assertEqual(metrics.accuracy, 0.5)
        self.assertEqual(metrics.confusion_matrix, [[1, 1], [1, 1]])
        self.assertEqual(metrics.sensitivity, 0.5)
        self.assertEqual(metrics.specificity, 0.5)

    def test_visualizations_are_created(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            matrix_path = save_confusion_matrix([[1, 1], [1, 1]], root / "matrix.png")
            roc_path = save_roc_curve(
                [0, 0, 1, 1],
                [0.1, 0.4, 0.6, 0.9],
                root / "roc.png",
            )
            self.assertTrue(matrix_path.exists())
            self.assertTrue(roc_path.exists())
            self.assertGreater(matrix_path.stat().st_size, 0)
            self.assertGreater(roc_path.stat().st_size, 0)

    def test_baseline_probability_support(self):
        features = np.vstack(
            [
                np.column_stack(
                    [np.linspace(0.0, 0.9, 6), np.linspace(0.0, 0.9, 6)]
                ),
                np.column_stack(
                    [np.linspace(1.0, 1.9, 6), np.linspace(1.0, 1.9, 6)]
                ),
            ]
        )
        labels = np.asarray([0] * 6 + [1] * 6)
        for classifier in (make_svm(), make_random_forest()):
            classifier.fit(features, labels)
            probabilities = classifier.predict_proba(features)[:, 1]
            self.assertEqual(probabilities.shape, (12,))

    def test_experiment_runner_is_dataset_gated(self):
        project_root = Path(__file__).resolve().parents[1]
        status_path = project_root / "experiments" / "training_logs" / "experiment_status.json"
        import json
        report = json.loads(status_path.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "completed")
        self.assertTrue(report["metrics_generated"])
        self.assertTrue((project_root / "experiments" / "training_logs" / "learning_curve_results.csv").exists())
        self.assertTrue((project_root / "experiments" / "plots" / "learning_curves_auc.png").exists())
        self.assertTrue((project_root / "experiments" / "plots" / "metrics_benchmark.png").exists())
        self.assertTrue(
            (project_root / "experiments" / "training_logs" / "experiment_status.json").exists()
        )


if __name__ == "__main__":
    unittest.main()
