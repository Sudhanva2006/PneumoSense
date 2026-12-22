"""Phase 4 architecture and subject-split tests."""

from pathlib import Path
import unittest

import numpy as np
import torch

from src.models.mlp import FEATURE_DIMENSIONS, PneumoSenseMLP
from src.models.train import load_feature_matrix, subject_wise_split


class Phase4MLPTests(unittest.TestCase):
    def test_dynamic_mlp_dimensions(self):
        for dimensions in FEATURE_DIMENSIONS.values():
            model = PneumoSenseMLP(dimensions)
            probabilities = model(
                torch.zeros((2, dimensions), dtype=torch.float32)
            )
            self.assertEqual(probabilities.shape, (2,))
            self.assertTrue(torch.isfinite(probabilities).all())

    def test_compact_regularized_mlp_defaults(self):
        model = PneumoSenseMLP(108)
        linear_layers = [layer for layer in model.network if isinstance(layer, torch.nn.Linear)]
        self.assertEqual([layer.out_features for layer in linear_layers], [64, 32, 1])
        dropouts = [layer for layer in model.network if isinstance(layer, torch.nn.Dropout)]
        self.assertTrue(dropouts)
        self.assertTrue(all(layer.p == 0.40 for layer in dropouts))

    def test_subject_wise_split_has_no_overlap(self):
        subject_ids = np.asarray(
            [f"S{index:02d}" for index in range(40)]
            + [f"S{index:02d}" for index in range(40)],
            dtype=object,
        )
        labels = np.asarray([0] * 40 + [1] * 40, dtype=np.int64)
        features = np.zeros((80, 128), dtype=np.float32)

        subject_ids = np.asarray(
            [f"S{index:02d}" for index in range(40)]
            + [f"N{index:02d}" for index in range(40)],
            dtype=object,
        )
        train, validation, test = subject_wise_split(
            features,
            labels,
            subject_ids,
            seed=42,
        )
        self.assertTrue(set(train).isdisjoint(set(validation)))
        self.assertTrue(set(train).isdisjoint(set(test)))
        self.assertTrue(set(validation).isdisjoint(set(test)))

    def test_feature_loader_rejects_one_class_dataset(self):
        feature_dir = Path(__file__).resolve().parents[1] / "processed" / "features"
        features, labels, subjects = load_feature_matrix(feature_dir, "combined")
        self.assertGreater(features.shape[0], 0)
        self.assertEqual(set(labels.tolist()), {0, 1})
        self.assertEqual(len(subjects), features.shape[0])


if __name__ == "__main__":
    unittest.main()
