"""Phase 6 dashboard and local-history tests."""

from pathlib import Path
import tempfile
import unittest

import pandas as pd
import numpy as np

from app.components import history_path, render_waveform
from app.app import count_dataset, model_artifacts_available


class Phase6AppTests(unittest.TestCase):
    def test_dataset_counts(self):
        total, pneumonia, non_pneumonia = count_dataset()
        self.assertEqual(total, 173)
        self.assertEqual(pneumonia, 82)
        self.assertEqual(non_pneumonia, 91)

    def test_model_artifacts_are_gated(self):
        self.assertIsInstance(model_artifacts_available(), bool)

    def test_history_file_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = history_path(root)
            self.assertTrue(path.exists())
            history = pd.read_csv(path)
            self.assertEqual(history.shape[0], 0)

    def test_waveform_helper_accepts_decoded_audio(self):
        samples = np.sin(np.linspace(0.0, 2.0 * np.pi, 16000))
        self.assertIsNone(render_waveform(samples, 16000))


if __name__ == "__main__":
    unittest.main()
