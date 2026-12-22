"""Focused tests for PneumoSense feature dimensions."""

import unittest
from pathlib import Path

import numpy as np

from src.preprocessing.handcrafted_features import (
    HANDCRAFTED_FEATURE_COUNT,
    MFCC_FEATURE_COUNT,
    TEMPORAL_SPECTRAL_FEATURE_COUNT,
    extract_handcrafted_features,
    extract_mfcc_features,
    extract_temporal_spectral_features,
)
from src.preprocessing.vggish_features import combine_features


class Phase3FeatureTests(unittest.TestCase):
    def setUp(self):
        sample_rate = 16000
        time = np.arange(sample_rate) / sample_rate
        self.samples = (
            0.5 * np.sin(2 * np.pi * 220 * time)
            + 0.05 * np.random.default_rng(11).normal(size=time.size)
        ).astype(np.float32)
        self.sample_rate = sample_rate

    def test_mfcc_dimension(self):
        features = extract_mfcc_features(self.samples, self.sample_rate)
        self.assertEqual(features.size, MFCC_FEATURE_COUNT)
        self.assertEqual(features.size, 78)

    def test_temporal_spectral_dimension(self):
        features = extract_temporal_spectral_features(self.samples, self.sample_rate)
        self.assertEqual(features.size, TEMPORAL_SPECTRAL_FEATURE_COUNT)
        self.assertEqual(features.size, 30)

    def test_handcrafted_dimension(self):
        features = extract_handcrafted_features(self.samples, self.sample_rate)
        self.assertEqual(features.size, HANDCRAFTED_FEATURE_COUNT)
        self.assertEqual(features.size, 108)

    def test_feature_configuration_dimensions(self):
        vggish = np.zeros(128, dtype=np.float32)
        handcrafted = np.zeros(108, dtype=np.float32)
        self.assertEqual(combine_features("vggish", vggish, handcrafted).size, 128)
        self.assertEqual(combine_features("handcrafted", vggish, handcrafted).size, 108)
        self.assertEqual(combine_features("combined", vggish, handcrafted).size, 236)

    def test_vggish_checkpoint_marker_and_real_p1_embedding(self):
        project_root = Path(__file__).resolve().parents[1]
        marker = project_root / "artifacts" / "vggish" / "checkpoint_info.json"
        if not marker.exists():
            self.skipTest("Verified VGGish checkpoint has not been loaded yet")

        import json
        import numpy as np
        from src.preprocessing.audio_loader import preprocess_audio
        from src.preprocessing.vggish_features import extract_vggish_embedding

        recording = project_root / "dataset" / "pneumonia" / "P1.mp3"
        samples, sample_rate = preprocess_audio(recording)
        embedding = extract_vggish_embedding(
            samples,
            sample_rate,
            project_root / "artifacts" / "vggish",
        )
        self.assertEqual(embedding.size, 128)
        self.assertTrue(np.isfinite(embedding).all())
        checkpoint_info = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(checkpoint_info["embedding_dimensions"], 128)


if __name__ == "__main__":
    unittest.main()
