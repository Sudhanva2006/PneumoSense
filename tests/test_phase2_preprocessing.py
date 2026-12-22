"""Focused tests for the Phase 2 preprocessing pipeline."""

from pathlib import Path
import unittest

import numpy as np

from src.preprocessing.audio_loader import (
    normalize_audio,
    preprocess_audio,
    validate_audio_path,
)
from src.preprocessing.noise_reduction import spectral_noise_reduction
from src.preprocessing.segmentation import detect_segments


class Phase2PreprocessingTests(unittest.TestCase):
    def test_validation_rejects_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            validate_audio_path("missing.wav")

    def test_normalization_peak_is_one(self):
        normalized = normalize_audio(np.array([0.25, -0.5, 0.0], dtype=np.float32))
        self.assertAlmostEqual(float(np.max(np.abs(normalized))), 1.0)

    def test_synthetic_noise_reduction_and_segmentation(self):
        sample_rate = 16000
        time = np.arange(sample_rate * 2) / sample_rate
        cough = np.zeros_like(time)
        cough[0:800] = 0.08
        cough[6400:8000] = 0.9
        cough += np.random.default_rng(7).normal(0.0, 0.01, cough.size)
        reduced = spectral_noise_reduction(cough.astype(np.float32), sample_rate)
        segments = detect_segments(reduced, sample_rate)
        self.assertTrue(len(segments) >= 1)
        self.assertTrue(all(segment.end_seconds >= segment.start_seconds for segment in segments))
        self.assertTrue(np.isfinite(reduced).all())

    def test_real_dataset_recording(self):
        recording = (
            Path(__file__).resolve().parents[1]
            / "dataset"
            / "pneumonia"
            / "P1.mp3"
        )
        samples, sample_rate = preprocess_audio(recording)
        segments = detect_segments(samples, sample_rate)
        self.assertEqual(sample_rate, 16000)
        self.assertGreater(samples.size, 0)
        self.assertTrue(np.isfinite(samples).all())
        self.assertGreater(len(segments), 0)


if __name__ == "__main__":
    unittest.main()
