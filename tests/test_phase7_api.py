"""Phase 7 FastAPI backend and telemetry pipeline tests."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from fastapi import HTTPException
import numpy as np
import soundfile as sf

from api import (
    _run_analysis_pipeline,
    get_benchmarks,
    get_curated_cases,
    health_check,
    stream_case_audio,
)


class Phase7ApiTests(unittest.TestCase):
    def test_health_endpoint_reports_calibrated_model(self):
        payload = health_check()
        self.assertEqual(payload["status"], "online")
        self.assertTrue(payload["model_loaded"])
        self.assertEqual(payload["architecture"], "MLP [64, 32]")
        self.assertAlmostEqual(payload["calibrated_threshold"], 0.4687, places=4)
        self.assertEqual(payload["dataset_counts"]["pneumonia"], 82)
        self.assertEqual(payload["dataset_counts"]["non_pneumonia"], 91)

    def test_curated_cases_returns_balanced_twelve(self):
        payload = get_curated_cases()
        self.assertEqual(payload["count"], 12)
        cases = payload["cases"]
        pneumonia = [c for c in cases if c["label"] == "pneumonia"]
        non_pneumonia = [c for c in cases if c["label"] == "non_pneumonia"]
        self.assertEqual(len(pneumonia), 6)
        self.assertEqual(len(non_pneumonia), 6)

    def test_audio_stream_validates_label_and_returns_file(self):
        response = stream_case_audio("pneumonia", "P1.mp3")
        self.assertTrue(Path(response.path).exists())
        with self.assertRaises(HTTPException) as ctx:
            stream_case_audio("invalid_folder", "P1.mp3")
        self.assertEqual(ctx.exception.status_code, 400)

    def test_analyze_pipeline_on_real_cases_and_wav_upload(self):
        project_root = Path(__file__).resolve().parents[1]
        p1_result = _run_analysis_pipeline(
            project_root / "dataset" / "pneumonia" / "P1.mp3",
            ground_truth={
                "subject_id": "P1",
                "true_label": "Pneumonia",
                "binary_label": 1,
            },
        )
        self.assertEqual(len(p1_result["raw_waveform"]), 300)
        self.assertEqual(len(p1_result["denoised_waveform"]), 300)
        self.assertEqual(len(p1_result["spectrogram_matrix"]), 48)
        self.assertEqual(len(p1_result["spectrogram_matrix"][0]), 96)
        self.assertGreater(p1_result["segment_bounds"]["duration_ms"], 0.0)
        self.assertAlmostEqual(
            p1_result["prediction"]["threshold"], 0.4687, places=4
        )
        self.assertEqual(
            p1_result["prediction"]["predicted_class"],
            "Pneumonia Risk Detected",
        )
        self.assertTrue(
            p1_result["prediction"]["ground_truth"]["matches_ground_truth"]
        )

        # Synthetic WAV upload verification
        sr = 16000
        t = np.linspace(0.0, 1.0, sr, endpoint=False)
        wave = (
            0.4 * np.sin(2.0 * np.pi * 600.0 * t)
            * np.exp(-((t - 0.5) / 0.12) ** 2)
        ).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp_dir:
            wav_path = Path(tmp_dir) / "probe.wav"
            sf.write(wav_path, wave, sr)
            wav_result = _run_analysis_pipeline(wav_path, is_live_upload=True)
            self.assertEqual(len(wav_result["raw_waveform"]), 300)
            self.assertLess(wav_result["segment_bounds"]["duration_ms"], 850.0)
            self.assertIn("dominant_frequency_hz", wav_result["acoustic_biomarkers"])

    def test_benchmarks_endpoint_returns_curves_and_calibration(self):
        payload = get_benchmarks()
        self.assertGreaterEqual(len(payload["cv_benchmarks"]), 9)
        self.assertEqual(payload["proportions"], [0.1, 0.25, 0.5, 1.0])
        self.assertIn("VGGish_MLP_SpecAugment", payload["learning_curves"])
        self.assertEqual(
            payload["calibration_comparison"]["uncalibrated"]["sensitivity_pct"],
            25.0,
        )
        self.assertAlmostEqual(
            payload["calibration_comparison"]["calibrated"]["sensitivity_pct"],
            51.18,
            places=2,
        )


if __name__ == "__main__":
    unittest.main()
