"""Phase 8 acoustic physics, LPC vocal-tract gate & physics-ensemble API tests."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from api import _run_analysis_pipeline, get_benchmarks, health_check
from src.preprocessing.acoustic_physics import (
    compute_tkeo,
    extract_acoustic_physics,
    segment_cough_phases_tkeo,
)
from src.train_physics_ensemble import _synthesize_quarter_wave_cough


class Phase8PhysicsTests(unittest.TestCase):
    def test_tkeo_3phase_segmentation_on_burst_waveform(self):
        sr = 16000
        t = np.linspace(0.0, 1.0, sr, endpoint=False)
        # Silence -> sharp explosive onset at 0.25s -> turbulent decay -> periodic tail
        onset = 0.25
        dt = np.maximum(0.0, t - onset)
        env = np.where(t >= onset, (1.0 - np.exp(-dt / 0.008)) * np.exp(-dt / 0.16), 0.0)
        rng = np.random.default_rng(123)
        burst = (0.75 * np.sin(2.0 * np.pi * 310.0 * t) + 0.25 * rng.normal(size=t.size)) * env
        burst = (burst / np.max(np.abs(burst))).astype(np.float32)

        psi = compute_tkeo(burst)
        self.assertEqual(psi.shape, burst.shape)
        self.assertGreater(float(np.max(np.abs(psi))), 0.0)

        phases = segment_cough_phases_tkeo(burst, sr)
        self.assertGreater(phases.explosive_ms, 15.0)
        self.assertGreater(phases.expiratory_ms, 40.0)
        self.assertGreaterEqual(phases.phase1_crest_factor, 1.0)
        self.assertGreater(phases.phase1_rise_time_ms, 0.0)
        self.assertEqual(len(phases.tkeo_envelope), 300)
        self.assertIn(phases.phase_confidence, {"high", "moderate", "fallback_full_segment"})

    def test_lpc_vtl_and_f0_distinguish_adult_vs_pediatric_quarter_wave_tubes(self):
        adult_wave = _synthesize_quarter_wave_cough(132.0, 16.5, seed=11)
        ped_wave = _synthesize_quarter_wave_cough(325.0, 10.2, seed=22)

        adult_res = extract_acoustic_physics(adult_wave, 16000)
        ped_res = extract_acoustic_physics(ped_wave, 16000)

        dg_adult = adult_res["domain_gate"]
        dg_ped = ped_res["domain_gate"]

        # Quarter-wave LPC vocal-tract length must clearly separate adult (~16.5 cm) vs pediatric (~10.2 cm)
        self.assertGreaterEqual(dg_adult["estimated_vtl_cm"], 14.5)
        self.assertLessEqual(dg_ped["estimated_vtl_cm"], 12.2)
        self.assertGreater(dg_adult["estimated_vtl_cm"], dg_ped["estimated_vtl_cm"] + 3.0)

        # Fundamental frequency F0 separation
        self.assertLess(dg_adult["f0_hz"], 185.0)
        self.assertGreater(dg_ped["f0_hz"], 250.0)
        self.assertEqual(dg_adult["status"], "ADULT_PROFILE")
        self.assertEqual(dg_ped["status"], "PEDIATRIC_PROFILE")

    def test_adult_cough_bypasses_pediatric_classifier_in_api(self):
        adult_wave = _synthesize_quarter_wave_cough(128.0, 16.8, seed=77)
        with tempfile.TemporaryDirectory() as tmp_dir:
            wav_path = Path(tmp_dir) / "adult_tube.wav"
            sf.write(wav_path, adult_wave, 16000)
            result = _run_analysis_pipeline(wav_path, is_live_upload=True)

        self.assertEqual(result["domain_gate"]["status"], "ADULT_PROFILE")
        self.assertTrue(result["prediction"]["domain_bypassed"])
        self.assertIsNotNone(result["prediction"]["bypassed_reason"])
        self.assertEqual(result["multimodal_triage"]["triage_level"], "out_of_domain")
        self.assertEqual(
            result["multimodal_triage"]["profile_code"], "ADULT_SYMPTOM_PROFILE"
        )
        self.assertTrue(result["multimodal_triage"]["pediatric_classifier_bypassed"])
        self.assertIn("Adult", result["physics_biomarkers"]["physics_summary"])

    def test_real_p1_and_b1_run_through_physics_ensemble_and_imci(self):
        project_root = Path(__file__).resolve().parents[1]

        p1 = _run_analysis_pipeline(
            project_root / "dataset" / "pneumonia" / "P1.mp3",
            ground_truth={
                "subject_id": "P1",
                "true_label": "Pneumonia",
                "binary_label": 1,
            },
            age_years=3.0,
            respiratory_rate=48,
            spo2_percent=90.5,
            temperature_c=38.8,
            chest_indrawing=True,
            model_choice="best_ensemble",
        )
        b1 = _run_analysis_pipeline(
            project_root / "dataset" / "non_pneumonia" / "B1.mp3",
            ground_truth={
                "subject_id": "B1",
                "true_label": "Non-Pneumonia / Bronchitis",
                "binary_label": 0,
            },
            age_years=4.0,
            respiratory_rate=24,
            spo2_percent=98.0,
            temperature_c=37.1,
            model_choice="rf",
        )

        for res in (p1, b1):
            self.assertIn("cough_phases", res)
            self.assertIn("domain_gate", res)
            self.assertIn("physics_biomarkers", res)
            self.assertIn("ensemble_votes", res["prediction"])
            self.assertIsNotNone(res["prediction"]["ensemble_votes"]["rf"])
            self.assertIsNotNone(res["prediction"]["ensemble_votes"]["svm"])
            self.assertIsNotNone(res["prediction"]["ensemble_votes"]["mlp"])
            self.assertIsNotNone(res["prediction"]["ensemble_votes"]["logistic"])

        self.assertEqual(p1["multimodal_triage"]["triage_level"], "high")
        self.assertEqual(b1["multimodal_triage"]["triage_level"], "low")
        self.assertIn("RandomForest", b1["prediction"]["active_model"])

        health = health_check()
        self.assertTrue(health["physics_model"]["loaded"])
        self.assertTrue(health["physics_model"]["domain_gate_ready"])

    def test_benchmarks_endpoint_serves_physics_csv_and_domain_gate_json(self):
        payload = get_benchmarks()
        self.assertIn("physics_benchmarks", payload)
        self.assertGreaterEqual(len(payload["physics_benchmarks"]), 16)
        self.assertIn("domain_gate_validation", payload)
        self.assertIsNotNone(payload["domain_gate_validation"])
        dg_val = payload["domain_gate_validation"]
        self.assertIn("synthetic_adult_tube_validation", dg_val)
        self.assertIn("synthetic_pediatric_tube_validation", dg_val)
        self.assertIn("real_pediatric_cohort_validation", dg_val)
        self.assertEqual(dg_val["real_pediatric_cohort_validation"]["n_total"], 173)
        self.assertIn("physics_config", payload)
        self.assertIsNotNone(payload["physics_config"])


if __name__ == "__main__":
    unittest.main()
