"""Phase 8 bio-acoustic domain gate & WHO IMCI multimodal clinical fusion tests."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from api import _run_analysis_pipeline
from src.models.clinical_fusion import fuse_multimodal_triage, who_fast_breathing_cutoff
from src.preprocessing.bio_acoustics import analyze_bio_acoustics


class Phase8MultimodalTests(unittest.TestCase):
    def test_low_pitch_adult_cough_is_flagged_as_adult_profile(self):
        sr = 16000
        t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False)
        env = np.exp(-((t - 0.65) / 0.11) ** 2)
        # Synthesize realistic low-pitch adult vocal-tract cough (F0 ~ 130 Hz + harmonics + burst)
        adult_signal = (
            (
                0.55 * np.sin(2.0 * np.pi * 130.0 * t)
                + 0.30 * np.sin(2.0 * np.pi * 260.0 * t)
                + 0.15 * np.sin(2.0 * np.pi * 2400.0 * t)
            )
            * env
            + 0.004 * np.random.default_rng(7).normal(size=t.size)
        ).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp_dir:
            wav_path = Path(tmp_dir) / "adult_cough.wav"
            sf.write(wav_path, adult_signal, sr)
            result = _run_analysis_pipeline(wav_path, is_live_upload=True)

        bio = result["bio_acoustics"]
        self.assertFalse(bio["is_pediatric"])
        self.assertEqual(bio["speaker_profile"], "Adult Acoustic Profile (12+ yrs)")
        self.assertLess(bio["estimated_f0_hz"], 215.0)
        for key in (
            "alveolar_consolidation_index",
            "bronchial_wetness_index",
            "upper_airway_dryness_index",
            "expiratory_effort_index",
        ):
            self.assertGreaterEqual(bio["physical_indices"][key], 0.0)
            self.assertLessEqual(bio["physical_indices"][key], 100.0)

        self.assertEqual(
            result["multimodal_triage"]["triage_level"], "out_of_domain"
        )
        self.assertIn("Adult", result["multimodal_triage"]["triage_tier"])
        self.assertIn("Adult", bio["symptom_similarity_summary"])

    def test_pediatric_cases_recognize_pediatric_profile_and_fuse_who_imci_vitals(self):
        project_root = Path(__file__).resolve().parents[1]

        # P1 pneumonia with severe WHO IMCI vitals -> High Pneumonia Risk
        p1_res = _run_analysis_pipeline(
            project_root / "dataset" / "pneumonia" / "P1.mp3",
            ground_truth={
                "subject_id": "P1",
                "true_label": "Pneumonia",
                "binary_label": 1,
            },
            age_years=2.0,
            respiratory_rate=52,
            spo2_percent=89.0,
            temperature_c=39.1,
            chest_indrawing=True,
            cough_type="wet",
        )
        self.assertTrue(p1_res["bio_acoustics"]["is_pediatric"])
        self.assertEqual(
            p1_res["bio_acoustics"]["speaker_profile"],
            "Pediatric Profile (0–11 yrs)",
        )
        self.assertEqual(p1_res["multimodal_triage"]["triage_level"], "high")
        self.assertTrue(p1_res["multimodal_triage"]["who_imci"]["fast_breathing"])
        self.assertTrue(p1_res["multimodal_triage"]["who_imci"]["severe_hypoxemia"])

        # B1 bronchitis with calm vitals -> Low Risk
        b1_res = _run_analysis_pipeline(
            project_root / "dataset" / "non_pneumonia" / "B1.mp3",
            ground_truth={
                "subject_id": "B1",
                "true_label": "Non-Pneumonia / Bronchitis",
                "binary_label": 0,
            },
            age_years=4.0,
            respiratory_rate=24,
            spo2_percent=98.5,
            temperature_c=37.1,
            chest_indrawing=False,
            cough_type="dry",
        )
        self.assertTrue(b1_res["bio_acoustics"]["is_pediatric"])
        self.assertEqual(b1_res["multimodal_triage"]["triage_level"], "low")
        self.assertFalse(b1_res["multimodal_triage"]["who_imci"]["fast_breathing"])

    def test_who_imci_cutoffs_and_bio_acoustics_unit_bounds(self):
        self.assertEqual(who_fast_breathing_cutoff(0.1)[0], 60)
        self.assertEqual(who_fast_breathing_cutoff(0.5)[0], 50)
        self.assertEqual(who_fast_breathing_cutoff(3.0)[0], 40)
        self.assertEqual(who_fast_breathing_cutoff(8.0)[0], 30)
        self.assertEqual(who_fast_breathing_cutoff(25.0)[0], 22)

        triage = fuse_multimodal_triage(
            acoustic_probability=0.35,
            is_pediatric=True,
            age_years=3.0,
            respiratory_rate=46,
            spo2_percent=91.0,
            temperature_c=38.4,
            chest_indrawing=False,
        )
        self.assertIn(triage["triage_level"], {"moderate", "high"})

        # Direct bio_acoustics call on synthetic high-pitch burst
        sr = 16000
        t = np.linspace(0.0, 0.5, int(sr * 0.5), endpoint=False)
        ped_wave = (0.5 * np.sin(2.0 * np.pi * 320.0 * t)).astype(np.float32)
        bio = analyze_bio_acoustics(ped_wave, sr)
        self.assertGreaterEqual(bio["estimated_f0_hz"], 215.0)
        self.assertTrue(bio["is_pediatric"])

    def test_ensemble_consensus_and_non_cough_rejection(self):
        project_root = Path(__file__).resolve().parents[1]
        p1_res = _run_analysis_pipeline(
            project_root / "dataset" / "pneumonia" / "P1.mp3",
            ground_truth={
                "subject_id": "P1",
                "true_label": "Pneumonia",
                "binary_label": 1,
            },
        )
        consensus = p1_res["prediction"]["model_consensus"]
        self.assertTrue(consensus["ensemble_active"])
        self.assertEqual(consensus["total_models"], 4)
        self.assertGreaterEqual(consensus["agreement_count"], 1)

        # Flat steady tone (non-cough stationary audio) should fail cough-event check
        sr = 16000
        t = np.linspace(0.0, 1.0, sr, endpoint=False)
        flat_hum = (0.3 * np.sin(2.0 * np.pi * 180.0 * t)).astype(np.float32)
        bio_hum = analyze_bio_acoustics(flat_hum, sr)
        self.assertFalse(bio_hum["is_cough_event"])

        triage_hum = fuse_multimodal_triage(
            acoustic_probability=0.80,
            is_pediatric=True,
            is_cough_event=False,
        )
        self.assertEqual(triage_hum["triage_level"], "non_cough")


if __name__ == "__main__":
    unittest.main()
