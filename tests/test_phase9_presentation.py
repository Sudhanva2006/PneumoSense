"""Phase 9 read-only academic presentation API & reproducibility tests."""

from __future__ import annotations

import unittest

from api_presentation import (
    get_presentation_dataset_stats,
    get_presentation_eval_data,
    reproduce_heldout_evaluation,
)


class Phase9PresentationTests(unittest.TestCase):
    def test_dataset_stats_reads_real_metadata_and_audio_headers(self):
        stats = get_presentation_dataset_stats()
        self.assertEqual(stats.total_clips, 173)
        self.assertEqual(stats.class_counts["pneumonia"], 82)
        self.assertEqual(stats.class_counts["non_pneumonia"], 91)
        self.assertEqual(sum(b.count for b in stats.duration_histogram), 173)
        self.assertGreater(stats.duration_summary["mean_sec"], 0.0)
        self.assertIn("heldout_70_30", stats.split_counts)
        self.assertEqual(stats.split_counts["heldout_70_30"]["test_subjects"], 52)

    def test_eval_data_returns_heldout_clips_agreement_and_curves(self):
        payload = get_presentation_eval_data()
        prov = payload["provenance"]
        self.assertEqual(prov["total_clips"], 173)
        self.assertEqual(prov["heldout_test_count"], 52)
        self.assertNotEqual(prov["heldout_model_sha256_short"], "missing")

        clips = payload["heldout_split"]["clips"]
        self.assertEqual(len(clips), 52)
        first_sid = clips[0]["subject_id"]
        agr = payload["model_agreement_by_subject"][first_sid]
        self.assertEqual(agr["svm_threshold_label"], "0.50 default")
        self.assertEqual(agr["rf_threshold_label"], "0.50 default")
        self.assertIn(agr["agreement_status"], {"agree", "disagree"})

        self.assertGreaterEqual(len(payload["cv_benchmarks"]), 9)
        self.assertIn("VGGish_MLP_SpecAugment", payload["learning_curves"])

    def test_reproduce_heldout_matches_logged_metrics(self):
        res = reproduce_heldout_evaluation()
        self.assertEqual(res.n_test_clips, 52)
        self.assertTrue(
            res.matches_logged,
            f"Recomputed metrics did not match logged metrics: {res.logged_comparison}",
        )
        self.assertEqual(len(res.per_clip_scores), 52)
        cm = res.confusion_matrix
        self.assertEqual(cm["tp"] + cm["tn"] + cm["fp"] + cm["fn"], 52)


if __name__ == "__main__":
    unittest.main()
