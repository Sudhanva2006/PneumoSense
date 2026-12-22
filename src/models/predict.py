"""Held-out and uploaded-recording inference helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

from .mlp import FEATURE_DIMENSIONS, PneumoSenseMLP


class PneumoSensePredictor:
    def __init__(
        self,
        model_path: str | Path,
        scaler_path: str | Path,
        configuration_path: str | Path,
        *,
        use_ensemble: bool = True,
    ) -> None:
        model_path = Path(model_path)
        scaler_path = Path(scaler_path)
        configuration_path = Path(configuration_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Trained model not found: {model_path}")
        if not scaler_path.exists():
            raise FileNotFoundError(f"Fitted scaler not found: {scaler_path}")
        if not configuration_path.exists():
            raise FileNotFoundError(f"Model configuration not found: {configuration_path}")

        configuration = json.loads(configuration_path.read_text(encoding="utf-8"))
        feature_configuration = configuration["feature_configuration"]
        if feature_configuration not in FEATURE_DIMENSIONS:
            raise ValueError(f"Unknown feature configuration: {feature_configuration}")

        self.feature_configuration = feature_configuration
        self.expected_dimensions = FEATURE_DIMENSIONS[feature_configuration]
        self.threshold = float(configuration.get("threshold", 0.50))
        self.threshold = float(np.clip(self.threshold, 0.30, 0.70))
        self.scaler = joblib.load(scaler_path)
        self.model = PneumoSenseMLP(self.expected_dimensions)
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

        self.ensemble_bundle: dict[str, Any] | None = None
        ensemble_path = model_path.parent / "pneumosense_ensemble.joblib"
        if (
            use_ensemble
            and feature_configuration == "handcrafted"
            and ensemble_path.exists()
        ):
            self.ensemble_bundle = joblib.load(ensemble_path)

    def predict_detailed(self, features) -> dict[str, Any]:
        array = np.asarray(features, dtype=np.float32).reshape(1, -1)
        if array.shape[1] != self.expected_dimensions:
            raise ValueError(
                f"Expected {self.expected_dimensions} features for "
                f"{self.feature_configuration}, got {array.shape[1]}"
            )

        scaled_mlp = self.scaler.transform(array)
        with torch.inference_mode():
            mlp_prob = float(
                self.model(torch.as_tensor(scaled_mlp, dtype=torch.float32)).item()
            )

        if self.ensemble_bundle is not None:
            ens_scaler = self.ensemble_bundle["scaler"]
            X_ens = ens_scaler.transform(array)
            svc_prob = float(self.ensemble_bundle["svc"].predict_proba(X_ens)[0, 1])
            et_prob = float(self.ensemble_bundle["et"].predict_proba(X_ens)[0, 1])
            rf_prob = float(self.ensemble_bundle["rf"].predict_proba(X_ens)[0, 1])
            weights = self.ensemble_bundle["weights"]
            w_tot = (
                weights["svc"] + weights["et"] + weights["rf"] + weights["mlp"]
            )
            probability = (
                weights["svc"] * svc_prob
                + weights["et"] * et_prob
                + weights["rf"] * rf_prob
                + weights["mlp"] * mlp_prob
            ) / w_tot

            votes = [
                p >= self.threshold
                for p in (svc_prob, et_prob, rf_prob, mlp_prob)
            ]
            target_vote = probability >= self.threshold
            agreement_count = sum(1 for v in votes if v == target_vote)
            consensus = {
                "ensemble_active": True,
                "ensemble_name": "4-Model Calibrated Ensemble (SVM + ExtraTrees + RF + MLP)",
                "mlp_prob": round(mlp_prob, 4),
                "svc_prob": round(svc_prob, 4),
                "et_prob": round(et_prob, 4),
                "rf_prob": round(rf_prob, 4),
                "agreement_count": int(agreement_count),
                "total_models": 4,
            }
        else:
            probability = mlp_prob
            consensus = {
                "ensemble_active": False,
                "ensemble_name": "PyTorch MLP [64, 32]",
                "mlp_prob": round(mlp_prob, 4),
                "svc_prob": None,
                "et_prob": None,
                "rf_prob": None,
                "agreement_count": 1,
                "total_models": 1,
            }

        label = "Pneumonia" if probability >= self.threshold else "Non-Pneumonia"
        return {
            "label": label,
            "probability": float(probability),
            "consensus": consensus,
        }

    def predict(self, features) -> tuple[str, float]:
        details = self.predict_detailed(features)
        return details["label"], details["probability"]

    def compute_ood_distance(self, features) -> float:
        """Compute RMS z-score distance against the fitted pediatric training scaler."""
        array = np.asarray(features, dtype=np.float32).reshape(1, -1)
        if array.shape[1] != self.expected_dimensions:
            raise ValueError(
                f"Expected {self.expected_dimensions} features for "
                f"{self.feature_configuration}, got {array.shape[1]}"
            )
        scaled = self.scaler.transform(array)[0]
        return float(np.sqrt(np.mean(np.square(scaled))))

    def predict_with_domain(
        self,
        features,
        samples,
        sample_rate: int,
        *,
        burst_duration_ms: float | None = None,
        age_years: float | None = None,
    ) -> tuple[str, float, dict, dict]:
        """Run ensemble prediction alongside Pediatric/Adult OOD domain gating and physical biomarkers."""
        from src.preprocessing.bio_acoustics import analyze_bio_acoustics

        details = self.predict_detailed(features)
        bio = analyze_bio_acoustics(
            samples,
            sample_rate,
            handcrafted_features=np.asarray(features, dtype=np.float32),
            scaler=self.scaler,
            burst_duration_ms=burst_duration_ms,
            age_years=age_years,
        )
        return details["label"], details["probability"], bio, details["consensus"]
