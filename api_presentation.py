"""Read-only academic presentation API router for PneumoSense.

Strictly non-breaking: reads existing artifacts, metadata, and training logs
without modifying src/, artifacts/, processed/, experiments/, or existing routes.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import librosa
import numpy as np
import pandas as pd
import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.models.mlp import PneumoSenseMLP

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PROCESSED_DIR = PROJECT_ROOT / "processed"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
FEATURE_DIR = PROCESSED_DIR / "features"
PHYSICS_CACHE = PROCESSED_DIR / "physics_features.npz"

METADATA_CSV = PROCESSED_DIR / "metadata.csv"
MLP_MODEL_PATH = ARTIFACTS_DIR / "pneumosense_mlp.pt"
MLP_SCALER_PATH = ARTIFACTS_DIR / "pneumosense_scaler.joblib"
MLP_CONFIG_PATH = ARTIFACTS_DIR / "pneumosense_config.json"
ENSEMBLE_PATH = ARTIFACTS_DIR / "pneumosense_ensemble.joblib"
MODEL_70_30_PATH = ARTIFACTS_DIR / "pneumosense_70_30_model.joblib"

SPLIT_70_30_RESULTS_JSON = EXPERIMENTS_DIR / "training_logs" / "split_70_30_results.json"
SPLIT_70_30_CASES_CSV = EXPERIMENTS_DIR / "training_logs" / "split_70_30_test_cases.csv"
EXPERIMENT_RESULTS_CSV = EXPERIMENTS_DIR / "training_logs" / "experiment_results.csv"
LEARNING_CURVE_CSV = EXPERIMENTS_DIR / "training_logs" / "learning_curve_results.csv"
PHYSICS_BENCHMARK_CSV = EXPERIMENTS_DIR / "training_logs" / "physics_benchmark_results.csv"

router = APIRouter(tags=["presentation"])

_DATASET_STATS_CACHE: dict[str, Any] | None = None
_AGREEMENT_CACHE: dict[str, dict[str, Any]] | None = None


class DurationBin(BaseModel):
    label: str
    min_sec: float
    max_sec: float
    count: int


class DatasetStatsResponse(BaseModel):
    total_clips: int
    class_counts: dict[str, int]
    duration_summary: dict[str, float]
    duration_histogram: list[DurationBin]
    sample_rate_breakdown: dict[str, int]
    format_breakdown: dict[str, int]
    split_counts: dict[str, Any]
    active_split_note: str


class ModelAgreementItem(BaseModel):
    subject_id: str
    mlp_score: float
    mlp_threshold: float
    mlp_above_threshold: bool
    svm_score: float | None = None
    svm_threshold_label: str = "0.50 default"
    svm_above_threshold: bool | None = None
    rf_score: float | None = None
    rf_threshold_label: str = "0.50 default"
    rf_above_threshold: bool | None = None
    agreement_status: str
    note: str


class ProvenanceInfo(BaseModel):
    active_heldout_model: str
    heldout_model_sha256_short: str
    mlp_model_sha256_short: str
    heldout_threshold: float
    mlp_threshold: float
    total_clips: int
    heldout_train_count: int
    heldout_test_count: int
    split_label: str
    disclaimer: str = "Academic research prototype — not a diagnostic tool"


class HeldoutReproduceResponse(BaseModel):
    split_name: str
    model_name: str
    model_sha256_short: str
    threshold: float
    n_test_clips: int
    accuracy: float
    roc_auc: float
    sensitivity: float
    specificity: float
    precision: float
    f1_score: float
    confusion_matrix: dict[str, int]
    matches_logged: bool
    logged_comparison: dict[str, Any]
    per_clip_scores: list[dict[str, Any]]


def _short_sha256(path: Path) -> str:
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _compute_agreement_map() -> dict[str, dict[str, Any]]:
    """Compute real saved MLP, SVM, and RF scores per clip from saved artifacts."""
    global _AGREEMENT_CACHE
    if _AGREEMENT_CACHE is not None:
        return _AGREEMENT_CACHE

    if not (MLP_MODEL_PATH.exists() and MLP_SCALER_PATH.exists() and MLP_CONFIG_PATH.exists()):
        return {}

    cfg = json.loads(MLP_CONFIG_PATH.read_text(encoding="utf-8"))
    mlp_thr = float(cfg.get("threshold", 0.4687))
    mlp_scaler = joblib.load(MLP_SCALER_PATH)
    mlp = PneumoSenseMLP(int(cfg.get("input_dimensions", 108)))
    mlp.load_state_dict(torch.load(MLP_MODEL_PATH, map_location="cpu", weights_only=True))
    mlp.eval()

    ens = joblib.load(ENSEMBLE_PATH) if ENSEMBLE_PATH.exists() else None
    ens_scaler = ens["scaler"] if ens is not None else None

    out: dict[str, dict[str, Any]] = {}
    for npz_path in sorted(FEATURE_DIR.glob("*.npz")):
        with np.load(npz_path, allow_pickle=False) as arc:
            sid = str(arc["subject_id"])
            hc = np.asarray(arc["handcrafted"], dtype=np.float32).reshape(1, -1)

        with torch.inference_mode():
            mlp_prob = float(
                mlp(torch.as_tensor(mlp_scaler.transform(hc), dtype=torch.float32)).item()
            )
        mlp_pos = mlp_prob >= mlp_thr

        svm_prob: float | None = None
        rf_prob: float | None = None
        svm_pos: bool | None = None
        rf_pos: bool | None = None
        votes = [mlp_pos]

        if ens is not None and ens_scaler is not None:
            x_ens = ens_scaler.transform(hc)
            svm_prob = float(ens["svc"].predict_proba(x_ens)[0, 1])
            rf_prob = float(ens["rf"].predict_proba(x_ens)[0, 1])
            svm_pos = svm_prob >= 0.50
            rf_pos = rf_prob >= 0.50
            votes.extend([svm_pos, rf_pos])

        agree = all(v == votes[0] for v in votes)
        out[sid] = {
            "subject_id": sid,
            "mlp_score": round(mlp_prob, 4),
            "mlp_threshold": round(mlp_thr, 4),
            "mlp_above_threshold": bool(mlp_pos),
            "svm_score": round(svm_prob, 4) if svm_prob is not None else None,
            "svm_threshold_label": "0.50 default",
            "svm_above_threshold": svm_pos,
            "rf_score": round(rf_prob, 4) if rf_prob is not None else None,
            "rf_threshold_label": "0.50 default",
            "rf_above_threshold": rf_pos,
            "agreement_status": "agree" if agree else "disagree",
            "note": "Model agreement reflects score consistency across architectures and is not a guarantee of clinical correctness.",
        }

    _AGREEMENT_CACHE = out
    return out


@router.get("/api/presentation/dataset-stats", response_model=DatasetStatsResponse)
def get_presentation_dataset_stats() -> DatasetStatsResponse:
    """Dynamically inspect processed/metadata.csv and audio headers for Dataset Card."""
    global _DATASET_STATS_CACHE
    if _DATASET_STATS_CACHE is not None:
        return DatasetStatsResponse(**_DATASET_STATS_CACHE)

    if not METADATA_CSV.exists():
        raise HTTPException(status_code=404, detail="processed/metadata.csv not found")

    with METADATA_CSV.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    durations: list[float] = []
    sr_counts: dict[str, int] = {}
    fmt_counts: dict[str, int] = {}
    class_counts = {"pneumonia": 0, "non_pneumonia": 0}

    for row in rows:
        cls = row["class_folder"]
        class_counts[cls] = class_counts.get(cls, 0) + 1
        ext = (row.get("extension") or Path(row["file_path"]).suffix).lower()
        fmt_counts[ext] = fmt_counts.get(ext, 0) + 1

        audio_file = PROJECT_ROOT / row["file_path"]
        if audio_file.exists():
            try:
                y_sig, sr_native = librosa.load(audio_file, sr=None, mono=True)
                dur = float(len(y_sig) / sr_native) if sr_native > 0 else 0.0
                durations.append(dur)
                sr_key = f"{int(sr_native)} Hz"
                sr_counts[sr_key] = sr_counts.get(sr_key, 0) + 1
            except Exception:
                sr_counts["unknown"] = sr_counts.get("unknown", 0) + 1

    dur_arr = np.asarray(durations, dtype=np.float64) if durations else np.array([0.0])
    bin_edges = [(0.0, 2.0, "0–2s"), (2.0, 4.0, "2–4s"), (4.0, 6.0, "4–6s"), (6.0, 10.0, "6–10s"), (10.0, 999.0, "10s+")]
    histogram = []
    for lo, hi, lbl in bin_edges:
        cnt = int(np.sum((dur_arr >= lo) & (dur_arr < hi))) if durations else 0
        histogram.append({"label": lbl, "min_sec": lo, "max_sec": hi, "count": cnt})

    split_counts: dict[str, Any] = {
        "cv_5fold_subject_wise": {"total_subjects": len(rows), "folds": 5},
    }
    if SPLIT_70_30_RESULTS_JSON.exists():
        s70 = json.loads(SPLIT_70_30_RESULTS_JSON.read_text(encoding="utf-8"))
        split_counts["heldout_70_30"] = {
            "train_subjects": s70.get("train_subjects_count", 121),
            "train_pneumonia": s70.get("train_pneumonia", 57),
            "train_non_pneumonia": s70.get("train_non_pneumonia", 64),
            "test_subjects": s70.get("test_subjects_count", 52),
            "test_pneumonia": s70.get("test_pneumonia", 25),
            "test_non_pneumonia": s70.get("test_non_pneumonia", 27),
        }

    payload = {
        "total_clips": len(rows),
        "class_counts": class_counts,
        "duration_summary": {
            "min_sec": round(float(np.min(dur_arr)), 2),
            "max_sec": round(float(np.max(dur_arr)), 2),
            "mean_sec": round(float(np.mean(dur_arr)), 2),
            "median_sec": round(float(np.median(dur_arr)), 2),
        },
        "duration_histogram": histogram,
        "sample_rate_breakdown": sr_counts,
        "format_breakdown": fmt_counts,
        "split_counts": split_counts,
        "active_split_note": (
            "Primary held-out evaluation uses a subject-wise stratified 70/30 split "
            "(121 train / 52 unseen test subjects); benchmark comparisons use 5-fold "
            "StratifiedGroupKFold across all 173 subjects."
        ),
    }
    _DATASET_STATS_CACHE = payload
    return DatasetStatsResponse(**payload)


@router.get("/api/presentation/eval-data")
def get_presentation_eval_data() -> dict[str, Any]:
    """Return real per-clip predictions, model agreement, learning curves, and provenance."""
    if not SPLIT_70_30_RESULTS_JSON.exists() or not SPLIT_70_30_CASES_CSV.exists():
        raise HTTPException(status_code=404, detail="70/30 held-out evaluation logs not found")

    split_summary = json.loads(SPLIT_70_30_RESULTS_JSON.read_text(encoding="utf-8"))
    heldout_df = pd.read_csv(SPLIT_70_30_CASES_CSV)
    agreement_map = _compute_agreement_map()

    heldout_clips = []
    for row in heldout_df.to_dict(orient="records"):
        sid = str(row["subject_id"])
        heldout_clips.append(
            {
                "subject_id": sid,
                "filename": str(row["filename"]),
                "label": str(row["label"]),
                "true_label": str(row["true_label"]),
                "binary_label": int(row["binary_label"]),
                "case_path": str(row["case_path"]),
                "audio_url": str(row["audio_url"]),
                "predicted_probability": float(row["predicted_probability"]),
                "predicted_label": int(row["predicted_label"]),
                "correct": bool(row["correct"]),
                "agreement": agreement_map.get(sid),
            }
        )

    cv_benchmarks = (
        pd.read_csv(EXPERIMENT_RESULTS_CSV).to_dict(orient="records")
        if EXPERIMENT_RESULTS_CSV.exists()
        else []
    )
    physics_benchmarks = (
        pd.read_csv(PHYSICS_BENCHMARK_CSV).to_dict(orient="records")
        if PHYSICS_BENCHMARK_CSV.exists()
        else []
    )

    learning_curves: dict[str, list[dict[str, Any]]] = {}
    if LEARNING_CURVE_CSV.exists():
        lc_df = pd.read_csv(LEARNING_CURVE_CSV)
        for regime in lc_df["regime"].unique():
            pts = []
            for prop in sorted(float(p) for p in lc_df["training_proportion"].unique()):
                sub = lc_df[(lc_df["regime"] == regime) & (lc_df["training_proportion"] == prop)]
                pts.append(
                    {
                        "training_proportion": prop,
                        "training_percent": int(round(prop * 100)),
                        "n_runs": int(len(sub)),
                        "roc_auc_mean": round(float(sub["roc_auc"].mean()), 4),
                        "roc_auc_std": round(float(sub["roc_auc"].std()), 4),
                        "sensitivity_mean": round(float(sub["sensitivity"].mean()), 4),
                        "specificity_mean": round(float(sub["specificity"].mean()), 4),
                        "f1_mean": round(float(sub["f1_score"].mean()), 4),
                    }
                )
            learning_curves[str(regime)] = pts

    mlp_cfg = (
        json.loads(MLP_CONFIG_PATH.read_text(encoding="utf-8"))
        if MLP_CONFIG_PATH.exists()
        else {}
    )
    provenance = ProvenanceInfo(
        active_heldout_model=str(split_summary.get("selected_model", "PhysicsEnsemble_132D")),
        heldout_model_sha256_short=_short_sha256(MODEL_70_30_PATH),
        mlp_model_sha256_short=_short_sha256(MLP_MODEL_PATH),
        heldout_threshold=round(float(split_summary.get("calibrated_threshold", 0.4188)), 4),
        mlp_threshold=round(float(mlp_cfg.get("threshold", 0.4687)), 4),
        total_clips=int(split_summary.get("total_subjects", 173)),
        heldout_train_count=int(split_summary.get("train_subjects_count", 121)),
        heldout_test_count=int(split_summary.get("test_subjects_count", 52)),
        split_label="70% Train (121) / 30% Unseen Held-Out Test (52)",
    )

    return {
        "provenance": provenance.model_dump(),
        "heldout_split": {
            "split_strategy": split_summary.get("split_strategy"),
            "selected_model": split_summary.get("selected_model"),
            "calibrated_threshold": split_summary.get("calibrated_threshold"),
            "train_subjects_count": split_summary.get("train_subjects_count"),
            "test_subjects_count": split_summary.get("test_subjects_count"),
            "metrics": split_summary.get("held_out_30pct_test_metrics"),
            "clips": heldout_clips,
        },
        "model_agreement_by_subject": agreement_map,
        "cv_benchmarks": cv_benchmarks,
        "physics_benchmarks": physics_benchmarks,
        "learning_curves": learning_curves,
    }


@router.post("/api/eval/heldout", response_model=HeldoutReproduceResponse)
def reproduce_heldout_evaluation() -> HeldoutReproduceResponse:
    """Re-run the active saved 70/30 model in read-only mode on the 52 unseen held-out clips."""
    if not MODEL_70_30_PATH.exists() or not SPLIT_70_30_RESULTS_JSON.exists():
        raise HTTPException(status_code=404, detail="70/30 held-out model or logged results missing")

    bundle = joblib.load(MODEL_70_30_PATH)
    logged = json.loads(SPLIT_70_30_RESULTS_JSON.read_text(encoding="utf-8"))
    logged_m = logged["held_out_30pct_test_metrics"]

    test_subjects = set(str(s) for s in bundle["test_subjects"])
    scaler = bundle["scaler"]
    model = bundle["model"]
    threshold = float(bundle["threshold"])

    with np.load(PHYSICS_CACHE, allow_pickle=False) as pf:
        phys_map = {
            str(s): np.asarray(v, dtype=np.float32).reshape(-1)
            for s, v in zip(pf["subject_ids"], pf["physics"])
        }

    X_rows, y_true_list, sids, filenames, folders = [], [], [], [], []
    for npz_path in sorted(FEATURE_DIR.glob("*.npz")):
        with np.load(npz_path, allow_pickle=False) as arc:
            sid = str(arc["subject_id"])
            if sid not in test_subjects:
                continue
            hc = np.asarray(arc["handcrafted"], dtype=np.float32).reshape(-1)
            if int(bundle.get("n_features", 108)) == 132:
                vec = np.hstack([hc, phys_map[sid]]).astype(np.float32)
            else:
                vec = hc
            X_rows.append(vec)
            y_true_list.append(int(arc["binary_label"]))
            sids.append(sid)
            fp = str(arc["file_path"]).replace("\\", "/")
            filenames.append(Path(fp).name)
            folders.append("pneumonia" if int(arc["binary_label"]) == 1 else "non_pneumonia")

    X_test = np.nan_to_num(np.vstack(X_rows), nan=0.0, posinf=0.0, neginf=0.0)
    y_true = np.asarray(y_true_list, dtype=np.int64)
    probs = model.predict_proba(scaler.transform(X_test))[:, 1]
    preds = (probs >= threshold).astype(np.int64)

    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, preds, labels=[0, 1]).ravel())
    acc = round(float(accuracy_score(y_true, preds)), 4)
    auc = round(float(roc_auc_score(y_true, probs)), 4)
    sens = round(float(recall_score(y_true, preds, zero_division=0)), 4)
    spec = round(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0, 4)
    prec = round(float(precision_score(y_true, preds, zero_division=0)), 4)
    f1 = round(float(f1_score(y_true, preds, zero_division=0)), 4)

    comparisons = {
        "accuracy": {"recomputed": acc, "logged": logged_m["accuracy"], "match": abs(acc - logged_m["accuracy"]) < 1e-4},
        "roc_auc": {"recomputed": auc, "logged": logged_m["roc_auc"], "match": abs(auc - logged_m["roc_auc"]) < 1e-4},
        "sensitivity": {"recomputed": sens, "logged": logged_m["sensitivity"], "match": abs(sens - logged_m["sensitivity"]) < 1e-4},
        "specificity": {"recomputed": spec, "logged": logged_m["specificity"], "match": abs(spec - logged_m["specificity"]) < 1e-4},
        "f1_score": {"recomputed": f1, "logged": logged_m["f1_score"], "match": abs(f1 - logged_m["f1_score"]) < 1e-4},
    }
    matches_all = all(v["match"] for v in comparisons.values())

    per_clip = [
        {
            "subject_id": sids[i],
            "filename": filenames[i],
            "label": folders[i],
            "binary_label": int(y_true[i]),
            "score": round(float(probs[i]), 4),
            "predicted_label": int(preds[i]),
            "correct": bool(preds[i] == y_true[i]),
        }
        for i in range(len(sids))
    ]

    return HeldoutReproduceResponse(
        split_name="30% Unseen Held-Out Test Split (52 Subjects)",
        model_name=str(bundle.get("winner_model_name", "PhysicsEnsemble_132D")),
        model_sha256_short=_short_sha256(MODEL_70_30_PATH),
        threshold=round(threshold, 4),
        n_test_clips=len(y_true),
        accuracy=acc,
        roc_auc=auc,
        sensitivity=sens,
        specificity=spec,
        precision=prec,
        f1_score=f1,
        confusion_matrix={"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        matches_logged=matches_all,
        logged_comparison=comparisons,
        per_clip_scores=per_clip,
    )
