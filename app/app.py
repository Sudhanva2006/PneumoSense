"""PneumoSense Streamlit research dashboard."""

from __future__ import annotations

import json
import sys
import csv
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) in sys.path:
    sys.path.remove(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from app.components import (
    DISCLAIMER,
    apply_theme,
    history_path,
    render_waveform,
    show_disclaimer,
)
from src.preprocessing.audio_loader import preprocess_audio
from src.extract_features import extract_one_recording
from src.models.predict import PneumoSensePredictor


def count_dataset() -> tuple[int, int, int]:
    summary_path = PROJECT_ROOT / "processed" / "dataset_summary.json"
    if not summary_path.exists():
        return 0, 0, 0
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    counts = summary.get("class_counts", {})
    pneumonia = int(counts.get("pneumonia", 0))
    non_pneumonia = int(counts.get("non_pneumonia", 0))
    return pneumonia + non_pneumonia, pneumonia, non_pneumonia


def model_artifacts_available() -> bool:
    return (
        (PROJECT_ROOT / "artifacts" / "pneumosense_mlp.pt").exists()
        and (PROJECT_ROOT / "artifacts" / "pneumosense_scaler.joblib").exists()
        and (PROJECT_ROOT / "artifacts" / "pneumosense_config.json").exists()
    )


def home_page() -> None:
    st.title("PneumoSense")
    st.caption("Cough-audio screening research dashboard")
    total, pneumonia, non_pneumonia = count_dataset()

    columns = st.columns(3)
    columns[0].metric("Dataset recordings", total)
    columns[1].metric("Pneumonia-labelled", pneumonia)
    columns[2].metric("Non-pneumonia-labelled", non_pneumonia)

    st.markdown(
        """
        ### Research objective
        PneumoSense investigates whether acoustic features extracted from cough
        recordings can distinguish pneumonia-labelled recordings from
        non-pneumonia-labelled recordings.

        The prototype uses cough preprocessing, handcrafted acoustic features,
        pretrained VGGish embeddings, and a binary MLP or comparison baseline.
        """
    )
    st.info(
        "The negative class represents other respiratory recordings in the source "
        "dataset and does not represent healthy controls."
    )
    show_disclaimer()


def audio_analysis_page() -> None:
    st.title("Audio Analysis")
    uploaded = st.file_uploader(
        "Upload a cough recording",
        type=["mp3", "wav", "flac", "ogg", "m4a"],
    )
    if uploaded is None:
        st.info("Choose an MP3 or WAV recording to begin.")
        show_disclaimer()
        return

    st.audio(uploaded)
    upload_dir = PROJECT_ROOT / "experiments" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    recording_path = upload_dir / uploaded.name
    recording_path.write_bytes(uploaded.getbuffer())

    samples, sample_rate = preprocess_audio(recording_path)
    render_waveform(samples, sample_rate)
    st.caption(
        f"Decoded preview: {sample_rate} Hz, "
        f"{len(samples) / sample_rate:.2f} seconds"
    )

    if not model_artifacts_available():
        st.error(
            "Analysis is unavailable: the trained MLP, scaler, and model "
            "configuration have not been generated."
        )
        show_disclaimer()
        return

    if st.button("Analyze Recording", type="primary"):
        with st.spinner("Extracting features and running inference..."):
            try:
                features = extract_one_recording(recording_path, PROJECT_ROOT)
                predictor = PneumoSensePredictor(
                    PROJECT_ROOT / "artifacts" / "pneumosense_mlp.pt",
                    PROJECT_ROOT / "artifacts" / "pneumosense_scaler.joblib",
                    PROJECT_ROOT / "artifacts" / "pneumosense_config.json",
                )
                label, score = predictor.predict(features[predictor.feature_configuration])
            except Exception as exc:
                st.error(f"Analysis could not be completed: {exc}")
                show_disclaimer()
                return

        st.subheader("Prediction")
        st.metric("Class", label)
        st.metric("Model score", f"{score:.4f}")
        st.caption(
            "This is a model-generated research score, not a clinical probability "
            "or diagnostic certainty."
        )
        st.caption(f"Calibrated decision threshold: {predictor.threshold:.2f}")

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source_name": uploaded.name,
            "label": label,
            "model_score": f"{score:.6f}",
            "feature_configuration": predictor.feature_configuration,
            "status": "completed",
        }
        path = history_path(PROJECT_ROOT)
        fieldnames = list(record)
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writerow(record)

    show_disclaimer()


def history_page() -> None:
    st.title("Analysis History")
    path = history_path(PROJECT_ROOT)
    history = pd.read_csv(path)
    if history.empty:
        st.info("No completed analyses are stored.")
    else:
        st.dataframe(history, use_container_width=True)
    show_disclaimer()


def performance_page() -> None:
    st.title("Model Performance")
    status_path = PROJECT_ROOT / "experiments" / "training_logs" / "experiment_status.json"
    if not status_path.exists():
        st.info("No experiment status is available.")
        show_disclaimer()
        return

    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("status") != "completed":
        st.warning(
            "Actual model performance is unavailable. "
            f"Experiment status: {status.get('reason', 'blocked')}"
        )
        show_disclaimer()
        return

    results_path = PROJECT_ROOT / "experiments" / "training_logs" / "experiment_results.csv"
    if not results_path.exists():
        st.info("No evaluation results file was generated.")
    else:
        st.dataframe(pd.read_csv(results_path), use_container_width=True)

    learning_results_path = (
        PROJECT_ROOT / "experiments" / "training_logs" / "learning_curve_results.csv"
    )
    if learning_results_path.exists():
        st.subheader("Limited-Data Results")
        st.dataframe(pd.read_csv(learning_results_path), use_container_width=True)

    learning_plot = PROJECT_ROOT / "experiments" / "plots" / "learning_curves_auc.png"
    if learning_plot.exists():
        st.subheader("Learning Curves")
        st.image(str(learning_plot), use_container_width=True)

    benchmark_plot = PROJECT_ROOT / "experiments" / "plots" / "metrics_benchmark.png"
    if benchmark_plot.exists():
        st.subheader("100% Data Metrics Benchmark")
        st.image(str(benchmark_plot), use_container_width=True)
    show_disclaimer()


st.set_page_config(
    page_title="PneumoSense",
    page_icon=":microphone:",
    layout="wide",
)
apply_theme()

page = st.sidebar.radio(
    "Navigation",
    ("Home Dashboard", "Audio Analysis", "Analysis History", "Model Performance"),
)

if page == "Home Dashboard":
    home_page()
elif page == "Audio Analysis":
    audio_analysis_page()
elif page == "Analysis History":
    history_page()
else:
    performance_page()