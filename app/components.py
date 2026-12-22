"""Reusable Streamlit UI helpers for PneumoSense."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st


DISCLAIMER = (
    "PneumoSense is an academic research prototype for cough-audio classification. "
    "It is not a medical diagnostic tool. Its output must not replace clinical "
    "examination, medical testing or professional medical advice."
)


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        .stApp { background-color: #11181d; color: #e8f1f2; }
        section[data-testid="stSidebar"] { background-color: #172226; }
        .metric-card {
            background: #19282d; border: 1px solid #27474d;
            border-radius: 12px; padding: 1rem;
        }
        .accent { color: #64d4d1; }
        .small-muted { color: #9fb1b5; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def show_disclaimer() -> None:
    st.warning(DISCLAIMER)


def render_waveform(samples, sample_rate: int) -> None:
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    time_axis = np.arange(samples.size) / sample_rate
    figure, axis = plt.subplots(figsize=(10, 2.2))
    figure.patch.set_facecolor("#11181d")
    axis.set_facecolor("#11181d")
    axis.plot(time_axis, samples, color="#64d4d1", linewidth=0.7)
    axis.set_xlabel("Time (seconds)", color="#b8c7c9")
    axis.set_ylabel("Amplitude", color="#b8c7c9")
    axis.tick_params(colors="#9fb1b5")
    for spine in axis.spines.values():
        spine.set_color("#27474d")
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True)


def history_path(project_root: Path) -> Path:
    path = project_root / "experiments" / "analysis_history.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(
            "timestamp,source_name,label,model_score,feature_configuration,status\n",
            encoding="utf-8",
        )
    return path