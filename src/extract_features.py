"""Extract and cache reusable PneumoSense feature representations."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.audio_loader import preprocess_audio
from src.preprocessing.handcrafted_features import (
    extract_handcrafted_features,
)
from src.preprocessing.segmentation import detect_segments
from src.preprocessing.vggish_features import (
    combine_features,
    extract_vggish_embedding,
)


def extract_one_recording(path: Path, project_root: Path) -> dict[str, np.ndarray]:
    """Extract one recording's handcrafted features and segment average."""
    samples, sample_rate = preprocess_audio(path)
    segments = detect_segments(samples, sample_rate)

    segment_handcrafted = [
        extract_handcrafted_features(segment.samples, sample_rate)
        for segment in segments
    ]
    handcrafted = np.mean(segment_handcrafted, axis=0, dtype=np.float32)

    segment_vggish = [
        extract_vggish_embedding(
            segment.samples,
            sample_rate,
            project_root / "artifacts" / "vggish",
        )
        for segment in segments
    ]
    vggish = np.mean(segment_vggish, axis=0, dtype=np.float32)

    return {
        "vggish": vggish,
        "handcrafted": handcrafted,
        "combined": combine_features("combined", vggish, handcrafted),
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    feature_dir = project_root / "processed" / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = project_root / "processed" / "metadata.csv"

    with metadata_path.open(newline="", encoding="utf-8") as stream:
        recordings = list(csv.DictReader(stream))

    for row in recordings:
        path = project_root / row["file_path"]
        features = extract_one_recording(path, project_root)
        stem = path.stem
        np.savez_compressed(
            feature_dir / f"{stem}.npz",
            vggish=features["vggish"],
            handcrafted=features["handcrafted"],
            combined=features["combined"],
            binary_label=int(row["binary_label"]),
            subject_id=row["subject_id"],
            file_path=row["file_path"],
        )
        print(f"Extracted features: {row['file_path']}")


if __name__ == "__main__":
    main()
