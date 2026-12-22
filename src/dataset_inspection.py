"""Dataset inventory and integrity inspection for PneumoSense Phase 1."""

from __future__ import annotations

import hashlib
import csv
import json
from collections import Counter
from pathlib import Path


AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}
CLASS_FOLDERS = {
    "pneumonia": 1,
    "non_pneumonia": 0,
}


def sha256_file(path: Path) -> str:
    """Return a SHA-256 digest without loading the audio file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mp3_header_status(path: Path) -> str:
    """Perform a lightweight MP3 header check without decoding audio."""
    try:
        with path.open("rb") as stream:
            header = stream.read(64)
    except OSError:
        return "unreadable"

    if len(header) < 64:
        return "corrupted_or_too_short"
    if header.startswith((b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")):
        return "header_present"
    return "unknown_or_corrupted"


def inspect_dataset(project_root: Path) -> tuple[list[dict], dict]:
    """Inventory files, labels, duplicate hashes, formats, and integrity status."""
    dataset_root = project_root / "dataset"
    rows = []
    digest_to_paths: dict[str, list[Path]] = {}

    for folder_name, binary_label in CLASS_FOLDERS.items():
        folder = dataset_root / folder_name
        if not folder.exists():
            raise FileNotFoundError(f"Missing dataset folder: {folder}")

        for path in sorted(folder.iterdir()):
            if not path.is_file():
                continue

            extension = path.suffix.lower()
            if extension not in AUDIO_EXTENSIONS:
                continue

            digest = sha256_file(path)
            digest_to_paths.setdefault(digest, []).append(path)
            subject_id = path.stem
            rows.append(
                {
                    "file_path": path.relative_to(project_root).as_posix(),
                    "class_folder": folder_name,
                    "binary_label": binary_label,
                    "subject_id": subject_id,
                    "extension": extension,
                    "sha256": digest,
                    "duration_seconds": None,
                    "sampling_rate_hz": None,
                    "corrupted": mp3_header_status(path) if extension == ".mp3" else None,
                    "duplicate_of": None,
                }
            )

    metadata = rows
    if metadata:
        for duplicate_paths in digest_to_paths.values():
            if len(duplicate_paths) > 1:
                ordered = sorted(duplicate_paths)
                for duplicate in ordered[1:]:
                    for row in metadata:
                        if row["file_path"] == duplicate.relative_to(project_root).as_posix():
                            row["duplicate_of"] = ordered[0].relative_to(project_root).as_posix()

    class_counts = {
        name: sum(row["binary_label"] == label for row in metadata)
        for name, label in CLASS_FOLDERS.items()
    }
    extension_counts = Counter(row["extension"] for row in metadata).most_common()
    duplicate_count = sum(row["duplicate_of"] is not None for row in metadata)

    limitations = [
        "Duration and sampling rate require audio decoding and were not fabricated.",
        "MP3 header checks do not prove that every file decodes successfully.",
    ]
    if class_counts["non_pneumonia"] == 0:
        limitations.insert(
            0,
            "Negative-class recordings are not present in the current workspace.",
        )

    report = {
        "project_root": str(project_root),
        "total_audio_files": len(metadata),
        "class_counts": class_counts,
        "extension_counts": dict(extension_counts),
        "duplicate_recordings": duplicate_count,
        "corrupted_or_unknown_mp3_headers": sum(
            row["corrupted"] in ["corrupted_or_too_short", "unreadable", "unknown_or_corrupted"]
            for row in metadata
        ),
        "subject_wise_ids_available": bool(
            bool(metadata) and all(row["subject_id"] is not None for row in metadata)
        ),
        "limitations": limitations,
    }
    return metadata, report


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    processed_dir = project_root / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    metadata, report = inspect_dataset(project_root)
    fieldnames = [
        "file_path",
        "class_folder",
        "binary_label",
        "subject_id",
        "extension",
        "sha256",
        "duration_seconds",
        "sampling_rate_hz",
        "corrupted",
        "duplicate_of",
    ]
    with (processed_dir / "metadata.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metadata)
    (processed_dir / "dataset_summary.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
