"""Basic audio loading and validation used in PneumoSense inference and inspection."""

from __future__ import annotations

from pathlib import Path


SUPPORTED_FORMATS = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}


def validate_audio_path(path: str | Path) -> Path:
    """Validate that an audio path exists and has a supported extension."""
    audio_path = Path(path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if not audio_path.is_file():
        raise ValueError(f"Audio path is not a file: {audio_path}")
    if audio_path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported audio format '{audio_path.suffix}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )
    return audio_path


def load_audio(
    path: str | Path,
    *,
    target_sample_rate: int | None = None,
) -> tuple[object, int]:
    """Load mono audio without modifying the original file.

    Librosa performs format decoding and optional resampling. The caller controls
    whether resampling is requested; no preprocessing behavior is assumed here.
    """
    try:
        import librosa
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Audio loading dependencies are not installed. "
            "Create the documented Python 3.11 environment and install requirements.txt."
        ) from exc

    audio_path = validate_audio_path(path)
    samples, sample_rate = librosa.load(
        str(audio_path),
        sr=target_sample_rate,
        mono=True,
    )
    if samples.size == 0:
        raise ValueError(f"Audio file contains no readable samples: {audio_path}")
    if not np.isfinite(samples).all():
        raise ValueError(f"Audio file contains non-finite samples: {audio_path}")
    return samples.astype(np.float32, copy=False), int(sample_rate)


def normalize_audio(samples: object) -> object:
    """Peak-normalize float audio to a maximum absolute amplitude of 1."""
    import numpy as np

    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 1:
        raise ValueError("Audio samples must be a one-dimensional array")
    if audio.size == 0:
        raise ValueError("Audio samples are empty")

    peak = float(np.max(np.abs(audio)))
    if peak <= np.finfo(np.float32).eps:
        raise ValueError("Audio contains no usable signal")
    return np.ascontiguousarray(audio / peak, dtype=np.float32)


def preprocess_audio(
    path: str | Path,
    *,
    target_sample_rate: int = 16000,
    apply_noise_reduction: bool = True,
) -> tuple[object, int]:
    """Load, resample, denoise, normalize, and validate one recording."""
    samples, sample_rate = load_audio(path, target_sample_rate=target_sample_rate)

    if apply_noise_reduction:
        from .noise_reduction import spectral_noise_reduction

        samples = spectral_noise_reduction(samples, sample_rate)

    samples = normalize_audio(samples)
    return samples, sample_rate
