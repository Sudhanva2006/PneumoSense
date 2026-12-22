"""Energy-based cough segment detection."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AudioSegment:
    """One detected segment and its source-time boundaries."""

    samples: object
    start_seconds: float
    end_seconds: float


def detect_segments(
    samples,
    sample_rate: int,
    *,
    frame_length: int = 400,
    hop_length: int = 160,
    minimum_segment_seconds: float = 0.12,
    pad_seconds: float = 0.08,
    threshold_db_offset: float = 12.0,
) -> list[AudioSegment]:
    """Segment energetic cough regions with RMS thresholding.

    The threshold is relative to the median RMS in decibels. Segments are merged
    and padded, then intervals shorter than the configured minimum are discarded.
    """
    try:
        import librosa
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Install librosa and numpy before segmenting audio") from exc

    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("Segmentation requires a non-empty mono signal")
    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive")

    rms = librosa.feature.rms(
        y=audio,
        frame_length=frame_length,
        hop_length=hop_length,
        center=True,
    )[0]
    rms_db = librosa.amplitude_to_db(rms, ref=1.0)
    threshold = float(np.median(rms_db) - threshold_db_offset)
    active = rms_db >= threshold
    frame_times = librosa.frames_to_time(
        np.arange(rms_db.size),
        sr=sample_rate,
        hop_length=hop_length,
    )

    intervals = []
    start = None
    for index, is_active in enumerate(active):
        if is_active and start is None:
            start = index
        elif not is_active and start is not None:
            intervals.append((start, index - 1))
            start = None
    if start is not None:
        intervals.append((start, len(active) - 1))

    segments = []
    audio_duration = audio.size / sample_rate
    minimum_seconds = minimum_segment_seconds
    for start_frame, end_frame in intervals:
        start_seconds = max(0.0, float(frame_times[start_frame]) - pad_seconds)
        end_seconds = min(audio_duration, float(frame_times[end_frame]) + pad_seconds)
        if end_seconds - start_seconds < minimum_seconds:
            continue
        start_index = int(round(start_seconds * sample_rate))
        end_index = int(round(end_seconds * sample_rate))
        segments.append(
            AudioSegment(
                samples=audio[start_index:end_index].copy(),
                start_seconds=start_seconds,
                end_seconds=end_seconds,
            )
        )

    if not segments:
        segments.append(
            AudioSegment(
                samples=audio.copy(),
                start_seconds=0.0,
                end_seconds=audio_duration,
            )
        )
    return segments
