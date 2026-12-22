"""Simplified spectral noise reduction for cough preprocessing."""

from __future__ import annotations


def spectral_noise_reduction(
    samples,
    sample_rate: int,
    *,
    noise_duration_seconds: float = 0.15,
) :
    """Apply a lightweight spectral-gate-style reduction.

    This is not the denoising method reported by the base paper. It estimates
    noise from an initial short, low-amplitude portion of the recording and
    subtracts a bounded magnitude floor while retaining STFT phase.
    """
    try:
        import librosa
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Install librosa and numpy before preprocessing audio") from exc

    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("Noise reduction requires a non-empty mono signal")

    n_fft = 512
    hop_length = 160
    stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
    magnitude, phase = np.abs(stft), np.angle(stft)

    noise_frames = max(1, int(round(noise_duration_seconds * sample_rate / hop_length)))
    noise_spectrum = np.median(magnitude[:, : min(noise_frames, magnitude.shape[1])], axis=1)
    noise_spectrum = noise_spectrum[:, np.newaxis]

    reduced = np.maximum(magnitude - 1.5 * noise_spectrum, 0.0)
    enhanced_stft = reduced * np.exp(1j * phase)
    restored = librosa.istft(
        enhanced_stft,
        hop_length=hop_length,
        length=audio.size,
    )
    if not np.isfinite(restored).all():
        raise ValueError("Noise reduction produced non-finite samples")
    return restored.astype(np.float32, copy=False)
