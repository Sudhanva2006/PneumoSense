"""Handcrafted acoustic feature extraction for PneumoSense."""

from __future__ import annotations


HANDCRAFTED_FEATURE_COUNT = 108
MFCC_FEATURE_COUNT = 78
TEMPORAL_SPECTRAL_FEATURE_COUNT = 30


def _mean_std(values) -> object:
    import numpy as np

    data = np.asarray(values, dtype=np.float32)
    mean = float(np.mean(data, axis=-1)) if data.ndim == 1 else np.mean(data, axis=-1)
    std = float(np.std(data, axis=-1)) if data.ndim == 1 else np.std(data, axis=-1)
    if np.ndim(mean) == 0:
        mean = np.asarray([mean], dtype=np.float32)
        std = np.asarray([std], dtype=np.float32)
    return np.concatenate([np.asarray(mean).reshape(-1), np.asarray(std).reshape(-1)])


def extract_mfcc_features(samples, sample_rate: int) -> object:
    """Extract 78 MFCC-related features: mean/std for MFCC and derivatives."""
    import librosa
    import numpy as np

    audio = np.asarray(samples, dtype=np.float32)
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13)
    if mfcc.shape[1] < 3:
        mfcc = np.pad(mfcc, ((0, 0), (0, 3 - mfcc.shape[1])), mode="edge")
    delta_width = min(9, mfcc.shape[1])
    if delta_width % 2 == 0:
        delta_width -= 1
    delta_width = max(3, delta_width)
    delta = librosa.feature.delta(mfcc, width=delta_width)
    delta2 = librosa.feature.delta(mfcc, order=2, width=delta_width)
    features = np.concatenate(
        [
            _mean_std(mfcc),
            _mean_std(delta),
            _mean_std(delta2),
        ]
    ).astype(np.float32)
    if features.size != MFCC_FEATURE_COUNT:
        raise ValueError(
            f"MFCC feature dimension mismatch: expected {MFCC_FEATURE_COUNT}, got {features.size}"
        )
    return features


def extract_temporal_spectral_features(samples, sample_rate: int) -> object:
    """Extract 30 mean/std features from 15 temporal/spectral characteristics."""
    import librosa
    import numpy as np

    audio = np.asarray(samples, dtype=np.float32)
    frame_length = 512
    hop_length = 160

    spectrum = np.abs(librosa.stft(audio, n_fft=frame_length, hop_length=hop_length))
    power = spectrum ** 2
    frequencies = librosa.fft_frequencies(sr=sample_rate, n_fft=frame_length)

    zero_crossing = librosa.feature.zero_crossing_rate(
        audio, frame_length=frame_length, hop_length=hop_length
    )[0]
    energy = librosa.feature.rms(
        y=audio, frame_length=frame_length, hop_length=hop_length
    )[0]
    pitch = librosa.yin(
        audio,
        fmin=65,
        fmax=min(1000, sample_rate // 2),
        sr=sample_rate,
        frame_length=1024,
        hop_length=hop_length,
    )
    harmonic_audio = librosa.effects.harmonic(audio)
    harmonic_energy = librosa.feature.rms(
        y=harmonic_audio, frame_length=frame_length, hop_length=hop_length
    )[0]
    harmonic_ratio = harmonic_energy / np.maximum(
        energy, np.finfo(np.float32).eps
    )

    spectral_centroid = librosa.feature.spectral_centroid(
        S=spectrum, sr=sample_rate
    )[0]
    spectral_entropy = np.zeros(spectrum.shape[1], dtype=np.float32)
    spectral_decrease = np.zeros(spectrum.shape[1], dtype=np.float32)
    spectral_flux = np.zeros(spectrum.shape[1], dtype=np.float32)
    spectral_flatness = librosa.feature.spectral_flatness(S=spectrum)[0]
    spectral_kurtosis = np.zeros(spectrum.shape[1], dtype=np.float32)
    spectral_rolloff = librosa.feature.spectral_rolloff(
        S=spectrum, sr=sample_rate
    )[0]
    spectral_spread = np.zeros(spectrum.shape[1], dtype=np.float32)
    spectral_slope = np.zeros(spectrum.shape[1], dtype=np.float32)
    spectral_skewness = np.zeros(spectrum.shape[1], dtype=np.float32)
    spectral_crest = np.zeros(spectrum.shape[1], dtype=np.float32)

    for index in range(spectrum.shape[1]):
        column = np.maximum(power[:, index], np.finfo(np.float64).tiny)
        total = float(np.sum(column))
        normalized = column / total
        spectral_entropy[index] = -np.sum(normalized * np.log2(normalized + 1e-12))

        denominators = np.arange(1, frequencies.size + 1)
        spectral_decrease[index] = np.sum(
            (column - column[0]) / denominators
        ) / max(np.sum(column), np.finfo(np.float32).eps)

        if index > 0:
            spectral_flux[index] = np.sqrt(
                np.sum((spectrum[:, index] - spectrum[:, index - 1]) ** 2)
            )

        centroid = float(spectral_centroid[index])
        spread = np.sqrt(np.sum(normalized * (frequencies - centroid) ** 2))
        spectral_spread[index] = spread

        centered = frequencies - centroid
        skewness = np.sum(normalized * centered ** 3) / max(spread ** 3, 1e-12)
        kurtosis = np.sum(normalized * centered ** 4) / max(spread ** 4, 1e-12)
        spectral_skewness[index] = skewness
        spectral_kurtosis[index] = kurtosis

        peak = float(np.max(column))
        spectral_crest[index] = peak / max(np.sum(column), np.finfo(np.float32).eps)

        if frequencies.size > 1:
            spectral_slope[index] = np.polyfit(
                frequencies, column, 1
            )[0]

    characteristic_arrays = [
        zero_crossing,
        energy,
        pitch,
        harmonic_ratio,
        spectral_crest,
        spectral_centroid,
        spectral_entropy,
        spectral_decrease,
        spectral_flux,
        spectral_flatness,
        spectral_kurtosis,
        spectral_skewness,
        spectral_rolloff,
        spectral_spread,
        spectral_slope,
    ]

    features = np.concatenate(
        [_mean_std(characteristic) for characteristic in characteristic_arrays]
    ).astype(np.float32)
    if features.size != TEMPORAL_SPECTRAL_FEATURE_COUNT:
        raise ValueError(
            "Temporal/spectral feature dimension mismatch: "
            f"expected {TEMPORAL_SPECTRAL_FEATURE_COUNT}, got {features.size}"
        )
    return features


def extract_handcrafted_features(samples, sample_rate: int) -> object:
    """Combine 78 MFCC-related and 30 temporal/spectral features."""
    import numpy as np

    mfcc = extract_mfcc_features(samples, sample_rate)
    temporal_spectral = extract_temporal_spectral_features(samples, sample_rate)
    combined = np.concatenate([mfcc, temporal_spectral]).astype(np.float32)
    if combined.size != HANDCRAFTED_FEATURE_COUNT:
        raise ValueError(
            f"Handcrafted feature dimension mismatch: expected {HANDCRAFTED_FEATURE_COUNT}, got {combined.size}"
        )
    return combined