"""Physical cough biomarker & acoustic speaker domain analysis for PneumoSense."""

from __future__ import annotations

from typing import Any

import librosa
import numpy as np
from scipy.stats import kurtosis


def _clamp_pct(value: float) -> float:
    return round(float(np.clip(value, 0.0, 100.0)), 1)


def estimate_fundamental_frequency(samples: np.ndarray, sample_rate: int) -> float:
    """Estimate robust fundamental frequency (F0 Hz) over energetic cough frames."""
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size < 256:
        return 0.0

    frame_length = min(1024, max(256, 2 ** int(np.floor(np.log2(audio.size)))))
    hop_length = 160
    rms = librosa.feature.rms(
        y=audio, frame_length=min(400, frame_length), hop_length=hop_length, center=True
    )[0]
    yin = librosa.yin(
        audio,
        fmin=65,
        fmax=600,
        sr=sample_rate,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    n = min(rms.size, yin.size)
    if n == 0:
        return 0.0

    rms_sub = rms[:n]
    yin_sub = yin[:n]
    rms_floor = float(np.percentile(rms_sub, 40))
    energetic_mask = (rms_sub >= rms_floor) & (yin_sub >= 70.0) & (yin_sub <= 580.0)
    if np.any(energetic_mask):
        return round(float(np.median(yin_sub[energetic_mask])), 1)

    valid_mask = (yin_sub >= 70.0) & (yin_sub <= 580.0)
    if np.any(valid_mask):
        return round(float(np.median(yin_sub[valid_mask])), 1)
    return round(float(np.median(yin_sub)), 1)


def analyze_bio_acoustics(
    samples: np.ndarray,
    sample_rate: int,
    *,
    handcrafted_features: np.ndarray | None = None,
    scaler: Any = None,
    burst_duration_ms: float | None = None,
    age_years: float | None = None,
) -> dict[str, Any]:
    """Extract speaker acoustic domain (Pediatric vs Adult) and 4 physical cough indices."""
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise ValueError("Bio-acoustic analysis requires non-empty audio samples")

    duration_ms = (
        float(burst_duration_ms)
        if burst_duration_ms is not None
        else (audio.size / max(1, sample_rate)) * 1000.0
    )

    estimated_f0 = estimate_fundamental_frequency(audio, sample_rate)

    n_fft = min(512, max(128, 2 ** int(np.floor(np.log2(max(128, audio.size))))))
    hop_length = min(160, n_fft // 2)
    stft_mag = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop_length))
    power = stft_mag ** 2
    freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=n_fft)

    centroid = float(
        np.mean(
            librosa.feature.spectral_centroid(
                S=stft_mag, sr=sample_rate
            )[0]
        )
    )
    rolloff = float(
        np.mean(
            librosa.feature.spectral_rolloff(
                S=stft_mag, sr=sample_rate
            )[0]
        )
    )
    flatness = float(
        np.mean(librosa.feature.spectral_flatness(S=stft_mag)[0])
    )

    # Band power ratios
    mean_power = np.mean(power, axis=1)
    eps = 1e-12
    low_mask = (freqs >= 100.0) & (freqs < 550.0)
    mid_mask = (freqs >= 550.0) & (freqs < 2500.0)
    high_mask = (freqs >= 2000.0) & (freqs <= 4000.0)
    total_band_mask = (freqs >= 100.0) & (freqs <= 4000.0)

    low_energy = float(np.sum(mean_power[low_mask]))
    mid_energy = float(np.sum(mean_power[mid_mask])) + eps
    high_energy = float(np.sum(mean_power[high_mask]))
    total_energy = float(np.sum(mean_power[total_band_mask])) + eps

    # 1. Alveolar Consolidation Index (low 100-550 Hz vs mid 550-2500 Hz)
    low_mid_ratio = low_energy / mid_energy
    alveolar_consolidation_index = _clamp_pct(
        100.0 * (1.0 - np.exp(-low_mid_ratio / 1.15))
    )

    # 2. Bronchial Wetness Index (spectral flatness + RMS envelope kurtosis/modulation)
    rms_env = librosa.feature.rms(
        y=audio, frame_length=min(400, n_fft), hop_length=hop_length, center=True
    )[0]
    env_mean = float(np.mean(rms_env)) + 1e-8
    env_cv = float(np.std(rms_env)) / env_mean
    env_kurt = float(kurtosis(rms_env, fisher=False)) if rms_env.size >= 4 else 3.0
    wetness_raw = (
        45.0 * min(1.0, flatness * 6.5)
        + 30.0 * min(1.0, env_cv / 1.4)
        + 25.0 * min(1.0, max(0.0, (env_kurt - 1.5) / 6.0))
    )
    bronchial_wetness_index = _clamp_pct(wetness_raw)

    # 3. Upper-Airway Dryness Index (2000-4000 Hz crispness + short burst <280 ms)
    high_share = high_energy / total_energy
    short_bonus = max(0.0, (320.0 - duration_ms) / 320.0)
    dryness_raw = 72.0 * min(1.0, high_share * 2.6) + 28.0 * short_bonus
    upper_airway_dryness_index = _clamp_pct(dryness_raw)

    # 4. Expiratory Effort Index (crest factor + burst RMS energy)
    peak_amp = float(np.max(np.abs(audio)))
    rms_total = float(np.sqrt(np.mean(np.square(audio)))) + 1e-8
    crest_factor = peak_amp / rms_total
    effort_raw = 55.0 * min(1.0, rms_total / 0.25) + 45.0 * min(
        1.0, max(0.0, (crest_factor - 2.0) / 8.0)
    )
    expiratory_effort_index = _clamp_pct(effort_raw)

    # Cough-Event Validator: verify explosive burst dynamics vs flat noise/continuous speech
    peak_rms = float(np.max(rms_env)) if rms_env.size else rms_total
    median_rms = float(np.median(rms_env)) + 1e-8 if rms_env.size else rms_total
    burst_ratio = peak_rms / median_rms
    is_valid_duration = 85.0 <= duration_ms <= 3000.0
    has_explosive_burst = crest_factor >= 2.2 or burst_ratio >= 1.45
    is_cough_event = bool(is_valid_duration and has_explosive_burst)
    cough_confidence = round(
        float(
            np.clip(
                0.35 * min(1.0, crest_factor / 4.5)
                + 0.40 * min(1.0, burst_ratio / 3.0)
                + (0.25 if is_valid_duration else 0.0),
                0.05,
                0.99,
            )
        ),
        3,
    )
    if is_cough_event:
        cough_validation_note = (
            f"Explosive cough transient verified (crest={crest_factor:.2f}, "
            f"burst ratio={burst_ratio:.2f}x, duration={duration_ms:.0f} ms)."
        )
    else:
        cough_validation_note = (
            f"Non-cough / stationary audio detected (crest={crest_factor:.2f}, "
            f"burst ratio={burst_ratio:.2f}x, duration={duration_ms:.0f} ms). "
            "Please produce a clear cough burst into the microphone."
        )

    # Standardized OOD distance against the 173 pediatric training scaler
    ood_z_distance = 0.0
    if handcrafted_features is not None and scaler is not None:
        arr = np.asarray(handcrafted_features, dtype=np.float32).reshape(1, -1)
        z = scaler.transform(arr)[0]
        ood_z_distance = round(float(np.sqrt(np.mean(np.square(z)))), 3)

    # Speaker Domain Gate: Pediatric (0-11 yrs) vs Adult (12+ yrs)
    if age_years is not None:
        is_pediatric = float(age_years) < 12.0
        domain_source = "clinical_age_input"
        domain_confidence = 0.96
    else:
        domain_source = "acoustic_f0_manifold"
        # Pediatric if F0 >= 215 Hz (within manifold), or borderline 185-215 Hz with strong pediatric spectral centroid & low OOD distance
        if estimated_f0 >= 215.0 and ood_z_distance <= 2.35:
            is_pediatric = True
        elif (
            estimated_f0 >= 185.0
            and centroid >= 1150.0
            and ood_z_distance <= 1.55
        ):
            is_pediatric = True
        else:
            is_pediatric = False

        f0_margin = abs(estimated_f0 - 215.0) / 140.0
        ood_penalty = max(0.0, ood_z_distance - 1.5) * 0.15
        domain_confidence = round(
            float(np.clip(0.62 + 0.34 * min(1.0, f0_margin) + (0.12 if ood_z_distance > 1.8 and not is_pediatric else 0.0) - (ood_penalty if is_pediatric else 0.0), 0.52, 0.98)),
            3,
        )

    speaker_profile = (
        "Pediatric Profile (0–11 yrs)"
        if is_pediatric
        else "Adult Acoustic Profile (12+ yrs)"
    )

    if is_pediatric:
        domain_explanation = (
            f"Fundamental frequency F0={estimated_f0:.1f} Hz and spectral centroid "
            f"{centroid:.0f} Hz align with the pediatric training manifold "
            f"(z-distance={ood_z_distance:.2f}). Pediatric MLP classifier is active."
        )
    else:
        domain_explanation = (
            f"Fundamental frequency F0={estimated_f0:.1f} Hz and vocal-tract resonance "
            f"(z-distance={ood_z_distance:.2f}) fall in the adult acoustic domain (<215 Hz "
            "or outside pediatric manifold). Pediatric pneumonia classifier is gated to prevent false positives."
        )

    # Generate Symptom Similarity Summary from the 4 physical cough indices
    dominant_char = max(
        [
            ("deep low-frequency consolidation resonance", alveolar_consolidation_index),
            ("wet/productive bronchial rattle", bronchial_wetness_index),
            ("dry upper-airway irritation signature", upper_airway_dryness_index),
        ],
        key=lambda item: item[1],
    )

    if not is_pediatric:
        symptom_similarity_summary = (
            f"Adult vocal tract detected (F0 ≈ {estimated_f0:.0f} Hz). "
            f"Acoustic profile shows {dominant_char[0]} ({dominant_char[1]:.0f}% index) "
            f"with expiratory effort at {expiratory_effort_index:.0f}%; "
            "pediatric pneumonia classifier bypassed to prevent an out-of-domain false positive."
        )
    else:
        symptom_similarity_summary = (
            f"Pediatric vocal profile confirmed (F0 ≈ {estimated_f0:.0f} Hz). "
            f"Dominant physical signature: {dominant_char[0]} ({dominant_char[1]:.0f}% index), "
            f"wetness={bronchial_wetness_index:.0f}%, alveolar resonance={alveolar_consolidation_index:.0f}%."
        )

    return {
        "speaker_profile": speaker_profile,
        "is_pediatric": bool(is_pediatric),
        "is_cough_event": is_cough_event,
        "cough_confidence": cough_confidence,
        "cough_validation_note": cough_validation_note,
        "domain_source": domain_source,
        "estimated_f0_hz": float(estimated_f0),
        "spectral_centroid_hz": round(centroid, 1),
        "spectral_rolloff_hz": round(rolloff, 1),
        "ood_z_distance": float(ood_z_distance),
        "domain_confidence": float(domain_confidence),
        "domain_explanation": domain_explanation,
        "physical_indices": {
            "alveolar_consolidation_index": alveolar_consolidation_index,
            "bronchial_wetness_index": bronchial_wetness_index,
            "upper_airway_dryness_index": upper_airway_dryness_index,
            "expiratory_effort_index": expiratory_effort_index,
        },
        "symptom_similarity_summary": symptom_similarity_summary,
    }
