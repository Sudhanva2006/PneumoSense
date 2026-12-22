"""Physics-driven cough mechanics, vocal-tract resonator, and lung acoustics engine.

All computations operate deterministically on standardized 16 kHz mono audio
after a 100-4000 Hz 4th-order zero-phase Butterworth bandpass (sosfiltfilt) and
spectral magnitude noise reduction. Zero synthetic overrides or hardcoded labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt
from scipy.stats import kurtosis

from .noise_reduction import spectral_noise_reduction

TARGET_SAMPLE_RATE = 16000
SPEED_OF_SOUND_AIRWAY_MS = 350.0  # Warm humidified airway gas (~37 C)
LPC_SAMPLE_RATE = 10000
LPC_ORDER = 8  # At 10 kHz, order 8 isolates up to 4 clean quarter-wave vocal-tract formants
PEDIATRIC_DOMAIN_STATS_PATH = (
    Path(__file__).resolve().parents[2] / "artifacts" / "pediatric_domain_stats.npz"
)

PHYSICS_FEATURE_NAMES: tuple[str, ...] = (
    "explosive_ms",
    "expiratory_ms",
    "voiced_tail_ms",
    "phase1_crest_factor",
    "phase1_rise_time_ms",
    "phase1_kurtosis",
    "f0_hz",
    "f0_iqr_hz",
    "voiced_fraction",
    "formant_f1_hz",
    "formant_f2_hz",
    "formant_f3_hz",
    "formant_dispersion_hz",
    "estimated_vtl_cm",
    "alveolar_consolidation_ratio",
    "low_high_ratio",
    "spectral_slope_db_oct",
    "rattle_modulation_energy",
    "rattle_zcr_flux",
    "tkeo_temporal_variance",
    "spectral_entropy",
    "high_freq_energy_ratio",
    "spectral_centroid_delta_hz",
    "spectral_flatness",
)


@dataclass(frozen=True)
class CoughPhaseSegmentation:
    """Segmented cough audio arrays and normalized timeline boundaries."""

    event_samples: np.ndarray
    phase1_explosive: np.ndarray
    phase2_expiratory: np.ndarray
    phase3_voiced_tail: np.ndarray
    event_start_sec: float
    event_end_sec: float
    explosive_ms: float
    expiratory_ms: float
    voiced_tail_ms: float
    phase_bounds: dict[str, dict[str, float]]
    phase_confidence: str
    phase1_crest_factor: float
    phase1_rise_time_ms: float
    phase1_kurtosis: float
    tkeo_envelope: list[float]
    tkeo_temporal_variance: float


def _safe_float(value: float, default: float = 0.0) -> float:
    v = float(value)
    return v if np.isfinite(v) else default


def _clamp_pct(value: float) -> float:
    return round(float(np.clip(_safe_float(value, 0.0), 0.0, 100.0)), 1)


def _butterworth_bandpass(
    samples: np.ndarray,
    sample_rate: int,
    lowcut_hz: float = 100.0,
    highcut_hz: float = 4000.0,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase 4th-order Butterworth bandpass filter via SOS sections."""
    audio = np.asarray(samples, dtype=np.float64).reshape(-1)
    if audio.size < 32 or sample_rate <= 0:
        return audio.astype(np.float32, copy=False)
    nyquist = 0.5 * sample_rate
    low = max(1e-4, lowcut_hz / nyquist)
    high = min(0.99, highcut_hz / nyquist)
    if low >= high:
        return audio.astype(np.float32, copy=False)
    sos = butter(order, [low, high], btype="bandpass", output="sos")
    filtered = sosfiltfilt(sos, audio)
    return np.nan_to_num(filtered, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )


def condition_cough_signal(
    samples: np.ndarray,
    sample_rate: int,
    *,
    apply_noise_reduction: bool = True,
) -> tuple[np.ndarray, int]:
    """Standardize audio to 16 kHz mono, 100-4000 Hz bandpass, spectral denoise, peak-norm."""
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise ValueError("Cannot condition empty audio array")
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    audio = audio - float(np.mean(audio))

    sr = int(sample_rate)
    if sr != TARGET_SAMPLE_RATE and sr > 0:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SAMPLE_RATE).astype(
            np.float32, copy=False
        )
        sr = TARGET_SAMPLE_RATE

    filtered = _butterworth_bandpass(audio, sr, 100.0, 4000.0, order=4)
    if apply_noise_reduction and filtered.size >= 512:
        try:
            filtered = spectral_noise_reduction(filtered, sr)
        except Exception:
            pass

    peak = float(np.max(np.abs(filtered)))
    if peak > np.finfo(np.float32).eps:
        filtered = (filtered / peak).astype(np.float32, copy=False)
    return np.ascontiguousarray(filtered, dtype=np.float32), sr


def compute_tkeo(samples: np.ndarray) -> np.ndarray:
    """Compute discrete Teager-Kaiser Energy Operator: Psi[x(n)] = x(n)^2 - x(n-1)x(n+1)."""
    x = np.asarray(samples, dtype=np.float64).reshape(-1)
    if x.size < 3:
        return np.zeros_like(x)
    psi = np.zeros_like(x)
    psi[1:-1] = x[1:-1] ** 2 - x[:-2] * x[2:]
    psi[0] = psi[1]
    psi[-1] = psi[-2]
    return psi


def _downsample_envelope(values: np.ndarray, target_points: int = 300) -> list[float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return [0.0] * target_points
    peak = float(np.max(np.abs(arr)))
    if peak > 1e-12:
        arr = arr / peak
    if arr.size <= target_points:
        padded = np.pad(arr, (0, target_points - arr.size), mode="constant")
        return [round(float(np.clip(v, 0.0, 1.0)), 4) for v in padded]
    edges = np.linspace(0, arr.size, target_points + 1, dtype=int)
    out: list[float] = []
    for i in range(target_points):
        s, e = edges[i], max(edges[i] + 1, edges[i + 1])
        out.append(round(float(np.clip(np.max(arr[s:e]), 0.0, 1.0)), 4))
    return out


def _estimate_periodicity_score(samples: np.ndarray, sr: int) -> float:
    """Normalized autocorrelation peak in human pitch lag range (65-550 Hz)."""
    x = np.asarray(samples, dtype=np.float64).reshape(-1)
    if x.size < 256:
        return 0.0
    x = x - np.mean(x)
    denom = float(np.dot(x, x))
    if denom <= 1e-12:
        return 0.0
    ac = np.correlate(x, x, mode="full")[x.size - 1 :] / denom
    min_lag = max(1, int(sr / 550.0))
    max_lag = min(ac.size - 1, int(sr / 65.0))
    if max_lag <= min_lag:
        return 0.0
    return float(np.clip(np.max(ac[min_lag : max_lag + 1]), 0.0, 1.0))


def segment_cough_phases_tkeo(
    samples: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE
) -> CoughPhaseSegmentation:
    """Isolate dominant cough event via TKEO and decompose into 3 physiological phases.

    Phase 1: Explosive opening burst (glottal release transient, ~30-80 ms)
    Phase 2: Forced expiratory turbulent flow (~80-300 ms)
    Phase 3: Voiced / adductive tail (final ~50-150 ms periodic decay)
    """
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    n = audio.size
    sr = int(sample_rate)
    total_sec = n / max(1, sr)

    if n < max(64, int(0.05 * sr)):
        empty_bounds = {
            "explosive": {"start_sec": 0.0, "end_sec": round(total_sec, 4), "start_ratio": 0.0, "end_ratio": 1.0},
            "expiratory": {"start_sec": 0.0, "end_sec": round(total_sec, 4), "start_ratio": 0.0, "end_ratio": 1.0},
            "voiced_tail": {"start_sec": 0.0, "end_sec": round(total_sec, 4), "start_ratio": 0.0, "end_ratio": 1.0},
        }
        return CoughPhaseSegmentation(
            event_samples=audio,
            phase1_explosive=audio,
            phase2_expiratory=audio,
            phase3_voiced_tail=audio,
            event_start_sec=0.0,
            event_end_sec=total_sec,
            explosive_ms=round(total_sec * 1000.0, 1),
            expiratory_ms=0.0,
            voiced_tail_ms=0.0,
            phase_bounds=empty_bounds,
            phase_confidence="fallback_short_signal",
            phase1_crest_factor=1.0,
            phase1_rise_time_ms=0.0,
            phase1_kurtosis=3.0,
            tkeo_envelope=_downsample_envelope(np.abs(audio), 300),
            tkeo_temporal_variance=0.0,
        )

    psi = np.abs(compute_tkeo(audio))
    win_len = max(5, int(round(0.008 * sr)))  # 8 ms smoothing kernel
    kernel = np.hanning(win_len)
    kernel /= np.sum(kernel)
    psi_smooth = np.convolve(psi, kernel, mode="same")

    peak_idx = int(np.argmax(psi_smooth))
    peak_val = float(psi_smooth[peak_idx]) + 1e-12

    # Locate dominant cough onset and offset around peak TKEO
    onset_thresh = 0.06 * peak_val
    max_lookback = int(0.08 * sr)
    onset_idx = peak_idx
    low_bound = max(0, peak_idx - max_lookback)
    while onset_idx > low_bound and psi_smooth[onset_idx - 1] >= onset_thresh:
        onset_idx -= 1
    # Keep at least 15 ms before peak if available for rise-time capture
    onset_idx = max(0, min(onset_idx, peak_idx - int(0.015 * sr)))

    offset_thresh = 0.025 * peak_val
    max_lookforward = int(0.60 * sr)
    high_bound = min(n, peak_idx + max_lookforward)
    offset_idx = peak_idx
    quiet_run = 0
    quiet_limit = int(0.045 * sr)
    while offset_idx < high_bound - 1:
        offset_idx += 1
        if psi_smooth[offset_idx] < offset_thresh:
            quiet_run += 1
            if quiet_run >= quiet_limit:
                offset_idx = max(peak_idx + int(0.04 * sr), offset_idx - quiet_limit)
                break
        else:
            quiet_run = 0

    if offset_idx - onset_idx < int(0.08 * sr):
        onset_idx = max(0, peak_idx - int(0.04 * sr))
        offset_idx = min(n, onset_idx + int(0.20 * sr))

    event_audio = audio[onset_idx:offset_idx]
    ev_len = event_audio.size

    # Phase 1: Explosive opening burst (~30-80 ms centered on glottal release)
    p1_target_end = min(offset_idx, max(onset_idx + int(0.030 * sr), peak_idx + int(0.040 * sr)))
    p1_end = min(p1_target_end, onset_idx + int(0.080 * sr))
    p1_end = max(onset_idx + min(ev_len, int(0.025 * sr)), p1_end)

    remaining = offset_idx - p1_end
    if remaining >= int(0.140 * sr):
        # Allocate Phase 3 voiced tail (50-150 ms) and Phase 2 expiratory flow (80-300 ms)
        p3_len = int(np.clip(round(0.28 * remaining), int(0.050 * sr), int(0.150 * sr)))
        p2_end = max(p1_end + int(0.080 * sr), offset_idx - p3_len)
        p2_end = min(p2_end, p1_end + int(0.300 * sr))
        p3_start = p2_end
        p3_end = min(offset_idx, p3_start + int(0.150 * sr))
        phase_mode = "full_3phase"
    elif remaining >= int(0.070 * sr):
        p2_end = p1_end + int(round(0.65 * remaining))
        p3_start = p2_end
        p3_end = offset_idx
        phase_mode = "compressed_3phase"
    else:
        p2_end = offset_idx
        p3_start = onset_idx
        p3_end = offset_idx
        phase_mode = "fallback_full_segment"

    p1 = audio[onset_idx:p1_end]
    p2 = audio[p1_end:p2_end] if p2_end > p1_end + 16 else event_audio
    p3 = audio[p3_start:p3_end] if p3_end > p3_start + 16 else event_audio

    # Check periodicity of Phase 3 tail
    tail_periodicity = _estimate_periodicity_score(p3, sr)
    if phase_mode == "full_3phase" and tail_periodicity >= 0.30:
        phase_confidence = "high"
    elif phase_mode in {"full_3phase", "compressed_3phase"} and tail_periodicity >= 0.16:
        phase_confidence = "moderate"
    else:
        phase_confidence = "fallback_full_segment"

    # Phase 1 mechanical metrics
    p1_f64 = np.asarray(p1, dtype=np.float64)
    p1_rms = float(np.sqrt(np.mean(np.square(p1_f64)))) + 1e-9
    p1_peak = float(np.max(np.abs(p1_f64)))
    p1_crest = float(np.clip(p1_peak / p1_rms, 1.0, 25.0))
    p1_kurt = float(kurtosis(p1_f64, fisher=False)) if p1_f64.size >= 8 else 3.0
    p1_kurt = float(np.clip(_safe_float(p1_kurt, 3.0), 1.0, 60.0))

    # Rise time (10% -> 90% of peak TKEO inside Phase 1)
    p1_env = psi_smooth[onset_idx:p1_end]
    p1_env_peak = float(np.max(p1_env)) + 1e-12
    p1_peak_rel = int(np.argmax(p1_env))
    pre_peak = p1_env[: p1_peak_rel + 1]
    idx_10 = int(np.argmax(pre_peak >= 0.10 * p1_env_peak)) if np.any(pre_peak >= 0.10 * p1_env_peak) else 0
    idx_90 = int(np.argmax(pre_peak >= 0.90 * p1_env_peak)) if np.any(pre_peak >= 0.90 * p1_env_peak) else p1_peak_rel
    rise_time_ms = max(0.5, ((max(idx_90, idx_10 + 1) - idx_10) / sr) * 1000.0)

    # Normalized TKEO temporal variance over active event (muzzle/mucus flutter proxy)
    ev_psi = psi_smooth[onset_idx:offset_idx]
    ev_psi_mean = float(np.mean(ev_psi)) + 1e-12
    tkeo_var = float(np.clip(np.var(ev_psi / ev_psi_mean), 0.0, 25.0))

    def _bound(s_i: int, e_i: int) -> dict[str, float]:
        s_s = s_i / sr
        e_s = e_i / sr
        return {
            "start_sec": round(float(s_s), 4),
            "end_sec": round(float(e_s), 4),
            "start_ratio": round(float(np.clip(s_i / max(1, n), 0.0, 1.0)), 4),
            "end_ratio": round(float(np.clip(e_i / max(1, n), 0.0, 1.0)), 4),
        }

    p1_ms = ((p1_end - onset_idx) / sr) * 1000.0
    p2_ms = ((p2_end - p1_end) / sr) * 1000.0 if p2_end > p1_end else 0.0
    p3_ms = ((p3_end - p3_start) / sr) * 1000.0 if phase_mode != "fallback_full_segment" else 0.0

    return CoughPhaseSegmentation(
        event_samples=event_audio,
        phase1_explosive=p1,
        phase2_expiratory=p2,
        phase3_voiced_tail=p3,
        event_start_sec=round(float(onset_idx / sr), 4),
        event_end_sec=round(float(offset_idx / sr), 4),
        explosive_ms=round(float(p1_ms), 1),
        expiratory_ms=round(float(p2_ms), 1),
        voiced_tail_ms=round(float(p3_ms), 1),
        phase_bounds={
            "explosive": _bound(onset_idx, p1_end),
            "expiratory": _bound(p1_end, p2_end if p2_end > p1_end else offset_idx),
            "voiced_tail": _bound(p3_start, p3_end),
        },
        phase_confidence=phase_confidence,
        phase1_crest_factor=round(p1_crest, 3),
        phase1_rise_time_ms=round(float(rise_time_ms), 2),
        phase1_kurtosis=round(p1_kurt, 3),
        tkeo_envelope=_downsample_envelope(psi_smooth, 300),
        tkeo_temporal_variance=round(tkeo_var, 4),
    )


def estimate_f0_physics(
    samples: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE
) -> dict[str, float]:
    """Estimate F0 (Hz) on voiced, energetic frames using LPC-residual autocorrelation + YIN.

    Inverse-filtering removes vocal-tract formant resonances (F1-F3) so neither
    low-frequency adult formants nor sub-harmonic lags (F0/2, F0/3) corrupt pitch.
    """
    from scipy.signal import lfilter

    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size < 256:
        return {"f0_hz": 0.0, "f0_iqr_hz": 0.0, "voiced_fraction": 0.0}

    min_frame = 1024
    padded = (
        np.pad(audio, (0, min_frame - audio.size), mode="constant")
        if audio.size < min_frame
        else audio
    )
    frame_length = min_frame
    hop_length = 160

    # Compute whitened glottal-source residual via LPC inverse filtering (removes formant peaks)
    residual = padded.astype(np.float64)
    try:
        win_full = residual * np.hamming(residual.size)
        if float(np.sqrt(np.mean(win_full ** 2))) > 1e-6:
            a_lpc = librosa.lpc(win_full, order=12)
            cand_res = lfilter(a_lpc, [1.0], residual)
            if np.isfinite(cand_res).all() and float(np.max(np.abs(cand_res))) > 1e-6:
                residual = cand_res
    except Exception:
        pass

    rms = librosa.feature.rms(
        y=padded, frame_length=512, hop_length=hop_length, center=True
    )[0]
    n_frames = rms.size
    if n_frames == 0:
        return {"f0_hz": 0.0, "f0_iqr_hz": 0.0, "voiced_fraction": 0.0}

    rms_thresh = float(np.percentile(rms, 40))
    voiced_vals: list[float] = []
    half = frame_length // 2
    min_lag = max(2, int(sample_rate / 550.0))
    max_lag = int(sample_rate / 65.0)

    for i in range(n_frames):
        if rms[i] < rms_thresh:
            continue
        center = i * hop_length
        start = max(0, center - half)
        end = min(residual.size, center + half)
        frame = residual[start:end]
        if frame.size < 512:
            continue
        frame = frame - np.mean(frame)
        denom = float(np.dot(frame, frame))
        if denom <= 1e-12:
            continue
        ac = np.correlate(frame, frame, mode="full")[frame.size - 1 :] / denom
        hi_lag = min(ac.size - 1, max_lag)
        if hi_lag <= min_lag:
            continue
        seg_ac = ac[min_lag : hi_lag + 1]
        global_max = float(np.max(seg_ac))
        if global_max < 0.14:
            continue

        # On a whitened residual, pick the SHORTEST strong local maximum >= 0.85 * global_max
        best_lag = min_lag + int(np.argmax(seg_ac))
        for j in range(1, seg_ac.size - 1):
            if (
                seg_ac[j] >= max(0.14, 0.85 * global_max)
                and seg_ac[j] >= seg_ac[j - 1]
                and seg_ac[j] >= seg_ac[j + 1]
            ):
                best_lag = min_lag + j
                break

        f_est = sample_rate / float(best_lag)
        if 68.0 <= f_est <= 540.0:
            voiced_vals.append(f_est)

    voiced_fraction = len(voiced_vals) / max(1, n_frames)
    if len(voiced_vals) >= 1:
        arr = np.asarray(voiced_vals, dtype=np.float64)
        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        return {
            "f0_hz": round(float(q50), 1),
            "f0_iqr_hz": round(float(q75 - q25), 1),
            "voiced_fraction": round(float(voiced_fraction), 3),
        }

    # Fallback: YIN on the whitened residual (avoids locking onto F1 formant resonance)
    yin = librosa.yin(
        residual.astype(np.float32),
        fmin=65,
        fmax=550,
        sr=sample_rate,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    n_y = min(yin.size, rms.size)
    mask = (rms[:n_y] >= rms_thresh) & (yin[:n_y] >= 68.0) & (yin[:n_y] <= 540.0)
    if np.any(mask):
        arr = yin[:n_y][mask]
        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        return {
            "f0_hz": round(float(q50), 1),
            "f0_iqr_hz": round(float(q75 - q25), 1),
            "voiced_fraction": round(float(voiced_fraction), 3),
        }
    return {
        "f0_hz": round(float(np.median(yin)), 1),
        "f0_iqr_hz": 0.0,
        "voiced_fraction": round(float(voiced_fraction), 3),
    }


def _extract_lpc_formants_single(
    frame_10k: np.ndarray, sr_lpc: int = LPC_SAMPLE_RATE, order: int = LPC_ORDER
) -> list[float]:
    if frame_10k.size < order + 32:
        return []
    # Pre-emphasis y[n] = x[n] - 0.97 * x[n-1]
    pre = np.append(frame_10k[0], frame_10k[1:] - 0.97 * frame_10k[:-1]).astype(
        np.float64
    )
    windowed = pre * np.hamming(pre.size)
    if float(np.sqrt(np.mean(windowed ** 2))) <= 1e-7:
        return []
    try:
        coeffs = librosa.lpc(windowed, order=order)
        roots = np.roots(coeffs)
    except Exception:
        return []

    roots = roots[np.imag(roots) > 0.0]
    if roots.size == 0:
        return []
    angles = np.arctan2(np.imag(roots), np.real(roots))
    freqs = angles * (sr_lpc / (2.0 * np.pi))
    mags = np.clip(np.abs(roots), 1e-6, 0.99999)
    bws = -(sr_lpc / (2.0 * np.pi)) * np.log(mags)

    valid = sorted(
        float(f)
        for f, bw in zip(freqs, bws)
        if 280.0 <= f <= 4700.0 and bw < 260.0
    )
    if len(valid) < 2:
        # Fallback for breathy/noisy real cough bursts
        valid = sorted(
            float(f)
            for f, bw in zip(freqs, bws)
            if 260.0 <= f <= 4700.0 and bw < 480.0
        )
    if len(valid) < 2:
        valid = sorted(
            float(f)
            for f, bw in zip(freqs, bws)
            if 250.0 <= f <= 4700.0 and bw < 850.0
        )
    # Deduplicate near-identical poles within 320 Hz
    deduped: list[float] = []
    for f in valid:
        if not deduped or (f - deduped[-1]) >= 320.0:
            deduped.append(f)
    return deduped[:4]


def estimate_vocal_tract_length_lpc(
    samples: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE
) -> dict[str, Any]:
    """Estimate F1-F3 formants, formant dispersion Delta-F, and vocal-tract length L (cm).

    Quarter-wave acoustic tube physics (c = 350 m/s in warm humidified airway gas):
        F_n ~ (2n - 1) * c / (4L),   Delta-F = c / (2L)  =>  L = c / (2 * Delta-F)
    """
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size < 256:
        return {
            "formants_hz": [],
            "formant_dispersion_hz": 0.0,
            "estimated_vtl_cm": 0.0,
            "lpc_valid": False,
        }

    # Resample 16 kHz -> 10 kHz deterministically
    if sample_rate == 16000:
        audio_10k = resample_poly(audio.astype(np.float64), up=5, down=8)
    elif sample_rate != LPC_SAMPLE_RATE:
        audio_10k = librosa.resample(
            audio, orig_sr=sample_rate, target_sr=LPC_SAMPLE_RATE
        ).astype(np.float64)
    else:
        audio_10k = audio.astype(np.float64)

    win = int(0.050 * LPC_SAMPLE_RATE)  # 50 ms analysis frames
    hop = int(0.025 * LPC_SAMPLE_RATE)
    f1_list: list[float] = []
    f2_list: list[float] = []
    f3_list: list[float] = []

    if audio_10k.size <= win:
        cand = _extract_lpc_formants_single(audio_10k, LPC_SAMPLE_RATE, LPC_ORDER)
        if len(cand) >= 1:
            f1_list.append(cand[0])
        if len(cand) >= 2:
            f2_list.append(cand[1])
        if len(cand) >= 3:
            f3_list.append(cand[2])
    else:
        frame_energies = [
            float(np.mean(audio_10k[s : s + win] ** 2))
            for s in range(0, audio_10k.size - win + 1, hop)
        ]
        energy_thresh = max(1e-8, float(np.percentile(frame_energies, 40)))
        for idx, s in enumerate(range(0, audio_10k.size - win + 1, hop)):
            if frame_energies[idx] < energy_thresh:
                continue
            cand = _extract_lpc_formants_single(
                audio_10k[s : s + win], LPC_SAMPLE_RATE, LPC_ORDER
            )
            if len(cand) >= 2:
                f1_list.append(cand[0])
                f2_list.append(cand[1])
                if len(cand) >= 3:
                    f3_list.append(cand[2])

    # Fallback to whole window if frame-level extraction had too few stable poles
    if not f2_list:
        cand = _extract_lpc_formants_single(audio_10k, LPC_SAMPLE_RATE, LPC_ORDER)
        if len(cand) >= 1:
            f1_list.append(cand[0])
        if len(cand) >= 2:
            f2_list.append(cand[1])
        if len(cand) >= 3:
            f3_list.append(cand[2])

    formants: list[float] = []
    if f1_list:
        formants.append(round(float(np.median(f1_list)), 1))
    if f2_list:
        formants.append(round(float(np.median(f2_list)), 1))
    if f3_list:
        formants.append(round(float(np.median(f3_list)), 1))

    if len(formants) >= 2:
        # Fitch (1997) quarter-wave resonator fit: F_n ≈ (n - 0.5) * Delta_F
        # => Delta_F = sum((n - 0.5) * F_n) / sum((n - 0.5)^2),  L = c / (2 * Delta_F)
        n_idx = np.arange(1, len(formants) + 1, dtype=np.float64) - 0.5
        f_arr = np.asarray(formants, dtype=np.float64)
        delta_f_raw = float(np.dot(n_idx, f_arr) / np.dot(n_idx, n_idx))
        delta_f = float(np.clip(delta_f_raw, 700.0, 2500.0))
        vtl_m = SPEED_OF_SOUND_AIRWAY_MS / (2.0 * delta_f)
        vtl_cm = float(np.clip(vtl_m * 100.0, 7.0, 22.0))
        return {
            "formants_hz": formants,
            "formant_dispersion_hz": round(delta_f_raw, 1),
            "estimated_vtl_cm": round(vtl_cm, 2),
            "lpc_valid": True,
        }

    return {
        "formants_hz": formants,
        "formant_dispersion_hz": 0.0,
        "estimated_vtl_cm": 0.0,
        "lpc_valid": False,
    }


def load_pediatric_domain_stats(
    stats_path: Path | str = PEDIATRIC_DOMAIN_STATS_PATH,
) -> dict[str, np.ndarray] | None:
    path = Path(stats_path)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as archive:
        return {k: np.asarray(archive[k]) for k in archive.files}


def compute_mahalanobis_ood(
    handcrafted_features: np.ndarray | None,
    *,
    scaler: Any = None,
    domain_stats: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute ridge-regularized Mahalanobis distance & pediatric cohort percentile."""
    if handcrafted_features is None:
        return {
            "mahalanobis_distance": 0.0,
            "ood_z_distance": 0.0,
            "ood_percentile": None,
            "ood_method": "unavailable",
        }

    arr = np.asarray(handcrafted_features, dtype=np.float64).reshape(-1)
    ood_z = 0.0
    if scaler is not None:
        z_sc = scaler.transform(arr.reshape(1, -1))[0]
        ood_z = float(np.sqrt(np.mean(np.square(z_sc))))

    if domain_stats is None:
        domain_stats = load_pediatric_domain_stats()

    if (
        domain_stats is not None
        and "mean" in domain_stats
        and "scale" in domain_stats
        and "precision" in domain_stats
        and arr.size == domain_stats["mean"].size
    ):
        mean = domain_stats["mean"].astype(np.float64)
        scale = np.where(domain_stats["scale"] > 1e-8, domain_stats["scale"], 1.0)
        z = (arr - mean) / scale
        precision = domain_stats["precision"].astype(np.float64)
        quad = float(z @ precision @ z)
        d_m = float(np.sqrt(max(0.0, quad)))
        ref = domain_stats.get("train_distances")
        pct = (
            float(np.mean(ref <= d_m) * 100.0)
            if ref is not None and ref.size > 0
            else None
        )
        if ood_z == 0.0:
            ood_z = float(np.sqrt(np.mean(np.square(z))))
        return {
            "mahalanobis_distance": round(d_m, 3),
            "ood_z_distance": round(ood_z, 3),
            "ood_percentile": round(pct, 1) if pct is not None else None,
            "ood_method": "regularized_mahalanobis",
        }

    return {
        "mahalanobis_distance": round(ood_z * 10.0, 3),
        "ood_z_distance": round(ood_z, 3),
        "ood_percentile": None,
        "ood_method": "rms_z_fallback",
    }


def evaluate_speaker_domain_gate(
    *,
    f0_hz: float,
    estimated_vtl_cm: float,
    formant_dispersion_hz: float,
    spectral_centroid_hz: float,
    mahalanobis_distance: float,
    ood_percentile: float | None,
    ood_z_distance: float,
    lpc_valid: bool,
    voiced_fraction: float,
    age_years: float | None = None,
) -> dict[str, Any]:
    """3-state speaker domain gate: PEDIATRIC_PROFILE | ADULT_PROFILE | BORDERLINE_AMBIGUOUS."""
    reasons: list[str] = []
    adult_score = 0.0
    pediatric_score = 0.0

    # F0 cues (vocal-fold mass physics)
    if f0_hz > 0.0:
        if f0_hz < 185.0:
            adult_score += 2.2
            reasons.append(f"Low fundamental frequency F0={f0_hz:.1f} Hz (<185 Hz adult range)")
        elif f0_hz < 220.0:
            adult_score += 0.9
            reasons.append(f"Borderline F0={f0_hz:.1f} Hz (185–220 Hz adult-female/older-child overlap)")
        elif f0_hz >= 245.0:
            pediatric_score += 1.8
            reasons.append(f"Elevated pediatric F0={f0_hz:.1f} Hz (≥245 Hz)")
        else:
            pediatric_score += 0.6
            reasons.append(f"Upper-borderline F0={f0_hz:.1f} Hz (220–245 Hz)")

    # Vocal-tract length cues (quarter-wave LPC resonator physics)
    if lpc_valid and estimated_vtl_cm > 0.0:
        if estimated_vtl_cm >= 14.2:
            adult_score += 1.8
            reasons.append(
                f"Long estimated vocal tract L̂={estimated_vtl_cm:.2f} cm (≥14.2 cm, ΔF={formant_dispersion_hz:.0f} Hz)"
            )
        elif estimated_vtl_cm <= 12.8:
            pediatric_score += 1.3
            reasons.append(
                f"Short pediatric vocal tract L̂={estimated_vtl_cm:.2f} cm (≤12.8 cm, ΔF={formant_dispersion_hz:.0f} Hz)"
            )
        else:
            reasons.append(
                f"Intermediate vocal tract L̂={estimated_vtl_cm:.2f} cm (12.8–14.2 cm overlap)"
            )

    # Pediatric manifold OOD distance (regularized Mahalanobis)
    if ood_percentile is not None:
        if ood_percentile >= 98.0:
            adult_score += 2.0
            reasons.append(
                f"Extreme OOD distance D_M={mahalanobis_distance:.2f} ({ood_percentile:.1f}th pediatric percentile ≥98th)"
            )
        elif ood_percentile >= 94.0:
            adult_score += 0.7
            reasons.append(
                f"Elevated OOD distance D_M={mahalanobis_distance:.2f} ({ood_percentile:.1f}th pediatric percentile)"
            )
        elif ood_percentile < 88.0:
            pediatric_score += 1.2
            reasons.append(
                f"Within pediatric manifold (D_M={mahalanobis_distance:.2f}, {ood_percentile:.1f}th pct)"
            )
    elif ood_z_distance > 2.35:
        adult_score += 1.4
        reasons.append(f"High standardized z-distance ({ood_z_distance:.2f}σ > 2.35σ)")
    elif ood_z_distance > 0.0 and ood_z_distance <= 1.65:
        pediatric_score += 0.8
        reasons.append(f"Aligned standardized z-distance ({ood_z_distance:.2f}σ)")

    # Spectral centroid secondary resonance cue
    if spectral_centroid_hz >= 1450.0:
        pediatric_score += 0.4
    elif spectral_centroid_hz > 0.0 and spectral_centroid_hz < 900.0:
        adult_score += 0.5

    net = pediatric_score - adult_score

    # Explicit user-provided age overrides ambiguity transparently while keeping acoustic evidence
    if age_years is not None:
        age = float(age_years)
        if age >= 12.0:
            status = "ADULT_PROFILE"
            reasons.insert(0, f"Patient age confirmed as {age:.1f} yrs (≥12 yrs adult)")
        else:
            status = "PEDIATRIC_PROFILE"
            reasons.insert(0, f"Patient age confirmed as {age:.1f} yrs (<12 yrs pediatric)")
        domain_source = "clinical_age_input"
        domain_confidence = 0.96
    else:
        domain_source = "acoustic_physics_3state_gate"
        # Hard safety check for strong adult acoustics or severe OOD
        if (
            (f0_hz > 0.0 and f0_hz < 180.0 and net < 0.8)
            or (ood_percentile is not None and ood_percentile >= 98.0 and net <= 0.6)
            or net <= -0.9
        ):
            status = "ADULT_PROFILE"
        elif net >= 0.85:
            status = "PEDIATRIC_PROFILE"
        else:
            status = "BORDERLINE_AMBIGUOUS"
            reasons.append("Acoustic cues overlap adult-female / older-child ranges — please confirm Age.")

        margin = abs(net)
        domain_confidence = float(np.clip(0.55 + 0.14 * min(3.0, margin), 0.50, 0.97))

    is_pediatric = status == "PEDIATRIC_PROFILE"
    if status == "PEDIATRIC_PROFILE":
        speaker_profile = "Pediatric Profile (0–11 yrs)"
    elif status == "ADULT_PROFILE":
        speaker_profile = "Adult Acoustic Profile (12+ yrs)"
    else:
        speaker_profile = "Borderline / Ambiguous — Confirm Age"

    return {
        "status": status,
        "is_pediatric": is_pediatric,
        "speaker_profile": speaker_profile,
        "domain_source": domain_source,
        "domain_confidence": round(domain_confidence, 3),
        "f0_hz": round(float(f0_hz), 1),
        "formant_dispersion_hz": round(float(formant_dispersion_hz), 1),
        "estimated_vtl_cm": round(float(estimated_vtl_cm), 2),
        "mahalanobis_distance": round(float(mahalanobis_distance), 3),
        "ood_percentile": round(float(ood_percentile), 1) if ood_percentile is not None else None,
        "ood_z_distance": round(float(ood_z_distance), 3),
        "voiced_fraction": round(float(voiced_fraction), 3),
        "gate_reasons": reasons,
        "pediatric_score": round(pediatric_score, 2),
        "adult_score": round(adult_score, 2),
    }


def _compute_psd(samples: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(samples, dtype=np.float64).reshape(-1)
    if x.size < 64:
        return np.array([100.0, 4000.0]), np.array([1e-12, 1e-12])
    n_fft = min(2048, max(256, 2 ** int(np.floor(np.log2(x.size)))))
    stft_mag = np.abs(librosa.stft(x.astype(np.float32), n_fft=n_fft, hop_length=n_fft // 4))
    psd = np.mean(stft_mag ** 2, axis=1)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    return freqs, psd


def extract_acoustic_physics(
    samples: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    *,
    handcrafted_features: np.ndarray | None = None,
    scaler: Any = None,
    domain_stats: dict[str, np.ndarray] | None = None,
    age_years: float | None = None,
    burst_duration_ms: float | None = None,
    already_conditioned: bool = False,
) -> dict[str, Any]:
    """Run full 3-phase TKEO + vocal-tract LPC + fluid-structure lung physics analysis."""
    if already_conditioned:
        cond = np.asarray(samples, dtype=np.float32).reshape(-1)
        bp_clean = cond
        lpc_source = cond
        sr = int(sample_rate)
    else:
        # Clean 100-4000 Hz bandpass for F0 & waveform, and 100-4700 Hz for LPC
        # so short pediatric F3 (~4.2-4.6 kHz) is never truncated by the 4 kHz display filter.
        bp_clean, sr = condition_cough_signal(
            samples, sample_rate, apply_noise_reduction=False
        )
        raw_16k = np.asarray(samples, dtype=np.float32).reshape(-1)
        raw_16k = raw_16k - float(np.mean(raw_16k))
        if sr != TARGET_SAMPLE_RATE and sample_rate > 0:
            raw_16k = librosa.resample(raw_16k, orig_sr=sample_rate, target_sr=TARGET_SAMPLE_RATE).astype(np.float32)
        lpc_source = _butterworth_bandpass(raw_16k, sr, 100.0, 4700.0, order=4)
        cond, sr = condition_cough_signal(
            samples, sample_rate, apply_noise_reduction=True
        )

    if cond.size == 0:
        raise ValueError("Acoustic physics extraction requires non-empty audio")

    # A. 3-Phase TKEO cough segmentation
    phases = segment_cough_phases_tkeo(cond, sr)

    # B. Airway tube & vocal-fold physics (run on clean bandpass slice aligned to active cough event)
    s_i = max(0, int(round(phases.event_start_sec * sr)))
    e_i = min(bp_clean.size, int(round(phases.event_end_sec * sr)))
    clean_event = bp_clean[s_i:e_i] if (e_i - s_i) >= 400 else bp_clean
    lpc_event = lpc_source[s_i : min(lpc_source.size, e_i)] if (e_i - s_i) >= 400 else lpc_source
    f0_info = estimate_f0_physics(clean_event, sr)
    lpc_info = estimate_vocal_tract_length_lpc(lpc_event, sr)
    ood_info = compute_mahalanobis_ood(
        handcrafted_features, scaler=scaler, domain_stats=domain_stats
    )

    # C. Respiratory fluid-structure & lung acoustic physics (primary window: Phase 2)
    p2 = phases.phase2_expiratory if phases.phase2_expiratory.size >= 256 else phases.event_samples
    p1 = phases.phase1_explosive if phases.phase1_explosive.size >= 128 else phases.event_samples
    freqs, psd = _compute_psd(p2, sr)
    eps = 1e-12

    low_e = float(np.sum(psd[(freqs >= 100.0) & (freqs < 550.0)])) + eps
    mid_e = float(np.sum(psd[(freqs >= 550.0) & (freqs < 2000.0)])) + eps
    high_e = float(np.sum(psd[(freqs >= 2000.0) & (freqs <= 4000.0)])) + eps
    tot_e = float(np.sum(psd[(freqs >= 100.0) & (freqs <= 4000.0)])) + eps

    # Log-power ratios (dB-scaled ratios: positive = low-frequency dominance / damping)
    alveolar_consolidation_ratio = float(np.log10(low_e / mid_e))
    low_high_ratio = float(np.log10(low_e / high_e))
    high_freq_energy_ratio = float(high_e / tot_e)

    # Spectral slope (dB/octave) over 150-3800 Hz
    slope_mask = (freqs >= 150.0) & (freqs <= 3800.0)
    if np.count_nonzero(slope_mask) >= 4:
        log2_f = np.log2(freqs[slope_mask])
        psd_db = 10.0 * np.log10(psd[slope_mask] + eps)
        spectral_slope_db_oct = float(np.polyfit(log2_f, psd_db, deg=1)[0])
    else:
        spectral_slope_db_oct = 0.0

    # Spectral entropy (Shannon entropy of normalized PSD over 100-4000 Hz)
    band_psd = psd[(freqs >= 100.0) & (freqs <= 4000.0)]
    if band_psd.size >= 2:
        p_norm = band_psd / (float(np.sum(band_psd)) + eps)
        spectral_entropy = float(
            -np.sum(p_norm * np.log(p_norm + eps)) / np.log(band_psd.size)
        )
        spectral_entropy = float(np.clip(spectral_entropy, 0.0, 1.0))
    else:
        spectral_entropy = 0.0

    # Bronchial secretion rattle / Hilbert envelope modulation index (15-60 Hz)
    p2_f64 = np.asarray(p2, dtype=np.float64)
    analytic_env = np.abs(hilbert(p2_f64))
    env_ac = analytic_env - float(np.mean(analytic_env))
    env_total_e = float(np.mean(env_ac ** 2)) + eps
    if env_ac.size >= 64:
        nyq = 0.5 * sr
        sos_mod = butter(3, [15.0 / nyq, 60.0 / nyq], btype="bandpass", output="sos")
        try:
            env_mod = sosfiltfilt(sos_mod, env_ac)
            rattle_mod_energy = float(np.clip(np.mean(env_mod ** 2) / env_total_e, 0.0, 1.0))
        except Exception:
            rattle_mod_energy = 0.0
    else:
        rattle_mod_energy = 0.0

    # Micro-burst zero-crossing flux inside Phase 2
    zcr_frames = librosa.feature.zero_crossing_rate(
        p2.astype(np.float32), frame_length=min(256, max(32, p2.size)), hop_length=80
    )[0]
    rattle_zcr_flux = float(np.std(zcr_frames)) if zcr_frames.size >= 2 else 0.0

    # Spectral centroid & trajectory across Phase 1 -> Phase 2
    n_fft_c = min(512, max(128, 2 ** int(np.floor(np.log2(max(128, p2.size))))))
    c_p2 = float(
        np.mean(
            librosa.feature.spectral_centroid(
                y=p2.astype(np.float32), sr=sr, n_fft=n_fft_c, hop_length=max(32, n_fft_c // 4)
            )[0]
        )
    )
    n_fft_p1 = min(512, max(128, 2 ** int(np.floor(np.log2(max(128, p1.size))))))
    c_p1 = float(
        np.mean(
            librosa.feature.spectral_centroid(
                y=p1.astype(np.float32), sr=sr, n_fft=n_fft_p1, hop_length=max(32, n_fft_p1 // 4)
            )[0]
        )
    )
    centroid_delta = c_p2 - c_p1
    centroid_full = float(
        np.mean(
            librosa.feature.spectral_centroid(
                y=phases.event_samples.astype(np.float32),
                sr=sr,
                n_fft=min(512, max(128, 2 ** int(np.floor(np.log2(max(128, phases.event_samples.size)))))),
                hop_length=160,
            )[0]
        )
    )
    rolloff_full = float(
        np.mean(
            librosa.feature.spectral_rolloff(
                y=phases.event_samples.astype(np.float32),
                sr=sr,
                n_fft=min(512, max(128, 2 ** int(np.floor(np.log2(max(128, phases.event_samples.size)))))),
                hop_length=160,
            )[0]
        )
    )
    flatness = float(
        np.mean(
            librosa.feature.spectral_flatness(
                y=p2.astype(np.float32), n_fft=n_fft_c, hop_length=max(32, n_fft_c // 4)
            )[0]
        )
    )

    # Cough-event validator (real burst dynamics vs stationary hum/speech)
    duration_ms = (
        float(burst_duration_ms)
        if burst_duration_ms is not None
        else (cond.size / max(1, sr)) * 1000.0
    )
    rms_env = librosa.feature.rms(y=cond, frame_length=400, hop_length=160, center=True)[0]
    peak_rms = float(np.max(rms_env)) if rms_env.size else float(np.sqrt(np.mean(cond ** 2)))
    median_rms = float(np.median(rms_env)) + 1e-8
    burst_ratio = peak_rms / median_rms
    full_crest = float(np.max(np.abs(cond))) / (float(np.sqrt(np.mean(cond ** 2))) + 1e-8)
    is_valid_duration = 85.0 <= duration_ms <= 4500.0
    has_explosive_burst = full_crest >= 1.9 or burst_ratio >= 1.30
    is_cough_event = bool(is_valid_duration and has_explosive_burst)
    cough_confidence = round(
        float(
            np.clip(
                0.35 * min(1.0, full_crest / 4.5)
                + 0.40 * min(1.0, burst_ratio / 3.0)
                + (0.25 if is_valid_duration else 0.0),
                0.05,
                0.99,
            )
        ),
        3,
    )
    cough_validation_note = (
        f"Explosive cough transient verified (crest={full_crest:.2f}, "
        f"burst ratio={burst_ratio:.2f}x, duration={duration_ms:.0f} ms)."
        if is_cough_event
        else (
            f"Non-cough / stationary audio detected (crest={full_crest:.2f}, "
            f"burst ratio={burst_ratio:.2f}x, duration={duration_ms:.0f} ms). "
            "Please produce a clear cough burst into the microphone."
        )
    )

    # Evaluate 3-state speaker domain gate
    domain_gate = evaluate_speaker_domain_gate(
        f0_hz=f0_info["f0_hz"],
        estimated_vtl_cm=lpc_info["estimated_vtl_cm"],
        formant_dispersion_hz=lpc_info["formant_dispersion_hz"],
        spectral_centroid_hz=centroid_full,
        mahalanobis_distance=ood_info["mahalanobis_distance"],
        ood_percentile=ood_info["ood_percentile"],
        ood_z_distance=ood_info["ood_z_distance"],
        lpc_valid=bool(lpc_info["lpc_valid"]),
        voiced_fraction=f0_info["voiced_fraction"],
        age_years=age_years,
    )
    domain_gate["formants_hz"] = lpc_info["formants_hz"]
    domain_gate["f0_iqr_hz"] = f0_info["f0_iqr_hz"]
    domain_gate["lpc_valid"] = bool(lpc_info["lpc_valid"])

    # Human-readable normalized 0-100 physical biomarker meters (backward compatible with bio_acoustics UI)
    low_mid_linear = low_e / mid_e
    alveolar_idx = _clamp_pct(100.0 * (1.0 - np.exp(-low_mid_linear / 1.15)))
    wetness_idx = _clamp_pct(
        48.0 * min(1.0, rattle_mod_energy * 2.2)
        + 30.0 * min(1.0, flatness * 6.0)
        + 22.0 * min(1.0, phases.tkeo_temporal_variance / 6.0)
    )
    short_bonus = max(0.0, (120.0 - phases.explosive_ms) / 120.0)
    dryness_idx = _clamp_pct(74.0 * min(1.0, high_freq_energy_ratio * 2.6) + 26.0 * short_bonus)
    effort_idx = _clamp_pct(
        52.0 * min(1.0, float(np.sqrt(np.mean(cond ** 2))) / 0.24)
        + 48.0 * min(1.0, max(0.0, (phases.phase1_crest_factor - 1.8) / 7.5))
    )
    rattle_modulation_index = _clamp_pct(
        60.0 * min(1.0, rattle_mod_energy * 2.0)
        + 25.0 * min(1.0, rattle_zcr_flux * 5.0)
        + 15.0 * min(1.0, phases.tkeo_temporal_variance / 8.0)
    )

    # Factual, evidence-based physics summary
    dominant_sig = max(
        [
            ("low-frequency alveolar damping", alveolar_idx),
            ("secretion/mucus envelope modulation", wetness_idx),
            ("dry high-frequency upper-airway sharpness", dryness_idx),
        ],
        key=lambda item: item[1],
    )
    vtl_text = (
        f"L̂={lpc_info['estimated_vtl_cm']:.1f} cm"
        if lpc_info["lpc_valid"]
        else "L̂=unavailable"
    )
    if domain_gate["status"] == "ADULT_PROFILE":
        physics_summary = (
            f"Adult vocal-tract profile detected (F0={f0_info['f0_hz']:.1f} Hz, {vtl_text}, "
            f"D_M={ood_info['mahalanobis_distance']:.2f}). Dominant acoustic feature: {dominant_sig[0]} "
            f"(dryness={dryness_idx:.0f}% vs wetness={wetness_idx:.0f}%, spectral slope={spectral_slope_db_oct:+.2f} dB/oct, "
            f"entropy={spectral_entropy:.2f}). Pediatric pneumonia classifier bypassed to prevent false pediatric alarm."
        )
    elif domain_gate["status"] == "BORDERLINE_AMBIGUOUS":
        physics_summary = (
            f"Borderline speaker acoustics (F0={f0_info['f0_hz']:.1f} Hz, {vtl_text}, "
            f"D_M={ood_info['mahalanobis_distance']:.2f}). Measured {dominant_sig[0]} "
            f"(alveolar ratio={alveolar_consolidation_ratio:+.2f}, rattle={rattle_modulation_index:.0f}%, "
            f"entropy={spectral_entropy:.2f}). Confirm patient age before interpreting pediatric pneumonia score."
        )
    else:
        physics_summary = (
            f"Pediatric vocal profile aligned (F0={f0_info['f0_hz']:.1f} Hz, {vtl_text}, "
            f"D_M={ood_info['mahalanobis_distance']:.2f}). Dominant signature: {dominant_sig[0]} "
            f"(consolidation ratio={alveolar_consolidation_ratio:+.2f}, slope={spectral_slope_db_oct:+.2f} dB/oct, "
            f"rattle={rattle_modulation_index:.0f}%, entropy={spectral_entropy:.2f})."
        )

    f1 = lpc_info["formants_hz"][0] if len(lpc_info["formants_hz"]) >= 1 else 0.0
    f2 = lpc_info["formants_hz"][1] if len(lpc_info["formants_hz"]) >= 2 else 0.0
    f3 = lpc_info["formants_hz"][2] if len(lpc_info["formants_hz"]) >= 3 else 0.0

    physics_vector = np.asarray(
        [
            phases.explosive_ms,
            phases.expiratory_ms,
            phases.voiced_tail_ms,
            phases.phase1_crest_factor,
            phases.phase1_rise_time_ms,
            phases.phase1_kurtosis,
            f0_info["f0_hz"],
            f0_info["f0_iqr_hz"],
            f0_info["voiced_fraction"],
            f1,
            f2,
            f3,
            lpc_info["formant_dispersion_hz"],
            lpc_info["estimated_vtl_cm"],
            alveolar_consolidation_ratio,
            low_high_ratio,
            spectral_slope_db_oct,
            rattle_mod_energy,
            rattle_zcr_flux,
            phases.tkeo_temporal_variance,
            spectral_entropy,
            high_freq_energy_ratio,
            centroid_delta,
            flatness,
        ],
        dtype=np.float32,
    )
    physics_vector = np.nan_to_num(physics_vector, nan=0.0, posinf=0.0, neginf=0.0)

    cough_phases_payload = {
        "explosive_ms": phases.explosive_ms,
        "expiratory_ms": phases.expiratory_ms,
        "voiced_tail_ms": phases.voiced_tail_ms,
        "event_start_sec": phases.event_start_sec,
        "event_end_sec": phases.event_end_sec,
        "phase_confidence": phases.phase_confidence,
        "phase1_crest_factor": phases.phase1_crest_factor,
        "phase1_rise_time_ms": phases.phase1_rise_time_ms,
        "phase1_kurtosis": phases.phase1_kurtosis,
        "bounds": phases.phase_bounds,
        "tkeo_envelope": phases.tkeo_envelope,
    }

    physics_biomarkers = {
        "alveolar_consolidation_ratio": round(alveolar_consolidation_ratio, 4),
        "low_high_ratio": round(low_high_ratio, 4),
        "spectral_slope_db_oct": round(spectral_slope_db_oct, 3),
        "rattle_modulation_index": rattle_modulation_index,
        "rattle_modulation_energy": round(rattle_mod_energy, 4),
        "rattle_zcr_flux": round(rattle_zcr_flux, 4),
        "tkeo_temporal_variance": phases.tkeo_temporal_variance,
        "spectral_entropy": round(spectral_entropy, 4),
        "upper_airway_dryness_index": dryness_idx,
        "high_freq_energy_ratio": round(high_freq_energy_ratio, 4),
        "spectral_centroid_delta_hz": round(centroid_delta, 1),
        "spectral_flatness": round(flatness, 4),
        "crest_factor": phases.phase1_crest_factor,
        "phase2_duration_ms": phases.expiratory_ms,
        "physics_summary": physics_summary,
    }

    # Backward-compatible bio_acoustics payload consumed by existing tests & components
    bio_acoustics = {
        "speaker_profile": domain_gate["speaker_profile"],
        "is_pediatric": bool(domain_gate["is_pediatric"]),
        "gate_status": domain_gate["status"],
        "is_cough_event": is_cough_event,
        "cough_confidence": cough_confidence,
        "cough_validation_note": cough_validation_note,
        "domain_source": domain_gate["domain_source"],
        "estimated_f0_hz": float(f0_info["f0_hz"]),
        "spectral_centroid_hz": round(centroid_full, 1),
        "spectral_rolloff_hz": round(rolloff_full, 1),
        "ood_z_distance": float(ood_info["ood_z_distance"]),
        "mahalanobis_distance": float(ood_info["mahalanobis_distance"]),
        "ood_percentile": ood_info["ood_percentile"],
        "domain_confidence": float(domain_gate["domain_confidence"]),
        "domain_explanation": " ".join(domain_gate["gate_reasons"][:2]) or physics_summary,
        "physical_indices": {
            "alveolar_consolidation_index": alveolar_idx,
            "bronchial_wetness_index": wetness_idx,
            "upper_airway_dryness_index": dryness_idx,
            "expiratory_effort_index": effort_idx,
        },
        "symptom_similarity_summary": physics_summary,
    }

    return {
        "physics_vector": physics_vector,
        "physics_feature_names": list(PHYSICS_FEATURE_NAMES),
        "cough_phases": cough_phases_payload,
        "domain_gate": domain_gate,
        "physics_biomarkers": physics_biomarkers,
        "bio_acoustics": bio_acoustics,
        "is_cough_event": is_cough_event,
        "cough_confidence": cough_confidence,
        "cough_validation_note": cough_validation_note,
    }
