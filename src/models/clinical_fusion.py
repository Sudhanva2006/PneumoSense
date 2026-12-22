"""WHO IMCI Multimodal Bio-Clinical Triage & Risk Fusion Engine."""

from __future__ import annotations

from typing import Any

import numpy as np


def who_fast_breathing_cutoff(
    age_years: float | None,
    *,
    is_pediatric: bool = True,
) -> tuple[int, str]:
    """Return (breaths/min cutoff, WHO IMCI age bracket label)."""
    if age_years is None:
        if is_pediatric:
            return 40, "Pediatric Default (1–5 yrs IMCI: ≥40/min)"
        return 22, "Adult Reference (12+ yrs: ≥22/min)"

    age = float(age_years)
    if age < (2.0 / 12.0):
        return 60, "<2 months (IMCI: ≥60/min)"
    if age < 1.0:
        return 50, "2–11 months (IMCI: ≥50/min)"
    if age < 5.0:
        return 40, "1–5 years (IMCI: ≥40/min)"
    if age < 12.0:
        return 30, "5–11 years (IMCI: ≥30/min)"
    return 22, "12+ years / Adult (≥22/min)"


def fuse_multimodal_triage(
    *,
    acoustic_probability: float,
    calibrated_threshold: float = 0.4686625599861145,
    is_pediatric: bool = True,
    is_cough_event: bool = True,
    age_years: float | None = None,
    respiratory_rate: int | None = None,
    spo2_percent: float | None = None,
    temperature_c: float | None = None,
    chest_indrawing: bool = False,
    cough_type: str = "auto",
    symptom_days: int | None = None,
    physical_indices: dict[str, float] | None = None,
    domain_gate_status: str | None = None,
) -> dict[str, Any]:
    """Fuse acoustic probability with WHO IMCI clinical vitals into transparent triage tiers."""
    prob_clipped = float(np.clip(acoustic_probability, 1e-4, 1.0 - 1e-4))
    acoustic_logit = float(np.log(prob_clipped / (1.0 - prob_clipped)))

    effective_adult = (
        (age_years is not None and float(age_years) >= 12.0)
        or (
            not is_pediatric
            and (age_years is None or float(age_years) >= 12.0)
            and domain_gate_status != "BORDERLINE_AMBIGUOUS"
        )
    )
    effective_borderline = (
        age_years is None and domain_gate_status == "BORDERLINE_AMBIGUOUS"
    )

    rr_cutoff, age_bracket = who_fast_breathing_cutoff(
        age_years, is_pediatric=(not effective_adult and is_pediatric)
    )

    fast_breathing = (
        respiratory_rate is not None and int(respiratory_rate) >= rr_cutoff
    )
    hypoxemia = spo2_percent is not None and float(spo2_percent) < 92.0
    severe_hypoxemia = spo2_percent is not None and float(spo2_percent) < 90.0
    fever = temperature_c is not None and float(temperature_c) >= 38.0
    prolonged_cough = symptom_days is not None and int(symptom_days) >= 14

    effective_cough_type = cough_type
    if effective_cough_type == "auto" and physical_indices:
        wet = physical_indices.get("bronchial_wetness_index", 0.0)
        dry = physical_indices.get("upper_airway_dryness_index", 0.0)
        effective_cough_type = "wet" if wet >= dry else "dry"

    # Clinical physiological log-odds contributions (WHO IMCI evidence priors)
    clinical_logit = 0.0
    clinical_flags: list[str] = []

    if fast_breathing:
        clinical_logit += 1.15
        clinical_flags.append(
            f"WHO Fast Breathing ({respiratory_rate} ≥ {rr_cutoff}/min)"
        )
    elif respiratory_rate is not None:
        clinical_logit -= 0.35

    if severe_hypoxemia:
        clinical_logit += 1.90
        clinical_flags.append(f"Severe Hypoxemia (SpO2 {spo2_percent:.1f}% < 90%)")
    elif hypoxemia:
        clinical_logit += 1.15
        clinical_flags.append(f"Hypoxemia (SpO2 {spo2_percent:.1f}% < 92%)")
    elif spo2_percent is not None and float(spo2_percent) >= 96.0:
        clinical_logit -= 0.30

    if fever:
        clinical_logit += 0.65
        clinical_flags.append(f"Pyrexia / Fever ({temperature_c:.1f}°C ≥ 38.0°C)")
    elif temperature_c is not None and float(temperature_c) < 37.5:
        clinical_logit -= 0.20

    if chest_indrawing:
        clinical_logit += 1.75
        clinical_flags.append("Subcostal Chest Indrawing (WHO Danger Sign)")

    if effective_cough_type == "wet":
        clinical_logit += 0.20
    elif effective_cough_type == "dry":
        clinical_logit -= 0.15

    if prolonged_cough:
        clinical_logit += 0.25
        clinical_flags.append(f"Prolonged Duration ({symptom_days} days)")

    # Sigmoid on clinical log-odds gives standalone clinical vitals risk [0, 1]
    clinical_vitals_score = float(1.0 / (1.0 + np.exp(-clinical_logit)))

    has_vitals = any(
        v is not None
        for v in (respiratory_rate, spo2_percent, temperature_c, symptom_days)
    ) or chest_indrawing

    profile_code = "PEDIATRIC_TRIAGE"
    pediatric_classifier_bypassed = False
    general_advisory: str | None = None

    if not is_cough_event:
        fused_score = 0.0
        profile_code = "NON_COUGH_SIGNAL"
        pediatric_classifier_bypassed = True
        triage_tier = "Non-Cough Signal Detected — Re-Record Cough"
        triage_level = "non_cough"
        recommended_action = (
            "Audio lacked an explosive cough transient (speech, ambient hum, or flat noise). "
            "Re-record a distinct cough burst into the microphone."
        )
    elif effective_adult:
        # Bypass pediatric acoustic classifier completely for adults
        profile_code = "ADULT_SYMPTOM_PROFILE"
        pediatric_classifier_bypassed = True
        fused_score = clinical_vitals_score if has_vitals else 0.0
        triage_tier = "Adult / Out-of-Domain — Symptom Similarity Only"
        triage_level = "out_of_domain"
        if severe_hypoxemia or hypoxemia or chest_indrawing:
            general_advisory = (
                "Entered vitals include a respiratory danger sign (SpO2 < 92% or chest indrawing). "
                "Seek prompt adult medical evaluation and pulse oximetry monitoring."
            )
            recommended_action = general_advisory
        else:
            recommended_action = (
                "Adult acoustic profile detected. Pediatric pneumonia classifier bypassed; "
                "rely on adult clinical examination, physical cough descriptors, and pulse oximetry."
            )
    elif effective_borderline:
        profile_code = "BORDERLINE_VERIFY_AGE"
        pediatric_classifier_bypassed = False
        fused_score = clinical_vitals_score if has_vitals else acoustic_probability
        triage_tier = "Borderline Speaker Profile — Confirm Patient Age"
        triage_level = "moderate"
        recommended_action = (
            "Vocal-tract cues overlap adult-female and older-child ranges. "
            "Confirm patient age (<12 yrs vs ≥12 yrs) before acting on the pediatric acoustic score."
        )
    else:
        fused_logit = acoustic_logit + (clinical_logit if has_vitals else 0.0)
        fused_score = float(1.0 / (1.0 + np.exp(-fused_logit)))

        if chest_indrawing or severe_hypoxemia or fused_score >= 0.68:
            triage_tier = (
                "High Pneumonia Risk — Urgent Referral"
            )
            triage_level = "high"
            recommended_action = (
                "Urgent pediatric medical evaluation, pulse oximetry monitoring, "
                "and chest assessment recommended per WHO IMCI danger-sign criteria."
            )
        elif (
            fused_score >= calibrated_threshold
            or fast_breathing
            or hypoxemia
        ):
            triage_tier = "Moderate Risk — Clinical Evaluation Recommended"
            triage_level = "moderate"
            recommended_action = (
                "Schedule prompt pediatric clinical evaluation and repeat "
                "respiratory rate count; monitor temperature and SpO2."
            )
        else:
            triage_tier = "Low Risk — Upper Respiratory / Mild Bronchial Profile"
            triage_level = "low"
            recommended_action = (
                "Supportive care and routine caregiver monitoring for red-flag "
                "signs (tachypnea, chest indrawing, SpO2 < 92%)."
            )

    return {
        "profile_code": profile_code,
        "pediatric_classifier_bypassed": bool(pediatric_classifier_bypassed),
        "general_advisory": general_advisory,
        "acoustic_probability": round(float(acoustic_probability), 4),
        "pure_acoustic_score": round(float(acoustic_probability), 4),
        "calibrated_threshold": round(float(calibrated_threshold), 4),
        "clinical_vitals_score": round(clinical_vitals_score, 4),
        "multimodal_risk_score": round(fused_score, 4),
        "triage_tier": triage_tier,
        "triage_level": triage_level,
        "recommended_action": recommended_action,
        "has_clinical_vitals": bool(has_vitals),
        "who_imci": {
            "age_bracket": age_bracket,
            "rr_cutoff": rr_cutoff,
            "fast_breathing": bool(fast_breathing),
            "hypoxemia": bool(hypoxemia),
            "severe_hypoxemia": bool(severe_hypoxemia),
            "fever": bool(fever),
            "chest_indrawing": bool(chest_indrawing),
            "prolonged_cough": bool(prolonged_cough),
            "effective_cough_type": effective_cough_type,
            "active_flags": clinical_flags,
        },
    }
