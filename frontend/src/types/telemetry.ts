export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  architecture: string;
  feature_dimensions: string;
  active_feature_configuration: string;
  active_input_dimensions: number;
  calibrated_threshold: number;
  calibrated_threshold_exact: number;
  dataset_counts: {
    total: number;
    pneumonia: number;
    non_pneumonia: number;
  };
  physics_model?: {
    loaded: boolean;
    active_feature_set: string;
    active_model: string;
    youden_threshold: number;
    high_sens_threshold: number;
    oof_roc_auc: number | null;
    domain_gate_ready: boolean;
    domain_p95_mahalanobis?: number | null;
    domain_p98_mahalanobis?: number | null;
  } | null;
  disclaimer: string;
}

export interface PhaseBound {
  start_sec: number;
  end_sec: number;
  start_ratio: number;
  end_ratio: number;
}

export interface CoughPhasesPayload {
  explosive_ms: number;
  expiratory_ms: number;
  voiced_tail_ms: number;
  event_start_sec: number;
  event_end_sec: number;
  phase_confidence: string;
  phase1_crest_factor: number;
  phase1_rise_time_ms: number;
  phase1_kurtosis: number;
  bounds: {
    explosive: PhaseBound;
    expiratory: PhaseBound;
    voiced_tail: PhaseBound;
  };
  tkeo_envelope: number[];
}

export interface DomainGatePayload {
  status: "PEDIATRIC_PROFILE" | "ADULT_PROFILE" | "BORDERLINE_AMBIGUOUS";
  is_pediatric: boolean;
  speaker_profile: string;
  domain_source: string;
  domain_confidence: number;
  f0_hz: number;
  f0_iqr_hz?: number;
  formants_hz: number[];
  formant_dispersion_hz: number;
  estimated_vtl_cm: number;
  mahalanobis_distance: number;
  ood_percentile: number | null;
  ood_z_distance: number;
  voiced_fraction: number;
  lpc_valid?: boolean;
  gate_reasons: string[];
  pediatric_score?: number;
  adult_score?: number;
}

export interface PhysicsBiomarkersPayload {
  alveolar_consolidation_ratio: number;
  low_high_ratio: number;
  spectral_slope_db_oct: number;
  rattle_modulation_index: number;
  rattle_modulation_energy: number;
  rattle_zcr_flux: number;
  tkeo_temporal_variance: number;
  spectral_entropy: number;
  upper_airway_dryness_index: number;
  high_freq_energy_ratio: number;
  spectral_centroid_delta_hz: number;
  spectral_flatness: number;
  crest_factor: number;
  phase2_duration_ms: number;
  physics_summary: string;
}

export interface EnsembleVotesPayload {
  logistic: number | null;
  svm: number | null;
  rf: number | null;
  mlp: number | null;
  best_ensemble: number | null;
}

export type ModelChoice = "best_ensemble" | "split_70_30" | "svm" | "rf" | "mlp";

export interface TestSplitCase extends ClinicalCase {
  split: "UNSEEN_30_TEST";
  predicted_probability: number;
  predicted_class: string;
  correct: boolean;
}

export interface TestSplitResponse {
  summary: {
    split_strategy: string;
    seed: number;
    total_subjects: number;
    train_subjects_count: number;
    train_pneumonia: number;
    train_non_pneumonia: number;
    test_subjects_count: number;
    test_pneumonia: number;
    test_non_pneumonia: number;
    selected_model: string;
    calibrated_threshold: number;
    held_out_30pct_test_metrics: {
      accuracy: number;
      sensitivity: number;
      specificity: number;
      precision: number;
      f1_score: number;
      brier_score: number;
      roc_auc: number;
      confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
    };
  };
  count: number;
  cases: TestSplitCase[];
}

export interface ClinicalVitalsInput {
  age_years: number | null;
  respiratory_rate: number | null;
  spo2_percent: number | null;
  temperature_c: number | null;
  chest_indrawing: boolean;
  cough_type: "auto" | "dry" | "wet";
  symptom_days: number | null;
}

export interface ClinicalCase {
  subject_id: string;
  filename: string;
  label: "pneumonia" | "non_pneumonia";
  true_label: string;
  binary_label: 0 | 1;
  case_path: string;
  audio_url: string;
  default_vitals?: {
    age_years: number;
    respiratory_rate: number;
    spo2_percent: number;
    temperature_c: number;
    chest_indrawing: boolean;
    cough_type: "auto" | "dry" | "wet";
    symptom_days: number;
  };
  vitals_note?: string;
}

export interface SegmentItem {
  start_sec: number;
  end_sec: number;
  duration_ms: number;
  rms: number;
}

export interface BioAcousticsResult {
  speaker_profile: string;
  is_pediatric: boolean;
  is_cough_event?: boolean;
  cough_confidence?: number;
  cough_validation_note?: string;
  domain_source: string;
  estimated_f0_hz: number;
  spectral_centroid_hz: number;
  spectral_rolloff_hz: number;
  ood_z_distance: number;
  domain_confidence: number;
  domain_explanation: string;
  physical_indices: {
    alveolar_consolidation_index: number;
    bronchial_wetness_index: number;
    upper_airway_dryness_index: number;
    expiratory_effort_index: number;
  };
  symptom_similarity_summary: string;
}

export interface MultimodalTriageResult {
  profile_code?: string;
  pediatric_classifier_bypassed?: boolean;
  general_advisory?: string | null;
  acoustic_probability: number;
  pure_acoustic_score?: number;
  calibrated_threshold: number;
  clinical_vitals_score: number;
  multimodal_risk_score: number;
  triage_tier: string;
  triage_level: "out_of_domain" | "non_cough" | "low" | "moderate" | "high";
  recommended_action: string;
  has_clinical_vitals: boolean;
  who_imci: {
    age_bracket: string;
    rr_cutoff: number;
    fast_breathing: boolean;
    hypoxemia: boolean;
    severe_hypoxemia: boolean;
    fever: boolean;
    chest_indrawing: boolean;
    prolonged_cough: boolean;
    effective_cough_type: string;
    active_flags: string[];
  };
}

export interface ModelConsensus {
  ensemble_active: boolean;
  ensemble_name: string;
  mlp_prob: number;
  svc_prob: number | null;
  et_prob: number | null;
  rf_prob: number | null;
  agreement_count: number;
  total_models: number;
}

export interface AnalysisResult {
  sample_rate_hz: number;
  duration_sec: number;
  raw_waveform: number[];
  denoised_waveform: number[];
  segment_bounds: {
    start_sec: number;
    end_sec: number;
    duration_ms: number;
    segment_count: number;
    segments: SegmentItem[];
  };
  spectrogram_matrix: number[][];
  spectrogram_meta: {
    n_mels: number;
    n_frames: number;
    fmin_hz: number;
    fmax_hz: number;
    min_db: number;
    max_db: number;
  };
  acoustic_biomarkers: {
    dominant_frequency_hz: number;
    spectral_centroid_hz: number;
    spectral_rolloff_hz: number;
    zero_crossing_rate: number;
    rms_energy: number;
    noise_reduction_db: number;
    duration_sec: number;
    mfcc_summary: number[];
  };
  bio_acoustics: BioAcousticsResult;
  cough_phases?: CoughPhasesPayload;
  domain_gate?: DomainGatePayload;
  physics_biomarkers?: PhysicsBiomarkersPayload;
  multimodal_triage: MultimodalTriageResult;
  prediction: {
    active_model?: string;
    split_status?: string;
    pneumonia_probability: number;
    threshold: number;
    threshold_exact: number;
    high_sens_threshold?: number;
    predicted_class: string;
    raw_label: string;
    confidence_level: "High" | "Moderate" | "Borderline";
    domain_bypassed?: boolean;
    bypassed_reason?: string | null;
    ensemble_votes?: EnsembleVotesPayload;
    model_consensus?: ModelConsensus;
    ground_truth?: {
      subject_id: string;
      true_label: string;
      binary_label: number;
      matches_ground_truth: boolean;
    };
  };
  source?: {
    type: string;
    case_path?: string;
    filename?: string;
  };
}

export interface CVBenchmarkRow {
  feature_configuration: string;
  classifier: string;
  accuracy: number;
  precision: number;
  recall: number;
  sensitivity: number;
  specificity: number;
  f1_score: number;
  roc_auc: number;
  evaluation: string;
}

export interface LearningCurvePoint {
  training_proportion: number;
  training_percent: number;
  n_runs: number;
  roc_auc_mean: number;
  roc_auc_std: number;
  roc_auc_min: number;
  roc_auc_max: number;
  sensitivity_mean: number;
  sensitivity_std: number;
  specificity_mean: number;
  f1_mean: number;
  accuracy_mean: number;
  precision_mean: number;
}

export interface BenchmarksResponse {
  cv_benchmarks: CVBenchmarkRow[];
  proportions: number[];
  regimes: string[];
  learning_curves: Record<string, LearningCurvePoint[]>;
  calibration_comparison: {
    uncalibrated: {
      label: string;
      threshold: number;
      sensitivity_pct: number;
      specificity_pct: number;
      f1_pct: number;
      notes: string;
    };
    calibrated: {
      label: string;
      threshold: number;
      sensitivity_pct: number;
      specificity_pct: number;
      f1_pct: number;
      notes: string;
    };
  };
  multimodal_summary?: {
    acoustic_only: Record<string, number>;
    multimodal_who_imci: Record<string, number>;
    note: string;
  } | null;
  ensemble_benchmark?: {
    ensemble_architecture: string;
    mean_fold_roc_auc: number;
    oof_roc_auc: number;
    oof_calibrated_threshold: number;
    oof_accuracy: number;
    oof_sensitivity: number;
    oof_specificity: number;
    oof_f1_score: number;
  } | null;
  physics_benchmarks?: Array<{
    feature_set: string;
    n_features: number;
    model: string;
    accuracy: number;
    sensitivity: number;
    specificity: number;
    precision: number;
    f1_score: number;
    brier_score: number;
    roc_auc: number;
    youden_threshold: number;
    high_sens_threshold: number;
    high_sens_sensitivity: number;
    high_sens_specificity: number;
    evaluation: string;
  }>;
  domain_gate_validation?: {
    synthetic_adult_tube_validation: {
      n_samples: number;
      detected_as_adult: number;
      detection_rate_pct: number;
      cases: Array<{
        true_f0_hz: number;
        true_vtl_cm: number;
        measured_f0_hz: number;
        measured_vtl_cm: number;
        formants_hz: number[];
        status: string;
      }>;
    };
    synthetic_pediatric_tube_validation: {
      n_samples: number;
      detected_as_pediatric: number;
      detection_rate_pct: number;
      cases: Array<{
        true_f0_hz: number;
        true_vtl_cm: number;
        measured_f0_hz: number;
        measured_vtl_cm: number;
        formants_hz: number[];
        status: string;
      }>;
    };
    real_pediatric_cohort_validation: {
      n_total: number;
      status_counts: Record<string, number>;
      pediatric_rate_pct: number;
      borderline_rate_pct: number;
      adult_false_gate_pct: number;
      pneumonia_pediatric_pct: number;
      bronchitis_pediatric_pct: number;
      median_f0_hz: number;
      median_vtl_cm: number;
      median_mahalanobis_d: number;
      p95_mahalanobis_d: number;
      p98_mahalanobis_d: number;
    };
    validation_note: string;
  } | null;
  physics_config?: {
    active_feature_set: string;
    active_model: string;
    youden_threshold: number;
    high_sens_threshold: number;
    oof_metrics: Record<string, number>;
    physics_feature_count: number;
  } | null;
}
