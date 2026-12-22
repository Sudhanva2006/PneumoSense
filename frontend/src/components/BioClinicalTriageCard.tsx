import React from "react";
import { motion } from "framer-motion";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ShieldAlert,
  Stethoscope,
  UserCheck,
  Waves,
} from "lucide-react";
import type {
  BioAcousticsResult,
  CoughPhasesPayload,
  DomainGatePayload,
  MultimodalTriageResult,
  PhysicsBiomarkersPayload,
} from "../types/telemetry";

interface BioClinicalTriageCardProps {
  bioAcoustics: BioAcousticsResult;
  multimodal: MultimodalTriageResult;
  domainGate?: DomainGatePayload;
  physicsBiomarkers?: PhysicsBiomarkersPayload;
  coughPhases?: CoughPhasesPayload;
}

export const BioClinicalTriageCard: React.FC<BioClinicalTriageCardProps> = ({
  bioAcoustics,
  multimodal,
  domainGate,
  physicsBiomarkers,
  coughPhases,
}) => {
  const { physical_indices } = bioAcoustics;

  const gateStatus =
    domainGate?.status ||
    (bioAcoustics.is_pediatric ? "PEDIATRIC_PROFILE" : "ADULT_PROFILE");

  const gateStyle =
    gateStatus === "PEDIATRIC_PROFILE"
      ? {
          badge: "bg-[#00FF9D]/15 border-[#00FF9D]/45 text-[#00FF9D]",
          label: "PEDIATRIC PROFILE (0–11 YRS)",
        }
      : gateStatus === "BORDERLINE_AMBIGUOUS"
      ? {
          badge: "bg-[#FFB020]/20 border-[#FFB020]/60 text-amber-200",
          label: "BORDERLINE — VERIFY AGE",
        }
      : {
          badge: "bg-[#FFB020]/15 border-[#FFB020]/50 text-amber-200",
          label: "ADULT ACOUSTIC PROFILE (12+ YRS)",
        };

  const tierStyles: Record<
    MultimodalTriageResult["triage_level"],
    { border: string; bg: string; text: string; icon: React.ReactNode }
  > = {
    out_of_domain: {
      border: "border-[#FFB020]/50",
      bg: "bg-[#FFB020]/10",
      text: "text-amber-200",
      icon: <UserCheck className="w-5 h-5 text-[#FFB020] shrink-0" />,
    },
    non_cough: {
      border: "border-[#FFB020]/55",
      bg: "bg-[#FFB020]/12",
      text: "text-amber-200",
      icon: <AlertTriangle className="w-5 h-5 text-[#FFB020] shrink-0" />,
    },
    low: {
      border: "border-[#00FF9D]/45",
      bg: "bg-[#00FF9D]/10",
      text: "text-emerald-200",
      icon: <CheckCircle2 className="w-5 h-5 text-[#00FF9D] shrink-0" />,
    },
    moderate: {
      border: "border-[#FFB020]/50",
      bg: "bg-[#FFB020]/15",
      text: "text-amber-200",
      icon: <AlertTriangle className="w-5 h-5 text-[#FFB020] shrink-0" />,
    },
    high: {
      border: "border-[#FF3366]/55",
      bg: "bg-[#FF3366]/15",
      text: "text-rose-200",
      icon: <ShieldAlert className="w-5 h-5 text-[#FF3366] shrink-0" />,
    },
  };

  const activeStyle = tierStyles[multimodal.triage_level];

  const meters = [
    {
      label: "Alveolar Consolidation",
      sub: physicsBiomarkers
        ? `log10(low/mid) = ${physicsBiomarkers.alveolar_consolidation_ratio >= 0 ? "+" : ""}${physicsBiomarkers.alveolar_consolidation_ratio.toFixed(2)}`
        : "100–550 Hz Damping",
      value: physical_indices.alveolar_consolidation_index,
      color: "bg-[#FF3366]",
    },
    {
      label: "Rattle Modulation",
      sub: physicsBiomarkers
        ? `Hilbert 15–60 Hz · Flux ${physicsBiomarkers.rattle_zcr_flux.toFixed(3)}`
        : "Mucus Rattle & Kurtosis",
      value: physicsBiomarkers
        ? physicsBiomarkers.rattle_modulation_index
        : physical_indices.bronchial_wetness_index,
      color: "bg-[#00FF9D]",
    },
    {
      label: "Spectral Entropy",
      sub: physicsBiomarkers
        ? `H = ${physicsBiomarkers.spectral_entropy.toFixed(3)} · Slope ${physicsBiomarkers.spectral_slope_db_oct >= 0 ? "+" : ""}${physicsBiomarkers.spectral_slope_db_oct.toFixed(2)} dB/oct`
        : "Turbulent Disorder",
      value: physicsBiomarkers
        ? Math.round(physicsBiomarkers.spectral_entropy * 1000) / 10
        : physical_indices.expiratory_effort_index,
      color: "bg-[#10B981]",
    },
    {
      label: "Upper-Airway Dryness",
      sub: physicsBiomarkers
        ? `2–4 kHz share ${(physicsBiomarkers.high_freq_energy_ratio * 100).toFixed(1)}% · Flat ${physicsBiomarkers.spectral_flatness.toFixed(3)}`
        : "2–4 kHz Crisp Irritation",
      value: physicsBiomarkers
        ? physicsBiomarkers.upper_airway_dryness_index
        : physical_indices.upper_airway_dryness_index,
      color: "bg-[#FFB020]",
    },
  ];

  const formantsText =
    domainGate?.formants_hz && domainGate.formants_hz.length > 0
      ? domainGate.formants_hz.map((f) => `${Math.round(f)}`).join(" / ") + " Hz"
      : "—";

  return (
    <div className="space-y-4">
      {/* Stage 1: 3-State Vocal-Tract Physics Domain Gate */}
      <div className="glass-panel rounded-2xl p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-[11px] font-mono uppercase tracking-[0.18em] text-[#00FF9D] flex items-center gap-1.5">
            <Waves className="w-3.5 h-3.5" />
            Stage 1 // 3-State Vocal-Tract Gate
          </span>
          <span
            className={`px-2.5 py-0.5 rounded-full text-[11px] font-mono font-semibold border ${gateStyle.badge}`}
          >
            {gateStyle.label}
          </span>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs font-mono">
          <div className="p-2.5 rounded-xl bg-[#040E09] border border-emerald-500/15">
            <div className="text-slate-400 text-[10px]">PITCH F0</div>
            <div className="text-white font-semibold mt-0.5">
              {(domainGate?.f0_hz ?? bioAcoustics.estimated_f0_hz).toFixed(1)} Hz
            </div>
          </div>
          <div className="p-2.5 rounded-xl bg-[#040E09] border border-emerald-500/15">
            <div className="text-slate-400 text-[10px]">VOCAL TRACT L̂</div>
            <div className="text-[#00FF9D] font-semibold mt-0.5">
              {domainGate?.estimated_vtl_cm
                ? `${domainGate.estimated_vtl_cm.toFixed(2)} cm`
                : "—"}
            </div>
          </div>
          <div className="p-2.5 rounded-xl bg-[#040E09] border border-emerald-500/15">
            <div className="text-slate-400 text-[10px]">MAHALANOBIS D_M</div>
            <div className="text-amber-300 font-semibold mt-0.5">
              {domainGate
                ? `${domainGate.mahalanobis_distance.toFixed(2)}${
                    domainGate.ood_percentile !== null
                      ? ` (${domainGate.ood_percentile.toFixed(0)}th)`
                      : ""
                  }`
                : `${bioAcoustics.ood_z_distance.toFixed(2)}σ`}
            </div>
          </div>
          <div className="p-2.5 rounded-xl bg-[#040E09] border border-emerald-500/15">
            <div className="text-slate-400 text-[10px]">LPC F1/F2/F3</div>
            <div className="text-slate-200 font-semibold mt-0.5 text-[10px] leading-tight truncate">
              {formantsText}
            </div>
          </div>
        </div>

        {domainGate?.gate_reasons && domainGate.gate_reasons.length > 0 && (
          <div className="flex flex-wrap gap-1.5">
            {domainGate.gate_reasons.slice(0, 3).map((r) => (
              <span
                key={r}
                className="px-2 py-0.5 rounded-md bg-white/5 border border-emerald-500/15 text-[10px] font-mono text-slate-300"
              >
                {r}
              </span>
            ))}
          </div>
        )}

        {coughPhases && (
          <div className="grid grid-cols-3 gap-2 text-[10px] font-mono pt-1">
            <div className="px-2.5 py-1.5 rounded-lg bg-[#FF3366]/10 border border-[#FF3366]/30 text-rose-200">
              P1 Explosive: <strong>{coughPhases.explosive_ms} ms</strong>
            </div>
            <div className="px-2.5 py-1.5 rounded-lg bg-[#FFB020]/10 border border-[#FFB020]/30 text-amber-200">
              P2 Expiratory: <strong>{coughPhases.expiratory_ms} ms</strong>
            </div>
            <div className="px-2.5 py-1.5 rounded-lg bg-[#00FF9D]/10 border border-[#00FF9D]/30 text-emerald-200">
              P3 Tail: <strong>{coughPhases.voiced_tail_ms} ms</strong>
            </div>
          </div>
        )}

        {bioAcoustics.cough_validation_note && (
          <div
            className={`rounded-xl px-3 py-2 border text-[11px] font-mono flex items-center justify-between gap-2 ${
              bioAcoustics.is_cough_event === false
                ? "bg-[#FFB020]/10 border-[#FFB020]/45 text-amber-200"
                : "bg-[#00FF9D]/8 border-[#00FF9D]/30 text-emerald-200"
            }`}
          >
            <span className="truncate">{bioAcoustics.cough_validation_note}</span>
            <span className="shrink-0 font-bold">
              {bioAcoustics.is_cough_event === false ? "NON-COUGH" : "COUGH OK"}
            </span>
          </div>
        )}

        {/* Real Physical Biomarker Meters */}
        <div className="pt-2 border-t border-emerald-500/15 space-y-2.5">
          <div className="text-[10px] font-mono uppercase tracking-[0.16em] text-slate-400">
            Fluid-Structure &amp; Lung Acoustic Physics Biomarkers
          </div>
          {meters.map((idx, i) => (
            <div key={idx.label}>
              <div className="flex justify-between text-[11px] font-mono mb-1">
                <span className="text-slate-200">
                  {idx.label}{" "}
                  <span className="text-slate-400 text-[10px]">({idx.sub})</span>
                </span>
                <span className="text-white font-semibold">{idx.value}%</span>
              </div>
              <div className="h-2 rounded-full bg-[#030A07] border border-emerald-500/15 overflow-hidden">
                <motion.div
                  initial={{ width: 0 }}
                  animate={{ width: `${Math.min(100, Math.max(0, idx.value))}%` }}
                  transition={{ duration: 0.65, delay: i * 0.08, ease: "easeOut" }}
                  className={`h-full rounded-full ${idx.color}`}
                />
              </div>
            </div>
          ))}
        </div>

        <div className="rounded-xl p-3 bg-[#030B07] border border-[#00FF9D]/20 text-[11px] text-slate-300 leading-relaxed">
          <strong className="text-[#00FF9D] font-mono uppercase text-[10px] block mb-0.5">
            Physics Interpretation Summary
          </strong>
          {physicsBiomarkers?.physics_summary || bioAcoustics.symptom_similarity_summary}
        </div>
      </div>

      {/* Stage 3: WHO IMCI Multimodal Fusion Triage */}
      <div
        className={`rounded-2xl p-4 border space-y-3 ${activeStyle.bg} ${activeStyle.border}`}
      >
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] font-mono uppercase tracking-[0.18em] text-slate-300 flex items-center gap-1.5">
            <Stethoscope className="w-3.5 h-3.5 text-[#00FF9D]" />
            Stage 3 // WHO IMCI Clinical Triage
          </span>
          <span className="text-[10px] font-mono text-slate-300">
            {multimodal.who_imci.age_bracket}
          </span>
        </div>

        <div className="flex items-start gap-2.5">
          {activeStyle.icon}
          <div>
            <div className={`text-sm font-bold ${activeStyle.text}`}>
              {multimodal.triage_tier}
            </div>
            <p className="text-xs text-slate-300 mt-0.5 leading-relaxed">
              {multimodal.recommended_action}
            </p>
          </div>
        </div>

        <div className="grid grid-cols-3 gap-2 text-xs font-mono">
          <div className="p-2.5 rounded-xl bg-black/35 border border-white/10">
            <div className="text-slate-400 text-[10px]">PURE ACOUSTIC</div>
            <div className="text-white font-semibold mt-0.5">
              {multimodal.pediatric_classifier_bypassed
                ? "BYPASSED"
                : `${(multimodal.acoustic_probability * 100).toFixed(1)}%`}
            </div>
          </div>
          <div className="p-2.5 rounded-xl bg-black/35 border border-white/10">
            <div className="text-slate-400 text-[10px]">VITALS RISK</div>
            <div className="text-[#00FF9D] font-semibold mt-0.5">
              {multimodal.has_clinical_vitals
                ? `${(multimodal.clinical_vitals_score * 100).toFixed(1)}%`
                : "N/A"}
            </div>
          </div>
          <div className="p-2.5 rounded-xl bg-black/35 border border-white/10">
            <div className="text-slate-400 text-[10px]">FUSED TRIAGE</div>
            <div className="text-white font-bold mt-0.5">
              {multimodal.pediatric_classifier_bypassed &&
              !multimodal.has_clinical_vitals
                ? "GATED"
                : `${(multimodal.multimodal_risk_score * 100).toFixed(1)}%`}
            </div>
          </div>
        </div>

        {multimodal.who_imci.active_flags.length > 0 && (
          <div className="flex flex-wrap gap-1.5 pt-1">
            {multimodal.who_imci.active_flags.map((flag) => (
              <span
                key={flag}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FF3366]/20 border border-[#FF3366]/45 text-[10px] font-mono text-rose-200"
              >
                <Activity className="w-3 h-3" />
                {flag}
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
