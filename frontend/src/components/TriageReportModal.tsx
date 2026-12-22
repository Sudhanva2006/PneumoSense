import React from "react";
import { motion } from "framer-motion";
import {
  Activity,
  CheckCircle2,
  Printer,
  ShieldAlert,
  X,
} from "lucide-react";
import type { AnalysisResult } from "../types/telemetry";

interface TriageReportModalProps {
  analysis: AnalysisResult;
  subjectLabel: string;
  onClose: () => void;
}

export const TriageReportModal: React.FC<TriageReportModalProps> = ({
  analysis,
  subjectLabel,
  onClose,
}) => {
  const {
    prediction,
    acoustic_biomarkers,
    segment_bounds,
    duration_sec,
    bio_acoustics,
    multimodal_triage,
    domain_gate,
    cough_phases,
    physics_biomarkers,
  } = analysis;
  const isRisk =
    !prediction.domain_bypassed &&
    prediction.pneumonia_probability >= prediction.threshold;
  const timestamp = new Date().toLocaleString();

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-md p-4 overflow-y-auto print:static print:bg-white print:p-0">
      <motion.div
        initial={{ opacity: 0, scale: 0.92, y: 20 }}
        animate={{ opacity: 1, scale: 1, y: 0 }}
        transition={{ type: "spring", stiffness: 280, damping: 24 }}
        className="print-only-sheet w-full max-w-3xl rounded-2xl bg-[#07140E] border border-emerald-400/35 shadow-bioDepth overflow-hidden text-slate-100 print:text-slate-900 print:bg-white"
      >
        {/* Top Modal Action Bar */}
        <div className="no-print flex items-center justify-between px-6 py-4 border-b border-emerald-500/20 bg-[#040B07]">
          <div className="flex items-center gap-2 text-xs font-mono text-[#00FF9D] uppercase tracking-widest">
            <Activity className="w-4 h-4" />
            Clinical Triage Slip // Print-Ready Summary
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={() => window.print()}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-[#00FF9D]/20 border border-[#00FF9D]/55 text-[#00FF9D] font-mono text-xs font-semibold hover:bg-[#00FF9D]/30 transition"
            >
              <Printer className="w-3.5 h-3.5" />
              Print / Save PDF
            </button>
            <button
              onClick={onClose}
              className="p-2 rounded-xl bg-white/5 border border-white/10 text-slate-300 hover:bg-white/10 transition"
              aria-label="Close report"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Printable Sheet Content */}
        <div className="p-6 sm:p-8 space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4 pb-5 border-b border-emerald-500/20 print:border-slate-300">
            <div>
              <h2 className="font-display text-xl font-bold text-white print:text-slate-950">
                PneumoSense Bio-Acoustic Triage Slip
              </h2>
              <p className="text-xs font-mono text-slate-400 print:text-slate-600 mt-1">
                Generated: {timestamp} · Pipeline: 16 kHz DSP + 108-D Handcrafted + PyTorch MLP [64, 32]
              </p>
            </div>
            <div className="text-left sm:text-right font-mono">
              <div className="text-[11px] text-slate-400 print:text-slate-500 uppercase">
                Subject / Source ID
              </div>
              <div className="text-base font-bold text-[#00FF9D] print:text-slate-900">
                {subjectLabel}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div
              className={`sm:col-span-2 rounded-xl p-4 border ${
                prediction.domain_bypassed
                  ? "bg-amber-500/10 border-amber-400/40 print:bg-amber-50 print:border-amber-400"
                  : isRisk
                  ? "bg-[#FF3366]/10 border-[#FF3366]/45 print:bg-rose-50 print:border-rose-400"
                  : "bg-[#00FF9D]/10 border-[#00FF9D]/40 print:bg-emerald-50 print:border-emerald-400"
              }`}
            >
              <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400 print:text-slate-600">
                Calibrated Screening Output (Threshold τ = {prediction.threshold.toFixed(4)})
              </div>
              <div
                className={`text-lg font-display font-bold mt-1 ${
                  prediction.domain_bypassed
                    ? "text-amber-300 print:text-amber-800"
                    : isRisk
                    ? "text-rose-300 print:text-rose-700"
                    : "text-[#00FF9D] print:text-emerald-700"
                }`}
              >
                {prediction.predicted_class}
              </div>
              <div className="text-xs font-mono text-slate-300 print:text-slate-700 mt-1.5 flex flex-wrap gap-3">
                <span>
                  Acoustic Score:{" "}
                  <strong>{(prediction.pneumonia_probability * 100).toFixed(2)}%</strong>{" "}
                  ({prediction.pneumonia_probability.toFixed(4)})
                </span>
                <span>·</span>
                <span>Margin: {prediction.confidence_level}</span>
              </div>
              {prediction.ground_truth && (
                <div className="mt-2 pt-2 border-t border-white/10 print:border-slate-300 text-xs font-mono flex items-center gap-2">
                  <CheckCircle2 className="w-3.5 h-3.5 text-[#00FF9D] print:text-emerald-700" />
                  <span>
                    Dataset Ground Truth: <strong>{prediction.ground_truth.true_label}</strong> (
                    {prediction.ground_truth.matches_ground_truth
                      ? "Model Match"
                      : "Model Mismatch"}
                    )
                  </span>
                </div>
              )}
            </div>

            <div className="rounded-xl p-4 bg-[#040D09] border border-emerald-500/20 print:bg-slate-50 print:border-slate-300 font-mono space-y-2">
              <div>
                <div className="text-[10px] text-slate-400 print:text-slate-500">
                  RECORDING DURATION
                </div>
                <div className="text-sm font-bold text-white print:text-slate-900">
                  {duration_sec.toFixed(2)} sec ({analysis.sample_rate_hz} Hz)
                </div>
              </div>
              <div>
                <div className="text-[10px] text-slate-400 print:text-slate-500">
                  DETECTED COUGH BURST
                </div>
                <div className="text-sm font-bold text-amber-300 print:text-amber-700">
                  {segment_bounds.duration_ms} ms ({segment_bounds.start_sec.toFixed(2)}s–
                  {segment_bounds.end_sec.toFixed(2)}s)
                </div>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div className="rounded-xl p-4 bg-[#040D09] border border-emerald-500/20 print:bg-slate-50 print:border-slate-300 space-y-2">
              <div className="text-[10px] font-mono uppercase tracking-wider text-[#00FF9D] print:text-slate-700">
                Speaker Domain &amp; WHO IMCI Triage
              </div>
              <div className="text-xs font-mono text-white print:text-slate-900 font-semibold">
                {bio_acoustics.speaker_profile} (F0 = {domain_gate?.f0_hz ?? bio_acoustics.estimated_f0_hz} Hz
                {domain_gate?.estimated_vtl_cm
                  ? ` · L̂ = ${domain_gate.estimated_vtl_cm.toFixed(2)} cm`
                  : ""}
                {domain_gate
                  ? ` · D_M = ${domain_gate.mahalanobis_distance.toFixed(2)}`
                  : ""}
                )
              </div>
              {domain_gate?.formants_hz && domain_gate.formants_hz.length > 0 && (
                <div className="text-[11px] font-mono text-slate-300 print:text-slate-700">
                  LPC Formants: {domain_gate.formants_hz.map((f) => `${Math.round(f)}`).join(" / ")} Hz
                  {cough_phases
                    ? ` · P1/P2/P3: ${cough_phases.explosive_ms}/${cough_phases.expiratory_ms}/${cough_phases.voiced_tail_ms} ms`
                    : ""}
                </div>
              )}
              <div className="text-xs font-semibold text-amber-300 print:text-slate-900">
                {multimodal_triage.triage_tier}
              </div>
              <div className="text-[11px] font-mono text-slate-300 print:text-slate-700">
                Fused Risk Score:{" "}
                <strong>{(multimodal_triage.multimodal_risk_score * 100).toFixed(1)}%</strong> ·
                Vitals Risk: {multimodal_triage.has_clinical_vitals ? `${(multimodal_triage.clinical_vitals_score * 100).toFixed(1)}%` : "N/A"}
              </div>
              <p className="text-[11px] text-slate-400 print:text-slate-600 leading-relaxed">
                {physics_biomarkers?.physics_summary || bio_acoustics.symptom_similarity_summary}
              </p>
            </div>

            <div className="rounded-xl p-4 bg-[#040D09] border border-emerald-500/20 print:bg-slate-50 print:border-slate-300 space-y-1.5 font-mono text-xs">
              <div className="text-[10px] uppercase tracking-wider text-[#00FF9D] print:text-slate-700">
                Physical Cough Indices (0–100%)
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400 print:text-slate-600">Alveolar Resonance:</span>
                <span>{bio_acoustics.physical_indices.alveolar_consolidation_index}%</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400 print:text-slate-600">Bronchial Wetness:</span>
                <span>{bio_acoustics.physical_indices.bronchial_wetness_index}%</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400 print:text-slate-600">Upper-Airway Dryness:</span>
                <span>{bio_acoustics.physical_indices.upper_airway_dryness_index}%</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400 print:text-slate-600">Expiratory Effort:</span>
                <span>{bio_acoustics.physical_indices.expiratory_effort_index}%</span>
              </div>
            </div>
          </div>

          <div>
            <h3 className="text-xs font-mono uppercase tracking-[0.16em] text-[#00FF9D] print:text-slate-700 mb-2.5">
              Extracted Acoustic Biomarkers
            </h3>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 font-mono text-xs">
              {[
                ["Dominant Frequency", `${acoustic_biomarkers.dominant_frequency_hz} Hz`],
                ["Spectral Centroid", `${acoustic_biomarkers.spectral_centroid_hz} Hz`],
                ["Spectral Rolloff (85%)", `${acoustic_biomarkers.spectral_rolloff_hz} Hz`],
                ["Zero-Crossing Rate", `${acoustic_biomarkers.zero_crossing_rate}`],
                ["RMS Energy", `${acoustic_biomarkers.rms_energy}`],
                ["Noise Attenuation", `-${acoustic_biomarkers.noise_reduction_db} dB`],
              ].map(([k, v]) => (
                <div
                  key={k}
                  className="p-3 rounded-xl bg-[#040D09] border border-emerald-500/15 print:bg-slate-50 print:border-slate-300"
                >
                  <div className="text-[10px] text-slate-400 print:text-slate-500 uppercase">
                    {k}
                  </div>
                  <div className="text-sm font-semibold text-white print:text-slate-900 mt-0.5">
                    {v}
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="rounded-xl p-3.5 bg-amber-500/10 border border-amber-400/35 print:bg-amber-50 print:border-amber-400 flex items-start gap-2.5 text-xs text-amber-200 print:text-amber-900">
            <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5" />
            <div>
              <strong>Academic Research Prototype Disclaimer:</strong> PneumoSense is an experimental
              bio-acoustic screening prototype. It is <strong>not</strong> a cleared medical
              diagnostic device and must not replace clinical examination, radiography, or professional
              medical advice.
            </div>
          </div>
        </div>
      </motion.div>
    </div>
  );
};
