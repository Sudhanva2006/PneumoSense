import React, { useState } from "react";
import { motion } from "framer-motion";
import {
  Activity,
  AudioLines,
  Brain,
  Cpu,
  Filter,
  Microscope,
  Scissors,
  Waves,
} from "lucide-react";

import type { AnalysisResult } from "../types/telemetry";

interface PipelineNodeSpec {
  id: string;
  title: string;
  subtitle: string;
  icon: React.ReactNode;
  modulePath: string;
  summary: string;
  formula: string;
  params: { label: string; value: string }[];
  liveValue?: (analysis: AnalysisResult) => string;
}

const PIPELINE_NODES: PipelineNodeSpec[] = [
  {
    id: "resampler",
    title: "16 kHz Resampler",
    subtitle: "Mono Conditioning",
    icon: <Waves className="w-5 h-5 text-[#00FF9D]" />,
    modulePath: "src/preprocessing/audio_loader.py",
    summary:
      "Decodes heterogeneous MP3/WAV hospital recordings into mono float32 PCM, resamples to 16,000 Hz (8 kHz Nyquist), validates finite samples, and applies peak normalization.",
    formula: "x_norm[n] = x_16k[n] / max(|x_16k|)",
    params: [
      { label: "Target Rate", value: "16,000 Hz" },
      { label: "Channels", value: "Mono (1-ch)" },
      { label: "Dtype", value: "float32" },
    ],
    liveValue: (a) => `${a.duration_sec.toFixed(2)}s @ ${a.sample_rate_hz} Hz`,
  },
  {
    id: "butterworth",
    title: "Butterworth 100–4000 Hz",
    subtitle: "Zero-Phase Passband",
    icon: <Filter className="w-5 h-5 text-[#00FF9D]" />,
    modulePath: "src/preprocessing/acoustic_physics.py",
    summary:
      "4th-order zero-phase Butterworth bandpass via sosfiltfilt isolates the core cough acoustic band (100–4,000 Hz), rejecting <100 Hz HVAC/body rumble and >4 kHz microphone hiss.",
    formula: "|H(jω)|² = 1 / (1 + (ω / ω_c)^(2N)),  N = 4 (sosfiltfilt)",
    params: [
      { label: "Low Cutoff", value: "100 Hz" },
      { label: "High Cutoff", value: "4,000 Hz" },
      { label: "Order", value: "4th-Order SOS" },
    ],
    liveValue: (a) => `SNR Gain: +${a.acoustic_biomarkers.noise_reduction_db} dB`,
  },
  {
    id: "tkeo",
    title: "TKEO 3-Phase Engine",
    subtitle: "Cough Mechanics",
    icon: <Scissors className="w-5 h-5 text-[#FF3366]" />,
    modulePath: "src/preprocessing/acoustic_physics.py",
    summary:
      "Computes the discrete Teager-Kaiser Energy Operator to track instantaneous amplitude-frequency burst energy and decompose every cough into Explosive Opening (P1), Forced Expiratory Flow (P2), and Voiced Tail (P3).",
    formula: "Ψ[x(n)] = x(n)² − x(n−1) · x(n+1)",
    params: [
      { label: "P1 Explosive", value: "30–80 ms" },
      { label: "P2 Expiratory", value: "80–300 ms" },
      { label: "P3 Voiced Tail", value: "50–150 ms" },
    ],
    liveValue: (a) =>
      a.cough_phases
        ? `P1 ${a.cough_phases.explosive_ms}ms · P2 ${a.cough_phases.expiratory_ms}ms · P3 ${a.cough_phases.voiced_tail_ms}ms`
        : `${a.segment_bounds.duration_ms} ms burst`,
  },
  {
    id: "vocal_tract",
    title: "LPC Vocal-Tract Gate",
    subtitle: "F0 + Quarter-Wave L̂",
    icon: <AudioLines className="w-5 h-5 text-[#FFB020]" />,
    modulePath: "src/preprocessing/acoustic_physics.py",
    summary:
      "Estimates fundamental frequency F0 (octave-guarded autocorrelation/YIN) and solves LPC order-8 formant poles at 10 kHz to compute vocal-tract length L̂ and regularized Mahalanobis OOD distance D_M for 3-state Pediatric / Adult / Borderline gating.",
    formula: "F_n ≈ (2n−1)c / 4L,   L̂ = c / (2ΔF)  (c = 350 m/s)",
    params: [
      { label: "Pediatric L̂", value: "~8–13 cm" },
      { label: "Adult L̂", value: "~14–18 cm" },
      { label: "Ridge λ", value: "0.05 (108-D)" },
    ],
    liveValue: (a) =>
      a.domain_gate
        ? `F0=${a.domain_gate.f0_hz} Hz · L̂=${a.domain_gate.estimated_vtl_cm} cm · D_M=${a.domain_gate.mahalanobis_distance.toFixed(2)}`
        : `F0=${a.bio_acoustics.estimated_f0_hz} Hz`,
  },
  {
    id: "fluid_lung",
    title: "Lung Fluid Physics",
    subtitle: "Damping & Rattle",
    icon: <Cpu className="w-5 h-5 text-[#10B981]" />,
    modulePath: "src/preprocessing/acoustic_physics.py",
    summary:
      "Extracts alveolar consolidation log-power ratios (100–550 vs 550–2000 & 2000–4000 Hz), PSD regression slope (dB/oct), Hilbert 15–60 Hz secretion rattle modulation, Shannon spectral entropy, and upper-airway dryness.",
    formula: "H = − Σ p_k ln(p_k + ε) / ln(K)   ·   R = log10(E_low / E_mid)",
    params: [
      { label: "Rattle Band", value: "15–60 Hz" },
      { label: "Slope Band", value: "150–3800 Hz" },
      { label: "Physics Dim", value: "24 features" },
    ],
    liveValue: (a) =>
      a.physics_biomarkers
        ? `Ratio ${a.physics_biomarkers.alveolar_consolidation_ratio >= 0 ? "+" : ""}${a.physics_biomarkers.alveolar_consolidation_ratio.toFixed(2)} · H=${a.physics_biomarkers.spectral_entropy.toFixed(3)}`
        : `Centroid ${a.acoustic_biomarkers.spectral_centroid_hz} Hz`,
  },
  {
    id: "mlp",
    title: "Ensemble + WHO IMCI",
    subtitle: "Calibrated Fusion",
    icon: <Brain className="w-5 h-5 text-[#FF3366]" />,
    modulePath: "src/train_physics_ensemble.py + clinical_fusion.py",
    summary:
      "Leak-free 5-fold StratifiedGroupKFold calibrated classifier combining physics + handcrafted features with Youden-J calibration, paired with transparent optional WHO IMCI clinical vitals triage fusion.",
    formula: "P_fused = σ(logit(P_acoustic) + Σ β_i · IMCI_flag_i)",
    params: [
      { label: "Validation", value: "5-Fold SGKF" },
      { label: "Calibration", value: "Youden-J ROC" },
      { label: "Danger Signs", value: "SpO2 / RR / Indraw" },
    ],
    liveValue: (a) =>
      a.prediction.domain_bypassed
        ? "Bypassed (Adult/Non-Cough)"
        : `P=${(a.prediction.pneumonia_probability * 100).toFixed(1)}% (τ=${a.prediction.threshold.toFixed(4)})`,
  },
];

interface PhysicsExplainerProps {
  lastAnalysis?: AnalysisResult | null;
}

export const PhysicsExplainer: React.FC<PhysicsExplainerProps> = ({
  lastAnalysis = null,
}) => {
  const [selectedNodeId, setSelectedNodeId] = useState<string>("vocal_tract");
  const [pathologyView, setPathologyView] = useState<
    "pneumonia" | "bronchitis" | "adult"
  >("pneumonia");

  const selectedNode =
    PIPELINE_NODES.find((n) => n.id === selectedNodeId) || PIPELINE_NODES[0];

  const bronchitisCurve =
    "M 20,175 Q 90,65 170,105 T 340,145 T 520,175 T 680,185";
  const pneumoniaCurve =
    "M 20,182 Q 80,140 165,128 Q 255,112 330,78 Q 430,52 540,115 T 680,168";

  return (
    <div className="space-y-6">
      {/* Pathophysiology & Cough Resonance Physics */}
      <div className="glass-panel rounded-3xl p-6">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 mb-5">
          <div>
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-[#00FF9D]/10 border border-[#00FF9D]/35 text-[11px] font-mono text-[#00FF9D] mb-2">
              <Microscope className="w-3.5 h-3.5" />
              SECTOR 04 // ACOUSTIC PHYSICS &amp; ARCHITECTURE LAB
            </div>
            <h2 className="font-display text-2xl sm:text-3xl font-extrabold text-white tracking-tight">
              Why Alveolar Fluid Consolidation Alters Cough Resonance
            </h2>
            <p className="text-xs sm:text-sm text-slate-300 mt-1 max-w-3xl">
              Cough acoustics act as an inverse physical probe of airway
              impedance. Compare upper-airway bronchial inflammation against
              deep parenchymal fluid consolidation in pediatric pneumonia.
            </p>
          </div>

          <div className="inline-flex p-1 rounded-xl bg-[#030A07] border border-emerald-500/20 font-mono text-xs shrink-0">
            <button
              onClick={() => setPathologyView("pneumonia")}
              className={`px-3.5 py-2 rounded-lg transition ${
                pathologyView === "pneumonia"
                  ? "bg-[#FF3366]/20 text-rose-200 border border-[#FF3366]/55"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Pneumonia (Alveolar)
            </button>
            <button
              onClick={() => setPathologyView("bronchitis")}
              className={`px-3.5 py-2 rounded-lg transition ${
                pathologyView === "bronchitis"
                  ? "bg-[#00FF9D]/20 text-[#00FF9D] border border-[#00FF9D]/55"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Bronchitis (Airway)
            </button>
            <button
              onClick={() => setPathologyView("adult")}
              className={`px-3.5 py-2 rounded-lg transition ${
                pathologyView === "adult"
                  ? "bg-[#FFB020]/20 text-amber-200 border border-[#FFB020]/55"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Adult Vocal Tract (L̂)
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-center">
          <div className="lg:col-span-7 rounded-2xl bg-[#030906] border border-emerald-500/20 p-4">
            <div className="flex items-center justify-between text-[11px] font-mono text-slate-400 mb-2">
              <span>ACOUSTIC ENERGY DISTRIBUTION (100 Hz – 4,000 Hz)</span>
              <span className="text-[#00FF9D]">Acoustic Impedance Shift</span>
            </div>
            <svg viewBox="0 0 700 210" className="w-full h-48">
              <line
                x1="20"
                y1="185"
                x2="680"
                y2="185"
                stroke="rgba(16, 185, 129, 0.25)"
              />
              <rect
                x="45"
                y="15"
                width="600"
                height="170"
                fill="rgba(0, 255, 157, 0.03)"
                stroke="rgba(0, 255, 157, 0.16)"
                strokeDasharray="4 4"
              />

              <path
                d={bronchitisCurve}
                fill="none"
                stroke="#00FF9D"
                strokeWidth={pathologyView === "bronchitis" ? "3.2" : "1.6"}
                opacity={pathologyView === "bronchitis" ? 1 : 0.35}
              />

              <path
                d={pneumoniaCurve}
                fill="none"
                stroke="#FF3366"
                strokeWidth={pathologyView === "pneumonia" ? "3.2" : "1.6"}
                opacity={pathologyView === "pneumonia" ? 1 : 0.35}
              />

              <text
                x="140"
                y="54"
                className="fill-[#00FF9D] font-mono"
                style={{ fontSize: "11px" }}
              >
                Bronchitis: Upper-Airway Formant (~400–900 Hz)
              </text>
              <text
                x="355"
                y="42"
                className="fill-rose-300 font-mono"
                style={{ fontSize: "11px" }}
              >
                Pneumonia: Fluid Consolidation Shift (~1.2–2.5 kHz)
              </text>
              <text
                x="50"
                y="202"
                className="fill-slate-400 font-mono"
                style={{ fontSize: "10px" }}
              >
                100 Hz
              </text>
              <text
                x="340"
                y="202"
                className="fill-slate-400 font-mono"
                style={{ fontSize: "10px" }}
              >
                1,500 Hz
              </text>
              <text
                x="625"
                y="202"
                className="fill-slate-400 font-mono"
                style={{ fontSize: "10px" }}
              >
                4,000 Hz
              </text>
            </svg>
          </div>

          <div className="lg:col-span-5 space-y-3">
            {pathologyView === "pneumonia" ? (
              <motion.div
                key="pneu"
                initial={{ opacity: 0, x: 8 }}
                animate={{ opacity: 1, x: 0 }}
                className="glass-panel-crimson rounded-2xl p-5 space-y-3"
              >
                <h3 className="font-display text-base font-bold text-rose-200">
                  Pneumonia: Alveolar Exudate &amp; Stiff Lung Parenchyma
                </h3>
                <ul className="text-xs text-slate-300 space-y-2 leading-relaxed">
                  <li>
                    <strong className="text-white">Acoustic Impedance:</strong>{" "}
                    Fluid-filled alveoli replace compliant air spaces with dense
                    liquid/cellular exudate, reducing low-frequency chest-wall
                    damping and shifting resonance upward.
                  </li>
                  <li>
                    <strong className="text-white">Turbulent Transients:</strong>{" "}
                    Sudden reopening of collapsed distal airways produces high
                    spectral centroid, elevated spectral flux, and crackling
                    high-frequency bursts (1.2–2.5 kHz).
                  </li>
                  <li>
                    <strong className="text-white">Measured Biomarkers:</strong>{" "}
                    Alveolar consolidation ratio log10(E_low/E_mid), PSD slope
                    (dB/oct), and Shannon spectral entropy inside Phase 2.
                  </li>
                </ul>
              </motion.div>
            ) : pathologyView === "bronchitis" ? (
              <motion.div
                key="bronch"
                initial={{ opacity: 0, x: 8 }}
                animate={{ opacity: 1, x: 0 }}
                className="glass-panel-emerald rounded-2xl p-5 space-y-3"
              >
                <h3 className="font-display text-base font-bold text-[#00FF9D]">
                  Bronchitis: Upper-Airway Mucus &amp; Bronchial Narrowing
                </h3>
                <ul className="text-xs text-slate-300 space-y-2 leading-relaxed">
                  <li>
                    <strong className="text-white">Airway Resonance:</strong>{" "}
                    Inflammation is localized to larger conducting bronchi while
                    alveoli remain aerated, preserving lower-frequency tracheal
                    formants.
                  </li>
                  <li>
                    <strong className="text-white">Rattle Modulation:</strong>{" "}
                    Airflow shearing mobile secretions modulates the Hilbert
                    analytic envelope at 15–60 Hz, elevating rattle modulation
                    energy and TKEO variance.
                  </li>
                  <li>
                    <strong className="text-white">Clinical Distinction:</strong>{" "}
                    Because non-pneumonia controls in this dataset are real
                    bronchitis cases—not healthy voices—separating them requires
                    fine spectral texture rather than simple volume.
                  </li>
                </ul>
              </motion.div>
            ) : (
              <motion.div
                key="adult"
                initial={{ opacity: 0, x: 8 }}
                animate={{ opacity: 1, x: 0 }}
                className="glass-panel-amber rounded-2xl p-5 space-y-3"
              >
                <h3 className="font-display text-base font-bold text-amber-200">
                  Adult vs. Pediatric Quarter-Wave Tube Physics
                </h3>
                <ul className="text-xs text-slate-300 space-y-2 leading-relaxed">
                  <li>
                    <strong className="text-white">Vocal-Fold Mass (F0):</strong>{" "}
                    F0 = (1/2L_v)·√(T/μ). Adult vocal folds yield lower pitch
                    (~100–175 Hz male, ~185–230 Hz female) versus pediatric
                    (~260–420 Hz).
                  </li>
                  <li>
                    <strong className="text-white">Tube Length (L̂):</strong>{" "}
                    Using c = 350 m/s in humidified 37°C airway gas, LPC formants
                    estimate L̂ = c/(2ΔF). Typical adult tract ≈ 14–18 cm vs.
                    pediatric ≈ 8–13 cm.
                  </li>
                  <li>
                    <strong className="text-white">3-State Safety Gate:</strong>{" "}
                    Combines F0, L̂, and regularized Mahalanobis OOD distance
                    D_M to bypass pediatric pneumonia scoring on adult coughs
                    and flag borderline overlap to verify Age.
                  </li>
                </ul>
              </motion.div>
            )}
          </div>
        </div>
      </div>

      {/* Interactive 6-Node Architecture Diagram */}
      <div className="glass-panel rounded-3xl p-6 space-y-5">
        <div>
          <h3 className="font-display text-lg font-bold text-white flex items-center gap-2">
            <Activity className="w-4 h-4 text-[#00FF9D]" />
            Interactive Signal &amp; Neural Pipeline (Click Any Node to Inspect
            DSP Math)
          </h3>
          <p className="text-xs text-slate-400 mt-0.5">
            Every stage below maps directly to PneumoSense&apos;s production
            Python modules.
          </p>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
          {PIPELINE_NODES.map((node, i) => {
            const active = node.id === selectedNodeId;
            return (
              <motion.button
                key={node.id}
                whileHover={{ y: -6, scale: 1.03 }}
                whileTap={{ scale: 0.98 }}
                onClick={() => setSelectedNodeId(node.id)}
                className={`text-left rounded-2xl p-3.5 border transition-colors ${
                  active
                    ? "bg-[#00FF9D]/15 border-[#00FF9D]/70 shadow-emeraldGlow"
                    : "bg-[#040E09] border-emerald-500/20 hover:border-[#00FF9D]/45"
                }`}
              >
                <div className="flex items-center justify-between mb-2">
                  <span className="text-[10px] font-mono text-slate-400">
                    0{i + 1}
                  </span>
                  {node.icon}
                </div>
                <div className="text-xs font-semibold text-white">
                  {node.title}
                </div>
                <div className="text-[10px] font-mono text-slate-400 mt-0.5">
                  {node.subtitle}
                </div>
              </motion.button>
            );
          })}
        </div>

        <motion.div
          key={selectedNode.id}
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          className="rounded-2xl bg-[#030A07] border border-[#00FF9D]/25 p-5 grid grid-cols-1 lg:grid-cols-12 gap-5"
        >
          <div className="lg:col-span-8 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2.5">
                {selectedNode.icon}
                <h4 className="font-display text-base font-bold text-white">
                  {selectedNode.title}
                </h4>
              </div>
              <span className="text-[11px] font-mono px-2.5 py-1 rounded bg-white/5 border border-emerald-500/20 text-[#00FF9D]">
                {selectedNode.modulePath}
              </span>
            </div>
            <p className="text-xs text-slate-300 leading-relaxed">
              {selectedNode.summary}
            </p>
            <div className="rounded-xl bg-[#07150E] border border-[#00FF9D]/20 px-4 py-3 font-mono text-xs text-[#00FF9D] overflow-x-auto">
              {selectedNode.formula}
            </div>
            {lastAnalysis && selectedNode.liveValue && (
              <div className="rounded-xl bg-[#04140D] border border-[#FFB020]/35 px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
                <span className="text-amber-300 uppercase text-[10px]">
                  Live Reading from Last Analyzed Cough
                </span>
                <span className="text-white font-semibold">
                  {selectedNode.liveValue(lastAnalysis)}
                </span>
              </div>
            )}
          </div>

          <div className="lg:col-span-4 space-y-2">
            <div className="text-[10px] font-mono uppercase tracking-[0.18em] text-slate-400">
              Configured Parameters
            </div>
            {selectedNode.params.map((p) => (
              <div
                key={p.label}
                className="flex items-center justify-between px-3 py-2 rounded-xl bg-[#07140E] border border-emerald-500/15 text-xs font-mono"
              >
                <span className="text-slate-400">{p.label}</span>
                <span className="text-white font-semibold">{p.value}</span>
              </div>
            ))}
          </div>
        </motion.div>
      </div>
    </div>
  );
};
