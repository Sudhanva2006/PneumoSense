import React, { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  AudioWaveform,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  FileAudio,
  FileText,
  HeartPulse,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  ShieldCheck,
  X,
} from "lucide-react";
import type {
  AnalysisResult,
  ClinicalCase,
  ClinicalVitalsInput,
  ModelChoice,
  TestSplitResponse,
} from "../types/telemetry";
import { playInferenceChime, playTelemetryTick } from "../utils/telemetryAudio";
import { BioClinicalTriageCard } from "./BioClinicalTriageCard";
import { RadialRiskGauge } from "./RadialRiskGauge";
import { TelemetryVisualizer } from "./TelemetryVisualizer";
import { TriageReportModal } from "./TriageReportModal";

const DEFAULT_VITALS: ClinicalVitalsInput = {
  age_years: 4.0,
  respiratory_rate: 28,
  spo2_percent: 97.0,
  temperature_c: 37.3,
  chest_indrawing: false,
  cough_type: "auto",
  symptom_days: 3,
};

const PIPELINE_STAGES = [
  { id: 1, label: "16 kHz Conditioning", detail: "Mono Resample + Norm" },
  { id: 2, label: "Spectral Subtraction", detail: "100–4k Hz + Noise Gate" },
  { id: 3, label: "108-D / 128-D Features", detail: "MFCC + Temporal/Spectral" },
  { id: 4, label: "MLP Inference", detail: "Calibrated 0.4687" },
];

// Deterministic mini frequency preview heights per specimen card
function previewBarsForId(id: string, isPneumonia: boolean): number[] {
  let seed = 0;
  for (let i = 0; i < id.length; i++) seed += id.charCodeAt(i) * (i + 3);
  return Array.from({ length: 7 }, (_, i) => {
    const raw = Math.abs(Math.sin(seed * 0.7 + i * 1.15));
    const bias = isPneumonia ? (i >= 2 && i <= 4 ? 0.25 : 0.05) : i <= 2 ? 0.22 : 0.05;
    return Math.min(100, Math.max(22, Math.round((raw * 0.72 + bias) * 100)));
  });
}

interface ClinicalCaseDeckProps {
  soundMuted?: boolean;
  demoCaseId?: string | null;
  demoSeq?: number;
  onAnalysis?: (analysis: AnalysisResult) => void;
  agreementBySubject?: Record<string, any>;
}

export const ClinicalCaseDeck: React.FC<ClinicalCaseDeckProps> = ({
  soundMuted = false,
  demoCaseId = null,
  demoSeq = 0,
  onAnalysis,
  agreementBySubject,
}) => {
  const [cases, setCases] = useState<ClinicalCase[]>([]);
  const [testSplit, setTestSplit] = useState<TestSplitResponse | null>(null);
  const [vaultView, setVaultView] = useState<"unseen30" | "curated12">("unseen30");
  const [selectedCase, setSelectedCase] = useState<ClinicalCase | null>(null);
  const [dossierOpen, setDossierOpen] = useState(false);
  const [analysis, setAnalysis] = useState<AnalysisResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [activeStage, setActiveStage] = useState<number>(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [audioSrc, setAudioSrc] = useState<string | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playheadRatio, setPlayheadRatio] = useState(0);
  const [reportOpen, setReportOpen] = useState(false);

  // WHO IMCI Vitals Simulator & Model Choice inside Clinical Dossier
  const [vitalsOpen, setVitalsOpen] = useState(false);
  const [vitalsEnabled, setVitalsEnabled] = useState(true);
  const [vitals, setVitals] = useState<ClinicalVitalsInput>(DEFAULT_VITALS);
  const [modelChoice, setModelChoice] = useState<ModelChoice>("split_70_30");
  const [uploadDragActive, setUploadDragActive] = useState(false);
  const uploadInputRef = useRef<HTMLInputElement | null>(null);

  const audioRef = useRef<HTMLAudioElement | null>(null);

  useEffect(() => {
    fetch("/api/cases")
      .then((r) => r.json())
      .then((d) => {
        if (d.cases) setCases(d.cases);
      })
      .catch((e) => setErrorMsg(`Failed to load clinical vault: ${e.message}`));
    fetch("/api/test-split")
      .then((r) => (r.ok ? r.json() : null))
      .then((d: TestSplitResponse | null) => {
        if (d && d.cases) setTestSplit(d);
      })
      .catch(() => {});
  }, []);

  // Respond to Auto-Demo Tour commands
  useEffect(() => {
    if (!demoCaseId || demoSeq === 0 || cases.length === 0) return;
    const match = cases.find((c) => c.subject_id === demoCaseId);
    if (match) {
      openSpecimenDossier(match, false, true);
    }
  }, [demoCaseId, demoSeq, cases]);

  // Sync audio playback time -> playheadRatio
  useEffect(() => {
    let raf: number | null = null;
    const sync = () => {
      const el = audioRef.current;
      if (el && el.duration > 0 && !el.paused) {
        setPlayheadRatio(Math.min(1, el.currentTime / el.duration));
        raf = requestAnimationFrame(sync);
      }
    };
    if (isPlaying) raf = requestAnimationFrame(sync);
    return () => {
      if (raf !== null) cancelAnimationFrame(raf);
    };
  }, [isPlaying]);

  const animatePipeline = async () => {
    for (let s = 1; s <= 4; s++) {
      setActiveStage(s);
      await new Promise((r) => setTimeout(r, 95));
    }
  };

  const openSpecimenDossier = async (
    item: ClinicalCase,
    autoplay: boolean = true,
    withChime: boolean = true
  ) => {
    if (withChime) playTelemetryTick(soundMuted);
    setSelectedCase(item);
    setDossierOpen(true);
    setLoading(true);
    setErrorMsg(null);
    setPlayheadRatio(0);
    setAudioSrc(item.audio_url);

    const activeVitals = item.default_vitals
      ? { ...item.default_vitals }
      : DEFAULT_VITALS;
    setVitals(activeVitals);

    const stagePromise = animatePipeline();
    try {
      const payload: Record<string, unknown> = {
        case_path: item.case_path,
        model_choice: modelChoice,
      };
      if (vitalsEnabled) Object.assign(payload, activeVitals);

      const res = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const data: AnalysisResult = await res.json();
      await stagePromise;
      setAnalysis(data);
      onAnalysis?.(data);
      if (withChime) {
        playInferenceChime(
          soundMuted,
          data.prediction.pneumonia_probability >= data.prediction.threshold
        );
      }

      if (autoplay && audioRef.current) {
        audioRef.current.src = item.audio_url;
        audioRef.current.currentTime = 0;
        audioRef.current.play().catch(() => {});
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Analysis failed");
    } finally {
      setLoading(false);
    }
  };

  const recomputeVitals = async (
    nextVitals: ClinicalVitalsInput,
    enabled: boolean = vitalsEnabled,
    nextModel: ModelChoice = modelChoice
  ) => {
    setVitals(nextVitals);
    if (!selectedCase) return;
    try {
      const payload: Record<string, unknown> = {
        case_path: selectedCase.case_path,
        model_choice: nextModel,
      };
      if (enabled) Object.assign(payload, nextVitals);
      const res = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (res.ok) {
        const data: AnalysisResult = await res.json();
        setAnalysis(data);
        onAnalysis?.(data);
      }
    } catch {
      // ignore transient error
    }
  };

  const handleUploadFile = async (file: File) => {
    playTelemetryTick(soundMuted);
    setSelectedCase({
      subject_id: "UPLOAD",
      filename: file.name,
      label: "non_pneumonia",
      true_label: "Uploaded Audio (Unlabeled)",
      binary_label: 0,
      case_path: "",
      audio_url: URL.createObjectURL(file),
    });
    setAudioSrc(URL.createObjectURL(file));
    setDossierOpen(true);
    setLoading(true);
    setErrorMsg(null);
    setPlayheadRatio(0);
    const stagePromise = animatePipeline();
    try {
      const formData = new FormData();
      formData.append("file", file, file.name);
      formData.append("model_choice", modelChoice);
      const res = await fetch("/api/analyze", {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const data: AnalysisResult = await res.json();
      await stagePromise;
      setAnalysis(data);
      onAnalysis?.(data);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Upload analysis failed");
    } finally {
      setLoading(false);
    }
  };

  const closeDossier = () => {
    setDossierOpen(false);
    if (audioRef.current && !audioRef.current.paused) {
      audioRef.current.pause();
    }
  };

  const togglePlay = () => {
    const el = audioRef.current;
    if (!el || !audioSrc) return;
    if (el.paused) el.play().catch(() => {});
    else el.pause();
  };

  const handleSeekRatio = (ratio: number) => {
    const el = audioRef.current;
    setPlayheadRatio(ratio);
    if (el && el.duration > 0) {
      el.currentTime = ratio * el.duration;
    }
  };

  const whoRrCutoff =
    vitals.age_years === null
      ? 40
      : vitals.age_years < 0.167
      ? 60
      : vitals.age_years < 1
      ? 50
      : vitals.age_years < 5
      ? 40
      : vitals.age_years < 12
      ? 30
      : 22;

  const isFastBreathing =
    vitals.respiratory_rate !== null && vitals.respiratory_rate >= whoRrCutoff;

  const activeCases: ClinicalCase[] =
    vaultView === "unseen30" && testSplit?.cases?.length
      ? testSplit.cases
      : cases;
  const pneumoniaCases = activeCases.filter((c) => c.label === "pneumonia");
  const bronchitisCases = activeCases.filter((c) => c.label === "non_pneumonia");

  // Left/Right arrow key navigation across active vault clips
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement ||
        activeCases.length === 0
      ) {
        return;
      }
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      const curIdx = selectedCase
        ? activeCases.findIndex((c) => c.subject_id === selectedCase.subject_id)
        : -1;
      const nextIdx =
        e.key === "ArrowRight"
          ? (curIdx + 1) % activeCases.length
          : (curIdx - 1 + activeCases.length) % activeCases.length;
      openSpecimenDossier(activeCases[nextIdx], false, false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [activeCases, selectedCase]);

  return (
    <div className="space-y-6">
      <audio
        ref={audioRef}
        src={audioSrc ?? undefined}
        onPlay={() => setIsPlaying(true)}
        onPause={() => setIsPlaying(false)}
        onEnded={() => {
          setIsPlaying(false);
          setPlayheadRatio(1);
        }}
      />

      {/* Top Clinical Validation Vault Summary Banner */}
      <div className="glass-panel rounded-3xl p-6 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-[#00FF9D]/10 border border-[#00FF9D]/35 text-[11px] font-mono text-[#00FF9D] mb-2">
            <ShieldCheck className="w-3.5 h-3.5" />
            SECTOR 02 // PEDIATRIC CLINICAL VALIDATION VAULT
          </div>
          <h2 className="font-display text-2xl sm:text-3xl font-extrabold text-white tracking-tight">
            Hospital Specimen Vault
          </h2>
          <p className="text-xs sm:text-sm font-mono text-emerald-200/80 mt-1">
            {vaultView === "unseen30" && testSplit
              ? `Strict 70/30 Split: Trained on ${testSplit.summary.train_subjects_count} subjects · Testing ONLY on ${testSplit.summary.test_subjects_count} UNSEEN held-out subjects · Acc ${(testSplit.summary.held_out_30pct_test_metrics.accuracy * 100).toFixed(1)}% · AUC ${testSplit.summary.held_out_30pct_test_metrics.roc_auc.toFixed(3)}`
              : "12 Curated Hospital Recordings · 6 Pneumonia vs. 6 Acute Bronchitis Control"}
          </p>
          <div className="mt-3 inline-flex p-1 rounded-xl bg-[#030A07] border border-emerald-500/25 font-mono text-[11px]">
            <button
              onClick={() => {
                setVaultView("unseen30");
                setModelChoice("split_70_30");
              }}
              className={`px-3 py-1.5 rounded-lg transition ${
                vaultView === "unseen30"
                  ? "bg-[#00FF9D]/20 text-[#00FF9D] border border-[#00FF9D]/45"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Unseen 30% Test Split ({testSplit?.count ?? 52})
            </button>
            <button
              onClick={() => {
                setVaultView("curated12");
                setModelChoice("best_ensemble");
              }}
              className={`px-3 py-1.5 rounded-lg transition ${
                vaultView === "curated12"
                  ? "bg-[#00FF9D]/20 text-[#00FF9D] border border-[#00FF9D]/45"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Curated 12
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3 font-mono text-xs">
          <div className="inline-flex p-1 rounded-xl bg-[#030A07] border border-emerald-500/20 text-[10px]">
            {(
              [
                ["split_70_30", "70/30 Test"],
                ["best_ensemble", "Best Cal."],
                ["svm", "SVM"],
                ["rf", "RF"],
                ["mlp", "MLP"],
              ] as [ModelChoice, string][]
            ).map(([id, label]) => (
              <button
                key={id}
                onClick={() => {
                  setModelChoice(id);
                  if (dossierOpen && selectedCase?.case_path) {
                    recomputeVitals(vitals, vitalsEnabled, id);
                  }
                }}
                className={`px-2.5 py-1.5 rounded-lg transition ${
                  modelChoice === id
                    ? "bg-[#00FF9D]/20 text-[#00FF9D] border border-[#00FF9D]/45"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
          <div className="px-3 py-2 rounded-2xl bg-[#040E09] border border-[#FF3366]/35 text-rose-200">
            <span className="text-[#FF3366] font-bold">{pneumoniaCases.length}</span> Pneumonia
          </div>
          <div className="px-3 py-2 rounded-2xl bg-[#040E09] border border-[#00FF9D]/35 text-emerald-200">
            <span className="text-[#00FF9D] font-bold">{bronchitisCases.length}</span> Bronchitis
          </div>
        </div>
      </div>

      {/* Strict 70/30 Held-Out Test Metrics Summary Strip */}
      {vaultView === "unseen30" && testSplit && (
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 font-mono text-xs">
          {[
            ["TRAIN (70%)", `${testSplit.summary.train_subjects_count} subj`, "text-slate-200"],
            ["TEST UNSEEN (30%)", `${testSplit.summary.test_subjects_count} subj`, "text-[#00FF9D]"],
            ["TEST ACCURACY", `${(testSplit.summary.held_out_30pct_test_metrics.accuracy * 100).toFixed(1)}%`, "text-white"],
            ["TEST ROC-AUC", testSplit.summary.held_out_30pct_test_metrics.roc_auc.toFixed(4), "text-[#00FF9D]"],
            ["SENS / SPEC", `${(testSplit.summary.held_out_30pct_test_metrics.sensitivity * 100).toFixed(0)}% / ${(testSplit.summary.held_out_30pct_test_metrics.specificity * 100).toFixed(0)}%`, "text-amber-300"],
            ["MATRIX (TN/FP/FN/TP)", `${testSplit.summary.held_out_30pct_test_metrics.confusion_matrix.tn}/${testSplit.summary.held_out_30pct_test_metrics.confusion_matrix.fp}/${testSplit.summary.held_out_30pct_test_metrics.confusion_matrix.fn}/${testSplit.summary.held_out_30pct_test_metrics.confusion_matrix.tp}`, "text-emerald-200"],
          ].map(([label, value, color]) => (
            <div
              key={label}
              className="rounded-2xl px-3.5 py-2.5 bg-[#040E09] border border-emerald-500/20"
            >
              <div className="text-[9px] text-slate-400 uppercase">{label}</div>
              <div className={`text-sm font-bold mt-0.5 ${color}`}>{value}</div>
            </div>
          ))}
        </div>
      )}

      {/* Drag-and-Drop Audio Upload Zone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setUploadDragActive(true);
        }}
        onDragLeave={() => setUploadDragActive(false)}
        onDrop={(e) => {
          e.preventDefault();
          setUploadDragActive(false);
          const f = e.dataTransfer.files?.[0];
          if (f) handleUploadFile(f);
        }}
        onClick={() => uploadInputRef.current?.click()}
        className={`rounded-2xl p-4 border-2 border-dashed cursor-pointer transition flex flex-wrap items-center justify-between gap-3 ${
          uploadDragActive
            ? "bg-[#00FF9D]/15 border-[#00FF9D] shadow-emeraldGlow"
            : "bg-[#040E09]/80 border-emerald-500/25 hover:border-[#00FF9D]/60"
        }`}
      >
        <input
          ref={uploadInputRef}
          type="file"
          accept=".wav,.mp3,.ogg,.flac,.m4a"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) handleUploadFile(f);
            e.target.value = "";
          }}
        />
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-[#00FF9D]/12 border border-[#00FF9D]/35 flex items-center justify-center">
            <FileAudio className="w-4 h-4 text-[#00FF9D]" />
          </div>
          <div>
            <div className="text-xs font-semibold text-white">
              Drop any cough recording (.wav, .mp3, .ogg, .flac, .m4a) or click to browse
            </div>
            <div className="text-[11px] font-mono text-slate-400">
              Runs real TKEO 3-phase segmentation, LPC vocal-tract gate, and {modelChoice} inference
            </div>
          </div>
        </div>
        <span className="px-3 py-1.5 rounded-xl bg-[#00FF9D]/15 border border-[#00FF9D]/40 text-[11px] font-mono text-[#00FF9D]">
          Analyze File
        </span>
      </div>

      {errorMsg && (
        <div className="rounded-xl px-4 py-3 bg-[#FF3366]/10 border border-[#FF3366]/40 text-rose-200 text-sm">
          {errorMsg}
        </div>
      )}

      {/* Two Floating 3D Cohort Columns */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Left Zone: Pneumonia Cohort */}
        <div className="glass-panel-crimson rounded-3xl p-5 sm:p-6 space-y-4">
          <div className="flex items-center justify-between border-b border-[#FF3366]/20 pb-3">
            <div className="flex items-center gap-2.5">
              <span className="w-2.5 h-2.5 rounded-full bg-[#FF3366] animate-pulse" />
              <h3 className="font-display text-lg font-bold text-white">
                Pneumonia Cohort — P1 to P18
              </h3>
            </div>
            <span className="text-[11px] font-mono px-2.5 py-0.5 rounded-full bg-[#FF3366]/15 border border-[#FF3366]/40 text-rose-200">
              Alveolar Consolidation
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 max-h-[540px] overflow-y-auto pr-1">
            {pneumoniaCases.map((c) => {
              const bars = previewBarsForId(c.subject_id, true);
              const active = selectedCase?.subject_id === c.subject_id && dossierOpen;
              return (
                <motion.button
                  key={c.subject_id}
                  whileHover={{ y: -8, scale: 1.03 }}
                  whileTap={{ scale: 0.98 }}
                  transition={{ type: "spring", stiffness: 320, damping: 20 }}
                  onClick={() => openSpecimenDossier(c, true)}
                  className={`group text-left rounded-2xl p-4 border transition-colors ${
                    active
                      ? "bg-[#2C0F19] border-[#FF3366] shadow-coralGlow"
                      : "bg-[#12090E]/90 border-[#FF3366]/30 hover:border-[#FF3366]/70 shadow-bioDepth"
                  }`}
                >
                  <div className="flex items-center justify-between mb-2">
                    <span className="font-display text-lg font-bold text-white">
                      {c.subject_id}
                    </span>
                    <span className="px-2 py-0.5 rounded-full bg-[#00FF9D]/15 border border-[#00FF9D]/40 text-[10px] font-mono font-semibold text-[#00FF9D]">
                      TESTED
                    </span>
                  </div>

                  {/* Animated Mini Frequency Bar Preview */}
                  <div className="flex items-end gap-1 h-9 px-2 py-1.5 rounded-xl bg-black/40 border border-white/5 mb-2.5">
                    {bars.map((h, i) => (
                      <motion.div
                        key={i}
                        className="flex-1 rounded-t bg-gradient-to-t from-[#FF3366] to-[#00FF9D]/75"
                        initial={{ height: `${h}%` }}
                        whileHover={{ height: `${Math.min(100, h + 18)}%` }}
                        style={{ height: `${h}%` }}
                      />
                    ))}
                  </div>

                  <div className="flex items-center justify-between text-[11px] font-mono">
                    <span className="text-rose-200/85">{c.filename}</span>
                    <span className="inline-flex items-center gap-1 text-[#00FF9D] group-hover:translate-x-0.5 transition">
                      <Play className="w-3 h-3 fill-current" /> Inspect
                    </span>
                  </div>
                </motion.button>
              );
            })}
          </div>
        </div>

        {/* Right Zone: Non-Pneumonia / Bronchitis Cohort */}
        <div className="glass-panel-emerald rounded-3xl p-5 sm:p-6 space-y-4">
          <div className="flex items-center justify-between border-b border-[#00FF9D]/20 pb-3">
            <div className="flex items-center gap-2.5">
              <span className="w-2.5 h-2.5 rounded-full bg-[#00FF9D]" />
              <h3 className="font-display text-lg font-bold text-white">
                Bronchitis Control — B1 to B18
              </h3>
            </div>
            <span className="text-[11px] font-mono px-2.5 py-0.5 rounded-full bg-[#00FF9D]/15 border border-[#00FF9D]/40 text-[#00FF9D]">
              Non-Pneumonia Cohort
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 max-h-[540px] overflow-y-auto pr-1">
            {bronchitisCases.map((c) => {
              const bars = previewBarsForId(c.subject_id, false);
              const active = selectedCase?.subject_id === c.subject_id && dossierOpen;
              return (
                <motion.button
                  key={c.subject_id}
                  whileHover={{ y: -8, scale: 1.03 }}
                  whileTap={{ scale: 0.98 }}
                  transition={{ type: "spring", stiffness: 320, damping: 20 }}
                  onClick={() => openSpecimenDossier(c, true)}
                  className={`group text-left rounded-2xl p-4 border transition-colors ${
                    active
                      ? "bg-[#09271B] border-[#00FF9D] shadow-emeraldGlow"
                      : "bg-[#06150E]/90 border-emerald-400/25 hover:border-[#00FF9D]/70 shadow-bioDepth"
                  }`}
                >
                  <div className="flex items-center justify-between mb-2">
                    <span className="font-display text-lg font-bold text-white">
                      {c.subject_id}
                    </span>
                    <span className="px-2 py-0.5 rounded-full bg-[#00FF9D]/15 border border-[#00FF9D]/40 text-[10px] font-mono font-semibold text-[#00FF9D]">
                      TESTED
                    </span>
                  </div>

                  {/* Animated Mini Frequency Bar Preview */}
                  <div className="flex items-end gap-1 h-9 px-2 py-1.5 rounded-xl bg-black/40 border border-white/5 mb-2.5">
                    {bars.map((h, i) => (
                      <motion.div
                        key={i}
                        className="flex-1 rounded-t bg-gradient-to-t from-[#10B981] to-[#00FF9D]"
                        initial={{ height: `${h}%` }}
                        whileHover={{ height: `${Math.min(100, h + 18)}%` }}
                        style={{ height: `${h}%` }}
                      />
                    ))}
                  </div>

                  <div className="flex items-center justify-between text-[11px] font-mono">
                    <span className="text-emerald-200/85">{c.filename}</span>
                    <span className="inline-flex items-center gap-1 text-[#00FF9D] group-hover:translate-x-0.5 transition">
                      <Play className="w-3 h-3 fill-current" /> Inspect
                    </span>
                  </div>
                </motion.button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Floating Clinical Dossier Modal */}
      <AnimatePresence>
        {dossierOpen && selectedCase && (
          <div className="fixed inset-0 z-40 flex items-center justify-center bg-black/80 backdrop-blur-md p-4 overflow-y-auto">
            <motion.div
              initial={{ opacity: 0, scale: 0.88, y: 30 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.92, y: 20 }}
              transition={{ type: "spring", stiffness: 280, damping: 24 }}
              className="glass-panel rounded-3xl w-full max-w-6xl max-h-[92vh] overflow-y-auto p-5 sm:p-6 space-y-5"
            >
              {/* Dossier Modal Header + Synchronized Audio Player */}
              <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-emerald-500/20">
                <div>
                  <span className="text-[11px] font-mono uppercase tracking-[0.2em] text-[#00FF9D]">
                    Floating Clinical Specimen Dossier
                  </span>
                  <h3 className="font-display text-2xl font-bold text-white mt-0.5">
                    Subject {selectedCase.subject_id} &mdash;{" "}
                    <span
                      className={
                        selectedCase.binary_label === 1
                          ? "text-[#FF3366]"
                          : "text-[#00FF9D]"
                      }
                    >
                      {selectedCase.true_label}
                    </span>
                  </h3>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <div className="px-3 py-2 rounded-xl bg-[#030A07] border border-emerald-500/20 flex items-center gap-2 text-xs font-mono text-slate-300">
                    <FileAudio className="w-4 h-4 text-[#00FF9D]" />
                    <span>{selectedCase.filename}</span>
                  </div>
                  <button
                    onClick={togglePlay}
                    disabled={!audioSrc}
                    className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#00FF9D]/20 border border-[#00FF9D]/55 text-[#00FF9D] font-mono text-xs font-semibold hover:bg-[#00FF9D]/30 transition"
                  >
                    {isPlaying ? (
                      <>
                        <Pause className="w-3.5 h-3.5" /> PAUSE
                      </>
                    ) : (
                      <>
                        <Play className="w-3.5 h-3.5" /> PLAY
                      </>
                    )}
                  </button>
                  <button
                    onClick={() => {
                      if (audioRef.current) {
                        audioRef.current.currentTime = 0;
                        audioRef.current.play().catch(() => {});
                      }
                    }}
                    className="p-2 rounded-xl bg-white/5 border border-white/10 text-slate-300 hover:bg-white/10"
                    title="Replay audio"
                  >
                    <RotateCcw className="w-4 h-4" />
                  </button>
                  <button
                    onClick={() => {
                      playTelemetryTick(soundMuted);
                      setReportOpen(true);
                    }}
                    disabled={!analysis}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-white/5 border border-emerald-400/35 text-emerald-200 font-mono text-xs font-semibold hover:bg-emerald-400/15 disabled:opacity-40 transition"
                  >
                    <FileText className="w-3.5 h-3.5" />
                    Export Clinical Triage Slip
                  </button>
                  <button
                    onClick={closeDossier}
                    className="p-2 rounded-xl bg-white/5 border border-white/10 text-slate-300 hover:bg-white/10 transition"
                    aria-label="Close clinical dossier"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
              </div>

              {/* 4-Stage Pipeline Bar */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                {PIPELINE_STAGES.map((stage) => {
                  const done = activeStage >= stage.id && !loading;
                  const current = activeStage === stage.id && loading;
                  return (
                    <div
                      key={stage.id}
                      className={`rounded-xl px-3 py-2 border transition-all ${
                        current
                          ? "bg-[#00FF9D]/15 border-[#00FF9D]/60 shadow-emeraldGlow"
                          : done
                          ? "bg-emerald-500/10 border-emerald-400/35"
                          : "bg-white/5 border-white/10 opacity-60"
                      }`}
                    >
                      <div className="flex items-center justify-between text-[10px] font-mono text-slate-400">
                        <span>STAGE 0{stage.id}</span>
                        {current ? (
                          <Loader2 className="w-3 h-3 text-[#00FF9D] animate-spin" />
                        ) : done ? (
                          <CheckCircle2 className="w-3 h-3 text-[#00FF9D]" />
                        ) : (
                          <Activity className="w-3 h-3 text-slate-500" />
                        )}
                      </div>
                      <div className="text-xs font-semibold text-white mt-0.5 truncate">
                        {stage.label}
                      </div>
                      <div className="text-[10px] font-mono text-slate-400 truncate">
                        {stage.detail}
                      </div>
                    </div>
                  );
                })}
              </div>

              {/* Collapsible WHO IMCI Vitals Simulator inside Dossier */}
              <div className="rounded-2xl bg-[#040E09] border border-emerald-500/20 overflow-hidden">
                <div className="px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 border-b border-emerald-500/15">
                  <button
                    onClick={() => setVitalsOpen((o) => !o)}
                    className="flex items-center gap-2 text-xs font-mono uppercase tracking-wider text-[#00FF9D]"
                  >
                    <HeartPulse className="w-4 h-4" />
                    WHO IMCI Clinical Vitals Simulator
                    {vitalsOpen ? (
                      <ChevronUp className="w-4 h-4" />
                    ) : (
                      <ChevronDown className="w-4 h-4" />
                    )}
                  </button>
                  <button
                    onClick={() => {
                      const next = !vitalsEnabled;
                      setVitalsEnabled(next);
                      recomputeVitals(vitals, next);
                    }}
                    className={`px-3 py-1 rounded-lg border font-mono text-[11px] transition ${
                      vitalsEnabled
                        ? "bg-[#00FF9D]/15 border-[#00FF9D]/45 text-[#00FF9D]"
                        : "bg-white/5 border-white/10 text-slate-400"
                    }`}
                  >
                    {vitalsEnabled ? "IMCI Fusion: ON" : "Acoustic-Only"}
                  </button>
                </div>

                {vitalsOpen && (
                  <div
                    className={`p-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3 ${
                      vitalsEnabled
                        ? "opacity-100"
                        : "opacity-45 pointer-events-none"
                    }`}
                  >
                    <div className="p-2.5 rounded-xl bg-[#030A07] border border-white/10">
                      <div className="flex justify-between text-[11px] font-mono mb-1">
                        <span className="text-slate-400">AGE</span>
                        <span className="text-[#00FF9D] font-bold">
                          {vitals.age_years?.toFixed(1)}y
                        </span>
                      </div>
                      <input
                        type="range"
                        min={0.2}
                        max={35}
                        step={0.1}
                        value={vitals.age_years ?? 4}
                        onChange={(e) =>
                          recomputeVitals({
                            ...vitals,
                            age_years: Number(e.target.value),
                          })
                        }
                        className="w-full accent-[#00FF9D]"
                      />
                    </div>

                    <div className="p-2.5 rounded-xl bg-[#030A07] border border-white/10">
                      <div className="flex justify-between text-[11px] font-mono mb-1">
                        <span className="text-slate-400">RESP RATE</span>
                        <span
                          className={`font-bold ${
                            isFastBreathing ? "text-[#FF3366]" : "text-[#00FF9D]"
                          }`}
                        >
                          {vitals.respiratory_rate}/min
                        </span>
                      </div>
                      <input
                        type="range"
                        min={12}
                        max={70}
                        step={1}
                        value={vitals.respiratory_rate ?? 28}
                        onChange={(e) =>
                          recomputeVitals({
                            ...vitals,
                            respiratory_rate: Number(e.target.value),
                          })
                        }
                        className="w-full accent-[#00FF9D]"
                      />
                    </div>

                    <div className="p-2.5 rounded-xl bg-[#030A07] border border-white/10">
                      <div className="flex justify-between text-[11px] font-mono mb-1">
                        <span className="text-slate-400">SpO2</span>
                        <span
                          className={`font-bold ${
                            (vitals.spo2_percent ?? 97) < 92
                              ? "text-[#FF3366]"
                              : "text-[#00FF9D]"
                          }`}
                        >
                          {vitals.spo2_percent?.toFixed(1)}%
                        </span>
                      </div>
                      <input
                        type="range"
                        min={82}
                        max={100}
                        step={0.5}
                        value={vitals.spo2_percent ?? 97}
                        onChange={(e) =>
                          recomputeVitals({
                            ...vitals,
                            spo2_percent: Number(e.target.value),
                          })
                        }
                        className="w-full accent-[#00FF9D]"
                      />
                    </div>

                    <div className="p-2.5 rounded-xl bg-[#030A07] border border-white/10">
                      <div className="flex justify-between text-[11px] font-mono mb-1">
                        <span className="text-slate-400">TEMP</span>
                        <span className="text-amber-300 font-bold">
                          {vitals.temperature_c?.toFixed(1)}°C
                        </span>
                      </div>
                      <input
                        type="range"
                        min={36.0}
                        max={40.5}
                        step={0.1}
                        value={vitals.temperature_c ?? 37.3}
                        onChange={(e) =>
                          recomputeVitals({
                            ...vitals,
                            temperature_c: Number(e.target.value),
                          })
                        }
                        className="w-full accent-[#00FF9D]"
                      />
                    </div>

                    <div className="p-2.5 rounded-xl bg-[#030A07] border border-white/10 flex items-center justify-center">
                      <button
                        onClick={() =>
                          recomputeVitals({
                            ...vitals,
                            chest_indrawing: !vitals.chest_indrawing,
                          })
                        }
                        className={`w-full py-2 px-2 rounded-lg font-mono text-[11px] font-semibold border transition ${
                          vitals.chest_indrawing
                            ? "bg-[#FF3366]/20 border-[#FF3366]/60 text-rose-200"
                            : "bg-white/5 border-white/10 text-slate-300"
                        }`}
                      >
                        {vitals.chest_indrawing
                          ? "Indrawing: YES"
                          : "Indrawing: NO"}
                      </button>
                    </div>
                  </div>
                )}
              </div>

              {/* Telemetry Content inside Dossier */}
              {analysis && (
                <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
                  <div className="xl:col-span-8">
                    <TelemetryVisualizer
                      analysis={analysis}
                      playheadRatio={playheadRatio}
                      onSeekRatio={handleSeekRatio}
                    />
                  </div>
                  <div className="xl:col-span-4 space-y-4">
                    <RadialRiskGauge prediction={analysis.prediction} />
                    {selectedCase && agreementBySubject?.[selectedCase.subject_id] && (
                      <div className="glass-panel rounded-2xl p-4 space-y-2.5 border border-emerald-500/25">
                        <div className="flex items-center justify-between">
                          <span className="text-[11px] font-mono uppercase tracking-[0.16em] text-[#00FF9D]">
                            Model Agreement Meter
                          </span>
                          <span
                            className={`text-[10px] font-mono px-2 py-0.5 rounded-full border uppercase ${
                              agreementBySubject[selectedCase.subject_id]
                                .agreement_status === "agree"
                                ? "bg-[#00FF9D]/15 border-[#00FF9D]/45 text-[#00FF9D]"
                                : "bg-[#FFB020]/15 border-[#FFB020]/45 text-amber-200"
                            }`}
                          >
                            {agreementBySubject[selectedCase.subject_id].agreement_status}
                          </span>
                        </div>
                        <div className="grid grid-cols-3 gap-2 text-center font-mono text-xs">
                          <div className="p-2 rounded-lg bg-[#030A07] border border-white/10">
                            <div className="text-[10px] text-slate-400">
                              MLP (τ={agreementBySubject[selectedCase.subject_id].mlp_threshold})
                            </div>
                            <div className="text-white font-bold mt-0.5">
                              {agreementBySubject[selectedCase.subject_id].mlp_score.toFixed(3)}
                            </div>
                          </div>
                          <div className="p-2 rounded-lg bg-[#030A07] border border-white/10">
                            <div className="text-[10px] text-slate-400">
                              SVM (0.50 default)
                            </div>
                            <div className="text-white font-bold mt-0.5">
                              {agreementBySubject[selectedCase.subject_id].svm_score !== null
                                ? agreementBySubject[selectedCase.subject_id].svm_score.toFixed(3)
                                : "—"}
                            </div>
                          </div>
                          <div className="p-2 rounded-lg bg-[#030A07] border border-white/10">
                            <div className="text-[10px] text-slate-400">
                              RF (0.50 default)
                            </div>
                            <div className="text-white font-bold mt-0.5">
                              {agreementBySubject[selectedCase.subject_id].rf_score !== null
                                ? agreementBySubject[selectedCase.subject_id].rf_score.toFixed(3)
                                : "—"}
                            </div>
                          </div>
                        </div>
                        <p className="text-[10px] font-mono text-slate-400 leading-relaxed">
                          {agreementBySubject[selectedCase.subject_id].note}
                        </p>
                      </div>
                    )}
                    <BioClinicalTriageCard
                      bioAcoustics={analysis.bio_acoustics}
                      multimodal={analysis.multimodal_triage}
                      domainGate={analysis.domain_gate}
                      physicsBiomarkers={analysis.physics_biomarkers}
                      coughPhases={analysis.cough_phases}
                    />
                    <div className="glass-panel rounded-2xl p-4 space-y-2">
                      <div className="text-[11px] font-mono uppercase tracking-[0.16em] text-[#00FF9D] flex items-center gap-1.5">
                        <AudioWaveform className="w-3.5 h-3.5" />
                        Signal Biomarkers
                      </div>
                      <div className="grid grid-cols-2 gap-2 text-xs font-mono">
                        <div className="p-2 rounded-lg bg-[#030A07] border border-white/5">
                          <div className="text-[10px] text-slate-400">PEAK FREQ</div>
                          <div className="text-white font-semibold">
                            {analysis.acoustic_biomarkers.dominant_frequency_hz} Hz
                          </div>
                        </div>
                        <div className="p-2 rounded-lg bg-[#030A07] border border-white/5">
                          <div className="text-[10px] text-slate-400">CENTROID</div>
                          <div className="text-white font-semibold">
                            {analysis.acoustic_biomarkers.spectral_centroid_hz} Hz
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </motion.div>
          </div>
        )}
      </AnimatePresence>

      {reportOpen && analysis && (
        <TriageReportModal
          analysis={analysis}
          subjectLabel={
            selectedCase
              ? `${selectedCase.subject_id} (${selectedCase.filename})`
              : "Clinical Specimen"
          }
          onClose={() => setReportOpen(false)}
        />
      )}
    </div>
  );
};
