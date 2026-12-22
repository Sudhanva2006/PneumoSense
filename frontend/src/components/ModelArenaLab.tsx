import React, { useEffect, useState } from "react";
import { motion } from "framer-motion";
import {
  BarChart3,
  Gauge,
  Layers,
  SlidersHorizontal,
  Sparkles,
  TrendingUp,
} from "lucide-react";
import type { BenchmarksResponse, LearningCurvePoint } from "../types/telemetry";

const REGIME_STYLES: Record<
  string,
  { label: string; color: string; fill: string }
> = {
  Acoustic_Baseline_SVM: {
    label: "Handcrafted Acoustic SVM",
    color: "#00FF9D",
    fill: "rgba(0, 255, 157, 0.14)",
  },
  VGGish_MLP_SpecAugment: {
    label: "Combined VGGish MLP (SpecAugment)",
    color: "#FFB020",
    fill: "rgba(255, 176, 32, 0.14)",
  },
  VGGish_MLP_Unaugmented: {
    label: "Combined VGGish MLP (Unaugmented)",
    color: "#FF3366",
    fill: "rgba(255, 51, 102, 0.13)",
  },
};

const PROPORTION_STEPS = [10, 25, 50, 100] as const;

export const ModelArenaLab: React.FC = () => {
  const [data, setData] = useState<BenchmarksResponse | null>(null);
  const [stepIdx, setStepIdx] = useState<number>(3);
  const [calibratedMode, setCalibratedMode] = useState<boolean>(true);
  const [featureFilter, setFeatureFilter] = useState<
    "all" | "handcrafted" | "combined" | "vggish"
  >("all");
  const [physicsThresholdMode, setPhysicsThresholdMode] = useState<
    "youden" | "high_sens"
  >("youden");
  const [splitSummary, setSplitSummary] = useState<any | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/benchmarks")
      .then((r) => r.json())
      .then((d: BenchmarksResponse) => setData(d))
      .catch((e) => setErrorMsg(`Failed to load benchmarks: ${e.message}`));
    fetch("/api/test-split")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d?.summary) setSplitSummary(d.summary);
      })
      .catch(() => {});
  }, []);

  if (errorMsg) {
    return (
      <div className="rounded-xl p-4 bg-[#FF3366]/10 border border-[#FF3366]/40 text-rose-200">
        {errorMsg}
      </div>
    );
  }

  if (!data) {
    return (
      <div className="glass-panel rounded-3xl p-10 text-center font-mono text-sm text-emerald-200/70">
        Loading 645 benchmark runs from experiments/training_logs/...
      </div>
    );
  }

  const activePercent = PROPORTION_STEPS[stepIdx];

  const W = 720;
  const H = 290;
  const padL = 54;
  const padR = 26;
  const padT = 22;
  const padB = 40;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const minY = 0.38;
  const maxY = 0.82;

  const xForIdx = (i: number) =>
    padL + (i / (PROPORTION_STEPS.length - 1)) * plotW;
  const yForAuc = (v: number) =>
    padT +
    (1 - (Math.max(minY, Math.min(maxY, v)) - minY) / (maxY - minY)) * plotH;

  const buildBandPath = (pts: LearningCurvePoint[]) => {
    if (!pts.length) return "";
    const upper = pts.map(
      (p, i) => `${xForIdx(i)},${yForAuc(p.roc_auc_mean + p.roc_auc_std)}`
    );
    const lower = [...pts].reverse().map((p, ri) => {
      const i = pts.length - 1 - ri;
      return `${xForIdx(i)},${yForAuc(p.roc_auc_mean - p.roc_auc_std)}`;
    });
    return `M ${upper.join(" L ")} L ${lower.join(" L ")} Z`;
  };

  const buildMeanPath = (pts: LearningCurvePoint[]) =>
    pts
      .map(
        (p, i) =>
          `${i === 0 ? "M" : "L"} ${xForIdx(i)},${yForAuc(p.roc_auc_mean)}`
      )
      .join(" ");

  const cal = calibratedMode
    ? data.calibration_comparison.calibrated
    : data.calibration_comparison.uncalibrated;

  const filteredArena = data.cv_benchmarks
    .filter((row) =>
      featureFilter === "all" ? true : row.feature_configuration === featureFilter
    )
    .sort((a, b) => b.roc_auc - a.roc_auc);

  const friendlyName = (row: BenchmarksResponse["cv_benchmarks"][0]) => {
    if (row.feature_configuration === "handcrafted" && row.classifier === "MLP") {
      return "Handcrafted MLP (Calibrated 0.4687)";
    }
    if (row.feature_configuration === "handcrafted" && row.classifier === "SVM") {
      return "Handcrafted SVM";
    }
    if (
      row.feature_configuration === "handcrafted" &&
      row.classifier === "RandomForest"
    ) {
      return "Handcrafted Random Forest";
    }
    if (row.feature_configuration === "vggish" && row.classifier === "MLP") {
      return "VGGish MLP";
    }
    return `${row.feature_configuration.toUpperCase()} ${row.classifier.replace(
      /_/g,
      " "
    )}`;
  };

  return (
    <div className="space-y-6">
      {/* Header + Data Scarcity Slider */}
      <div className="glass-panel rounded-3xl p-6 flex flex-col lg:flex-row lg:items-center justify-between gap-6">
        <div className="max-w-xl">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-[#00FF9D]/10 border border-[#00FF9D]/35 text-[11px] font-mono text-[#00FF9D] mb-2">
            <TrendingUp className="w-3.5 h-3.5" />
            SECTOR 03 // DATA-SCARCITY &amp; CALIBRATION ARENA
          </div>
          <h2 className="font-display text-2xl sm:text-3xl font-extrabold text-white tracking-tight">
            Subject-Wise Learning Curves &amp; Model Arena
          </h2>
          <p className="text-xs sm:text-sm text-slate-300 mt-1">
            Scrub across 10%, 25%, 50%, and 100% of pediatric training subjects
            (5-fold StratifiedGroupKFold &times; 10 seeds = 50 held-out runs per
            point).
          </p>
        </div>

        <div className="w-full lg:w-96 bg-[#040E09] rounded-2xl p-4 border border-[#00FF9D]/25">
          <div className="flex items-center justify-between text-xs font-mono mb-2">
            <span className="text-slate-400 flex items-center gap-1.5">
              <SlidersHorizontal className="w-3.5 h-3.5 text-[#00FF9D]" />
              TRAINING DATA BUDGET
            </span>
            <span className="text-[#00FF9D] font-bold text-sm">
              {activePercent}% Subjects
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={3}
            step={1}
            value={stepIdx}
            onChange={(e) => setStepIdx(Number(e.target.value))}
            className="w-full accent-[#00FF9D] cursor-pointer"
          />
          <div className="flex justify-between text-[11px] font-mono text-slate-400 mt-1.5">
            {PROPORTION_STEPS.map((p, idx) => (
              <button
                key={p}
                onClick={() => setStepIdx(idx)}
                className={`px-2 py-0.5 rounded transition ${
                  idx === stepIdx
                    ? "bg-[#00FF9D]/20 text-[#00FF9D] font-semibold"
                    : "hover:text-slate-200"
                }`}
              >
                {p}%
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Strict 70% Training / 30% Unseen Held-Out Test Split Card */}
      {splitSummary && (
        <div className="glass-panel rounded-3xl p-5 border border-[#00FF9D]/30 bg-gradient-to-r from-[#04140D]/90 to-[#061A11]/80">
          <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 mb-4">
            <div>
              <div className="text-[11px] font-mono uppercase tracking-[0.18em] text-[#00FF9D]">
                EXHIBITION EVALUATION PROTOCOL // ZERO SUBJECT LEAKAGE
              </div>
              <h3 className="font-display text-lg sm:text-xl font-bold text-white mt-0.5">
                {splitSummary.split_strategy}
              </h3>
              <p className="text-xs font-mono text-slate-400 mt-0.5">
                Trained on {splitSummary.train_subjects_count} subjects ({splitSummary.train_pneumonia}P / {splitSummary.train_non_pneumonia}NP) &bull; Tested on {splitSummary.test_subjects_count} unseen subjects ({splitSummary.test_pneumonia}P / {splitSummary.test_non_pneumonia}NP) &bull; Winner: {splitSummary.selected_model} (τ = {splitSummary.calibrated_threshold})
              </p>
            </div>
            <div className="flex flex-wrap gap-2 text-[11px] font-mono">
              <span className="px-3 py-1.5 rounded-xl bg-[#00FF9D]/15 border border-[#00FF9D]/40 text-[#00FF9D]">
                TP={splitSummary.held_out_30pct_test_metrics?.confusion_matrix?.tp} / TN={splitSummary.held_out_30pct_test_metrics?.confusion_matrix?.tn}
              </span>
              <span className="px-3 py-1.5 rounded-xl bg-[#FFB020]/15 border border-[#FFB020]/40 text-amber-200">
                FP={splitSummary.held_out_30pct_test_metrics?.confusion_matrix?.fp} / FN={splitSummary.held_out_30pct_test_metrics?.confusion_matrix?.fn}
              </span>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
            {[
              {
                label: "30% Test ROC-AUC",
                val: splitSummary.held_out_30pct_test_metrics?.roc_auc?.toFixed(4),
                accent: "text-[#00FF9D]",
              },
              {
                label: "30% Test Accuracy",
                val: `${((splitSummary.held_out_30pct_test_metrics?.accuracy ?? 0) * 100).toFixed(1)}%`,
                accent: "text-white",
              },
              {
                label: "Specificity",
                val: `${((splitSummary.held_out_30pct_test_metrics?.specificity ?? 0) * 100).toFixed(1)}%`,
                accent: "text-[#00FF9D]",
              },
              {
                label: "Sensitivity",
                val: `${((splitSummary.held_out_30pct_test_metrics?.sensitivity ?? 0) * 100).toFixed(1)}%`,
                accent: "text-amber-300",
              },
              {
                label: "Precision",
                val: `${((splitSummary.held_out_30pct_test_metrics?.precision ?? 0) * 100).toFixed(1)}%`,
                accent: "text-emerald-200",
              },
              {
                label: "F1 Score",
                val: splitSummary.held_out_30pct_test_metrics?.f1_score?.toFixed(4),
                accent: "text-slate-200",
              },
            ].map((m) => (
              <div
                key={m.label}
                className="rounded-2xl bg-[#030A07] border border-emerald-500/20 p-3"
              >
                <div className="text-[10px] font-mono uppercase text-slate-400">
                  {m.label}
                </div>
                <div className={`font-mono text-lg font-bold mt-1 ${m.accent}`}>
                  {m.val ?? "—"}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Main Chart + Calibration Sensitivity Card */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <div className="xl:col-span-8 glass-panel rounded-3xl p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <h3 className="text-xs font-mono uppercase tracking-[0.18em] text-[#00FF9D]">
              ROC-AUC Across Training Scarcity (Mean &plusmn; 1 SD Shaded Bands)
            </h3>
            <div className="flex flex-wrap gap-3 text-[11px] font-mono">
              {data.regimes.map((reg) => {
                const st = REGIME_STYLES[reg] || {
                  label: reg,
                  color: "#94A3B8",
                };
                return (
                  <span key={reg} className="inline-flex items-center gap-1.5">
                    <span
                      className="w-2.5 h-2.5 rounded-full"
                      style={{ backgroundColor: st.color }}
                    />
                    <span className="text-slate-300">{st.label}</span>
                  </span>
                );
              })}
            </div>
          </div>

          <div className="rounded-2xl bg-[#030906] border border-emerald-500/20 p-2">
            <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
              {[0.4, 0.5, 0.6, 0.7, 0.8].map((tick) => {
                const y = yForAuc(tick);
                return (
                  <g key={tick}>
                    <line
                      x1={padL}
                      y1={y}
                      x2={W - padR}
                      y2={y}
                      stroke={
                        tick === 0.5
                          ? "rgba(255, 176, 32, 0.35)"
                          : "rgba(16, 185, 129, 0.14)"
                      }
                      strokeDasharray={tick === 0.5 ? "5 4" : undefined}
                    />
                    <text
                      x={padL - 8}
                      y={y + 4}
                      textAnchor="end"
                      className="fill-slate-400 font-mono"
                      style={{ fontSize: "10px" }}
                    >
                      {tick.toFixed(2)}
                    </text>
                  </g>
                );
              })}

              <motion.line
                x1={xForIdx(stepIdx)}
                y1={padT}
                x2={xForIdx(stepIdx)}
                y2={H - padB}
                stroke="rgba(0, 255, 157, 0.6)"
                strokeWidth="1.5"
                strokeDasharray="4 4"
                animate={{ x1: xForIdx(stepIdx), x2: xForIdx(stepIdx) }}
                transition={{ type: "spring", stiffness: 260, damping: 24 }}
              />

              {PROPORTION_STEPS.map((p, i) => (
                <text
                  key={p}
                  x={xForIdx(i)}
                  y={H - 12}
                  textAnchor="middle"
                  className={`font-mono ${
                    i === stepIdx
                      ? "fill-[#00FF9D] font-bold"
                      : "fill-slate-400"
                  }`}
                  style={{ fontSize: "11px" }}
                >
                  {p}% Data
                </text>
              ))}

              {data.regimes.map((reg) => {
                const pts = data.learning_curves[reg] || [];
                const st = REGIME_STYLES[reg] || {
                  label: reg,
                  color: "#00FF9D",
                  fill: "rgba(0,255,157,0.12)",
                };
                const activePt = pts[stepIdx];
                return (
                  <g key={reg}>
                    <path d={buildBandPath(pts)} fill={st.fill} />
                    <motion.path
                      d={buildMeanPath(pts)}
                      fill="none"
                      stroke={st.color}
                      strokeWidth="2.6"
                      initial={{ opacity: 0 }}
                      animate={{ opacity: 1 }}
                      transition={{ duration: 0.6 }}
                    />
                    {pts.map((pt, idx) => (
                      <circle
                        key={pt.training_percent}
                        cx={xForIdx(idx)}
                        cy={yForAuc(pt.roc_auc_mean)}
                        r={idx === stepIdx ? 6 : 3.5}
                        fill={idx === stepIdx ? "#FFFFFF" : st.color}
                        stroke={st.color}
                        strokeWidth={idx === stepIdx ? 3 : 1}
                      />
                    ))}
                    {activePt && (
                      <text
                        x={xForIdx(stepIdx) + (stepIdx === 3 ? -10 : 10)}
                        y={yForAuc(activePt.roc_auc_mean) - 10}
                        textAnchor={stepIdx === 3 ? "end" : "start"}
                        className="font-mono font-semibold"
                        style={{ fontSize: "10px", fill: st.color }}
                      >
                        {activePt.roc_auc_mean.toFixed(3)}
                      </text>
                    )}
                  </g>
                );
              })}
            </svg>
          </div>

          {/* 3D Hover Readout Cards */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mt-4">
            {data.regimes.map((reg) => {
              const pt = data.learning_curves[reg]?.[stepIdx];
              const st = REGIME_STYLES[reg];
              if (!pt || !st) return null;
              return (
                <motion.div
                  key={reg}
                  whileHover={{ y: -4, scale: 1.02 }}
                  className="rounded-2xl p-3.5 bg-[#040E09] border border-emerald-500/20"
                >
                  <div
                    className="text-[11px] font-mono font-semibold truncate"
                    style={{ color: st.color }}
                  >
                    {st.label}
                  </div>
                  <div className="flex items-baseline justify-between mt-1.5 font-mono">
                    <span className="text-lg font-bold text-white">
                      {pt.roc_auc_mean.toFixed(3)}
                      <span className="text-[11px] text-slate-400 font-normal">
                        {" "}
                        &plusmn; {pt.roc_auc_std.toFixed(3)}
                      </span>
                    </span>
                    <span className="text-[11px] text-slate-400">
                      Sens: {(pt.sensitivity_mean * 100).toFixed(1)}%
                    </span>
                  </div>
                </motion.div>
              );
            })}
          </div>
        </div>

        {/* Calibration & Class-Weighting Toggle Card */}
        <div className="xl:col-span-4 glass-panel rounded-3xl p-5 flex flex-col justify-between space-y-4">
          <div>
            <div className="flex items-center justify-between mb-3">
              <span className="text-xs font-mono uppercase tracking-[0.18em] text-[#00FF9D] flex items-center gap-1.5">
                <Gauge className="w-4 h-4" />
                Sensitivity Calibration
              </span>
              <span className="px-2 py-0.5 rounded bg-[#00FF9D]/15 border border-[#00FF9D]/40 text-[10px] font-mono text-[#00FF9D]">
                +26.18 pts
              </span>
            </div>

            <p className="text-xs text-slate-300 leading-relaxed">
              With 82 pneumonia vs 91 non-pneumonia subjects, an unweighted
              0.50 cutoff misses 75% of pneumonia cases. Adding inverse{" "}
              <span className="font-mono text-[#00FF9D]">pos_weight</span> BCE +
              Youden-J threshold calibration (
              <span className="font-mono text-[#00FF9D]">0.4687</span>) more
              than doubles pneumonia sensitivity.
            </p>

            <div className="mt-4 grid grid-cols-2 gap-1.5 p-1 rounded-xl bg-[#030A07] border border-emerald-500/20 font-mono text-[11px]">
              <button
                onClick={() => setCalibratedMode(false)}
                className={`py-2 px-2 rounded-lg transition ${
                  !calibratedMode
                    ? "bg-[#FFB020]/20 text-amber-200 border border-[#FFB020]/50"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Uncalibrated (0.50)
              </button>
              <button
                onClick={() => setCalibratedMode(true)}
                className={`py-2 px-2 rounded-lg transition ${
                  calibratedMode
                    ? "bg-[#00FF9D]/20 text-[#00FF9D] border border-[#00FF9D]/50 shadow-emeraldGlow"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Calibrated (0.4687)
              </button>
            </div>
          </div>

          <div className="space-y-3 bg-[#040E09] rounded-2xl p-4 border border-emerald-500/20">
            <div className="text-xs font-mono text-slate-200 font-semibold">
              {cal.label}
            </div>

            <div>
              <div className="flex justify-between text-xs font-mono mb-1">
                <span className="text-slate-400">Pneumonia Sensitivity</span>
                <span
                  className={
                    calibratedMode
                      ? "text-[#00FF9D] font-bold"
                      : "text-amber-300 font-bold"
                  }
                >
                  {cal.sensitivity_pct.toFixed(2)}%
                </span>
              </div>
              <div className="h-2.5 rounded-full bg-[#030A07] border border-white/10 overflow-hidden">
                <motion.div
                  className={`h-full rounded-full ${
                    calibratedMode ? "bg-[#00FF9D]" : "bg-[#FFB020]"
                  }`}
                  animate={{ width: `${cal.sensitivity_pct}%` }}
                  transition={{ duration: 0.45 }}
                />
              </div>
            </div>

            <div>
              <div className="flex justify-between text-xs font-mono mb-1">
                <span className="text-slate-400">Specificity</span>
                <span className="text-emerald-300 font-bold">
                  {cal.specificity_pct.toFixed(2)}%
                </span>
              </div>
              <div className="h-2.5 rounded-full bg-[#030A07] border border-white/10 overflow-hidden">
                <motion.div
                  className="h-full rounded-full bg-[#10B981]"
                  animate={{ width: `${cal.specificity_pct}%` }}
                  transition={{ duration: 0.45 }}
                />
              </div>
            </div>

            <div>
              <div className="flex justify-between text-xs font-mono mb-1">
                <span className="text-slate-400">F1-Score</span>
                <span className="text-slate-200 font-bold">
                  {cal.f1_pct.toFixed(2)}%
                </span>
              </div>
              <div className="h-2.5 rounded-full bg-[#030A07] border border-white/10 overflow-hidden">
                <motion.div
                  className="h-full rounded-full bg-emerald-400/75"
                  animate={{ width: `${cal.f1_pct}%` }}
                  transition={{ duration: 0.45 }}
                />
              </div>
            </div>

            <p className="text-[11px] text-slate-400 pt-1 border-t border-white/5">
              {cal.notes}
            </p>
          </div>
        </div>
      </div>

      {/* Physics vs Handcrafted vs VGGish Comparison + Domain Gate Validation */}
      {(data.physics_benchmarks?.length || data.domain_gate_validation) && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
          {data.physics_benchmarks && data.physics_benchmarks.length > 0 && (
            <div className="xl:col-span-7 glass-panel-emerald rounded-3xl p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <span className="text-[10px] font-mono uppercase tracking-[0.18em] text-[#00FF9D]">
                    Physics vs. Handcrafted vs. VGGish (5-Fold SGKF OOF)
                  </span>
                  <h3 className="font-display text-base font-bold text-white mt-0.5">
                    Real Leak-Free Feature-Set Comparison
                  </h3>
                </div>
                <div className="inline-flex p-1 rounded-xl bg-[#030A07] border border-emerald-500/20 font-mono text-[10px]">
                  <button
                    onClick={() => setPhysicsThresholdMode("youden")}
                    className={`px-2.5 py-1 rounded-lg transition ${
                      physicsThresholdMode === "youden"
                        ? "bg-[#00FF9D]/20 text-[#00FF9D] border border-[#00FF9D]/45"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    Youden-J τ
                  </button>
                  <button
                    onClick={() => setPhysicsThresholdMode("high_sens")}
                    className={`px-2.5 py-1 rounded-lg transition ${
                      physicsThresholdMode === "high_sens"
                        ? "bg-[#FFB020]/20 text-amber-200 border border-[#FFB020]/45"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    High-Sens τ
                  </button>
                </div>
              </div>

              <div className="space-y-2 max-h-72 overflow-y-auto pr-1">
                {data.physics_benchmarks.slice(0, 10).map((row, idx) => {
                  const sens =
                    physicsThresholdMode === "youden"
                      ? row.sensitivity
                      : row.high_sens_sensitivity;
                  const spec =
                    physicsThresholdMode === "youden"
                      ? row.specificity
                      : row.high_sens_specificity;
                  const thr =
                    physicsThresholdMode === "youden"
                      ? row.youden_threshold
                      : row.high_sens_threshold;
                  return (
                    <div
                      key={`${row.feature_set}-${row.model}-${idx}`}
                      className={`p-3 rounded-xl border text-xs font-mono space-y-1.5 ${
                        idx === 0
                          ? "bg-[#00FF9D]/10 border-[#00FF9D]/45"
                          : "bg-[#040E09] border-emerald-500/15"
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-white font-semibold truncate">
                          {idx === 0 && "★ "}
                          {row.feature_set} ·{" "}
                          <span className="text-emerald-300">{row.model}</span>
                        </span>
                        <span className="text-[#00FF9D] font-bold">
                          AUC {row.roc_auc.toFixed(4)}
                        </span>
                      </div>
                      <div className="h-1.5 rounded-full bg-[#030A07] overflow-hidden">
                        <div
                          className="h-full rounded-full bg-gradient-to-r from-[#10B981] to-[#00FF9D]"
                          style={{ width: `${Math.round(row.roc_auc * 100)}%` }}
                        />
                      </div>
                      <div className="flex flex-wrap gap-3 text-[10px] text-slate-300">
                        <span>Acc {(row.accuracy * 100).toFixed(1)}%</span>
                        <span className="text-[#00FF9D]">
                          Sens {(sens * 100).toFixed(1)}%
                        </span>
                        <span>Spec {(spec * 100).toFixed(1)}%</span>
                        <span>Brier {row.brier_score.toFixed(3)}</span>
                        <span className="text-amber-300">τ={thr.toFixed(4)}</span>
                      </div>
                    </div>
                  );
                })}
              </div>
              <p className="text-[10px] font-mono text-slate-400">
                Source: experiments/training_logs/physics_benchmark_results.csv
              </p>
            </div>
          )}

          {data.domain_gate_validation && (
            <div className="xl:col-span-5 glass-panel rounded-3xl p-5 space-y-4">
              <div>
                <span className="text-[10px] font-mono uppercase tracking-[0.18em] text-[#FFB020]">
                  3-State Vocal-Tract Domain Gate Validation
                </span>
                <h3 className="font-display text-base font-bold text-white mt-0.5">
                  Adult vs. Pediatric Physics Verification
                </h3>
              </div>

              <div className="grid grid-cols-2 gap-2.5 font-mono text-xs">
                <div className="p-3 rounded-xl bg-[#040E09] border border-[#FFB020]/35">
                  <div className="text-[10px] text-amber-300">
                    ADULT TUBE (L≈15.6–17.5 cm)
                  </div>
                  <div className="text-xl font-bold text-white mt-1">
                    {data.domain_gate_validation.synthetic_adult_tube_validation.detection_rate_pct.toFixed(
                      0
                    )}
                    %
                  </div>
                  <div className="text-[10px] text-slate-400">
                    {
                      data.domain_gate_validation.synthetic_adult_tube_validation
                        .detected_as_adult
                    }
                    /
                    {
                      data.domain_gate_validation.synthetic_adult_tube_validation
                        .n_samples
                    }{" "}
                    detected as ADULT
                  </div>
                </div>
                <div className="p-3 rounded-xl bg-[#040E09] border border-[#00FF9D]/35">
                  <div className="text-[10px] text-[#00FF9D]">
                    PEDIATRIC TUBE (L≈9.6–11.4 cm)
                  </div>
                  <div className="text-xl font-bold text-white mt-1">
                    {data.domain_gate_validation.synthetic_pediatric_tube_validation.detection_rate_pct.toFixed(
                      0
                    )}
                    %
                  </div>
                  <div className="text-[10px] text-slate-400">
                    {
                      data.domain_gate_validation
                        .synthetic_pediatric_tube_validation.detected_as_pediatric
                    }
                    /
                    {
                      data.domain_gate_validation
                        .synthetic_pediatric_tube_validation.n_samples
                    }{" "}
                    detected as PEDIATRIC
                  </div>
                </div>
              </div>

              <div className="rounded-xl p-3.5 bg-[#040E09] border border-emerald-500/20 space-y-2 text-xs font-mono">
                <div className="text-[10px] uppercase text-slate-400">
                  Real Pediatric Cohort (n=
                  {
                    data.domain_gate_validation.real_pediatric_cohort_validation
                      .n_total
                  }
                  )
                </div>
                <div className="grid grid-cols-3 gap-2 text-center">
                  <div className="p-2 rounded-lg bg-[#00FF9D]/10 border border-[#00FF9D]/30">
                    <div className="text-[10px] text-[#00FF9D]">PED</div>
                    <div className="font-bold text-white">
                      {data.domain_gate_validation.real_pediatric_cohort_validation.pediatric_rate_pct.toFixed(
                        1
                      )}
                      %
                    </div>
                  </div>
                  <div className="p-2 rounded-lg bg-[#FFB020]/10 border border-[#FFB020]/30">
                    <div className="text-[10px] text-amber-300">BORDER</div>
                    <div className="font-bold text-white">
                      {data.domain_gate_validation.real_pediatric_cohort_validation.borderline_rate_pct.toFixed(
                        1
                      )}
                      %
                    </div>
                  </div>
                  <div className="p-2 rounded-lg bg-white/5 border border-white/10">
                    <div className="text-[10px] text-slate-300">ADULT</div>
                    <div className="font-bold text-white">
                      {data.domain_gate_validation.real_pediatric_cohort_validation.adult_false_gate_pct.toFixed(
                        1
                      )}
                      %
                    </div>
                  </div>
                </div>
                <div className="text-[10px] text-slate-400 flex flex-wrap justify-between gap-2 pt-1 border-t border-white/5">
                  <span>
                    Median F0:{" "}
                    {
                      data.domain_gate_validation.real_pediatric_cohort_validation
                        .median_f0_hz
                    }{" "}
                    Hz
                  </span>
                  <span>
                    Median L̂:{" "}
                    {
                      data.domain_gate_validation.real_pediatric_cohort_validation
                        .median_vtl_cm
                    }{" "}
                    cm
                  </span>
                  <span>
                    D_M p98:{" "}
                    {
                      data.domain_gate_validation.real_pediatric_cohort_validation
                        .p98_mahalanobis_d
                    }
                  </span>
                </div>
              </div>

              <p className="text-[10px] text-slate-400 leading-relaxed">
                {data.domain_gate_validation.validation_note}
              </p>
            </div>
          )}
        </div>
      )}

      {/* Ensemble + Multimodal Fusion Summary Strip */}
      {(data.ensemble_benchmark || data.multimodal_summary) && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {data.ensemble_benchmark && (
            <div className="glass-panel-emerald rounded-3xl p-5 flex flex-col justify-between gap-3">
              <div>
                <span className="text-[10px] font-mono uppercase tracking-[0.18em] text-[#00FF9D]">
                  Upgraded Production Classifier (5-Fold Leak-Free CV)
                </span>
                <h4 className="font-display text-base font-bold text-white mt-1">
                  {data.ensemble_benchmark.ensemble_architecture}
                </h4>
              </div>
              <div className="grid grid-cols-4 gap-2 font-mono text-xs">
                <div className="p-2.5 rounded-xl bg-[#040E09] border border-[#00FF9D]/30">
                  <div className="text-[10px] text-slate-400">FOLD AUC</div>
                  <div className="text-sm font-bold text-[#00FF9D]">
                    {data.ensemble_benchmark.mean_fold_roc_auc.toFixed(4)}
                  </div>
                </div>
                <div className="p-2.5 rounded-xl bg-[#040E09] border border-white/10">
                  <div className="text-[10px] text-slate-400">ACCURACY</div>
                  <div className="text-sm font-bold text-white">
                    {(data.ensemble_benchmark.oof_accuracy * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="p-2.5 rounded-xl bg-[#040E09] border border-white/10">
                  <div className="text-[10px] text-slate-400">SENSITIVITY</div>
                  <div className="text-sm font-bold text-[#00FF9D]">
                    {(data.ensemble_benchmark.oof_sensitivity * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="p-2.5 rounded-xl bg-[#040E09] border border-white/10">
                  <div className="text-[10px] text-slate-400">SPECIFICITY</div>
                  <div className="text-sm font-bold text-emerald-200">
                    {(data.ensemble_benchmark.oof_specificity * 100).toFixed(1)}%
                  </div>
                </div>
              </div>
            </div>
          )}

          {data.multimodal_summary && (
            <div className="glass-panel rounded-3xl p-5 flex flex-col justify-between gap-3">
              <div>
                <span className="text-[10px] font-mono uppercase tracking-[0.18em] text-[#00FF9D]">
                  WHO IMCI Clinical-Prior Fusion Benchmark (173 Subjects)
                </span>
                <p className="text-xs text-slate-300 mt-1">
                  {data.multimodal_summary.note}
                </p>
              </div>
              <div className="grid grid-cols-2 gap-3 font-mono text-xs">
                <div className="px-4 py-3 rounded-2xl bg-[#040E09] border border-white/10">
                  <div className="text-[10px] text-slate-400">ACOUSTIC ONLY</div>
                  <div className="text-sm font-bold text-white mt-0.5">
                    AUC {data.multimodal_summary.acoustic_only.roc_auc.toFixed(3)} ·
                    Sens{" "}
                    {(
                      data.multimodal_summary.acoustic_only.sensitivity * 100
                    ).toFixed(1)}
                    %
                  </div>
                </div>
                <div className="px-4 py-3 rounded-2xl bg-[#040E09] border border-[#00FF9D]/40">
                  <div className="text-[10px] text-[#00FF9D]">
                    MULTIMODAL WHO IMCI
                  </div>
                  <div className="text-sm font-bold text-[#00FF9D] mt-0.5">
                    AUC{" "}
                    {data.multimodal_summary.multimodal_who_imci.roc_auc.toFixed(3)}{" "}
                    · Sens{" "}
                    {(
                      data.multimodal_summary.multimodal_who_imci.sensitivity * 100
                    ).toFixed(1)}
                    %
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Model Arena Table */}
      <div className="glass-panel rounded-3xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h3 className="font-display text-base font-bold text-white flex items-center gap-2">
              <BarChart3 className="w-4 h-4 text-[#00FF9D]" />
              Live Model Arena (5-Fold Subject-Wise Cross-Validation)
            </h3>
            <p className="text-xs text-slate-400">
              Parsed directly from{" "}
              <span className="font-mono text-[#00FF9D]">
                experiments/training_logs/experiment_results.csv
              </span>
            </p>
          </div>

          <div className="flex items-center gap-1 bg-[#030A07] p-1 rounded-xl border border-emerald-500/20 text-[11px] font-mono">
            {(["all", "handcrafted", "combined", "vggish"] as const).map((f) => (
              <button
                key={f}
                onClick={() => setFeatureFilter(f)}
                className={`px-3 py-1 rounded-lg uppercase transition ${
                  featureFilter === f
                    ? "bg-[#00FF9D]/20 text-[#00FF9D] border border-[#00FF9D]/45"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {f}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs font-mono">
            <thead>
              <tr className="border-b border-emerald-500/20 text-slate-400 uppercase text-[10px] tracking-wider">
                <th className="py-2.5 pr-4">Model / Regime</th>
                <th className="py-2.5 px-3">Features</th>
                <th className="py-2.5 px-3">ROC-AUC</th>
                <th className="py-2.5 px-3">Sensitivity</th>
                <th className="py-2.5 px-3">Specificity</th>
                <th className="py-2.5 px-3">F1</th>
                <th className="py-2.5 px-3">Accuracy</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-emerald-500/10">
              {filteredArena.map((row, idx) => {
                const isDeployed =
                  row.feature_configuration === "handcrafted" &&
                  row.classifier === "MLP";
                return (
                  <tr
                    key={`${row.feature_configuration}-${row.classifier}-${idx}`}
                    className={`transition ${
                      isDeployed
                        ? "bg-[#00FF9D]/10 text-white"
                        : "hover:bg-white/5 text-slate-300"
                    }`}
                  >
                    <td className="py-3 pr-4 font-sans font-medium flex items-center gap-2">
                      {isDeployed && (
                        <Sparkles className="w-3.5 h-3.5 text-[#00FF9D] shrink-0" />
                      )}
                      <span>{friendlyName(row)}</span>
                      {isDeployed && (
                        <span className="px-1.5 py-0.5 rounded bg-[#00FF9D]/20 border border-[#00FF9D]/45 text-[9px] font-mono text-[#00FF9D]">
                          DEPLOYED
                        </span>
                      )}
                    </td>
                    <td className="py-3 px-3 text-slate-400">
                      <span className="inline-flex items-center gap-1">
                        <Layers className="w-3 h-3" />
                        {row.feature_configuration}
                      </span>
                    </td>
                    <td className="py-3 px-3">
                      <div className="flex items-center gap-2">
                        <span className="text-[#00FF9D] font-semibold w-12">
                          {row.roc_auc.toFixed(3)}
                        </span>
                        <div className="w-20 h-1.5 rounded-full bg-[#030A07] overflow-hidden hidden sm:block">
                          <div
                            className="h-full bg-[#00FF9D]"
                            style={{ width: `${Math.round(row.roc_auc * 100)}%` }}
                          />
                        </div>
                      </div>
                    </td>
                    <td className="py-3 px-3 text-emerald-300">
                      {(row.sensitivity * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 px-3">
                      {(row.specificity * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 px-3">
                      {(row.f1_score * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 px-3">
                      {(row.accuracy * 100).toFixed(1)}%
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
