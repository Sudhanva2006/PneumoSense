import React, { useMemo, useState } from "react";
import {
  Activity,
  CheckCircle2,
  Loader2,
  Play,
  RefreshCw,
  SlidersHorizontal,
  XCircle,
} from "lucide-react";

export interface HeldoutClip {
  subject_id: string;
  filename: string;
  label: string;
  true_label: string;
  binary_label: number;
  case_path: string;
  audio_url: string;
  predicted_probability: number;
  predicted_label: number;
  correct: boolean;
}

export interface LearningCurvePt {
  training_proportion: number;
  training_percent: number;
  n_runs: number;
  roc_auc_mean: number;
  roc_auc_std: number;
  sensitivity_mean: number;
  specificity_mean: number;
  f1_mean: number;
}

export interface EvalDataPayload {
  provenance: {
    active_heldout_model: string;
    heldout_model_sha256_short: string;
    mlp_model_sha256_short: string;
    heldout_threshold: number;
    mlp_threshold: number;
    total_clips: number;
    heldout_train_count: number;
    heldout_test_count: number;
    split_label: string;
    disclaimer: string;
  };
  heldout_split: {
    split_strategy: string;
    selected_model: string;
    calibrated_threshold: number;
    train_subjects_count: number;
    test_subjects_count: number;
    metrics: {
      accuracy: number;
      roc_auc: number;
      sensitivity: number;
      specificity: number;
      precision: number;
      f1_score: number;
      confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
    };
    clips: HeldoutClip[];
  };
  model_agreement_by_subject: Record<string, any>;
  cv_benchmarks: any[];
  physics_benchmarks: any[];
  learning_curves: Record<string, LearningCurvePt[]>;
}

function computeRocAuc(yTrue: number[], scores: number[]): number {
  const pos = scores.filter((_, i) => yTrue[i] === 1);
  const neg = scores.filter((_, i) => yTrue[i] === 0);
  if (!pos.length || !neg.length) return 0.5;
  let wins = 0;
  for (const p of pos) {
    for (const n of neg) {
      if (p > n) wins += 1;
      else if (p === n) wins += 0.5;
    }
  }
  return wins / (pos.length * neg.length);
}

function seededBootstrapAucCI(
  clips: HeldoutClip[],
  nBoot: number = 500,
  seed: number = 42
): [number, number] {
  if (clips.length < 4) return [0, 0];
  let s = seed >>> 0;
  const rand = () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 4294967296;
  };
  const aucs: number[] = [];
  const n = clips.length;
  for (let b = 0; b < nBoot; b++) {
    const yt: number[] = [];
    const sc: number[] = [];
    for (let i = 0; i < n; i++) {
      const idx = Math.floor(rand() * n);
      yt.push(clips[idx].binary_label);
      sc.push(clips[idx].predicted_probability);
    }
    aucs.push(computeRocAuc(yt, sc));
  }
  aucs.sort((a, b) => a - b);
  return [
    aucs[Math.floor(0.025 * aucs.length)] ?? 0,
    aucs[Math.floor(0.975 * aucs.length)] ?? 0,
  ];
}

interface OperatingPointLabProps {
  evalData: EvalDataPayload | null;
}

const PROPORTION_STEPS = [10, 25, 50, 100] as const;

export const OperatingPointLab: React.FC<OperatingPointLabProps> = ({
  evalData,
}) => {
  const savedThreshold = evalData?.heldout_split.calibrated_threshold ?? 0.4188;
  const [sliderThr, setSliderThr] = useState<number>(savedThreshold);
  const [reproducing, setReproducing] = useState(false);
  const [reproResult, setReproResult] = useState<any | null>(null);
  const [reproError, setReproError] = useState<string | null>(null);
  const [scarcityIdx, setScarcityIdx] = useState<number>(3);

  const clips = evalData?.heldout_split.clips ?? [];

  const liveMetrics = useMemo(() => {
    let tp = 0,
      tn = 0,
      fp = 0,
      fn = 0;
    for (const c of clips) {
      const pred = c.predicted_probability >= sliderThr ? 1 : 0;
      if (c.binary_label === 1 && pred === 1) tp++;
      else if (c.binary_label === 0 && pred === 0) tn++;
      else if (c.binary_label === 0 && pred === 1) fp++;
      else fn++;
    }
    const n = clips.length || 1;
    const acc = (tp + tn) / n;
    const sens = tp + fn > 0 ? tp / (tp + fn) : 0;
    const spec = tn + fp > 0 ? tn / (tn + fp) : 0;
    const prec = tp + fp > 0 ? tp / (tp + fp) : 0;
    const f1 = prec + sens > 0 ? (2 * prec * sens) / (prec + sens) : 0;
    return { tp, tn, fp, fn, acc, sens, spec, prec, f1 };
  }, [clips, sliderThr]);

  const aucCI = useMemo(() => seededBootstrapAucCI(clips, 500, 42), [clips]);

  const runReproduce = async () => {
    setReproducing(true);
    setReproError(null);
    try {
      const res = await fetch("/api/eval/heldout", { method: "POST" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const d = await res.json();
      setReproResult(d);
    } catch (e) {
      setReproError(e instanceof Error ? e.message : "Reproduction failed");
    } finally {
      setReproducing(false);
    }
  };

  if (!evalData) {
    return (
      <div className="glass-panel rounded-3xl p-10 text-center font-mono text-sm text-emerald-200/70">
        Loading evaluation logs from backend...
      </div>
    );
  }

  const cvFiveFold = evalData.cv_benchmarks.filter(
    (r) => r.evaluation === "5-fold_subject_wise_cv"
  );
  const activePercent = PROPORTION_STEPS[scarcityIdx];

  return (
    <div className="space-y-6">
      {/* Reproduce Evaluation Card */}
      <div className="glass-panel rounded-3xl p-6 border border-[#00FF9D]/30 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <div className="text-[11px] font-mono uppercase tracking-[0.18em] text-[#00FF9D]">
              HELD-OUT SPLIT // {evalData.provenance.split_label}
            </div>
            <h2 className="font-display text-2xl font-extrabold text-white mt-1">
              Operating-Point Lab &amp; Reproducibility Verification
            </h2>
            <p className="text-xs font-mono text-slate-400 mt-1">
              Active model: {evalData.heldout_split.selected_model} &bull; Saved
              threshold τ = {savedThreshold.toFixed(4)} &bull; 95% Bootstrap AUC
              CI: [{aucCI[0].toFixed(3)}, {aucCI[1].toFixed(3)}]
            </p>
          </div>
          <div className="flex items-center gap-3">
            <button
              onClick={runReproduce}
              disabled={reproducing}
              className="inline-flex items-center gap-2 px-5 py-3 rounded-2xl bg-[#00FF9D]/20 border border-[#00FF9D]/60 text-[#00FF9D] font-mono text-xs font-semibold uppercase tracking-wider hover:bg-[#00FF9D]/30 disabled:opacity-50 transition"
            >
              {reproducing ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <Play className="w-4 h-4" />
              )}
              {reproducing ? "Re-running Model..." : "Reproduce Evaluation"}
            </button>
          </div>
        </div>

        {reproError && (
          <div className="rounded-xl p-3 bg-[#FF3366]/10 border border-[#FF3366]/40 text-rose-200 text-xs font-mono">
            {reproError}
          </div>
        )}

        {reproResult && (
          <div className="rounded-2xl bg-[#04120C] border border-emerald-500/30 p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-mono">
                {reproResult.matches_logged ? (
                  <CheckCircle2 className="w-4 h-4 text-[#00FF9D]" />
                ) : (
                  <XCircle className="w-4 h-4 text-[#FF3366]" />
                )}
                <span className="text-white font-semibold">
                  {reproResult.matches_logged
                    ? "VERIFIED: Recomputed metrics match logged split_70_30_results.json"
                    : "MISMATCH detected against logged metrics"}
                </span>
              </div>
              <span className="text-[11px] font-mono text-slate-400">
                SHA-256: {reproResult.model_sha256_short} &bull; n=
                {reproResult.n_test_clips} clips
              </span>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 text-xs font-mono">
              {Object.entries(reproResult.logged_comparison || {}).map(
                ([k, v]: [string, any]) => (
                  <div
                    key={k}
                    className="rounded-xl bg-[#030A07] border border-emerald-500/20 p-2.5"
                  >
                    <div className="text-[10px] uppercase text-slate-400">
                      {k}
                    </div>
                    <div className="text-white font-bold mt-0.5">
                      {Number(v.recomputed).toFixed(4)}
                    </div>
                    <div className="text-[10px] text-[#00FF9D]">
                      logged: {Number(v.logged).toFixed(4)}
                    </div>
                  </div>
                )
              )}
            </div>
          </div>
        )}
      </div>

      {/* Threshold Slider + Dot Strip + Live Confusion Matrix */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <div className="xl:col-span-7 glass-panel rounded-3xl p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-xs font-mono uppercase tracking-[0.18em] text-[#00FF9D] flex items-center gap-2">
                <SlidersHorizontal className="w-4 h-4" />
                Operating-Point Threshold Explorer (52 Held-Out Clips)
              </h3>
              <p className="text-[11px] font-mono text-amber-300/90 mt-0.5">
                Exploration only — deployed threshold is fixed at τ ={" "}
                {savedThreshold.toFixed(4)}
              </p>
            </div>
            <button
              onClick={() => setSliderThr(savedThreshold)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white/5 border border-emerald-500/25 text-[11px] font-mono text-emerald-200 hover:bg-emerald-500/15"
            >
              <RefreshCw className="w-3 h-3" />
              Reset to Saved ({savedThreshold.toFixed(4)})
            </button>
          </div>

          <div className="rounded-2xl bg-[#030A07] border border-emerald-500/20 p-4 space-y-3">
            <div className="flex items-center justify-between font-mono text-xs">
              <span className="text-slate-400">Threshold τ</span>
              <span className="text-[#00FF9D] font-bold text-base">
                {sliderThr.toFixed(3)}
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.005}
              value={sliderThr}
              onChange={(e) => setSliderThr(Number(e.target.value))}
              className="w-full accent-[#00FF9D] cursor-pointer"
            />
          </div>

          {/* Per-Clip Score Dot Strip */}
          <div className="rounded-2xl bg-[#030A07] border border-emerald-500/20 p-4 space-y-2">
            <div className="flex items-center justify-between text-[11px] font-mono text-slate-400">
              <span>Per-Clip Score Distribution (Colored by TRUE Label)</span>
              <div className="flex items-center gap-3">
                <span className="inline-flex items-center gap-1 text-rose-300">
                  <span className="w-2.5 h-2.5 rounded-full bg-[#FF3366]" />
                  Pneumonia (25)
                </span>
                <span className="inline-flex items-center gap-1 text-emerald-300">
                  <span className="w-2.5 h-2.5 rounded-full bg-[#00FF9D]" />
                  Non-Pneumonia (27)
                </span>
              </div>
            </div>
            <div className="relative h-24 rounded-xl bg-[#05110B] border border-emerald-500/15 overflow-hidden">
              <div
                className="absolute top-0 bottom-0 w-0.5 bg-amber-300 z-10"
                style={{ left: `${sliderThr * 100}%` }}
              />
              {clips.map((c, idx) => {
                const isP = c.binary_label === 1;
                const yPct = isP
                  ? 22 + ((idx * 17) % 24)
                  : 58 + ((idx * 19) % 24);
                return (
                  <div
                    key={c.subject_id}
                    title={`${c.subject_id} (${c.true_label}): score=${c.predicted_probability.toFixed(
                      3
                    )}`}
                    className={`absolute w-2.5 h-2.5 rounded-full -translate-x-1/2 -translate-y-1/2 border border-black/40 ${
                      isP ? "bg-[#FF3366]" : "bg-[#00FF9D]"
                    }`}
                    style={{
                      left: `${Math.min(98, Math.max(2, c.predicted_probability * 100))}%`,
                      top: `${yPct}%`,
                    }}
                  />
                );
              })}
            </div>
            <div className="flex justify-between text-[10px] font-mono text-slate-500">
              <span>0.00 (Score below threshold)</span>
              <span>0.50</span>
              <span>1.00 (Score above threshold)</span>
            </div>
          </div>
        </div>

        {/* Live Confusion Matrix & Metrics */}
        <div className="xl:col-span-5 glass-panel rounded-3xl p-5 space-y-4">
          <h3 className="text-xs font-mono uppercase tracking-[0.18em] text-[#00FF9D]">
            Live Confusion Matrix (52 Held-Out Clips)
          </h3>
          <div className="grid grid-cols-2 gap-3 text-center font-mono">
            <div className="rounded-2xl bg-[#00FF9D]/10 border border-[#00FF9D]/35 p-4">
              <div className="text-[10px] text-emerald-200/80 uppercase">
                True Positive (TP)
              </div>
              <div className="text-2xl font-bold text-[#00FF9D] mt-1">
                {liveMetrics.tp}
              </div>
            </div>
            <div className="rounded-2xl bg-[#FFB020]/10 border border-[#FFB020]/35 p-4">
              <div className="text-[10px] text-amber-200/80 uppercase">
                False Positive (FP)
              </div>
              <div className="text-2xl font-bold text-[#FFB020] mt-1">
                {liveMetrics.fp}
              </div>
            </div>
            <div className="rounded-2xl bg-[#FF3366]/10 border border-[#FF3366]/35 p-4">
              <div className="text-[10px] text-rose-200/80 uppercase">
                False Negative (FN)
              </div>
              <div className="text-2xl font-bold text-[#FF3366] mt-1">
                {liveMetrics.fn}
              </div>
            </div>
            <div className="rounded-2xl bg-emerald-500/10 border border-emerald-500/30 p-4">
              <div className="text-[10px] text-emerald-200/80 uppercase">
                True Negative (TN)
              </div>
              <div className="text-2xl font-bold text-white mt-1">
                {liveMetrics.tn}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 font-mono text-xs">
            {[
              ["Accuracy", `${(liveMetrics.acc * 100).toFixed(1)}%`],
              ["Sensitivity", `${(liveMetrics.sens * 100).toFixed(1)}%`],
              ["Specificity", `${(liveMetrics.spec * 100).toFixed(1)}%`],
              ["F1 Score", liveMetrics.f1.toFixed(3)],
            ].map(([lbl, val]) => (
              <div
                key={lbl}
                className="rounded-xl bg-[#030A07] border border-emerald-500/20 p-3"
              >
                <div className="text-[10px] text-slate-400 uppercase">{lbl}</div>
                <div className="text-sm font-bold text-white mt-0.5">{val}</div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Limited-Data & Feature Comparison (5-Fold Subject-Wise CV Only) */}
      <div className="glass-panel rounded-3xl p-5 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <div className="text-[11px] font-mono uppercase tracking-[0.18em] text-[#00FF9D] flex items-center gap-2">
              <Activity className="w-3.5 h-3.5" />
              5-FOLD SUBJECT-WISE CV BENCHMARK (173 SUBJECTS — SEPARATE FROM
              52-CLIP HELD-OUT SPLIT)
            </div>
            <h3 className="font-display text-lg font-bold text-white mt-0.5">
              Limited-Data Learning Curves (10%–100%, 10 Seeds) &amp; Feature
              Comparison
            </h3>
          </div>
          <div className="flex items-center gap-2 bg-[#030A07] p-1.5 rounded-xl border border-emerald-500/20 font-mono text-xs">
            {PROPORTION_STEPS.map((p, idx) => (
              <button
                key={p}
                onClick={() => setScarcityIdx(idx)}
                className={`px-3 py-1 rounded-lg transition ${
                  idx === scarcityIdx
                    ? "bg-[#00FF9D]/20 text-[#00FF9D] border border-[#00FF9D]/45"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {p}% Data
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          {Object.entries(evalData.learning_curves).map(([regime, pts]) => {
            const pt = pts[scarcityIdx];
            if (!pt) return null;
            return (
              <div
                key={regime}
                className="rounded-2xl bg-[#030A07] border border-emerald-500/20 p-4 font-mono"
              >
                <div className="text-xs font-semibold text-[#00FF9D]">
                  {regime.replace(/_/g, " ")}
                </div>
                <div className="text-[11px] text-slate-400 mt-0.5">
                  {activePercent}% Subjects &bull; {pt.n_runs} runs
                </div>
                <div className="mt-3 flex items-baseline gap-2">
                  <span className="text-2xl font-bold text-white">
                    {pt.roc_auc_mean.toFixed(3)}
                  </span>
                  <span className="text-xs text-slate-400">
                    &plusmn; {pt.roc_auc_std.toFixed(3)} ROC-AUC
                  </span>
                </div>
                <div className="mt-2 text-[11px] text-slate-300">
                  Sens {(pt.sensitivity_mean * 100).toFixed(1)}% &bull; Spec{" "}
                  {(pt.specificity_mean * 100).toFixed(1)}%
                </div>
              </div>
            );
          })}
        </div>

        {/* 108-D vs 128-D VGGish vs 236-D Combined Table */}
        <div className="overflow-x-auto rounded-2xl border border-emerald-500/20">
          <table className="w-full text-left font-mono text-xs">
            <thead className="bg-[#030A07] text-slate-400 uppercase text-[10px]">
              <tr>
                <th className="px-4 py-2.5">Feature Set</th>
                <th className="px-4 py-2.5">Classifier</th>
                <th className="px-4 py-2.5">Eval Split</th>
                <th className="px-4 py-2.5">ROC-AUC</th>
                <th className="px-4 py-2.5">Accuracy</th>
                <th className="px-4 py-2.5">Sensitivity</th>
                <th className="px-4 py-2.5">Specificity</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-emerald-500/10">
              {cvFiveFold.map((row, i) => (
                <tr key={i} className="hover:bg-emerald-500/5">
                  <td className="px-4 py-2 text-[#00FF9D]">
                    {row.feature_configuration === "handcrafted"
                      ? "Handcrafted (108-D)"
                      : row.feature_configuration === "vggish"
                      ? "Frozen VGGish (128-D)"
                      : "Combined (236-D)"}
                  </td>
                  <td className="px-4 py-2 text-white">{row.classifier}</td>
                  <td className="px-4 py-2 text-slate-400">{row.evaluation}</td>
                  <td className="px-4 py-2 text-white font-semibold">
                    {Number(row.roc_auc).toFixed(4)}
                  </td>
                  <td className="px-4 py-2 text-slate-200">
                    {(Number(row.accuracy) * 100).toFixed(1)}%
                  </td>
                  <td className="px-4 py-2 text-amber-300">
                    {(Number(row.sensitivity) * 100).toFixed(1)}%
                  </td>
                  <td className="px-4 py-2 text-emerald-300">
                    {(Number(row.specificity) * 100).toFixed(1)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
