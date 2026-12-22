import React, { useEffect, useState } from "react";
import { AlertCircle, BookOpen, Database, ShieldAlert } from "lucide-react";

interface DatasetStats {
  total_clips: number;
  class_counts: Record<string, number>;
  duration_summary: {
    min_sec: number;
    max_sec: number;
    mean_sec: number;
    median_sec: number;
  };
  duration_histogram: {
    label: string;
    min_sec: number;
    max_sec: number;
    count: number;
  }[];
  sample_rate_breakdown: Record<string, number>;
  format_breakdown: Record<string, number>;
  split_counts: {
    cv_5fold_subject_wise?: { total_subjects: number; folds: number };
    heldout_70_30?: {
      train_subjects: number;
      train_pneumonia: number;
      train_non_pneumonia: number;
      test_subjects: number;
      test_pneumonia: number;
      test_non_pneumonia: number;
    };
  };
  active_split_note: string;
}

export const DatasetCard: React.FC = () => {
  const [stats, setStats] = useState<DatasetStats | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/presentation/dataset-stats")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((d: DatasetStats) => setStats(d))
      .catch((e) => setErrorMsg(e.message));
  }, []);

  if (errorMsg) {
    return (
      <div className="rounded-xl p-4 bg-[#FF3366]/10 border border-[#FF3366]/40 text-rose-200 font-mono text-xs">
        Failed to load dataset stats: {errorMsg}
      </div>
    );
  }

  if (!stats) {
    return (
      <div className="glass-panel rounded-3xl p-10 text-center font-mono text-sm text-emerald-200/70">
        Inspecting processed/metadata.csv and audio headers...
      </div>
    );
  }

  const maxHist = Math.max(
    1,
    ...stats.duration_histogram.map((b) => b.count)
  );

  return (
    <div className="space-y-6">
      {/* Header & Top Metrics */}
      <div className="glass-panel rounded-3xl p-6 space-y-4">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-[#00FF9D]/10 border border-[#00FF9D]/35 text-[11px] font-mono text-[#00FF9D]">
          <Database className="w-3.5 h-3.5" />
          DATASET CARD // LIVE METADATA &amp; AUDIO HEADER INSPECTION
        </div>
        <h2 className="font-display text-2xl sm:text-3xl font-extrabold text-white">
          Pediatric Cough Corpus &amp; Provenance
        </h2>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono">
          <div className="rounded-2xl bg-[#030A07] border border-emerald-500/20 p-4">
            <div className="text-[10px] text-slate-400 uppercase">Total Clips</div>
            <div className="text-2xl font-bold text-white mt-1">
              {stats.total_clips}
            </div>
          </div>
          <div className="rounded-2xl bg-[#030A07] border border-[#FF3366]/30 p-4">
            <div className="text-[10px] text-rose-200/80 uppercase">
              Pneumonia Class
            </div>
            <div className="text-2xl font-bold text-[#FF3366] mt-1">
              {stats.class_counts.pneumonia ?? 0}
            </div>
          </div>
          <div className="rounded-2xl bg-[#030A07] border border-[#00FF9D]/30 p-4">
            <div className="text-[10px] text-emerald-200/80 uppercase">
              Non-Pneumonia Class
            </div>
            <div className="text-2xl font-bold text-[#00FF9D] mt-1">
              {stats.class_counts.non_pneumonia ?? 0}
            </div>
          </div>
          <div className="rounded-2xl bg-[#030A07] border border-emerald-500/20 p-4">
            <div className="text-[10px] text-slate-400 uppercase">
              Mean / Median Dur.
            </div>
            <div className="text-lg font-bold text-white mt-1">
              {stats.duration_summary.mean_sec}s /{" "}
              {stats.duration_summary.median_sec}s
            </div>
          </div>
        </div>
      </div>

      {/* Duration Histogram + Sample Rate / Format + Active Splits */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-6 glass-panel rounded-3xl p-5 space-y-3">
          <h3 className="text-xs font-mono uppercase tracking-[0.18em] text-[#00FF9D]">
            Decoded Audio Duration Histogram (Range:{" "}
            {stats.duration_summary.min_sec}s – {stats.duration_summary.max_sec}
            s)
          </h3>
          <div className="space-y-2.5 pt-1 font-mono text-xs">
            {stats.duration_histogram.map((bin) => (
              <div key={bin.label} className="space-y-1">
                <div className="flex justify-between text-slate-300">
                  <span>{bin.label}</span>
                  <span>{bin.count} clips</span>
                </div>
                <div className="h-3 rounded-full bg-[#030A07] border border-emerald-500/20 overflow-hidden">
                  <div
                    className="h-full bg-[#00FF9D]/70 rounded-full"
                    style={{ width: `${(bin.count / maxHist) * 100}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="lg:col-span-6 glass-panel rounded-3xl p-5 space-y-4 font-mono text-xs">
          <h3 className="text-xs uppercase tracking-[0.18em] text-[#00FF9D]">
            Sample-Rate, Format &amp; Split Summary
          </h3>
          <div className="grid grid-cols-2 gap-3">
            <div className="rounded-2xl bg-[#030A07] border border-emerald-500/20 p-3">
              <div className="text-[10px] text-slate-400 uppercase mb-1.5">
                Native Sample Rates
              </div>
              {Object.entries(stats.sample_rate_breakdown).map(([sr, cnt]) => (
                <div key={sr} className="flex justify-between text-slate-200">
                  <span>{sr}</span>
                  <span className="text-[#00FF9D]">{cnt}</span>
                </div>
              ))}
            </div>
            <div className="rounded-2xl bg-[#030A07] border border-emerald-500/20 p-3">
              <div className="text-[10px] text-slate-400 uppercase mb-1.5">
                Audio Formats
              </div>
              {Object.entries(stats.format_breakdown).map(([fmt, cnt]) => (
                <div key={fmt} className="flex justify-between text-slate-200">
                  <span>{fmt}</span>
                  <span className="text-[#00FF9D]">{cnt}</span>
                </div>
              ))}
            </div>
          </div>

          <div className="rounded-2xl bg-[#030A07] border border-emerald-500/20 p-3 space-y-1.5">
            <div className="text-[10px] text-slate-400 uppercase">
              Active Evaluation Splits on Disk
            </div>
            {stats.split_counts.heldout_70_30 && (
              <div className="text-slate-200">
                &bull; <strong className="text-[#00FF9D]">70/30 Held-Out</strong>:{" "}
                {stats.split_counts.heldout_70_30.train_subjects} train (
                {stats.split_counts.heldout_70_30.train_pneumonia}P /{" "}
                {stats.split_counts.heldout_70_30.train_non_pneumonia}NP) &rarr;{" "}
                {stats.split_counts.heldout_70_30.test_subjects} unseen test (
                {stats.split_counts.heldout_70_30.test_pneumonia}P /{" "}
                {stats.split_counts.heldout_70_30.test_non_pneumonia}NP)
              </div>
            )}
            {stats.split_counts.cv_5fold_subject_wise && (
              <div className="text-slate-300">
                &bull;{" "}
                <strong className="text-amber-300">
                  5-Fold StratifiedGroupKFold
                </strong>
                : {stats.split_counts.cv_5fold_subject_wise.total_subjects}{" "}
                subjects grouped by <code className="text-emerald-300">subject_id</code>
              </div>
            )}
            <p className="text-[11px] text-slate-400 pt-1">
              {stats.active_split_note}
            </p>
          </div>
        </div>
      </div>

      {/* Published Cohort Citation & Limitations */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="glass-panel rounded-3xl p-5 space-y-3">
          <h3 className="text-xs font-mono uppercase tracking-[0.18em] text-[#00FF9D] flex items-center gap-2">
            <BookOpen className="w-4 h-4" />
            Published Cohort Citation (Published Totals)
          </h3>
          <p className="text-xs text-slate-200 leading-relaxed">
            <strong>Liao et al., <em>PLoS ONE</em>, 2022</strong> — West China
            Second Hospital of Sichuan University,{" "}
            <strong>173 children aged 0–11 years</strong>. Published cohort
            totals (not inferred per clip from local filenames):
          </p>
          <ul className="text-xs font-mono text-slate-300 space-y-1 pl-4 list-disc">
            <li>
              <strong>82 Pneumonia</strong> (published breakdown: 55 pneumonia,
              23 bronchopneumonia, 4 lobar pneumonia)
            </li>
            <li>
              <strong>91 Non-Pneumonia</strong> (published breakdown: 80 acute
              bronchitis, 6 acute bronchiolitis, 5 acute asthmatic bronchitis)
            </li>
          </ul>
          <p className="text-xs text-slate-400 leading-relaxed pt-1">
            <strong>Literature Context:</strong> Evaluated against{" "}
            <strong>Sharan et al. (2024)</strong> for acoustic cough screening
            under pediatric data-scarcity constraints.
          </p>
        </div>

        <div className="glass-panel rounded-3xl p-5 border border-[#FFB020]/35 space-y-3">
          <h3 className="text-xs font-mono uppercase tracking-[0.18em] text-[#FFB020] flex items-center gap-2">
            <ShieldAlert className="w-4 h-4" />
            Limitations &amp; Provenance
          </h3>
          <ul className="text-xs text-slate-200 space-y-2">
            <li className="flex items-start gap-2">
              <AlertCircle className="w-4 h-4 text-[#FFB020] shrink-0 mt-0.5" />
              <span>
                The local MP3 download does not bundle original hospital consent
                PDFs or full per-patient clinical metadata sheets.
              </span>
            </li>
            <li className="flex items-start gap-2">
              <AlertCircle className="w-4 h-4 text-[#FFB020] shrink-0 mt-0.5" />
              <span>
                <strong>No healthy controls</strong> and{" "}
                <strong>no adult training clips</strong> are present in the
                173-clip dataset.
              </span>
            </li>
            <li className="flex items-start gap-2">
              <AlertCircle className="w-4 h-4 text-[#FFB020] shrink-0 mt-0.5" />
              <span>
                Not validated on an independent external hospital dataset.
                Academic research prototype — not a diagnostic tool.
              </span>
            </li>
          </ul>
        </div>
      </div>
    </div>
  );
};
