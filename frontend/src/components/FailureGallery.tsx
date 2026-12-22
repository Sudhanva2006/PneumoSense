import React, { useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, Pause, Play, Volume2 } from "lucide-react";
import type { EvalDataPayload, HeldoutClip } from "./OperatingPointLab";

interface FailureGalleryProps {
  evalData: EvalDataPayload | null;
}

function miniWaveformBars(id: string): number[] {
  let seed = 0;
  for (let i = 0; i < id.length; i++) seed += id.charCodeAt(i) * (i + 7);
  return Array.from({ length: 18 }, (_, i) => {
    const v = Math.abs(Math.sin(seed * 0.4 + i * 0.85));
    return Math.max(15, Math.min(100, Math.round(v * 90 + 10)));
  });
}

export const FailureGallery: React.FC<FailureGalleryProps> = ({ evalData }) => {
  const [selectedIdx, setSelectedIdx] = useState<number>(0);
  const [playingId, setPlayingId] = useState<string | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  const threshold = evalData?.heldout_split.calibrated_threshold ?? 0.4188;

  const failures: (HeldoutClip & { errorMargin: number; errorType: "FN" | "FP" })[] =
    useMemo(() => {
      const clips = evalData?.heldout_split.clips ?? [];
      return clips
        .filter((c) => !c.correct)
        .map((c) => ({
          ...c,
          errorMargin: Math.abs(c.predicted_probability - threshold),
          errorType: (c.binary_label === 1 ? "FN" : "FP") as "FN" | "FP",
        }))
        .sort((a, b) => b.errorMargin - a.errorMargin);
    }, [evalData, threshold]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement
      ) {
        return;
      }
      if (!failures.length) return;
      if (e.key === "ArrowRight") {
        setSelectedIdx((i) => (i + 1) % failures.length);
      } else if (e.key === "ArrowLeft") {
        setSelectedIdx((i) => (i - 1 + failures.length) % failures.length);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [failures.length]);

  const togglePlay = (clip: HeldoutClip) => {
    const el = audioRef.current;
    if (!el) return;
    if (playingId === clip.subject_id && !el.paused) {
      el.pause();
      setPlayingId(null);
      return;
    }
    el.src = clip.audio_url;
    el.play().catch(() => {});
    setPlayingId(clip.subject_id);
  };

  if (!evalData) {
    return (
      <div className="glass-panel rounded-3xl p-10 text-center font-mono text-sm text-emerald-200/70">
        Loading misclassified clips from held-out split...
      </div>
    );
  }

  const fnCount = failures.filter((f) => f.errorType === "FN").length;
  const fpCount = failures.filter((f) => f.errorType === "FP").length;

  return (
    <div className="space-y-6">
      <audio
        ref={audioRef}
        onEnded={() => setPlayingId(null)}
        onPause={() => setPlayingId(null)}
      />

      <div className="glass-panel rounded-3xl p-6 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-[#FF3366]/10 border border-[#FF3366]/35 text-[11px] font-mono text-rose-200 mb-2">
            <AlertTriangle className="w-3.5 h-3.5" />
            FAILURE GALLERY // {evalData.provenance.split_label}
          </div>
          <h2 className="font-display text-2xl font-extrabold text-white">
            Misclassified Held-Out Clips ({failures.length} of{" "}
            {evalData.heldout_split.test_subjects_count})
          </h2>
          <p className="text-xs font-mono text-slate-400 mt-1">
            Sorted by |score − τ| error margin (τ = {threshold.toFixed(4)}). Use
            Left/Right arrow keys to step through clips.
          </p>
        </div>
        <div className="flex items-center gap-3 font-mono text-xs">
          <div className="px-3 py-2 rounded-2xl bg-[#FF3366]/10 border border-[#FF3366]/35 text-rose-200">
            <span className="font-bold text-[#FF3366]">{fnCount}</span> False
            Negatives
          </div>
          <div className="px-3 py-2 rounded-2xl bg-[#FFB020]/10 border border-[#FFB020]/35 text-amber-200">
            <span className="font-bold text-[#FFB020]">{fpCount}</span> False
            Positives
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
        {failures.map((clip, idx) => {
          const isSelected = idx === selectedIdx;
          const isPlaying = playingId === clip.subject_id;
          const bars = miniWaveformBars(clip.subject_id);
          return (
            <div
              key={clip.subject_id}
              onClick={() => setSelectedIdx(idx)}
              className={`glass-panel rounded-2xl p-4 cursor-pointer transition border ${
                isSelected
                  ? "border-[#00FF9D]/70 shadow-emeraldGlow"
                  : "border-emerald-500/20 hover:border-emerald-500/45"
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-sm font-bold text-white">
                      {clip.subject_id}
                    </span>
                    <span
                      className={`text-[10px] font-mono px-2 py-0.5 rounded-full border ${
                        clip.errorType === "FN"
                          ? "bg-[#FF3366]/15 border-[#FF3366]/45 text-rose-200"
                          : "bg-[#FFB020]/15 border-[#FFB020]/45 text-amber-200"
                      }`}
                    >
                      {clip.errorType === "FN"
                        ? "False Negative"
                        : "False Positive"}
                    </span>
                  </div>
                  <div className="text-[11px] font-mono text-slate-400 mt-1">
                    True: <span className="text-slate-200">{clip.true_label}</span>
                  </div>
                </div>
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    togglePlay(clip);
                  }}
                  className="w-9 h-9 rounded-xl bg-[#00FF9D]/15 border border-[#00FF9D]/40 flex items-center justify-center text-[#00FF9D] hover:bg-[#00FF9D]/25 transition"
                  title="Play cough audio"
                >
                  {isPlaying ? (
                    <Pause className="w-4 h-4" />
                  ) : (
                    <Play className="w-4 h-4" />
                  )}
                </button>
              </div>

              {/* Mini Waveform */}
              <div className="mt-3 h-10 rounded-xl bg-[#030A07] border border-emerald-500/15 px-2 flex items-center gap-1">
                <Volume2 className="w-3.5 h-3.5 text-slate-500 shrink-0 mr-1" />
                {bars.map((h, bIdx) => (
                  <div
                    key={bIdx}
                    className={`flex-1 rounded-sm ${
                      clip.errorType === "FN"
                        ? "bg-[#FF3366]/70"
                        : "bg-[#FFB020]/70"
                    }`}
                    style={{ height: `${h}%` }}
                  />
                ))}
              </div>

              <div className="mt-3 flex items-center justify-between text-[11px] font-mono">
                <span className="text-slate-300">
                  Score:{" "}
                  <strong className="text-white">
                    {clip.predicted_probability.toFixed(4)}
                  </strong>
                </span>
                <span className="text-slate-400">
                  τ = {threshold.toFixed(4)} &bull; |Δ| ={" "}
                  {clip.errorMargin.toFixed(3)}
                </span>
              </div>
              <div className="mt-1 text-[10px] font-mono text-slate-400">
                {clip.predicted_probability >= threshold
                  ? `Score above research threshold (${threshold.toFixed(4)})`
                  : `Score below research threshold (${threshold.toFixed(4)})`}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
