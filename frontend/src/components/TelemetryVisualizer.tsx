import React, { useEffect, useRef, useState } from "react";
import type { AnalysisResult } from "../types/telemetry";

interface TelemetryVisualizerProps {
  analysis: AnalysisResult;
  playheadRatio: number; // 0 to 1
  onSeekRatio?: (ratio: number) => void;
}

function bioEmeraldColor(norm: number): [number, number, number] {
  // norm in [0, 1] -> Obsidian Forest -> Deep Pine -> Bioluminescent Mint -> Coral/White Peak
  const t = Math.max(0, Math.min(1, norm));
  if (t < 0.28) {
    const k = t / 0.28;
    return [
      Math.round(3 + k * 5),
      Math.round(10 + k * 38),
      Math.round(7 + k * 25),
    ];
  }
  if (t < 0.65) {
    const k = (t - 0.28) / 0.37;
    return [
      Math.round(8 - k * 8),
      Math.round(48 + k * 172),
      Math.round(32 + k * 105),
    ];
  }
  if (t < 0.88) {
    const k = (t - 0.65) / 0.23;
    return [
      Math.round(k * 90),
      Math.round(220 + k * 35),
      Math.round(137 + k * 45),
    ];
  }
  const k = (t - 0.88) / 0.12;
  return [
    Math.round(90 + k * 165),
    Math.round(255 - k * 130),
    Math.round(182 - k * 70),
  ];
}

export const TelemetryVisualizer: React.FC<TelemetryVisualizerProps> = ({
  analysis,
  playheadRatio,
  onSeekRatio,
}) => {
  const [waveMode, setWaveMode] = useState<"overlay" | "denoised" | "raw">(
    "overlay"
  );
  const [showTkeoPhases, setShowTkeoPhases] = useState<boolean>(true);
  const [hoverInfo, setHoverInfo] = useState<{
    freqHz: number;
    db: number;
    timeSec: number;
  } | null>(null);

  const specCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const {
    raw_waveform,
    denoised_waveform,
    segment_bounds,
    cough_phases,
    spectrogram_matrix,
    spectrogram_meta,
    duration_sec,
  } = analysis;

  const steStartRatio =
    duration_sec > 0 ? segment_bounds.start_sec / duration_sec : 0;
  const steEndRatio =
    duration_sec > 0 ? segment_bounds.end_sec / duration_sec : 0;

  useEffect(() => {
    const canvas = specCanvasRef.current;
    if (!canvas || !spectrogram_matrix.length) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const rows = spectrogram_matrix.length;
    const cols = spectrogram_matrix[0].length;
    const offscreen = document.createElement("canvas");
    offscreen.width = cols;
    offscreen.height = rows;
    const offCtx = offscreen.getContext("2d");
    if (!offCtx) return;

    const img = offCtx.createImageData(cols, rows);
    const minDb = spectrogram_meta.min_db;
    const maxDb = spectrogram_meta.max_db;
    const span = Math.max(1e-3, maxDb - minDb);

    for (let r = 0; r < rows; r++) {
      const srcRow = spectrogram_matrix[rows - 1 - r];
      for (let c = 0; c < cols; c++) {
        const norm = (srcRow[c] - minDb) / span;
        const [red, green, blue] = bioEmeraldColor(norm);
        const idx = (r * cols + c) * 4;
        img.data[idx] = red;
        img.data[idx + 1] = green;
        img.data[idx + 2] = blue;
        img.data[idx + 3] = 255;
      }
    }
    offCtx.putImageData(img, 0, 0);

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(offscreen, 0, 0, w, h);

    const y4000 =
      h *
      (1 -
        (4000 - spectrogram_meta.fmin_hz) /
          (spectrogram_meta.fmax_hz - spectrogram_meta.fmin_hz));
    ctx.strokeStyle = "rgba(0, 255, 157, 0.42)";
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, y4000);
    ctx.lineTo(w, y4000);
    ctx.stroke();
    ctx.setLineDash([]);

    // STE cough burst highlight box
    const xStart = steStartRatio * w;
    const xEnd = steEndRatio * w;
    if (xEnd > xStart) {
      ctx.strokeStyle = "rgba(255, 176, 32, 0.9)";
      ctx.lineWidth = 1.6;
      ctx.strokeRect(xStart, 2, xEnd - xStart, h - 4);
      ctx.fillStyle = "rgba(255, 176, 32, 0.08)";
      ctx.fillRect(xStart, 2, xEnd - xStart, h - 4);
    }

    // Glowing emerald playhead scrubber
    if (playheadRatio > 0 && playheadRatio <= 1) {
      const px = playheadRatio * w;
      ctx.strokeStyle = "#00FF9D";
      ctx.lineWidth = 2.5;
      ctx.shadowColor = "#00FF9D";
      ctx.shadowBlur = 12;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, h);
      ctx.stroke();
      ctx.shadowBlur = 0;
    }
  }, [
    spectrogram_matrix,
    spectrogram_meta,
    steStartRatio,
    steEndRatio,
    playheadRatio,
  ]);

  const buildPolyline = (points: number[], width: number, height: number) => {
    const mid = height / 2;
    const amp = height * 0.44;
    return points
      .map((v, i) => {
        const x = (i / Math.max(1, points.length - 1)) * width;
        const y = mid - v * amp;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  };

  const handleSvgClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!onSeekRatio) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    onSeekRatio(ratio);
  };

  const handleSpecClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!onSeekRatio) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    onSeekRatio(ratio);
  };

  const handleSpecMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!spectrogram_matrix.length) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const rx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const ry = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    const col = Math.min(
      spectrogram_matrix[0].length - 1,
      Math.floor(rx * spectrogram_matrix[0].length)
    );
    const row = Math.min(
      spectrogram_matrix.length - 1,
      Math.floor((1 - ry) * spectrogram_matrix.length)
    );
    const freqHz =
      spectrogram_meta.fmin_hz +
      (1 - ry) * (spectrogram_meta.fmax_hz - spectrogram_meta.fmin_hz);
    setHoverInfo({
      freqHz: Math.round(freqHz),
      db: spectrogram_matrix[row][col],
      timeSec: Number((rx * duration_sec).toFixed(2)),
    });
  };

  const svgW = 800;
  const svgH = 148;

  return (
    <div className="space-y-4">
      {/* Waveform Panel */}
      <div className="glass-panel rounded-2xl p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div>
            <h3 className="text-xs font-mono uppercase tracking-[0.18em] text-[#00FF9D]">
              Raw vs. Denoised Acoustic Waveform (16 kHz / 100–4000 Hz)
            </h3>
            <p className="text-[11px] text-slate-400 mt-0.5">
              STE Cough Burst Window:{" "}
              <span className="font-mono text-amber-300">
                {segment_bounds.start_sec.toFixed(2)}s –{" "}
                {segment_bounds.end_sec.toFixed(2)}s ({segment_bounds.duration_ms}{" "}
                ms)
              </span>{" "}
              · {segment_bounds.segment_count} burst(s)
            </p>
          </div>
          <div className="flex items-center gap-1.5 flex-wrap">
            {cough_phases && (
              <button
                onClick={() => setShowTkeoPhases((v) => !v)}
                className={`px-2.5 py-1 rounded-lg border text-[10px] font-mono uppercase transition ${
                  showTkeoPhases
                    ? "bg-[#00FF9D]/15 border-[#00FF9D]/45 text-[#00FF9D]"
                    : "bg-[#030A07] border-emerald-500/20 text-slate-400 hover:text-emerald-200"
                }`}
              >
                TKEO 3-Phase
              </button>
            )}
            <div className="flex items-center gap-1 bg-[#030A07] p-1 rounded-lg border border-emerald-400/20 text-[11px] font-mono">
              {(["overlay", "denoised", "raw"] as const).map((mode) => (
                <button
                  key={mode}
                  onClick={() => setWaveMode(mode)}
                  className={`px-2.5 py-1 rounded-md uppercase transition ${
                    waveMode === mode
                      ? "bg-[#00FF9D]/20 text-[#00FF9D] border border-[#00FF9D]/45"
                      : "text-slate-400 hover:text-emerald-200"
                  }`}
                >
                  {mode}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="relative rounded-xl bg-[#030906] border border-emerald-500/15 overflow-hidden">
          <svg
            viewBox={`0 0 ${svgW} ${svgH}`}
            className="w-full h-36 cursor-pointer select-none"
            preserveAspectRatio="none"
            onClick={handleSvgClick}
          >
            <line
              x1={0}
              y1={svgH / 2}
              x2={svgW}
              y2={svgH / 2}
              stroke="rgba(16, 185, 129, 0.16)"
              strokeDasharray="3 3"
            />

            {/* 3-Phase TKEO Cough Mechanics Highlight Bands */}
            {showTkeoPhases && cough_phases ? (
              <>
                <rect
                  x={cough_phases.bounds.explosive.start_ratio * svgW}
                  y={0}
                  width={Math.max(
                    4,
                    (cough_phases.bounds.explosive.end_ratio -
                      cough_phases.bounds.explosive.start_ratio) *
                      svgW
                  )}
                  height={svgH}
                  fill="rgba(255, 51, 102, 0.16)"
                />
                <rect
                  x={cough_phases.bounds.expiratory.start_ratio * svgW}
                  y={0}
                  width={Math.max(
                    4,
                    (cough_phases.bounds.expiratory.end_ratio -
                      cough_phases.bounds.expiratory.start_ratio) *
                      svgW
                  )}
                  height={svgH}
                  fill="rgba(255, 176, 32, 0.14)"
                />
                <rect
                  x={cough_phases.bounds.voiced_tail.start_ratio * svgW}
                  y={0}
                  width={Math.max(
                    4,
                    (cough_phases.bounds.voiced_tail.end_ratio -
                      cough_phases.bounds.voiced_tail.start_ratio) *
                      svgW
                  )}
                  height={svgH}
                  fill="rgba(0, 255, 157, 0.13)"
                />
                {cough_phases.tkeo_envelope?.length > 1 && (
                  <polyline
                    fill="none"
                    stroke="rgba(255, 176, 32, 0.65)"
                    strokeWidth="1.2"
                    strokeDasharray="3 2"
                    points={cough_phases.tkeo_envelope
                      .map((v, i) => {
                        const x =
                          (i / Math.max(1, cough_phases.tkeo_envelope.length - 1)) *
                          svgW;
                        const y = svgH - 6 - v * (svgH * 0.42);
                        return `${x.toFixed(1)},${y.toFixed(1)}`;
                      })
                      .join(" ")}
                  />
                )}
              </>
            ) : (
              <>
                <rect
                  x={steStartRatio * svgW}
                  y={0}
                  width={Math.max(4, (steEndRatio - steStartRatio) * svgW)}
                  height={svgH}
                  fill="rgba(255, 176, 32, 0.12)"
                />
                <line
                  x1={steStartRatio * svgW}
                  y1={0}
                  x2={steStartRatio * svgW}
                  y2={svgH}
                  stroke="rgba(255, 176, 32, 0.65)"
                  strokeDasharray="4 3"
                />
                <line
                  x1={steEndRatio * svgW}
                  y1={0}
                  x2={steEndRatio * svgW}
                  y2={svgH}
                  stroke="rgba(255, 176, 32, 0.65)"
                  strokeDasharray="4 3"
                />
              </>
            )}

            {/* Raw Waveform */}
            {(waveMode === "overlay" || waveMode === "raw") && (
              <polyline
                fill="none"
                stroke={
                  waveMode === "overlay"
                    ? "rgba(148, 163, 184, 0.42)"
                    : "#94A3B8"
                }
                strokeWidth={waveMode === "overlay" ? "1.3" : "1.8"}
                points={buildPolyline(raw_waveform, svgW, svgH)}
              />
            )}

            {/* Denoised Waveform */}
            {(waveMode === "overlay" || waveMode === "denoised") && (
              <polyline
                fill="none"
                stroke="#00FF9D"
                strokeWidth="2"
                points={buildPolyline(denoised_waveform, svgW, svgH)}
                style={{
                  filter: "drop-shadow(0 0 5px rgba(0, 255, 157, 0.55))",
                }}
              />
            )}

            {/* Synchronized Playhead */}
            {playheadRatio > 0 && playheadRatio <= 1 && (
              <line
                x1={playheadRatio * svgW}
                y1={0}
                x2={playheadRatio * svgW}
                y2={svgH}
                stroke="#00FF9D"
                strokeWidth="2.4"
                style={{
                  filter: "drop-shadow(0 0 8px rgba(0, 255, 157, 0.95))",
                }}
              />
            )}
          </svg>

          <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 text-[10px] font-mono text-slate-400 border-t border-emerald-500/10 bg-[#020705]">
            <div className="flex flex-wrap items-center gap-3">
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-0.5 bg-slate-400 inline-block" /> Raw
              </span>
              <span className="inline-flex items-center gap-1.5 text-[#00FF9D]">
                <span className="w-2.5 h-0.5 bg-[#00FF9D] inline-block" /> Denoised
              </span>
              {showTkeoPhases && cough_phases ? (
                <>
                  <span className="inline-flex items-center gap-1 text-rose-300">
                    <span className="w-2 h-2 bg-[#FF3366]/45 rounded-sm inline-block" />
                    P1 Explosive {cough_phases.explosive_ms}ms
                  </span>
                  <span className="inline-flex items-center gap-1 text-amber-300">
                    <span className="w-2 h-2 bg-[#FFB020]/45 rounded-sm inline-block" />
                    P2 Expiratory {cough_phases.expiratory_ms}ms
                  </span>
                  <span className="inline-flex items-center gap-1 text-emerald-300">
                    <span className="w-2 h-2 bg-[#00FF9D]/45 rounded-sm inline-block" />
                    P3 Tail {cough_phases.voiced_tail_ms}ms
                  </span>
                </>
              ) : (
                <span className="inline-flex items-center gap-1.5 text-amber-300">
                  <span className="w-2.5 h-2.5 bg-amber-400/30 border border-amber-400/70 inline-block" />
                  STE Burst
                </span>
              )}
            </div>
            <span>Duration: {duration_sec.toFixed(2)}s (Click to scrub)</span>
          </div>
        </div>
      </div>

      {/* Mel-Spectrogram Heatmap Panel */}
      <div className="glass-panel rounded-2xl p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
          <h3 className="text-xs font-mono uppercase tracking-[0.18em] text-[#00FF9D]">
            Mel-Spectrogram Heatmap ({spectrogram_meta.fmin_hz} Hz –{" "}
            {spectrogram_meta.fmax_hz} Hz)
          </h3>
          <div className="text-[11px] font-mono text-slate-300">
            {hoverInfo ? (
              <span>
                t={hoverInfo.timeSec}s · f={hoverInfo.freqHz} Hz ·{" "}
                <span className="text-[#00FF9D]">{hoverInfo.db} dB</span>
              </span>
            ) : (
              <span className="text-slate-500">
                Hover spectrogram to inspect frequency energy
              </span>
            )}
          </div>
        </div>

        <div className="relative rounded-xl overflow-hidden border border-emerald-500/20 bg-[#030906]">
          <canvas
            ref={specCanvasRef}
            width={768}
            height={176}
            onClick={handleSpecClick}
            onMouseMove={handleSpecMove}
            onMouseLeave={() => setHoverInfo(null)}
            className="w-full h-44 block cursor-crosshair"
          />
          <div className="absolute left-2 top-2 px-1.5 py-0.5 rounded bg-black/65 text-[10px] font-mono text-[#00FF9D] pointer-events-none">
            4.5 kHz
          </div>
          <div className="absolute left-2 bottom-2 px-1.5 py-0.5 rounded bg-black/65 text-[10px] font-mono text-emerald-200/80 pointer-events-none">
            50 Hz
          </div>
        </div>
      </div>
    </div>
  );
};
