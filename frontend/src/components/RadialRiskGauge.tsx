import React from "react";
import { motion } from "framer-motion";
import { AlertTriangle, CheckCircle2, ShieldAlert } from "lucide-react";
import type { AnalysisResult } from "../types/telemetry";

interface RadialRiskGaugeProps {
  prediction: AnalysisResult["prediction"];
}

export const RadialRiskGauge: React.FC<RadialRiskGaugeProps> = ({
  prediction,
}) => {
  const {
    pneumonia_probability,
    threshold,
    predicted_class,
    confidence_level,
    domain_bypassed,
    model_consensus,
    ground_truth,
  } = prediction;

  const isBypassed = Boolean(domain_bypassed);
  const isRisk = !isBypassed && pneumonia_probability >= threshold;
  const pct = Math.max(0, Math.min(100, pneumonia_probability * 100));
  const thresholdPct = Math.max(0, Math.min(100, threshold * 100));

  const size = 230;
  const cx = size / 2;
  const cy = size / 2;
  const radius = 86;
  const startAngle = 145;
  const totalSweep = 250;

  const polarToCartesian = (angleDeg: number, r: number) => {
    const rad = ((angleDeg - 90) * Math.PI) / 180;
    return {
      x: cx + r * Math.cos(rad),
      y: cy + r * Math.sin(rad),
    };
  };

  const describeArc = (startA: number, endA: number, r: number) => {
    const start = polarToCartesian(endA, r);
    const end = polarToCartesian(startA, r);
    const largeArc = endA - startA <= 180 ? "0" : "1";
    return `M ${start.x} ${start.y} A ${r} ${r} 0 ${largeArc} 0 ${end.x} ${end.y}`;
  };

  const endAngle = startAngle + (pct / 100) * totalSweep;
  const thresholdAngle = startAngle + (thresholdPct / 100) * totalSweep;
  const threshInner = polarToCartesian(thresholdAngle, radius - 12);
  const threshOuter = polarToCartesian(thresholdAngle, radius + 12);

  const trackPath = describeArc(startAngle, startAngle + totalSweep, radius);
  const activeColor = isBypassed ? "#FFB020" : isRisk ? "#FF3366" : "#00FF9D";
  const glowColor = isBypassed
    ? "rgba(255, 176, 32, 0.45)"
    : isRisk
    ? "rgba(255, 51, 102, 0.55)"
    : "rgba(0, 255, 157, 0.5)";

  const circumference = 2 * Math.PI * radius;
  const arcLength = (totalSweep / 360) * circumference;
  const fillLength = (pct / 100) * arcLength;

  return (
    <div
      className={`rounded-2xl p-5 transition-all duration-300 ${
        isBypassed
          ? "glass-panel-amber"
          : isRisk
          ? "glass-panel-crimson"
          : "glass-panel-emerald"
      }`}
    >
      <div className="flex items-center justify-between mb-2">
        <span className="text-[11px] font-mono uppercase tracking-[0.2em] text-slate-400">
          MLP Risk Telemetry
        </span>
        <span
          className={`px-2.5 py-0.5 rounded-full text-[11px] font-mono font-semibold border ${
            confidence_level === "High"
              ? "border-[#00FF9D]/45 bg-[#00FF9D]/10 text-[#00FF9D]"
              : confidence_level === "Moderate"
              ? "border-amber-400/45 bg-amber-400/10 text-amber-300"
              : "border-slate-400/40 bg-slate-400/10 text-slate-300"
          }`}
        >
          {confidence_level} Margin
        </span>
      </div>

      <div className="relative flex flex-col items-center justify-center">
        <svg width={size} height={size - 24} viewBox={`0 0 ${size} ${size - 18}`}>
          <defs>
            <filter id="gaugeGlow" x="-30%" y="-30%" width="160%" height="160%">
              <feDropShadow
                dx="0"
                dy="0"
                stdDeviation="5"
                floodColor={glowColor}
              />
            </filter>
          </defs>

          <path
            d={trackPath}
            fill="none"
            stroke="rgba(16, 185, 129, 0.14)"
            strokeWidth="14"
            strokeLinecap="round"
          />

          {[0, 25, 50, 75, 100].map((tick) => {
            const ang = startAngle + (tick / 100) * totalSweep;
            const p1 = polarToCartesian(ang, radius - 18);
            const p2 = polarToCartesian(ang, radius - 12);
            return (
              <line
                key={tick}
                x1={p1.x}
                y1={p1.y}
                x2={p2.x}
                y2={p2.y}
                stroke="rgba(167, 243, 208, 0.35)"
                strokeWidth="1.5"
              />
            );
          })}

          <motion.path
            d={trackPath}
            fill="none"
            stroke={activeColor}
            strokeWidth="14"
            strokeLinecap="round"
            filter="url(#gaugeGlow)"
            strokeDasharray={`${arcLength} ${circumference}`}
            initial={{ strokeDashoffset: arcLength }}
            animate={{ strokeDashoffset: arcLength - fillLength }}
            transition={{ duration: 0.85, ease: "easeOut" }}
          />

          <line
            x1={threshInner.x}
            y1={threshInner.y}
            x2={threshOuter.x}
            y2={threshOuter.y}
            stroke="#00FF9D"
            strokeWidth="3"
            strokeLinecap="round"
          />
          {(() => {
            const dot = polarToCartesian(endAngle, radius);
            return (
              <motion.circle
                cx={dot.x}
                cy={dot.y}
                r="5"
                fill="#FFFFFF"
                stroke={activeColor}
                strokeWidth="3"
                initial={{ opacity: 0, scale: 0 }}
                animate={{ opacity: 1, scale: 1 }}
                transition={{ delay: 0.4 }}
              />
            );
          })()}

          <text
            x={cx}
            y={cy - 4}
            textAnchor="middle"
            className="fill-white font-mono font-bold"
            style={{ fontSize: "34px" }}
          >
            {pct.toFixed(1)}%
          </text>
          <text
            x={cx}
            y={cy + 20}
            textAnchor="middle"
            className="fill-slate-400 font-mono"
            style={{ fontSize: "11px" }}
          >
            P(PNEUMONIA) = {pneumonia_probability.toFixed(4)}
          </text>
          <text
            x={cx}
            y={cy + 42}
            textAnchor="middle"
            className="fill-[#00FF9D] font-mono"
            style={{ fontSize: "10px" }}
          >
            THRESH = {threshold.toFixed(4)}
          </text>
        </svg>
      </div>

      <div
        className={`mt-1 rounded-xl px-4 py-3 border flex items-center gap-3 ${
          isBypassed
            ? "bg-amber-500/10 border-amber-400/40 text-amber-200"
            : isRisk
            ? "bg-[#FF3366]/10 border-[#FF3366]/40 text-rose-200"
            : "bg-[#00FF9D]/10 border-[#00FF9D]/40 text-emerald-200"
        }`}
      >
        {isBypassed ? (
          <AlertTriangle className="w-5 h-5 text-[#FFB020] shrink-0" />
        ) : isRisk ? (
          <ShieldAlert className="w-5 h-5 text-[#FF3366] shrink-0" />
        ) : (
          <CheckCircle2 className="w-5 h-5 text-[#00FF9D] shrink-0" />
        )}
        <div className="min-w-0">
          <div className="text-sm font-semibold tracking-wide truncate">
            {isBypassed
              ? predicted_class
              : isRisk
              ? `Score above research threshold (${threshold.toFixed(4)})`
              : `Score below research threshold (${threshold.toFixed(4)})`}
          </div>
          <div className="text-[11px] font-mono text-slate-400">
            {isBypassed
              ? "Adult acoustic profile — pediatric threshold bypassed"
              : isRisk
              ? `Score ≥ ${threshold.toFixed(4)} Youden-J boundary`
              : `Score < ${threshold.toFixed(4)} Youden-J boundary`}
          </div>
        </div>
      </div>

      {prediction.ensemble_votes && (
        <div className="mt-3 pt-3 border-t border-white/10 space-y-2">
          <div className="flex items-center justify-between text-[10px] font-mono">
            <span className="text-slate-400 uppercase">
              {prediction.active_model ? `Model: ${prediction.active_model}` : "Ensemble Votes"}
            </span>
            {model_consensus?.ensemble_active && (
              <span className="text-[#00FF9D] font-semibold">
                {model_consensus.agreement_count}/{model_consensus.total_models} Agree
              </span>
            )}
          </div>
          <div className="grid grid-cols-4 gap-1.5 text-[10px] font-mono">
            {[
              ["LogReg", prediction.ensemble_votes.logistic],
              ["SVM", prediction.ensemble_votes.svm],
              ["RF", prediction.ensemble_votes.rf],
              ["MLP", prediction.ensemble_votes.mlp],
            ].map(([name, val]) => (
              <div
                key={String(name)}
                className="px-2 py-1 rounded-lg bg-black/35 border border-white/10 text-center"
              >
                <div className="text-slate-400">{name}</div>
                <div className="text-white font-semibold">
                  {typeof val === "number" ? `${(val * 100).toFixed(0)}%` : "--"}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {!prediction.ensemble_votes && model_consensus?.ensemble_active && (
        <div className="mt-3 pt-3 border-t border-white/10 space-y-2">
          <div className="flex items-center justify-between text-[10px] font-mono">
            <span className="text-slate-400 uppercase">4-Model Consensus</span>
            <span className="text-[#00FF9D] font-semibold">
              {model_consensus.agreement_count}/{model_consensus.total_models} Agree
            </span>
          </div>
          <div className="grid grid-cols-4 gap-1.5 text-[10px] font-mono">
            {[
              ["SVM", model_consensus.svc_prob],
              ["ET", model_consensus.et_prob],
              ["RF", model_consensus.rf_prob],
              ["MLP", model_consensus.mlp_prob],
            ].map(([name, val]) => (
              <div
                key={String(name)}
                className="px-2 py-1 rounded-lg bg-black/35 border border-white/10 text-center"
              >
                <div className="text-slate-400">{name}</div>
                <div className="text-white font-semibold">
                  {typeof val === "number" ? `${(val * 100).toFixed(0)}%` : "--"}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {ground_truth && (
        <div className="mt-3 pt-3 border-t border-white/10 flex items-center justify-between text-xs">
          <span className="text-slate-400 font-mono">
            Ground Truth ({ground_truth.subject_id}):{" "}
            <strong className="text-slate-200">{ground_truth.true_label}</strong>
          </span>
          <span
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full font-mono text-[11px] font-semibold border ${
              ground_truth.matches_ground_truth
                ? "bg-[#00FF9D]/15 border-[#00FF9D]/45 text-[#00FF9D]"
                : "bg-amber-500/15 border-amber-400/40 text-amber-300"
            }`}
          >
            {ground_truth.matches_ground_truth ? (
              <>
                <CheckCircle2 className="w-3.5 h-3.5" />
                GROUND TRUTH MATCH
              </>
            ) : (
              <>
                <AlertTriangle className="w-3.5 h-3.5" />
                MODEL MISMATCH
              </>
            )}
          </span>
        </div>
      )}
    </div>
  );
};
