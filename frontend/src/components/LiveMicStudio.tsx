import React, { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  Cpu,
  FileAudio,
  FileText,
  Mic,
  MicOff,
  Pause,
  Play,
  Radio,
  RotateCcw,
  Sliders,
  Square,
  Upload,
  Volume2,
  VolumeX,
  Wand2,
  X,
} from "lucide-react";
import type {
  AnalysisResult,
  ClinicalVitalsInput,
  ModelChoice,
} from "../types/telemetry";
import { encodeFloat32ToWavBlob } from "../utils/audioWav";
import { playInferenceChime, playTelemetryTick } from "../utils/telemetryAudio";
import { BioClinicalTriageCard } from "./BioClinicalTriageCard";
import { RadialRiskGauge } from "./RadialRiskGauge";
import { TelemetryVisualizer } from "./TelemetryVisualizer";
import { TriageReportModal } from "./TriageReportModal";

function estimateLivePitchHz(buf: Float32Array, sampleRate: number): number {
  let rms = 0;
  for (let i = 0; i < buf.length; i++) rms += buf[i] * buf[i];
  rms = Math.sqrt(rms / buf.length);
  if (rms < 0.012) return 0;

  const minLag = Math.floor(sampleRate / 520);
  const maxLag = Math.min(buf.length - 1, Math.floor(sampleRate / 70));
  let bestLag = 0;
  let bestCorr = 0;
  for (let lag = minLag; lag <= maxLag; lag++) {
    let corr = 0;
    let norm = 0;
    for (let i = 0; i < buf.length - lag; i++) {
      corr += buf[i] * buf[i + lag];
      norm += buf[i] * buf[i];
    }
    const r = norm > 0 ? corr / norm : 0;
    if (r > bestCorr) {
      bestCorr = r;
      bestLag = lag;
    }
  }
  if (bestCorr < 0.32 || bestLag === 0) return 0;
  return Math.round(sampleRate / bestLag);
}

interface LiveMicStudioProps {
  soundMuted?: boolean;
  onAnalysis?: (analysis: AnalysisResult) => void;
}

const CAPTURE_MS = 3000;

export const LiveMicStudio: React.FC<LiveMicStudioProps> = ({
  soundMuted = false,
  onAnalysis,
}) => {
  const [micActive, setMicActive] = useState(false);
  const [filterMode, setFilterMode] = useState<"denoised" | "raw">("denoised");
  const [monitorAudio, setMonitorAudio] = useState(false);
  const [capturing, setCapturing] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [liveDb, setLiveDb] = useState<number>(-60);
  const [liveRmsNorm, setLiveRmsNorm] = useState<number>(0);
  const [peakHz, setPeakHz] = useState<number>(0);
  const [liveF0Hz, setLiveF0Hz] = useState<number>(0);
  const [captureProgress, setCaptureProgress] = useState<number>(0);
  const [micDeviceLabel, setMicDeviceLabel] = useState<string>("");
  const [micSampleRate, setMicSampleRate] = useState<number>(0);
  const [micTrackMuted, setMicTrackMuted] = useState<boolean>(false);

  const [analysis, setAnalysis] = useState<AnalysisResult | null>(null);
  const [diagnosisOpen, setDiagnosisOpen] = useState(false);
  const [reportOpen, setReportOpen] = useState(false);

  // Optional Age / Vitals Quick Drawer
  const [vitalsDrawerOpen, setVitalsDrawerOpen] = useState(false);
  const [quickVitals, setQuickVitals] = useState<ClinicalVitalsInput>({
    age_years: null,
    respiratory_rate: null,
    spo2_percent: null,
    temperature_c: null,
    chest_indrawing: false,
    cough_type: "auto",
    symptom_days: null,
  });

  // Replay captured cough state inside the 3D Pop-Up Card
  const [replayUrl, setReplayUrl] = useState<string | null>(null);
  const [isReplaying, setIsReplaying] = useState(false);
  const [playheadRatio, setPlayheadRatio] = useState(0);

  const waveCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fftCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const replayAudioRef = useRef<HTMLAudioElement | null>(null);
  const replayObjectUrlRef = useRef<string | null>(null);
  const fileUploadRef = useRef<HTMLInputElement | null>(null);
  const [uploadDragActive, setUploadDragActive] = useState(false);
  const [modelChoice, setModelChoice] = useState<ModelChoice>("split_70_30");

  // Audio Graph Refs
  const audioCtxRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const sourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const hpFilterRef = useRef<BiquadFilterNode | null>(null);
  const lpFilterRef = useRef<BiquadFilterNode | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const monitorGainRef = useRef<GainNode | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const rafRef = useRef<number | null>(null);

  const capturedChunksRef = useRef<Float32Array[]>([]);
  const isCapturingRef = useRef<boolean>(false);
  const captureCancelRef = useRef<boolean>(false);
  const filterModeRef = useRef<"denoised" | "raw">(filterMode);
  filterModeRef.current = filterMode;

  const stopMic = () => {
    captureCancelRef.current = true;
    isCapturingRef.current = false;
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    processorRef.current?.disconnect();
    analyserRef.current?.disconnect();
    hpFilterRef.current?.disconnect();
    lpFilterRef.current?.disconnect();
    monitorGainRef.current?.disconnect();
    sourceRef.current?.disconnect();
    streamRef.current?.getTracks().forEach((t) => t.stop());
    if (audioCtxRef.current && audioCtxRef.current.state !== "closed") {
      audioCtxRef.current.close().catch(() => {});
    }
    audioCtxRef.current = null;
    streamRef.current = null;
    setMicActive(false);
    setCapturing(false);
    setLiveRmsNorm(0);
  };

  useEffect(() => {
    return () => {
      stopMic();
      if (replayObjectUrlRef.current) {
        URL.revokeObjectURL(replayObjectUrlRef.current);
      }
    };
  }, []);

  // Rewire visualizer filter chain dynamically WITHOUT disconnecting the capture processor
  useEffect(() => {
    const ctx = audioCtxRef.current;
    const source = sourceRef.current;
    const hp = hpFilterRef.current;
    const lp = lpFilterRef.current;
    const analyser = analyserRef.current;
    const processor = processorRef.current;
    if (!ctx || !source || !hp || !lp || !analyser) return;

    try {
      source.disconnect(hp);
    } catch {
      // not connected
    }
    try {
      source.disconnect(analyser);
    } catch {
      // not connected
    }
    try {
      hp.disconnect();
      lp.disconnect();
    } catch {
      // ignore disconnect errors
    }

    if (filterMode === "denoised") {
      source.connect(hp);
      hp.connect(lp);
      lp.connect(analyser);
    } else {
      source.connect(analyser);
    }

    // Ensure capture processor always stays tapped directly to source
    if (processor) {
      try {
        source.connect(processor);
      } catch {
        // already connected
      }
    }
  }, [filterMode, micActive]);

  useEffect(() => {
    const gain = monitorGainRef.current;
    const ctx = audioCtxRef.current;
    if (!gain || !ctx) return;
    gain.gain.setTargetAtTime(monitorAudio ? 0.65 : 0.0, ctx.currentTime, 0.02);
  }, [monitorAudio]);

  // Sync audio playback time -> playheadRatio
  useEffect(() => {
    let raf: number | null = null;
    const sync = () => {
      const el = replayAudioRef.current;
      if (el && el.duration > 0 && !el.paused) {
        setPlayheadRatio(Math.min(1, el.currentTime / el.duration));
        raf = requestAnimationFrame(sync);
      }
    };
    if (isReplaying) raf = requestAnimationFrame(sync);
    return () => {
      if (raf !== null) cancelAnimationFrame(raf);
    };
  }, [isReplaying]);

  const startMic = async (): Promise<boolean> => {
    setErrorMsg(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: true,
        },
      });
      const track = stream.getAudioTracks()[0];
      if (track) {
        track.enabled = true;
        setMicDeviceLabel(track.label || "Default Microphone");
        setMicTrackMuted(Boolean(track.muted));
        track.onmute = () => setMicTrackMuted(true);
        track.onunmute = () => setMicTrackMuted(false);
      }

      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext })
          .webkitAudioContext;
      // Use native hardware sample rate so Windows/Chrome audio drivers never stall or zero-fill
      const ctx = new AudioCtx();
      if (ctx.state !== "running") {
        await ctx.resume();
      }
      setMicSampleRate(ctx.sampleRate);

      const source = ctx.createMediaStreamSource(stream);
      const hp = ctx.createBiquadFilter();
      hp.type = "highpass";
      hp.frequency.value = 100;
      hp.Q.value = 0.707;

      const lp = ctx.createBiquadFilter();
      lp.type = "lowpass";
      lp.frequency.value = 4000;
      lp.Q.value = 0.707;

      const analyser = ctx.createAnalyser();
      analyser.fftSize = 2048;
      analyser.smoothingTimeConstant = 0.78;

      const monitorGain = ctx.createGain();
      monitorGain.gain.value = monitorAudio ? 0.65 : 0.0;

      const processor = ctx.createScriptProcessor(2048, 1, 1);
      processor.onaudioprocess = (ev) => {
        if (!isCapturingRef.current) return;
        const input = ev.inputBuffer.getChannelData(0);
        // Copy real Float32 samples directly
        capturedChunksRef.current.push(new Float32Array(input));
      };

      // Route visualizer chain (filterable)
      if (filterModeRef.current === "denoised") {
        source.connect(hp);
        hp.connect(lp);
        lp.connect(analyser);
      } else {
        source.connect(analyser);
      }
      // Tap raw source directly into capture processor so filter switching never drops samples
      source.connect(processor);
      processor.connect(monitorGain);
      monitorGain.connect(ctx.destination);

      audioCtxRef.current = ctx;
      streamRef.current = stream;
      sourceRef.current = source;
      hpFilterRef.current = hp;
      lpFilterRef.current = lp;
      analyserRef.current = analyser;
      monitorGainRef.current = monitorGain;
      processorRef.current = processor;

      setMicActive(true);
      drawLoop();
      return true;
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? `Microphone access failed: ${err.message}. Click "Test Acoustic Probe" or allow mic permissions.`
          : "Unable to access microphone."
      );
      return false;
    }
  };

  const drawLoop = () => {
    const analyser = analyserRef.current;
    const ctxAudio = audioCtxRef.current;
    const waveCanvas = waveCanvasRef.current;
    const fftCanvas = fftCanvasRef.current;
    if (!analyser || !ctxAudio) return;

    const timeData = new Float32Array(analyser.fftSize);
    const freqData = new Uint8Array(analyser.frequencyBinCount);
    analyser.getFloatTimeDomainData(timeData);
    analyser.getByteFrequencyData(freqData);

    let sumSq = 0;
    for (let i = 0; i < timeData.length; i++) {
      sumSq += timeData[i] * timeData[i];
    }
    const rms = Math.sqrt(sumSq / timeData.length);
    const db = Math.max(-60, Math.round(20 * Math.log10(rms + 1e-6)));
    setLiveDb(db);
    setLiveRmsNorm(Math.min(1, rms * 5.2));

    const nyquist = ctxAudio.sampleRate / 2;
    let maxBin = 0;
    let maxVal = 0;
    for (let i = 1; i < freqData.length; i++) {
      if (freqData[i] > maxVal) {
        maxVal = freqData[i];
        maxBin = i;
      }
    }
    const peakFreq = Math.round((maxBin / freqData.length) * nyquist);
    setPeakHz(maxVal > 18 ? peakFreq : 0);

    const estF0 = estimateLivePitchHz(timeData, ctxAudio.sampleRate);
    if (estF0 > 0) setLiveF0Hz(estF0);

    const isDenoised = filterModeRef.current === "denoised";

    // Top Canvas: Glowing Emerald Oscilloscope
    if (waveCanvas) {
      const wCtx = waveCanvas.getContext("2d");
      if (wCtx) {
        const W = waveCanvas.width;
        const H = waveCanvas.height;
        wCtx.fillStyle = "#030906";
        wCtx.fillRect(0, 0, W, H);

        wCtx.strokeStyle = "rgba(16, 185, 129, 0.08)";
        wCtx.lineWidth = 1;
        for (let y = 0; y <= H; y += H / 4) {
          wCtx.beginPath();
          wCtx.moveTo(0, y);
          wCtx.lineTo(W, y);
          wCtx.stroke();
        }

        wCtx.beginPath();
        wCtx.strokeStyle = isDenoised ? "#00FF9D" : "#FFB020";
        wCtx.lineWidth = 2.3;
        wCtx.shadowColor = isDenoised
          ? "rgba(0, 255, 157, 0.85)"
          : "rgba(255, 176, 32, 0.7)";
        wCtx.shadowBlur = 12;

        const step = Math.max(1, Math.floor(timeData.length / W));
        for (let x = 0; x < W; x++) {
          const sample = timeData[Math.min(timeData.length - 1, x * step)];
          const y = H / 2 - sample * (H * 0.44);
          if (x === 0) wCtx.moveTo(x, y);
          else wCtx.lineTo(x, y);
        }
        wCtx.stroke();
        wCtx.shadowBlur = 0;
      }
    }

    // Bottom Canvas: Bio-Emerald FFT Spectrum
    if (fftCanvas) {
      const fCtx = fftCanvas.getContext("2d");
      if (fCtx) {
        const W = fftCanvas.width;
        const H = fftCanvas.height;
        fCtx.fillStyle = "#030906";
        fCtx.fillRect(0, 0, W, H);

        const maxDisplayHz = Math.min(8000, nyquist);
        const x100 = (100 / maxDisplayHz) * W;
        const x4000 = (4000 / maxDisplayHz) * W;

        fCtx.fillStyle = "rgba(255, 51, 102, 0.05)";
        fCtx.fillRect(0, 0, x100, H);
        fCtx.fillRect(x4000, 0, W - x4000, H);

        fCtx.fillStyle = "rgba(0, 255, 157, 0.05)";
        fCtx.fillRect(x100, 0, x4000 - x100, H);

        fCtx.strokeStyle = "rgba(0, 255, 157, 0.45)";
        fCtx.setLineDash([4, 4]);
        fCtx.lineWidth = 1;
        fCtx.beginPath();
        fCtx.moveTo(x100, 0);
        fCtx.lineTo(x100, H);
        fCtx.moveTo(x4000, 0);
        fCtx.lineTo(x4000, H);
        fCtx.stroke();
        fCtx.setLineDash([]);

        const numBars = 128;
        const barW = W / numBars;
        for (let b = 0; b < numBars; b++) {
          const freqHz = (b / numBars) * maxDisplayHz;
          const bin = Math.min(
            freqData.length - 1,
            Math.floor((freqHz / nyquist) * freqData.length)
          );
          const mag = freqData[bin] / 255;
          const inPassband = freqHz >= 100 && freqHz <= 4000;
          const barH = Math.max(2, mag * (H - 22));

          if (inPassband) {
            fCtx.fillStyle = isDenoised
              ? `rgba(0, 255, 157, ${0.38 + mag * 0.62})`
              : `rgba(16, 185, 129, ${0.35 + mag * 0.55})`;
          } else {
            fCtx.fillStyle = isDenoised
              ? `rgba(100, 116, 139, ${0.14 + mag * 0.22})`
              : `rgba(255, 176, 32, ${0.28 + mag * 0.5})`;
          }
          fCtx.fillRect(b * barW + 1, H - barH - 16, Math.max(1, barW - 2), barH);
        }

        fCtx.fillStyle = "#00FF9D";
        fCtx.font = "11px 'Fira Code', monospace";
        fCtx.fillText("100 Hz – 4,000 Hz CLINICAL COUGH PASSBAND", x100 + 8, 16);
        fCtx.fillStyle = "rgba(255, 176, 32, 0.8)";
        fCtx.fillText("<100 Hz Rumble", 6, H - 4);
        fCtx.fillText(">4 kHz Hiss", x4000 + 8, H - 4);
      }
    }

    rafRef.current = requestAnimationFrame(drawLoop);
  };

  const submitWavForTriage = async (wavBlob: Blob, filename: string) => {
    setAnalyzing(true);
    setErrorMsg(null);
    if (replayObjectUrlRef.current) {
      URL.revokeObjectURL(replayObjectUrlRef.current);
    }
    const localUrl = URL.createObjectURL(wavBlob);
    replayObjectUrlRef.current = localUrl;
    setReplayUrl(localUrl);
    setPlayheadRatio(0);

    try {
      const formData = new FormData();
      formData.append("file", wavBlob, filename);
      formData.append("model_choice", modelChoice);
      if (quickVitals.age_years !== null) {
        formData.append("age_years", String(quickVitals.age_years));
      }
      if (quickVitals.respiratory_rate !== null) {
        formData.append("respiratory_rate", String(quickVitals.respiratory_rate));
      }
      if (quickVitals.spo2_percent !== null) {
        formData.append("spo2_percent", String(quickVitals.spo2_percent));
      }
      if (quickVitals.temperature_c !== null) {
        formData.append("temperature_c", String(quickVitals.temperature_c));
      }
      if (quickVitals.chest_indrawing) {
        formData.append("chest_indrawing", "true");
      }
      const res = await fetch("/api/analyze", {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `HTTP ${res.status}`);
      }
      const data: AnalysisResult = await res.json();
      setAnalysis(data);
      onAnalysis?.(data);
      setDiagnosisOpen(true);
      playInferenceChime(
        soundMuted,
        !data.prediction.domain_bypassed &&
          data.prediction.pneumonia_probability >= data.prediction.threshold
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Live triage failed");
    } finally {
      setAnalyzing(false);
    }
  };

  const runCoughCapture = async () => {
    playTelemetryTick(soundMuted);
    setErrorMsg(null);
    if (!micActive) {
      const ok = await startMic();
      if (!ok) return;
      // Give Windows/Chrome audio driver a brief moment to start filling frames
      await new Promise((r) => setTimeout(r, 200));
    } else if (audioCtxRef.current && audioCtxRef.current.state !== "running") {
      await audioCtxRef.current.resume().catch(() => {});
    }

    capturedChunksRef.current = [];
    isCapturingRef.current = true;
    captureCancelRef.current = false;
    setCapturing(true);
    setCaptureProgress(0);

    const start = performance.now();
    await new Promise<void>((resolve) => {
      const tick = () => {
        if (!isCapturingRef.current || captureCancelRef.current) {
          resolve();
          return;
        }
        const elapsed = performance.now() - start;
        setCaptureProgress(Math.min(100, Math.round((elapsed / CAPTURE_MS) * 100)));
        if (elapsed >= CAPTURE_MS) resolve();
        else requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    });

    isCapturingRef.current = false;
    setCapturing(false);
    if (captureCancelRef.current) return;

    const sr = audioCtxRef.current?.sampleRate || 48000;
    const chunks = capturedChunksRef.current;
    const totalLen = chunks.reduce((acc, c) => acc + c.length, 0);
    if (totalLen < Math.floor(sr * 0.25)) {
      setErrorMsg(
        `Recording too short (${totalLen} samples @ ${sr} Hz) — please keep recording and cough clearly.`
      );
      return;
    }
    const merged = new Float32Array(totalLen);
    let offset = 0;
    let peak = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      for (let i = 0; i < c.length; i++) {
        const a = Math.abs(c[i]);
        if (a > peak) peak = a;
      }
      offset += c.length;
    }
    if (peak < 0.0005) {
      setErrorMsg(
        `Microphone "${micDeviceLabel || "Default"}" captured pure silence (peak=${peak.toFixed(5)} @ ${sr} Hz${
          micTrackMuted ? ", TRACK MUTED BY OS" : ""
        }). Unmute your mic, check Chrome's mic selector icon in the address bar, or drag-and-drop an audio file in Clinical Specimen Vault.`
      );
      return;
    }
    // Gently peak-normalize quiet laptop mics so 16-bit PCM WAV preserves full cough dynamics
    if (peak < 0.35) {
      const gain = Math.min(20, 0.8 / peak);
      for (let i = 0; i < merged.length; i++) {
        merged[i] = Math.max(-1, Math.min(1, merged[i] * gain));
      }
    }
    const wavBlob = encodeFloat32ToWavBlob(merged, sr);
    await submitWavForTriage(wavBlob, "live_cough_screening.wav");
  };

  const finishCaptureEarly = () => {
    isCapturingRef.current = false;
  };

  const runSyntheticProbe = async () => {
    playTelemetryTick(soundMuted);
    const sr = 16000;
    const len = Math.floor(sr * 1.4);
    const samples = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      const t = i / sr;
      const env = Math.exp(-Math.pow((t - 0.55) / 0.12, 2));
      const burst =
        0.55 * Math.sin(2 * Math.PI * 135 * t) +
        0.3 * Math.sin(2 * Math.PI * 270 * t) +
        (Math.random() * 2 - 1) * 0.12;
      samples[i] = burst * env + (Math.random() * 2 - 1) * 0.008;
    }
    const wavBlob = encodeFloat32ToWavBlob(samples, sr);
    await submitWavForTriage(wavBlob, "synthetic_adult_cough_probe.wav");
  };

  const handleUploadedCoughFile = async (file: File) => {
    playTelemetryTick(soundMuted);
    setErrorMsg(null);
    await submitWavForTriage(file, file.name);
  };

  const toggleReplay = () => {
    const el = replayAudioRef.current;
    if (!el || !replayUrl) return;
    if (el.paused) el.play().catch(() => {});
    else el.pause();
  };

  const sonarScale = 1 + liveRmsNorm * 0.24;

  return (
    <div className="space-y-6 relative">
      <audio
        ref={replayAudioRef}
        src={replayUrl ?? undefined}
        onPlay={() => setIsReplaying(true)}
        onPause={() => setIsReplaying(false)}
        onEnded={() => {
          setIsReplaying(false);
          setPlayheadRatio(1);
        }}
      />

      {/* Sector 1 Hero Stage: Live Cough Screening Chamber */}
      <div className="glass-panel rounded-3xl p-6 sm:p-8 relative overflow-hidden">
        <div className="flex flex-col lg:flex-row items-center justify-between gap-8">
          {/* Left Narrative + Controls */}
          <div className="flex-1 space-y-4 text-center lg:text-left">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-[#00FF9D]/10 border border-[#00FF9D]/35 text-[11px] font-mono text-[#00FF9D]">
              <Radio className="w-3.5 h-3.5 animate-pulse" />
              SECTOR 01 // LIVE COUGH SCREENING CHAMBER
            </div>
            <h2 className="font-display text-3xl sm:text-4xl font-extrabold tracking-tight text-white leading-tight">
              Acoustic Sonar &amp;{" "}
              <span className="text-[#00FF9D]">Noise-X-Ray</span> Triage
            </h2>
            <p className="text-sm text-slate-300 max-w-xl mx-auto lg:mx-0 leading-relaxed">
              Activate the circular bio-acoustic reactor to stream 60 fps
              telemetry, filter out room rumble and hiss in real time, and run
              the 3-Stage Pediatric/Adult OOD Gate + Physical Cough Biomarker
              profiler.
            </p>

            <div className="flex flex-wrap items-center justify-center lg:justify-start gap-3 pt-1">
              {!capturing ? (
                <button
                  onClick={runCoughCapture}
                  disabled={analyzing}
                  className="inline-flex items-center gap-2.5 px-6 py-3.5 rounded-2xl bg-[#00FF9D]/20 border border-[#00FF9D]/65 text-[#00FF9D] font-mono text-xs font-semibold uppercase tracking-wider shadow-emeraldGlow hover:bg-[#00FF9D]/30 disabled:opacity-45 transition-all"
                >
                  <Cpu className="w-4 h-4" />
                  {analyzing ? "Running 3-Stage AI..." : "Record 3s Cough & Diagnose"}
                </button>
              ) : (
                <button
                  onClick={finishCaptureEarly}
                  className="inline-flex items-center gap-2.5 px-6 py-3.5 rounded-2xl bg-[#FF3366]/25 border border-[#FF3366]/70 text-rose-100 font-mono text-xs font-semibold uppercase tracking-wider shadow-coralGlow hover:bg-[#FF3366]/35 transition-all"
                >
                  <Square className="w-4 h-4 fill-current" />
                  Stop &amp; Analyze ({captureProgress}%)
                </button>
              )}

              <button
                onClick={() => fileUploadRef.current?.click()}
                disabled={analyzing || capturing}
                className="inline-flex items-center gap-2 px-5 py-3.5 rounded-2xl bg-[#10B981]/18 border border-[#00FF9D]/55 text-[#00FF9D] font-mono text-xs font-semibold uppercase tracking-wider hover:bg-[#10B981]/28 disabled:opacity-45 transition"
              >
                <Upload className="w-4 h-4" />
                Upload MP3 / WAV Cough
              </button>
              <input
                ref={fileUploadRef}
                type="file"
                accept=".mp3,.wav,.ogg,.flac,.m4a"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleUploadedCoughFile(f);
                  e.target.value = "";
                }}
              />

              <button
                onClick={runSyntheticProbe}
                disabled={analyzing || capturing}
                className="inline-flex items-center gap-2 px-4 py-3.5 rounded-2xl bg-white/5 border border-emerald-400/25 text-emerald-200 font-mono text-xs hover:bg-emerald-400/10 transition"
              >
                <Wand2 className="w-4 h-4 text-[#00FF9D]" />
                Test Adult Probe
              </button>

              <button
                onClick={() => setVitalsDrawerOpen((v) => !v)}
                className={`inline-flex items-center gap-2 px-4 py-3.5 rounded-2xl border font-mono text-xs transition ${
                  vitalsDrawerOpen || quickVitals.age_years !== null
                    ? "bg-[#FFB020]/15 border-[#FFB020]/50 text-amber-200"
                    : "bg-white/5 border-emerald-400/25 text-slate-200 hover:bg-emerald-400/10"
                }`}
              >
                <Sliders className="w-4 h-4" />
                {quickVitals.age_years !== null
                  ? `Age: ${quickVitals.age_years}y`
                  : "Confirm Age / Vitals"}
              </button>

              {analysis && !diagnosisOpen && (
                <button
                  onClick={() => setDiagnosisOpen(true)}
                  className="inline-flex items-center gap-2 px-4 py-3.5 rounded-2xl bg-emerald-500/15 border border-emerald-400/40 text-emerald-200 font-mono text-xs hover:bg-emerald-500/25 transition"
                >
                  View Last Diagnosis
                </button>
              )}
            </div>

            <div className="flex flex-wrap items-center justify-center lg:justify-start gap-2 pt-1">
              <span className="text-[11px] font-mono text-slate-400">
                Classifier:
              </span>
              <div className="inline-flex p-1 rounded-xl bg-[#030A07] border border-emerald-500/20 text-[11px] font-mono">
                {(
                  [
                    ["split_70_30", "70/30 Held-Out Model"],
                    ["best_ensemble", "Full Calibrated Ensemble"],
                  ] as [ModelChoice, string][]
                ).map(([id, label]) => (
                  <button
                    key={id}
                    onClick={() => {
                      playTelemetryTick(soundMuted);
                      setModelChoice(id);
                    }}
                    className={`px-2.5 py-1 rounded-lg transition ${
                      modelChoice === id
                        ? "bg-[#00FF9D]/20 text-[#00FF9D] border border-[#00FF9D]/45"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Centerpiece 180px Circular Glowing Emerald Acoustic Reactor */}
          <div className="relative flex flex-col items-center justify-center shrink-0 py-4 px-6">
            <div className="relative w-[220px] h-[220px] flex items-center justify-center">
              {/* Outer Dynamic Pulse Rings */}
              <motion.div
                animate={{
                  scale: micActive ? [1, 1.18 + liveRmsNorm * 0.25, 1] : [1, 1.07, 1],
                  opacity: micActive ? [0.45, 0.15, 0.45] : [0.25, 0.1, 0.25],
                }}
                transition={{ duration: micActive ? 1.1 : 2.6, repeat: Infinity }}
                className="absolute inset-0 rounded-full border border-[#00FF9D]/40 pointer-events-none"
              />
              <motion.div
                animate={{
                  scale: micActive ? 1 + liveRmsNorm * 0.22 : 1,
                  opacity: micActive ? 0.35 + liveRmsNorm * 0.55 : 0.18,
                }}
                transition={{ type: "spring", stiffness: 260, damping: 18 }}
                className="absolute inset-3 rounded-full border-2 border-[#10B981]/50 pointer-events-none"
              />

              {/* 180px Core Reactor Button */}
              <motion.button
                onClick={() => {
                  playTelemetryTick(soundMuted);
                  if (micActive) stopMic();
                  else startMic();
                }}
                whileHover={{ scale: 1.04 }}
                whileTap={{ scale: 0.96 }}
                animate={{
                  boxShadow: capturing
                    ? "0 0 55px rgba(255, 51, 102, 0.55), inset 0 0 30px rgba(255, 51, 102, 0.25)"
                    : micActive
                    ? `0 0 ${32 + liveRmsNorm * 45}px rgba(0, 255, 157, ${0.35 + liveRmsNorm * 0.5}), inset 0 0 28px rgba(0, 255, 157, 0.22)`
                    : "0 0 26px rgba(16, 185, 129, 0.22), inset 0 0 20px rgba(0, 255, 157, 0.12)",
                  scale: micActive ? sonarScale : 1,
                }}
                transition={{ type: "spring", stiffness: 240, damping: 18 }}
                className={`relative z-10 w-[180px] h-[180px] rounded-full flex flex-col items-center justify-center border-2 transition-colors ${
                  capturing
                    ? "bg-[#240A12]/90 border-[#FF3366]"
                    : micActive
                    ? "bg-[#062418]/95 border-[#00FF9D]"
                    : "bg-[#071811]/90 border-emerald-400/50 hover:border-[#00FF9D]"
                }`}
              >
                {capturing ? (
                  <>
                    <span className="font-mono text-2xl font-bold text-[#FF3366]">
                      {captureProgress}%
                    </span>
                    <span className="text-[11px] font-mono uppercase tracking-widest text-rose-200 mt-1">
                      COUGH NOW
                    </span>
                  </>
                ) : micActive ? (
                  <>
                    <MicOff className="w-8 h-8 text-[#00FF9D] mb-1.5" />
                    <span className="text-xs font-mono font-bold uppercase tracking-widest text-[#00FF9D]">
                      SONAR ACTIVE
                    </span>
                    <span className="text-[10px] font-mono text-emerald-200/80 mt-0.5">
                      {liveDb} dBFS · Tap to Stop
                    </span>
                  </>
                ) : (
                  <>
                    <Mic className="w-9 h-9 text-[#00FF9D] mb-2" />
                    <span className="text-xs font-mono font-bold uppercase tracking-widest text-white">
                      ACTIVATE SONAR
                    </span>
                    <span className="text-[10px] font-mono text-emerald-300/80 mt-0.5">
                      16 kHz Live Mic
                    </span>
                  </>
                )}
              </motion.button>
            </div>
          </div>
        </div>

        {vitalsDrawerOpen && (
          <div className="mt-5 rounded-2xl bg-[#040E09] border border-emerald-500/25 p-4 grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs font-mono">
            <label className="space-y-1">
              <span className="text-[10px] text-slate-400 block">AGE (YRS)</span>
              <input
                type="number"
                min={0.1}
                max={100}
                step={0.5}
                placeholder="Auto"
                value={quickVitals.age_years ?? ""}
                onChange={(e) =>
                  setQuickVitals((v) => ({
                    ...v,
                    age_years: e.target.value === "" ? null : Number(e.target.value),
                  }))
                }
                className="w-full px-2.5 py-1.5 rounded-lg bg-[#030A07] border border-emerald-500/25 text-white focus:border-[#00FF9D] outline-none"
              />
            </label>
            <label className="space-y-1">
              <span className="text-[10px] text-slate-400 block">RESP RATE (/MIN)</span>
              <input
                type="number"
                min={8}
                max={80}
                placeholder="Opt"
                value={quickVitals.respiratory_rate ?? ""}
                onChange={(e) =>
                  setQuickVitals((v) => ({
                    ...v,
                    respiratory_rate: e.target.value === "" ? null : Number(e.target.value),
                  }))
                }
                className="w-full px-2.5 py-1.5 rounded-lg bg-[#030A07] border border-emerald-500/25 text-white focus:border-[#00FF9D] outline-none"
              />
            </label>
            <label className="space-y-1">
              <span className="text-[10px] text-slate-400 block">SpO2 (%)</span>
              <input
                type="number"
                min={70}
                max={100}
                step={0.5}
                placeholder="Opt"
                value={quickVitals.spo2_percent ?? ""}
                onChange={(e) =>
                  setQuickVitals((v) => ({
                    ...v,
                    spo2_percent: e.target.value === "" ? null : Number(e.target.value),
                  }))
                }
                className="w-full px-2.5 py-1.5 rounded-lg bg-[#030A07] border border-emerald-500/25 text-white focus:border-[#00FF9D] outline-none"
              />
            </label>
            <label className="space-y-1">
              <span className="text-[10px] text-slate-400 block">TEMP (°C)</span>
              <input
                type="number"
                min={35}
                max={42}
                step={0.1}
                placeholder="Opt"
                value={quickVitals.temperature_c ?? ""}
                onChange={(e) =>
                  setQuickVitals((v) => ({
                    ...v,
                    temperature_c: e.target.value === "" ? null : Number(e.target.value),
                  }))
                }
                className="w-full px-2.5 py-1.5 rounded-lg bg-[#030A07] border border-emerald-500/25 text-white focus:border-[#00FF9D] outline-none"
              />
            </label>
            <div className="flex flex-col justify-end gap-1">
              <button
                type="button"
                onClick={() =>
                  setQuickVitals((v) => ({
                    ...v,
                    chest_indrawing: !v.chest_indrawing,
                  }))
                }
                className={`px-2.5 py-1.5 rounded-lg border transition ${
                  quickVitals.chest_indrawing
                    ? "bg-[#FF3366]/20 border-[#FF3366]/60 text-rose-200"
                    : "bg-white/5 border-white/10 text-slate-300"
                }`}
              >
                {quickVitals.chest_indrawing ? "Indrawing: YES" : "Indrawing: NO"}
              </button>
            </div>
          </div>
        )}

        {micActive && (
          <div className="mt-4 flex flex-wrap items-center justify-between gap-2 px-3.5 py-2 rounded-xl bg-[#040E09] border border-emerald-500/20 text-[11px] font-mono text-slate-300">
            <span className="truncate">
              MIC: <strong className="text-[#00FF9D]">{micDeviceLabel || "Default"}</strong> ·{" "}
              {micSampleRate} Hz
              {micTrackMuted && (
                <span className="ml-2 text-[#FF3366] font-bold">
                  (MUTED BY OS)
                </span>
              )}
            </span>
            <span
              className={
                liveDb > -48 ? "text-[#00FF9D]" : "text-amber-300"
              }
            >
              {liveDb > -48 ? `SIGNAL OK (${liveDb} dBFS)` : `QUIET / CHECK MIC (${liveDb} dBFS)`}
            </span>
          </div>
        )}

        {/* Exhibition-Ready Drag-and-Drop MP3 / Audio Upload Strip */}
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
            if (f) handleUploadedCoughFile(f);
          }}
          onClick={() => fileUploadRef.current?.click()}
          className={`mt-5 rounded-2xl px-4 py-3 border-2 border-dashed cursor-pointer transition flex flex-wrap items-center justify-between gap-3 ${
            uploadDragActive
              ? "bg-[#00FF9D]/18 border-[#00FF9D] shadow-emeraldGlow"
              : "bg-[#040E09]/80 border-emerald-500/25 hover:border-[#00FF9D]/60"
          }`}
        >
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-[#00FF9D]/12 border border-[#00FF9D]/35 flex items-center justify-center shrink-0">
              <FileAudio className="w-4 h-4 text-[#00FF9D]" />
            </div>
            <div>
              <div className="text-xs font-semibold text-white">
                Exhibition Upload Mode: Drop any cough <span className="font-mono text-[#00FF9D]">.mp3 / .wav / .ogg / .flac / .m4a</span> here
              </div>
              <div className="text-[11px] font-mono text-slate-400">
                Runs full TKEO 3-phase segmentation, LPC vocal-tract gate, risk gauge &amp; replayable audio diagnosis — no mic required
              </div>
            </div>
          </div>
          <span className="px-3 py-1.5 rounded-xl bg-[#00FF9D]/15 border border-[#00FF9D]/40 text-[11px] font-mono text-[#00FF9D] shrink-0">
            Browse Audio
          </span>
        </div>

        {errorMsg && (
          <div className="mt-4 rounded-xl px-4 py-3 bg-[#FF3366]/10 border border-[#FF3366]/40 text-rose-200 text-sm">
            {errorMsg}
          </div>
        )}
      </div>

      {/* 60fps Dual Acoustic Canvas + Live F0 Pitch Meter */}
      <div className="glass-panel rounded-3xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-2">
            <Sliders className="w-4 h-4 text-[#00FF9D]" />
            <span className="text-xs font-mono uppercase tracking-[0.16em] text-slate-300">
              Web Audio DSP Stage:
            </span>
            <div className="inline-flex rounded-xl bg-[#030A07] p-1 border border-emerald-500/20">
              <button
                onClick={() => setFilterMode("raw")}
                className={`px-3 py-1.5 rounded-lg text-xs font-mono transition ${
                  filterMode === "raw"
                    ? "bg-[#FFB020]/20 text-amber-200 border border-[#FFB020]/50"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                RAW MIC
              </button>
              <button
                onClick={() => setFilterMode("denoised")}
                className={`px-3 py-1.5 rounded-lg text-xs font-mono transition ${
                  filterMode === "denoised"
                    ? "bg-[#00FF9D]/20 text-[#00FF9D] border border-[#00FF9D]/50"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                100–4kHz DENOISE
              </button>
            </div>
          </div>

          <div className="flex items-center gap-4 text-xs font-mono">
            <button
              onClick={() => setMonitorAudio((v) => !v)}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border transition ${
                monitorAudio
                  ? "bg-[#00FF9D]/15 border-[#00FF9D]/45 text-[#00FF9D]"
                  : "bg-white/5 border-white/10 text-slate-400"
              }`}
            >
              {monitorAudio ? (
                <Volume2 className="w-3.5 h-3.5" />
              ) : (
                <VolumeX className="w-3.5 h-3.5" />
              )}
              {monitorAudio ? "Monitor ON" : "Monitor Muted"}
            </button>
            <span className="text-slate-400">
              LEVEL:{" "}
              <strong className="text-[#00FF9D] tabular-nums">
                {micActive ? `${liveDb} dBFS` : "--"}
              </strong>
            </span>
            <span className="text-slate-400">
              PEAK:{" "}
              <strong className="text-[#00FF9D] tabular-nums">
                {micActive && peakHz > 0 ? `${peakHz} Hz` : "--"}
              </strong>
            </span>
          </div>
        </div>

        {/* Waveform Canvas */}
        <div className="rounded-2xl overflow-hidden border border-emerald-500/20 bg-[#030906] relative">
          <canvas
            ref={waveCanvasRef}
            width={1100}
            height={140}
            className="w-full h-36 block"
          />
          {!micActive && (
            <div className="absolute inset-0 flex items-center justify-center bg-[#030906]/75 backdrop-blur-sm">
              <div className="text-center">
                <Activity className="w-7 h-7 text-[#00FF9D]/70 mx-auto mb-1.5" />
                <p className="text-xs font-mono text-emerald-200/80">
                  TAP THE 180px SONAR REACTOR ABOVE TO STREAM 60 FPS ACOUSTICS
                </p>
              </div>
            </div>
          )}
        </div>

        {/* FFT Canvas */}
        <div className="rounded-2xl overflow-hidden border border-emerald-500/20 bg-[#030906]">
          <canvas
            ref={fftCanvasRef}
            width={1100}
            height={175}
            className="w-full h-44 block"
          />
        </div>

        {/* Live F0 Pitch & Acoustic Age-Profile Meter */}
        <div className="rounded-2xl bg-[#040E09] border border-emerald-500/20 p-3.5 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
            <span className="text-slate-300 uppercase tracking-wider text-[11px]">
              Live Vocal-Tract F0 Pitch &amp; Age-Profile Meter
            </span>
            <div className="flex items-center gap-3">
              <span className="text-[#00FF9D] font-bold">
                {micActive && liveF0Hz > 0 ? `F0 ≈ ${liveF0Hz} Hz` : "F0: -- Hz"}
              </span>
              {micActive && liveF0Hz > 0 && (
                <span
                  className={`px-2 py-0.5 rounded-full text-[10px] font-semibold border ${
                    liveF0Hz >= 215
                      ? "bg-[#00FF9D]/15 border-[#00FF9D]/45 text-[#00FF9D]"
                      : "bg-[#FFB020]/15 border-[#FFB020]/50 text-amber-200"
                  }`}
                >
                  {liveF0Hz >= 215
                    ? "PEDIATRIC DOMAIN (≥215 Hz)"
                    : "ADULT DOMAIN (<215 Hz)"}
                </span>
              )}
            </div>
          </div>
          <div className="relative h-3 rounded-full overflow-hidden bg-[#020705] border border-emerald-500/20 flex">
            <div
              className="h-full bg-[#FFB020]/25 border-r border-[#00FF9D]/60"
              style={{ width: "37%" }}
            />
            <div className="h-full bg-[#00FF9D]/18 flex-1" />
            {micActive && liveF0Hz > 0 && (
              <div
                className="absolute top-0 bottom-0 w-1.5 bg-white shadow-emeraldGlow transition-all duration-75"
                style={{
                  left: `${Math.max(
                    2,
                    Math.min(98, ((liveF0Hz - 75) / (480 - 75)) * 100)
                  )}%`,
                }}
              />
            )}
          </div>
          <div className="flex justify-between text-[10px] font-mono text-slate-400">
            <span className="text-amber-300/90">Adult 85–210 Hz (OOD Gate)</span>
            <span className="text-[#00FF9D]">215 Hz Cutoff</span>
            <span className="text-emerald-300/90">Pediatric 215–480 Hz (Trained Manifold)</span>
          </div>
        </div>
      </div>

      {/* 3D Pop-Up Live Diagnosis Overlay Card */}
      <AnimatePresence>
        {diagnosisOpen && analysis && (
          <div className="fixed inset-0 z-40 flex items-center justify-center bg-black/75 backdrop-blur-md p-4 overflow-y-auto">
            <motion.div
              initial={{ opacity: 0, scale: 0.88, y: 30 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.92, y: 20 }}
              transition={{ type: "spring", stiffness: 280, damping: 24 }}
              className="glass-panel rounded-3xl w-full max-w-6xl max-h-[92vh] overflow-y-auto p-6 space-y-5"
            >
              {/* Pop-up Header */}
              <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-emerald-500/20">
                <div>
                  <span className="text-[11px] font-mono uppercase tracking-[0.2em] text-[#00FF9D]">
                    Live Cough Diagnosis Overlay
                  </span>
                  <h3 className="font-display text-2xl font-bold text-white mt-0.5">
                    {analysis.bio_acoustics.speaker_profile}
                  </h3>
                </div>

                <div className="flex flex-wrap items-center gap-2.5">
                  <button
                    onClick={toggleReplay}
                    disabled={!replayUrl}
                    className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-[#00FF9D]/15 border border-[#00FF9D]/50 text-[#00FF9D] font-mono text-xs font-semibold hover:bg-[#00FF9D]/25 disabled:opacity-40 transition"
                  >
                    {isReplaying ? (
                      <>
                        <Pause className="w-3.5 h-3.5" /> Pause Cough
                      </>
                    ) : (
                      <>
                        <Play className="w-3.5 h-3.5" /> Replay Cough
                      </>
                    )}
                  </button>
                  <button
                    onClick={() => setReportOpen(true)}
                    className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-white/5 border border-emerald-400/35 text-emerald-200 font-mono text-xs font-semibold hover:bg-emerald-400/15 transition"
                  >
                    <FileText className="w-3.5 h-3.5" /> Export Triage Slip
                  </button>
                  <button
                    onClick={() => {
                      setDiagnosisOpen(false);
                      runCoughCapture();
                    }}
                    className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-white/5 border border-white/15 text-slate-200 font-mono text-xs hover:bg-white/10 transition"
                  >
                    <RotateCcw className="w-3.5 h-3.5" /> Re-Test
                  </button>
                  <button
                    onClick={() => setDiagnosisOpen(false)}
                    className="p-2 rounded-xl bg-white/5 border border-white/10 text-slate-300 hover:bg-white/10 transition"
                    aria-label="Close diagnosis overlay"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
                <div className="xl:col-span-7">
                  <TelemetryVisualizer
                    analysis={analysis}
                    playheadRatio={playheadRatio}
                    onSeekRatio={(ratio) => {
                      setPlayheadRatio(ratio);
                      if (
                        replayAudioRef.current &&
                        replayAudioRef.current.duration > 0
                      ) {
                        replayAudioRef.current.currentTime =
                          ratio * replayAudioRef.current.duration;
                      }
                    }}
                  />
                </div>
                <div className="xl:col-span-5 space-y-4">
                  <RadialRiskGauge prediction={analysis.prediction} />
                  <BioClinicalTriageCard
                    bioAcoustics={analysis.bio_acoustics}
                    multimodal={analysis.multimodal_triage}
                    domainGate={analysis.domain_gate}
                    physicsBiomarkers={analysis.physics_biomarkers}
                    coughPhases={analysis.cough_phases}
                  />
                </div>
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>

      {reportOpen && analysis && (
        <TriageReportModal
          analysis={analysis}
          subjectLabel={analysis.source?.filename || "Live Mic Capture"}
          onClose={() => setReportOpen(false)}
        />
      )}
    </div>
  );
};
