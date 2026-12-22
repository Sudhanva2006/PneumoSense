import React, { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  AlertTriangle,
  Cpu,
  Database,
  Maximize2,
  Minimize2,
  SlidersHorizontal,
  Stethoscope,
  Volume2,
  VolumeX,
} from "lucide-react";
import type { AnalysisResult, HealthResponse } from "./types/telemetry";
import { playTelemetryTick } from "./utils/telemetryAudio";
import { ClinicalCaseDeck } from "./components/ClinicalCaseDeck";
import { DatasetCard } from "./components/DatasetCard";
import { FailureGallery } from "./components/FailureGallery";
import {
  OperatingPointLab,
  type EvalDataPayload,
} from "./components/OperatingPointLab";

type TabId = "cases" | "oplab" | "failures" | "dataset";

const SECTORS: {
  id: TabId;
  keyHint: string;
  label: string;
  shortLabel: string;
  icon: React.ReactNode;
}[] = [
  {
    id: "cases",
    keyHint: "1",
    label: "1. Specimen Vault",
    shortLabel: "1. Vault",
    icon: <Stethoscope className="w-4 h-4" />,
  },
  {
    id: "oplab",
    keyHint: "2",
    label: "2. Operating-Point Lab",
    shortLabel: "2. Op-Point",
    icon: <SlidersHorizontal className="w-4 h-4" />,
  },
  {
    id: "failures",
    keyHint: "3",
    label: "3. Failure Gallery",
    shortLabel: "3. Failures",
    icon: <AlertTriangle className="w-4 h-4" />,
  },
  {
    id: "dataset",
    keyHint: "4",
    label: "4. Dataset Card",
    shortLabel: "4. Dataset",
    icon: <Database className="w-4 h-4" />,
  },
];

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>("cases");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [evalData, setEvalData] = useState<EvalDataPayload | null>(null);
  const [backendOnline, setBackendOnline] = useState<boolean>(true);
  const [_lastAnalysis, setLastAnalysis] = useState<AnalysisResult | null>(null);

  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);
  const [soundMuted, setSoundMuted] = useState<boolean>(false);

  useEffect(() => {
    fetch("/api/health")
      .then((r) => {
        if (!r.ok) throw new Error("Health check failed");
        return r.json();
      })
      .then((d: HealthResponse) => {
        setHealth(d);
        setBackendOnline(true);
      })
      .catch(() => {
        setBackendOnline(false);
      });

    fetch("/api/presentation/eval-data")
      .then((r) => (r.ok ? r.json() : null))
      .then((d: EvalDataPayload | null) => {
        if (d) setEvalData(d);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    const onFsChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
    };
    document.addEventListener("fullscreenchange", onFsChange);
    return () => document.removeEventListener("fullscreenchange", onFsChange);
  }, []);

  // Keyboard shortcuts: 1-4 switch tabs
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement
      ) {
        return;
      }
      if (e.key === "1") setActiveTab("cases");
      else if (e.key === "2") setActiveTab("oplab");
      else if (e.key === "3") setActiveTab("failures");
      else if (e.key === "4") setActiveTab("dataset");
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const toggleFullscreen = async () => {
    playTelemetryTick(soundMuted);
    try {
      if (!document.fullscreenElement) {
        await document.documentElement.requestFullscreen();
      } else {
        await document.exitFullscreen();
      }
    } catch {
      // ignore if restricted
    }
  };

  const handleSelectTab = (tabId: TabId) => {
    playTelemetryTick(soundMuted);
    setActiveTab(tabId);
  };

  const prov = evalData?.provenance;

  return (
    <div className="min-h-screen telemetry-grid flex flex-col">
      {/* Top Bio-Emerald Command Header */}
      <header className="no-print sticky top-0 z-30 border-b border-emerald-500/20 bg-[#030A07]/85 backdrop-blur-xl">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 py-3.5 flex flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            {/* Brand + Live Status */}
            <div className="flex flex-wrap items-center gap-4">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-xl bg-[#00FF9D]/12 border border-[#00FF9D]/45 shadow-emeraldGlow flex items-center justify-center">
                  <Activity className="w-5 h-5 text-[#00FF9D]" />
                </div>
                <div>
                  <div className="flex items-center gap-2">
                    <h1 className="font-display text-xl font-extrabold tracking-tight text-white">
                      PneumoSense
                    </h1>
                    <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-[#00FF9D]/15 border border-[#00FF9D]/40 text-[#00FF9D] uppercase">
                      Bio-Emerald AI
                    </span>
                  </div>
                  <p className="text-[11px] font-mono text-emerald-200/70">
                    Pediatric Cough Bio-Acoustic Research Workbench
                  </p>
                </div>
              </div>

              <div className="hidden lg:flex items-center gap-2 px-3 py-1.5 rounded-xl bg-[#06130D] border border-emerald-500/20 text-[11px] font-mono">
                <span
                  className={`w-2 h-2 rounded-full ${
                    backendOnline
                      ? "bg-[#00FF9D] animate-pulse"
                      : "bg-[#FF3366]"
                  }`}
                />
                <span className="text-slate-200">
                  {backendOnline ? "BACKEND ONLINE" : "BACKEND OFFLINE"}
                </span>
                {prov && (
                  <>
                    <span className="text-emerald-700">|</span>
                    <span className="text-[#00FF9D] flex items-center gap-1">
                      <Cpu className="w-3 h-3" />
                      {prov.active_heldout_model}
                    </span>
                    <span className="text-emerald-700">|</span>
                    <span className="text-amber-300">
                      τ={prov.heldout_threshold.toFixed(4)}
                    </span>
                    <span className="text-emerald-700">|</span>
                    <span className="text-slate-300">
                      {prov.split_label}
                    </span>
                  </>
                )}
              </div>
            </div>

            {/* Presentation Controls */}
            <div className="flex items-center gap-2">
              <span className="hidden md:inline-block text-[10px] font-mono text-slate-400 px-2">
                Keys 1–4: tabs &bull; &larr;/&rarr;: step clips
              </span>
              <button
                onClick={() => setSoundMuted((m) => !m)}
                title={soundMuted ? "Unmute UI chimes" : "Mute UI chimes"}
                className="p-2 rounded-xl bg-white/5 border border-emerald-500/20 text-slate-300 hover:text-[#00FF9D] hover:border-[#00FF9D]/40 transition"
              >
                {soundMuted ? (
                  <VolumeX className="w-4 h-4 text-slate-400" />
                ) : (
                  <Volume2 className="w-4 h-4 text-[#00FF9D]" />
                )}
              </button>

              <button
                onClick={toggleFullscreen}
                title="Toggle Fullscreen Presentation"
                className="p-2 rounded-xl bg-white/5 border border-emerald-500/20 text-slate-300 hover:text-[#00FF9D] hover:border-[#00FF9D]/40 transition"
              >
                {isFullscreen ? (
                  <Minimize2 className="w-4 h-4" />
                ) : (
                  <Maximize2 className="w-4 h-4" />
                )}
              </button>
            </div>
          </div>

          {/* 4-Tab Presentation Navigation */}
          <nav className="flex flex-wrap gap-2">
            {SECTORS.map((sec) => {
              const isActive = activeTab === sec.id;
              return (
                <button
                  key={sec.id}
                  onClick={() => handleSelectTab(sec.id)}
                  className={`relative inline-flex items-center gap-2 px-4 py-2 rounded-xl font-mono text-xs transition-all ${
                    isActive
                      ? "bg-[#00FF9D]/18 border border-[#00FF9D]/55 text-[#00FF9D] shadow-emeraldGlow font-semibold"
                      : "bg-[#06130D]/70 border border-emerald-500/15 text-slate-400 hover:text-slate-200 hover:border-emerald-500/35"
                  }`}
                >
                  {sec.icon}
                  <span className="hidden sm:inline">{sec.label}</span>
                  <span className="sm:hidden">{sec.shortLabel}</span>
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-6">
        <AnimatePresence mode="wait">
          <motion.div
            key={activeTab}
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.2 }}
          >
            {activeTab === "cases" && (
              <ClinicalCaseDeck
                soundMuted={soundMuted}
                onAnalysis={setLastAnalysis}
                agreementBySubject={evalData?.model_agreement_by_subject}
              />
            )}
            {activeTab === "oplab" && (
              <OperatingPointLab evalData={evalData} />
            )}
            {activeTab === "failures" && <FailureGallery evalData={evalData} />}
            {activeTab === "dataset" && <DatasetCard />}
          </motion.div>
        </AnimatePresence>
      </main>

      {/* Thin Footer Provenance Strip */}
      <footer className="no-print border-t border-emerald-500/15 bg-[#030A07]/90 py-2.5 px-4 sm:px-6">
        <div className="max-w-[1440px] mx-auto flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-slate-400">
          <div className="flex flex-wrap items-center gap-3">
            <span>
              Model SHA-256:{" "}
              <strong className="text-[#00FF9D]">
                {prov?.heldout_model_sha256_short ?? "loading"}
              </strong>{" "}
              (MLP:{" "}
              <strong className="text-slate-200">
                {prov?.mlp_model_sha256_short ?? "—"}
              </strong>
              )
            </span>
            <span className="text-emerald-800">|</span>
            <span>
              Saved Thresholds:{" "}
              <strong className="text-amber-300">
                τ={prov?.heldout_threshold?.toFixed(4) ?? "—"}
              </strong>{" "}
              (MLP τ={prov?.mlp_threshold?.toFixed(4) ?? health?.calibrated_threshold ?? "—"})
            </span>
            <span className="text-emerald-800">|</span>
            <span>
              Clips: <strong className="text-white">{prov?.total_clips ?? 173}</strong>{" "}
              ({prov?.split_label ?? "70/30 Held-Out"})
            </span>
          </div>
          <div className="text-emerald-200/80">
            Academic research prototype — not a diagnostic tool
          </div>
        </div>
      </footer>
    </div>
  );
}

export default App;
