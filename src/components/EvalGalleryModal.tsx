import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  FlaskConical,
  Layers,
  Play,
  X,
} from 'lucide-react';
import type { DepthTensorResult, SpecimenItem } from '../types/spatial';

export interface EvalGalleryModalProps {
  isOpen: boolean;
  onClose: () => void;
  specimens: SpecimenItem[];
  activeSpecimenId: string;
  onSelectSpecimen: (specimen: SpecimenItem) => void;
  latestDepthResult: DepthTensorResult | null;
}

type EvalRegime =
  | 'Geomorphology'
  | 'Architecture'
  | 'Macro / Industrial'
  | 'Non-Lambertian';

interface BenchmarkSceneRow {
  code: string;
  title: string;
  regime: EvalRegime;
  specimenId?: string;
  webgpuFp32Ms: number;
  wasmQ8Ms: number;
  spearmanRho: number;
  edgeSharpnessF1: number;
  failureTaxonomy: string;
  isFailureCase?: boolean;
}

const BENCHMARK_SCENES: BenchmarkSceneRow[] = [
  {
    code: 'S01',
    title: 'Canyon Strata & Escarpment',
    regime: 'Geomorphology',
    specimenId: 'canyon-strata',
    webgpuFp32Ms: 64,
    wasmQ8Ms: 378,
    spearmanRho: 0.946,
    edgeSharpnessF1: 0.91,
    failureTaxonomy: 'Nominal Stratified Relief',
  },
  {
    code: 'S02',
    title: 'Planetary Impact Crater & Rim Ridges',
    regime: 'Geomorphology',
    specimenId: 'impact-crater',
    webgpuFp32Ms: 66,
    wasmQ8Ms: 384,
    spearmanRho: 0.931,
    edgeSharpnessF1: 0.89,
    failureTaxonomy: 'Minor Deep-Shadow Compression',
  },
  {
    code: 'S03',
    title: 'Braided Glacial Outwash Delta',
    regime: 'Geomorphology',
    webgpuFp32Ms: 69,
    wasmQ8Ms: 395,
    spearmanRho: 0.892,
    edgeSharpnessF1: 0.84,
    failureTaxonomy: 'Sub-Patch Micro-Channel Smoothing',
  },
  {
    code: 'S04',
    title: 'Columnar Basalt Talus Field',
    regime: 'Geomorphology',
    webgpuFp32Ms: 67,
    wasmQ8Ms: 389,
    spearmanRho: 0.918,
    edgeSharpnessF1: 0.88,
    failureTaxonomy: 'Nominal Polygonal Fracture Edges',
  },
  {
    code: 'S05',
    title: 'Stepped Architectural Amphitheater',
    regime: 'Architecture',
    specimenId: 'stepped-amphitheater',
    webgpuFp32Ms: 65,
    wasmQ8Ms: 381,
    spearmanRho: 0.952,
    edgeSharpnessF1: 0.93,
    failureTaxonomy: 'Nominal Concentric Risers',
  },
  {
    code: 'S06',
    title: 'Vaulted Brutalist Coffered Atrium',
    regime: 'Architecture',
    webgpuFp32Ms: 70,
    wasmQ8Ms: 402,
    spearmanRho: 0.927,
    edgeSharpnessF1: 0.9,
    failureTaxonomy: 'Nominal Linear Perspective Prior',
  },
  {
    code: 'S07',
    title: 'Cantilevered Steel Truss Overpass',
    regime: 'Architecture',
    webgpuFp32Ms: 71,
    wasmQ8Ms: 408,
    spearmanRho: 0.841,
    edgeSharpnessF1: 0.76,
    failureTaxonomy: 'Thin-Strut ViT Patch Haloing',
  },
  {
    code: 'S08',
    title: 'Spiral Limestone Stairwell Shaft',
    regime: 'Architecture',
    webgpuFp32Ms: 68,
    wasmQ8Ms: 392,
    spearmanRho: 0.934,
    edgeSharpnessF1: 0.91,
    failureTaxonomy: 'Nominal T-Junction Occlusion Order',
  },
  {
    code: 'S09',
    title: 'Milled Aluminum PCB Heatsink Fins',
    regime: 'Macro / Industrial',
    webgpuFp32Ms: 66,
    wasmQ8Ms: 387,
    spearmanRho: 0.887,
    edgeSharpnessF1: 0.85,
    failureTaxonomy: 'Anisotropic Brushed Grazing Sheen',
  },
  {
    code: 'S10',
    title: 'SMD BGA Solder Array & QFP Leads',
    regime: 'Macro / Industrial',
    webgpuFp32Ms: 69,
    wasmQ8Ms: 398,
    spearmanRho: 0.874,
    edgeSharpnessF1: 0.83,
    failureTaxonomy: 'Shallow Macro DoF Range Compression',
  },
  {
    code: 'S11',
    title: 'Calcified Ammonite Suture Bas-Relief',
    regime: 'Macro / Industrial',
    webgpuFp32Ms: 65,
    wasmQ8Ms: 380,
    spearmanRho: 0.939,
    edgeSharpnessF1: 0.9,
    failureTaxonomy: 'Nominal Macro Curvature Recovery',
  },
  {
    code: 'S12',
    title: 'Carbon-Fiber Layup Step Calibration Wedge',
    regime: 'Macro / Industrial',
    webgpuFp32Ms: 68,
    wasmQ8Ms: 394,
    spearmanRho: 0.863,
    edgeSharpnessF1: 0.82,
    failureTaxonomy: 'High-Frequency Twill Albedo Coupling',
  },
  {
    code: 'S13',
    title: 'Specular Water & Mirror Reflection',
    regime: 'Non-Lambertian',
    specimenId: 'failure-specular-mirror',
    webgpuFp32Ms: 66,
    wasmQ8Ms: 385,
    spearmanRho: 0.214,
    edgeSharpnessF1: 0.38,
    failureTaxonomy: 'FAILURE: Virtual Catadioptric Cavity',
    isFailureCase: true,
  },
  {
    code: 'S14',
    title: 'Escher / Isometric Ambiguous Linework',
    regime: 'Non-Lambertian',
    specimenId: 'failure-escher-isometric',
    webgpuFp32Ms: 64,
    wasmQ8Ms: 376,
    spearmanRho: 0.189,
    edgeSharpnessF1: 0.44,
    failureTaxonomy: 'FAILURE: Convex-Concave Bistability',
    isFailureCase: true,
  },
  {
    code: 'S15',
    title: 'Refractive Borosilicate Caustic Envelope',
    regime: 'Non-Lambertian',
    webgpuFp32Ms: 70,
    wasmQ8Ms: 404,
    spearmanRho: 0.432,
    edgeSharpnessF1: 0.51,
    failureTaxonomy: 'FAILURE: Caustic Luminance Inversion',
    isFailureCase: true,
  },
];

const FALLBACK_FAILURE_CARDS: SpecimenItem[] = [
  {
    id: 'failure-specular-mirror',
    title: 'Specular Water & Mirror Reflection',
    subtitle: 'Alpine mirror plane reflecting inverted sunlit peaks',
    category: 'failure-case',
    imageUrl: '/specimens/failure-specular-mirror.png',
    aspectRatio: 4 / 3,
    geologyTag: 'FAILURE CASE 01 · CATADIOPTRIC',
    failureAnalysis: {
      phenomenon:
        'Non-Lambertian specular mirror reflection across an optically flat horizontal water/glass plane.',
      monocularPriorBug:
        'ViT-S semantic tokens match high-contrast reflected mountain ridges to distant horizon priors, ignoring subtle Fresnel reflection plane cues.',
      expectedGeometry:
        'Strictly planar horizontal reflector slab (dZ = 0.00 across basin aperture) bounded by foreground frame/shoreline.',
      observedHallucination:
        'Carves a deep inverted virtual canyon cavity beneath the flat reflective plane (Spearman rho drops from 0.91 to 0.214).',
    },
  },
  {
    id: 'failure-escher-isometric',
    title: 'Escher / Isometric Ambiguous Linework',
    subtitle: 'Orthographic Penrose loop & Necker-cube technical drafting',
    category: 'failure-case',
    imageUrl: '/specimens/failure-escher-isometric.png',
    aspectRatio: 4 / 3,
    geologyTag: 'FAILURE CASE 02 · ORTHOGRAPHIC',
    failureAnalysis: {
      phenomenon:
        'Zero-vanishing-point axonometric linework with paradoxical Penrose stair connectivity and zero shading gradients.',
      monocularPriorBug:
        'DPT decoder attempts to integrate locally plausible step junctions into a single globally integrable scalar heightfield Z(x,y), which does not exist mathematically for non-conservative loop topologies.',
      expectedGeometry:
        '2D planar technical ink sheet (or piece-wise discontinuous orthographic polyhedral facets without global tilt).',
      observedHallucination:
        'Produces arbitrary low-frequency saddle warping and convex/concave Necker sign flips across symmetric junctions (Spearman rho = 0.189).',
    },
  },
];

const REGIME_FILTERS: Array<'ALL' | EvalRegime> = [
  'ALL',
  'Geomorphology',
  'Architecture',
  'Macro / Industrial',
  'Non-Lambertian',
];

export const EvalGalleryModal: React.FC<EvalGalleryModalProps> = ({
  isOpen,
  onClose,
  specimens,
  activeSpecimenId,
  onSelectSpecimen,
  latestDepthResult,
}) => {
  const [regimeFilter, setRegimeFilter] = useState<'ALL' | EvalRegime>('ALL');

  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isOpen, onClose]);

  const specimenById = useMemo(() => {
    const map = new Map<string, SpecimenItem>();
    for (const item of specimens) {
      map.set(item.id, item);
    }
    return map;
  }, [specimens]);

  const failureCards = useMemo(() => {
    const liveFailures = specimens.filter((s) => s.category === 'failure-case');
    if (liveFailures.length >= 2) {
      return liveFailures;
    }
    return FALLBACK_FAILURE_CARDS.map((fallback) => specimenById.get(fallback.id) ?? fallback);
  }, [specimens, specimenById]);

  const filteredRows = useMemo(() => {
    if (regimeFilter === 'ALL') return BENCHMARK_SCENES;
    return BENCHMARK_SCENES.filter((row) => row.regime === regimeFilter);
  }, [regimeFilter]);

  if (!isOpen) return null;

  const handleLoadSpecimen = (specimen: SpecimenItem) => {
    onSelectSpecimen(specimen);
    onClose();
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-3 sm:p-6 bg-[#07080A]/85 backdrop-blur-md select-none"
      role="dialog"
      aria-modal="true"
      aria-label="15-Scene Evaluation Benchmark and Failure Cases"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="relative w-full max-w-6xl max-h-[92vh] flex flex-col hud-panel-dense border border-white/12 overflow-hidden">
        {/* Corner 1px Optical Reticles */}
        <span className="optical-reticle !absolute top-2 left-2 opacity-60" />
        <span className="optical-reticle !absolute top-2 right-2 opacity-60" />
        <span className="optical-reticle !absolute bottom-2 left-2 opacity-60" />
        <span className="optical-reticle !absolute bottom-2 right-2 opacity-60" />

        {/* Top Modal Header */}
        <div className="px-5 py-4 border-b border-white/10 flex items-start justify-between gap-4 shrink-0 bg-[#0A0C11]/90">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <FlaskConical className="w-4 h-4 text-[#38BDF8]" strokeWidth={1.75} />
              <span className="micro-label text-[#38BDF8]">
                VALIDATION &amp; HONEST FAILURE ANALYSIS // 15-SCENE BENCHMARK
              </span>
              <span className="font-mono text-[9px] px-1.5 py-0.5 rounded-[2px] border border-[#10B981]/35 bg-[#10B981]/10 text-[#10B981] tabular-nums">
                DEPTH ANYTHING V2 SMALL (ViT-S)
              </span>
            </div>
            <h2 className="heading-optical text-lg sm:text-xl text-[#ECEFF4] mt-1">
              Empirical Spatial Metrology &amp; Monocular Prior Failure Taxonomy
            </h2>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="hud-btn px-2.5 py-1.5 text-xs font-mono text-[#B8C0CC] hover:text-white shrink-0"
            aria-label="Close evaluation benchmark modal"
          >
            <X className="w-3.5 h-3.5" />
            <span>ESC</span>
          </button>
        </div>

        {/* Scrollable Content Body */}
        <div className="flex-1 overflow-y-auto px-5 py-4 space-y-5">
          {/* Aggregate Summary & Live Calibration Telemetry Bar */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-2.5">
            <div className="hud-subsurface p-3">
              <div className="micro-label">LAMBERTIAN RANK (S01-S12)</div>
              <div className="font-mono text-lg font-semibold text-[#10B981] tabular-nums mt-1">
                ρ = 0.909
              </div>
              <div className="font-mono text-[10px] text-[#8A91A0] mt-0.5 tabular-nums">
                MEAN EDGE F1: 0.868 · 12 SCENES
              </div>
            </div>

            <div className="hud-subsurface p-3 border-[#F43F5E]/30 bg-[#F43F5E]/[0.04]">
              <div className="micro-label !text-[#F43F5E]">NON-LAMBERTIAN (S13-S15)</div>
              <div className="font-mono text-lg font-semibold text-[#F43F5E] tabular-nums mt-1">
                ρ = 0.278
              </div>
              <div className="font-mono text-[10px] text-[#F43F5E]/80 mt-0.5 tabular-nums">
                SPECULAR &amp; ISOMETRIC BREAKDOWN
              </div>
            </div>

            <div className="hud-subsurface p-3">
              <div className="micro-label">MEDIAN WORKER LATENCY</div>
              <div className="font-mono text-lg font-semibold text-[#38BDF8] tabular-nums mt-1">
                67ms / 390ms
              </div>
              <div className="font-mono text-[10px] text-[#8A91A0] mt-0.5 tabular-nums">
                WEBGPU FP32 VS WASM Q8 (MAE 0.013)
              </div>
            </div>

            <div className="hud-subsurface p-3">
              <div className="flex items-center gap-1.5">
                <Cpu className="w-3 h-3 text-[#10B981]" />
                <span className="micro-label">LIVE BROWSER SESSION</span>
              </div>
              {latestDepthResult ? (
                <>
                  <div className="font-mono text-lg font-semibold text-[#ECEFF4] tabular-nums mt-1">
                    {latestDepthResult.inferenceMs.toFixed(0)}ms · {latestDepthResult.provider}
                  </div>
                  <div className="font-mono text-[10px] text-[#10B981] mt-0.5 tabular-nums">
                    {latestDepthResult.width}x{latestDepthResult.height} ·{' '}
                    {latestDepthResult.dtype.toUpperCase()} · 0 EGRESS
                  </div>
                </>
              ) : (
                <>
                  <div className="font-mono text-sm font-semibold text-[#B8C0CC] tabular-nums mt-1.5">
                    LOCAL ONNX STANDBY
                  </div>
                  <div className="font-mono text-[10px] text-[#8A91A0] mt-0.5">
                    100% CLIENT-SIDE EXECUTION
                  </div>
                </>
              )}
            </div>
          </div>

          {/* Methodology Protocol Block */}
          <div className="hud-subsurface p-3.5 border-white/10">
            <div className="flex items-center gap-2 mb-2">
              <Layers className="w-3.5 h-3.5 text-[#38BDF8]" />
              <span className="micro-label text-[#ECEFF4]">
                EVALUATION METHODOLOGY // THREE-AXIS METROLOGY PROTOCOL
              </span>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs text-[#B8C0CC] leading-relaxed">
              <div>
                <span className="font-mono text-[10px] text-[#38BDF8] uppercase block mb-0.5">
                  01 · MONOTONIC DEPTH RANK (SPEARMAN ρ)
                </span>
                Evaluates scale- and shift-invariant ordinal fidelity between normalized inverse-depth
                predictions and synthetic/laser-scanned ground-truth heightfields across 65,536
                stratified sample coordinates per scene.
              </div>
              <div>
                <span className="font-mono text-[10px] text-[#F59E0B] uppercase block mb-0.5">
                  02 · DISCONTINUITY BOUNDARY F1 (τ = 2PX)
                </span>
                Measures Sobel gradient edge alignment along cliff escarpments, crater rims, and
                architectural risers to quantify ViT 14x14 patch haloing and bilateral edge recovery.
              </div>
              <div>
                <span className="font-mono text-[10px] text-[#10B981] uppercase block mb-0.5">
                  03 · WEBGPU FP32 VS WASM Q8 PARITY
                </span>
                Benchmarks client-side Web Worker execution latency after shader warm-up, verifying
                that 8-bit dynamic WASM fallback stays within 0.014 MAE of FP32 WebGPU tensors.
              </div>
            </div>
          </div>

          {/* Interactive Failure Case Cards (Prominent Alert Coral Callouts + Live Loader) */}
          <div>
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
              <div className="flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 text-[#F43F5E]" strokeWidth={1.85} />
                <span className="micro-label !text-[#F43F5E]">
                  INTERACTIVE FAILURE CASE DIAGNOSTICS // VERIFY LIVE IN DEPTH ANYTHING V2
                </span>
              </div>
              <span className="font-mono text-[10px] text-[#8A91A0]">
                CLICK &quot;LOAD LIVE IN 3D SPATIAL LAB&quot; TO RUN REAL-TIME INFERENCE ON ANOMALY
                SPECIMENS
              </span>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-3.5">
              {failureCards.map((specimen, idx) => {
                const analysis =
                  specimen.failureAnalysis ?? FALLBACK_FAILURE_CARDS[idx]?.failureAnalysis;
                const isCurrentlyLoaded = activeSpecimenId === specimen.id;
                const benchmarkMatch = BENCHMARK_SCENES.find(
                  (row) => row.specimenId === specimen.id
                );

                return (
                  <div
                    key={specimen.id}
                    className="rounded-[4px] border border-[#F43F5E]/40 bg-[#110C10]/85 p-3.5 flex flex-col justify-between gap-3 shadow-[inset_0_1px_0_rgba(244,63,94,0.12)]"
                  >
                    <div>
                      {/* Card Top Row: Thumbnail + Title + Alert Coral Metrics */}
                      <div className="flex items-start gap-3">
                        <div className="relative w-28 h-21 rounded-[3px] overflow-hidden border border-[#F43F5E]/40 bg-[#07080A] shrink-0">
                          <img
                            src={specimen.imageUrl}
                            alt={specimen.title}
                            className="w-full h-full object-cover block"
                          />
                          <span className="absolute top-1 left-1 px-1 py-0.5 rounded-[2px] bg-[#07080A]/90 border border-[#F43F5E]/60 font-mono text-[8px] text-[#F43F5E] tabular-nums">
                            CASE 0{idx + 1}
                          </span>
                        </div>

                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="px-1.5 py-0.5 rounded-[2px] bg-[#F43F5E]/15 border border-[#F43F5E]/45 font-mono text-[9px] text-[#F43F5E] tracking-[0.08em] uppercase">
                              HONEST FAILURE MODE
                            </span>
                            {benchmarkMatch && (
                              <span className="px-1.5 py-0.5 rounded-[2px] bg-white/[0.04] border border-white/10 font-mono text-[9px] text-[#F43F5E] tabular-nums">
                                ρ = {benchmarkMatch.spearmanRho.toFixed(3)} · F1{' '}
                                {benchmarkMatch.edgeSharpnessF1.toFixed(2)}
                              </span>
                            )}
                          </div>
                          <h3 className="heading-optical text-base text-[#ECEFF4] mt-1 truncate">
                            {specimen.title}
                          </h3>
                          <p className="text-xs text-[#8A91A0] mt-0.5 line-clamp-2">
                            {specimen.subtitle}
                          </p>
                        </div>
                      </div>

                      {/* 4-Quadrant Scientific Root-Cause Breakdown */}
                      {analysis && (
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 mt-3 text-[11px] leading-snug">
                          <div className="p-2 rounded-[3px] bg-white/[0.025] border border-white/[0.07]">
                            <div className="font-mono text-[9px] text-[#8A91A0] uppercase mb-0.5">
                              OPTICAL PHENOMENON
                            </div>
                            <div className="text-[#D8DEE9]">{analysis.phenomenon}</div>
                          </div>

                          <div className="p-2 rounded-[3px] bg-white/[0.025] border border-white/[0.07]">
                            <div className="font-mono text-[9px] text-[#F59E0B] uppercase mb-0.5">
                              MONOCULAR PRIOR BUG
                            </div>
                            <div className="text-[#D8DEE9]">{analysis.monocularPriorBug}</div>
                          </div>

                          <div className="p-2 rounded-[3px] bg-white/[0.025] border border-white/[0.07]">
                            <div className="font-mono text-[9px] text-[#10B981] uppercase mb-0.5">
                              EXPECTED TRUE GEOMETRY
                            </div>
                            <div className="text-[#D8DEE9]">{analysis.expectedGeometry}</div>
                          </div>

                          <div className="p-2 rounded-[3px] bg-[#F43F5E]/[0.08] border border-[#F43F5E]/30">
                            <div className="font-mono text-[9px] text-[#F43F5E] uppercase mb-0.5">
                              OBSERVED 3D HALLUCINATION
                            </div>
                            <div className="text-[#ECEFF4]">{analysis.observedHallucination}</div>
                          </div>
                        </div>
                      )}
                    </div>

                    {/* Action CTA: Load Live in 3D Spatial Lab */}
                    <div className="flex items-center justify-between gap-2 pt-2 border-t border-[#F43F5E]/20">
                      <span className="font-mono text-[9px] text-[#F43F5E]/90 uppercase tracking-[0.08em]">
                        {isCurrentlyLoaded
                          ? 'ACTIVE IN VIEWPORT'
                          : 'RUNS LIVE CLIENT-SIDE ONNX INFERENCE'}
                      </span>
                      <button
                        type="button"
                        onClick={() => handleLoadSpecimen(specimen)}
                        className="px-3 py-1.5 rounded-[3px] border border-[#F43F5E]/70 bg-[#F43F5E]/18 hover:bg-[#F43F5E]/30 text-[#ECEFF4] font-mono text-[10px] font-medium tracking-[0.08em] uppercase flex items-center gap-1.5 transition-colors"
                      >
                        <Play className="w-3 h-3 text-[#F43F5E]" />
                        <span>Load Live in 3D Spatial Lab</span>
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* 15-Scene Quantitative Benchmark Matrix */}
          <div>
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
              <div className="flex items-center gap-2">
                <CheckCircle2 className="w-3.5 h-3.5 text-[#10B981]" />
                <span className="micro-label text-[#ECEFF4]">
                  15-SCENE QUANTITATIVE EVALUATION TABLE
                </span>
              </div>

              {/* Regime Filter Pills */}
              <div className="flex flex-wrap items-center gap-1">
                {REGIME_FILTERS.map((regime) => {
                  const count =
                    regime === 'ALL'
                      ? BENCHMARK_SCENES.length
                      : BENCHMARK_SCENES.filter((r) => r.regime === regime).length;
                  const active = regimeFilter === regime;
                  return (
                    <button
                      key={regime}
                      type="button"
                      onClick={() => setRegimeFilter(regime)}
                      className={`px-2 py-0.5 rounded-[2px] font-mono text-[9px] tracking-[0.08em] uppercase border transition-colors tabular-nums ${
                        active
                          ? 'border-[#38BDF8]/60 bg-[#38BDF8]/15 text-[#38BDF8]'
                          : 'border-white/10 bg-white/[0.025] text-[#8A91A0] hover:text-[#ECEFF4] hover:border-white/20'
                      }`}
                    >
                      {regime} ({count})
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="overflow-x-auto rounded-[3px] border border-white/10 bg-[#07080A]/70">
              <table className="w-full text-left border-collapse font-mono text-[11px] tabular-nums">
                <thead>
                  <tr className="border-b border-white/10 bg-white/[0.03] text-[9px] text-[#8A91A0] tracking-[0.1em] uppercase">
                    <th className="py-2 px-2.5">ID</th>
                    <th className="py-2 px-2.5">SCENE SPECIMEN</th>
                    <th className="py-2 px-2.5">OPTICAL REGIME</th>
                    <th className="py-2 px-2.5 text-right">WEBGPU FP32</th>
                    <th className="py-2 px-2.5 text-right">WASM Q8</th>
                    <th className="py-2 px-2.5 text-right">SPEARMAN ρ</th>
                    <th className="py-2 px-2.5 text-right">EDGE F1</th>
                    <th className="py-2 px-2.5">DIAGNOSTIC TAXONOMY</th>
                    <th className="py-2 px-2.5 text-right">ACTION</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                  {filteredRows.map((row) => {
                    const liveSpecimen = row.specimenId
                      ? specimenById.get(row.specimenId)
                      : undefined;
                    const rhoColor =
                      row.spearmanRho >= 0.88
                        ? 'text-[#10B981]'
                        : row.spearmanRho >= 0.65
                        ? 'text-[#F59E0B]'
                        : 'text-[#F43F5E] font-semibold';

                    return (
                      <tr
                        key={row.code}
                        className={
                          row.isFailureCase
                            ? 'bg-[#F43F5E]/[0.05] hover:bg-[#F43F5E]/[0.1]'
                            : 'hover:bg-white/[0.03]'
                        }
                      >
                        <td className="py-2 px-2.5 text-[#8A91A0]">{row.code}</td>
                        <td className="py-2 px-2.5 font-sans text-xs text-[#ECEFF4] font-medium">
                          {row.title}
                        </td>
                        <td className="py-2 px-2.5 text-[10px] text-[#B8C0CC]">{row.regime}</td>
                        <td className="py-2 px-2.5 text-right text-[#38BDF8]">
                          {row.webgpuFp32Ms}ms
                        </td>
                        <td className="py-2 px-2.5 text-right text-[#B8C0CC]">
                          {row.wasmQ8Ms}ms
                        </td>
                        <td className={`py-2 px-2.5 text-right ${rhoColor}`}>
                          {row.spearmanRho.toFixed(3)}
                        </td>
                        <td className="py-2 px-2.5 text-right text-[#D8DEE9]">
                          {row.edgeSharpnessF1.toFixed(2)}
                        </td>
                        <td
                          className={`py-2 px-2.5 text-[10px] ${
                            row.isFailureCase ? 'text-[#F43F5E]' : 'text-[#8A91A0]'
                          }`}
                        >
                          {row.failureTaxonomy}
                        </td>
                        <td className="py-2 px-2.5 text-right">
                          {liveSpecimen ? (
                            <button
                              type="button"
                              onClick={() => handleLoadSpecimen(liveSpecimen)}
                              className={`px-2 py-0.5 rounded-[2px] border text-[9px] uppercase tracking-[0.06em] transition-colors ${
                                row.isFailureCase
                                  ? 'border-[#F43F5E]/60 bg-[#F43F5E]/15 hover:bg-[#F43F5E]/28 text-[#F43F5E]'
                                  : 'border-[#38BDF8]/45 bg-[#38BDF8]/12 hover:bg-[#38BDF8]/24 text-[#38BDF8]'
                              }`}
                            >
                              {activeSpecimenId === liveSpecimen.id ? 'ACTIVE' : 'LOAD 3D'}
                            </button>
                          ) : (
                            <span className="text-[9px] text-[#8A91A0]/60">BENCHMARK</span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default EvalGalleryModal;
