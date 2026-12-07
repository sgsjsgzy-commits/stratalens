import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Box,
  Crosshair,
  Download,
  FlaskConical,
  Image as ImageIcon,
  Layers,
  RefreshCw,
  RotateCcw,
  ScanLine,
  ShieldCheck,
  Sliders,
  Upload,
} from 'lucide-react';
import type {
  NormalizedPoint,
  RenderMode,
  SmoothingMode,
  SpecimenItem,
  SunVector,
  Viewport3DHandle,
} from './types/spatial';
import { SPECIMENS, createUploadedSpecimen } from './lib/specimens';
import { exportBinarySTL, exportDepthPNG } from './lib/exporters';
import { useDepthEngine } from './hooks/useDepthEngine';
import { Viewport3D } from './components/Viewport3D';
import { PolarSunDial } from './components/PolarSunDial';
import { ElevationProfiler } from './components/ElevationProfiler';
import { EvalGalleryModal } from './components/EvalGalleryModal';
import { PromoVideoDirector } from './components/PromoVideoDirector';

const SHADER_MODES: ReadonlyArray<{
  id: RenderMode;
  code: string;
  label: string;
  detail: string;
}> = [
  {
    id: 'lit-relief',
    code: '01',
    label: '01 · LIT RELIEF',
    detail: 'Raking ray-marched shadows + normal perturbation',
  },
  {
    id: 'hypsometric',
    code: '02',
    label: '02 · HYPSOMETRIC',
    detail: 'Turbo elevation colormap + analytical hillshade',
  },
  {
    id: 'topo-isolines',
    code: '03',
    label: '03 · TOPO ISOLINES',
    detail: 'Screen-space fwidth() anti-aliased contours',
  },
  {
    id: 'point-matrix',
    code: '04',
    label: '04 · POINT MATRIX',
    detail: 'Displaced 3D LiDAR point cloud lattice',
  },
];

const SMOOTHING_OPTIONS: ReadonlyArray<{
  id: SmoothingMode;
  label: string;
}> = [
  { id: 'none', label: 'NONE' },
  { id: 'gaussian', label: 'GAUSSIAN' },
  { id: 'bilateral', label: 'BILATERAL' },
];

const FALLBACK_SPECIMEN: SpecimenItem = {
  id: 'canyon-strata',
  title: 'Canyon Strata & Escarpment',
  subtitle: 'Multi-banded sedimentary cliffs & eroded gorge',
  category: 'flagship',
  imageUrl: '/specimens/canyon-strata.png',
  aspectRatio: 4 / 3,
  geologyTag: 'SEDIMENTARY ESCARPMENT',
};

function formatBytesToMB(bytes?: number): string | null {
  if (typeof bytes !== 'number' || !Number.isFinite(bytes) || bytes <= 0) {
    return null;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)}MB`;
}

export const App: React.FC = () => {
  const viewportRef = useRef<Viewport3DHandle>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const dragDepthRef = useRef<number>(0);

  const [uploadedSpecimens, setUploadedSpecimens] = useState<SpecimenItem[]>([]);
  const allSpecimens = useMemo<SpecimenItem[]>(() => {
    const base = SPECIMENS.length > 0 ? SPECIMENS : [FALLBACK_SPECIMEN];
    return [...base, ...uploadedSpecimens];
  }, [uploadedSpecimens]);

  const [activeSpecimen, setActiveSpecimen] = useState<SpecimenItem>(
    () => SPECIMENS[0] ?? FALLBACK_SPECIMEN
  );
  const [renderMode, setRenderMode] = useState<RenderMode>('lit-relief');
  const [reliefScale, setReliefScale] = useState<number>(0.38);
  const [contourDensity, setContourDensity] = useState<number>(28);
  const [sunVector, setSunVector] = useState<SunVector>({
    azimuthDeg: 315,
    elevationDeg: 32,
  });

  const [transectActive, setTransectActive] = useState<boolean>(false);
  const [pointA, setPointA] = useState<NormalizedPoint>({ x: 0.18, y: 0.64 });
  const [pointB, setPointB] = useState<NormalizedPoint>({ x: 0.82, y: 0.34 });

  const [isEvalModalOpen, setIsEvalModalOpen] = useState<boolean>(false);
  const [isDragOver, setIsDragOver] = useState<boolean>(false);
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [viewportFps, setViewportFps] = useState<number>(60);

  const {
    depthResult,
    isInferring,
    provider,
    progress,
    smoothing,
    setSmoothing,
    error,
    fps,
    runInference,
    getCachedDepth,
  } = useDepthEngine();

  // Auto-run local Depth Anything V2 inference whenever active specimen changes
  useEffect(() => {
    void runInference(activeSpecimen).catch(() => {
      // Error message is surfaced via useDepthEngine().error
    });
  }, [activeSpecimen, runInference]);

  const handleSelectSpecimen = useCallback((specimen: SpecimenItem) => {
    setUploadError(null);
    setActiveSpecimen(specimen);
  }, []);

  const handleSelectFromEvalModal = useCallback((specimen: SpecimenItem) => {
    setUploadError(null);
    setActiveSpecimen(specimen);
    setIsEvalModalOpen(false);
  }, []);

  const handleToggleTransect = useCallback(() => {
    setTransectActive((prev) => !prev);
  }, []);

  const handleDirectorTransect = useCallback(
    (active: boolean, nextA?: NormalizedPoint, nextB?: NormalizedPoint) => {
      setTransectActive(active);
      if (nextA) setPointA(nextA);
      if (nextB) setPointB(nextB);
    },
    []
  );

  const handleFpsUpdate = useCallback((measuredFps: number) => {
    if (Number.isFinite(measuredFps) && measuredFps > 0) {
      setViewportFps(Math.round(measuredFps));
    }
  }, []);

  const processUploadedFile = useCallback(async (file: File) => {
    setUploadError(null);
    const validMime = ['image/jpeg', 'image/png', 'image/webp'].includes(file.type);
    const validExt = /\.(jpe?g|png|webp)$/i.test(file.name);
    if (!validMime && !validExt) {
      setUploadError('Unsupported file format. Load a JPG, PNG, or WebP image.');
      return;
    }

    try {
      setIsUploading(true);
      const created = await createUploadedSpecimen(file);
      setUploadedSpecimens((prev) => [...prev, created]);
      setActiveSpecimen(created);
    } catch (err) {
      setUploadError(
        err instanceof Error ? err.message : 'Unable to decode uploaded specimen image.'
      );
    } finally {
      setIsUploading(false);
    }
  }, []);

  const handleFileInputChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      if (file) {
        void processUploadedFile(file);
      }
      e.target.value = '';
    },
    [processUploadedFile]
  );

  const handleDragEnter = useCallback((e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    dragDepthRef.current += 1;
    if (e.dataTransfer.types.includes('Files')) {
      setIsDragOver(true);
    }
  }, []);

  const handleDragOver = useCallback((e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    e.dataTransfer.dropEffect = 'copy';
  }, []);

  const handleDragLeave = useCallback((e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
    if (dragDepthRef.current === 0) {
      setIsDragOver(false);
    }
  }, []);

  const handleDrop = useCallback(
    (e: React.DragEvent<HTMLDivElement>) => {
      e.preventDefault();
      e.stopPropagation();
      dragDepthRef.current = 0;
      setIsDragOver(false);
      const file = e.dataTransfer.files?.[0];
      if (file) {
        void processUploadedFile(file);
      }
    },
    [processUploadedFile]
  );

  const handleExportSTL = useCallback(() => {
    if (!depthResult) return;
    exportBinarySTL(depthResult, reliefScale, activeSpecimen.aspectRatio);
  }, [depthResult, reliefScale, activeSpecimen.aspectRatio]);

  const handleExportPNG = useCallback(() => {
    if (!depthResult) return;
    exportDepthPNG(depthResult);
  }, [depthResult]);

  const liveFps = viewportFps > 0 ? viewportFps : fps > 0 ? Math.round(fps) : 60;
  const isDownloadingModel =
    progress.status === 'downloading' || progress.status === 'loading';
  const loadedMB = formatBytesToMB(progress.loadedBytes);
  const totalMB = formatBytesToMB(progress.totalBytes);
  const reliefPct = Math.min(100, Math.max(0, (reliefScale / 0.85) * 100));
  const contourPct = Math.min(100, Math.max(0, ((contourDensity - 10) / 50) * 100));

  const flagshipSpecimens = useMemo(
    () => allSpecimens.filter((s) => s.category === 'flagship'),
    [allSpecimens]
  );
  const failureSpecimens = useMemo(
    () => allSpecimens.filter((s) => s.category === 'failure-case'),
    [allSpecimens]
  );

  return (
    <div
      className="canvas-void relative w-screen h-screen overflow-hidden select-none text-[#ECEFF4]"
      onDragEnter={handleDragEnter}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      {/* Hidden File Picker Input */}
      <input
        ref={fileInputRef}
        id="input-upload-specimen"
        type="file"
        accept="image/jpeg,image/png,image/webp,.jpg,.jpeg,.png,.webp"
        onChange={handleFileInputChange}
        className="hidden"
      />

      {/* Full-Bleed 3D Optical Viewport */}
      <main className="absolute inset-0 z-0">
        <Viewport3D
          ref={viewportRef}
          specimen={activeSpecimen}
          depthResult={depthResult}
          isInferring={isInferring}
          renderMode={renderMode}
          reliefScale={reliefScale}
          contourDensity={contourDensity}
          sunVector={sunVector}
          transectActive={transectActive}
          pointA={pointA}
          pointB={pointB}
          onChangePointA={setPointA}
          onChangePointB={setPointB}
          onFpsUpdate={handleFpsUpdate}
        />
      </main>

      {/* Subtle Radial Edge Vignette & Precision 1px Optical Corner Reticles */}
      <div className="optical-vignette pointer-events-none absolute inset-0 z-10" />
      <div className="pointer-events-none absolute inset-0 z-10">
        <div className="optical-reticle !fixed top-[68px] left-[18px] lg:left-[302px]" />
        <div className="optical-reticle !fixed top-[68px] right-[18px] lg:right-[288px]" />
        <div className="optical-reticle !fixed bottom-[22px] left-[18px] lg:left-[302px]" />
        <div className="optical-reticle !fixed bottom-[22px] right-[18px] lg:right-[288px]" />

        {/* Subtle Center-Edge Aperture Calibration Hairlines */}
        <div className="hidden lg:block fixed top-[73px] left-1/2 -translate-x-1/2 w-8 h-[1px] bg-white/15" />
        <div className="hidden lg:block fixed top-[70px] left-1/2 -translate-x-1/2 w-[1px] h-2 bg-white/20" />
      </div>

      {/* TOP COMMAND HEADER HUD */}
      <header className="hud-panel fixed top-3 left-3 right-3 z-30 flex flex-wrap items-center justify-between gap-2.5 px-3.5 py-2">
        {/* Left: Brand Identity + Live Hardware Telemetry Pill */}
        <div className="flex flex-wrap items-center gap-3 min-w-0">
          <div className="flex items-center gap-2.5 pr-3 border-r border-white/[0.08]">
            <div className="relative flex h-7 w-7 items-center justify-center rounded-[3px] border border-white/15 bg-[#07080A]">
              <Crosshair className="h-3.5 w-3.5 text-[#38BDF8]" strokeWidth={1.75} />
              <span className="absolute -top-[1px] -right-[1px] h-1.5 w-1.5 bg-[#10B981]" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="heading-optical text-[14px] font-semibold tracking-[-0.02em] text-[#ECEFF4] leading-none">
                  STRATALENS
                </h1>
                <span className="mono-telemetry rounded-[2px] border border-white/10 bg-white/[0.04] px-1.5 py-[1px] text-[9px] tracking-[0.12em] text-[#8A91A0]">
                  v2.5D
                </span>
              </div>
              <p className="micro-label mt-0.5 !text-[9px] text-[#8A91A0]">
                WEBGPU AI SPATIAL METROLOGY LAB
              </p>
            </div>
          </div>

          {/* Hardware & Model Telemetry Lock Pill */}
          <div
            id="hardware-telemetry-pill"
            className="flex flex-wrap items-center gap-2 rounded-[3px] border border-white/[0.08] bg-[#07080A]/80 px-2.5 py-1 mono-telemetry text-[11px]"
          >
            {/* Execution Provider Badge */}
            <span
              className={`inline-flex items-center gap-1.5 font-medium ${
                provider === 'WebGPU'
                  ? 'text-[#10B981]'
                  : provider === 'WASM'
                    ? 'text-[#F59E0B]'
                    : 'text-[#38BDF8]'
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  provider === 'WebGPU'
                    ? 'bg-[#10B981] shadow-[0_0_8px_#10B981]'
                    : provider === 'WASM'
                      ? 'bg-[#F59E0B] shadow-[0_0_8px_#F59E0B]'
                      : 'bg-[#38BDF8] animate-pulse'
                }`}
              />
              {provider === 'WebGPU'
                ? 'ONNX WEBGPU · FP32'
                : provider === 'WASM'
                  ? 'ONNX WASM · Q8'
                  : 'PROBING GPU'}
            </span>

            <span className="text-white/15">|</span>
            <span className="text-[#B8C0CC] hidden sm:inline">DEPTH ANYTHING V2</span>

            {/* Download Progress Inline Bar (when downloading/loading weights) */}
            {isDownloadingModel && (
              <>
                <span className="text-white/15">|</span>
                <div className="flex items-center gap-2">
                  <div className="h-1.5 w-20 overflow-hidden rounded-[1px] bg-white/10">
                    <div
                      className="h-full bg-[#38BDF8] transition-all duration-150"
                      style={{
                        width: `${Math.min(100, Math.max(4, progress.progress))}%`,
                      }}
                    />
                  </div>
                  <span className="text-[10px] text-[#38BDF8]">
                    {Math.round(progress.progress)}%
                    {loadedMB && totalMB ? ` (${loadedMB}/${totalMB})` : ''}
                  </span>
                </div>
              </>
            )}

            {/* Tensor Dimensions & Inference Latency */}
            <span className="text-white/15">|</span>
            <span className="text-[#ECEFF4]">
              {depthResult ? `${depthResult.width}x${depthResult.height}` : '--x--'}
            </span>

            <span className="text-white/15">|</span>
            <span className={isInferring ? 'text-[#38BDF8]' : 'text-[#ECEFF4]'}>
              {isInferring
                ? 'SCANNING...'
                : depthResult
                  ? `${Math.round(depthResult.inferenceMs)}ms`
                  : '--ms'}
            </span>

            {/* Live Render FPS */}
            <span className="text-white/15 hidden md:inline">|</span>
            <span className="text-[#B8C0CC] hidden md:inline-flex items-center gap-1">
              <Activity className="h-3 w-3 text-[#10B981]" />
              {liveFps} FPS
            </span>

            {/* Zero API Keys Privacy Guarantee */}
            <span className="text-white/15 hidden xl:inline">|</span>
            <span className="hidden xl:inline-flex items-center gap-1 text-[10px] tracking-[0.08em] text-[#10B981]">
              <ShieldCheck className="h-3 w-3" />
              0 API KEYS
            </span>
          </div>
        </div>

        {/* Right: Evaluation Benchmark Modal, Exporters, and 1-Click 1080p60 Promo Video Director */}
        <div className="flex flex-wrap items-center gap-2">
          <button
            id="btn-eval-gallery"
            type="button"
            onClick={() => setIsEvalModalOpen(true)}
            className="hud-btn px-2.5 py-1.5 text-[11px] font-medium"
            title="Inspect 5-Specimen Analytical Ground-Truth Benchmark & Honest Failure Cases"
          >
            <FlaskConical className="h-3.5 w-3.5 text-[#F43F5E]" />
            <span>Analytical Eval</span>
            <span className="mono-telemetry rounded-[2px] border border-[#F43F5E]/35 bg-[#F43F5E]/10 px-1 py-[1px] text-[9px] text-[#F43F5E]">
              5 SPECIMENS · 2 FAILURE CASES
            </span>
          </button>

          <div className="flex items-center gap-1 border-l border-r border-white/[0.08] px-2">
            <button
              id="btn-export-stl"
              type="button"
              onClick={handleExportSTL}
              disabled={!depthResult}
              className="hud-btn px-2.5 py-1.5 mono-telemetry text-[11px]"
              title="Export displaced 3D mesh as binary .STL"
            >
              <Box className="h-3.5 w-3.5 text-[#38BDF8]" />
              <span>.STL</span>
            </button>

            <button
              id="btn-export-png"
              type="button"
              onClick={handleExportPNG}
              disabled={!depthResult}
              className="hud-btn px-2.5 py-1.5 mono-telemetry text-[11px]"
              title="Export normalized 16/8-bit grayscale heightmap .PNG"
            >
              <Download className="h-3.5 w-3.5 text-[#38BDF8]" />
              <span>DEPTH .PNG</span>
            </button>
          </div>

          <PromoVideoDirector
            viewportRef={viewportRef}
            specimens={allSpecimens}
            activeSpecimen={activeSpecimen}
            depthResult={depthResult}
            provider={provider}
            runInference={runInference}
            getCachedDepth={getCachedDepth}
            onSelectSpecimen={handleSelectSpecimen}
            onChangeRenderMode={setRenderMode}
            onChangeReliefScale={setReliefScale}
            onChangeSunVector={setSunVector}
            onChangeTransect={handleDirectorTransect}
          />
        </div>
      </header>

      {/* NON-INTRUSIVE TOP-CENTER MODEL DOWNLOAD / ERROR TELEMETRY STRIP */}
      {(isDownloadingModel || error || uploadError) && (
        <div className="fixed top-[66px] left-1/2 -translate-x-1/2 z-30 w-[min(92vw,460px)] pointer-events-auto">
          {isDownloadingModel && (
            <div className="hud-panel-dense px-3.5 py-2.5 border-[#38BDF8]/30">
              <div className="flex items-center justify-between gap-3">
                <span className="micro-label !text-[#38BDF8] flex items-center gap-1.5">
                  <ScanLine className="h-3.5 w-3.5 animate-pulse" />
                  LOADING ONNX WEIGHTS IN BROWSER CACHE
                </span>
                <span className="mono-telemetry text-[11px] text-[#ECEFF4]">
                  {Math.round(progress.progress)}%
                </span>
              </div>
              <div className="mt-1.5 h-1 w-full overflow-hidden rounded-[1px] bg-white/10">
                <div
                  className="h-full bg-[#38BDF8] transition-all duration-150"
                  style={{ width: `${Math.min(100, Math.max(3, progress.progress))}%` }}
                />
              </div>
              <div className="mt-1 flex items-center justify-between mono-telemetry text-[10px] text-[#8A91A0]">
                <span className="truncate">{progress.file ?? progress.message}</span>
                {loadedMB && totalMB && (
                  <span className="shrink-0 ml-2">
                    {loadedMB} / {totalMB}
                  </span>
                )}
              </div>
            </div>
          )}

          {(error || uploadError) && (
            <div className="hud-panel-dense mt-1.5 flex items-center justify-between gap-3 px-3.5 py-2 border-[#F43F5E]/45">
              <div className="flex items-center gap-2 min-w-0">
                <AlertTriangle className="h-4 w-4 shrink-0 text-[#F43F5E]" />
                <span className="mono-telemetry text-[11px] text-[#F43F5E] truncate">
                  {uploadError ?? error}
                </span>
              </div>
              <button
                id="btn-retry-inference"
                type="button"
                onClick={() => {
                  setUploadError(null);
                  void runInference(activeSpecimen, { force: true }).catch(() => {});
                }}
                className="hud-btn shrink-0 px-2 py-1 mono-telemetry text-[10px] border-[#F43F5E]/40 text-[#ECEFF4]"
              >
                RETRY
              </button>
            </div>
          )}
        </div>
      )}

      {/* LEFT FLOATING HUD RAIL: SPECIMEN RACK, OPTICAL INTAKE & GLSL SHADER MATRIX */}
      <aside className="hud-panel fixed top-[68px] left-3 bottom-3 z-20 hidden md:flex w-[278px] flex-col overflow-hidden">
        <div className="flex-1 overflow-y-auto p-3 space-y-3.5">
          {/* Specimen Optical Intake (Upload / Drag & Drop) */}
          <section aria-label="Optical Specimen Intake">
            <div className="flex items-center justify-between mb-2">
              <span className="micro-label flex items-center gap-1.5">
                <ImageIcon className="h-3 w-3 text-[#38BDF8]" />
                SPECIMEN RACK
              </span>
              <span className="mono-telemetry text-[10px] text-[#8A91A0]">
                {allSpecimens.length} LOADED
              </span>
            </div>

            <button
              id="btn-upload-specimen"
              type="button"
              disabled={isUploading}
              onClick={() => fileInputRef.current?.click()}
              className="w-full rounded-[3px] border border-dashed border-white/15 bg-white/[0.02] hover:bg-[#38BDF8]/[0.06] hover:border-[#38BDF8]/45 px-3 py-2 text-left transition-colors group"
            >
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-2 text-[11px] font-medium text-[#ECEFF4] group-hover:text-white">
                  <Upload className="h-3.5 w-3.5 text-[#38BDF8]" />
                  {isUploading ? 'Decoding Specimen...' : 'Load Custom Photo'}
                </span>
                <span className="mono-telemetry text-[9px] tracking-[0.08em] text-[#8A91A0]">
                  JPG·PNG·WEBP
                </span>
              </div>
              <p className="mono-telemetry mt-0.5 text-[10px] text-[#8A91A0]">
                Drop file anywhere · 100% local inference
              </p>
            </button>
          </section>

          {/* Flagship Calibrated Specimens */}
          <section aria-label="Flagship Specimens">
            <div className="micro-label mb-1.5">CALIBRATED SPECIMENS</div>
            <div className="space-y-1.5">
              {flagshipSpecimens.map((item) => {
                const isActive = item.id === activeSpecimen.id;
                const isCached = Boolean(getCachedDepth(item.id));
                return (
                  <button
                    key={item.id}
                    id={`specimen-${item.id}`}
                    type="button"
                    onClick={() => handleSelectSpecimen(item)}
                    className={`w-full flex items-center gap-2.5 rounded-[3px] border p-1.5 text-left transition-all ${
                      isActive
                        ? 'border-[#38BDF8]/55 bg-[#38BDF8]/[0.09] shadow-[inset_2px_0_0_#38BDF8]'
                        : 'border-white/[0.06] bg-white/[0.02] hover:border-white/15 hover:bg-white/[0.045]'
                    }`}
                  >
                    <div className="relative h-10 w-13 shrink-0 overflow-hidden rounded-[2px] border border-white/10 bg-[#07080A]">
                      <img
                        src={item.imageUrl}
                        alt={item.title}
                        className="h-full w-full object-cover"
                        loading="lazy"
                      />
                      {isCached && (
                        <span
                          className="absolute bottom-0.5 right-0.5 h-1.5 w-1.5 rounded-full bg-[#10B981]"
                          title="Depth tensor cached"
                        />
                      )}
                    </div>
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-[12px] font-medium text-[#ECEFF4] leading-tight">
                        {item.title}
                      </div>
                      <div className="mt-0.5 flex items-center justify-between gap-1">
                        <span className="mono-telemetry truncate text-[9px] tracking-[0.08em] text-[#8A91A0] uppercase">
                          {item.geologyTag}
                        </span>
                        {isActive && isInferring && (
                          <span className="mono-telemetry text-[9px] text-[#38BDF8]">
                            SCAN
                          </span>
                        )}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          </section>

          {/* Honest Failure Case Specimens (Alert Coral Accent) */}
          {failureSpecimens.length > 0 && (
            <section aria-label="Optical Failure Cases">
              <div className="flex items-center justify-between mb-1.5">
                <span className="micro-label !text-[#F43F5E] flex items-center gap-1">
                  <AlertTriangle className="h-3 w-3" />
                  HONEST FAILURE CASES
                </span>
                <button
                  type="button"
                  onClick={() => setIsEvalModalOpen(true)}
                  className="mono-telemetry text-[9px] text-[#8A91A0] hover:text-[#ECEFF4] underline underline-offset-2"
                >
                  ANALYSIS
                </button>
              </div>
              <div className="space-y-1.5">
                {failureSpecimens.map((item) => {
                  const isActive = item.id === activeSpecimen.id;
                  return (
                    <button
                      key={item.id}
                      id={`specimen-${item.id}`}
                      type="button"
                      onClick={() => handleSelectSpecimen(item)}
                      className={`w-full flex items-center gap-2.5 rounded-[3px] border p-1.5 text-left transition-all ${
                        isActive
                          ? 'border-[#F43F5E]/60 bg-[#F43F5E]/[0.10] shadow-[inset_2px_0_0_#F43F5E]'
                          : 'border-[#F43F5E]/20 bg-[#F43F5E]/[0.03] hover:border-[#F43F5E]/40 hover:bg-[#F43F5E]/[0.06]'
                      }`}
                    >
                      <div className="relative h-10 w-13 shrink-0 overflow-hidden rounded-[2px] border border-[#F43F5E]/30 bg-[#07080A]">
                        <img
                          src={item.imageUrl}
                          alt={item.title}
                          className="h-full w-full object-cover"
                          loading="lazy"
                        />
                      </div>
                      <div className="min-w-0 flex-1">
                        <div className="truncate text-[12px] font-medium text-[#ECEFF4] leading-tight">
                          {item.title}
                        </div>
                        <div className="mt-0.5 flex items-center gap-1.5">
                          <span className="mono-telemetry rounded-[2px] bg-[#F43F5E]/15 px-1 py-[0.5px] text-[9px] text-[#F43F5E]">
                            PRIOR LIMIT
                          </span>
                          <span className="mono-telemetry truncate text-[9px] text-[#8A91A0]">
                            {item.geologyTag}
                          </span>
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>

              {/* Active Failure Case Diagnostic Callout */}
              {activeSpecimen.category === 'failure-case' &&
                activeSpecimen.failureAnalysis && (
                  <div className="mt-2 rounded-[3px] border border-[#F43F5E]/35 bg-[#F43F5E]/[0.06] p-2.5 space-y-1.5">
                    <div className="flex items-center justify-between">
                      <span className="mono-telemetry text-[9px] tracking-[0.1em] text-[#F43F5E] uppercase">
                        MONOCULAR PRIOR ANOMALY
                      </span>
                      <button
                        type="button"
                        onClick={() => setIsEvalModalOpen(true)}
                        className="mono-telemetry text-[9px] text-[#ECEFF4] hover:text-[#F43F5E]"
                      >
                        FULL REPORT -&gt;
                      </button>
                    </div>
                    <p className="text-[11px] leading-snug text-[#D8DEE9]">
                      {activeSpecimen.failureAnalysis.observedHallucination}
                    </p>
                  </div>
                )}
            </section>
          )}

          {/* 4-Mode Custom GLSL Shader Matrix */}
          <section aria-label="GLSL Shader Modes" className="pt-2 border-t border-white/[0.07]">
            <div className="flex items-center justify-between mb-2">
              <span className="micro-label flex items-center gap-1.5">
                <Layers className="h-3 w-3 text-[#38BDF8]" />
                GLSL SHADER PIPELINE
              </span>
              <span className="mono-telemetry text-[9px] text-[#8A91A0]">256x192 MESH</span>
            </div>
            <div className="space-y-1">
              {SHADER_MODES.map((mode) => {
                const active = renderMode === mode.id;
                return (
                  <button
                    key={mode.id}
                    id={`mode-${mode.id}`}
                    type="button"
                    onClick={() => setRenderMode(mode.id)}
                    className={`w-full rounded-[3px] border px-2.5 py-1.5 text-left transition-all ${
                      active
                        ? 'border-[#38BDF8]/55 bg-[#38BDF8]/[0.11] text-white'
                        : 'border-white/[0.06] bg-white/[0.02] text-[#B8C0CC] hover:border-white/15 hover:text-white'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="mono-telemetry text-[11px] font-medium tracking-[0.04em]">
                        {mode.label}
                      </span>
                      <span
                        className={`h-1.5 w-1.5 rounded-full ${
                          active ? 'bg-[#38BDF8] shadow-[0_0_6px_#38BDF8]' : 'bg-white/15'
                        }`}
                      />
                    </div>
                    <div className="mt-0.5 text-[10px] text-[#8A91A0] truncate">
                      {mode.detail}
                    </div>
                  </button>
                );
              })}
            </div>
          </section>
        </div>
      </aside>

      {/* RIGHT FLOATING HUD RAIL: SPATIAL CALIBRATION, SMOOTHING, SUN RELIGHTING & METROLOGY */}
      <aside className="hud-panel fixed top-[68px] right-3 bottom-3 z-20 hidden lg:flex w-[266px] flex-col overflow-hidden">
        <div className="flex-1 overflow-y-auto p-3 space-y-3.5">
          {/* Z-Relief Displacement & Isoline Density Sliders */}
          <section aria-label="Surface Displacement Controls" className="space-y-3">
            <div className="flex items-center justify-between">
              <span className="micro-label flex items-center gap-1.5">
                <Sliders className="h-3 w-3 text-[#38BDF8]" />
                SURFACE CALIBRATION
              </span>
              <button
                id="btn-reset-calibration"
                type="button"
                onClick={() => {
                  setReliefScale(0.38);
                  setContourDensity(28);
                }}
                className="mono-telemetry text-[9px] text-[#8A91A0] hover:text-[#ECEFF4]"
                title="Reset relief scale and isoline density to calibrated defaults"
              >
                DEFAULT
              </button>
            </div>

            {/* Relief Displacement Slider (0.00..0.85, default 0.38) */}
            <div className="hud-subsurface p-2.5 space-y-1.5">
              <div className="flex items-center justify-between">
                <label htmlFor="slider-relief-scale" className="micro-label">
                  Z-RELIEF DISPLACEMENT
                </label>
                <span className="mono-telemetry text-[11px] font-medium text-[#ECEFF4]">
                  {reliefScale.toFixed(2)}
                </span>
              </div>
              <input
                id="slider-relief-scale"
                type="range"
                min={0}
                max={0.85}
                step={0.01}
                value={reliefScale}
                onChange={(e) => setReliefScale(parseFloat(e.target.value))}
                className="instrument-slider"
                style={
                  {
                    '--slider-pct': `${reliefPct}%`,
                    '--slider-accent': '#38BDF8',
                  } as React.CSSProperties
                }
              />
              <div className="flex justify-between mono-telemetry text-[9px] text-[#8A91A0]">
                <span>0.00 FLAT</span>
                <span>0.38 NOM</span>
                <span>0.85 MAX</span>
              </div>
            </div>

            {/* Isoline Contour Density Slider (10..60, default 28) */}
            <div className="hud-subsurface p-2.5 space-y-1.5">
              <div className="flex items-center justify-between">
                <label htmlFor="slider-contour-density" className="micro-label">
                  ISOLINE DENSITY
                </label>
                <span
                  className={`mono-telemetry text-[11px] font-medium ${
                    renderMode === 'topo-isolines' ? 'text-[#F59E0B]' : 'text-[#ECEFF4]'
                  }`}
                >
                  {contourDensity} BANDS
                </span>
              </div>
              <input
                id="slider-contour-density"
                type="range"
                min={10}
                max={60}
                step={1}
                value={contourDensity}
                onChange={(e) => setContourDensity(parseInt(e.target.value, 10))}
                className="instrument-slider"
                style={
                  {
                    '--slider-pct': `${contourPct}%`,
                    '--slider-accent':
                      renderMode === 'topo-isolines' ? '#F59E0B' : '#38BDF8',
                  } as React.CSSProperties
                }
              />
              <div className="flex justify-between mono-telemetry text-[9px] text-[#8A91A0]">
                <span>10 COARSE</span>
                <span>28 STD</span>
                <span>60 FINE</span>
              </div>
            </div>

            {/* Tensor Depth Smoothing Filter Toggle */}
            <div className="hud-subsurface p-2.5 space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="micro-label">TENSOR FILTERING</span>
                <span className="mono-telemetry text-[9px] text-[#8A91A0]">5x5 KERNEL</span>
              </div>
              <div className="grid grid-cols-3 gap-1">
                {SMOOTHING_OPTIONS.map((opt) => {
                  const active = smoothing === opt.id;
                  return (
                    <button
                      key={opt.id}
                      id={`smoothing-${opt.id}`}
                      type="button"
                      onClick={() => setSmoothing(opt.id)}
                      className={`rounded-[2px] border py-1 mono-telemetry text-[10px] transition-colors ${
                        active
                          ? 'border-[#38BDF8]/55 bg-[#38BDF8]/15 text-[#ECEFF4] font-medium'
                          : 'border-white/[0.07] bg-white/[0.02] text-[#8A91A0] hover:text-[#ECEFF4]'
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>
          </section>

          {/* Polar Sun-Dial Raking Relighting Control */}
          <section
            aria-label="Raking Sun Relighting"
            className="pt-2.5 border-t border-white/[0.07]"
          >
            <PolarSunDial sunVector={sunVector} onChange={setSunVector} disabled={false} />
          </section>

          {/* Transect & Viewport Optical Actions */}
          <section
            aria-label="Optical Metrology Actions"
            className="pt-2.5 border-t border-white/[0.07] space-y-2"
          >
            <div className="micro-label">OPTICAL METROLOGY</div>

            <button
              id="btn-transect-toggle"
              type="button"
              onClick={handleToggleTransect}
              className={`w-full flex items-center justify-between rounded-[3px] border px-2.5 py-2 mono-telemetry text-[11px] transition-all ${
                transectActive
                  ? 'border-[#38BDF8]/65 bg-[#38BDF8]/15 text-white shadow-[inset_2px_0_0_#38BDF8]'
                  : 'border-white/10 bg-white/[0.03] text-[#D8DEE9] hover:border-white/20 hover:bg-white/[0.06]'
              }`}
            >
              <span className="flex items-center gap-2">
                <Crosshair
                  className={`h-3.5 w-3.5 ${
                    transectActive ? 'text-[#38BDF8]' : 'text-[#8A91A0]'
                  }`}
                />
                <span>A -&gt; B LASER TRANSECT</span>
              </span>
              <span
                className={`rounded-[2px] px-1.5 py-[1px] text-[9px] ${
                  transectActive
                    ? 'bg-[#38BDF8]/25 text-[#38BDF8]'
                    : 'bg-white/[0.05] text-[#8A91A0]'
                }`}
              >
                {transectActive ? 'ACTIVE' : 'OFF'}
              </span>
            </button>

            <div className="grid grid-cols-3 gap-1.5">
              <button
                id="btn-rescan-morph"
                type="button"
                onClick={() => viewportRef.current?.triggerScanMorph()}
                className="hud-btn py-1.5 mono-telemetry text-[10px]"
                title="Replay optical cyan laser scan and damped harmonic relief morph"
              >
                <ScanLine className="h-3 w-3 text-[#38BDF8]" />
                <span>SCAN</span>
              </button>

              <button
                id="btn-reset-camera"
                type="button"
                onClick={() => viewportRef.current?.resetCamera()}
                className="hud-btn py-1.5 mono-telemetry text-[10px]"
                title="Reset 3D orbital camera pose"
              >
                <RotateCcw className="h-3 w-3 text-[#B8C0CC]" />
                <span>VIEW</span>
              </button>

              <button
                id="btn-recompute-depth"
                type="button"
                disabled={isInferring}
                onClick={() => {
                  void runInference(activeSpecimen, { force: true }).catch(() => {});
                }}
                className="hud-btn py-1.5 mono-telemetry text-[10px]"
                title="Force fresh Depth Anything V2 inference pass"
              >
                <RefreshCw
                  className={`h-3 w-3 text-[#10B981] ${isInferring ? 'animate-spin' : ''}`}
                />
                <span>INFER</span>
              </button>
            </div>
          </section>
        </div>
      </aside>

      {/* COMPACT MOBILE/TABLET QUICK BAR (when side rails collapse below md/lg) */}
      <div className="hud-panel fixed top-[68px] left-3 right-3 z-20 flex md:hidden items-center justify-between gap-2 px-2.5 py-1.5 overflow-x-auto">
        <div className="flex items-center gap-1">
          {SHADER_MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => setRenderMode(m.id)}
              className={`rounded-[2px] border px-2 py-1 mono-telemetry text-[10px] whitespace-nowrap ${
                renderMode === m.id
                  ? 'border-[#38BDF8]/60 bg-[#38BDF8]/15 text-white'
                  : 'border-white/10 text-[#8A91A0]'
              }`}
            >
              {m.code}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="hud-btn px-2 py-1 mono-telemetry text-[10px]"
          >
            <Upload className="h-3 w-3 text-[#38BDF8]" />
            <span>UPLOAD</span>
          </button>
          <button
            type="button"
            onClick={handleToggleTransect}
            className={`hud-btn px-2 py-1 mono-telemetry text-[10px] ${
              transectActive ? '!border-[#38BDF8]/60 !text-[#38BDF8]' : ''
            }`}
          >
            A-&gt;B
          </button>
        </div>
      </div>

      {/* BOTTOM CENTER HUD DRAWER: A -> B CROSS-SECTION ELEVATION PROFILER */}
      <div className="fixed bottom-3 left-3 right-3 md:left-[302px] lg:right-[290px] z-20 pointer-events-auto">
        <ElevationProfiler
          depthResult={depthResult}
          reliefScale={reliefScale}
          transectActive={transectActive}
          onToggleTransect={handleToggleTransect}
          pointA={pointA}
          pointB={pointB}
          onChangePointA={setPointA}
          onChangePointB={setPointB}
        />
      </div>

      {/* 5-SPECIMEN ANALYTICAL BENCHMARK & HONEST FAILURE CASES MODAL */}
      <EvalGalleryModal
        isOpen={isEvalModalOpen}
        onClose={() => setIsEvalModalOpen(false)}
        specimens={allSpecimens}
        activeSpecimenId={activeSpecimen.id}
        onSelectSpecimen={handleSelectFromEvalModal}
        latestDepthResult={depthResult}
      />

      {/* FULL-SCREEN OPTICAL DRAG-AND-DROP INTAKE OVERLAY */}
      {isDragOver && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#07080A]/85 backdrop-blur-md pointer-events-none">
          <div className="hud-panel-dense relative flex flex-col items-center gap-3 border-[#38BDF8]/60 px-10 py-8 text-center">
            <div className="optical-reticle !absolute top-2.5 left-2.5" />
            <div className="optical-reticle !absolute top-2.5 right-2.5" />
            <div className="optical-reticle !absolute bottom-2.5 left-2.5" />
            <div className="optical-reticle !absolute bottom-2.5 right-2.5" />
            <Upload className="h-7 w-7 text-[#38BDF8]" strokeWidth={1.6} />
            <div className="heading-optical text-[16px] text-white">
              DROP SPECIMEN FOR LOCAL WEBGPU DEPTH INFERENCE
            </div>
            <div className="micro-label !text-[#38BDF8]">
              SUPPORTS JPG · PNG · WEBP · ZERO SERVER UPLOAD
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default App;
