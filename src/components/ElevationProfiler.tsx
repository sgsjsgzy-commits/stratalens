import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Activity, ArrowLeftRight, Crosshair, ChevronDown, ChevronUp } from 'lucide-react';
import type {
  DepthTensorResult,
  NormalizedPoint,
  TransectMetrics,
  TransectSample,
} from '../types/spatial';

export interface ElevationProfilerProps {
  depthResult: DepthTensorResult | null;
  reliefScale: number;
  transectActive: boolean;
  onToggleTransect: () => void;
  pointA: NormalizedPoint;
  pointB: NormalizedPoint;
  onChangePointA: (pt: NormalizedPoint) => void;
  onChangePointB: (pt: NormalizedPoint) => void;
}

function clamp01(v: number): number {
  return Math.min(1, Math.max(0, v));
}

function sampleDepthBilinear(
  data: Float32Array,
  width: number,
  height: number,
  nx: number,
  ny: number
): number {
  const fx = clamp01(nx) * Math.max(0, width - 1);
  const fy = clamp01(ny) * Math.max(0, height - 1);

  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(width - 1, x0 + 1);
  const y1 = Math.min(height - 1, y0 + 1);

  const tx = fx - x0;
  const ty = fy - y0;

  const v00 = data[y0 * width + x0] ?? 0;
  const v10 = data[y0 * width + x1] ?? 0;
  const v01 = data[y1 * width + x0] ?? 0;
  const v11 = data[y1 * width + x1] ?? 0;

  const top = v00 * (1 - tx) + v10 * tx;
  const bottom = v01 * (1 - tx) + v11 * tx;
  return top * (1 - ty) + bottom * ty;
}

export function computeTransectMetrics(
  depthResult: DepthTensorResult | null,
  pointA: NormalizedPoint,
  pointB: NormalizedPoint,
  reliefScale = 0.38,
  sampleCount = 128
): TransectMetrics | null {
  if (
    !depthResult ||
    !depthResult.data ||
    depthResult.data.length === 0 ||
    depthResult.width <= 0 ||
    depthResult.height <= 0
  ) {
    return null;
  }

  const count = Math.max(2, Math.floor(sampleCount));
  const rawElevations = new Float32Array(count);
  const coordsX = new Float32Array(count);
  const coordsY = new Float32Array(count);

  for (let i = 0; i < count; i++) {
    const t = i / (count - 1);
    const x = clamp01(pointA.x + (pointB.x - pointA.x) * t);
    const y = clamp01(pointA.y + (pointB.y - pointA.y) * t);
    coordsX[i] = x;
    coordsY[i] = y;
    rawElevations[i] = sampleDepthBilinear(
      depthResult.data,
      depthResult.width,
      depthResult.height,
      x,
      y
    );
  }

  // Subtle 3-tap binomial smoothing kernel to suppress q8 quantization steps while keeping ridge peaks sharp
  const samples: TransectSample[] = new Array(count);
  let minElevation = Infinity;
  let maxElevation = -Infinity;
  let sumElevation = 0;

  for (let i = 0; i < count; i++) {
    const prev = rawElevations[Math.max(0, i - 1)];
    const curr = rawElevations[i];
    const next = rawElevations[Math.min(count - 1, i + 1)];
    const smoothed = clamp01(prev * 0.2 + curr * 0.6 + next * 0.2);

    if (smoothed < minElevation) minElevation = smoothed;
    if (smoothed > maxElevation) maxElevation = smoothed;
    sumElevation += smoothed;

    samples[i] = {
      t: i / (count - 1),
      elevation: smoothed,
      x: coordsX[i],
      y: coordsY[i],
    };
  }

  const effectiveScale = Math.max(0, reliefScale);
  const spanNormalized = Math.hypot(pointB.x - pointA.x, pointB.y - pointA.y);
  const stepHorizontal = Math.max(spanNormalized / (count - 1), 1e-4);

  let maxSlopeRad = 0;
  for (let i = 1; i < count; i++) {
    const dz = Math.abs(samples[i].elevation - samples[i - 1].elevation) * effectiveScale;
    const slopeRad = Math.atan(dz / stepHorizontal);
    if (slopeRad > maxSlopeRad) {
      maxSlopeRad = slopeRad;
    }
  }

  const deltaRelief = (maxElevation - minElevation) * effectiveScale;
  const meanElevation = sumElevation / count;
  const maxSlopeDeg = (maxSlopeRad * 180) / Math.PI;

  return {
    samples,
    deltaRelief,
    minElevation,
    maxElevation,
    meanElevation,
    maxSlopeDeg,
    spanNormalized,
  };
}

interface TransectPreset {
  id: string;
  label: string;
  a: NormalizedPoint;
  b: NormalizedPoint;
}

const TRANSECT_PRESETS: TransectPreset[] = [
  { id: 'diag-nw', label: 'NW -> SE', a: { x: 0.16, y: 0.2 }, b: { x: 0.84, y: 0.8 } },
  { id: 'diag-sw', label: 'SW -> NE', a: { x: 0.16, y: 0.8 }, b: { x: 0.84, y: 0.2 } },
  { id: 'horiz', label: 'W -> E', a: { x: 0.12, y: 0.5 }, b: { x: 0.88, y: 0.5 } },
  { id: 'vert', label: 'N -> S', a: { x: 0.5, y: 0.14 }, b: { x: 0.5, y: 0.86 } },
];

const CHART_W = 560;
const CHART_H = 114;
const PAD_L = 34;
const PAD_R = 12;
const PAD_T = 12;
const PAD_B = 20;
const PLOT_W = CHART_W - PAD_L - PAD_R;
const PLOT_H = CHART_H - PAD_T - PAD_B;

export const ElevationProfiler: React.FC<ElevationProfilerProps> = ({
  depthResult,
  reliefScale,
  transectActive,
  onToggleTransect,
  pointA,
  pointB,
  onChangePointA,
  onChangePointB,
}) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [draggingPin, setDraggingPin] = useState<'A' | 'B' | null>(null);
  const miniMapSvgRef = useRef<SVGSVGElement | null>(null);
  const miniCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const chartSvgRef = useRef<SVGSVGElement | null>(null);

  const metrics = useMemo(
    () => computeTransectMetrics(depthResult, pointA, pointB, reliefScale, 128),
    [depthResult, pointA, pointB, reliefScale]
  );

  // Render crisp mini heightmap thumbnail whenever depthResult updates
  useEffect(() => {
    const canvas = miniCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const cw = canvas.width;
    const ch = canvas.height;

    if (!depthResult || !depthResult.data || depthResult.width <= 0 || depthResult.height <= 0) {
      ctx.fillStyle = '#07080A';
      ctx.fillRect(0, 0, cw, ch);
      return;
    }

    const img = ctx.createImageData(cw, ch);
    const out = img.data;
    for (let y = 0; y < ch; y++) {
      const ny = y / Math.max(1, ch - 1);
      for (let x = 0; x < cw; x++) {
        const nx = x / Math.max(1, cw - 1);
        const v = sampleDepthBilinear(
          depthResult.data,
          depthResult.width,
          depthResult.height,
          nx,
          ny
        );
        const idx = (y * cw + x) * 4;
        // Obsidian-to-cyan scientific elevation ramp
        out[idx] = Math.round(8 + v * 58);
        out[idx + 1] = Math.round(11 + v * 158);
        out[idx + 2] = Math.round(16 + v * 218);
        out[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [depthResult, transectActive]);

  const updateMiniMapPoint = useCallback(
    (clientX: number, clientY: number, target: 'A' | 'B') => {
      if (!miniMapSvgRef.current) return;
      const rect = miniMapSvgRef.current.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;

      const nx = Math.min(0.98, Math.max(0.02, (clientX - rect.left) / rect.width));
      const ny = Math.min(0.98, Math.max(0.02, (clientY - rect.top) / rect.height));
      const nextPt = { x: Number(nx.toFixed(3)), y: Number(ny.toFixed(3)) };

      if (target === 'A') {
        onChangePointA(nextPt);
      } else {
        onChangePointB(nextPt);
      }
    },
    [onChangePointA, onChangePointB]
  );

  const handleMiniMapPointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!miniMapSvgRef.current) return;
    e.preventDefault();
    const rect = miniMapSvgRef.current.getBoundingClientRect();
    const nx = (e.clientX - rect.left) / Math.max(1, rect.width);
    const ny = (e.clientY - rect.top) / Math.max(1, rect.height);

    const distA = Math.hypot(nx - pointA.x, ny - pointA.y);
    const distB = Math.hypot(nx - pointB.x, ny - pointB.y);
    const target: 'A' | 'B' = distA <= distB ? 'A' : 'B';

    e.currentTarget.setPointerCapture(e.pointerId);
    setDraggingPin(target);
    updateMiniMapPoint(e.clientX, e.clientY, target);
  };

  const handleMiniMapPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!draggingPin) return;
    updateMiniMapPoint(e.clientX, e.clientY, draggingPin);
  };

  const handleMiniMapPointerUp = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!draggingPin) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    setDraggingPin(null);
  };

  const handleChartPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!metrics || !chartSvgRef.current) return;
    const rect = chartSvgRef.current.getBoundingClientRect();
    if (rect.width <= 0) return;

    const svgX = ((e.clientX - rect.left) / rect.width) * CHART_W;
    const normT = clamp01((svgX - PAD_L) / PLOT_W);
    const idx = Math.round(normT * (metrics.samples.length - 1));
    setHoverIdx(idx);
  };

  const chartGeometry = useMemo(() => {
    if (!metrics || metrics.samples.length < 2) return null;

    const pts = metrics.samples.map((s) => {
      const sx = PAD_L + s.t * PLOT_W;
      const sy = PAD_T + (1 - clamp01(s.elevation)) * PLOT_H;
      return { sx, sy, sample: s };
    });

    const linePath = pts
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.sx.toFixed(2)} ${p.sy.toFixed(2)}`)
      .join(' ');

    const baselineY = PAD_T + PLOT_H;
    const areaPath = `${linePath} L ${pts[pts.length - 1].sx.toFixed(2)} ${baselineY.toFixed(
      2
    )} L ${pts[0].sx.toFixed(2)} ${baselineY.toFixed(2)} Z`;

    let peakIdx = 0;
    let valleyIdx = 0;
    for (let i = 1; i < pts.length; i++) {
      if (pts[i].sample.elevation > pts[peakIdx].sample.elevation) peakIdx = i;
      if (pts[i].sample.elevation < pts[valleyIdx].sample.elevation) valleyIdx = i;
    }

    return {
      pts,
      linePath,
      areaPath,
      peak: pts[peakIdx],
      valley: pts[valleyIdx],
    };
  }, [metrics]);

  const maxSlopePct = metrics
    ? Math.min(999, Math.tan((metrics.maxSlopeDeg * Math.PI) / 180) * 100)
    : 0;

  const hoveredPoint =
    chartGeometry && hoverIdx !== null && chartGeometry.pts[hoverIdx]
      ? chartGeometry.pts[hoverIdx]
      : null;

  const hoveredSlopeDeg = useMemo(() => {
    if (!metrics || hoverIdx === null || metrics.samples.length < 2) return 0;
    const i0 = Math.max(0, hoverIdx - 1);
    const i1 = Math.min(metrics.samples.length - 1, hoverIdx + 1);
    if (i1 === i0) return 0;
    const dz =
      Math.abs(metrics.samples[i1].elevation - metrics.samples[i0].elevation) *
      Math.max(0, reliefScale);
    const ds = Math.max(
      (metrics.spanNormalized * (i1 - i0)) / (metrics.samples.length - 1),
      1e-4
    );
    return (Math.atan(dz / ds) * 180) / Math.PI;
  }, [metrics, hoverIdx, reliefScale]);

  // Compact docked bar when transect is disengaged
  if (!transectActive) {
    return (
      <div className="hud-panel-dense px-3.5 py-2 flex items-center justify-between gap-4 w-full select-none">
        <div className="flex items-center gap-2.5 min-w-0">
          <span className="w-2 h-2 rounded-full bg-[#8A91A0]/50 shrink-0" />
          <Crosshair className="w-3.5 h-3.5 text-[#38BDF8] shrink-0" strokeWidth={1.75} />
          <span className="micro-label text-[#ECEFF4] truncate">
            A -&gt; B CROSS-SECTION PROFILER
          </span>
          <span className="hidden sm:inline font-mono text-[10px] text-[#8A91A0] tabular-nums">
            A({pointA.x.toFixed(2)}, {pointA.y.toFixed(2)}) -&gt; B({pointB.x.toFixed(2)},{' '}
            {pointB.y.toFixed(2)})
          </span>
          {metrics && (
            <span className="hidden md:inline font-mono text-[10px] text-[#38BDF8] tabular-nums">
              · ΔZ {metrics.deltaRelief.toFixed(3)} · MAX {metrics.maxSlopeDeg.toFixed(1)}°
            </span>
          )}
        </div>

        <button
          type="button"
          onClick={onToggleTransect}
          className="px-2.5 py-1 rounded-[3px] border border-[#38BDF8]/45 bg-[#38BDF8]/12 hover:bg-[#38BDF8]/22 text-[#38BDF8] font-mono text-[10px] tracking-[0.1em] uppercase flex items-center gap-1.5 transition-colors shrink-0"
        >
          <span>ENGAGE A -&gt; B TRANSECT</span>
          <ChevronUp className="w-3 h-3" />
        </button>
      </div>
    );
  }

  return (
    <div
      className="hud-panel-dense p-3 w-full select-none"
      aria-label="A to B Cross-Section Elevation Profiler"
    >
      {/* Top Instrument Strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 pb-2 mb-2.5 border-b border-white/[0.07]">
        <div className="flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-[#38BDF8] shadow-[0_0_8px_#38BDF8]" />
          <Activity className="w-3.5 h-3.5 text-[#38BDF8]" strokeWidth={1.75} />
          <span className="micro-label text-[#ECEFF4]">
            CROSS-SECTION ELEVATION PROFILER // A -&gt; B
          </span>
          <span className="hidden md:inline font-mono text-[10px] text-[#8A91A0] tabular-nums">
            128 BILINEAR SAMPLES · SPAN {metrics ? metrics.spanNormalized.toFixed(3) : '0.000'}u
          </span>
        </div>

        <div className="flex items-center gap-1 flex-wrap">
          {TRANSECT_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              onClick={() => {
                onChangePointA(preset.a);
                onChangePointB(preset.b);
              }}
              className="px-1.5 py-0.5 rounded-[2px] border border-white/10 bg-white/[0.03] hover:bg-white/[0.08] hover:border-white/20 font-mono text-[9px] tracking-[0.06em] text-[#B8C0CC] hover:text-white transition-colors"
            >
              {preset.label}
            </button>
          ))}

          <button
            type="button"
            onClick={() => {
              const prevA = { ...pointA };
              onChangePointA({ ...pointB });
              onChangePointB(prevA);
            }}
            className="px-1.5 py-0.5 rounded-[2px] border border-white/10 bg-white/[0.03] hover:bg-white/[0.08] font-mono text-[9px] text-[#38BDF8] flex items-center gap-1 transition-colors"
            title="Swap A and B endpoints"
          >
            <ArrowLeftRight className="w-2.5 h-2.5" />
            <span>SWAP</span>
          </button>

          <button
            type="button"
            onClick={onToggleTransect}
            className="ml-1 px-2 py-0.5 rounded-[2px] border border-white/15 bg-white/[0.04] hover:bg-white/[0.1] font-mono text-[9px] tracking-[0.08em] text-[#ECEFF4] flex items-center gap-1 transition-colors"
          >
            <span>DOCK</span>
            <ChevronDown className="w-3 h-3" />
          </button>
        </div>
      </div>

      {/* Main 3-Column Layout: 2D Coordinate Mini-Map | 128-Sample SVG Curve | Telemetry */}
      <div className="grid grid-cols-1 lg:grid-cols-[126px_minmax(0,1fr)_224px] gap-3 items-center">
        {/* Column 1: Interactive 2D Coordinate Mini-Map */}
        <div className="flex lg:flex-col items-center lg:items-stretch justify-between gap-2">
          <div className="relative w-[124px] h-[84px] rounded-[3px] overflow-hidden border border-white/15 bg-[#07080A] shrink-0">
            <canvas
              ref={miniCanvasRef}
              width={96}
              height={72}
              className="w-full h-full block opacity-85"
            />
            <svg
              ref={miniMapSvgRef}
              viewBox="0 0 100 100"
              preserveAspectRatio="none"
              onPointerDown={handleMiniMapPointerDown}
              onPointerMove={handleMiniMapPointerMove}
              onPointerUp={handleMiniMapPointerUp}
              onPointerCancel={handleMiniMapPointerUp}
              className={`absolute inset-0 w-full h-full touch-none ${
                draggingPin ? 'cursor-grabbing' : 'cursor-crosshair'
              }`}
              aria-label="Interactive A to B transect coordinate mini-map"
            >
              {/* Grid hairlines */}
              <line
                x1="50"
                y1="0"
                x2="50"
                y2="100"
                stroke="rgba(255,255,255,0.1)"
                strokeWidth="0.8"
              />
              <line
                x1="0"
                y1="50"
                x2="100"
                y2="50"
                stroke="rgba(255,255,255,0.1)"
                strokeWidth="0.8"
              />

              {/* Transect Vector */}
              <line
                x1={pointA.x * 100}
                y1={pointA.y * 100}
                x2={pointB.x * 100}
                y2={pointB.y * 100}
                stroke="#38BDF8"
                strokeWidth="1.8"
              />

              {/* Scrubbed cursor marker on mini-map */}
              {hoveredPoint && (
                <circle
                  cx={hoveredPoint.sample.x * 100}
                  cy={hoveredPoint.sample.y * 100}
                  r="2.8"
                  fill="#ECEFF4"
                />
              )}

              {/* Endpoint A */}
              <circle
                cx={pointA.x * 100}
                cy={pointA.y * 100}
                r="4.8"
                fill="#07080A"
                stroke="#38BDF8"
                strokeWidth="1.8"
              />
              {/* Endpoint B */}
              <circle
                cx={pointB.x * 100}
                cy={pointB.y * 100}
                r="4.8"
                fill="#38BDF8"
                stroke="#07080A"
                strokeWidth="1.4"
              />
            </svg>

            <span
              className="pointer-events-none absolute font-mono text-[8px] font-bold text-[#38BDF8] bg-[#07080A]/85 px-1 rounded-[1px]"
              style={{
                left: `${Math.min(78, Math.max(2, pointA.x * 100 - 4))}%`,
                top: `${Math.min(74, Math.max(2, pointA.y * 100 - 16))}%`,
              }}
            >
              A
            </span>
            <span
              className="pointer-events-none absolute font-mono text-[8px] font-bold text-[#07080A] bg-[#38BDF8] px-1 rounded-[1px]"
              style={{
                left: `${Math.min(78, Math.max(2, pointB.x * 100 + 3))}%`,
                top: `${Math.min(74, Math.max(2, pointB.y * 100 - 16))}%`,
              }}
            >
              B
            </span>
          </div>

          <div className="font-mono text-[9px] text-[#8A91A0] tabular-nums leading-tight flex lg:flex-col gap-2 lg:gap-0.5">
            <div>
              <span className="text-[#38BDF8] font-semibold">A</span> ({pointA.x.toFixed(2)},{' '}
              {pointA.y.toFixed(2)})
            </div>
            <div>
              <span className="text-[#ECEFF4] font-semibold">B</span> ({pointB.x.toFixed(2)},{' '}
              {pointB.y.toFixed(2)})
            </div>
          </div>
        </div>

        {/* Column 2: 128-Sample Bilinear SVG Elevation Curve */}
        <div className="relative hud-subsurface px-2 py-1.5 overflow-hidden">
          {!chartGeometry || !metrics ? (
            <div className="h-[114px] flex items-center justify-center font-mono text-[11px] text-[#8A91A0] tracking-[0.08em] uppercase">
              AWAITING DEPTH TENSOR FOR ELEVATION PROFILE...
            </div>
          ) : (
            <svg
              ref={chartSvgRef}
              viewBox={`0 0 ${CHART_W} ${CHART_H}`}
              onPointerMove={handleChartPointerMove}
              onPointerLeave={() => setHoverIdx(null)}
              className="w-full h-[114px] block cursor-crosshair touch-none"
            >
              <defs>
                <linearGradient id="transectAreaFill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#38BDF8" stopOpacity="0.28" />
                  <stop offset="75%" stopColor="#38BDF8" stopOpacity="0.05" />
                  <stop offset="100%" stopColor="#38BDF8" stopOpacity="0.0" />
                </linearGradient>
              </defs>

              {/* Horizontal Datum Gridlines (0.00, 0.50, 1.00) */}
              {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
                const y = PAD_T + (1 - tick) * PLOT_H;
                const isMajor = tick === 0 || tick === 0.5 || tick === 1;
                return (
                  <g key={tick}>
                    <line
                      x1={PAD_L}
                      y1={y}
                      x2={PAD_L + PLOT_W}
                      y2={y}
                      stroke={
                        isMajor ? 'rgba(255, 255, 255, 0.1)' : 'rgba(255, 255, 255, 0.045)'
                      }
                      strokeWidth={0.75}
                      strokeDasharray={isMajor ? 'none' : '2 3'}
                    />
                    {isMajor && (
                      <text
                        x={PAD_L - 5}
                        y={y + 3}
                        textAnchor="end"
                        fill="#8A91A0"
                        fontSize="8"
                        fontFamily="JetBrains Mono, monospace"
                      >
                        {tick.toFixed(1)}
                      </text>
                    )}
                  </g>
                );
              })}

              {/* Vertical Distance Station Gridlines (A .. 25% .. 50% .. 75% .. B) */}
              {[0, 0.25, 0.5, 0.75, 1].map((station) => {
                const x = PAD_L + station * PLOT_W;
                const label =
                  station === 0 ? 'A (0%)' : station === 1 ? 'B (100%)' : `${station * 100}%`;
                return (
                  <g key={station}>
                    <line
                      x1={x}
                      y1={PAD_T}
                      x2={x}
                      y2={PAD_T + PLOT_H}
                      stroke="rgba(255, 255, 255, 0.06)"
                      strokeWidth={0.75}
                    />
                    <text
                      x={x}
                      y={CHART_H - 5}
                      textAnchor={station === 0 ? 'start' : station === 1 ? 'end' : 'middle'}
                      fill={station === 0 || station === 1 ? '#38BDF8' : '#8A91A0'}
                      fontSize="8"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {label}
                    </text>
                  </g>
                );
              })}

              {/* Area Fill & Smoothed 128-Sample Laser Cyan Curve */}
              <path d={chartGeometry.areaPath} fill="url(#transectAreaFill)" />
              <path
                d={chartGeometry.linePath}
                fill="none"
                stroke="#38BDF8"
                strokeWidth={1.85}
                strokeLinejoin="round"
                strokeLinecap="round"
              />

              {/* Peak & Valley Optical Callout Markers */}
              <circle
                cx={chartGeometry.peak.sx}
                cy={chartGeometry.peak.sy}
                r={2.6}
                fill="#F59E0B"
                stroke="#07080A"
                strokeWidth={0.9}
              />
              <circle
                cx={chartGeometry.valley.sx}
                cy={chartGeometry.valley.sy}
                r={2.4}
                fill="#07080A"
                stroke="#38BDF8"
                strokeWidth={1.1}
              />

              {/* Interactive Hover Scrub Reticle & Readout Pill */}
              {hoveredPoint && (
                <g>
                  <line
                    x1={hoveredPoint.sx}
                    y1={PAD_T}
                    x2={hoveredPoint.sx}
                    y2={PAD_T + PLOT_H}
                    stroke="rgba(56, 189, 248, 0.75)"
                    strokeWidth={1}
                    strokeDasharray="2 2"
                  />
                  <line
                    x1={PAD_L}
                    y1={hoveredPoint.sy}
                    x2={PAD_L + PLOT_W}
                    y2={hoveredPoint.sy}
                    stroke="rgba(56, 189, 248, 0.25)"
                    strokeWidth={0.75}
                  />
                  <circle
                    cx={hoveredPoint.sx}
                    cy={hoveredPoint.sy}
                    r={4}
                    fill="#38BDF8"
                    stroke="#07080A"
                    strokeWidth={1.3}
                  />
                  <g
                    transform={`translate(${
                      hoveredPoint.sx > CHART_W - 155 ? hoveredPoint.sx - 144 : hoveredPoint.sx + 8
                    }, ${Math.max(PAD_T + 2, Math.min(PAD_T + PLOT_H - 30, hoveredPoint.sy - 16))})`}
                  >
                    <rect
                      x={0}
                      y={0}
                      width={136}
                      height={26}
                      rx={2}
                      fill="rgba(7, 8, 10, 0.92)"
                      stroke="rgba(56, 189, 248, 0.55)"
                      strokeWidth={0.8}
                    />
                    <text
                      x={6}
                      y={10.5}
                      fill="#ECEFF4"
                      fontSize="8"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      ST {(hoveredPoint.sample.t * 100).toFixed(0)}% · Z{' '}
                      {(hoveredPoint.sample.elevation * reliefScale).toFixed(3)}
                    </text>
                    <text
                      x={6}
                      y={21}
                      fill="#38BDF8"
                      fontSize="7.5"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      RAW {hoveredPoint.sample.elevation.toFixed(3)} · {hoveredSlopeDeg.toFixed(1)}°
                    </text>
                  </g>
                </g>
              )}
            </svg>
          )}
        </div>

        {/* Column 3: Peak-to-Valley ΔZ, Mean Elevation, Max Slope Gradient */}
        <div className="grid grid-cols-3 lg:grid-cols-1 gap-1.5">
          <div className="hud-subsurface px-2.5 py-1.5 flex items-center justify-between gap-2">
            <div>
              <div className="micro-label text-[9px]">RELIEF DELTA (ΔZ)</div>
              <div className="font-mono text-xs font-semibold text-[#38BDF8] tabular-nums mt-0.5">
                {metrics ? metrics.deltaRelief.toFixed(3) : '0.000'}u
              </div>
            </div>
            <span className="font-mono text-[9px] text-[#8A91A0] tabular-nums">
              {metrics
                ? `${((metrics.maxElevation - metrics.minElevation) * 100).toFixed(0)}% SPAN`
                : '--'}
            </span>
          </div>

          <div className="hud-subsurface px-2.5 py-1.5 flex items-center justify-between gap-2">
            <div>
              <div className="micro-label text-[9px]">MEAN ELEVATION</div>
              <div className="font-mono text-xs font-semibold text-[#ECEFF4] tabular-nums mt-0.5">
                {metrics ? metrics.meanElevation.toFixed(3) : '0.000'}
              </div>
            </div>
            <span className="font-mono text-[9px] text-[#8A91A0] tabular-nums">
              {metrics
                ? `[${metrics.minElevation.toFixed(2)}..${metrics.maxElevation.toFixed(2)}]`
                : '--'}
            </span>
          </div>

          <div className="hud-subsurface px-2.5 py-1.5 flex items-center justify-between gap-2">
            <div>
              <div className="micro-label text-[9px]">MAX SLOPE</div>
              <div className="font-mono text-xs font-semibold text-[#F59E0B] tabular-nums mt-0.5">
                {metrics ? `${metrics.maxSlopeDeg.toFixed(1)}°` : '0.0°'}
              </div>
            </div>
            <span className="font-mono text-[9px] text-[#F59E0B]/85 tabular-nums">
              {metrics ? `${maxSlopePct.toFixed(0)}% GRD` : '--'}
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};

export default ElevationProfiler;
