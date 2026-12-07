import React, { useCallback, useRef, useState } from 'react';
import { Sun } from 'lucide-react';
import type { SunVector } from '../types/spatial';

export interface PolarSunDialProps {
  sunVector: SunVector;
  onChange: (next: SunVector) => void;
  disabled?: boolean;
}

interface SunPreset {
  id: string;
  label: string;
  azimuthDeg: number;
  elevationDeg: number;
}

const SUN_PRESETS: SunPreset[] = [
  { id: 'nw-rake', label: 'NW RAKE', azimuthDeg: 315, elevationDeg: 16 },
  { id: 'ne-graze', label: 'NE GRAZE', azimuthDeg: 48, elevationDeg: 14 },
  { id: 'sw-low', label: 'SW LOW', azimuthDeg: 232, elevationDeg: 18 },
  { id: 'zenith', label: 'ZENITH', azimuthDeg: 165, elevationDeg: 68 },
];

const DIAL_SIZE = 120;
const CENTER = DIAL_SIZE / 2;
const HORIZON_RADIUS = 45;
const ELEVATION_RINGS = [15, 45, 75] as const;

function clamp(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val));
}

function elevationToRadius(elevationDeg: number): number {
  const clamped = clamp(elevationDeg, 5, 88);
  return HORIZON_RADIUS * ((90 - clamped) / 90);
}

export const PolarSunDial: React.FC<PolarSunDialProps> = ({
  sunVector,
  onChange,
  disabled = false,
}) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const azNorm = ((sunVector.azimuthDeg % 360) + 360) % 360;
  const elClamped = clamp(sunVector.elevationDeg, 5, 88);
  const azRad = (azNorm * Math.PI) / 180;
  const puckRadius = elevationToRadius(elClamped);

  const puckX = CENTER + puckRadius * Math.sin(azRad);
  const puckY = CENTER - puckRadius * Math.cos(azRad);

  // Opposite shadow cast direction vector across specimen origin
  const shadowLen = Math.min(HORIZON_RADIUS * 0.62, puckRadius * 0.72 + 6);
  const shadowX = CENTER - shadowLen * Math.sin(azRad);
  const shadowY = CENTER + shadowLen * Math.cos(azRad);

  const updateFromClientPoint = useCallback(
    (clientX: number, clientY: number) => {
      if (disabled || !svgRef.current) return;
      const rect = svgRef.current.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;

      const scaleX = DIAL_SIZE / rect.width;
      const scaleY = DIAL_SIZE / rect.height;
      const localX = (clientX - rect.left) * scaleX;
      const localY = (clientY - rect.top) * scaleY;

      const dx = localX - CENTER;
      const dy = localY - CENTER;
      const dist = Math.hypot(dx, dy);

      let nextAz = (Math.atan2(dx, -dy) * 180) / Math.PI;
      if (nextAz < 0) nextAz += 360;

      const clampedDist = Math.min(HORIZON_RADIUS, dist);
      const rawElevation = 90 * (1 - clampedDist / HORIZON_RADIUS);
      const nextEl = clamp(Math.round(rawElevation), 5, 88);

      onChange({
        azimuthDeg: Math.round(nextAz) % 360,
        elevationDeg: nextEl,
      });
    },
    [disabled, onChange]
  );

  const handlePointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if (disabled) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    setIsDragging(true);
    updateFromClientPoint(e.clientX, e.clientY);
  };

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!isDragging || disabled) return;
    updateFromClientPoint(e.clientX, e.clientY);
  };

  const handlePointerUp = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!isDragging) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    setIsDragging(false);
  };

  const handleKeyDown = (e: React.KeyboardEvent<SVGSVGElement>) => {
    if (disabled) return;
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      onChange({
        azimuthDeg: (Math.round(azNorm) + 355) % 360,
        elevationDeg: Math.round(elClamped),
      });
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      onChange({
        azimuthDeg: (Math.round(azNorm) + 5) % 360,
        elevationDeg: Math.round(elClamped),
      });
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      onChange({
        azimuthDeg: Math.round(azNorm),
        elevationDeg: clamp(Math.round(elClamped) + 3, 5, 88),
      });
    } else if (e.key === 'ArrowDown') {
      e.preventDefault();
      onChange({
        azimuthDeg: Math.round(azNorm),
        elevationDeg: clamp(Math.round(elClamped) - 3, 5, 88),
      });
    }
  };

  const regimeLabel =
    elClamped <= 24 ? 'RAKING GRAZE' : elClamped <= 55 ? 'OBLIQUE RELIEF' : 'HIGH ZENITH';

  return (
    <div
      className={`w-full select-none ${disabled ? 'opacity-45 pointer-events-none' : ''}`}
      aria-label="Polar Sun-Dial Relighting Control"
    >
      {/* Instrument Sub-Header */}
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center gap-1.5">
          <Sun className="w-3.5 h-3.5 text-[#F59E0B]" strokeWidth={1.75} />
          <span className="micro-label text-[#ECEFF4] tracking-[0.12em]">
            POLAR SUN-DIAL
          </span>
        </div>
        <span className="font-mono text-[9px] tracking-[0.12em] uppercase px-1.5 py-0.5 rounded-[2px] border border-[#F59E0B]/30 bg-[#F59E0B]/10 text-[#F59E0B] tabular-nums">
          {regimeLabel}
        </span>
      </div>

      {/* Main Radar Row: 120x120px SVG Pad + AZ/EL Telemetry Column */}
      <div className="flex items-center gap-3">
        <div className="relative shrink-0 w-[120px] h-[120px]">
          <svg
            ref={svgRef}
            width={DIAL_SIZE}
            height={DIAL_SIZE}
            viewBox={`0 0 ${DIAL_SIZE} ${DIAL_SIZE}`}
            role="slider"
            tabIndex={disabled ? -1 : 0}
            aria-label="Solar azimuth and elevation radar pad"
            aria-valuetext={`Azimuth ${Math.round(azNorm)} degrees, Elevation ${Math.round(elClamped)} degrees`}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
            onKeyDown={handleKeyDown}
            className={`block w-[120px] h-[120px] touch-none focus:outline-none focus:ring-1 focus:ring-[#F59E0B]/60 rounded-[3px] ${
              disabled ? 'cursor-not-allowed' : isDragging ? 'cursor-grabbing' : 'cursor-crosshair'
            }`}
          >
            <defs>
              <radialGradient id="sunDialVoid" cx="50%" cy="50%" r="50%">
                <stop offset="0%" stopColor="#121620" />
                <stop offset="72%" stopColor="#090B0F" />
                <stop offset="100%" stopColor="#07080A" />
              </radialGradient>
              <radialGradient id="solarPuckGlow" cx="50%" cy="50%" r="50%">
                <stop offset="0%" stopColor="#F59E0B" stopOpacity="0.48" />
                <stop offset="65%" stopColor="#F59E0B" stopOpacity="0.12" />
                <stop offset="100%" stopColor="#F59E0B" stopOpacity="0" />
              </radialGradient>
            </defs>

            {/* Outer Machined Bezel */}
            <circle
              cx={CENTER}
              cy={CENTER}
              r={57}
              fill="url(#sunDialVoid)"
              stroke="rgba(255, 255, 255, 0.09)"
              strokeWidth={1}
            />

            {/* 36 Precision 10-degree Perimeter Graduations */}
            {Array.from({ length: 36 }).map((_, idx) => {
              const deg = idx * 10;
              const rad = (deg * Math.PI) / 180;
              const isCardinal = deg % 90 === 0;
              const isMajor = deg % 30 === 0;
              const innerR = isCardinal ? 46.5 : isMajor ? 48.5 : 50.5;
              const outerR = 53.5;
              const x1 = CENTER + innerR * Math.sin(rad);
              const y1 = CENTER - innerR * Math.cos(rad);
              const x2 = CENTER + outerR * Math.sin(rad);
              const y2 = CENTER - outerR * Math.cos(rad);
              return (
                <line
                  key={deg}
                  x1={x1}
                  y1={y1}
                  x2={x2}
                  y2={y2}
                  stroke={
                    isCardinal
                      ? 'rgba(245, 158, 11, 0.55)'
                      : isMajor
                      ? 'rgba(255, 255, 255, 0.24)'
                      : 'rgba(255, 255, 255, 0.1)'
                  }
                  strokeWidth={isCardinal ? 1.1 : 0.75}
                />
              );
            })}

            {/* Horizon Boundary Ring (0 deg) */}
            <circle
              cx={CENTER}
              cy={CENTER}
              r={HORIZON_RADIUS}
              fill="none"
              stroke="rgba(255, 255, 255, 0.16)"
              strokeWidth={0.9}
            />

            {/* Concentric Elevation Rings: 15°, 45°, 75° */}
            {ELEVATION_RINGS.map((elDeg) => {
              const r = elevationToRadius(elDeg);
              return (
                <g key={elDeg}>
                  <circle
                    cx={CENTER}
                    cy={CENTER}
                    r={r}
                    fill="none"
                    stroke="rgba(255, 255, 255, 0.1)"
                    strokeWidth={0.75}
                    strokeDasharray={elDeg === 45 ? 'none' : '2 2'}
                  />
                  <text
                    x={CENTER + 2}
                    y={CENTER - r + 6.5}
                    fill="rgba(138, 145, 160, 0.72)"
                    fontSize="6.5"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {elDeg}°
                  </text>
                </g>
              );
            })}

            {/* Orthogonal Cardinal Crosshair Reticles */}
            <line
              x1={CENTER - HORIZON_RADIUS}
              y1={CENTER}
              x2={CENTER + HORIZON_RADIUS}
              y2={CENTER}
              stroke="rgba(255, 255, 255, 0.08)"
              strokeWidth={0.75}
            />
            <line
              x1={CENTER}
              y1={CENTER - HORIZON_RADIUS}
              x2={CENTER}
              y2={CENTER + HORIZON_RADIUS}
              stroke="rgba(255, 255, 255, 0.08)"
              strokeWidth={0.75}
            />

            {/* Cardinal Labels N / E / S / W */}
            <text
              x={CENTER}
              y={10.5}
              textAnchor="middle"
              fill="#ECEFF4"
              fontSize="7.5"
              fontWeight={600}
              fontFamily="JetBrains Mono, monospace"
            >
              N
            </text>
            <text
              x={111.5}
              y={CENTER + 2.5}
              textAnchor="middle"
              fill="#8A91A0"
              fontSize="7"
              fontFamily="JetBrains Mono, monospace"
            >
              E
            </text>
            <text
              x={CENTER}
              y={115.5}
              textAnchor="middle"
              fill="#8A91A0"
              fontSize="7"
              fontFamily="JetBrains Mono, monospace"
            >
              S
            </text>
            <text
              x={8.5}
              y={CENTER + 2.5}
              textAnchor="middle"
              fill="#8A91A0"
              fontSize="7"
              fontFamily="JetBrains Mono, monospace"
            >
              W
            </text>

            {/* Opposite Shadow Throw Indicator */}
            <line
              x1={CENTER}
              y1={CENTER}
              x2={shadowX}
              y2={shadowY}
              stroke="rgba(138, 145, 160, 0.42)"
              strokeWidth={1}
              strokeDasharray="2 2"
            />
            <circle
              cx={shadowX}
              cy={shadowY}
              r={1.75}
              fill="rgba(138, 145, 160, 0.5)"
            />

            {/* Directional Solar Ray Vector Line */}
            <line
              x1={CENTER}
              y1={CENTER}
              x2={puckX}
              y2={puckY}
              stroke="#F59E0B"
              strokeWidth={1.5}
              strokeLinecap="round"
            />

            {/* Specimen Origin Reticle */}
            <circle
              cx={CENTER}
              cy={CENTER}
              r={2.2}
              fill="#07080A"
              stroke="#ECEFF4"
              strokeWidth={1}
            />

            {/* Ambient Halo + Draggable Solar Amber Sun Puck */}
            <circle cx={puckX} cy={puckY} r={13} fill="url(#solarPuckGlow)" />
            <circle
              cx={puckX}
              cy={puckY}
              r={5.5}
              fill="#F59E0B"
              stroke="#07080A"
              strokeWidth={1.25}
            />
            <circle
              cx={puckX}
              cy={puckY}
              r={7.5}
              fill="none"
              stroke="rgba(245, 158, 11, 0.65)"
              strokeWidth={0.85}
            />
            <circle cx={puckX} cy={puckY} r={1.4} fill="#07080A" />
          </svg>
        </div>

        {/* Tabular AZ / EL Readout Stack */}
        <div className="flex-1 min-w-0 flex flex-col gap-1.5">
          <div className="hud-subsurface px-2.5 py-1.5">
            <div className="flex items-center justify-between">
              <span className="micro-label text-[9px]">AZIMUTH</span>
              <span className="font-mono text-[9px] text-[#8A91A0] tabular-nums">
                CW/N
              </span>
            </div>
            <div className="font-mono text-sm font-semibold text-[#ECEFF4] tabular-nums tracking-tight mt-0.5">
              {String(Math.round(azNorm)).padStart(3, '0')}°
            </div>
          </div>

          <div className="hud-subsurface px-2.5 py-1.5">
            <div className="flex items-center justify-between">
              <span className="micro-label text-[9px]">ELEVATION</span>
              <span className="font-mono text-[9px] text-[#F59E0B] tabular-nums">
                ALT
              </span>
            </div>
            <div className="font-mono text-sm font-semibold text-[#F59E0B] tabular-nums tracking-tight mt-0.5">
              {String(Math.round(elClamped)).padStart(2, '0')}°
            </div>
          </div>
        </div>
      </div>

      {/* Quick Raking-Light Preset Matrix */}
      <div className="grid grid-cols-4 gap-1 mt-2.5">
        {SUN_PRESETS.map((preset) => {
          const isActive =
            Math.abs(azNorm - preset.azimuthDeg) <= 4 &&
            Math.abs(elClamped - preset.elevationDeg) <= 3;
          return (
            <button
              key={preset.id}
              type="button"
              disabled={disabled}
              onClick={() =>
                onChange({
                  azimuthDeg: preset.azimuthDeg,
                  elevationDeg: preset.elevationDeg,
                })
              }
              className={`px-1 py-1 rounded-[2px] font-mono text-[9px] tracking-[0.06em] uppercase transition-colors border tabular-nums ${
                isActive
                  ? 'border-[#F59E0B]/70 bg-[#F59E0B]/15 text-[#F59E0B]'
                  : 'border-white/10 bg-white/[0.025] text-[#8A91A0] hover:text-[#ECEFF4] hover:border-white/20 hover:bg-white/[0.06]'
              }`}
              title={`Azimuth ${preset.azimuthDeg}°, Elevation ${preset.elevationDeg}°`}
            >
              {preset.label}
            </button>
          );
        })}
      </div>
    </div>
  );
};

export default PolarSunDial;
