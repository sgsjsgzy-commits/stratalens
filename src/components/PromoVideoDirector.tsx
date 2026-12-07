import React, { useCallback, useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Download, Film, Loader2, Play, Square } from 'lucide-react';
import type {
  DepthTensorResult,
  ExecutionProvider,
  NormalizedPoint,
  RenderMode,
  SpecimenItem,
  SunVector,
  Viewport3DHandle,
  ViewportCameraPose,
} from '../types/spatial';

export interface PromoVideoDirectorProps {
  viewportRef: React.RefObject<Viewport3DHandle | null>;
  specimens: SpecimenItem[];
  activeSpecimen: SpecimenItem;
  depthResult: DepthTensorResult | null;
  provider: ExecutionProvider;
  runInference: (specimen: SpecimenItem, opts?: { force?: boolean }) => Promise<DepthTensorResult>;
  getCachedDepth: (specimenId: string) => DepthTensorResult | undefined;
  onSelectSpecimen: (specimen: SpecimenItem) => void;
  onChangeRenderMode: (mode: RenderMode) => void;
  onChangeReliefScale: (scale: number) => void;
  onChangeSunVector: (sun: SunVector) => void;
  onChangeTransect: (active: boolean, pointA?: NormalizedPoint, pointB?: NormalizedPoint) => void;
}

const TOTAL_DURATION_SEC = 75.0;
const MASTER_W = 1920;
const MASTER_H = 1080;
const TARGET_FPS = 60;
const VIDEO_BITRATE_BPS = 12_000_000;
const AUDIO_BITRATE_BPS = 128_000;

type DirectorPhase = 'idle' | 'preflight' | 'running';
type DirectorRunMode = 'export' | 'autodemo';
type OpticalTickKind = 'act' | 'shader' | 'laser' | 'alert';

interface ActDefinition {
  index: number;
  code: string;
  shortTitle: string;
  startSec: number;
  endSec: number;
  accentHex: string;
  headline: string;
  subcaption: string;
}

const ACTS: ReadonlyArray<ActDefinition> = [
  {
    index: 1,
    code: '01',
    shortTitle: 'HOOK & SCAN',
    startSec: 0,
    endSec: 10,
    accentHex: '#38BDF8',
    headline:
      'STRATALENS — Any 2D Photo to a Measurable 3D Spatial Lab. 100% In-Browser WebGPU.',
    subcaption:
      'ACT I · REAL-TIME DEPTH ANYTHING V2 HEIGHTFIELD LIFT & DAMPED OPTICAL LASER MORPH',
  },
  {
    index: 2,
    code: '02',
    shortTitle: 'EDGE AI & SHADERS',
    startSec: 10,
    endSec: 26,
    accentHex: '#10B981',
    headline: 'Zero Servers. Zero API Keys. Private Local Inference.',
    subcaption:
      'ACT II · 4 CUSTOM GLSL MODES: LIT RELIEF · fwidth() TOPO ISOLINES · TURBO HYPSOMETRIC · LIDAR MATRIX',
  },
  {
    index: 3,
    code: '03',
    shortTitle: 'RELIGHT & A->B',
    startSec: 26,
    endSec: 46,
    accentHex: '#F59E0B',
    headline:
      'Raking-Light Surface Relighting & Real-Time A -> B Cross-Section Metrology.',
    subcaption:
      'ACT III · RAY-MARCHED HEIGHTFIELD SELF-SHADOWS (AZ 40->310 DEG) & 64-PT BILINEAR ELEVATION PROFILER',
  },
  {
    index: 4,
    code: '04',
    shortTitle: '5-SPECIMEN BENCHMARK',
    startSec: 46,
    endSec: 62,
    accentHex: '#F43F5E',
    headline:
      '5-Specimen Analytical Benchmark & Honest Failure Case: Specular Mirror Cavity.',
    subcaption:
      'ACT IV · REAL Z_true(x,y) METROLOGY (518x388 · 200,984 PX) · MIRROR VIRTUAL CAVITY ΔZ = 0.3667',
  },
  {
    index: 5,
    code: '05',
    shortTitle: 'CLOSING LOCKUP',
    startSec: 62,
    endSec: 75,
    accentHex: '#38BDF8',
    headline:
      'Built with Transformers.js · Depth Anything V2 · Custom GLSL · Three.js',
    subcaption:
      'ACT V · ZERO-BACKEND WEBGPU SPATIAL INSTRUMENT · BINARY .STL & DEPTH .PNG CAD EXPORT',
  },
];

const BENCHMARK_SUMMARY_ROWS: ReadonlyArray<{
  id: string;
  scene: string;
  regime: string;
  rho: string;
  edgeF1: string;
  mae: string;
  isFailure?: boolean;
}> = [
  {
    id: 'S01',
    scene: 'Canyon Strata & Escarpment',
    regime: 'Oblique Aerial Strata',
    rho: '0.8388',
    edgeF1: '0.5113',
    mae: '0.0904',
  },
  {
    id: 'S02',
    scene: 'Planetary Impact Crater',
    regime: '0° Nadir Rim (Inversion)',
    rho: '-0.2358',
    edgeF1: '0.5034',
    mae: '0.1224',
  },
  {
    id: 'S03',
    scene: 'Stepped Amphitheater',
    regime: 'Cavea (ρ_int = 0.6333)',
    rho: '0.0507',
    edgeF1: '0.4011',
    mae: '0.1353',
  },
  {
    id: 'F01',
    scene: 'Specular Mirror [FAIL #1]',
    regime: 'Fresnel (ΔZ_virt 0.3667)',
    rho: '0.1457',
    edgeF1: '0.6317',
    mae: '0.1283',
    isFailure: true,
  },
  {
    id: 'F02',
    scene: 'Escher Isometric [FAIL #2]',
    regime: 'Axonometric (ρ_f -0.0886)',
    rho: '0.3424',
    edgeF1: '0.7181',
    mae: '0.0706',
    isFailure: true,
  },
];

interface BilinearProfileSummary {
  normValues: number[];
  deltaNorm: number;
  deltaScaled: number;
  minNorm: number;
  maxNorm: number;
  meanNorm: number;
  maxSlopeDeg: number;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * clamp01(t);
}

function easeInOutCubic(t: number): number {
  const x = clamp01(t);
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
}

function easeOutCubic(t: number): number {
  const x = clamp01(t);
  return 1 - Math.pow(1 - x, 3);
}

function formatTimecode(sec: number): string {
  const clamped = Math.max(0, Math.min(TOTAL_DURATION_SEC, sec));
  const mins = Math.floor(clamped / 60);
  const rem = clamped - mins * 60;
  const whole = Math.floor(rem);
  const tenths = Math.floor((rem - whole + 1e-6) * 10);
  return `${String(mins).padStart(2, '0')}:${String(whole).padStart(2, '0')}.${tenths}`;
}

function negotiateRecorderMime(): { mimeType: string; extension: 'mp4' | 'webm' } {
  const candidates: ReadonlyArray<{ mimeType: string; extension: 'mp4' | 'webm' }> = [
    { mimeType: 'video/mp4;codecs=avc1.42E01E,mp4a.40.2', extension: 'mp4' },
    { mimeType: 'video/mp4;codecs=avc1,mp4a.40.2', extension: 'mp4' },
    { mimeType: 'video/mp4', extension: 'mp4' },
    { mimeType: 'video/webm;codecs=vp9,opus', extension: 'webm' },
    { mimeType: 'video/webm;codecs=vp8,opus', extension: 'webm' },
    { mimeType: 'video/webm', extension: 'webm' },
  ];

  if (typeof MediaRecorder !== 'undefined' && typeof MediaRecorder.isTypeSupported === 'function') {
    for (const item of candidates) {
      try {
        if (MediaRecorder.isTypeSupported(item.mimeType)) {
          return item;
        }
      } catch {
        // Ignore unsupported query exceptions on strict browsers
      }
    }
  }
  return { mimeType: '', extension: 'webm' };
}

/**
 * Self-contained 64-point bilinear heightfield transect sampler over live DepthTensorResult.data
 */
function sampleBilinearTransect(
  depth: DepthTensorResult | null | undefined,
  pointA: NormalizedPoint,
  pointB: NormalizedPoint,
  reliefScale: number,
  sampleCount = 64
): BilinearProfileSummary | null {
  if (!depth || !depth.data || depth.data.length === 0 || depth.width < 2 || depth.height < 2) {
    return null;
  }

  const { data, width, height } = depth;
  const normValues: number[] = new Array<number>(sampleCount);
  let minNorm = Infinity;
  let maxNorm = -Infinity;
  let sumNorm = 0;

  for (let i = 0; i < sampleCount; i++) {
    const t = sampleCount > 1 ? i / (sampleCount - 1) : 0;
    const nx = clamp01(pointA.x + (pointB.x - pointA.x) * t);
    const ny = clamp01(pointA.y + (pointB.y - pointA.y) * t);

    const fx = nx * (width - 1);
    const fy = ny * (height - 1);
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

    const top = v00 + (v10 - v00) * tx;
    const bottom = v01 + (v11 - v01) * tx;
    const val = clamp01(top + (bottom - top) * ty);

    normValues[i] = val;
    if (val < minNorm) minNorm = val;
    if (val > maxNorm) maxNorm = val;
    sumNorm += val;
  }

  const dx = pointB.x - pointA.x;
  const dy = pointB.y - pointA.y;
  const span = Math.max(1e-4, Math.hypot(dx, dy));
  const stepDist = span / Math.max(1, sampleCount - 1);
  let maxSlopeRad = 0;

  for (let i = 1; i < sampleCount; i++) {
    const dz = Math.abs(normValues[i] - normValues[i - 1]) * Math.max(0.05, reliefScale);
    const slope = Math.atan2(dz, stepDist);
    if (slope > maxSlopeRad) {
      maxSlopeRad = slope;
    }
  }

  const deltaNorm = Math.max(0, maxNorm - minNorm);
  return {
    normValues,
    deltaNorm,
    deltaScaled: deltaNorm * reliefScale,
    minNorm: Number.isFinite(minNorm) ? minNorm : 0,
    maxNorm: Number.isFinite(maxNorm) ? maxNorm : 0,
    meanNorm: sumNorm / sampleCount,
    maxSlopeDeg: (maxSlopeRad * 180) / Math.PI,
  };
}

interface CinemaAudioRig {
  audioCtx: AudioContext;
  stream: MediaStream;
  triggerTick: (kind: OpticalTickKind) => void;
  beginFadeOut: () => void;
  dispose: () => void;
}

/**
 * Synthesizes a -18dB low-pass detuned analog pad chord + precision optical ticks via Web Audio API.
 * Zero external audio files.
 */
function createCinemaAudioRig(): CinemaAudioRig | null {
  const AudioCtxCtor =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;

  if (!AudioCtxCtor) {
    return null;
  }

  const audioCtx = new AudioCtxCtor();
  void audioCtx.resume().catch(() => {
    // Autoplay without gesture (e.g. ?autodemo=1) keeps timeline running silently until interaction
  });

  const streamDest = audioCtx.createMediaStreamDestination();
  const masterGain = audioCtx.createGain();
  const monitorGain = audioCtx.createGain();

  // -18 dBFS comfortable master level (~0.125 linear amplitude)
  const targetMasterGain = 0.125;
  const now = audioCtx.currentTime;
  masterGain.gain.setValueAtTime(0.0001, now);
  masterGain.gain.exponentialRampToValueAtTime(targetMasterGain, now + 1.8);

  monitorGain.gain.setValueAtTime(0.85, now);

  masterGain.connect(streamDest);
  masterGain.connect(monitorGain);
  monitorGain.connect(audioCtx.destination);

  // Warm cascaded low-pass analog filter + slow LFO movement
  const lpPrimary = audioCtx.createBiquadFilter();
  lpPrimary.type = 'lowpass';
  lpPrimary.frequency.setValueAtTime(280, now);
  lpPrimary.Q.setValueAtTime(1.2, now);

  const lpSecondary = audioCtx.createBiquadFilter();
  lpSecondary.type = 'lowpass';
  lpSecondary.frequency.setValueAtTime(780, now);
  lpSecondary.Q.setValueAtTime(0.7, now);

  // Subtle stereo/spatial delay warmth
  const delayNode = audioCtx.createDelay(1.0);
  delayNode.delayTime.setValueAtTime(0.29, now);
  const delayFilter = audioCtx.createBiquadFilter();
  delayFilter.type = 'lowpass';
  delayFilter.frequency.setValueAtTime(620, now);
  const delayFeedback = audioCtx.createGain();
  delayFeedback.gain.setValueAtTime(0.22, now);
  const delayWet = audioCtx.createGain();
  delayWet.gain.setValueAtTime(0.24, now);

  lpPrimary.connect(lpSecondary);
  lpSecondary.connect(masterGain);

  lpSecondary.connect(delayNode);
  delayNode.connect(delayFilter);
  delayFilter.connect(delayFeedback);
  delayFeedback.connect(delayNode);
  delayFilter.connect(delayWet);
  delayWet.connect(masterGain);

  const oscillators: OscillatorNode[] = [];

  // Slow 0.065 Hz filter LFO
  const lfo = audioCtx.createOscillator();
  const lfoDepth = audioCtx.createGain();
  lfo.type = 'sine';
  lfo.frequency.setValueAtTime(0.065, now);
  lfoDepth.gain.setValueAtTime(105, now);
  lfo.connect(lfoDepth);
  lfoDepth.connect(lpPrimary.frequency);
  lfo.start(now);
  oscillators.push(lfo);

  // Detuned sine/triangle open fifth + ninth ambient pad voices (D2 - A2 - D3 - A3 - E4)
  const voices: ReadonlyArray<{
    freq: number;
    detuneCents: number;
    type: OscillatorType;
    gain: number;
  }> = [
    { freq: 73.42, detuneCents: -2.0, type: 'sine', gain: 0.34 },
    { freq: 110.0, detuneCents: -4.5, type: 'triangle', gain: 0.23 },
    { freq: 110.0, detuneCents: 4.5, type: 'sine', gain: 0.2 },
    { freq: 146.83, detuneCents: 3.0, type: 'triangle', gain: 0.18 },
    { freq: 220.0, detuneCents: -3.5, type: 'sine', gain: 0.12 },
    { freq: 329.63, detuneCents: 2.5, type: 'sine', gain: 0.06 },
  ];

  for (const v of voices) {
    const osc = audioCtx.createOscillator();
    const vGain = audioCtx.createGain();
    osc.type = v.type;
    osc.frequency.setValueAtTime(v.freq, now);
    osc.detune.setValueAtTime(v.detuneCents, now);
    vGain.gain.setValueAtTime(v.gain, now);
    osc.connect(vGain);
    vGain.connect(lpPrimary);
    osc.start(now);
    oscillators.push(osc);
  }

  let fadedOut = false;
  let disposed = false;

  const triggerTick = (kind: OpticalTickKind): void => {
    if (disposed || audioCtx.state === 'closed') return;
    if (audioCtx.state === 'suspended') {
      void audioCtx.resume().catch(() => {});
    }

    const t0 = audioCtx.currentTime;
    const tickFilter = audioCtx.createBiquadFilter();
    tickFilter.type = 'lowpass';
    tickFilter.frequency.setValueAtTime(2100, t0);

    const tickGain = audioCtx.createGain();
    const oscA = audioCtx.createOscillator();
    const oscB = audioCtx.createOscillator();

    let f1 = 1174.66;
    let f2 = 1760.0;
    let duration = 0.055;
    let peak = 0.16;

    if (kind === 'act') {
      f1 = 880.0;
      f2 = 1318.51;
      duration = 0.085;
      peak = 0.2;
    } else if (kind === 'laser') {
      f1 = 1318.51;
      f2 = 1975.53;
      duration = 0.095;
      peak = 0.18;
    } else if (kind === 'alert') {
      f1 = 659.25;
      f2 = 987.77;
      duration = 0.09;
      peak = 0.19;
    }

    oscA.type = 'sine';
    oscB.type = 'triangle';
    oscA.frequency.setValueAtTime(f1, t0);
    oscB.frequency.setValueAtTime(f2, t0);

    tickGain.gain.setValueAtTime(0.0001, t0);
    tickGain.gain.linearRampToValueAtTime(peak, t0 + 0.005);
    tickGain.gain.exponentialRampToValueAtTime(0.0001, t0 + duration);

    oscA.connect(tickFilter);
    oscB.connect(tickFilter);
    tickFilter.connect(tickGain);
    tickGain.connect(masterGain);

    oscA.start(t0);
    oscB.start(t0);
    oscA.stop(t0 + duration + 0.015);
    oscB.stop(t0 + duration + 0.015);
  };

  const beginFadeOut = (): void => {
    if (fadedOut || disposed || audioCtx.state === 'closed') return;
    fadedOut = true;
    const t0 = audioCtx.currentTime;
    masterGain.gain.cancelScheduledValues(t0);
    masterGain.gain.setValueAtTime(Math.max(0.0002, masterGain.gain.value), t0);
    masterGain.gain.exponentialRampToValueAtTime(0.0001, t0 + 2.1);
  };

  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    for (const osc of oscillators) {
      try {
        osc.stop();
        osc.disconnect();
      } catch {
        // Ignore already-stopped oscillator
      }
    }
    for (const track of streamDest.stream.getTracks()) {
      try {
        track.stop();
      } catch {
        // Ignore stopped track
      }
    }
    try {
      masterGain.disconnect();
      monitorGain.disconnect();
    } catch {
      // Ignore disconnect errors
    }
    if (audioCtx.state !== 'closed') {
      void audioCtx.close().catch(() => {});
    }
  };

  return {
    audioCtx,
    stream: streamDest.stream,
    triggerTick,
    beginFadeOut,
    dispose,
  };
}

function drawReticle(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  arm = 7,
  stroke = 'rgba(255, 255, 255, 0.32)'
): void {
  ctx.save();
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(Math.round(cx - arm) + 0.5, Math.round(cy) + 0.5);
  ctx.lineTo(Math.round(cx + arm) + 0.5, Math.round(cy) + 0.5);
  ctx.moveTo(Math.round(cx) + 0.5, Math.round(cy - arm) + 0.5);
  ctx.lineTo(Math.round(cx) + 0.5, Math.round(cy + arm) + 0.5);
  ctx.stroke();
  ctx.restore();
}

function drawMachinedPanel(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  borderStroke = 'rgba(255, 255, 255, 0.11)',
  fill = 'rgba(12, 14, 19, 0.88)'
): void {
  ctx.save();
  ctx.fillStyle = fill;
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = borderStroke;
  ctx.lineWidth = 1;
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
  // Subtle top machined specular hairline
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.07)';
  ctx.beginPath();
  ctx.moveTo(x + 1, y + 1.5);
  ctx.lineTo(x + w - 1, y + 1.5);
  ctx.stroke();
  ctx.restore();
}

function getActForTime(elapsedSec: number): ActDefinition {
  for (const act of ACTS) {
    if (elapsedSec >= act.startSec && elapsedSec < act.endSec) {
      return act;
    }
  }
  return ACTS[ACTS.length - 1];
}

export const PromoVideoDirector: React.FC<PromoVideoDirectorProps> = ({
  viewportRef,
  specimens,
  activeSpecimen,
  depthResult,
  provider,
  runInference,
  getCachedDepth,
  onSelectSpecimen,
  onChangeRenderMode,
  onChangeReliefScale,
  onChangeSunVector,
  onChangeTransect,
}) => {
  const [phase, setPhase] = useState<DirectorPhase>('idle');
  const [runMode, setRunMode] = useState<DirectorRunMode>('export');
  const [preflightStep, setPreflightStep] = useState<string>('');
  const [elapsedSec, setElapsedSec] = useState<number>(0);
  const [currentActIndex, setCurrentActIndex] = useState<number>(1);
  const [lastDownloadUrl, setLastDownloadUrl] = useState<string | null>(null);
  const [lastDownloadFilename, setLastDownloadFilename] = useState<string>(
    'StrataLens_AI_OpenBuild_1080p.mp4'
  );

  // Live latest props stored in refs so 60fps rAF loop never stales or restarts
  const latestPropsRef = useRef({
    specimens,
    activeSpecimen,
    depthResult,
    provider,
    runInference,
    getCachedDepth,
    onSelectSpecimen,
    onChangeRenderMode,
    onChangeReliefScale,
    onChangeSunVector,
    onChangeTransect,
  });
  latestPropsRef.current = {
    specimens,
    activeSpecimen,
    depthResult,
    provider,
    runInference,
    getCachedDepth,
    onSelectSpecimen,
    onChangeRenderMode,
    onChangeReliefScale,
    onChangeSunVector,
    onChangeTransect,
  };

  const miniMonitorCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const masterCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const isSessionActiveRef = useRef<boolean>(false);
  const cancelledRef = useRef<boolean>(false);
  const rafIdRef = useRef<number | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const canvasStreamRef = useRef<MediaStream | null>(null);
  const combinedStreamRef = useRef<MediaStream | null>(null);
  const audioRigRef = useRef<CinemaAudioRig | null>(null);
  const localDepthMapRef = useRef<Map<string, DepthTensorResult>>(new Map());
  const lastBlobUrlRef = useRef<string | null>(null);
  const autoDemoTriggeredRef = useRef<boolean>(false);

  // Keep localDepthMapRef updated whenever depthResult arrives
  useEffect(() => {
    if (depthResult && depthResult.specimenId) {
      localDepthMapRef.current.set(depthResult.specimenId, depthResult);
    }
  }, [depthResult]);

  const teardownSession = useCallback(
    (opts: { cancelled: boolean }) => {
      if (opts.cancelled) {
        cancelledRef.current = true;
      }

      if (rafIdRef.current !== null) {
        cancelAnimationFrame(rafIdRef.current);
        rafIdRef.current = null;
      }

      // Release programmatic camera lock back to interactive OrbitControls
      viewportRef.current?.setCameraPose(null);

      // Stop MediaRecorder cleanly if still active
      const recorder = mediaRecorderRef.current;
      mediaRecorderRef.current = null;
      if (recorder && recorder.state !== 'inactive') {
        try {
          recorder.stop();
        } catch {
          // Ignore recorder stop exceptions
        }
      }

      // Stop all video & combined MediaStream tracks
      if (combinedStreamRef.current) {
        for (const track of combinedStreamRef.current.getTracks()) {
          try {
            track.stop();
          } catch {
            // Ignore
          }
        }
        combinedStreamRef.current = null;
      }

      if (canvasStreamRef.current) {
        for (const track of canvasStreamRef.current.getTracks()) {
          try {
            track.stop();
          } catch {
            // Ignore
          }
        }
        canvasStreamRef.current = null;
      }

      // Close AudioContext & stop procedural synth oscillators
      if (audioRigRef.current) {
        audioRigRef.current.dispose();
        audioRigRef.current = null;
      }

      isSessionActiveRef.current = false;
      setPhase('idle');
      setPreflightStep('');
    },
    [viewportRef]
  );

  // Guarantee strict cleanup on component unmount
  useEffect(() => {
    return () => {
      teardownSession({ cancelled: true });
      if (lastBlobUrlRef.current) {
        URL.revokeObjectURL(lastBlobUrlRef.current);
        lastBlobUrlRef.current = null;
      }
    };
  }, [teardownSession]);

  const startDirector = useCallback(
    async (mode: DirectorRunMode) => {
      if (isSessionActiveRef.current) return;
      isSessionActiveRef.current = true;
      cancelledRef.current = false;

      setRunMode(mode);
      setPhase('preflight');
      setElapsedSec(0);
      setCurrentActIndex(1);

      const {
        specimens: currentSpecimens,
        runInference: inferFn,
        getCachedDepth: getCachedFn,
        onSelectSpecimen: selectSpecimenFn,
        onChangeRenderMode: setModeFn,
        onChangeReliefScale: setReliefFn,
        onChangeSunVector: setSunFn,
        onChangeTransect: setTransectFn,
      } = latestPropsRef.current;

      const primarySpecimen =
        currentSpecimens.find((s) => s.id === 'canyon-strata') ?? currentSpecimens[0];
      const failureSpecimen =
        currentSpecimens.find((s) => s.id === 'failure-specular-mirror') ??
        currentSpecimens.find((s) => s.category === 'failure-case') ??
        currentSpecimens[currentSpecimens.length - 1];

      if (!primarySpecimen) {
        teardownSession({ cancelled: true });
        return;
      }

      try {
        // 1. Authentic Live AI Pre-Flight: Warm Specimen 1 ('canyon-strata')
        let primaryDepth =
          getCachedFn(primarySpecimen.id) ?? localDepthMapRef.current.get(primarySpecimen.id);
        if (!primaryDepth) {
          setPreflightStep('SPECIMEN 01/02 · CANYON STRATA');
          selectSpecimenFn(primarySpecimen);
          primaryDepth = await inferFn(primarySpecimen);
        }
        localDepthMapRef.current.set(primarySpecimen.id, primaryDepth);
        if (cancelledRef.current) return;

        // 2. Authentic Live AI Pre-Flight: Warm Failure Case #1 ('failure-specular-mirror')
        if (failureSpecimen && failureSpecimen.id !== primarySpecimen.id) {
          let failureDepth =
            getCachedFn(failureSpecimen.id) ?? localDepthMapRef.current.get(failureSpecimen.id);
          if (!failureDepth) {
            setPreflightStep('SPECIMEN 02/02 · SPECULAR MIRROR');
            failureDepth = await inferFn(failureSpecimen);
          }
          localDepthMapRef.current.set(failureSpecimen.id, failureDepth);
        }
        if (cancelledRef.current) return;

        // 3. Lock active specimen & depth tensor onto Specimen 1 prior to 00:00.0
        setPreflightStep('LOCKING 1080P60 CINEMA PIPELINE');
        selectSpecimenFn(primarySpecimen);
        const lockedPrimary = await inferFn(primarySpecimen);
        localDepthMapRef.current.set(primarySpecimen.id, lockedPrimary);
        if (cancelledRef.current) return;

        setModeFn('lit-relief');
        setTransectFn(false);
        setReliefFn(0.0);
        setSunFn({ azimuthDeg: 312, elevationDeg: 26 });

        // Allow 2 animation frames for WebGL texture & uniform settle before Frame 0
        await new Promise<void>((resolve) =>
          requestAnimationFrame(() => requestAnimationFrame(() => resolve()))
        );
        if (cancelledRef.current) return;

        // 4. Create offscreen 1920x1080 Master Cinema Canvas
        let masterCanvas = masterCanvasRef.current;
        if (!masterCanvas) {
          masterCanvas = document.createElement('canvas');
          masterCanvasRef.current = masterCanvas;
        }
        masterCanvas.width = MASTER_W;
        masterCanvas.height = MASTER_H;
        const masterCtx = masterCanvas.getContext('2d', { alpha: false });
        if (!masterCtx) {
          teardownSession({ cancelled: true });
          return;
        }

        // 5. Boot procedural Web Audio API analog synth soundtrack
        const audioRig = createCinemaAudioRig();
        audioRigRef.current = audioRig;

        // 6. Configure native 12 Mbps MediaRecorder if mode === 'export'
        if (mode === 'export' && typeof MediaRecorder !== 'undefined') {
          const { mimeType, extension } = negotiateRecorderMime();
          const exportName = `StrataLens_AI_OpenBuild_1080p.${extension}`;
          setLastDownloadFilename(exportName);

          const canvasStream = masterCanvas.captureStream(TARGET_FPS);
          canvasStreamRef.current = canvasStream;

          const tracks: MediaStreamTrack[] = [...canvasStream.getVideoTracks()];
          if (audioRig) {
            tracks.push(...audioRig.stream.getAudioTracks());
          }
          const combinedStream = new MediaStream(tracks);
          combinedStreamRef.current = combinedStream;

          const recorderOptions: MediaRecorderOptions = {
            videoBitsPerSecond: VIDEO_BITRATE_BPS,
            audioBitsPerSecond: AUDIO_BITRATE_BPS,
          };
          if (mimeType) {
            recorderOptions.mimeType = mimeType;
          }

          const chunks: BlobPart[] = [];
          const recorder = new MediaRecorder(combinedStream, recorderOptions);
          mediaRecorderRef.current = recorder;

          recorder.ondataavailable = (ev: BlobEvent) => {
            if (ev.data && ev.data.size > 0) {
              chunks.push(ev.data);
            }
          };

          recorder.onerror = () => {
            teardownSession({ cancelled: true });
          };

          recorder.onstop = () => {
            if (cancelledRef.current || chunks.length === 0) {
              return;
            }
            const blobType = mimeType || (extension === 'mp4' ? 'video/mp4' : 'video/webm');
            const videoBlob = new Blob(chunks, { type: blobType });
            if (lastBlobUrlRef.current) {
              URL.revokeObjectURL(lastBlobUrlRef.current);
            }
            const blobUrl = URL.createObjectURL(videoBlob);
            lastBlobUrlRef.current = blobUrl;
            setLastDownloadUrl(blobUrl);

            const anchor = document.createElement('a');
            anchor.href = blobUrl;
            anchor.download = exportName;
            document.body.appendChild(anchor);
            anchor.click();
            document.body.removeChild(anchor);
          };

          recorder.start(250);
        }

        // 7. Enter 75.0s 60fps 5-Act Automated Choreography Loop
        setPhase('running');
        setPreflightStep('');

        const applied = {
          specimenId: primarySpecimen.id,
          renderMode: 'lit-relief' as RenderMode,
          reliefQuant: 0,
          sunKey: '312:26',
          transectKey: 'off',
          actIndex: 1,
          scanTriggered: false,
          fadeScheduled: false,
        };

        audioRig?.triggerTick('act');

        const tStartMs = performance.now();
        let lastUiSyncMs = 0;

        const renderCinemaFrame = (tSec: number) => {
          const propsNow = latestPropsRef.current;
          const act = getActForTime(tSec);

          // Act transition optical sound cue
          if (act.index !== applied.actIndex) {
            applied.actIndex = act.index;
            audioRig?.triggerTick(act.index === 4 ? 'alert' : 'act');
          }

          // Determine target specimen, shader mode, relief, sun vector, transect, and camera pose
          let targetSpecimen: SpecimenItem = primarySpecimen;
          let targetMode: RenderMode = 'lit-relief';
          let targetRelief = 0.38;
          let targetSun: SunVector = { azimuthDeg: 312, elevationDeg: 26 };
          let targetTransectActive = false;
          let targetPtA: NormalizedPoint = { x: 0.16, y: 0.68 };
          let targetPtB: NormalizedPoint = { x: 0.84, y: 0.3 };
          let cameraPose: ViewportCameraPose = {
            azimuthRad: 0.25,
            polarRad: 0.92,
            distance: 1.95,
            targetX: 0,
            targetY: 0,
            targetZ: 0,
          };

          if (tSec < 10.0) {
            // ACT I (00s - 10s): Hook — Laser Scan Morph & Relief Rise 0.00 -> 0.38
            const u = tSec / 10.0;
            const easeCam = easeInOutCubic(u);
            targetSpecimen = primarySpecimen;
            targetMode = 'lit-relief';

            if (!applied.scanTriggered && tSec >= 0.06) {
              applied.scanTriggered = true;
              viewportRef.current?.triggerScanMorph();
              audioRig?.triggerTick('laser');
            }

            const riseProgress = easeOutCubic((tSec - 0.55) / 3.4);
            targetRelief = Number((0.38 * riseProgress).toFixed(3));
            targetSun = {
              azimuthDeg: Math.round(lerp(295, 322, easeCam)),
              elevationDeg: Math.round(lerp(32, 24, easeCam)),
            };
            cameraPose = {
              azimuthRad: lerp(-0.48, 0.28, easeCam),
              polarRad: lerp(0.54, 0.96, easeCam),
              distance: lerp(2.32, 1.88, easeCam),
              targetX: 0,
              targetY: 0,
              targetZ: 0,
            };
          } else if (tSec < 26.0) {
            // ACT II (10s - 26s): Edge AI & 4 Custom GLSL Shader Modes
            const local = tSec - 10.0;
            const u = local / 16.0;
            targetSpecimen = primarySpecimen;
            targetRelief = 0.38;

            if (local < 3.4) {
              targetMode = 'lit-relief';
            } else if (local < 7.8) {
              targetMode = 'topo-isolines';
            } else if (local < 11.5) {
              targetMode = 'hypsometric';
            } else if (local < 14.3) {
              targetMode = 'point-matrix';
            } else {
              targetMode = 'lit-relief';
            }

            targetSun = {
              azimuthDeg: Math.round(lerp(322, 265, u)),
              elevationDeg: 25,
            };
            cameraPose = {
              azimuthRad: lerp(0.28, 1.46, easeInOutCubic(u)),
              polarRad: 0.94 - 0.1 * Math.sin(u * Math.PI),
              distance: lerp(1.88, 1.78, Math.sin(u * Math.PI)),
              targetX: 0,
              targetY: 0,
              targetZ: 0,
            };
          } else if (tSec < 46.0) {
            // ACT III (26s - 46s): Raking Sun Relighting (40° -> 310°) + A -> B Elevation Profiler
            const local = tSec - 26.0;
            targetSpecimen = primarySpecimen;
            targetMode = 'lit-relief';
            targetRelief = 0.4;

            if (local < 9.5) {
              // Sub-act III.A: Raking Sun Sweep 40° -> 310° at low 14°..28° elevation
              const sunU = easeInOutCubic(local / 9.5);
              const az = Math.round(lerp(40, 310, sunU));
              const el = Math.round(14 + 12 * Math.sin(sunU * Math.PI));
              targetSun = { azimuthDeg: az, elevationDeg: el };
              targetTransectActive = false;

              cameraPose = {
                azimuthRad: lerp(1.46, 1.88, sunU),
                polarRad: lerp(0.94, 0.86, sunU),
                distance: 1.86,
                targetX: 0,
                targetY: 0,
                targetZ: 0,
              };
            } else {
              // Sub-act III.B: Live A -> B Laser Transect & Elevation Sparkline
              const trU = clamp01((local - 9.5) / 10.5);
              const sweepExtend = easeOutCubic(Math.min(1, (local - 9.5) / 2.2));
              targetSun = { azimuthDeg: 310, elevationDeg: 20 };
              targetTransectActive = true;
              targetPtA = { x: 0.16, y: 0.68 };
              targetPtB = {
                x: Number(lerp(0.26, 0.84, sweepExtend).toFixed(3)),
                y: Number(lerp(0.62, 0.3, sweepExtend).toFixed(3)),
              };

              cameraPose = {
                azimuthRad: lerp(1.88, 2.38, easeInOutCubic(trU)),
                polarRad: lerp(0.86, 0.95, easeInOutCubic(trU)),
                distance: 1.9,
                targetX: 0,
                targetY: 0,
                targetZ: 0,
              };
            }
          } else if (tSec < 62.0) {
            // ACT IV (46s - 62s): Testing & Honest Failure Case #1 ('failure-specular-mirror')
            const local = tSec - 46.0;
            const u = local / 16.0;
            targetSpecimen = failureSpecimen ?? primarySpecimen;
            targetRelief = 0.42;

            if (local < 7.5) {
              targetMode = 'lit-relief';
            } else if (local < 13.5) {
              targetMode = 'topo-isolines';
            } else {
              targetMode = 'lit-relief';
            }

            targetSun = {
              azimuthDeg: Math.round(lerp(285, 335, u)),
              elevationDeg: 22,
            };
            targetTransectActive = true;
            targetPtA = { x: 0.24, y: 0.18 };
            targetPtB = { x: 0.76, y: 0.82 };

            cameraPose = {
              azimuthRad: lerp(-0.52, 0.54, easeInOutCubic(u)),
              polarRad: 0.92 - 0.06 * Math.sin(u * Math.PI),
              distance: 1.94,
              targetX: 0,
              targetY: 0,
              targetZ: 0,
            };
          } else {
            // ACT V (62s - 75s): High-Angle Isometric Hero Orbit & Closing Architecture Lockup
            const local = tSec - 62.0;
            const u = clamp01(local / 13.0);
            targetSpecimen = primarySpecimen;
            targetMode = 'lit-relief';
            targetRelief = 0.38;
            targetTransectActive = false;
            targetSun = {
              azimuthDeg: Math.round(lerp(300, 328, u)),
              elevationDeg: 23,
            };

            cameraPose = {
              azimuthRad: lerp(0.18, 0.96, easeInOutCubic(u)),
              polarRad: lerp(0.84, 0.78, easeInOutCubic(u)),
              distance: lerp(1.9, 2.08, easeInOutCubic(u)),
              targetX: 0,
              targetY: 0,
              targetZ: 0,
            };
          }

          // Schedule smooth audio fade-out near 72.8s
          if (!applied.fadeScheduled && tSec >= 72.8) {
            applied.fadeScheduled = true;
            audioRig?.beginFadeOut();
          }

          // Deduplicated state sync to host App
          if (targetSpecimen.id !== applied.specimenId) {
            applied.specimenId = targetSpecimen.id;
            propsNow.onSelectSpecimen(targetSpecimen);
          }

          if (targetMode !== applied.renderMode) {
            applied.renderMode = targetMode;
            propsNow.onChangeRenderMode(targetMode);
            audioRig?.triggerTick('shader');
          }

          const reliefQ = Math.round(targetRelief * 200);
          if (reliefQ !== applied.reliefQuant) {
            applied.reliefQuant = reliefQ;
            propsNow.onChangeReliefScale(targetRelief);
          }

          const sunKey = `${targetSun.azimuthDeg}:${targetSun.elevationDeg}`;
          if (sunKey !== applied.sunKey) {
            applied.sunKey = sunKey;
            propsNow.onChangeSunVector(targetSun);
          }

          const transectKey = targetTransectActive
            ? `1:${targetPtA.x.toFixed(2)},${targetPtA.y.toFixed(2)}->${targetPtB.x.toFixed(2)},${targetPtB.y.toFixed(2)}`
            : '0';
          if (transectKey !== applied.transectKey) {
            const wasOff = applied.transectKey === '0' || applied.transectKey === 'off';
            applied.transectKey = transectKey;
            if (targetTransectActive) {
              propsNow.onChangeTransect(true, targetPtA, targetPtB);
              if (wasOff) {
                audioRig?.triggerTick('laser');
              }
            } else {
              propsNow.onChangeTransect(false);
            }
          }

          // Imperative 60fps camera override on Three.js Viewport3D
          viewportRef.current?.setCameraPose(cameraPose);

          // Resolve authentic live DepthTensorResult for active specimen
          const activeDepth =
            localDepthMapRef.current.get(targetSpecimen.id) ??
            propsNow.getCachedDepth(targetSpecimen.id) ??
            propsNow.depthResult;

          const realProvider =
            activeDepth?.provider ??
            (propsNow.provider === 'Initializing' ? 'WebGPU' : propsNow.provider);
          const realDtype = activeDepth?.dtype ?? (realProvider === 'WebGPU' ? 'fp32' : 'q8');
          const realTensorW = activeDepth?.width ?? 518;
          const realTensorH = activeDepth?.height ?? 388;
          const realMs = activeDepth ? Math.max(1, Math.round(activeDepth.inferenceMs)) : 136;

          // =====================================================================
          // MASTER 1920x1080 CINEMA CANVAS COMPOSITOR
          // =====================================================================
          masterCtx.fillStyle = '#07080A';
          masterCtx.fillRect(0, 0, MASTER_W, MASTER_H);

          // Subtle optical radial vignette in void
          const bgGrad = masterCtx.createRadialGradient(
            MASTER_W * 0.5,
            MASTER_H * 0.48,
            120,
            MASTER_W * 0.5,
            MASTER_H * 0.48,
            MASTER_W * 0.62
          );
          bgGrad.addColorStop(0, 'rgba(22, 28, 40, 0.34)');
          bgGrad.addColorStop(1, '#07080A');
          masterCtx.fillStyle = bgGrad;
          masterCtx.fillRect(0, 0, MASTER_W, MASTER_H);

          const topBarH = 68;
          const bottomBarH = 88;
          const stageY = topBarH;
          const stageH = MASTER_H - topBarH - bottomBarH; // 924px
          const isSplitActIV = act.index === 4;

          const glCanvas = viewportRef.current?.getCanvas();
          if (glCanvas && glCanvas.width > 0 && glCanvas.height > 0) {
            const availX = isSplitActIV ? 52 : 0;
            const availY = isSplitActIV ? stageY + 18 : stageY;
            const availW = isSplitActIV ? 1004 : MASTER_W;
            const availH = isSplitActIV ? stageH - 126 : stageH;

            const srcAspect = glCanvas.width / glCanvas.height;
            const dstAspect = availW / availH;

            let drawW = availW;
            let drawH = availH;
            if (srcAspect > dstAspect) {
              drawH = availW / srcAspect;
            } else {
              drawW = availH * srcAspect;
            }
            const drawX = availX + (availW - drawW) * 0.5;
            const drawY = availY + (availH - drawH) * 0.5;

            if (isSplitActIV) {
              drawMachinedPanel(
                masterCtx,
                availX,
                availY,
                availW,
                availH,
                'rgba(244, 63, 94, 0.38)',
                '#07080A'
              );
            }

            masterCtx.drawImage(glCanvas, drawX, drawY, drawW, drawH);

            if (isSplitActIV) {
              // Live Failure Viewport Header Strip
              drawMachinedPanel(
                masterCtx,
                availX + 16,
                availY + 16,
                468,
                34,
                'rgba(244, 63, 94, 0.45)',
                'rgba(12, 14, 19, 0.90)'
              );
              masterCtx.fillStyle = '#F43F5E';
              masterCtx.beginPath();
              masterCtx.arc(availX + 32, availY + 33, 4, 0, Math.PI * 2);
              masterCtx.fill();

              masterCtx.font = '600 11px "JetBrains Mono", monospace';
              masterCtx.fillStyle = '#ECEFF4';
              masterCtx.textBaseline = 'middle';
              masterCtx.fillText(
                `LIVE 3D FAILURE SPECIMEN · ${targetMode.toUpperCase()}`,
                availX + 46,
                availY + 33
              );
            }
          }

          // Editorial Letterbox Bars (Top & Bottom)
          masterCtx.fillStyle = '#07080A';
          masterCtx.fillRect(0, 0, MASTER_W, topBarH);
          masterCtx.fillRect(0, MASTER_H - bottomBarH, MASTER_W, bottomBarH);

          masterCtx.strokeStyle = 'rgba(255, 255, 255, 0.09)';
          masterCtx.lineWidth = 1;
          masterCtx.beginPath();
          masterCtx.moveTo(0, topBarH + 0.5);
          masterCtx.lineTo(MASTER_W, topBarH + 0.5);
          masterCtx.moveTo(0, MASTER_H - bottomBarH + 0.5);
          masterCtx.lineTo(MASTER_W, MASTER_H - bottomBarH + 0.5);
          masterCtx.stroke();

          // 1px Precision Optical '+' Corner Reticles
          drawReticle(masterCtx, 34, topBarH + 26, 7);
          drawReticle(masterCtx, MASTER_W - 34, topBarH + 26, 7);
          drawReticle(masterCtx, 34, MASTER_H - bottomBarH - 26, 7);
          drawReticle(masterCtx, MASTER_W - 34, MASTER_H - bottomBarH - 26, 7);

          // Top-Left Authentic Live AI Telemetry Pill
          const pillText = `ONNX ${realProvider} (${realDtype}) · Depth Anything V2 · ${realTensorW}x${realTensorH} · ${realMs}ms · 0 API Keys`;
          masterCtx.font = '500 13px "JetBrains Mono", monospace';
          const pillTextW = masterCtx.measureText(pillText).width;
          const pillW = Math.ceil(pillTextW + 52);
          drawMachinedPanel(
            masterCtx,
            34,
            15,
            pillW,
            38,
            'rgba(255, 255, 255, 0.12)',
            'rgba(14, 16, 21, 0.92)'
          );

          // Signal Emerald / Alert Coral hardware lock LED
          masterCtx.fillStyle = isSplitActIV ? '#F43F5E' : '#10B981';
          masterCtx.beginPath();
          masterCtx.arc(52, 34, 4.5, 0, Math.PI * 2);
          masterCtx.fill();

          masterCtx.fillStyle = '#ECEFF4';
          masterCtx.textBaseline = 'middle';
          masterCtx.fillText(pillText, 68, 34.5);

          // Top-Right Act Badge & Tabular Timecode
          const tcLabel = `ACT ${act.code}/05 · ${act.shortTitle}   |   TC ${formatTimecode(tSec)} / 01:15.0`;
          masterCtx.font = '500 12.5px "JetBrains Mono", monospace';
          const tcW = Math.ceil(masterCtx.measureText(tcLabel).width + 36);
          const tcX = MASTER_W - 34 - tcW;
          drawMachinedPanel(
            masterCtx,
            tcX,
            15,
            tcW,
            38,
            'rgba(255, 255, 255, 0.10)',
            'rgba(14, 16, 21, 0.92)'
          );
          masterCtx.fillStyle = '#B8C0CC';
          masterCtx.fillText(tcLabel, tcX + 18, 34.5);

          // =====================================================================
          // ACT-SPECIFIC SCIENTIFIC HUD OVERLAYS ON 1920x1080 CANVAS
          // =====================================================================
          if (act.index === 2) {
            // Act II: 4-Mode Custom GLSL Shader Pipeline Indicator Card
            const cardW = 336;
            const cardH = 178;
            const cardX = MASTER_W - cardW - 56;
            const cardY = topBarH + 34;
            drawMachinedPanel(
              masterCtx,
              cardX,
              cardY,
              cardW,
              cardH,
              'rgba(56, 189, 248, 0.25)',
              'rgba(12, 14, 19, 0.88)'
            );

            masterCtx.font = '600 10.5px "JetBrains Mono", monospace';
            masterCtx.fillStyle = '#8A91A0';
            masterCtx.fillText('CUSTOM GLSL SHADER DIAGNOSTICS', cardX + 18, cardY + 23);

            const shaderRows: ReadonlyArray<{ id: RenderMode; label: string; tag: string }> = [
              { id: 'lit-relief', label: '01 · LIT RELIEF', tag: 'RAY SHADOWS' },
              { id: 'hypsometric', label: '02 · HYPSOMETRIC', tag: 'TURBO LUT' },
              { id: 'topo-isolines', label: '03 · TOPO ISOLINES', tag: 'GLSL fwidth()' },
              { id: 'point-matrix', label: '04 · POINT MATRIX', tag: '36.3K LIDAR' },
            ];

            shaderRows.forEach((row, idx) => {
              const ry = cardY + 42 + idx * 31;
              const isActive = targetMode === row.id;
              if (isActive) {
                masterCtx.fillStyle = 'rgba(56, 189, 248, 0.15)';
                masterCtx.fillRect(cardX + 12, ry, cardW - 24, 25);
                masterCtx.strokeStyle = 'rgba(56, 189, 248, 0.55)';
                masterCtx.strokeRect(cardX + 12.5, ry + 0.5, cardW - 25, 24);
              }
              masterCtx.font = isActive
                ? '600 12px "JetBrains Mono", monospace'
                : '400 12px "JetBrains Mono", monospace';
              masterCtx.fillStyle = isActive ? '#38BDF8' : '#8A91A0';
              masterCtx.fillText(row.label, cardX + 22, ry + 13);

              masterCtx.font = '500 10px "JetBrains Mono", monospace';
              masterCtx.fillStyle = isActive ? '#ECEFF4' : 'rgba(138, 145, 160, 0.65)';
              const tw = masterCtx.measureText(row.tag).width;
              masterCtx.fillText(row.tag, cardX + cardW - 22 - tw, ry + 13);
            });
          } else if (act.index === 3) {
            const local = tSec - 26.0;
            // Always show Raking Solar Vector Telemetry Badge in Act III
            const sunCardW = 310;
            const sunCardH = 112;
            const sunCardX = MASTER_W - sunCardW - 56;
            const sunCardY = topBarH + 32;
            drawMachinedPanel(
              masterCtx,
              sunCardX,
              sunCardY,
              sunCardW,
              sunCardH,
              'rgba(245, 158, 11, 0.35)',
              'rgba(12, 14, 19, 0.90)'
            );

            // Mini Polar Sun Compass on Canvas
            const dialCx = sunCardX + 54;
            const dialCy = sunCardY + 58;
            const dialR = 34;
            masterCtx.strokeStyle = 'rgba(255, 255, 255, 0.14)';
            masterCtx.lineWidth = 1;
            masterCtx.beginPath();
            masterCtx.arc(dialCx, dialCy, dialR, 0, Math.PI * 2);
            masterCtx.stroke();
            masterCtx.beginPath();
            masterCtx.arc(dialCx, dialCy, dialR * 0.52, 0, Math.PI * 2);
            masterCtx.stroke();

            const azRad = ((targetSun.azimuthDeg - 90) * Math.PI) / 180;
            const elNorm = 1 - clamp01((targetSun.elevationDeg - 5) / 83);
            const puckR = dialR * (0.2 + 0.72 * elNorm);
            const px = dialCx + Math.cos(azRad) * puckR;
            const py = dialCy + Math.sin(azRad) * puckR;

            masterCtx.strokeStyle = '#F59E0B';
            masterCtx.lineWidth = 1.8;
            masterCtx.beginPath();
            masterCtx.moveTo(dialCx, dialCy);
            masterCtx.lineTo(px, py);
            masterCtx.stroke();

            masterCtx.fillStyle = '#F59E0B';
            masterCtx.beginPath();
            masterCtx.arc(px, py, 5, 0, Math.PI * 2);
            masterCtx.fill();

            masterCtx.font = '600 10.5px "JetBrains Mono", monospace';
            masterCtx.fillStyle = '#F59E0B';
            masterCtx.fillText('RAKING SUN VECTOR', sunCardX + 106, sunCardY + 30);

            masterCtx.font = '600 18px "JetBrains Mono", monospace';
            masterCtx.fillStyle = '#ECEFF4';
            masterCtx.fillText(
              `AZ ${String(targetSun.azimuthDeg).padStart(3, '0')}° · EL ${String(
                targetSun.elevationDeg
              ).padStart(2, '0')}°`,
              sunCardX + 106,
              sunCardY + 58
            );

            masterCtx.font = '400 10.5px "JetBrains Mono", monospace';
            masterCtx.fillStyle = '#8A91A0';
            masterCtx.fillText('RAY-MARCHED SELF-SHADOWS', sunCardX + 106, sunCardY + 84);

            // Sub-Act III.B (35.5s - 46.0s): Live Animated A -> B Elevation Sparkline & dZ Card
            if (local >= 9.5) {
              const cardEnter = easeOutCubic((local - 9.5) / 0.65);
              const profile = sampleBilinearTransect(
                activeDepth,
                targetPtA,
                targetPtB,
                targetRelief,
                64
              );

              if (profile) {
                const profW = 540;
                const profH = 216;
                const profX = MASTER_W - profW - 56;
                const profY =
                  MASTER_H - bottomBarH - profH - 28 + Math.round((1 - cardEnter) * 24);

                masterCtx.save();
                masterCtx.globalAlpha = cardEnter;
                drawMachinedPanel(
                  masterCtx,
                  profX,
                  profY,
                  profW,
                  profH,
                  'rgba(56, 189, 248, 0.42)',
                  'rgba(10, 12, 17, 0.92)'
                );

                masterCtx.font = '600 11px "JetBrains Mono", monospace';
                masterCtx.fillStyle = '#38BDF8';
                masterCtx.fillText(
                  'LIVE TRANSECT METROLOGY · A -> B (64-PT BILINEAR)',
                  profX + 20,
                  profY + 24
                );

                // KPI Readouts
                const kpis = [
                  { label: 'DELTA RELIEF (ΔZ)', val: profile.deltaScaled.toFixed(3), accent: '#38BDF8' },
                  { label: 'NORM SPAN', val: profile.deltaNorm.toFixed(3), accent: '#ECEFF4' },
                  { label: 'MEAN ELEV', val: profile.meanNorm.toFixed(3), accent: '#ECEFF4' },
                  {
                    label: 'MAX SLOPE',
                    val: `${profile.maxSlopeDeg.toFixed(1)}°`,
                    accent: '#F59E0B',
                  },
                ];

                kpis.forEach((k, idx) => {
                  const kx = profX + 20 + idx * 127;
                  masterCtx.font = '500 9.5px "JetBrains Mono", monospace';
                  masterCtx.fillStyle = '#8A91A0';
                  masterCtx.fillText(k.label, kx, profY + 48);

                  masterCtx.font = '600 15px "JetBrains Mono", monospace';
                  masterCtx.fillStyle = k.accent;
                  masterCtx.fillText(k.val, kx, profY + 68);
                });

                // Plot area for live cyan sparkline
                const plotX = profX + 20;
                const plotY = profY + 88;
                const plotW = profW - 40;
                const plotH = 104;

                masterCtx.fillStyle = 'rgba(7, 8, 10, 0.75)';
                masterCtx.fillRect(plotX, plotY, plotW, plotH);
                masterCtx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
                masterCtx.strokeRect(plotX + 0.5, plotY + 0.5, plotW - 1, plotH - 1);

                // Subtle horizontal gridlines
                masterCtx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
                masterCtx.beginPath();
                for (let g = 1; g <= 3; g++) {
                  const gy = Math.round(plotY + (plotH * g) / 4) + 0.5;
                  masterCtx.moveTo(plotX, gy);
                  masterCtx.lineTo(plotX + plotW, gy);
                }
                masterCtx.stroke();

                const revealFrac = clamp01((local - 9.7) / 2.6);
                const maxIdx = Math.max(
                  2,
                  Math.min(
                    profile.normValues.length,
                    Math.ceil(profile.normValues.length * revealFrac)
                  )
                );
                const denom = Math.max(0.05, profile.maxNorm - profile.minNorm);

                const getPt = (idx: number) => {
                  const pxPlot = plotX + (idx / (profile.normValues.length - 1)) * plotW;
                  const normY = (profile.normValues[idx] - profile.minNorm) / denom;
                  const pyPlot = plotY + plotH - 10 - normY * (plotH - 20);
                  return { x: pxPlot, y: pyPlot };
                };

                // Area fill under elevation curve
                const areaGrad = masterCtx.createLinearGradient(0, plotY, 0, plotY + plotH);
                areaGrad.addColorStop(0, 'rgba(56, 189, 248, 0.34)');
                areaGrad.addColorStop(1, 'rgba(56, 189, 248, 0.02)');

                masterCtx.beginPath();
                const firstPt = getPt(0);
                masterCtx.moveTo(firstPt.x, plotY + plotH - 2);
                for (let i = 0; i < maxIdx; i++) {
                  const p = getPt(i);
                  masterCtx.lineTo(p.x, p.y);
                }
                const lastPt = getPt(maxIdx - 1);
                masterCtx.lineTo(lastPt.x, plotY + plotH - 2);
                masterCtx.closePath();
                masterCtx.fillStyle = areaGrad;
                masterCtx.fill();

                // Laser Cyan Sparkline Stroke
                masterCtx.beginPath();
                for (let i = 0; i < maxIdx; i++) {
                  const p = getPt(i);
                  if (i === 0) masterCtx.moveTo(p.x, p.y);
                  else masterCtx.lineTo(p.x, p.y);
                }
                masterCtx.strokeStyle = '#38BDF8';
                masterCtx.lineWidth = 2.2;
                masterCtx.stroke();

                // Active laser scrub cursor along curve
                const scrubT = ((local - 9.5) * 0.28) % 1;
                const scrubIdx = Math.min(
                  maxIdx - 1,
                  Math.floor(scrubT * (profile.normValues.length - 1))
                );
                const scrubPt = getPt(scrubIdx);
                masterCtx.strokeStyle = 'rgba(56, 189, 248, 0.45)';
                masterCtx.lineWidth = 1;
                masterCtx.beginPath();
                masterCtx.moveTo(scrubPt.x, plotY + 2);
                masterCtx.lineTo(scrubPt.x, plotY + plotH - 2);
                masterCtx.stroke();

                masterCtx.fillStyle = '#ECEFF4';
                masterCtx.beginPath();
                masterCtx.arc(scrubPt.x, scrubPt.y, 4, 0, Math.PI * 2);
                masterCtx.fill();

                // A and B markers
                masterCtx.font = '600 10px "JetBrains Mono", monospace';
                masterCtx.fillStyle = '#38BDF8';
                masterCtx.fillText('A', plotX + 6, plotY + 14);
                masterCtx.fillText('B', plotX + plotW - 14, plotY + 14);

                masterCtx.restore();
              }
            }
          } else if (act.index === 4) {
            // ACT IV (46s - 62s): Split-Screen Right Card — 5-Specimen Analytical Benchmark + Live Failure Analysis
            const cardX = 1084;
            const cardY = stageY + 18;
            const cardW = MASTER_W - cardX - 52; // 784px
            const cardH = stageH - 126; // 798px

            drawMachinedPanel(
              masterCtx,
              cardX,
              cardY,
              cardW,
              cardH,
              'rgba(255, 255, 255, 0.13)',
              'rgba(12, 14, 19, 0.94)'
            );

            // Section 1 Header: 5-Specimen Reproducible Analytical Ground-Truth Benchmark
            masterCtx.font = '600 11px "JetBrains Mono", monospace';
            masterCtx.fillStyle = '#38BDF8';
            masterCtx.fillText(
              'ANALYTICAL GROUND-TRUTH BENCHMARK · 5 SPECIMENS AT 518x388 (200,984 PX)',
              cardX + 26,
              cardY + 28
            );

            masterCtx.font = '600 20px "Space Grotesk", sans-serif';
            masterCtx.fillStyle = '#ECEFF4';
            masterCtx.fillText(
              'Exact Z_true(x,y) Heightfield Fidelity vs. Non-Lambertian Failure',
              cardX + 26,
              cardY + 56
            );

            // 3 Summary Metric Boxes
            const metricBoxes = [
              {
                label: 'OBLIQUE & CAVEA (S01 / S03)',
                value: 'ρ = 0.8388 / 0.6333',
                sub: 'S02 0° Nadir Crater: ρ = -0.2358',
                accent: '#10B981',
              },
              {
                label: 'FAILURE MODES (F01 / F02)',
                value: 'ΔZ = 0.3667 · ρ_f = -0.0886',
                sub: 'Mirror Cavity & Y-Ramp (0.6232)',
                accent: '#F43F5E',
              },
              {
                label: `CHROME & LIVE ${realProvider.toUpperCase()}`,
                value: `${realMs}ms (${realDtype.toUpperCase()}) · 120 FPS`,
                sub: 'Chrome WASM q8: 2685–2759ms',
                accent: '#38BDF8',
              },
            ];

            metricBoxes.forEach((box, idx) => {
              const bx = cardX + 26 + idx * 248;
              const by = cardY + 78;
              const bw = 236;
              const bh = 78;
              drawMachinedPanel(
                masterCtx,
                bx,
                by,
                bw,
                bh,
                'rgba(255, 255, 255, 0.09)',
                'rgba(18, 21, 29, 0.85)'
              );
              masterCtx.font = '500 9.5px "JetBrains Mono", monospace';
              masterCtx.fillStyle = '#8A91A0';
              masterCtx.fillText(box.label, bx + 12, by + 19);

              masterCtx.font = '600 13.5px "JetBrains Mono", monospace';
              masterCtx.fillStyle = box.accent;
              masterCtx.fillText(box.value, bx + 12, by + 43);

              masterCtx.font = '400 10.5px "Space Grotesk", sans-serif';
              masterCtx.fillStyle = '#B8C0CC';
              masterCtx.fillText(box.sub, bx + 12, by + 63);
            });

            // 5-Specimen Reproducible Analytical Ground-Truth Table
            const tblX = cardX + 26;
            const tblY = cardY + 174;
            const tblW = cardW - 52;
            masterCtx.font = '600 10px "JetBrains Mono", monospace';
            masterCtx.fillStyle = '#8A91A0';
            masterCtx.fillText('ID   SPECIMEN', tblX + 10, tblY + 12);
            masterCtx.fillText('REGIME / ROI', tblX + 262, tblY + 12);
            masterCtx.fillText('SPEARMAN ρ', tblX + 476, tblY + 12);
            masterCtx.fillText('SOBEL F1', tblX + 574, tblY + 12);
            masterCtx.fillText('MAE', tblX + 664, tblY + 12);

            BENCHMARK_SUMMARY_ROWS.forEach((row, idx) => {
              const ry = tblY + 26 + idx * 35;
              masterCtx.fillStyle = row.isFailure
                ? 'rgba(244, 63, 94, 0.11)'
                : idx % 2 === 0
                  ? 'rgba(255, 255, 255, 0.025)'
                  : 'transparent';
              masterCtx.fillRect(tblX, ry, tblW, 30);

              if (row.isFailure) {
                masterCtx.strokeStyle = 'rgba(244, 63, 94, 0.35)';
                masterCtx.strokeRect(tblX + 0.5, ry + 0.5, tblW - 1, 29);
              }

              masterCtx.font = '500 11px "JetBrains Mono", monospace';
              masterCtx.fillStyle = row.isFailure ? '#F43F5E' : '#ECEFF4';
              masterCtx.fillText(`${row.id}  ${row.scene}`, tblX + 10, ry + 15);

              masterCtx.fillStyle = row.isFailure ? '#FDA4AF' : '#8A91A0';
              masterCtx.fillText(row.regime, tblX + 262, ry + 15);

              masterCtx.font = '600 11.5px "JetBrains Mono", monospace';
              masterCtx.fillStyle = row.isFailure
                ? '#F43F5E'
                : row.rho.startsWith('-')
                  ? '#F59E0B'
                  : '#10B981';
              masterCtx.fillText(row.rho, tblX + 486, ry + 15);

              masterCtx.fillStyle = row.isFailure ? '#F43F5E' : '#B8C0CC';
              masterCtx.fillText(row.edgeF1, tblX + 580, ry + 15);

              masterCtx.fillStyle = '#D8DEE9';
              masterCtx.fillText(row.mae, tblX + 662, ry + 15);
            });

            // Section 2: Honest Failure Case #1 Deep-Dive + Live Expected vs Hallucinated Profile
            const failBoxX = cardX + 26;
            const failBoxY = cardY + 388;
            const failBoxW = cardW - 52;
            const failBoxH = cardH - 410;
            drawMachinedPanel(
              masterCtx,
              failBoxX,
              failBoxY,
              failBoxW,
              failBoxH,
              'rgba(244, 63, 94, 0.45)',
              'rgba(22, 11, 16, 0.72)'
            );

            masterCtx.font = '600 10.5px "JetBrains Mono", monospace';
            masterCtx.fillStyle = '#F43F5E';
            masterCtx.fillText(
              'HONEST FAILURE CASE F01 · SPECULAR MIRROR & FRESNEL REFLECTIONS (ρ = 0.1457)',
              failBoxX + 20,
              failBoxY + 24
            );

            masterCtx.font = '600 17px "Space Grotesk", sans-serif';
            masterCtx.fillStyle = '#ECEFF4';
            masterCtx.fillText(
              'Why monocular depth carves a 0.3667 virtual cavity inside a flat mirror',
              failBoxX + 20,
              failBoxY + 50
            );

            masterCtx.font = '400 13px "Space Grotesk", sans-serif';
            masterCtx.fillStyle = '#D0D6E0';
            masterCtx.fillText(
              'Fresnel reflection (theta_i = theta_r) projects inverted mountain/sky light rays onto a flat z = z0',
              failBoxX + 20,
              failBoxY + 76
            );
            masterCtx.fillText(
              'mirror plane (85,092 ROI px). ViT-S hallucinates a 0.3667 alpine cavity (0.1742 drop below coping).',
              failBoxX + 20,
              failBoxY + 96
            );

            // Plot Expected Flat Plane vs. Live Hallucinated Depth Tensor Curve
            const failProfile = sampleBilinearTransect(
              activeDepth,
              targetPtA,
              targetPtB,
              targetRelief,
              64
            );
            const fpX = failBoxX + 20;
            const fpY = failBoxY + 116;
            const fpW = failBoxW - 40;
            const fpH = failBoxH - 134;

            masterCtx.fillStyle = 'rgba(7, 8, 10, 0.82)';
            masterCtx.fillRect(fpX, fpY, fpW, fpH);
            masterCtx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
            masterCtx.strokeRect(fpX + 0.5, fpY + 0.5, fpW - 1, fpH - 1);

            // Expected Physical Geometry (Flat Mirror Basin Plane, dashed Emerald)
            const flatY = Math.round(fpY + fpH * 0.32) + 0.5;
            masterCtx.save();
            masterCtx.setLineDash([6, 5]);
            masterCtx.strokeStyle = '#10B981';
            masterCtx.lineWidth = 1.6;
            masterCtx.beginPath();
            masterCtx.moveTo(fpX + 12, flatY);
            masterCtx.lineTo(fpX + fpW - 12, flatY);
            masterCtx.stroke();
            masterCtx.restore();

            masterCtx.font = '500 10px "JetBrains Mono", monospace';
            masterCtx.fillStyle = '#10B981';
            masterCtx.fillText(
              'EXPECTED PHYSICAL MIRROR PLANE (TRUE ΔZ_mirror = 0.0000)',
              fpX + 14,
              flatY - 10
            );

            // Live Observed Hallucinated Depth Curve from failure-specular-mirror tensor
            if (failProfile && failProfile.normValues.length > 2) {
              masterCtx.beginPath();
              const n = failProfile.normValues.length;
              for (let i = 0; i < n; i++) {
                const x = fpX + 12 + (i / (n - 1)) * (fpW - 24);
                const val = failProfile.normValues[i];
                const y = fpY + fpH - 16 - val * (fpH - 36);
                if (i === 0) masterCtx.moveTo(x, y);
                else masterCtx.lineTo(x, y);
              }
              masterCtx.strokeStyle = '#F43F5E';
              masterCtx.lineWidth = 2.4;
              masterCtx.stroke();

              masterCtx.fillStyle = '#F43F5E';
              masterCtx.fillText(
                `LIVE TRANSECT ΔZ = ${failProfile.deltaNorm.toFixed(
                  4
                )} (BENCHMARK MIRROR ROI ΔZ_virt = 0.3667)`,
                fpX + 14,
                fpY + fpH - 12
              );
            }
          } else if (act.index === 5) {
            // ACT V (62s - 75s): Architectural Summary Closing Lockup Card
            const local = tSec - 62.0;
            const enter = easeOutCubic(Math.min(1, local / 0.9));
            const lockW = 760;
            const lockH = 168;
            const lockX = MASTER_W - lockW - 56;
            const lockY = topBarH + 34 + Math.round((1 - enter) * 16);

            masterCtx.save();
            masterCtx.globalAlpha = enter;
            drawMachinedPanel(
              masterCtx,
              lockX,
              lockY,
              lockW,
              lockH,
              'rgba(56, 189, 248, 0.36)',
              'rgba(10, 12, 17, 0.90)'
            );

            masterCtx.font = '600 11px "JetBrains Mono", monospace';
            masterCtx.fillStyle = '#38BDF8';
            masterCtx.fillText(
              'STRATALENS ARCHITECTURE · ZERO-BACKEND WEBGPU SPATIAL LAB',
              lockX + 24,
              lockY + 28
            );

            masterCtx.font = '600 24px "Space Grotesk", sans-serif';
            masterCtx.fillStyle = '#ECEFF4';
            masterCtx.fillText(
              'Built with Transformers.js · Depth Anything V2 · Custom GLSL · Three.js',
              lockX + 24,
              lockY + 62
            );

            const pillars = [
              'ONNX WEBGPU FP32 + WASM Q8',
              '4 GLSL MODES + RAY SHADOWS',
              'A->B METROLOGY & .STL EXPORT',
              '5-SPECIMEN Z_TRUE BENCHMARK',
            ];

            pillars.forEach((p, idx) => {
              const px = lockX + 24 + idx * 180;
              const py = lockY + 96;
              drawMachinedPanel(
                masterCtx,
                px,
                py,
                170,
                46,
                'rgba(255, 255, 255, 0.10)',
                'rgba(20, 24, 33, 0.85)'
              );
              masterCtx.font = '600 10px "JetBrains Mono", monospace';
              masterCtx.fillStyle = idx === 3 ? '#F43F5E' : '#10B981';
              masterCtx.fillText(`0${idx + 1}`, px + 10, py + 16);

              masterCtx.font = '500 9.5px "JetBrains Mono", monospace';
              masterCtx.fillStyle = '#ECEFF4';
              masterCtx.fillText(p, px + 10, py + 33);
            });

            masterCtx.restore();
          }

          // =====================================================================
          // KINETIC LOWER-THIRD ENGLISH CAPTIONS & 5-ACT PROGRESS TIMELINE
          // =====================================================================
          const actLocal = tSec - act.startSec;
          const actRem = act.endSec - tSec;
          const captionAlpha =
            clamp01(actLocal / 0.45) * (act.index < 5 ? clamp01(actRem / 0.35) : 1);
          const slideOffset = Math.round((1 - easeOutCubic(actLocal / 0.5)) * 16);

          masterCtx.save();
          masterCtx.globalAlpha = captionAlpha;

          const capX = 52;
          const capY = MASTER_H - bottomBarH - 90 + slideOffset;
          const capW = isSplitActIV ? 1004 : 1120;
          const capH = 74;

          drawMachinedPanel(
            masterCtx,
            capX,
            capY,
            capW,
            capH,
            'rgba(255, 255, 255, 0.11)',
            'rgba(10, 12, 17, 0.88)'
          );

          // Left vertical functional accent bar
          masterCtx.fillStyle = act.accentHex;
          masterCtx.fillRect(capX, capY, 4, capH);

          masterCtx.font = '600 21px "Space Grotesk", sans-serif';
          masterCtx.fillStyle = '#ECEFF4';
          masterCtx.fillText(act.headline, capX + 20, capY + 27);

          masterCtx.font = '500 11px "JetBrains Mono", monospace';
          masterCtx.fillStyle = '#8A91A0';
          masterCtx.fillText(act.subcaption, capX + 20, capY + 53);
          masterCtx.restore();

          // Bottom Letterbox 5-Act Segmented Cinema Timeline Bar
          const barLeft = 52;
          const barRight = MASTER_W - 52;
          const barTotalW = barRight - barLeft;
          const barY = MASTER_H - 54;

          ACTS.forEach((seg) => {
            const sx = barLeft + (seg.startSec / TOTAL_DURATION_SEC) * barTotalW;
            const sw = ((seg.endSec - seg.startSec) / TOTAL_DURATION_SEC) * barTotalW - 6;
            const segFill = clamp01((tSec - seg.startSec) / (seg.endSec - seg.startSec));

            masterCtx.fillStyle = 'rgba(255, 255, 255, 0.09)';
            masterCtx.fillRect(sx, barY, sw, 4);

            if (segFill > 0) {
              masterCtx.fillStyle = seg.index === act.index ? seg.accentHex : '#ECEFF4';
              masterCtx.fillRect(sx, barY, sw * segFill, 4);
            }

            masterCtx.font = '500 10.5px "JetBrains Mono", monospace';
            masterCtx.fillStyle = seg.index === act.index ? '#ECEFF4' : '#8A91A0';
            masterCtx.fillText(`${seg.code} · ${seg.shortTitle}`, sx, barY + 21);
          });

          // Mirror live 1920x1080 frame onto floating Director HUD mini-preview monitor
          const miniCanvas = miniMonitorCanvasRef.current;
          if (miniCanvas) {
            const miniCtx = miniCanvas.getContext('2d');
            if (miniCtx) {
              miniCtx.drawImage(masterCanvas, 0, 0, miniCanvas.width, miniCanvas.height);
            }
          }
        };

        const tickLoop = (nowMs: number) => {
          if (cancelledRef.current) return;
          const elapsed = (nowMs - tStartMs) / 1000;

          if (elapsed >= TOTAL_DURATION_SEC) {
            renderCinemaFrame(TOTAL_DURATION_SEC);
            setElapsedSec(TOTAL_DURATION_SEC);
            // Complete cleanly: let MediaRecorder flush final chunk & trigger automatic download
            teardownSession({ cancelled: false });
            return;
          }

          renderCinemaFrame(elapsed);

          // Throttle React HUD timecode updates to ~15Hz to keep 60fps canvas loop zero-overhead
          if (nowMs - lastUiSyncMs >= 65) {
            lastUiSyncMs = nowMs;
            setElapsedSec(elapsed);
            setCurrentActIndex(getActForTime(elapsed).index);
          }

          rafIdRef.current = requestAnimationFrame(tickLoop);
        };

        rafIdRef.current = requestAnimationFrame(tickLoop);
      } catch {
        teardownSession({ cancelled: true });
      }
    },
    [teardownSession, viewportRef]
  );

  // Auto-launch 75s interactive choreography on mount when `?autodemo=1` is present
  useEffect(() => {
    if (autoDemoTriggeredRef.current) return;
    const params = new URLSearchParams(window.location.search);
    if (params.get('autodemo') === '1') {
      autoDemoTriggeredRef.current = true;
      const timerId = window.setTimeout(() => {
        void startDirector('autodemo');
      }, 450);
      return () => {
        window.clearTimeout(timerId);
      };
    }
    return undefined;
  }, [startDirector]);

  const handleCancel = useCallback(() => {
    teardownSession({ cancelled: true });
  }, [teardownSession]);

  const activeAct = ACTS[Math.max(0, Math.min(ACTS.length - 1, currentActIndex - 1))];
  const progressPct = Math.min(100, Math.max(0, (elapsedSec / TOTAL_DURATION_SEC) * 100));

  // Floating Director HUD Bar & Pre-Flight Pill rendered via Portal to body so header backdrop-filter never clips fixed positioning
  const floatingDirectorOverlay =
    phase !== 'idle' && typeof document !== 'undefined'
      ? createPortal(
          <div className="fixed bottom-4 left-1/2 -translate-x-1/2 z-50 w-[min(95vw,760px)] pointer-events-auto">
            {phase === 'preflight' ? (
              <div className="hud-panel-dense border-[#38BDF8]/40 px-4 py-3 flex items-center justify-between gap-4">
                <div className="flex items-center gap-3 min-w-0">
                  <Loader2 className="h-4 w-4 text-[#38BDF8] animate-spin shrink-0" />
                  <div className="min-w-0">
                    <div className="mono-telemetry text-[11px] font-semibold tracking-[0.08em] text-[#38BDF8]">
                      PRE-FLIGHT: RUNNING DEPTH ANYTHING V2...
                    </div>
                    <div className="micro-label truncate mt-0.5">
                      {preflightStep || 'AUTHENTIC WEBGPU / WASM TENSOR WARMUP'}
                    </div>
                  </div>
                </div>

                <button
                  type="button"
                  onClick={handleCancel}
                  className="hud-btn px-2.5 py-1.5 mono-telemetry text-[11px] border-[#F43F5E]/40 text-[#F43F5E] hover:bg-[#F43F5E]/15 shrink-0"
                >
                  <Square className="h-3 w-3" />
                  <span>Cancel</span>
                </button>
              </div>
            ) : (
              <div className="hud-panel-dense border-white/15 px-3.5 py-2.5 flex items-center gap-3.5">
                {/* Live 16:9 Mini-Preview Cinema Monitor */}
                <div className="relative shrink-0 rounded-[2px] border border-white/15 bg-[#07080A] overflow-hidden w-[128px] h-[72px]">
                  <canvas
                    ref={miniMonitorCanvasRef}
                    width={256}
                    height={144}
                    className="w-full h-full block object-cover"
                  />
                  <div className="absolute top-1 left-1 flex items-center gap-1 rounded-[2px] bg-[#07080A]/85 px-1.5 py-[1px] border border-white/10">
                    <span
                      className={`h-1.5 w-1.5 rounded-full ${
                        runMode === 'export'
                          ? 'bg-[#F43F5E] animate-pulse'
                          : 'bg-[#38BDF8] animate-pulse'
                      }`}
                    />
                    <span className="mono-telemetry text-[8.5px] text-[#ECEFF4]">
                      {runMode === 'export' ? '1080P60 REC' : 'AUTO-DEMO'}
                    </span>
                  </div>
                </div>

                {/* Center Act, Timecode & Segmented Progress Bar */}
                <div className="flex-1 min-w-0">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <span
                        className="mono-telemetry rounded-[2px] px-1.5 py-[1px] text-[10px] font-semibold"
                        style={{
                          color: activeAct.accentHex,
                          border: `1px solid ${activeAct.accentHex}55`,
                          backgroundColor: `${activeAct.accentHex}18`,
                        }}
                      >
                        ACT {activeAct.code}/05
                      </span>
                      <span className="text-[12px] font-medium text-[#ECEFF4] truncate">
                        {activeAct.shortTitle}
                      </span>
                    </div>

                    <span className="mono-telemetry text-[11.5px] text-[#ECEFF4] shrink-0">
                      {formatTimecode(elapsedSec)}{' '}
                      <span className="text-[#8A91A0]">/ 01:15.0</span>
                    </span>
                  </div>

                  {/* Machined Progress Track */}
                  <div className="mt-2 h-1.5 w-full overflow-hidden rounded-[1px] bg-white/10 border border-white/[0.06]">
                    <div
                      className="h-full transition-[width] duration-75"
                      style={{
                        width: `${progressPct}%`,
                        backgroundColor: activeAct.accentHex,
                      }}
                    />
                  </div>

                  <div className="mt-1.5 flex items-center justify-between text-[10px] mono-telemetry text-[#8A91A0]">
                    <span className="truncate">{activeAct.headline}</span>
                    <span className="shrink-0 ml-2">1920x1080 · 12MBPS</span>
                  </div>
                </div>

                {/* Cancel Button */}
                <button
                  type="button"
                  onClick={handleCancel}
                  className="hud-btn px-3 py-2 mono-telemetry text-[11px] border-[#F43F5E]/40 text-[#F43F5E] hover:bg-[#F43F5E]/15 shrink-0"
                  title="Stop choreography and return camera control"
                >
                  <Square className="h-3.5 w-3.5" />
                  <span>Cancel</span>
                </button>
              </div>
            )}
          </div>,
          document.body
        )
      : null;

  return (
    <>
      <div className="inline-flex items-center gap-1.5">
        {/* Subtle Auto-Demo Button */}
        <button
          id="btn-autodemo"
          type="button"
          onClick={() => {
            void startDirector('autodemo');
          }}
          disabled={phase !== 'idle'}
          className="hud-btn px-2.5 py-1.5 text-[11px] font-medium"
          title="Launch 75-second 5-Act interactive choreography (?autodemo=1)"
        >
          <Play className="h-3.5 w-3.5 text-[#10B981]" />
          <span>Auto-Demo</span>
        </button>

        {/* Primary 1-Click 1080p60 Promo Video Exporter Button */}
        {phase === 'idle' ? (
          <button
            id="btn-export-promo-video"
            type="button"
            onClick={() => {
              void startDirector('export');
            }}
            className="inline-flex items-center gap-1.5 rounded-[3px] border border-[#38BDF8]/45 bg-[#38BDF8]/12 px-3 py-1.5 text-[11px] font-medium text-[#ECEFF4] shadow-[inset_0_1px_0_rgba(255,255,255,0.08)] transition-colors hover:border-[#38BDF8]/75 hover:bg-[#38BDF8]/22"
            title="Render and download 75-second 1920x1080 60fps Promo Video with live Depth Anything V2 & procedural synth audio"
          >
            <Film className="h-3.5 w-3.5 text-[#38BDF8]" />
            <span>Export 75s Promo Video</span>
          </button>
        ) : (
          <button
            id="btn-cancel-promo-video"
            type="button"
            onClick={handleCancel}
            className="inline-flex items-center gap-1.5 rounded-[3px] border border-[#F43F5E]/50 bg-[#F43F5E]/15 px-3 py-1.5 mono-telemetry text-[11px] font-medium text-[#F43F5E] transition-colors hover:bg-[#F43F5E]/25"
            title="Abort active choreography or recording"
          >
            {phase === 'preflight' ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin text-[#38BDF8]" />
                <span className="text-[#38BDF8]">PRE-FLIGHT...</span>
              </>
            ) : (
              <>
                <Square className="h-3 w-3" />
                <span>
                  {runMode === 'export' ? 'REC' : 'DEMO'} {formatTimecode(elapsedSec)}
                </span>
              </>
            )}
          </button>
        )}

        {/* Quick Re-Download Button if a recording already completed in this session */}
        {phase === 'idle' && lastDownloadUrl && (
          <a
            href={lastDownloadUrl}
            download={lastDownloadFilename}
            className="hud-btn px-2 py-1.5 mono-telemetry text-[10.5px] border-[#10B981]/35 text-[#10B981]"
            title={`Re-download ${lastDownloadFilename}`}
          >
            <Download className="h-3.5 w-3.5" />
            <span>1080P</span>
          </a>
        )}
      </div>

      {floatingDirectorOverlay}
    </>
  );
};

export default PromoVideoDirector;
