export type RenderMode = 'lit-relief' | 'hypsometric' | 'topo-isolines' | 'point-matrix';
export type ExecutionProvider = 'WebGPU' | 'WASM' | 'Initializing';
export type SmoothingMode = 'none' | 'gaussian' | 'bilateral';

export interface SunVector {
  azimuthDeg: number;   // 0..360 (0 = North/+Y, clockwise)
  elevationDeg: number; // 5..88 degrees above horizon
}

export interface NormalizedPoint {
  x: number; // 0..1 (left to right)
  y: number; // 0..1 (top to bottom)
}

export interface SpecimenItem {
  id: string;
  title: string;
  subtitle: string;
  category: 'flagship' | 'failure-case';
  imageUrl: string;
  aspectRatio: number;
  geologyTag: string;
  failureAnalysis?: {
    phenomenon: string;
    monocularPriorBug: string;
    expectedGeometry: string;
    observedHallucination: string;
  };
}

export interface DepthTensorResult {
  specimenId: string;
  data: Float32Array; // Normalized [0..1] row-major heightmap (width * height)
  width: number;
  height: number;
  minRaw: number;
  maxRaw: number;
  inferenceMs: number;
  provider: 'WebGPU' | 'WASM';
  dtype: 'fp32' | 'q8';
  smoothing: SmoothingMode;
  timestamp: number;
}

export interface ModelDownloadProgress {
  status: 'idle' | 'downloading' | 'loading' | 'ready' | 'inferring' | 'error';
  file?: string;
  progress: number; // 0..100
  loadedBytes?: number;
  totalBytes?: number;
  message: string;
}

export interface TransectSample {
  t: number;
  elevation: number;
  x: number;
  y: number;
}

export interface TransectMetrics {
  samples: TransectSample[];
  deltaRelief: number;
  minElevation: number;
  maxElevation: number;
  meanElevation: number;
  maxSlopeDeg: number;
  spanNormalized: number;
}

export interface ViewportCameraPose {
  azimuthRad: number;
  polarRad: number;
  distance: number;
  targetX?: number;
  targetY?: number;
  targetZ?: number;
}

export interface Viewport3DHandle {
  getCanvas: () => HTMLCanvasElement | null;
  setCameraPose: (pose: ViewportCameraPose | null) => void;
  triggerScanMorph: () => void;
  resetCamera: () => void;
}
