import {
  pipeline,
  RawImage,
  env,
  type DepthEstimationPipeline,
  type DepthEstimationPipelineOutput,
  type PretrainedModelOptions,
} from '@huggingface/transformers';
import type { ModelDownloadProgress, SmoothingMode } from '../types/spatial';

env.allowLocalModels = false;
env.useBrowserCache = true;

const MODEL_ID = 'onnx-community/depth-anything-v2-small';

type ActiveProvider = 'WebGPU' | 'WASM';
type ActiveDtype = 'fp32' | 'q8';

type TransformersProgressEvent = Parameters<
  NonNullable<PretrainedModelOptions['progress_callback']>
>[0];

type DepthPipelineFactory = (
  task: 'depth-estimation',
  model: string,
  options: PretrainedModelOptions
) => Promise<DepthEstimationPipeline>;

const createDepthPipeline = pipeline as unknown as DepthPipelineFactory;

export interface WorkerInitRequest {
  type: 'init';
  forceWasm?: boolean;
}

export interface WorkerInferRequest {
  type?: 'infer';
  requestId: number;
  specimenId: string;
  rgbaBuffer: ArrayBuffer;
  width: number;
  height: number;
  smoothing: SmoothingMode;
  forceWasm?: boolean;
}

export type WorkerInboundMessage = WorkerInitRequest | WorkerInferRequest;

export interface WorkerProviderMessage {
  type: 'provider';
  provider: ActiveProvider;
  dtype: ActiveDtype;
}

export interface WorkerProgressMessage {
  type: 'progress';
  progress: ModelDownloadProgress;
  provider: ActiveProvider;
  dtype: ActiveDtype;
}

export interface WorkerResultMessage {
  type: 'result';
  requestId: number;
  specimenId: string;
  buffer: ArrayBuffer;
  width: number;
  height: number;
  minRaw: number;
  maxRaw: number;
  inferenceMs: number;
  provider: ActiveProvider;
  dtype: ActiveDtype;
  smoothing: SmoothingMode;
  timestamp: number;
}

export interface WorkerRespawnMessage {
  type: 'need-wasm-respawn';
  requestId?: number;
  reason: string;
}

export interface WorkerErrorMessage {
  type: 'error';
  requestId?: number;
  message: string;
}

export type WorkerOutboundMessage =
  | WorkerProviderMessage
  | WorkerProgressMessage
  | WorkerResultMessage
  | WorkerRespawnMessage
  | WorkerErrorMessage;

interface WebGPUDeviceLike {
  destroy?: () => void;
}

interface WebGPUAdapterLike {
  requestDevice?: () => Promise<WebGPUDeviceLike | null>;
}

interface WorkerGlobalScopeLike {
  postMessage: (message: WorkerOutboundMessage, transfer?: Transferable[]) => void;
  onmessage: ((event: MessageEvent<WorkerInboundMessage>) => void) | null;
  navigator?: {
    gpu?: {
      requestAdapter: () => Promise<unknown>;
    };
  };
}

const workerScope = self as unknown as WorkerGlobalScopeLike;

let estimator: DepthEstimationPipeline | null = null;
let initPromise: Promise<DepthEstimationPipeline> | null = null;
let activeProvider: ActiveProvider = 'WASM';
let activeDtype: ActiveDtype = 'q8';
let forceWasmOnly = false;
let hasCompletedFirstInference = false;
let inferenceQueue: Promise<void> = Promise.resolve();

interface FileTransferTracker {
  loaded: number;
  total: number;
  fileProgress: number;
  done: boolean;
}

function shortenFileName(file?: string): string {
  if (!file) return 'model weights';
  const parts = file.split('/');
  return parts[parts.length - 1] || file;
}

function createProgressCallback(
  targetProvider: ActiveProvider,
  targetDtype: ActiveDtype
): NonNullable<PretrainedModelOptions['progress_callback']> {
  const fileMap = new Map<string, FileTransferTracker>();
  let monotonicPct = 0;

  const computeAggregate = (): {
    pct: number;
    loadedBytes: number;
    totalBytes: number;
  } => {
    let loadedBytes = 0;
    let totalBytes = 0;
    let sumProgress = 0;
    let count = 0;

    for (const item of fileMap.values()) {
      loadedBytes += item.loaded;
      totalBytes += item.total;
      sumProgress += item.done ? 100 : item.fileProgress;
      count += 1;
    }

    let rawPct = 0;
    if (totalBytes > 0) {
      rawPct = (loadedBytes / totalBytes) * 100;
    } else if (count > 0) {
      rawPct = sumProgress / count;
    }

    const clamped = Math.max(0, Math.min(99, Math.round(rawPct)));
    if (clamped > monotonicPct) {
      monotonicPct = clamped;
    }

    return {
      pct: monotonicPct,
      loadedBytes,
      totalBytes,
    };
  };

  return (info: TransformersProgressEvent) => {
    const providerTag = `${targetProvider} ${targetDtype.toUpperCase()}`;

    if (info.status === 'initiate' || info.status === 'download') {
      const fileKey = info.file || 'model';
      if (!fileMap.has(fileKey)) {
        fileMap.set(fileKey, {
          loaded: 0,
          total: 0,
          fileProgress: 0,
          done: false,
        });
      }
      const agg = computeAggregate();
      const shortName = shortenFileName(info.file);
      workerScope.postMessage({
        type: 'progress',
        provider: targetProvider,
        dtype: targetDtype,
        progress: {
          status: 'downloading',
          file: shortName,
          progress: agg.pct,
          loadedBytes: agg.loadedBytes || undefined,
          totalBytes: agg.totalBytes || undefined,
          message: `Acquiring ${shortName} (${providerTag})`,
        },
      });
      return;
    }

    if (info.status === 'progress') {
      const fileKey = info.file || 'model';
      const current = fileMap.get(fileKey) ?? {
        loaded: 0,
        total: 0,
        fileProgress: 0,
        done: false,
      };
      current.loaded = typeof info.loaded === 'number' ? info.loaded : current.loaded;
      current.total = typeof info.total === 'number' ? info.total : current.total;
      current.fileProgress =
        typeof info.progress === 'number' ? info.progress : current.fileProgress;
      fileMap.set(fileKey, current);

      const agg = computeAggregate();
      const shortName = shortenFileName(info.file);
      workerScope.postMessage({
        type: 'progress',
        provider: targetProvider,
        dtype: targetDtype,
        progress: {
          status: 'downloading',
          file: shortName,
          progress: agg.pct,
          loadedBytes: agg.loadedBytes || undefined,
          totalBytes: agg.totalBytes || undefined,
          message: `Streaming ${shortName} - ${agg.pct}% (${providerTag})`,
        },
      });
      return;
    }

    if (info.status === 'done') {
      const fileKey = info.file || 'model';
      const current = fileMap.get(fileKey) ?? {
        loaded: 0,
        total: 0,
        fileProgress: 100,
        done: true,
      };
      current.done = true;
      current.fileProgress = 100;
      if (current.total > 0) {
        current.loaded = current.total;
      }
      fileMap.set(fileKey, current);

      const agg = computeAggregate();
      const shortName = shortenFileName(info.file);
      const loadingPct = Math.max(agg.pct, 92);
      monotonicPct = Math.max(monotonicPct, loadingPct);
      workerScope.postMessage({
        type: 'progress',
        provider: targetProvider,
        dtype: targetDtype,
        progress: {
          status: 'loading',
          file: shortName,
          progress: loadingPct,
          loadedBytes: agg.loadedBytes || undefined,
          totalBytes: agg.totalBytes || undefined,
          message: `Compiling ONNX session (${providerTag})`,
        },
      });
      return;
    }

    if (info.status === 'ready') {
      const agg = computeAggregate();
      monotonicPct = 100;
      workerScope.postMessage({
        type: 'progress',
        provider: targetProvider,
        dtype: targetDtype,
        progress: {
          status: 'ready',
          progress: 100,
          loadedBytes: agg.loadedBytes || undefined,
          totalBytes: agg.totalBytes || undefined,
          message: `Depth Anything V2 ready (${providerTag})`,
        },
      });
    }
  };
}

async function probeWebGPUAdapter(): Promise<boolean> {
  if (forceWasmOnly) return false;
  try {
    const gpu = workerScope.navigator?.gpu;
    if (!gpu || typeof gpu.requestAdapter !== 'function') {
      return false;
    }
    const adapter = (await gpu.requestAdapter()) as WebGPUAdapterLike | null;
    if (!adapter) {
      return false;
    }
    if (typeof adapter.requestDevice === 'function') {
      const device = await adapter.requestDevice();
      if (!device) {
        return false;
      }
      device.destroy?.();
    }
    return true;
  } catch {
    return false;
  }
}

async function initializeWasmPipeline(): Promise<DepthEstimationPipeline> {
  activeProvider = 'WASM';
  activeDtype = 'q8';
  forceWasmOnly = true;

  workerScope.postMessage({
    type: 'provider',
    provider: 'WASM',
    dtype: 'q8',
  });

  workerScope.postMessage({
    type: 'progress',
    provider: 'WASM',
    dtype: 'q8',
    progress: {
      status: 'loading',
      progress: 5,
      message: 'Initializing Depth Anything V2 (WASM Q8)...',
    },
  });

  const wasmEstimator = await createDepthPipeline('depth-estimation', MODEL_ID, {
    device: 'wasm',
    dtype: 'q8',
    progress_callback: createProgressCallback('WASM', 'q8'),
  });

  estimator = wasmEstimator;
  workerScope.postMessage({
    type: 'progress',
    provider: 'WASM',
    dtype: 'q8',
    progress: {
      status: 'ready',
      progress: 100,
      message: 'Depth Anything V2 ready (WASM Q8)',
    },
  });

  return wasmEstimator;
}

async function ensurePipeline(): Promise<DepthEstimationPipeline> {
  if (estimator) {
    return estimator;
  }
  if (initPromise) {
    return initPromise;
  }

  initPromise = (async () => {
    const canTryWebGPU = await probeWebGPUAdapter();

    if (canTryWebGPU) {
      activeProvider = 'WebGPU';
      activeDtype = 'fp32';
      workerScope.postMessage({
        type: 'provider',
        provider: 'WebGPU',
        dtype: 'fp32',
      });

      workerScope.postMessage({
        type: 'progress',
        provider: 'WebGPU',
        dtype: 'fp32',
        progress: {
          status: 'loading',
          progress: 5,
          message: 'Initializing Depth Anything V2 (WebGPU FP32)...',
        },
      });

      try {
        const webgpuEstimator = await createDepthPipeline(
          'depth-estimation',
          MODEL_ID,
          {
            device: 'webgpu',
            dtype: 'fp32',
            progress_callback: createProgressCallback('WebGPU', 'fp32'),
          }
        );

        estimator = webgpuEstimator;
        workerScope.postMessage({
          type: 'progress',
          provider: 'WebGPU',
          dtype: 'fp32',
          progress: {
            status: 'ready',
            progress: 100,
            message: 'Depth Anything V2 ready (WebGPU FP32)',
          },
        });
        return webgpuEstimator;
      } catch {
        // Automatic graceful fallback to WASM Q8 if WebGPU session creation throws
        estimator = null;
      }
    }

    return initializeWasmPipeline();
  })();

  try {
    return await initPromise;
  } catch (err) {
    initPromise = null;
    throw err;
  }
}

/**
 * Separable 5-tap Gaussian filter ([1, 4, 6, 4, 1] / 16) on row-major [0..1] heightmap.
 */
function applyGaussian5Tap(
  src: Float32Array,
  width: number,
  height: number
): Float32Array {
  const pixelCount = width * height;
  const horiz = new Float32Array(pixelCount);
  const dst = new Float32Array(pixelCount);
  const maxX = width - 1;
  const maxY = height - 1;

  // Horizontal pass
  for (let y = 0; y < height; y++) {
    const rowOffset = y * width;
    for (let x = 0; x < width; x++) {
      const xm2 = x > 1 ? x - 2 : 0;
      const xm1 = x > 0 ? x - 1 : 0;
      const xp1 = x < maxX ? x + 1 : maxX;
      const xp2 = x + 2 <= maxX ? x + 2 : maxX;

      horiz[rowOffset + x] =
        (src[rowOffset + xm2] +
          4 * src[rowOffset + xm1] +
          6 * src[rowOffset + x] +
          4 * src[rowOffset + xp1] +
          src[rowOffset + xp2]) *
        0.0625;
    }
  }

  // Vertical pass
  for (let y = 0; y < height; y++) {
    const ym2 = (y > 1 ? y - 2 : 0) * width;
    const ym1 = (y > 0 ? y - 1 : 0) * width;
    const y0 = y * width;
    const yp1 = (y < maxY ? y + 1 : maxY) * width;
    const yp2 = (y + 2 <= maxY ? y + 2 : maxY) * width;

    for (let x = 0; x < width; x++) {
      dst[y0 + x] =
        (horiz[ym2 + x] +
          4 * horiz[ym1 + x] +
          6 * horiz[y0 + x] +
          4 * horiz[yp1 + x] +
          horiz[yp2 + x]) *
        0.0625;
    }
  }

  return dst;
}

// Precomputed 5x5 spatial Gaussian kernel (sigma_s = 1.5)
const BILATERAL_SPATIAL_5X5 = (() => {
  const kernel = new Float32Array(25);
  const invTwoSigmaSpatialSq = 1.0 / (2.0 * 1.5 * 1.5);
  let idx = 0;
  for (let dy = -2; dy <= 2; dy++) {
    for (let dx = -2; dx <= 2; dx++) {
      kernel[idx++] = Math.exp(-(dx * dx + dy * dy) * invTwoSigmaSpatialSq);
    }
  }
  return kernel;
})();

/**
 * Fast 5x5 spatial + range edge-preserving bilateral filter on [0..1] normalized depth.
 * Preserves sharp cliff & architectural step discontinuities while removing ViT patch noise.
 */
function applyBilateral5x5(
  src: Float32Array,
  width: number,
  height: number
): Float32Array {
  const dst = new Float32Array(width * height);
  const maxX = width - 1;
  const maxY = height - 1;
  // sigma_r = 0.065 preserves depth steps >= 0.08 while smoothing micro-noise
  const invTwoSigmaRangeSq = 1.0 / (2.0 * 0.065 * 0.065);

  for (let y = 0; y < height; y++) {
    const r0 = (y > 1 ? y - 2 : 0) * width;
    const r1 = (y > 0 ? y - 1 : 0) * width;
    const r2 = y * width;
    const r3 = (y < maxY ? y + 1 : maxY) * width;
    const r4 = (y + 2 <= maxY ? y + 2 : maxY) * width;

    for (let x = 0; x < width; x++) {
      const centerIdx = r2 + x;
      const centerVal = src[centerIdx];

      const c0 = x > 1 ? x - 2 : 0;
      const c1 = x > 0 ? x - 1 : 0;
      const c2 = x;
      const c3 = x < maxX ? x + 1 : maxX;
      const c4 = x + 2 <= maxX ? x + 2 : maxX;

      let weightedSum = 0.0;
      let weightTotal = 0.0;

      // Unrolled row-by-row over the 5x5 neighborhood for peak V8 JIT speed
      const rows = [r0, r1, r2, r3, r4];
      const cols = [c0, c1, c2, c3, c4];
      let kIdx = 0;

      for (let ry = 0; ry < 5; ry++) {
        const rowBase = rows[ry];
        for (let cx = 0; cx < 5; cx++) {
          const sample = src[rowBase + cols[cx]];
          const diff = sample - centerVal;
          const w =
            BILATERAL_SPATIAL_5X5[kIdx++] *
            Math.exp(-(diff * diff) * invTwoSigmaRangeSq);
          weightedSum += sample * w;
          weightTotal += w;
        }
      }

      dst[centerIdx] = weightTotal > 1e-8 ? weightedSum / weightTotal : centerVal;
    }
  }

  return dst;
}

function extractDepthTensor(
  output: DepthEstimationPipelineOutput,
  fallbackW: number,
  fallbackH: number
): {
  rawValues: ArrayLike<number>;
  outW: number;
  outH: number;
  stride: number;
} {
  const tensor = output.predicted_depth as
    | { data?: ArrayLike<number>; dims?: number[] }
    | undefined;

  if (tensor && tensor.data && Array.isArray(tensor.dims) && tensor.dims.length >= 2) {
    const dims = tensor.dims;
    const outH = Number(dims[dims.length - 2]) || fallbackH;
    const outW = Number(dims[dims.length - 1]) || fallbackW;
    if (outW > 0 && outH > 0 && tensor.data.length >= outW * outH) {
      return {
        rawValues: tensor.data,
        outW,
        outH,
        stride: 1,
      };
    }
  }

  // Fallback to output.depth RawImage if predicted_depth is absent or unexpected
  const depthImage = output.depth;
  if (depthImage && depthImage.data && depthImage.width > 0 && depthImage.height > 0) {
    return {
      rawValues: depthImage.data,
      outW: depthImage.width,
      outH: depthImage.height,
      stride: Math.max(1, depthImage.channels || 1),
    };
  }

  throw new Error('Depth Anything V2 pipeline returned an empty depth tensor.');
}

async function executeInference(req: WorkerInferRequest): Promise<void> {
  if (req.forceWasm) {
    forceWasmOnly = true;
  }

  let pipe: DepthEstimationPipeline;
  try {
    pipe = await ensurePipeline();
  } catch (err) {
    // If WebGPU failed mid-session and poisoned the ONNX module state, ask main thread to respawn clean WASM worker
    if (!forceWasmOnly || activeProvider === 'WebGPU') {
      workerScope.postMessage({
        type: 'need-wasm-respawn',
        requestId: req.requestId,
        reason: err instanceof Error ? err.message : String(err),
      });
      return;
    }
    throw err;
  }

  const pixelArray = new Uint8ClampedArray(req.rgbaBuffer);
  const rawImage = new RawImage(pixelArray, req.width, req.height, 4);

  workerScope.postMessage({
    type: 'progress',
    provider: activeProvider,
    dtype: activeDtype,
    progress: {
      status: 'inferring',
      progress: 100,
      message: `Executing Depth Anything V2 (${activeProvider} ${activeDtype.toUpperCase()})`,
    },
  });

  let rawResult: DepthEstimationPipelineOutput | DepthEstimationPipelineOutput[];
  let inferenceMs = 0;

  try {
    const tStart = performance.now();
    rawResult = await pipe(rawImage);
    inferenceMs = Math.max(1, Math.round(performance.now() - tStart));
    hasCompletedFirstInference = true;
  } catch (inferErr) {
    // Automatic graceful fallback if WebGPU fails during first runtime inference
    if (activeProvider === 'WebGPU' && !hasCompletedFirstInference) {
      try {
        await pipe.dispose?.();
      } catch {
        // Ignore dispose errors on failed WebGPU session
      }
      estimator = null;
      initPromise = null;
      forceWasmOnly = true;

      try {
        const wasmPipe = await initializeWasmPipeline();
        const tRetryStart = performance.now();
        rawResult = await wasmPipe(rawImage);
        inferenceMs = Math.max(1, Math.round(performance.now() - tRetryStart));
        hasCompletedFirstInference = true;
      } catch (wasmRetryErr) {
        workerScope.postMessage({
          type: 'need-wasm-respawn',
          requestId: req.requestId,
          reason:
            wasmRetryErr instanceof Error
              ? wasmRetryErr.message
              : String(wasmRetryErr),
        });
        return;
      }
    } else {
      throw inferErr;
    }
  }

  const singleOutput = Array.isArray(rawResult) ? rawResult[0] : rawResult;
  const { rawValues, outW, outH, stride } = extractDepthTensor(
    singleOutput,
    req.width,
    req.height
  );

  const pixelCount = outW * outH;
  let minRaw = Infinity;
  let maxRaw = -Infinity;

  for (let i = 0; i < pixelCount; i++) {
    const v = Number(rawValues[i * stride]);
    if (Number.isFinite(v)) {
      if (v < minRaw) minRaw = v;
      if (v > maxRaw) maxRaw = v;
    }
  }

  if (!Number.isFinite(minRaw) || !Number.isFinite(maxRaw)) {
    minRaw = 0;
    maxRaw = 1;
  }

  const span = maxRaw - minRaw;
  const invSpan = span > 1e-8 ? 1.0 / span : 0.0;
  const normalized = new Float32Array(pixelCount);

  for (let i = 0; i < pixelCount; i++) {
    const v = Number(rawValues[i * stride]);
    if (!Number.isFinite(v)) {
      normalized[i] = 0.0;
    } else if (invSpan === 0.0) {
      normalized[i] = 0.5;
    } else {
      const norm = (v - minRaw) * invSpan;
      normalized[i] = norm <= 0.0 ? 0.0 : norm >= 1.0 ? 1.0 : norm;
    }
  }

  let outputFloat32: Float32Array;
  if (req.smoothing === 'gaussian') {
    outputFloat32 = applyGaussian5Tap(normalized, outW, outH);
  } else if (req.smoothing === 'bilateral') {
    outputFloat32 = applyBilateral5x5(normalized, outW, outH);
  } else {
    outputFloat32 = normalized;
  }

  // Ensure standalone ArrayBuffer for zero-copy Transferable dispatch
  const transferableBuffer =
    outputFloat32.byteOffset === 0 &&
    outputFloat32.byteLength === outputFloat32.buffer.byteLength
      ? (outputFloat32.buffer as ArrayBuffer)
      : (outputFloat32.buffer.slice(
          outputFloat32.byteOffset,
          outputFloat32.byteOffset + outputFloat32.byteLength
        ) as ArrayBuffer);

  workerScope.postMessage(
    {
      type: 'result',
      requestId: req.requestId,
      specimenId: req.specimenId,
      buffer: transferableBuffer,
      width: outW,
      height: outH,
      minRaw,
      maxRaw,
      inferenceMs,
      provider: activeProvider,
      dtype: activeDtype,
      smoothing: req.smoothing,
      timestamp: Date.now(),
    },
    [transferableBuffer]
  );

  workerScope.postMessage({
    type: 'progress',
    provider: activeProvider,
    dtype: activeDtype,
    progress: {
      status: 'ready',
      progress: 100,
      message: `Depth Anything V2 ready (${activeProvider} ${activeDtype.toUpperCase()})`,
    },
  });
}

workerScope.onmessage = (event: MessageEvent<WorkerInboundMessage>) => {
  const msg = event.data;
  if (!msg) return;

  if (msg.type === 'init') {
    if (msg.forceWasm) {
      forceWasmOnly = true;
    }
    void ensurePipeline().catch((err) => {
      if (!forceWasmOnly) {
        workerScope.postMessage({
          type: 'need-wasm-respawn',
          reason: err instanceof Error ? err.message : String(err),
        });
        return;
      }
      workerScope.postMessage({
        type: 'error',
        message:
          err instanceof Error
            ? err.message
            : 'Failed to initialize Depth Anything V2 worker.',
      });
    });
    return;
  }

  // Serialize ONNX session invocations so concurrent requests never overlap
  const inferReq = msg as WorkerInferRequest;
  inferenceQueue = inferenceQueue
    .then(() => executeInference(inferReq))
    .catch((err) => {
      workerScope.postMessage({
        type: 'error',
        requestId: inferReq.requestId,
        message:
          err instanceof Error
            ? err.message
            : 'Depth estimation inference failed.',
      });
    });
};
