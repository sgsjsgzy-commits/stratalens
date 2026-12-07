import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  DepthTensorResult,
  ExecutionProvider,
  ModelDownloadProgress,
  SmoothingMode,
  SpecimenItem,
} from '../types/spatial';
import type {
  WorkerInboundMessage,
  WorkerOutboundMessage,
} from '../workers/depth.worker';

export interface UseDepthEngineReturn {
  depthResult: DepthTensorResult | null;
  isInferring: boolean;
  provider: ExecutionProvider;
  progress: ModelDownloadProgress;
  smoothing: SmoothingMode;
  setSmoothing: (mode: SmoothingMode) => void;
  error: string | null;
  fps: number;
  runInference: (
    specimen: SpecimenItem,
    opts?: { force?: boolean; smoothingOverride?: SmoothingMode }
  ) => Promise<DepthTensorResult>;
  getCachedDepth: (specimenId: string) => DepthTensorResult | undefined;
}

const MAX_INFERENCE_DIMENSION = 518;

const INITIAL_PROGRESS: ModelDownloadProgress = {
  status: 'loading',
  progress: 0,
  message: 'Negotiating WebGPU / WASM execution provider...',
};

interface ResizedImagePayload {
  rgbaBytes: Uint8ClampedArray;
  width: number;
  height: number;
}

interface PendingWorkerJob {
  requestId: number;
  specimenId: string;
  rgbaBackup: Uint8ClampedArray;
  width: number;
  height: number;
  smoothing: SmoothingMode;
  resolve: (result: DepthTensorResult) => void;
  reject: (err: Error) => void;
}

interface BridgeSubscriber {
  onProvider: (provider: ExecutionProvider) => void;
  onProgress: (progress: ModelDownloadProgress) => void;
  onGlobalError: (message: string) => void;
}

function clampEvenDimension(raw: number, maxDim: number): number {
  const bounded = Math.max(2, Math.min(maxDim, Math.round(raw)));
  const even = bounded % 2 === 0 ? bounded : bounded - 1;
  return Math.max(2, even);
}

async function loadAndResizeSpecimen(
  imageUrl: string,
  maxEdge: number = MAX_INFERENCE_DIMENSION
): Promise<ResizedImagePayload> {
  const img = new Image();
  img.decoding = 'async';
  if (!imageUrl.startsWith('data:') && !imageUrl.startsWith('blob:')) {
    img.crossOrigin = 'anonymous';
  }

  await new Promise<void>((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () =>
      reject(new Error(`Unable to decode specimen image: ${imageUrl}`));
    img.src = imageUrl;
  });

  if (typeof img.decode === 'function') {
    try {
      await img.decode();
    } catch {
      // onload already verified decode availability
    }
  }

  const naturalW = img.naturalWidth || img.width;
  const naturalH = img.naturalHeight || img.height;
  if (!naturalW || !naturalH) {
    throw new Error(`Specimen image reported invalid dimensions: ${imageUrl}`);
  }

  const scale = Math.min(1, maxEdge / Math.max(naturalW, naturalH));
  const width = clampEvenDimension(naturalW * scale, maxEdge);
  const height = clampEvenDimension(naturalH * scale, maxEdge);

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;

  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    throw new Error('Failed to create offscreen 2D canvas context.');
  }

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, 0, 0, width, height);

  const imageData = ctx.getImageData(0, 0, width, height);
  // Clone pixel bytes so we hold an un-detached backup until the worker resolves
  const rgbaBytes = new Uint8ClampedArray(imageData.data);

  return {
    rgbaBytes,
    width,
    height,
  };
}

/**
 * Shared worker bridge that survives React 18 StrictMode double-mount cycles
 * without aborting in-flight ONNX model downloads or duplicating WebGPU sessions,
 * while cleanly terminating when all hook consumers unmount.
 */
class DepthWorkerBridge {
  private worker: Worker | null = null;
  private subscribers = new Set<BridgeSubscriber>();
  private teardownTimer: number | null = null;
  private nextRequestId = 1;
  private pendingJobs = new Map<number, PendingWorkerJob>();
  private forceWasmOnly = false;

  public currentProvider: ExecutionProvider = 'Initializing';
  public currentProgress: ModelDownloadProgress = INITIAL_PROGRESS;
  public modelReady = false;

  public readonly sharedCache = new Map<string, DepthTensorResult>();
  public readonly sharedLatestBySpecimen = new Map<string, DepthTensorResult>();
  public readonly inFlightPromises = new Map<string, Promise<DepthTensorResult>>();

  public subscribe(sub: BridgeSubscriber): () => void {
    if (this.teardownTimer !== null) {
      window.clearTimeout(this.teardownTimer);
      this.teardownTimer = null;
    }

    this.subscribers.add(sub);
    this.ensureWorker();

    // Sync latest state to newly attached subscriber
    sub.onProvider(this.currentProvider);
    sub.onProgress(this.currentProgress);

    return () => {
      this.subscribers.delete(sub);
      if (this.subscribers.size === 0) {
        this.teardownTimer = window.setTimeout(() => {
          if (this.subscribers.size === 0) {
            this.terminateWorker();
          }
        }, 250);
      }
    };
  }

  private broadcastProvider(provider: ExecutionProvider): void {
    this.currentProvider = provider;
    for (const sub of this.subscribers) {
      sub.onProvider(provider);
    }
  }

  private broadcastProgress(progress: ModelDownloadProgress): void {
    this.currentProgress = progress;
    if (progress.status === 'ready') {
      this.modelReady = true;
    }
    for (const sub of this.subscribers) {
      sub.onProgress(progress);
    }
  }

  private broadcastGlobalError(message: string): void {
    for (const sub of this.subscribers) {
      sub.onGlobalError(message);
    }
  }

  private postToWorker(
    message: WorkerInboundMessage,
    transfer?: Transferable[]
  ): void {
    const activeWorker = this.ensureWorker();
    if (transfer && transfer.length > 0) {
      activeWorker.postMessage(message, transfer);
    } else {
      activeWorker.postMessage(message);
    }
  }

  private respawnCleanWasmWorker(): void {
    this.forceWasmOnly = true;
    if (this.worker) {
      this.worker.onmessage = null;
      this.worker.onerror = null;
      this.worker.terminate();
      this.worker = null;
    }

    this.broadcastProvider('WASM');
    this.broadcastProgress({
      status: 'loading',
      progress: 8,
      message: 'Switching to WASM Q8 execution provider...',
    });

    const freshWorker = this.ensureWorker();
    for (const job of this.pendingJobs.values()) {
      const transferCopy = job.rgbaBackup.slice().buffer;
      const replayMsg: WorkerInboundMessage = {
        type: 'infer',
        requestId: job.requestId,
        specimenId: job.specimenId,
        rgbaBuffer: transferCopy,
        width: job.width,
        height: job.height,
        smoothing: job.smoothing,
        forceWasm: true,
      };
      freshWorker.postMessage(replayMsg, [transferCopy]);
    }
  }

  public ensureWorker(): Worker {
    if (this.worker) {
      return this.worker;
    }

    const worker = new Worker(
      new URL('../workers/depth.worker.ts', import.meta.url),
      { type: 'module' }
    );

    worker.onmessage = (event: MessageEvent<WorkerOutboundMessage>) => {
      const msg = event.data;
      if (!msg) return;

      if (msg.type === 'provider') {
        this.broadcastProvider(msg.provider);
        return;
      }

      if (msg.type === 'progress') {
        this.broadcastProvider(msg.provider);
        this.broadcastProgress(msg.progress);
        return;
      }

      if (msg.type === 'need-wasm-respawn') {
        this.respawnCleanWasmWorker();
        return;
      }

      if (msg.type === 'result') {
        this.broadcastProvider(msg.provider);
        this.modelReady = true;

        // Allocate a fresh independent Float32Array so cached data can NEVER be detached
        const elementCount =
          msg.buffer.byteLength / Float32Array.BYTES_PER_ELEMENT;
        const intactFloat32 = new Float32Array(elementCount);
        intactFloat32.set(new Float32Array(msg.buffer));

        const depthTensor: DepthTensorResult = {
          specimenId: msg.specimenId,
          data: intactFloat32,
          width: msg.width,
          height: msg.height,
          minRaw: msg.minRaw,
          maxRaw: msg.maxRaw,
          inferenceMs: msg.inferenceMs,
          provider: msg.provider,
          dtype: msg.dtype,
          smoothing: msg.smoothing,
          timestamp: msg.timestamp,
        };

        const job = this.pendingJobs.get(msg.requestId);
        if (job) {
          this.pendingJobs.delete(msg.requestId);
          job.resolve(depthTensor);
        }
        return;
      }

      if (msg.type === 'error') {
        const errMessage = msg.message || 'Depth estimation worker error.';
        if (typeof msg.requestId === 'number') {
          const job = this.pendingJobs.get(msg.requestId);
          if (job) {
            this.pendingJobs.delete(msg.requestId);
            job.reject(new Error(errMessage));
            return;
          }
        }
        this.broadcastProgress({
          status: 'error',
          progress: 0,
          message: errMessage,
        });
        this.broadcastGlobalError(errMessage);
      }
    };

    worker.onerror = (errEvent: ErrorEvent) => {
      if (!this.forceWasmOnly) {
        this.respawnCleanWasmWorker();
        return;
      }
      const errMessage =
        errEvent.message || 'Fatal Web Worker runtime exception.';
      for (const job of this.pendingJobs.values()) {
        job.reject(new Error(errMessage));
      }
      this.pendingJobs.clear();
      this.broadcastProgress({
        status: 'error',
        progress: 0,
        message: errMessage,
      });
      this.broadcastGlobalError(errMessage);
    };

    this.worker = worker;
    this.postToWorker({
      type: 'init',
      forceWasm: this.forceWasmOnly,
    });

    return worker;
  }

  public dispatchInference(
    specimenId: string,
    payload: ResizedImagePayload,
    smoothing: SmoothingMode
  ): Promise<DepthTensorResult> {
    const requestId = this.nextRequestId++;
    const transferBuffer = payload.rgbaBytes.slice().buffer;

    return new Promise<DepthTensorResult>((resolve, reject) => {
      this.pendingJobs.set(requestId, {
        requestId,
        specimenId,
        rgbaBackup: payload.rgbaBytes,
        width: payload.width,
        height: payload.height,
        smoothing,
        resolve,
        reject,
      });

      this.postToWorker(
        {
          type: 'infer',
          requestId,
          specimenId,
          rgbaBuffer: transferBuffer,
          width: payload.width,
          height: payload.height,
          smoothing,
          forceWasm: this.forceWasmOnly,
        },
        [transferBuffer]
      );
    });
  }

  private terminateWorker(): void {
    if (this.worker) {
      this.worker.onmessage = null;
      this.worker.onerror = null;
      this.worker.terminate();
      this.worker = null;
    }
    for (const job of this.pendingJobs.values()) {
      job.reject(new Error('Depth worker terminated on unmount.'));
    }
    this.pendingJobs.clear();
    this.inFlightPromises.clear();
  }
}

const workerBridge = new DepthWorkerBridge();

export function useDepthEngine(): UseDepthEngineReturn {
  const [depthResult, setDepthResult] = useState<DepthTensorResult | null>(null);
  const [isInferring, setIsInferring] = useState<boolean>(false);
  const [provider, setProvider] = useState<ExecutionProvider>(
    workerBridge.currentProvider
  );
  const [progress, setProgress] = useState<ModelDownloadProgress>(
    workerBridge.currentProgress
  );
  const [smoothing, setSmoothingState] = useState<SmoothingMode>('bilateral');
  const [error, setError] = useState<string | null>(null);
  const [fps, setFps] = useState<number>(60);
  // Bumped whenever a background cache entry is stored so getCachedDepth badges update
  const [, setCacheRevision] = useState<number>(0);

  const cacheMapRef = useRef<Map<string, DepthTensorResult>>(
    workerBridge.sharedCache
  );
  const latestBySpecimenRef = useRef<Map<string, DepthTensorResult>>(
    workerBridge.sharedLatestBySpecimen
  );
  const smoothingRef = useRef<SmoothingMode>('bilateral');
  const activeSpecimenRef = useRef<SpecimenItem | null>(null);
  const latestCallTokenRef = useRef<number>(0);
  const pendingCountRef = useRef<number>(0);
  const isMountedRef = useRef<boolean>(true);

  useEffect(() => {
    isMountedRef.current = true;
    const unsubscribe = workerBridge.subscribe({
      onProvider: (nextProvider) => {
        if (isMountedRef.current) {
          setProvider(nextProvider);
        }
      },
      onProgress: (nextProgress) => {
        if (isMountedRef.current) {
          setProgress(nextProgress);
        }
      },
      onGlobalError: (errMessage) => {
        if (isMountedRef.current) {
          setError(errMessage);
        }
      },
    });

    return () => {
      isMountedRef.current = false;
      unsubscribe();
    };
  }, []);

  // Lightweight rAF telemetry FPS counter (updates state only when integer FPS changes every 500ms)
  useEffect(() => {
    let rafId = 0;
    let frameCount = 0;
    let windowStart = performance.now();

    const tick = (now: number) => {
      frameCount += 1;
      const elapsed = now - windowStart;
      if (elapsed >= 500) {
        const measured = Math.min(144, Math.max(1, Math.round((frameCount * 1000) / elapsed)));
        setFps((prev) => (prev === measured ? prev : measured));
        frameCount = 0;
        windowStart = now;
      }
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
    };
  }, []);

  const getCachedDepth = useCallback(
    (specimenId: string): DepthTensorResult | undefined => {
      const preferredKey = `${specimenId}:${smoothingRef.current}`;
      const exactMatch = cacheMapRef.current.get(preferredKey);
      if (exactMatch) {
        return exactMatch;
      }
      return latestBySpecimenRef.current.get(specimenId);
    },
    []
  );

  const runInference = useCallback(
    async (
      specimen: SpecimenItem,
      opts?: { force?: boolean; smoothingOverride?: SmoothingMode }
    ): Promise<DepthTensorResult> => {
      const targetSmoothing = opts?.smoothingOverride ?? smoothingRef.current;
      const force = Boolean(opts?.force);
      const cacheKey = `${specimen.id}:${targetSmoothing}`;

      activeSpecimenRef.current = specimen;
      const callToken = ++latestCallTokenRef.current;

      if (!force) {
        const cached = cacheMapRef.current.get(cacheKey);
        if (cached) {
          latestBySpecimenRef.current.set(specimen.id, cached);
          if (isMountedRef.current) {
            setError(null);
            setDepthResult(cached);
            if (workerBridge.modelReady) {
              setProgress({
                status: 'ready',
                progress: 100,
                message: `Depth Anything V2 ready (${cached.provider} ${cached.dtype.toUpperCase()})`,
              });
            }
          }
          return cached;
        }
      }

      if (isMountedRef.current) {
        setError(null);
        pendingCountRef.current += 1;
        setIsInferring(true);
        if (workerBridge.modelReady) {
          setProgress({
            status: 'inferring',
            progress: 100,
            message: `Inferring depth tensor - ${specimen.title}`,
          });
        }
      }

      try {
        let resultPromise = !force
          ? workerBridge.inFlightPromises.get(cacheKey)
          : undefined;

        if (!resultPromise) {
          resultPromise = (async () => {
            workerBridge.ensureWorker();
            const resized = await loadAndResizeSpecimen(
              specimen.imageUrl,
              MAX_INFERENCE_DIMENSION
            );
            const computed = await workerBridge.dispatchInference(
              specimen.id,
              resized,
              targetSmoothing
            );
            cacheMapRef.current.set(cacheKey, computed);
            latestBySpecimenRef.current.set(specimen.id, computed);
            return computed;
          })();

          if (!force) {
            workerBridge.inFlightPromises.set(cacheKey, resultPromise);
          }

          void resultPromise
            .finally(() => {
              if (workerBridge.inFlightPromises.get(cacheKey) === resultPromise) {
                workerBridge.inFlightPromises.delete(cacheKey);
              }
            })
            .catch(() => {
              // Handled by awaiting caller below
            });
        }

        const result = await resultPromise;

        if (isMountedRef.current) {
          setCacheRevision((v) => v + 1);
          if (latestCallTokenRef.current === callToken) {
            setDepthResult(result);
          }
        }

        return result;
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : 'Depth Anything V2 inference failed.';
        if (isMountedRef.current) {
          setError(message);
          setProgress({
            status: 'error',
            progress: 0,
            message,
          });
        }
        throw err instanceof Error ? err : new Error(message);
      } finally {
        if (isMountedRef.current) {
          pendingCountRef.current = Math.max(0, pendingCountRef.current - 1);
          if (pendingCountRef.current === 0) {
            setIsInferring(false);
          }
        }
      }
    },
    []
  );

  const setSmoothing = useCallback(
    (nextMode: SmoothingMode) => {
      const prevMode = smoothingRef.current;
      smoothingRef.current = nextMode;
      setSmoothingState(nextMode);

      if (prevMode !== nextMode && activeSpecimenRef.current) {
        void runInference(activeSpecimenRef.current, {
          smoothingOverride: nextMode,
        }).catch(() => {
          // Error surfaced via error state
        });
      }
    },
    [runInference]
  );

  return {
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
  };
}
