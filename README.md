# StrataLens — WebGPU AI Spatial Laboratory

> - **Live Production URL:** [https://stratalens-lab.vercel.app](https://stratalens-lab.vercel.app) *(Primary Alias)* · [https://gemini-code-1786713661212.vercel.app](https://gemini-code-1786713661212.vercel.app) *(Deployment Alias — Zero-cookie public access · 100% client-side WebGPU / WASM)*
> - **75s Interactive Auto-Demo URL:** [https://stratalens-lab.vercel.app/?autodemo=1](https://stratalens-lab.vercel.app/?autodemo=1) · [https://gemini-code-1786713661212.vercel.app/?autodemo=1](https://gemini-code-1786713661212.vercel.app/?autodemo=1) *(Hands-free 5-act spatial choreography & live failure-case inspection)*
> - **Public GitHub Repository:** [https://github.com/sgsjsgzy-commits/stratalens](https://github.com/sgsjsgzy-commits/stratalens)

**StrataLens** turns any 2D photograph—geological outcrop, planetary satellite imagery, architectural masonry, or industrial inspection capture—into a measurable, relightable 3D spatial laboratory running **100% client-side in the browser with WebGPU and zero backend servers or API keys**.

Built for **AI OpenBuild** by a solo student builder, StrataLens pairs real in-browser monocular depth estimation (`onnx-community/depth-anything-v2-small` via `@huggingface/transformers` v3) with a custom multi-mode GLSL heightfield shader engine, ray-marched raking-light self-shadowing, a `120x120` polar sun-dial controller, bilinearly interpolated `A -> B` topographic transect metrology, watertight surface `.STL` mesh export, a bit-reproducible **5-specimen analytical ground-truth benchmark** & interactive live failure-case laboratory, and a built-in 1-click `1080p60` cinema promo video exporter.

---

## System Architecture

```mermaid
flowchart LR
  subgraph Input["01 · Zero-CORS Specimen & Upload Layer"]
    A1["5 Procedural 800x600 PNG Specimens\n(scripts/generate-specimens.mjs)"]
    A2["User Drag & Drop / File Picker\n(JPG / PNG / WebP ObjectURL)"]
  end

  subgraph Engine["02 · Web Worker AI Inference (depth.worker.ts)"]
    B1["Offscreen Proportional Resizer\n(518x388 = 200,984 px RGBA Buffer)"]
    B2["Hardware Auto-Negotiation\nWebGPU fp32 -> WASM q8 Fallback"]
    B3["Depth Anything V2 Small\n(ViT-S DINOv2 + DPT Decoder)"]
    B4["Min-Max [0..1] Normalization +\nGaussian / Edge-Preserving Bilateral"]
  end

  subgraph Lab["03 · Obsidian Optical 3D Spatial Lab"]
    C1["Three.js Custom GLSL Shader Engine\n256x192 Mesh + 220x165 LiDAR Points"]
    C2["4 Shader Modes: Lit Relief, Hypsometric,\nfwidth() Topo Isolines, Point Matrix"]
    C3["Polar Sun-Dial Raking Relighting +\nRay-Marched Heightfield Self-Shadows"]
    C4["A -> B Cross-Section Elevation Profiler\n128-Sample Bilinear dZ & Slope Metrology"]
  end

  subgraph Output["04 · Physical, Metrology & Cinema Outputs"]
    D1["Binary .STL 3D Relief Mesh &\nNormalized Depth .PNG Exporters"]
    D2["EvalGalleryModal + run-benchmark.mjs:\n5-Specimen Z_true(x,y) Benchmark & 2 Live Failure Cases"]
    D3["PromoVideoDirector: 1-Click 1920x1080@60fps\nMP4/WebM + Web Audio Synth Exporter"]
  end

  A1 --> B1
  A2 --> B1
  B1 --> B2 --> B3 --> B4
  B4 -- "Transferable Float32Array(200984)" --> C1
  C1 --> C2 --> C3 --> C4
  C4 --> D1
  C4 --> D2
  C2 --> D3
```

---

## Core Technical Capabilities

### 1. Private Zero-Backend Edge AI Inference (`WebGPU` + `WASM` Fallback)
- Runs **`onnx-community/depth-anything-v2-small`** directly inside an isolated ES Module Web Worker (`src/workers/depth.worker.ts`) via `@huggingface/transformers` v3 so UI rendering and `OrbitControls` remain locked at **`120 FPS`** on Desktop Chrome during inference.
- **Automatic Hardware Negotiation**: Probes `navigator.gpu.requestAdapter()` to execute `fp32` shaders on WebGPU hardware, and automatically falls back to quantized `q8` ONNX Runtime WebAssembly (`WASM`) if WebGPU is unavailable or throws at runtime (verified at **`2685–2759 ms`** per `518x388` specimen in Desktop Chrome Web Worker fallback).
- **Edge-Preserving Post-Processing**: Normalized `[0.0, 1.0]` `Float32Array(200984)` depth tensors (`518x388`) support real-time switching between raw model output (`NONE`), separable 5-tap `GAUSSIAN` smoothing, and `5x5` spatial-range `BILATERAL` filtering (`σ_s = 1.5`, `σ_r = 0.065`) that removes high-frequency quantization noise while preserving sharp cliff and architectural step discontinuities.

### 2. Custom 4-Mode GLSL Spatial Shader Viewport
All four surface diagnostic modes are rendered on a high-density `256x192` displaced vertex grid synchronized with a `220x165` `THREE.Points` LiDAR matrix (`src/components/Viewport3D.tsx`):
- **`01 · LIT RELIEF`**: Full-resolution specimen albedo combined with central-difference analytical heightfield normals, directional solar irradiance, multi-step heightfield ray-marched raking self-shadows, and cavity ambient occlusion.
- **`02 · HYPSOMETRIC`**: Perceptually uniform scientific Turbo elevation colormap blended with analytical relief hillshading.
- **`03 · TOPO ISOLINES`**: Anti-aliased sub-pixel topographic contour lines computed via screen-space partial derivatives (`fwidth(elevation * uContourDensity)`), rendering `#38BDF8` minor contours and `#F59E0B` major index contours every 5th interval over an `#07080A` obsidian surface.
- **`04 · POINT MATRIX`**: Displaced 36,300-point LiDAR point cloud (`THREE.Points`) with circular GLSL sprite shaping, elevation-modulated luminance, and optical survey grid accents.

### 3. Raking-Light Relighting & `A -> B` Topographic Metrology
- **Polar Sun-Dial (`120x120px`)**: Interactive polar azimuth (`0°..360°`) and elevation (`5°..88°`) radar pad (`src/components/PolarSunDial.tsx`) designed for low-angle raking-light micro-relief inspection—the same technique used in planetary geology, archaeological epigraphy, and surface defect metrology.
- **`A -> B` Cross-Section Profiler**: Raycast-draggable 3D surface pins project a terrain-hugging `#38BDF8` laser transect across the mesh while `src/components/ElevationProfiler.tsx` computes a 128-sample bilinearly interpolated elevation profile, peak-to-valley relief delta (`ΔZ`), mean elevation, and maximum slope angle (`deg` and `%`).
- **CAD / GIS Export**: One-click export of binary `.STL` triangle meshes (`src/lib/exporters.ts`, computed facet normals up to `180x135` grid resolution) for 3D printing/Blender/CAD, plus lossless grayscale Depth `.PNG` heightmaps.

### 4. Built-In 1-Click `1080p60` Cinema Director & `?autodemo=1` Mode
- **`PromoVideoDirector.tsx`** composites the live WebGL viewport (`preserveDrawingBuffer: true`) onto an offscreen `1920x1080` master cinema canvas at `60 FPS` with `#07080A` editorial framing, `1px` optical reticles, live ONNX telemetry (`provider`, tensor `WxH`, real `ms` latency), live `A -> B` elevation sparklines, and kinetic typography across a 75-second 5-act automated choreography.
- **Pre-Flight Live AI Warmup**: Executes authentic `Depth Anything V2` inference on both `canyon-strata` and `failure-specular-mirror` prior to `00:00.0` so 100% of depth maps, latency metrics, and transect curves in the exported video come from live model execution with zero mid-recording stalls.
- **Procedural Web Audio Soundtrack**: Synthesizes a warm `-18 dB` low-pass detuned analog synth pad + optical instrument transition ticks via `AudioContext` + `createMediaStreamDestination()`—zero external audio files.
- **Direct MP4 / WebM Encoding**: Negotiates native `MediaRecorder` `video/mp4` (`avc1` + `mp4a`) first with automatic fallback to `video/webm` (`vp9,opus`) at `12 Mbps`, saving `StrataLens_AI_OpenBuild_1080p.mp4` (or `.webm`).

---

## 5. Reproducible Analytical Ground-Truth Benchmark & Browser Telemetry

Rather than relying on unverified external estimates, StrataLens ships a deterministic, bit-reproducible analytical benchmark (`scripts/run-benchmark.mjs` -> `submission/benchmark-results.json`). Because every built-in `800x600` specimen in `scripts/generate-specimens.mjs` is synthesized from closed-form mathematical heightfield functions `Z_true(x, y)`, any technical judge can run `npm run benchmark` (`node scripts/run-benchmark.mjs`) to execute real `onnx-community/depth-anything-v2-small` (`dtype: 'q8'`) inference at the exact worker resolution (`518x388` = **`200,984` pixels**, `5x5` bilateral filter `σ_s = 1.5, σ_r = 0.065`) and verify every metric below:

- **Spearman Rank Correlation (`ρ`)**: Exact `200,984`-pixel ordinal depth rank correlation between bilateral-filtered `Z_pred` (plus unsmoothed `spearmanRhoRaw`) and mathematical ground truth `Z_true(x, y)`, alongside interior-monument and planar-detrended ROI correlations.
- **Sobel Structural Boundary `Edge F1`**: `3x3` Sobel gradient salience (`threshold = mean + 0.75 · std`) evaluated at a `2 px` tolerance radius.
- **Scale-and-Shift Aligned `MAE` & `RMSE`**: Least-squares affine alignment `Z_aligned = clamp01(s · Z_pred + b)` against `Z_true` on `[0, 1]`.

### 5-Specimen Real Quantitative Benchmark Table (`submission/benchmark-results.json`)

| ID | Specimen (`518x388` · `200,984` px) | Optical Regime | Spearman `ρ` (`Raw ρ`) | ROI / Secondary `ρ` | Sobel `Edge F1` (`P / R`) | Aligned `MAE` / `RMSE` | Node ONNX `q8` | Analytical `Z_true(x, y)` & Failure Diagnostic |
| :- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`S01`** | **Canyon Strata & Escarpment** | Lambertian Oblique Aerial Stratigraphy | **`0.8388`** (`0.8386`) | Detrended `0.4947` | **`0.5113`** (`0.5497 / 0.4779`) | `0.0904` / `0.1170` | `1573 ms` | High oblique camera-space fidelity recovering sinuous gorge, tributaries & 7-band sandstone steps |
| **`S02`** | **Planetary Impact Crater & Rim Ridges** | Low-Albedo Oblique-Sun `0°` Nadir Regolith | **`-0.2358`** (`-0.2358`) | Horizon ramp `0.8306` | **`0.5034`** (`0.7355 / 0.3827`) | `0.1224` / `0.1782` | `1168 ms` | Sharp rim boundaries (`Prec 0.7355`), but `0°` nadir raking regolith triggers Crater-to-Dome inversion (`+0.2117` dome vs `-0.3146` basin) |
| **`S03`** | **Stepped Architectural Amphitheater** | Lambertian Concentric Limestone Risers | **`0.0507`** (`0.0505`) | **Cavea ROI `0.6333`** (`93,728` px) | **`0.4011`** (`0.7197 / 0.2780`) | `0.1353` / `0.1953` | `1162 ms` | Monotonic climb across all 19 concentric cavea tiers (`0.3113 -> 0.6665`); full-frame reflects sunken bowl (`0.738`) vs colosseum prior (`0.117`) |
| **`F01`** | **Specular Water & Mirror** *(Failure #1)* | **Non-Lambertian Fresnel Mirror Plane** | **`0.1457`** (`0.1448`) | Detrended `-0.5141` | **`0.6317`** (`0.9974 / 0.4622`) | `0.1283` / `0.1861` | `1115 ms` | **FAIL:** Carves **`ΔZ = 0.3667`** virtual alpine cavity (`0.1742` drop below coping) inside strictly flat `ΔZ_true = 0.0000` mirror (`85,092` px) |
| **`F02`** | **Escher / Isometric Linework** *(Failure #2)* | **Zero-Perspective Non-Integrable Ink** | **`0.3424`** (`0.3424`) | **3D Facet `-0.0886`** · Y-Ramp `0.6232` | **`0.7181`** (`0.7706 / 0.6724`) | `0.0706` / `0.1256` | `1133 ms` | **FAIL:** Zero-vanishing-point Penrose loop triggers vertical ground-ramp fallback (`ρ_y = 0.6232`), negative facet rank & ink creases (`ΔZ = 0.0260`, max `0.3724`) |

### Aggregate Contrast & Authentic Browser / Node Telemetry
- **Lambertian Perspective vs. Nadir / Non-Lambertian Priors**: Under oblique aerial perspective (`S01`), `Depth Anything V2 Small` achieves **`ρ = 0.8388`** (`MAE = 0.0904`, `RMSE = 0.1170`), and inside the `93,728`-pixel concentric amphitheater monument (`S03`, `r <= 0.606`) it recovers monotonic 19-tier architectural elevation (**`ρ = 0.6333`**; full-frame Lambertian mean across `S01–S03`: `ρ = 0.2179`, `Edge F1 = 0.4719`, `MAE = 0.1160`, `RMSE = 0.1635` due to `S02`'s `0°` nadir Crater-to-Dome relief inversion `ρ = -0.2358` and `S03`'s excavated plaza boundary). By contrast, across the targeted failure regimes (`F01–F02`, full-frame mean `ρ = 0.2440`), Fresnel mirror reflection induces a **`0.3667` virtual depth cavity** across a `0.0000` flat water plane (`F01`), while orthographic Penrose linework collapses drawn 3D facet ordering to **`ρ = -0.0886`** and defaults to a **`0.6232` vertical image-plane ramp** (`F02`).
- **Desktop Chrome Browser Telemetry (Web Worker)**: Live in-browser execution via the **`ONNX WASM q8` automatic fallback** pipeline at `518x388` (`200,984` px) runs in **`2685–2759 ms`** per specimen while the off-thread architecture keeps the Three.js custom GLSL 4-mode WebGL viewport locked at **`120 FPS`**.
- **Automated Node ONNX Runtime Telemetry (`onnxruntime-node 1.21.0`, `transformers.js 3.8.1`, `q8`)**: `467 ms` pipeline load, `1521 ms` cold first-run inference, and **`1115–1573 ms`** warm inference (`1162 ms` median, `1230 ms` mean).

---

## Local Development & Verification

### Prerequisites
- Node.js `18+` (tested on Node `22`) and a modern Chromium, Firefox, or Safari browser (WebGPU enabled automatically where supported; seamless WASM `q8` fallback everywhere else).

### 1. Install Dependencies
```bash
npm install
```

### 2. Generate Zero-CORS Local Specimen PNGs
StrataLens includes a zero-dependency pure Node.js procedural renderer (`node:fs`, `node:path`, `node:zlib` with custom CRC32/PNG chunk writer) that synthesizes all 5 `800x600` 24-bit RGB specimens locally so WebGL and Web Workers never touch external image hosts:
```bash
node scripts/generate-specimens.mjs
```

### 3. Reproduce the 5-Specimen Analytical Ground-Truth Benchmark
Run real `onnx-community/depth-anything-v2-small` (`518x388`) inference against the exact mathematical ground-truth heightfields `Z_true(x, y)` and regenerate `submission/benchmark-results.json`:
```bash
npm run benchmark
# equivalent to: node scripts/run-benchmark.mjs
```

### 4. Start the Local Development Server
```bash
npm run dev
```
- Standard interactive lab: `http://localhost:5173/`
- **Hands-free 75-second 5-Act Auto-Demo**: `http://localhost:5173/?autodemo=1`

### 5. Type-Check & Build for Production
```bash
npx tsc --noEmit
npm run build
npm run preview
```

---

## Deploying to Vercel

StrataLens is a 100% static single-page application requiring zero server functions, zero environment variables, and zero API keys. `vercel.json` pre-configures SPA rewrites to `/index.html`, skips server-only `onnxruntime-node` CUDA binary downloads during Linux `npm install`, and sets immutable caching headers for `/specimens/*` and `/assets/*`.

- **Primary Clean Live Production URL:** [https://stratalens-lab.vercel.app](https://stratalens-lab.vercel.app)
- **75s Interactive Auto-Demo:** [https://stratalens-lab.vercel.app/?autodemo=1](https://stratalens-lab.vercel.app/?autodemo=1)
- **Verified Deployment Alias:** [https://gemini-code-1786713661212.vercel.app](https://gemini-code-1786713661212.vercel.app)
- **Public GitHub Repository:** [https://github.com/sgsjsgzy-commits/stratalens](https://github.com/sgsjsgzy-commits/stratalens)

```bash
npx vercel --prod
```

---

## Project Structure

```text
stratalens/
├── index.html                          # Space Grotesk + JetBrains Mono & #07080A shell
├── package.json                        # Vite + React 18 + Three.js + Transformers.js v3 + benchmark script
├── vercel.json                         # Static SPA rewrites & immutable asset cache headers
├── scripts/
│   ├── generate-specimens.mjs          # Zero-dependency Node.js 24-bit PNG specimen synthesizer
│   └── run-benchmark.mjs               # Reproducible 5-specimen Z_true(x,y) ONNX benchmark runner
├── public/
│   └── specimens/                      # 5 local zero-CORS 800x600 RGB PNG specimens
├── src/
│   ├── types/spatial.ts                # Locked spatial, tensor, transect & camera contracts
│   ├── lib/
│   │   ├── specimens.ts                # Specimen catalog, failure metadata & user upload loader
│   │   └── exporters.ts                # Binary .STL mesh & grayscale Depth .PNG exporters
│   ├── workers/
│   │   └── depth.worker.ts             # Depth Anything V2 WebGPU fp32 / WASM q8 worker
│   ├── hooks/
│   │   └── useDepthEngine.ts           # Offscreen <=518px resizer, tensor cache & worker bridge
│   ├── components/
│   │   ├── Viewport3D.tsx              # Custom GLSL 4-mode heightfield & LiDAR Three.js lab
│   │   ├── PolarSunDial.tsx            # 120x120 SVG azimuth/elevation raking-light controller
│   │   ├── ElevationProfiler.tsx       # 128-sample bilinear A->B cross-section metrological drawer
│   │   ├── EvalGalleryModal.tsx        # 5-specimen analytical ground-truth benchmark & live failure lab
│   │   └── PromoVideoDirector.tsx      # 1-click 1080p60 MP4/WebM cinema director & Web Audio synth
│   ├── App.tsx                         # Obsidian Optical Instrument master HUD shell
│   └── index.css                       # Machined HUD sliders, glass panels & optical reticles
└── submission/
    ├── benchmark-results.json          # Exact reproducible 200,984-px ONNX benchmark output & telemetry
    └── DEVPOST_SUBMISSION.md           # Full AI OpenBuild Devpost writeup, failure analysis & Team section
```

---

## Submission Documentation

See [`submission/DEVPOST_SUBMISSION.md`](./submission/DEVPOST_SUBMISSION.md) for the complete AI OpenBuild writeup, including problem framing, representative input/output tensor specifications (`518x388` = `200,984` px), open-source vs. hackathon-built attribution, AI assistance disclosure, the reproducible 5-specimen analytical ground-truth benchmark & Desktop Chrome telemetry, deep-dive optical failure-case analysis, and Solo Student Builder team responsibilities.
