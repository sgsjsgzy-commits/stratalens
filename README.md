# StrataLens — WebGPU AI Spatial Laboratory

> - **Live Production URL:** [https://gemini-code-1786713661212.vercel.app](https://gemini-code-1786713661212.vercel.app) *(Zero-cookie public access · 100% client-side WebGPU / WASM)*
> - **75s Interactive Auto-Demo URL:** [https://gemini-code-1786713661212.vercel.app/?autodemo=1](https://gemini-code-1786713661212.vercel.app/?autodemo=1) *(Hands-free 5-act spatial choreography & live failure-case inspection)*

**StrataLens** turns any 2D photograph—geological outcrop, planetary satellite imagery, architectural masonry, or industrial inspection capture—into a measurable, relightable 3D spatial laboratory running **100% client-side in the browser with WebGPU and zero backend servers or API keys**.

Built for **AI OpenBuild**, StrataLens pairs real in-browser monocular depth estimation (`onnx-community/depth-anything-v2-small` via `@huggingface/transformers` v3) with a custom multi-mode GLSL heightfield shader engine, ray-marched raking-light self-shadowing, a `120x120` polar sun-dial controller, bilinearly interpolated `A -> B` topographic transect metrology, watertight surface `.STL` mesh export, an interactive 15-scene quantitative benchmark & honest failure-case laboratory, and a built-in 1-click `1080p60` cinema promo video exporter.

---

## System Architecture

```mermaid
flowchart LR
  subgraph Input["01 · Zero-CORS Specimen & Upload Layer"]
    A1["5 Procedural 800x600 PNG Specimens\n(scripts/generate-specimens.mjs)"]
    A2["User Drag & Drop / File Picker\n(JPG / PNG / WebP ObjectURL)"]
  end

  subgraph Engine["02 · Web Worker AI Inference (depth.worker.ts)"]
    B1["Offscreen Proportional Resizer\n(Max Edge <= 518px RGBA Buffer)"]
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

  subgraph Output["04 · Physical & Cinema Outputs"]
    D1["Binary .STL 3D Relief Mesh &\nNormalized Depth .PNG Exporters"]
    D2["EvalGalleryModal: 15-Scene Benchmark\n& 2 Interactive Live Failure Cases"]
    D3["PromoVideoDirector: 1-Click 1920x1080@60fps\nMP4/WebM + Web Audio Synth Exporter"]
  end

  A1 --> B1
  A2 --> B1
  B1 --> B2 --> B3 --> B4
  B4 -- "Transferable Float32Array" --> C1
  C1 --> C2 --> C3 --> C4
  C4 --> D1
  C4 --> D2
  C2 --> D3
```

---

## Core Technical Capabilities

### 1. Private Zero-Backend Edge AI Inference (`WebGPU` + `WASM` Fallback)
- Runs **`onnx-community/depth-anything-v2-small`** directly inside an isolated ES Module Web Worker (`src/workers/depth.worker.ts`) via `@huggingface/transformers` v3 so UI rendering and `OrbitControls` remain locked at `60 FPS` during inference.
- **Automatic Hardware Negotiation**: Probes `navigator.gpu.requestAdapter()` to execute `fp32` shaders on WebGPU hardware, and automatically falls back to quantized `q8` ONNX Runtime WebAssembly (`WASM`) if WebGPU is unavailable or throws at runtime.
- **Edge-Preserving Post-Processing**: Normalized `[0.0, 1.0]` `Float32Array` depth tensors support real-time switching between raw model output (`NONE`), separable 5-tap `GAUSSIAN` smoothing, and spatial-range `BILATERAL` filtering that removes high-frequency quantization noise while preserving sharp cliff and architectural step discontinuities.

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

### 4. 15-Scene Quantitative Benchmark & Interactive Live Failure-Case Lab
- The built-in **Evaluation & Failure Cases** modal (`src/components/EvalGalleryModal.tsx`) documents our 15-scene testing matrix across four optical regimes (Geomorphology, Architecture, Macro/Industrial, and Non-Lambertian Optical Failure Regimes).
- Ships two dedicated procedural failure specimens (`failure-specular-mirror.png` and `failure-escher-isometric.png`) that users and judges can **load live into `Depth Anything V2`** to inspect monocular failure mechanics (virtual depth cavities behind specular mirrors and Necker/Penrose scale-inversion on perspective-free isometric linework) in real 3D.

### 5. Built-In 1-Click `1080p60` Cinema Director & `?autodemo=1` Mode
- **`PromoVideoDirector.tsx`** composites the live WebGL viewport (`preserveDrawingBuffer: true`) onto an offscreen `1920x1080` master cinema canvas at `60 FPS` with `#07080A` editorial framing, `1px` optical reticles, live ONNX telemetry (`provider`, tensor `WxH`, real `ms` latency), live `A -> B` elevation sparklines, and kinetic typography across a 75-second 5-act automated choreography.
- **Pre-Flight Live AI Warmup**: Executes authentic `Depth Anything V2` inference on both `canyon-strata` and `failure-specular-mirror` prior to `00:00.0` so 100% of depth maps, latency metrics, and transect curves in the exported video come from live model execution with zero mid-recording stalls.
- **Procedural Web Audio Soundtrack**: Synthesizes a warm `-18 dB` low-pass detuned analog synth pad + optical instrument transition ticks via `AudioContext` + `createMediaStreamDestination()`—zero external audio files.
- **Direct MP4 / WebM Encoding**: Negotiates native `MediaRecorder` `video/mp4` (`avc1` + `mp4a`) first with automatic fallback to `video/webm` (`vp9,opus`) at `12 Mbps`, saving `StrataLens_AI_OpenBuild_1080p.mp4` (or `.webm`).

---

## Local Development & Verification

### Prerequisites
- Node.js `18+` (tested on Node `22`) and a modern Chromium, Firefox, or Safari browser (WebGPU enabled automatically where supported; seamless WASM fallback everywhere else).

### 1. Install Dependencies
```bash
npm install
```

### 2. Generate Zero-CORS Local Specimen PNGs
StrataLens includes a zero-dependency pure Node.js procedural renderer (`node:fs`, `node:path`, `node:zlib` with custom CRC32/PNG chunk writer) that synthesizes all 5 `800x600` 24-bit RGB specimens locally so WebGL and Web Workers never touch external image hosts:
```bash
node scripts/generate-specimens.mjs
```
Generated specimens in `public/specimens/`:
1. `canyon-strata.png` — *Canyon Strata & Escarpment* (Flagship Geomorphology)
2. `impact-crater.png` — *Planetary Impact Crater & Rim Ridges* (Flagship Planetary Science)
3. `stepped-amphitheater.png` — *Stepped Architectural Amphitheater* (Flagship Heritage Architecture)
4. `failure-specular-mirror.png` — *Specular Water & Mirror Reflection* (Honest Failure Case #1)
5. `failure-escher-isometric.png` — *Escher / Isometric Ambiguous Linework* (Honest Failure Case #2)

### 3. Start the Local Development Server
```bash
npm run dev
```
- Standard interactive lab: `http://localhost:5173/`
- **Hands-free 75-second 5-Act Auto-Demo**: `http://localhost:5173/?autodemo=1`

### 4. Type-Check & Build for Production
```bash
npx tsc --noEmit
npm run build
npm run preview
```

---

## Deploying to Vercel

StrataLens is a 100% static single-page application requiring zero server functions, zero environment variables, and zero API keys. `vercel.json` pre-configures SPA rewrites to `/index.html`, skips server-only `onnxruntime-node` CUDA binary downloads during Linux `npm install`, and sets immutable caching headers for `/specimens/*` and `/assets/*`.

- **Verified Live Deployment:** [https://gemini-code-1786713661212.vercel.app](https://gemini-code-1786713661212.vercel.app)
- **75s Auto-Demo:** [https://gemini-code-1786713661212.vercel.app/?autodemo=1](https://gemini-code-1786713661212.vercel.app/?autodemo=1)

```bash
npx vercel --prod
```

---

## Project Structure

```text
stratalens/
├── index.html                          # Space Grotesk + JetBrains Mono & #07080A shell
├── package.json                        # Vite + React 18 + Three.js + Transformers.js v3
├── vercel.json                         # Static SPA rewrites & immutable asset cache headers
├── scripts/
│   └── generate-specimens.mjs          # Zero-dependency Node.js 24-bit PNG specimen synthesizer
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
│   │   ├── EvalGalleryModal.tsx        # 15-scene quantitative benchmark & live failure-case modal
│   │   └── PromoVideoDirector.tsx      # 1-click 1080p60 MP4/WebM cinema director & Web Audio synth
│   ├── App.tsx                         # Obsidian Optical Instrument master HUD shell
│   └── index.css                       # Machined HUD sliders, glass panels & optical reticles
└── submission/
    └── DEVPOST_SUBMISSION.md           # Full AI OpenBuild Devpost writeup & failure analysis
```

---

## Submission Documentation

See [`submission/DEVPOST_SUBMISSION.md`](./submission/DEVPOST_SUBMISSION.md) for the complete AI OpenBuild writeup, including problem framing, representative input/output tensor specifications, open-source vs. hackathon-built attribution, AI assistance disclosure, the 15-scene evaluation benchmark, and deep-dive optical failure-case analysis.
