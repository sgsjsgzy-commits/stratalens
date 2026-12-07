# StrataLens — WebGPU AI Spatial Laboratory

> **Tagline:** Turn any 2D geological, planetary, architectural, or inspection photograph into a measurable, relightable 3D spatial laboratory—running 100% client-side in the browser via WebGPU and `Depth Anything V2` with zero servers and zero API keys.
>
> - **Live Production URL:** [https://stratalens-lab.vercel.app](https://stratalens-lab.vercel.app) *(Primary Alias)* · [https://gemini-code-1786713661212.vercel.app](https://gemini-code-1786713661212.vercel.app) *(Deployment Alias — Zero-cookie public access · 100% client-side WebGPU / WASM)*
> - **75s Interactive Auto-Demo URL:** [https://stratalens-lab.vercel.app/?autodemo=1](https://stratalens-lab.vercel.app/?autodemo=1) · [https://gemini-code-1786713661212.vercel.app/?autodemo=1](https://gemini-code-1786713661212.vercel.app/?autodemo=1) *(Hands-free 5-act spatial choreography & live failure-case inspection)*
> - **Public GitHub Repository:** [https://github.com/sgsjsgzy-commits/stratalens](https://github.com/sgsjsgzy-commits/stratalens)

---

## 1. Problem Framing & Spatial Utility

Field scientists, structural engineers, planetary geologists, and cultural heritage conservators routinely capture **single 2D monocular photographs** under fixed ambient lighting—a canyon outcrop from a ridge, an orbital frame of an impact crater, weathered stone masonry, or a corroded industrial weld seam. While those photographs contain rich implicit structural cues, **2D pixels trap 3D surface geometry behind baked illumination**:

1. **No Raking-Light Inspection After Capture:** Subtle micro-relief—fracture planes, erosion terraces, tool marks, and surface pitting—only becomes legible under oblique raking illumination (`10°–25°` solar elevation). Once a photo is taken at noon or under diffuse overcast sky, physical relighting is impossible without a 3D surface normal and heightfield model.
2. **No Cross-Sectional Relief or Slope Metrology:** Extracting a quick `A -> B` topographic elevation transect, relative step height (`ΔZ`), or maximum slope gradient normally requires multi-view Structure-from-Motion (SfM) photogrammetry rigs, LiDAR hardware, or heavyweight desktop GIS suites (QGIS, CloudCompare, Blender).
3. **Cloud Latency, Cost & Data-Privacy Friction:** Existing AI 3D reconstruction demos upload high-resolution imagery to remote GPU servers behind paid API keys—unacceptable for offline field laptops, embargoed research imagery, or sensitive industrial/proprietary captures.

**StrataLens** solves this directly inside a static browser tab. Drop any image (or inspect built-in procedural specimens), and StrataLens executes **`Depth Anything V2`** locally via **WebGPU (`fp32`)** (with automatic **WASM `q8`** fallback) inside an isolated Web Worker. Within seconds, the 2D photograph lifts into an interactive, measurable 2.5D spatial instrument equipped with four custom GLSL diagnostic shaders, ray-marched raking-light self-shadows, an `A -> B` bilinear elevation profiler, and 1-click binary `.STL` mesh export.

---

## 2. Role of the AI Model & Representative Input/Output Tensor Specifications

### Why Deep Monocular Depth AI Is Strictly Indispensable
Recovering surface elevation `Z(x, y)` from a single RGB image `I(x, y)` is an ill-posed inverse optical problem: pixel intensity `I = ρ(x, y) · max(0, n(x, y) · l)` conflates dark material albedo `ρ` (e.g., dark basalt strata or ink lines) with deep geometric recesses and cast shadows. Classical image processing (luminance displacement, Sobel/Laplacian filters, or naive Shape-from-Shading) catastrophically mistakes dark surface pigment for trenches and bright specular highlights for peaks.

StrataLens relies on **`onnx-community/depth-anything-v2-small`** (`24.8M` parameters: a **DINOv2 ViT-Small** vision transformer backbone paired with a multi-scale **Dense Prediction Transformer (DPT)** fusion decoder). Trained via synthetic teacher distillation across millions of scenes, the ViT-S self-attention layers integrate global horizon/perspective context with fine local occlusion boundaries to separate material albedo from true surface relief.

### Client-Side Execution Pipeline (`src/workers/depth.worker.ts`)
- **Runtime:** `@huggingface/transformers` v3 (`pipeline('depth-estimation', 'onnx-community/depth-anything-v2-small')`) running off the main thread in an ES Module Web Worker so Three.js WebGL rendering remains locked at **`120 FPS`** on Desktop Chrome.
- **Automatic Hardware Negotiation:**
  1. Probes `navigator.gpu.requestAdapter()` in the worker context and initializes the **WebGPU `fp32`** execution provider when supported.
  2. Automatically falls back to **ONNX Runtime WebAssembly (`WASM`, quantized `q8`)** if WebGPU is absent, adapter creation returns `null`, or runtime shader compilation fails—guaranteeing universal execution across judge laptops (measured at **`2685–2759 ms`** per `518x388` specimen in Desktop Chrome Web Worker fallback).

### Representative Input & Output Tensor Specifications

| Pipeline Stage | Representation / Shape | Data Type & Range | Technical Role |
| :--- | :--- | :--- | :--- |
| **1. Source Specimen** | `800 x 600 x 3` (or user upload) | `uint8` sRGB `[0, 255]` | Full-resolution texture retained on main thread for sharp WebGL `uColorMap` albedo |
| **2. Worker Pre-Resize** | `518 x 388 x 4` (`200,984` px) | `Uint8ClampedArray` (`ArrayBuffer`) | Proportionally scaled so `max(W, H) <= 518` (`518 * 388 = 200,984` px; `37 x 14 = 518` ViT-S patch stride), transferred zero-copy to worker |
| **3. ViT-S Model Input** | `float32[1, 3, 392, 518]` | Planar RGB normalized `(x/255 - μ) / σ` | ImageNet normalization (`μ = [0.485, 0.456, 0.406]`, `σ = [0.229, 0.224, 0.225]`) feeding 12 ViT-S attention blocks |
| **4. Raw DPT Output** | `predicted_depth`: `float32[1, 388, 518]` | Affine-invariant relative disparity `[minRaw, maxRaw]` | Multi-scale DPT neck fuses ViT tokens from layers `[3, 6, 9, 12]` into dense per-pixel relative inverse-depth |
| **5. Spatial Heightmap** | `Float32Array(200984)` (`518 x 388`) | Normalized `[0.0, 1.0]` (`0` = basin, `1` = peak) | Min-max normalized + optional separable 5-tap `Gaussian` or `5x5` edge-preserving `Bilateral` filter (`σ_s = 1.5, σ_r = 0.065`); uploaded to `THREE.DataTexture` (`RedFormat`, `FloatType`) |

---

## 3. Full Tech Stack & Attribution (Open-Source vs. Hackathon-Built)

### Pre-Existing Open-Source Models & Libraries Used
- **`onnx-community/depth-anything-v2-small`**: Open-weights ONNX export of *Depth Anything V2 Small* (Yang et al., NeurIPS 2024).
- **`@huggingface/transformers` (`^3.3.3` / `3.8.1`)**: Browser & Node ONNX Runtime WebGPU / WASM model loader and image processor.
- **`three` (`^0.170.0`)**: Core WebGL scene graph, `DataTexture`, `ShaderMaterial`, `Points`, and `OrbitControls`.
- **`react` (`^18.3.1`), `typescript` (`^5.6.3`), `vite` (`^5.4.11`), `tailwindcss` (`^3.4.17`), `lucide-react`**: Frontend UI framework, build bundler, utility styling, and vector iconography.

### 100% Built From Scratch During the Hackathon
1. **Zero-Backend WebGPU/WASM Depth Worker & Tensor Cache (`src/workers/depth.worker.ts`, `src/hooks/useDepthEngine.ts`)**: Hardware capability probing, graceful WebGPU-to-WASM fallback, real-time shard download telemetry, separable Gaussian & `5x5` spatial-range bilateral heightfield filtering, and detached-buffer-safe `Map` caching.
2. **Custom 4-Mode GLSL Spatial Shader Engine (`src/components/Viewport3D.tsx`)**:
   - Vertex displacement + optical cyan laser scan sweep & damped harmonic spring morph (`0.00 -> 0.38`).
   - `01 · LIT RELIEF`: Central-difference analytical normal synthesis from `uDepthMap` gradients, directional sun irradiance, multi-step heightfield ray-marched raking self-shadows, and cavity ambient occlusion.
   - `02 · HYPSOMETRIC`: Analytical polynomial Turbo scientific elevation colormap + relief hillshading.
   - `03 · TOPO ISOLINES`: Screen-space partial derivative (`fwidth(elevation * uContourDensity)`) anti-aliased minor/major contour lines (`#38BDF8` / `#F59E0B`).
   - `04 · POINT MATRIX`: Synchronized `220x165` (`36,300`-point) custom GLSL LiDAR point cloud.
3. **Interactive Optical Metrology Controls (`PolarSunDial.tsx`, `ElevationProfiler.tsx`, `exporters.ts`)**: `120x120px` SVG azimuth/elevation sun-dial controller, 3D raycast-draggable `A -> B` terrain transect pins, 128-sample bilinear elevation profiler (`ΔZ`, mean elevation, max slope `deg`/`%`), binary `.STL` mesh generator with facet normals, and lossless Depth `.PNG` exporter.
4. **Procedural Specimen Synthesizer & Reproducible Analytical Ground-Truth Benchmark (`scripts/generate-specimens.mjs`, `scripts/run-benchmark.mjs`, `submission/benchmark-results.json`)**: Pure Node.js (`node:zlib` + custom CRC32 & PNG chunk writer) generator producing 5 local `800x600` 24-bit RGB specimens from closed-form mathematical heightfields `Z_true(x, y)` (3 Lambertian spatial terrains + 2 targeted optical/projective failure cases), paired with an automated `200,984`-pixel ONNX evaluation suite.
5. **5-Specimen Analytical Benchmark Modal & 1-Click `1080p60` Cinema Director (`EvalGalleryModal.tsx`, `PromoVideoDirector.tsx`)**: Interactive metrology benchmark gallery with live failure-case loading, plus a built-in `1920x1080` @ `60 FPS` `MediaRecorder` cinema compositor with pre-flight live AI warmup and a procedural Web Audio API analog synth soundtrack.

---

## 4. AI Assistance Disclosure

In accordance with AI OpenBuild transparency guidelines:
- **AI Coding Assistance Used For:** Accelerating TypeScript interface boilerplate, iterating on GLSL fragment shader math (specifically tuning `fwidth()` screen-space derivative contour line thickness and multi-step heightfield shadow ray-marching), tuning Web Audio API biquad low-pass filter envelopes, and structuring Markdown tables.
- **Human Engineering & Verification:** System architecture, WebGPU-to-WASM fallback fault handling, `preserveDrawingBuffer` zero-CORS canvas security guarantees, mathematical formulation of the analytical `Z_true(x, y)` ground-truth benchmark and non-Lambertian/projective monocular depth failure diagnostics, and end-to-end build/type verification were directed, audited, and validated under strict automated verification gates.

---

## 5. Reproducible Analytical Ground-Truth Benchmark & Browser Telemetry

### Mathematical Ground-Truth Evaluation Protocol (`scripts/run-benchmark.mjs` -> `submission/benchmark-results.json`)
To eliminate subjective visual claims and unrun synthetic placeholders, StrataLens evaluates **`onnx-community/depth-anything-v2-small`** (`dtype: 'q8'`) directly against the **exact closed-form mathematical heightfields `Z_true(x, y)`** that generated all 5 built-in `800x600` specimens in `scripts/generate-specimens.mjs`. Any judge can reproduce `submission/benchmark-results.json` bit-for-bit with:

```bash
npm run benchmark
# executes: node scripts/run-benchmark.mjs
```

At the exact application worker resolution of **`518 x 388` (`200,984` pixels)** with the default `5x5` edge-preserving bilateral filter (`σ_spatial = 1.5`, `σ_range = 0.065`), the benchmark computes:
1. **Spearman Depth Rank Correlation (`ρ` in `[-1, 1]`)**: Exact `200,984`-pixel monotonic rank correlation between `Z_pred` (both bilateral-smoothed `spearmanRho` and raw `spearmanRhoRaw`) and analytical ground truth `Z_true(x, y)`, supplemented by interior-monument ROI (`r <= 0.606`), planar-detrended relief, and vertical-ramp bias diagnostics.
2. **Sobel Structural Discontinuity `Edge F1`**: `3x3` Sobel gradient magnitude salience (`threshold = mean + 0.75 · std`) evaluated with a `2 px` spatial tolerance radius (`precision`, `recall`, and `F1`).
3. **Least-Squares Affine-Aligned `MAE` & `RMSE`**: Scale-and-shift least-squares alignment `Z_aligned = clamp01(s · Z_pred + b)` against `Z_true` on `[0, 1]`, isolating structural geometry error from affine monocular scale ambiguity.

### 5-Specimen Real Quantitative Benchmark Table (`submission/benchmark-results.json`)

| ID | Specimen (`518x388` · `200,984` px) | Optical Regime | Spearman `ρ` (`Raw ρ`) | ROI / Prior Diagnostic `ρ` | Sobel `Edge F1` (`Prec / Rec`) | Aligned `MAE` | Aligned `RMSE` | Node ONNX `q8` | Analytical `Z_true(x, y)` & Failure Behavior |
| :- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`S01`** | **Canyon Strata & Escarpment** | Lambertian Oblique Aerial Stratigraphy | **`0.8388`** (`0.8386`) | Detrended relief `ρ = 0.4947` | **`0.5113`** (`0.5497 / 0.4779`) | **`0.0904`** | **`0.1170`** | `1573 ms` | High oblique camera-space fidelity (`Z_true = normalize(0.22·ny + 0.14·H_canyon)`) recovering sinuous gorge, tributaries & 7-band sandstone steps |
| **`S02`** | **Planetary Impact Crater & Rim Ridges** | Low-Albedo Oblique-Sun `0°` Nadir Regolith | **`-0.2358`** (`-0.2358`) | Horizon ramp `ρ_y = 0.8306` · Detrended `-0.4318` | **`0.5034`** (`0.7355 / 0.3827`) | **`0.1224`** | **`0.1782`** | `1168 ms` | Sharp rim/terrace edge precision (`0.7355`), while `0°` nadir raking regolith triggers terrestrial horizon ramp & Crater-to-Dome relief inversion (`+0.2117` dome vs `-0.3146` true basin) |
| **`S03`** | **Stepped Architectural Amphitheater** | Lambertian Concentric Limestone Risers | **`0.0507`** (`0.0505`) | **Interior Monument `ρ = 0.6333`** (`93,728` px) | **`0.4011`** (`0.7197 / 0.2780`) | **`0.1353`** | **`0.1953`** | `1162 ms` | Monotonic climb across all 19 concentric cavea tiers & peristyle (`0.3113 -> 0.6665`); full-frame `0.0507` reflects sunken-bowl ground truth (`H_plaza = 0.738`) vs free-standing colosseum prior (`Z_plaza = 0.1170`) |
| **`F01`** | **Specular Water & Mirror** *(Failure #1)* | **Non-Lambertian Fresnel Mirror Plane** | **`0.1457`** (`0.1448`) | Detrended `-0.5141` | **`0.6317`** (`0.9974 / 0.4622`) | **`0.1283`** | **`0.1861`** | `1115 ms` | **FAIL:** Carves **`mirrorApertureDeltaZ = 0.3667`** virtual alpine cavity (`0.1742` drop below same-row coping) inside strictly flat `trueMirrorDeltaZ = 0.0000` mirror (`85,092` px) |
| **`F02`** | **Escher / Isometric Linework** *(Failure #2)* | **Zero-Perspective Non-Integrable Ink** | **`0.3424`** (`0.3424`) | **3D Facet `ρ = -0.0886`** · Y-Ramp `ρ = 0.6232` | **`0.7181`** (`0.7706 / 0.6724`) | **`0.0706`** | **`0.1256`** | `1133 ms` | **FAIL:** Zero-vanishing-point Penrose loop (`loop gap = 4`) triggers fallback vertical ramp (`0.6232`), negative 3D facet ordering (`-0.0886`) & ink creases (`ΔZ = 0.0260`, peak `0.3724`) |

### Aggregate Lambertian vs. Non-Lambertian / Projective Contrast
- **Lambertian Perspective & Interior Architectural Recovery (`S01`, `S03`)**: When perspective proximity cues align with Lambertian shading (`S01`), `Depth Anything V2 Small` achieves **`ρ = 0.8388`** (`MAE = 0.0904`, `RMSE = 0.1170`). Within the `93,728`-pixel circular amphitheater monument (`S03`, `r <= 0.606`), radial mean elevation increases strictly monotonically from the sunken orchestra pit through all 19 seating tiers and 28-column peristyle (`[0.3113, 0.3826, 0.4793, 0.5435, 0.6093, 0.6665]`, **`interiorMonumentSpearmanRho = 0.6333`**).
- **Nadir Orbital & Sunken-Datum Prior Sensitivity (`S02`, `S03` full-frame)**: Evaluating against strict `0°` nadir mathematical heightfields exposes two classic monocular priors that accounts for the full-frame Lambertian mean (`ρ = 0.2179`, `Edge F1 = 0.4719`, `MAE = 0.1160`, `RMSE = 0.1635`): in `S02`, overhead raking sunlight without a sky horizon triggers both a terrestrial bottom-to-top ground ramp (`verticalHorizonRampRho = 0.8306`) and the well-known planetary **Crater-to-Dome relief ambiguity** (`predictedBowlMinusPlainDeltaZ = +0.2117` vs `trueBowlMinusPlainDeltaZ = -0.3146`, `ρ = -0.2358`), even while crater rim/terrace edges remain sharply localized (`edgePrecision = 0.7355`).
- **Non-Lambertian & Zero-Perspective Breakdown (`F01`, `F02`)**: Across the two dedicated failure specimens (full-frame mean `ρ = 0.2440`), high `Edge F1` (`0.6317` and `0.7181`) reflects strong ViT edge detection on reflected snowlines and 2D ink strokes rather than valid 3D geometry—hallucinating a **`0.3667` virtual cavity** inside a physically flat `0.0000` mirror (`F01`) and inverting 3D isometric facet ranks to **`ρ = -0.0886`** (`F02`).

### Authentic Runtime & Desktop Chrome Browser Telemetry

| Execution Environment | Provider & Quantization | Tensor Resolution | Measured Inference Latency | Viewport Rendering FPS |
| :--- | :--- | :---: | :---: | :---: |
| **Desktop Chrome Browser** *(Live Web Worker)* | **`ONNX WASM q8`** *(automatic fallback)* | `518 x 388` (`200,984` px) | **`2685–2759 ms`** per specimen | **`120 FPS`** *(locked Three.js custom GLSL)* |
| **Automated Node Benchmark** (`node v22.23.5`, `2` Xeon vCPUs) | **`onnxruntime-node 1.21.0` (`q8`)** | `518 x 388` (`200,984` px) | **`1115–1573 ms`** warm (`1162 ms` median, `1230 ms` mean; `1521 ms` cold, `467 ms` load) | Headless CLI (`scripts/run-benchmark.mjs`) |

---

## 6. Deep-Dive Honest Failure Case Analysis

Rather than hiding model failures in static screenshots, StrataLens ships **two interactive failure-case specimens directly in the application** (`failure-specular-mirror` and `failure-escher-isometric`) so judges can execute `Depth Anything V2` on them live and inspect the resulting 3D mesh anomalies with the `A -> B` elevation profiler.

### Failure Case #1: Specular Water & Architectural Mirror Reflections (`failure-specular-mirror` · `F01`)
- **Underlying Optical Physics:** A calm obsidian/water reflecting basin is a physically **flat horizontal plane** (`z(x, y) = z_0`, analytical `trueMirrorDeltaZ = 0.0000` across all `85,092` mirror aperture pixels). Governed by the law of specular reflection (`θ_i = θ_r`) and Fresnel reflectance, rays entering the camera from the basin originate from a *virtual image* of sunlit alpine peaks at optical path length `d_virtual = d_camera_to_mirror + d_mirror_to_peak`.
- **Why `Depth Anything V2` Fails:** Because a single unpolarized RGB frame carries zero time-of-flight phase or stereo disparity signal, the ViT-S encoder relies on semantic and luminance priors (high-contrast reflected snow ridgelines against sky gradients). Global self-attention interprets the reflected peaks inside the mirror aperture as recessed 3D topography while compressing the distant upright mountains near the top edge toward `0.00`.
- **Measured 3D Hallucination (`benchmark-results.json` & Live StrataLens Transect):** Rotating the mesh in `01 · LIT RELIEF` or `03 · TOPO ISOLINES` and dragging the `A -> B` transect across the basalt coping reveals a **`mirrorApertureDeltaZ = 0.3667` virtual depth cavity** (`P99 - P01 = 0.3390`, `sameRowCopingToMirrorDrop = 0.1742`, `planarDetrendedReliefRho = -0.5141`, full-frame `Spearman ρ = 0.1457`) carved directly into the `ΔZ_true = 0.0000` flat mirror plane.
- **Engineering Mitigation Path:** Pair monocular inference with a semantic glass/water segmentation head (e.g., SAM/SegFormer mirror mask) enforcing a RANSAC-fitted planar Dirichlet boundary condition across detected specular polygons, or incorporate multi-view / polarization cues (`DoLP`) to separate surface reflection from virtual depth.

### Failure Case #2: Escher / Isometric Ambiguous Technical Linework (`failure-escher-isometric` · `F02`)
- **Underlying Projective Geometry:** Isometric architectural drawings, trimetric Necker/Thiéry cubes, and Penrose impossible staircases use parallel orthographic projection (`focal length f -> ∞`), stripping away all `1/Z` perspective vanishing-point convergence, atmospheric haze, and continuous Lambertian shading gradients. Moreover, the 16-block Penrose staircase defines a **non-conservative (non-integrable) gradient field** with a closed-loop topological elevation gap of `4.0` steps (`∮ ∇z · dl ≠ 0`).
- **Why `Depth Anything V2` Fails:**
  1. *Mathematical Integrability Constraint:* The DPT decoder outputs a single-valued scalar heightfield `z: ℝ² -> [0, 1]`. Any scalar field has identically zero curl (`∇ x ∇z = 0`), making it mathematically impossible for a continuous 2.5D heightmap to represent an endlessly ascending Penrose loop.
  2. *Fallback to Vertical Image-Plane Bias & Ink Creases:* Deprived of perspective convergence and shading gradients, the ViT-S prior defaults to a strong natural-image vertical ground-plane ramp (**`verticalRampBiasRho = 0.6232`**) while latching onto 2D black ink outlines (`edgeF1 = 0.7181`).
- **Measured 3D Hallucination (`benchmark-results.json` & Live StrataLens Viewport):** Switching to `02 · HYPSOMETRIC` and `03 · TOPO ISOLINES` exposes parallel horizontal contour bands driven by the `0.6232` vertical ramp bias, **negative ordinal step correlation across the drawn 3D polyhedral facets (`facetOnlySpearmanRho = -0.0886`, full-frame `ρ = 0.3424`)**, and localized depth creases along the `7,812` sampled ink boundary pixels (`inkTrenchDelta = 0.0260`, `maxInkCreaseDelta = 0.3724`).
- **Engineering Mitigation Path:** Pre-screen high-contrast technical line drawings via junction-catalog line labeling (Huffman-Clowes / Sugihara linear-algebraic realizability test) to flag non-integrable impossible figures before heightfield lifting, or allow users to specify orthographic coplanar polygon constraints.

---

## 7. Quick Judge Verification & Reproduction Guide

1. **Interactive Live Lab:** Open [https://stratalens-lab.vercel.app](https://stratalens-lab.vercel.app) (or [https://gemini-code-1786713661212.vercel.app](https://gemini-code-1786713661212.vercel.app), or locally `npm install && node scripts/generate-specimens.mjs && npm run dev`). Observe the hardware pill negotiate `ONNX WebGPU · fp32` or `ONNX WASM · q8` (`2685–2759 ms` in Desktop Chrome while rendering at `120 FPS`), sweep the `120x120` **Polar Sun-Dial** at low `15°` raking angles, cycle all **4 GLSL Shader Modes**, drag the **`A -> B` Transect Pins**, and export a binary **`.STL`** mesh.
2. **Reproduce the Analytical Benchmark CLI:** Clone [https://github.com/sgsjsgzy-commits/stratalens](https://github.com/sgsjsgzy-commits/stratalens) and run `npm run benchmark` (`node scripts/run-benchmark.mjs`) to recompute all `200,984`-pixel metrics in `submission/benchmark-results.json`.
3. **Hands-Free 75s Automated Choreography:** Open [https://stratalens-lab.vercel.app/?autodemo=1](https://stratalens-lab.vercel.app/?autodemo=1) (or click **`Auto-Demo`** in the top header) to watch the automated 5-act demonstration including live failure-case switching.
4. **Interactive Failure-Case Verification:** Click **`Analytical Eval (5 SPECIMENS · 2 FAILURE CASES)`** in the header to inspect the 5-specimen ground-truth table and click **`Load Live in 3D Spatial Lab`** on *Specular Water & Mirror Reflection* or *Escher / Isometric Ambiguous Linework*.
5. **1-Click `1080p60` Promo Video Export:** Click **`Export 75s Promo Video`** in the top header to pre-warm `Depth Anything V2`, composite a `1920x1080` @ `60 FPS` master cinema stream with procedural Web Audio analog synth accompaniment, and download `StrataLens_AI_OpenBuild_1080p.mp4` (or `.webm`).

---

## 8. Team & Role

- **Team Structure:** **Solo Student Builder (1 person)** — conceived, architected, implemented, benchmarked, and deployed end-to-end by a single student engineer.
- **End-to-End Solo Engineering Responsibilities:**
  - **System Architecture & Obsidian Optical Instrument UI:** Designed the zero-backend static client architecture, locked spatial TypeScript contracts (`src/types/spatial.ts`), zero-CORS procedural PNG specimen pipeline (`scripts/generate-specimens.mjs`), and machined HUD interface (`src/App.tsx`, `src/index.css`).
  - **WebGPU / WASM Depth Worker Pipeline:** Engineered the isolated ES Module Web Worker (`src/workers/depth.worker.ts`, `src/hooks/useDepthEngine.ts`) running `onnx-community/depth-anything-v2-small` with automatic `WebGPU fp32` -> `ONNX WASM q8` hardware fallback, zero-copy `ArrayBuffer` transfers (`518x388` = `200,984` px), and separable Gaussian / `5x5` edge-preserving bilateral filtering.
  - **4-Mode Custom GLSL Shaders & Spatial Metrology:** Authored the `256x192` displaced heightfield and `36,300`-point LiDAR shaders (`Lit Relief` with multi-step ray-marched raking self-shadows, `Turbo Hypsometric`, `fwidth()` `Topo Isolines`, and `Point Matrix`), `120x120` polar sun-dial controller, 128-sample bilinear `A -> B` cross-section elevation profiler, and watertight binary `.STL` / Depth `.PNG` exporters.
  - **Analytical Ground-Truth Benchmarking & Optical Failure-Case Analysis:** Built the deterministic `200,984`-pixel mathematical ground-truth benchmark runner (`scripts/run-benchmark.mjs` -> `submission/benchmark-results.json`), quantified Desktop Chrome Web Worker & Node ONNX telemetry, and formulated the physics/projective-geometry root-cause analyses for Fresnel specular mirror reflections and non-integrable isometric Penrose linework.
  - **1-Click `1080p60` Master Cinema Compositor:** Built `PromoVideoDirector.tsx` combining live `preserveDrawingBuffer` WebGL capture, kinetic HUD canvas overlays, and procedural Web Audio API analog synthesizer accompaniment into a downloadable `1920x1080` @ `60 FPS` MP4/WebM stream.
