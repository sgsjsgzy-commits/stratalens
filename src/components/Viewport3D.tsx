import React, {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type {
  DepthTensorResult,
  NormalizedPoint,
  RenderMode,
  SpecimenItem,
  SunVector,
  Viewport3DHandle,
  ViewportCameraPose,
} from '../types/spatial';

export interface Viewport3DProps {
  specimen: SpecimenItem;
  depthResult: DepthTensorResult | null;
  isInferring: boolean;
  renderMode: RenderMode;
  reliefScale: number;
  contourDensity?: number;
  sunVector: SunVector;
  transectActive: boolean;
  pointA: NormalizedPoint;
  pointB: NormalizedPoint;
  onChangePointA: (pt: NormalizedPoint) => void;
  onChangePointB: (pt: NormalizedPoint) => void;
  onFpsUpdate?: (fps: number) => void;
}

const MAX_WORLD_SPAN = 1.62;
const VERTICAL_UNIT = 0.82;
const TRANSECT_SEGMENTS = 96;
const DEFAULT_CAMERA_POSE = {
  azimuthRad: 0.46,
  polarRad: 0.88,
  distance: 1.98,
  targetX: 0,
  targetY: 0.04,
  targetZ: 0,
};

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

function computePlaneWorldSize(aspectRatio: number): { worldW: number; worldD: number } {
  const aspect = clamp(aspectRatio || 4 / 3, 0.45, 2.5);
  if (aspect >= 1) {
    return { worldW: MAX_WORLD_SPAN, worldD: MAX_WORLD_SPAN / aspect };
  }
  return { worldW: MAX_WORLD_SPAN * aspect, worldD: MAX_WORLD_SPAN };
}

function sunVectorToDirection(sun: SunVector): THREE.Vector3 {
  const azRad = ((sun.azimuthDeg % 360) * Math.PI) / 180;
  const elRad = (clamp(sun.elevationDeg, 5, 88) * Math.PI) / 180;
  const cosEl = Math.cos(elRad);
  // 0 deg = North (-Z), 90 deg = East (+X), 180 deg = South (+Z), 270 deg = West (-X), +Y = Up
  return new THREE.Vector3(
    Math.sin(azRad) * cosEl,
    Math.sin(elRad),
    -Math.cos(azRad) * cosEl
  ).normalize();
}

function sampleDepthCpu(
  depth: DepthTensorResult | null,
  nx: number,
  ny: number
): number {
  if (!depth || !depth.data || depth.width <= 0 || depth.height <= 0) {
    return 0;
  }
  const fx = clamp(nx, 0, 1) * Math.max(0, depth.width - 1);
  const fy = clamp(ny, 0, 1) * Math.max(0, depth.height - 1);
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(depth.width - 1, x0 + 1);
  const y1 = Math.min(depth.height - 1, y0 + 1);
  const tx = fx - x0;
  const ty = fy - y0;

  const d = depth.data;
  const w = depth.width;
  const v00 = d[y0 * w + x0] ?? 0;
  const v10 = d[y0 * w + x1] ?? 0;
  const v01 = d[y1 * w + x0] ?? 0;
  const v11 = d[y1 * w + x1] ?? 0;

  const top = v00 * (1 - tx) + v10 * tx;
  const bottom = v01 * (1 - tx) + v11 * tx;
  return top * (1 - ty) + bottom * ty;
}

function createPinBadgeTexture(letter: 'A' | 'B'): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 128;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, 128, 128);

    // Outer precision badge
    ctx.fillStyle = letter === 'A' ? 'rgba(7, 8, 10, 0.92)' : 'rgba(56, 189, 248, 0.95)';
    ctx.strokeStyle = '#38BDF8';
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.roundRect(20, 20, 88, 88, 10);
    ctx.fill();
    ctx.stroke();

    // Letter
    ctx.fillStyle = letter === 'A' ? '#38BDF8' : '#07080A';
    ctx.font = '700 54px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(letter, 64, 66);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function buildCalibrationStageGeometry(worldW: number, worldD: number): THREE.BufferGeometry {
  const hw = worldW * 0.5 + 0.04;
  const hd = worldD * 0.5 + 0.04;
  const y = -0.012;
  const pts: number[] = [];

  // Outer perimeter rectangle
  pts.push(-hw, y, -hd, hw, y, -hd);
  pts.push(hw, y, -hd, hw, y, hd);
  pts.push(hw, y, hd, -hw, y, hd);
  pts.push(-hw, y, hd, -hw, y, -hd);

  // Graduated perimeter ticks along X and Z
  const ticksX = 16;
  for (let i = 0; i <= ticksX; i++) {
    const x = -hw + (2 * hw * i) / ticksX;
    const tickLen = i % 4 === 0 ? 0.055 : 0.026;
    pts.push(x, y, -hd, x, y, -hd - tickLen);
    pts.push(x, y, hd, x, y, hd + tickLen);
  }

  const ticksZ = 12;
  for (let i = 0; i <= ticksZ; i++) {
    const z = -hd + (2 * hd * i) / ticksZ;
    const tickLen = i % 3 === 0 ? 0.055 : 0.026;
    pts.push(-hw, y, z, -hw - tickLen, y, z);
    pts.push(hw, y, z, hw + tickLen, y, z);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
  return geo;
}

const SURFACE_VERTEX_SHADER = /* glsl */ `
  uniform sampler2D uDepthMap;
  uniform vec2 uPlaneSize;
  uniform float uReliefScale;
  uniform float uVerticalUnit;
  uniform vec2 uTexelSize;

  varying vec2 vUv;
  varying float vElevation;
  varying vec3 vWorldPos;

  float fetchSmoothedHeight(vec2 uvCoord) {
    float c = texture2D(uDepthMap, uvCoord).r;
    float l = texture2D(uDepthMap, uvCoord - vec2(uTexelSize.x, 0.0)).r;
    float r = texture2D(uDepthMap, uvCoord + vec2(uTexelSize.x, 0.0)).r;
    float d = texture2D(uDepthMap, uvCoord - vec2(0.0, uTexelSize.y)).r;
    float u = texture2D(uDepthMap, uvCoord + vec2(0.0, uTexelSize.y)).r;
    return c * 0.52 + (l + r + d + u) * 0.12;
  }

  void main() {
    vUv = uv;
    float h = fetchSmoothedHeight(uv);
    vElevation = h;

    vec3 displaced = vec3(
      position.x * uPlaneSize.x,
      h * uReliefScale * uVerticalUnit,
      position.z * uPlaneSize.y
    );

    vec4 worldPosition = modelMatrix * vec4(displaced, 1.0);
    vWorldPos = worldPosition.xyz;
    gl_Position = projectionMatrix * viewMatrix * worldPosition;
  }
`;

const SURFACE_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  uniform sampler2D uPhotoMap;
  uniform sampler2D uDepthMap;
  uniform vec2 uPlaneSize;
  uniform vec2 uTexelSize;
  uniform float uReliefScale;
  uniform float uVerticalUnit;
  uniform float uContourDensity;
  uniform vec3 uSunDir;
  uniform vec4 uModeWeights; // x: lit-relief, y: hypsometric, z: topo-isolines, w: point-matrix
  uniform float uScanProgress;
  uniform float uScanIntensity;
  uniform float uTime;

  varying vec2 vUv;
  varying float vElevation;
  varying vec3 vWorldPos;

  // Analytical Google Turbo Scientific Elevation Colormap
  vec3 turboColormap(float x) {
    float t = clamp(x, 0.0, 1.0);
    const vec4 kRedVec4 = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
    const vec4 kGreenVec4 = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
    const vec4 kBlueVec4 = vec4(0.10667330, 11.60249308, -60.58204836, 110.36276771);
    const vec2 kRedVec2 = vec2(-152.94239396, 59.28637943);
    const vec2 kGreenVec2 = vec2(4.27729857, 2.82956604);
    const vec2 kBlueVec2 = vec2(-89.90310912, 27.34824973);

    vec4 v4 = vec4(1.0, t, t * t, t * t * t);
    vec2 v2 = v4.zw * v4.z;
    return clamp(
      vec3(
        dot(v4, kRedVec4) + dot(v2, kRedVec2),
        dot(v4, kGreenVec4) + dot(v2, kGreenVec2),
        dot(v4, kBlueVec4) + dot(v2, kBlueVec2)
      ),
      0.0,
      1.0
    );
  }

  // Central-difference analytical normal perturbation from uDepthMap gradients
  vec3 computeAnalyticalNormal(vec2 uvCoord, float reliefAmp) {
    vec2 stepUv = max(uTexelSize * 1.35, vec2(1.0 / 1024.0));
    float hL = texture2D(uDepthMap, clamp(uvCoord - vec2(stepUv.x, 0.0), 0.0, 1.0)).r;
    float hR = texture2D(uDepthMap, clamp(uvCoord + vec2(stepUv.x, 0.0), 0.0, 1.0)).r;
    float hD = texture2D(uDepthMap, clamp(uvCoord - vec2(0.0, stepUv.y), 0.0, 1.0)).r;
    float hU = texture2D(uDepthMap, clamp(uvCoord + vec2(0.0, stepUv.y), 0.0, 1.0)).r;

    float dhdu = ((hR - hL) * reliefAmp) / max(2.0 * stepUv.x * uPlaneSize.x, 1e-4);
    float dhdv = ((hU - hD) * reliefAmp) / max(2.0 * stepUv.y * uPlaneSize.y, 1e-4);

    // World +X aligns with +u; World +Z aligns with -v
    return normalize(vec3(-dhdu, 1.0, dhdv));
  }

  // Multi-scale discrete Laplacian cavity ambient occlusion
  float computeCavityAO(vec2 uvCoord, float hCenter, float reliefFactor) {
    vec2 s1 = uTexelSize * 1.8;
    vec2 s2 = uTexelSize * 4.5;

    float avg1 = 0.25 * (
      texture2D(uDepthMap, clamp(uvCoord + vec2(s1.x, 0.0), 0.0, 1.0)).r +
      texture2D(uDepthMap, clamp(uvCoord - vec2(s1.x, 0.0), 0.0, 1.0)).r +
      texture2D(uDepthMap, clamp(uvCoord + vec2(0.0, s1.y), 0.0, 1.0)).r +
      texture2D(uDepthMap, clamp(uvCoord - vec2(0.0, s1.y), 0.0, 1.0)).r
    );

    float avg2 = 0.25 * (
      texture2D(uDepthMap, clamp(uvCoord + vec2(s2.x, 0.0), 0.0, 1.0)).r +
      texture2D(uDepthMap, clamp(uvCoord - vec2(s2.x, 0.0), 0.0, 1.0)).r +
      texture2D(uDepthMap, clamp(uvCoord + vec2(0.0, s2.y), 0.0, 1.0)).r +
      texture2D(uDepthMap, clamp(uvCoord - vec2(0.0, s2.y), 0.0, 1.0)).r
    );

    float concavity = ((avg1 - hCenter) * 14.0 + (avg2 - hCenter) * 7.5) * reliefFactor;
    return clamp(1.0 - concavity, 0.34, 1.08);
  }

  // 18-step heightfield ray-marched raking self-shadows
  float computeHeightfieldShadow(vec2 uvCoord, float hStart, vec3 sunDir, float reliefAmp) {
    if (reliefAmp < 0.004) {
      return 1.0;
    }

    vec2 horizWorld = vec2(sunDir.x, sunDir.z);
    float horizLen = max(length(horizWorld), 1e-4);
    vec2 worldStepDir = horizWorld / horizLen;
    vec2 uvStepDir = vec2(worldStepDir.x / uPlaneSize.x, -worldStepDir.y / uPlaneSize.y);
    float tanSunElevation = sunDir.y / horizLen;

    float maxHorizonDiff = 0.0;
    const int STEPS = 18;
    for (int i = 1; i <= STEPS; i++) {
      float fi = float(i) / float(STEPS);
      // Progressive quadratic step spacing covers both razor micro-ridges and wide canyon shadows
      float worldDist = (0.007 + fi * fi * 0.68);
      vec2 sampleUv = uvCoord + uvStepDir * worldDist;
      if (sampleUv.x < 0.0 || sampleUv.x > 1.0 || sampleUv.y < 0.0 || sampleUv.y > 1.0) {
        break;
      }
      float terrainH = texture2D(uDepthMap, sampleUv).r * reliefAmp;
      float rayH = hStart * reliefAmp + worldDist * tanSunElevation;
      float over = (terrainH - rayH) / max(0.015 + worldDist * 0.14, 1e-3);
      maxHorizonDiff = max(maxHorizonDiff, over);
    }

    return 1.0 - smoothstep(0.02, 0.62, maxHorizonDiff);
  }

  void main() {
    float hCenter = texture2D(uDepthMap, vUv).r;
    vec3 photoColor = texture2D(uPhotoMap, vUv).rgb;
    float photoLuma = dot(photoColor, vec3(0.2126, 0.7152, 0.0722));

    float reliefAmp = uReliefScale * uVerticalUnit;
    float reliefPresence = clamp(uReliefScale / 0.25, 0.0, 1.0);

    vec3 N = computeAnalyticalNormal(vUv, reliefAmp);
    vec3 L = normalize(uSunDir);
    vec3 V = normalize(cameraPosition - vWorldPos);
    vec3 H = normalize(L + V);

    float NdotL = max(dot(N, L), 0.0);
    float shadow = computeHeightfieldShadow(vUv, hCenter, L, reliefAmp);
    float ao = computeCavityAO(vUv, hCenter, clamp(uReliefScale * 2.2, 0.0, 1.4));

    // Low raking sun shifts solar warmth subtly toward golden amber
    float lowSunFactor = 1.0 - clamp((L.y - 0.12) / 0.55, 0.0, 1.0);
    vec3 sunTint = mix(vec3(1.0, 0.98, 0.95), vec3(1.06, 0.86, 0.62), lowSunFactor * 0.65);
    vec3 skyAmbient = vec3(0.19, 0.23, 0.30) * (0.55 + 0.45 * N.y);

    // --- MODE 01: LIT RELIEF ---
    vec3 photoLinear = pow(max(photoColor, vec3(0.0)), vec3(2.2));
    vec3 directLight = sunTint * (NdotL * shadow * 1.42);
    float microSpec = pow(max(dot(N, H), 0.0), 36.0) * shadow * 0.12 * reliefPresence;
    vec3 shadedLinear = photoLinear * (skyAmbient * ao * 1.25 + directLight) + sunTint * microSpec;
    vec3 shadedSrgb = pow(max(shadedLinear, vec3(0.0)), vec3(1.0 / 2.2));
    vec3 litReliefColor = mix(photoColor, shadedSrgb, clamp(uReliefScale * 3.4, 0.0, 1.0));

    // --- MODE 02: HYPSOMETRIC (Scientific Turbo Colormap + Analytical Hillshade) ---
    vec3 turboBase = turboColormap(hCenter);
    float hillshade = clamp((0.28 * ao) + (0.82 * NdotL * mix(0.35, 1.0, shadow)), 0.14, 1.22);
    float bandTick = 1.0 - smoothstep(0.0, 1.35, abs(fract(hCenter * 10.0 - 0.5) - 0.5) / max(fwidth(hCenter * 10.0), 1e-4));
    vec3 hypsometricColor = turboBase * hillshade + vec3(0.05, 0.07, 0.09) * bandTick * 0.35;

    // --- MODE 03: TOPO ISOLINES (Anti-Aliased fwidth() Screen-Space Contours) ---
    float scaledElev = vElevation * uContourDensity;
    float derivMinor = max(fwidth(scaledElev), 1e-4);
    float distMinor = abs(fract(scaledElev - 0.5) - 0.5) / derivMinor;
    float minorIsoline = 1.0 - smoothstep(0.42, 1.45, distMinor);

    // Every 5th contour is a major Solar Amber index isoline
    float majorScaled = scaledElev * 0.2;
    float derivMajor = max(fwidth(majorScaled), 1e-4);
    float distMajor = abs(fract(majorScaled - 0.5) - 0.5) / derivMajor;
    float majorIsoline = 1.0 - smoothstep(0.50, 1.65, distMajor);
    float majorHalo = 1.0 - smoothstep(0.8, 3.6, distMajor);

    vec3 obsidianRelief = mix(vec3(0.027, 0.031, 0.039), vec3(0.085, 0.105, 0.145), clamp(NdotL * shadow * 0.75 + 0.25 * ao, 0.0, 1.0));
    obsidianRelief += vec3(photoLuma) * 0.065;

    vec3 cyanMinor = vec3(0.220, 0.741, 0.973); // #38BDF8
    vec3 amberMajor = vec3(0.961, 0.620, 0.043); // #F59E0B

    vec3 topoIsolinesColor = obsidianRelief;
    topoIsolinesColor = mix(topoIsolinesColor, cyanMinor * 0.92, minorIsoline * 0.85);
    topoIsolinesColor += amberMajor * majorHalo * 0.22;
    topoIsolinesColor = mix(topoIsolinesColor, amberMajor, majorIsoline);

    // --- MODE 04: POINT MATRIX SUBSTRATUM (Occluding Obsidian Datum Bed) ---
    float gridU = 1.0 - smoothstep(0.0, 1.3, abs(fract(vUv.x * 20.0 - 0.5) - 0.5) / max(fwidth(vUv.x * 20.0), 1e-4));
    float gridV = 1.0 - smoothstep(0.0, 1.3, abs(fract(vUv.y * 15.0 - 0.5) - 0.5) / max(fwidth(vUv.y * 15.0), 1e-4));
    float datumGrid = max(gridU, gridV) * 0.12;
    vec3 pointSubstratum = vec3(0.027, 0.032, 0.043) + cyanMinor * datumGrid + vec3(0.02, 0.03, 0.045) * (NdotL * ao);

    // Smooth 4-mode weight composition
    float wSum = max(uModeWeights.x + uModeWeights.y + uModeWeights.z + uModeWeights.w, 1e-4);
    vec4 w = uModeWeights / wSum;

    vec3 finalColor =
      litReliefColor * w.x +
      hypsometricColor * w.y +
      topoIsolinesColor * w.z +
      pointSubstratum * w.w;

    // --- OPTICAL CYAN LASER SCANLINE OVERLAY ---
    if (uScanIntensity > 0.001) {
      float distToBeam = vUv.x - uScanProgress;
      float beamCore = exp(-abs(distToBeam) * 155.0);
      float beamGlow = exp(-abs(distToBeam) * 28.0) * 0.48;

      // Trailing interferometric metrology wake behind the sweeping laser
      float wakeMask = smoothstep(-0.24, 0.0, distToBeam) * (1.0 - smoothstep(0.0, 0.012, distToBeam));
      float laserLattice =
        (0.5 + 0.5 * sin(vUv.x * 210.0)) *
        (0.5 + 0.5 * sin(vUv.y * 160.0 + uTime * 4.0));

      vec3 laserAccent =
        vec3(0.75, 0.94, 1.0) * beamCore * 1.15 +
        cyanMinor * beamGlow +
        cyanMinor * wakeMask * (0.16 + 0.28 * laserLattice);

      finalColor += laserAccent * uScanIntensity;
    }

    gl_FragColor = vec4(clamp(finalColor, 0.0, 1.0), 1.0);
  }
`;

const POINTS_VERTEX_SHADER = /* glsl */ `
  uniform sampler2D uDepthMap;
  uniform vec2 uPlaneSize;
  uniform float uReliefScale;
  uniform float uVerticalUnit;
  uniform float uPixelRatio;
  uniform float uPointWeight;

  attribute float aGridAccent;

  varying vec2 vUv;
  varying float vElevation;
  varying float vGridAccent;

  void main() {
    vUv = uv;
    vGridAccent = aGridAccent;
    float h = texture2D(uDepthMap, uv).r;
    vElevation = h;

    vec3 displaced = vec3(
      position.x * uPlaneSize.x,
      h * uReliefScale * uVerticalUnit + 0.004,
      position.z * uPlaneSize.y
    );

    vec4 mvPosition = modelViewMatrix * vec4(displaced, 1.0);
    float dist = max(-mvPosition.z, 0.45);
    float accentBoost = 1.0 + 0.42 * step(0.8, aGridAccent);
    gl_PointSize = clamp(
      uPixelRatio * (3.6 / dist) * (0.45 + 0.55 * uPointWeight) * accentBoost,
      1.35,
      11.5
    );
    gl_Position = projectionMatrix * mvPosition;
  }
`;

const POINTS_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  uniform sampler2D uPhotoMap;
  uniform float uPointWeight;
  uniform float uScanProgress;
  uniform float uScanIntensity;

  varying vec2 vUv;
  varying float vElevation;
  varying float vGridAccent;

  void main() {
    vec2 centered = gl_PointCoord - vec2(0.5);
    float r = length(centered);
    if (r > 0.5) {
      discard;
    }

    float discAlpha = (1.0 - smoothstep(0.28, 0.5, r)) * uPointWeight;
    if (discAlpha < 0.01) {
      discard;
    }

    vec3 photoColor = texture2D(uPhotoMap, vUv).rgb;
    float photoLuma = dot(photoColor, vec3(0.2126, 0.7152, 0.0722));

    vec3 lowCyan = vec3(0.08, 0.36, 0.58);
    vec3 highCyan = vec3(0.220, 0.741, 0.973); // #38BDF8
    vec3 peakAmber = vec3(0.961, 0.620, 0.043); // #F59E0B

    vec3 elevRamp = mix(lowCyan, highCyan, smoothstep(0.05, 0.68, vElevation));
    elevRamp = mix(elevRamp, peakAmber, smoothstep(0.72, 0.98, vElevation));

    vec3 spriteColor = mix(elevRamp, photoColor * 1.15, 0.36) * (0.65 + 0.55 * photoLuma);

    // Highlight every 11th optical calibration lattice point
    if (vGridAccent > 0.8) {
      spriteColor = mix(spriteColor, vec3(0.92, 0.97, 1.0), 0.55);
    } else if (vGridAccent > 0.3) {
      spriteColor = mix(spriteColor, highCyan, 0.25);
    }

    // Core specular hot-spot inside each LiDAR return sprite
    spriteColor += vec3(0.22) * (1.0 - smoothstep(0.0, 0.22, r));

    if (uScanIntensity > 0.001) {
      float beam = exp(-abs(vUv.x - uScanProgress) * 90.0);
      spriteColor += highCyan * beam * uScanIntensity;
    }

    gl_FragColor = vec4(clamp(spriteColor, 0.0, 1.0), discAlpha);
  }
`;

export const Viewport3D = forwardRef<Viewport3DHandle, Viewport3DProps>(
  (
    {
      specimen,
      depthResult,
      isInferring,
      renderMode,
      reliefScale,
      contourDensity = 28,
      sunVector,
      transectActive,
      pointA,
      pointB,
      onChangePointA,
      onChangePointB,
      onFpsUpdate,
    },
    ref
  ) => {
    const containerRef = useRef<HTMLDivElement | null>(null);
    const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
    const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
    const controlsRef = useRef<OrbitControls | null>(null);

    const surfaceMatRef = useRef<THREE.ShaderMaterial | null>(null);
    const pointsMatRef = useRef<THREE.ShaderMaterial | null>(null);
    const pointsMeshRef = useRef<THREE.Points | null>(null);
    const stageLinesRef = useRef<THREE.LineSegments | null>(null);

    const photoTexRef = useRef<THREE.Texture | null>(null);
    const depthTexRef = useRef<THREE.DataTexture | null>(null);
    const hasFloatLinearRef = useRef<boolean>(false);

    // Transect 3D overlay scene objects
    const transectGroupRef = useRef<THREE.Group | null>(null);
    const transectLineGeoRef = useRef<THREE.BufferGeometry | null>(null);
    const transectDropsGeoRef = useRef<THREE.BufferGeometry | null>(null);
    const pinAGroupRef = useRef<THREE.Group | null>(null);
    const pinBGroupRef = useRef<THREE.Group | null>(null);

    // Live mutable simulation state read inside 60fps rAF loop
    const latestPropsRef = useRef({
      specimen,
      depthResult,
      isInferring,
      renderMode,
      reliefScale,
      contourDensity,
      sunVector,
      transectActive,
      pointA,
      pointB,
      onChangePointA,
      onChangePointB,
      onFpsUpdate,
    });
    latestPropsRef.current = {
      specimen,
      depthResult,
      isInferring,
      renderMode,
      reliefScale,
      contourDensity,
      sunVector,
      transectActive,
      pointA,
      pointB,
      onChangePointA,
      onChangePointB,
      onFpsUpdate,
    };

    const animStateRef = useRef({
      currentRelief: 0,
      reliefVelocity: 0,
      modeWeights: [1, 0, 0, 0] as [number, number, number, number],
      manualScanActive: false,
      manualScanElapsed: 0,
      manualScanDuration: 1.4,
      inferScanPhase: 0,
      scanIntensity: 0,
      externalPose: null as ViewportCameraPose | null,
      externalPoseJustSet: false,
      lastSpecimenIdWithDepth: '' as string,
    });

    const [draggingPin, setDraggingPin] = useState<'A' | 'B' | null>(null);
    const [hoveredPin, setHoveredPin] = useState<'A' | 'B' | null>(null);
    const draggingPinRef = useRef<'A' | 'B' | null>(null);

    const resetCamera = useCallback(() => {
      const camera = cameraRef.current;
      const controls = controlsRef.current;
      if (!camera || !controls) return;

      animStateRef.current.externalPose = null;
      const spherical = new THREE.Spherical(
        DEFAULT_CAMERA_POSE.distance,
        DEFAULT_CAMERA_POSE.polarRad,
        DEFAULT_CAMERA_POSE.azimuthRad
      );
      const offset = new THREE.Vector3().setFromSpherical(spherical);
      controls.target.set(
        DEFAULT_CAMERA_POSE.targetX,
        DEFAULT_CAMERA_POSE.targetY,
        DEFAULT_CAMERA_POSE.targetZ
      );
      camera.position.copy(controls.target).add(offset);
      camera.lookAt(controls.target);
      controls.enabled = draggingPinRef.current === null;
      controls.update();
    }, []);

    const triggerScanMorph = useCallback(() => {
      const st = animStateRef.current;
      st.manualScanActive = true;
      st.manualScanElapsed = 0;
      st.manualScanDuration = 1.4;
      st.currentRelief = 0;
      st.reliefVelocity = 0;
      st.scanIntensity = 1;
    }, []);

    const setCameraPose = useCallback((pose: ViewportCameraPose | null) => {
      const st = animStateRef.current;
      const controls = controlsRef.current;
      if (pose === null) {
        st.externalPose = null;
        if (controls && draggingPinRef.current === null) {
          controls.enabled = true;
          controls.update();
        }
        return;
      }

      const wasNull = st.externalPose === null;
      st.externalPose = { ...pose };
      if (wasNull) {
        st.externalPoseJustSet = true;
      }
      if (controls) {
        controls.enabled = false;
      }
    }, []);

    useImperativeHandle(
      ref,
      () => ({
        getCanvas: () => rendererRef.current?.domElement ?? null,
        setCameraPose,
        triggerScanMorph,
        resetCamera,
      }),
      [setCameraPose, triggerScanMorph, resetCamera]
    );

    // Update 3D Transect Polyline, Drop Ticks, and Pins A & B
    const syncTransectGeometry = useCallback((effectiveRelief: number) => {
      const group = transectGroupRef.current;
      const lineGeo = transectLineGeoRef.current;
      const dropsGeo = transectDropsGeoRef.current;
      const pinA = pinAGroupRef.current;
      const pinB = pinBGroupRef.current;

      const {
        transectActive: active,
        pointA: ptA,
        pointB: ptB,
        specimen: spec,
        depthResult: depth,
      } = latestPropsRef.current;

      if (!group || !lineGeo || !dropsGeo || !pinA || !pinB) return;

      group.visible = active;
      if (!active) return;

      const { worldW, worldD } = computePlaneWorldSize(spec.aspectRatio);
      const validDepth = depth && depth.specimenId === spec.id ? depth : null;

      const linePositions = lineGeo.getAttribute('position') as THREE.BufferAttribute;
      const dropPositions = dropsGeo.getAttribute('position') as THREE.BufferAttribute;

      let dropCursor = 0;
      for (let i = 0; i <= TRANSECT_SEGMENTS; i++) {
        const t = i / TRANSECT_SEGMENTS;
        const nx = clamp(ptA.x + (ptB.x - ptA.x) * t, 0, 1);
        const ny = clamp(ptA.y + (ptB.y - ptA.y) * t, 0, 1);

        const h = sampleDepthCpu(validDepth, nx, ny);
        const wx = (nx - 0.5) * worldW;
        const wz = (ny - 0.5) * worldD;
        const wy = h * effectiveRelief * VERTICAL_UNIT + 0.014;

        linePositions.setXYZ(i, wx, wy, wz);

        if (i % 6 === 0 && dropCursor * 2 + 1 < dropPositions.count) {
          dropPositions.setXYZ(dropCursor * 2, wx, wy, wz);
          dropPositions.setXYZ(dropCursor * 2 + 1, wx, 0, wz);
          dropCursor++;
        }
      }

      linePositions.needsUpdate = true;
      dropPositions.needsUpdate = true;
      lineGeo.computeBoundingSphere();

      const hA = sampleDepthCpu(validDepth, ptA.x, ptA.y);
      pinA.position.set(
        (ptA.x - 0.5) * worldW,
        hA * effectiveRelief * VERTICAL_UNIT,
        (ptA.y - 0.5) * worldD
      );

      const hB = sampleDepthCpu(validDepth, ptB.x, ptB.y);
      pinB.position.set(
        (ptB.x - 0.5) * worldW,
        hB * effectiveRelief * VERTICAL_UNIT,
        (ptB.y - 0.5) * worldD
      );
    }, []);

    // Initialize WebGLRenderer, Scene, Shaders, Points Matrix, Transect Rig, and 60fps Loop
    useEffect(() => {
      const container = containerRef.current;
      if (!container) return;

      // CRITICAL: preserveDrawingBuffer: true guarantees zero blank frames for 1080p60 PromoVideoDirector
      const renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: false,
        preserveDrawingBuffer: true,
        powerPreference: 'high-performance',
      });
      renderer.setClearColor(0x07080a, 1);
      const initialDpr = Math.min(window.devicePixelRatio || 1, 2);
      renderer.setPixelRatio(initialDpr);

      const initW = Math.max(container.clientWidth, 320);
      const initH = Math.max(container.clientHeight, 240);
      renderer.setSize(initW, initH, false);
      renderer.domElement.className = 'block w-full h-full outline-none';
      container.appendChild(renderer.domElement);
      rendererRef.current = renderer;

      hasFloatLinearRef.current =
        renderer.capabilities.isWebGL2 &&
        Boolean(renderer.extensions.get('OES_texture_float_linear'));

      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x07080a);

      const camera = new THREE.PerspectiveCamera(42, initW / initH, 0.04, 35);
      cameraRef.current = camera;

      const controls = new OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true;
      controls.dampingFactor = 0.075;
      controls.rotateSpeed = 0.72;
      controls.zoomSpeed = 0.85;
      controls.panSpeed = 0.65;
      controls.minDistance = 0.72;
      controls.maxDistance = 5.2;
      controls.minPolarAngle = 0.08;
      controls.maxPolarAngle = Math.PI * 0.485;
      controlsRef.current = controls;

      // Position initial hero camera
      const initSpherical = new THREE.Spherical(
        DEFAULT_CAMERA_POSE.distance,
        DEFAULT_CAMERA_POSE.polarRad,
        DEFAULT_CAMERA_POSE.azimuthRad
      );
      controls.target.set(
        DEFAULT_CAMERA_POSE.targetX,
        DEFAULT_CAMERA_POSE.targetY,
        DEFAULT_CAMERA_POSE.targetZ
      );
      camera.position.copy(controls.target).add(new THREE.Vector3().setFromSpherical(initSpherical));
      camera.lookAt(controls.target);
      controls.update();

      // Default 2x2 Obsidian Fallback Photo & Flat Depth Textures
      const fallbackPhotoData = new Uint8Array([
        18, 22, 31, 255, 24, 29, 40, 255, 24, 29, 40, 255, 18, 22, 31, 255,
      ]);
      const fallbackPhotoTex = new THREE.DataTexture(
        fallbackPhotoData,
        2,
        2,
        THREE.RGBAFormat,
        THREE.UnsignedByteType
      );
      fallbackPhotoTex.needsUpdate = true;
      photoTexRef.current = fallbackPhotoTex;

      const fallbackDepthData = new Uint8Array([0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255]);
      const fallbackDepthTex = new THREE.DataTexture(
        fallbackDepthData,
        2,
        2,
        THREE.RGBAFormat,
        THREE.UnsignedByteType
      );
      fallbackDepthTex.needsUpdate = true;
      depthTexRef.current = fallbackDepthTex;

      const initSizes = computePlaneWorldSize(latestPropsRef.current.specimen.aspectRatio);
      const initSunDir = sunVectorToDirection(latestPropsRef.current.sunVector);

      // 1. High-Density 256x192 Displaced Terrain Surface Mesh
      const surfaceGeo = new THREE.PlaneGeometry(1, 1, 256, 192);
      surfaceGeo.rotateX(-Math.PI / 2);

      const surfaceMat = new THREE.ShaderMaterial({
        vertexShader: SURFACE_VERTEX_SHADER,
        fragmentShader: SURFACE_FRAGMENT_SHADER,
        uniforms: {
          uPhotoMap: { value: fallbackPhotoTex },
          uDepthMap: { value: fallbackDepthTex },
          uPlaneSize: { value: new THREE.Vector2(initSizes.worldW, initSizes.worldD) },
          uTexelSize: { value: new THREE.Vector2(1 / 256, 1 / 192) },
          uReliefScale: { value: 0.0 },
          uVerticalUnit: { value: VERTICAL_UNIT },
          uContourDensity: { value: latestPropsRef.current.contourDensity ?? 28 },
          uSunDir: { value: initSunDir },
          uModeWeights: { value: new THREE.Vector4(1, 0, 0, 0) },
          uScanProgress: { value: 0.0 },
          uScanIntensity: { value: 0.0 },
          uTime: { value: 0.0 },
        },
      });
      surfaceMatRef.current = surfaceMat;

      const terrainMesh = new THREE.Mesh(surfaceGeo, surfaceMat);
      terrainMesh.frustumCulled = false;
      scene.add(terrainMesh);

      // 2. Synchronized 220x165 THREE.Points LiDAR Point Matrix (36,300 points)
      const cols = 220;
      const rows = 165;
      const ptCount = cols * rows;
      const ptPositions = new Float32Array(ptCount * 3);
      const ptUvs = new Float32Array(ptCount * 2);
      const ptAccents = new Float32Array(ptCount);

      let ptr = 0;
      for (let iy = 0; iy < rows; iy++) {
        const ny = iy / (rows - 1);
        const v = 1 - ny;
        const pz = ny - 0.5;
        for (let ix = 0; ix < cols; ix++) {
          const nx = ix / (cols - 1);
          const u = nx;
          const px = nx - 0.5;

          ptPositions[ptr * 3] = px;
          ptPositions[ptr * 3 + 1] = 0;
          ptPositions[ptr * 3 + 2] = pz;

          ptUvs[ptr * 2] = u;
          ptUvs[ptr * 2 + 1] = v;

          const majorCol = ix % 11 === 0;
          const majorRow = iy % 11 === 0;
          ptAccents[ptr] = majorCol && majorRow ? 1.0 : majorCol || majorRow ? 0.45 : 0.0;
          ptr++;
        }
      }

      const pointsGeo = new THREE.BufferGeometry();
      pointsGeo.setAttribute('position', new THREE.BufferAttribute(ptPositions, 3));
      pointsGeo.setAttribute('uv', new THREE.BufferAttribute(ptUvs, 2));
      pointsGeo.setAttribute('aGridAccent', new THREE.BufferAttribute(ptAccents, 1));

      const pointsMat = new THREE.ShaderMaterial({
        vertexShader: POINTS_VERTEX_SHADER,
        fragmentShader: POINTS_FRAGMENT_SHADER,
        transparent: true,
        depthWrite: false,
        blending: THREE.NormalBlending,
        uniforms: {
          uPhotoMap: { value: fallbackPhotoTex },
          uDepthMap: { value: fallbackDepthTex },
          uPlaneSize: { value: new THREE.Vector2(initSizes.worldW, initSizes.worldD) },
          uReliefScale: { value: 0.0 },
          uVerticalUnit: { value: VERTICAL_UNIT },
          uPixelRatio: { value: initialDpr },
          uPointWeight: { value: 0.0 },
          uScanProgress: { value: 0.0 },
          uScanIntensity: { value: 0.0 },
        },
      });
      pointsMatRef.current = pointsMat;

      const pointsMesh = new THREE.Points(pointsGeo, pointsMat);
      pointsMesh.frustumCulled = false;
      pointsMesh.visible = false;
      scene.add(pointsMesh);
      pointsMeshRef.current = pointsMesh;

      // 3. Machined Base Datum Calibration Stage Grid
      const stageGeo = buildCalibrationStageGeometry(initSizes.worldW, initSizes.worldD);
      const stageMat = new THREE.LineBasicMaterial({
        color: 0x3b4459,
        transparent: true,
        opacity: 0.45,
      });
      const stageLines = new THREE.LineSegments(stageGeo, stageMat);
      scene.add(stageLines);
      stageLinesRef.current = stageLines;

      // 4. Live 3D A -> B Transect Overlay Rig
      const transectGroup = new THREE.Group();
      transectGroup.visible = latestPropsRef.current.transectActive;
      scene.add(transectGroup);
      transectGroupRef.current = transectGroup;

      const transectLineGeo = new THREE.BufferGeometry();
      transectLineGeo.setAttribute(
        'position',
        new THREE.BufferAttribute(new Float32Array((TRANSECT_SEGMENTS + 1) * 3), 3)
      );
      transectLineGeoRef.current = transectLineGeo;

      const transectLineMat = new THREE.LineBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.96,
      });
      const transectLine = new THREE.Line(transectLineGeo, transectLineMat);
      transectLine.frustumCulled = false;
      transectLine.renderOrder = 10;
      transectGroup.add(transectLine);

      const dropTickCount = Math.floor(TRANSECT_SEGMENTS / 6) + 1;
      const transectDropsGeo = new THREE.BufferGeometry();
      transectDropsGeo.setAttribute(
        'position',
        new THREE.BufferAttribute(new Float32Array(dropTickCount * 2 * 3), 3)
      );
      transectDropsGeoRef.current = transectDropsGeo;

      const transectDropsMat = new THREE.LineBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.28,
      });
      const transectDrops = new THREE.LineSegments(transectDropsGeo, transectDropsMat);
      transectDrops.frustumCulled = false;
      transectGroup.add(transectDrops);

      const createMarkerPin = (letter: 'A' | 'B') => {
        const pinGroup = new THREE.Group();

        // Ground ring reticle
        const ringGeo = new THREE.RingGeometry(0.018, 0.028, 24);
        ringGeo.rotateX(-Math.PI / 2);
        const ringMat = new THREE.MeshBasicMaterial({
          color: 0x38bdf8,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: 0.88,
        });
        const ringMesh = new THREE.Mesh(ringGeo, ringMat);
        ringMesh.position.y = 0.006;
        pinGroup.add(ringMesh);

        // Vertical stem needle
        const stemGeo = new THREE.CylinderGeometry(0.0032, 0.0032, 0.14, 8);
        const stemMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
        const stemMesh = new THREE.Mesh(stemGeo, stemMat);
        stemMesh.position.y = 0.07;
        pinGroup.add(stemMesh);

        // Diamond beacon head
        const headGeo = new THREE.OctahedronGeometry(0.018, 0);
        const headMat = new THREE.MeshBasicMaterial({
          color: letter === 'A' ? 0x38bdf8 : 0xeceff4,
        });
        const headMesh = new THREE.Mesh(headGeo, headMat);
        headMesh.position.y = 0.14;
        pinGroup.add(headMesh);

        // Billboard label badge
        const badgeTex = createPinBadgeTexture(letter);
        const spriteMat = new THREE.SpriteMaterial({
          map: badgeTex,
          depthTest: false,
          transparent: true,
        });
        const sprite = new THREE.Sprite(spriteMat);
        sprite.position.y = 0.205;
        sprite.scale.set(0.095, 0.095, 1);
        sprite.renderOrder = 20;
        pinGroup.add(sprite);

        return { pinGroup, badgeTex, ringGeo, ringMat, stemGeo, stemMat, headGeo, headMat, spriteMat };
      };

      const pinARes = createMarkerPin('A');
      const pinBRes = createMarkerPin('B');
      transectGroup.add(pinARes.pinGroup);
      transectGroup.add(pinBRes.pinGroup);
      pinAGroupRef.current = pinARes.pinGroup;
      pinBGroupRef.current = pinBRes.pinGroup;

      // ResizeObserver for clean container-driven resizing without blank frames
      const resizeObserver = new ResizeObserver((entries) => {
        for (const entry of entries) {
          const w = Math.max(1, Math.floor(entry.contentRect.width));
          const h = Math.max(1, Math.floor(entry.contentRect.height));
          const dpr = Math.min(window.devicePixelRatio || 1, 2);
          renderer.setPixelRatio(dpr);
          renderer.setSize(w, h, false);
          camera.aspect = w / h;
          camera.updateProjectionMatrix();
          pointsMat.uniforms.uPixelRatio.value = dpr;
          renderer.render(scene, camera);
        }
      });
      resizeObserver.observe(container);

      // 60fps Master Render & Damped Harmonic Spring Loop
      let rafId = 0;
      let prevTime = performance.now();
      let fpsFrames = 0;
      let fpsWindowStart = prevTime;

      const sphericalHelper = new THREE.Spherical();
      const targetVecHelper = new THREE.Vector3();
      const offsetVecHelper = new THREE.Vector3();

      const tick = (now: number) => {
        rafId = window.requestAnimationFrame(tick);

        const dt = Math.min(0.05, Math.max(0.0005, (now - prevTime) / 1000));
        prevTime = now;

        const props = latestPropsRef.current;
        const st = animStateRef.current;

        // 1. Optical Laser Scan & Damped Harmonic Spring Relief Dynamics
        const hasMatchingDepth = Boolean(
          props.depthResult && props.depthResult.specimenId === props.specimen.id
        );

        let scanProgress = 0;
        let targetScanIntensity = 0;
        let springTargetRelief = hasMatchingDepth && !props.isInferring ? props.reliefScale : 0;

        if (st.manualScanActive) {
          st.manualScanElapsed += dt;
          const normT = st.manualScanElapsed / st.manualScanDuration;
          if (normT < 1.0) {
            scanProgress = normT;
            targetScanIntensity = 1.0;
            // Hold surface at 0.0 during initial sweep, releasing spring in the final 15% of sweep
            springTargetRelief = normT < 0.86 ? 0.0 : hasMatchingDepth ? props.reliefScale : 0.0;
          } else {
            st.manualScanActive = false;
            scanProgress = 1.0;
            targetScanIntensity = 0.0;
          }
        } else if (props.isInferring) {
          st.inferScanPhase = (st.inferScanPhase + dt * 0.82) % 1.0;
          scanProgress = st.inferScanPhase;
          targetScanIntensity = 1.0;
          springTargetRelief = 0.0;
        }

        st.scanIntensity += (targetScanIntensity - st.scanIntensity) * (1 - Math.exp(-dt * 14));

        // Damped harmonic spring (omega_n ~ 12.2 rad/s, zeta ~ 0.72)
        const stiffness = 148;
        const damping = 17.6;
        const springForce = (springTargetRelief - st.currentRelief) * stiffness;
        const dampingForce = -st.reliefVelocity * damping;
        st.reliefVelocity += (springForce + dampingForce) * dt;
        st.currentRelief += st.reliefVelocity * dt;
        if (Math.abs(st.currentRelief) < 1e-4 && Math.abs(springTargetRelief) < 1e-4) {
          st.currentRelief = 0;
        }
        const effectiveRelief = Math.max(0, st.currentRelief);

        // 2. Smooth 4-Mode Shader Weight Interpolation
        const targetWeights: [number, number, number, number] = [
          props.renderMode === 'lit-relief' ? 1 : 0,
          props.renderMode === 'hypsometric' ? 1 : 0,
          props.renderMode === 'topo-isolines' ? 1 : 0,
          props.renderMode === 'point-matrix' ? 1 : 0,
        ];
        const modeAlpha = 1 - Math.exp(-dt * 11.5);
        for (let i = 0; i < 4; i++) {
          st.modeWeights[i] += (targetWeights[i] - st.modeWeights[i]) * modeAlpha;
        }

        // 3. Update Shader Uniforms
        const sunDir = sunVectorToDirection(props.sunVector);
        surfaceMat.uniforms.uReliefScale.value = effectiveRelief;
        surfaceMat.uniforms.uContourDensity.value = props.contourDensity ?? 28;
        surfaceMat.uniforms.uSunDir.value.copy(sunDir);
        surfaceMat.uniforms.uModeWeights.value.set(
          st.modeWeights[0],
          st.modeWeights[1],
          st.modeWeights[2],
          st.modeWeights[3]
        );
        surfaceMat.uniforms.uScanProgress.value = scanProgress;
        surfaceMat.uniforms.uScanIntensity.value = st.scanIntensity;
        surfaceMat.uniforms.uTime.value = now * 0.001;

        const pointWeight = clamp(st.modeWeights[3], 0, 1);
        pointsMesh.visible = pointWeight > 0.005;
        if (pointsMesh.visible) {
          pointsMat.uniforms.uReliefScale.value = effectiveRelief;
          pointsMat.uniforms.uPointWeight.value = pointWeight;
          pointsMat.uniforms.uScanProgress.value = scanProgress;
          pointsMat.uniforms.uScanIntensity.value = st.scanIntensity;
        }

        // 4. Sync 3D A -> B Transect Overlay
        syncTransectGeometry(effectiveRelief);

        // 5. Camera Control: Cinema Director Pose Override vs Interactive OrbitControls
        if (st.externalPose) {
          const pose = st.externalPose;
          targetVecHelper.set(
            pose.targetX ?? 0,
            pose.targetY ?? 0.08,
            pose.targetZ ?? 0
          );
          sphericalHelper.set(
            clamp(pose.distance, 1.0, 8.0),
            clamp(pose.polarRad, 0.08, Math.PI * 0.485),
            pose.azimuthRad
          );
          offsetVecHelper.setFromSpherical(sphericalHelper);
          const desiredCamPos = offsetVecHelper.add(targetVecHelper);

          if (st.externalPoseJustSet) {
            camera.position.copy(desiredCamPos);
            controls.target.copy(targetVecHelper);
            st.externalPoseJustSet = false;
          } else {
            const camLerp = 1 - Math.exp(-dt * 22);
            camera.position.lerp(desiredCamPos, camLerp);
            controls.target.lerp(targetVecHelper, camLerp);
          }
          camera.lookAt(controls.target);
        } else {
          controls.update();
        }

        renderer.render(scene, camera);

        // 6. Rolling FPS Telemetry Callback
        fpsFrames++;
        const elapsedFpsMs = now - fpsWindowStart;
        if (elapsedFpsMs >= 450) {
          const currentFps = Math.min(120, Math.round((fpsFrames * 1000) / elapsedFpsMs));
          fpsFrames = 0;
          fpsWindowStart = now;
          props.onFpsUpdate?.(currentFps);
        }
      };

      rafId = window.requestAnimationFrame(tick);

      return () => {
        window.cancelAnimationFrame(rafId);
        resizeObserver.disconnect();
        controls.dispose();

        surfaceGeo.dispose();
        surfaceMat.dispose();
        pointsGeo.dispose();
        pointsMat.dispose();
        stageLines.geometry.dispose();
        stageMat.dispose();

        transectLineGeo.dispose();
        transectLineMat.dispose();
        transectDropsGeo.dispose();
        transectDropsMat.dispose();

        for (const pinRes of [pinARes, pinBRes]) {
          pinRes.badgeTex.dispose();
          pinRes.ringGeo.dispose();
          pinRes.ringMat.dispose();
          pinRes.stemGeo.dispose();
          pinRes.stemMat.dispose();
          pinRes.headGeo.dispose();
          pinRes.headMat.dispose();
          pinRes.spriteMat.dispose();
        }

        if (photoTexRef.current) photoTexRef.current.dispose();
        if (depthTexRef.current) depthTexRef.current.dispose();

        renderer.dispose();
        if (renderer.domElement.parentNode === container) {
          container.removeChild(renderer.domElement);
        }
        rendererRef.current = null;
      };
    }, [syncTransectGeometry]);

    // Update Plane & Stage Aspect Scaling + Load Local Zero-CORS Specimen Photo Texture
    useEffect(() => {
      const { worldW, worldD } = computePlaneWorldSize(specimen.aspectRatio);

      if (surfaceMatRef.current) {
        surfaceMatRef.current.uniforms.uPlaneSize.value.set(worldW, worldD);
      }
      if (pointsMatRef.current) {
        pointsMatRef.current.uniforms.uPlaneSize.value.set(worldW, worldD);
      }
      if (stageLinesRef.current) {
        stageLinesRef.current.geometry.dispose();
        stageLinesRef.current.geometry = buildCalibrationStageGeometry(worldW, worldD);
      }

      let cancelled = false;
      const img = new Image();
      img.decoding = 'async';
      img.onload = () => {
        if (cancelled || !rendererRef.current) return;
        const tex = new THREE.Texture(img);
        tex.flipY = true;
        tex.wrapS = THREE.ClampToEdgeWrapping;
        tex.wrapT = THREE.ClampToEdgeWrapping;
        tex.minFilter = THREE.LinearMipmapLinearFilter;
        tex.magFilter = THREE.LinearFilter;
        tex.anisotropy = Math.min(8, rendererRef.current.capabilities.getMaxAnisotropy());
        tex.needsUpdate = true;

        const prevTex = photoTexRef.current;
        photoTexRef.current = tex;

        if (surfaceMatRef.current) {
          surfaceMatRef.current.uniforms.uPhotoMap.value = tex;
        }
        if (pointsMatRef.current) {
          pointsMatRef.current.uniforms.uPhotoMap.value = tex;
        }
        if (prevTex) {
          prevTex.dispose();
        }
      };
      img.src = specimen.imageUrl;

      return () => {
        cancelled = true;
      };
    }, [specimen.id, specimen.imageUrl, specimen.aspectRatio]);

    // Upload DepthTensorResult Float32Array into THREE.DataTexture (aligned with photo UV!)
    useEffect(() => {
      if (
        !depthResult ||
        depthResult.specimenId !== specimen.id ||
        !depthResult.data ||
        depthResult.width <= 0 ||
        depthResult.height <= 0
      ) {
        return;
      }

      const { width, height, data } = depthResult;
      let nextDepthTex: THREE.DataTexture;

      if (hasFloatLinearRef.current) {
        // Primary path: RedFormat + FloatType with native linear filtering
        const floatBuffer = new Float32Array(data.length);
        floatBuffer.set(data);
        nextDepthTex = new THREE.DataTexture(
          floatBuffer,
          width,
          height,
          THREE.RedFormat,
          THREE.FloatType
        );
      } else if (rendererRef.current?.capabilities.isWebGL2) {
        // WebGL2 universal linear-filterable half-float path
        const halfBuffer = new Uint16Array(data.length);
        for (let i = 0; i < data.length; i++) {
          halfBuffer[i] = THREE.DataUtils.toHalfFloat(clamp(data[i], 0, 1));
        }
        nextDepthTex = new THREE.DataTexture(
          halfBuffer,
          width,
          height,
          THREE.RedFormat,
          THREE.HalfFloatType
        );
      } else {
        // RGBAFormat + UnsignedByteType fallback
        const byteBuffer = new Uint8Array(data.length * 4);
        for (let i = 0; i < data.length; i++) {
          const b = Math.round(clamp(data[i], 0, 1) * 255);
          byteBuffer[i * 4] = b;
          byteBuffer[i * 4 + 1] = b;
          byteBuffer[i * 4 + 2] = b;
          byteBuffer[i * 4 + 3] = 255;
        }
        nextDepthTex = new THREE.DataTexture(
          byteBuffer,
          width,
          height,
          THREE.RGBAFormat,
          THREE.UnsignedByteType
        );
      }

      nextDepthTex.flipY = true;
      nextDepthTex.minFilter = THREE.LinearFilter;
      nextDepthTex.magFilter = THREE.LinearFilter;
      nextDepthTex.wrapS = THREE.ClampToEdgeWrapping;
      nextDepthTex.wrapT = THREE.ClampToEdgeWrapping;
      nextDepthTex.generateMipmaps = false;
      nextDepthTex.needsUpdate = true;

      const prevDepthTex = depthTexRef.current;
      depthTexRef.current = nextDepthTex;

      if (surfaceMatRef.current) {
        surfaceMatRef.current.uniforms.uDepthMap.value = nextDepthTex;
        surfaceMatRef.current.uniforms.uTexelSize.value.set(1 / width, 1 / height);
      }
      if (pointsMatRef.current) {
        pointsMatRef.current.uniforms.uDepthMap.value = nextDepthTex;
      }
      if (prevDepthTex) {
        prevDepthTex.dispose();
      }

      // Trigger spring rise from 0.00 -> reliefScale when a new specimen's depth arrives
      const st = animStateRef.current;
      if (st.lastSpecimenIdWithDepth !== depthResult.specimenId && !st.manualScanActive) {
        st.currentRelief = 0;
        st.reliefVelocity = 0;
      }
      st.lastSpecimenIdWithDepth = depthResult.specimenId;
    }, [depthResult, specimen.id]);

    // Ray-Heightfield Intersection & Pin Proximity Detection for Live 3D A -> B Dragging
    const findHitPinAtClientPos = useCallback(
      (clientX: number, clientY: number): 'A' | 'B' | null => {
        const props = latestPropsRef.current;
        if (!props.transectActive) return null;

        const renderer = rendererRef.current;
        const camera = cameraRef.current;
        const pinA = pinAGroupRef.current;
        const pinB = pinBGroupRef.current;
        if (!renderer || !camera || !pinA || !pinB) return null;

        const rect = renderer.domElement.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return null;

        const projectPinDistance = (pinObj: THREE.Object3D): number => {
          let bestDist = Infinity;
          for (const yOffset of [0.01, 0.16]) {
            const worldPt = pinObj.position.clone();
            worldPt.y += yOffset;
            worldPt.project(camera);
            if (worldPt.z > 1) continue;
            const sx = rect.left + (worldPt.x * 0.5 + 0.5) * rect.width;
            const sy = rect.top + (-worldPt.y * 0.5 + 0.5) * rect.height;
            const d = Math.hypot(clientX - sx, clientY - sy);
            if (d < bestDist) bestDist = d;
          }
          return bestDist;
        };

        const dA = projectPinDistance(pinA);
        const dB = projectPinDistance(pinB);
        const thresholdPx = 28;

        if (dA <= thresholdPx && dA <= dB) return 'A';
        if (dB <= thresholdPx) return 'B';
        return null;
      },
      []
    );

    const raycastDisplacedTerrain = useCallback(
      (clientX: number, clientY: number): NormalizedPoint | null => {
        const renderer = rendererRef.current;
        const camera = cameraRef.current;
        if (!renderer || !camera) return null;

        const rect = renderer.domElement.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return null;

        const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
        const ndcY = -((clientY - rect.top) / rect.height) * 2 + 1;

        const raycaster = new THREE.Raycaster();
        raycaster.setFromCamera(new THREE.Vector2(ndcX, ndcY), camera);
        const ray = raycaster.ray;

        const props = latestPropsRef.current;
        const { worldW, worldD } = computePlaneWorldSize(props.specimen.aspectRatio);
        const validDepth =
          props.depthResult && props.depthResult.specimenId === props.specimen.id
            ? props.depthResult
            : null;
        const maxH = Math.max(0.001, animStateRef.current.currentRelief * VERTICAL_UNIT);

        // Intersect ray with horizontal slab y in [0, maxH] via 28-step heightfield march
        if (Math.abs(ray.direction.y) < 1e-5) return null;

        let tTop = (maxH - ray.origin.y) / ray.direction.y;
        let tBottom = (0 - ray.origin.y) / ray.direction.y;
        let tMin = Math.max(0.05, Math.min(tTop, tBottom));
        let tMax = Math.max(tTop, tBottom);

        if (tMax < 0.05) return null;
        if (tMax - tMin > 12) tMax = tMin + 12;

        let hitT = tMax;
        if (validDepth && maxH > 0.004) {
          const steps = 28;
          let prevT = tMin;
          let prevDiff = 1;

          for (let i = 0; i <= steps; i++) {
            const t = tMin + ((tMax - tMin) * i) / steps;
            const px = ray.origin.x + ray.direction.x * t;
            const py = ray.origin.y + ray.direction.y * t;
            const pz = ray.origin.z + ray.direction.z * t;

            const nx = px / worldW + 0.5;
            const ny = pz / worldD + 0.5;
            const terrainY = sampleDepthCpu(validDepth, nx, ny) * maxH;
            const diff = py - terrainY;

            if (i > 0 && diff <= 0 && prevDiff > 0) {
              // Binary search refinement along [prevT, t]
              let lo = prevT;
              let hi = t;
              for (let b = 0; b < 6; b++) {
                const mid = 0.5 * (lo + hi);
                const mx = ray.origin.x + ray.direction.x * mid;
                const my = ray.origin.y + ray.direction.y * mid;
                const mz = ray.origin.z + ray.direction.z * mid;
                const mTerrain =
                  sampleDepthCpu(validDepth, mx / worldW + 0.5, mz / worldD + 0.5) * maxH;
                if (my - mTerrain > 0) {
                  lo = mid;
                } else {
                  hi = mid;
                }
              }
              hitT = 0.5 * (lo + hi);
              break;
            }
            prevT = t;
            prevDiff = diff;
          }
        } else {
          hitT = tBottom;
        }

        if (hitT <= 0) return null;
        const hitX = ray.origin.x + ray.direction.x * hitT;
        const hitZ = ray.origin.z + ray.direction.z * hitT;

        return {
          x: Number(clamp(hitX / worldW + 0.5, 0.02, 0.98).toFixed(3)),
          y: Number(clamp(hitZ / worldD + 0.5, 0.02, 0.98).toFixed(3)),
        };
      },
      []
    );

    const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
      if (animStateRef.current.externalPose !== null) return;
      const pin = findHitPinAtClientPos(e.clientX, e.clientY);
      if (!pin) return;

      e.preventDefault();
      e.stopPropagation();
      e.currentTarget.setPointerCapture(e.pointerId);
      draggingPinRef.current = pin;
      setDraggingPin(pin);
      if (controlsRef.current) {
        controlsRef.current.enabled = false;
      }
    };

    const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
      const activePin = draggingPinRef.current;
      if (activePin) {
        const hit = raycastDisplacedTerrain(e.clientX, e.clientY);
        if (hit) {
          if (activePin === 'A') {
            latestPropsRef.current.onChangePointA(hit);
          } else {
            latestPropsRef.current.onChangePointB(hit);
          }
        }
        return;
      }

      if (latestPropsRef.current.transectActive && animStateRef.current.externalPose === null) {
        const hover = findHitPinAtClientPos(e.clientX, e.clientY);
        if (hover !== hoveredPin) {
          setHoveredPin(hover);
        }
      } else if (hoveredPin !== null) {
        setHoveredPin(null);
      }
    };

    const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
      if (!draggingPinRef.current) return;
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
      draggingPinRef.current = null;
      setDraggingPin(null);
      if (controlsRef.current && animStateRef.current.externalPose === null) {
        controlsRef.current.enabled = true;
      }
    };

    const cursorClass = draggingPin
      ? 'cursor-grabbing'
      : hoveredPin
      ? 'cursor-grab'
      : 'cursor-default';

    return (
      <div
        ref={containerRef}
        onPointerDownCapture={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onDoubleClick={resetCamera}
        className={`relative w-full h-full min-h-[300px] bg-[#07080A] overflow-hidden select-none ${cursorClass}`}
        aria-label="StrataLens 3D WebGL Spatial Laboratory Viewport"
      >
        {draggingPin && (
          <div className="pointer-events-none absolute top-16 left-1/2 -translate-x-1/2 z-10 px-2.5 py-1 rounded-[3px] bg-[#07080A]/90 border border-[#38BDF8]/60 font-mono text-[10px] tracking-[0.1em] text-[#38BDF8] uppercase tabular-nums">
            REPOSITIONING TRANSECT PIN {draggingPin} ·{' '}
            {draggingPin === 'A'
              ? `(${pointA.x.toFixed(2)}, ${pointA.y.toFixed(2)})`
              : `(${pointB.x.toFixed(2)}, ${pointB.y.toFixed(2)})`}
          </div>
        )}
      </div>
    );
  }
);

Viewport3D.displayName = 'Viewport3D';

export default Viewport3D;
