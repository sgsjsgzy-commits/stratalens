import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';

const WIDTH = 800;
const HEIGHT = 600;
const ASPECT = WIDTH / HEIGHT;

// ============================================================================
// Pure JS CRC32 + 24-bit RGB PNG Encoder (Zero Dependencies)
// ============================================================================

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makeChunk(typeAscii, dataBuf) {
  const len = dataBuf.length;
  const chunk = Buffer.allocUnsafe(12 + len);
  chunk.writeUInt32BE(len, 0);
  chunk.write(typeAscii, 4, 4, 'ascii');
  if (len > 0) {
    dataBuf.copy(chunk, 8);
  }
  const crc = crc32(chunk.subarray(4, 8 + len));
  chunk.writeUInt32BE(crc, 8 + len);
  return chunk;
}

function encodeRGBPNG(width, height, rgbPixels) {
  const signature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);

  const ihdr = Buffer.allocUnsafe(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;  // 8 bits per channel
  ihdr[9] = 2;  // Truecolor RGB (24-bit)
  ihdr[10] = 0; // Deflate compression
  ihdr[11] = 0; // Adaptive filtering
  ihdr[12] = 0; // No interlace

  const rowStride = width * 3;
  const rawScanlines = Buffer.allocUnsafe(height * (1 + rowStride));

  for (let y = 0; y < height; y++) {
    const outRowOffset = y * (1 + rowStride);
    const inRowOffset = y * rowStride;
    rawScanlines[outRowOffset] = 0; // Filter type 0: None
    rawScanlines.set(rgbPixels.subarray(inRowOffset, inRowOffset + rowStride), outRowOffset + 1);
  }

  const compressed = zlib.deflateSync(rawScanlines, { level: 1 });

  return Buffer.concat([
    signature,
    makeChunk('IHDR', ihdr),
    makeChunk('IDAT', compressed),
    makeChunk('IEND', Buffer.alloc(0)),
  ]);
}

// ============================================================================
// Deterministic Noise, Math & Lighting Primitives
// ============================================================================

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function smoothstep(e0, e1, x) {
  const t = clamp01((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const BASE_NOISE_1024 = (() => {
  const rand = mulberry32(7919);
  const perm = new Uint8Array(512);
  const p = new Uint8Array(256);
  for (let i = 0; i < 256; i++) p[i] = i;
  for (let i = 255; i > 0; i--) {
    const j = (rand() * (i + 1)) | 0;
    const tmp = p[i];
    p[i] = p[j];
    p[j] = tmp;
  }
  const gx = new Float32Array(256);
  const gy = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    perm[i] = p[i];
    perm[i + 256] = p[i];
    const ang = (i / 256) * Math.PI * 2;
    gx[i] = Math.cos(ang);
    gy[i] = Math.sin(ang);
  }

  // 1024x1024 LUT covering 128x128 periodic Perlin cells at 8x sub-cell quintic resolution
  const lut = new Float32Array(1024 * 1024);
  const period = 128;
  for (let py = 0; py < 1024; py++) {
    const y = py * 0.125;
    const yi = y | 0;
    const yf = y - yi;
    const v = yf * yf * yf * (yf * (yf * 6 - 15) + 10);
    const Y0 = yi & (period - 1);
    const Y1 = (yi + 1) & (period - 1);
    const row = py << 10;

    for (let px = 0; px < 1024; px++) {
      const x = px * 0.125;
      const xi = x | 0;
      const xf = x - xi;
      const u = xf * xf * xf * (xf * (xf * 6 - 15) + 10);
      const X0 = xi & (period - 1);
      const X1 = (xi + 1) & (period - 1);

      const aa = perm[perm[X0] + Y0];
      const ab = perm[perm[X0] + Y1];
      const ba = perm[perm[X1] + Y0];
      const bb = perm[perm[X1] + Y1];

      const d00 = gx[aa] * xf + gy[aa] * yf;
      const d10 = gx[ba] * (xf - 1) + gy[ba] * yf;
      const d01 = gx[ab] * xf + gy[ab] * (yf - 1);
      const d11 = gx[bb] * (xf - 1) + gy[bb] * (yf - 1);

      const nx0 = d00 + u * (d10 - d00);
      const nx1 = d01 + u * (d11 - d01);
      lut[row + px] = nx0 + v * (nx1 - nx0);
    }
  }
  return lut;
})();

class Noise2D {
  constructor(seed) {
    const rand = mulberry32(seed);
    this.ox = rand() * 128.0 + 256.0;
    this.oy = rand() * 128.0 + 256.0;
  }

  noise(x, y) {
    const fx = (x + this.ox) * 8.0 + 65536.0;
    const fy = (y + this.oy) * 8.0 + 65536.0;
    const ix = fx | 0;
    const iy = fy | 0;
    const tx = fx - ix;
    const ty = fy - iy;
    const x0 = ix & 1023;
    const x1 = (ix + 1) & 1023;
    const r0 = (iy & 1023) << 10;
    const r1 = ((iy + 1) & 1023) << 10;

    const v00 = BASE_NOISE_1024[r0 + x0];
    const v10 = BASE_NOISE_1024[r0 + x1];
    const v01 = BASE_NOISE_1024[r1 + x0];
    const v11 = BASE_NOISE_1024[r1 + x1];
    return (v00 + (v10 - v00) * tx) * (1.0 - ty) + (v01 + (v11 - v01) * tx) * ty;
  }

  fbm(x, y, octaves) {
    if (octaves === 2) {
      return (this.noise(x, y) + 0.5 * this.noise(x * 2.03, y * 2.03)) * 0.9466667;
    }
    if (octaves === 3) {
      return (this.noise(x, y) + 0.5 * this.noise(x * 2.03, y * 2.03) + 0.25 * this.noise(x * 4.1209, y * 4.1209)) * 0.8114286;
    }
    let sum = 0;
    let amp = 0.5;
    let freq = 1.0;
    let norm = 0;
    for (let i = 0; i < octaves; i++) {
      sum += amp * this.noise(x * freq, y * freq);
      norm += amp;
      freq *= 2.03;
      amp *= 0.5;
    }
    return (sum / norm) * 1.42;
  }

  ridged(x, y, octaves) {
    let sum = 0;
    let amp = 0.5;
    let freq = 1.0;
    let weight = 1.0;
    let norm = 0;
    for (let i = 0; i < octaves; i++) {
      let n = 1.0 - Math.abs(this.noise(x * freq, y * freq) * 1.45);
      n = n < 0 ? 0 : n > 1 ? 1 : n;
      n = n * n * weight;
      weight = n * 1.8;
      if (weight < 0.15) weight = 0.15;
      else if (weight > 1.0) weight = 1.0;
      sum += n * amp;
      norm += amp;
      freq *= 2.1;
      amp *= 0.52;
    }
    return sum / norm;
  }
}

function createNoise2D(seed) {
  return new Noise2D(seed);
}

function bakeColorLUT(stops, size = 1024) {
  const lut = new Float32Array(size * 3);
  for (let i = 0; i < size; i++) {
    const x = i / (size - 1);
    let c = stops[stops.length - 1][1];
    if (x <= stops[0][0]) {
      c = stops[0][1];
    } else {
      for (let s = 0; s < stops.length - 1; s++) {
        const [t0, c0] = stops[s];
        const [t1, c1] = stops[s + 1];
        if (x >= t0 && x <= t1) {
          const f = (x - t0) / (t1 - t0);
          const sm = f * f * (3 - 2 * f);
          c = [
            c0[0] + (c1[0] - c0[0]) * sm,
            c0[1] + (c1[1] - c0[1]) * sm,
            c0[2] + (c1[2] - c0[2]) * sm,
          ];
          break;
        }
      }
    }
    lut[i * 3] = c[0];
    lut[i * 3 + 1] = c[1];
    lut[i * 3 + 2] = c[2];
  }
  return lut;
}

function computeHeightfieldNormalsAndAO(heightfield, width, height, verticalExaggeration) {
  const normals = new Float32Array(width * height * 3);
  const ao = new Float32Array(width * height);
  const dxScale = verticalExaggeration * (width * 0.5);
  const dyScale = verticalExaggeration * (height * 0.5);

  for (let y = 0; y < height; y++) {
    const ym1 = y > 0 ? y - 1 : 0;
    const yp1 = y < height - 1 ? y + 1 : height - 1;
    const ym3 = y > 3 ? y - 3 : 0;
    const yp3 = y < height - 4 ? y + 3 : height - 1;
    const ym8 = y > 8 ? y - 8 : 0;
    const yp8 = y < height - 9 ? y + 8 : height - 1;

    const row = y * width;
    for (let x = 0; x < width; x++) {
      const xm1 = x > 0 ? x - 1 : 0;
      const xp1 = x < width - 1 ? x + 1 : width - 1;
      const xm3 = x > 3 ? x - 3 : 0;
      const xp3 = x < width - 4 ? x + 3 : width - 1;
      const xm8 = x > 8 ? x - 8 : 0;
      const xp8 = x < width - 9 ? x + 8 : width - 1;

      const idx = row + x;
      const hC = heightfield[idx];
      const dhdx = (heightfield[row + xp1] - heightfield[row + xm1]) * 0.5 * dxScale;
      const dhdy = (heightfield[yp1 * width + x] - heightfield[ym1 * width + x]) * 0.5 * dyScale;

      const nx = -dhdx;
      const ny = -dhdy;
      const invLen = 1.0 / Math.sqrt(nx * nx + ny * ny + 1.0);
      normals[idx * 3] = nx * invLen;
      normals[idx * 3 + 1] = ny * invLen;
      normals[idx * 3 + 2] = invLen;

      const avgNear =
        0.25 *
        (heightfield[row + xm3] +
          heightfield[row + xp3] +
          heightfield[ym3 * width + x] +
          heightfield[yp3 * width + x]);
      const avgMid =
        0.25 *
        (heightfield[row + xm8] +
          heightfield[row + xp8] +
          heightfield[ym8 * width + x] +
          heightfield[yp8 * width + x]);

      const occ =
        clamp01((avgNear - hC) * 14.0) * 0.55 +
        clamp01((avgMid - hC) * 7.5) * 0.45;
      ao[idx] = 1.0 - (occ > 0.78 ? 0.78 : occ);
    }
  }
  return { normals, ao };
}

const SHADOW_DISTS_9 = (() => {
  const arr = new Float32Array(9);
  let d = 1.8;
  const g = Math.pow(128 / d, 1 / 9);
  for (let i = 0; i < 9; i++) {
    arr[i] = d;
    d *= g;
  }
  return arr;
})();

function traceHeightShadow(heightfield, width, height, x, y, dirX, dirY, dzPerPixel) {
  const h0 = heightfield[y * width + x];
  let penumbra = 1.0;

  for (let s = 0; s < 9; s++) {
    const dist = SHADOW_DISTS_9[s];
    const sx = x + dirX * dist;
    const sy = y + dirY * dist;
    if (sx < 0 || sx >= width - 1 || sy < 0 || sy >= height - 1) break;

    const ix = sx | 0;
    const iy = sy | 0;
    const fx = sx - ix;
    const fy = sy - iy;
    const row0 = iy * width + ix;
    const row1 = row0 + width;
    const hSample =
      (heightfield[row0] * (1 - fx) + heightfield[row0 + 1] * fx) * (1 - fy) +
      (heightfield[row1] * (1 - fx) + heightfield[row1 + 1] * fx) * fy;

    const diff = hSample - (h0 + dzPerPixel * dist);
    if (diff > 0) {
      const softness = clamp01(1.0 - diff / (0.013 + dist * 0.0005));
      const p = softness * 0.14;
      if (p < penumbra) penumbra = p;
      if (penumbra < 0.03) return 0.0;
    }
  }
  return penumbra;
}

function sminPoly(a, b, k) {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
}

// ============================================================================
// SCENE 1: Canyon Strata & Escarpment (canyon-strata.png)
// ============================================================================

function generateCanyonStrata() {
  const n1 = createNoise2D(104729);
  const n2 = createNoise2D(229931);
  const H = new Float32Array(WIDTH * HEIGHT);

  // Prebake stratigraphic stair-step profile LUT
  const terraceLUT = new Float32Array(1024);
  {
    const bands = [
      { end: 0.14, slope: 1.45 },
      { end: 0.22, slope: 0.45 },
      { end: 0.42, slope: 1.55 },
      { end: 0.56, slope: 0.58 },
      { end: 0.72, slope: 0.72 },
      { end: 0.89, slope: 1.52 },
      { end: 1.00, slope: 0.55 },
    ];
    let total = 0, prev = 0;
    for (const b of bands) { total += (b.end - prev) * b.slope; prev = b.end; }
    for (let i = 0; i < 1024; i++) {
      const x = i / 1023;
      let acc = 0;
      prev = 0;
      for (const b of bands) {
        if (x <= b.end) { acc += (x - prev) * b.slope; break; }
        acc += (b.end - prev) * b.slope;
        prev = b.end;
      }
      terraceLUT[i] = acc / total;
    }
  }
  const terraceProfile = (t) => terraceLUT[(clamp01(t) * 1023) | 0];

  for (let y = 0; y < HEIGHT; y++) {
    const ny = y / (HEIGHT - 1);
    const persp = lerp(0.76, 1.24, ny);

    for (let x = 0; x < WIDTH; x++) {
      const nx = x / (WIDTH - 1);
      const ax = (nx - 0.5) * ASPECT;
      const ay = ny;

      const warpX = 0.075 * n1.fbm(ax * 3.4, ay * 3.4, 3) + 0.025 * n2.fbm(ax * 9.5, ay * 9.5, 2);
      const warpY = 0.075 * n2.fbm(ax * 3.4 + 5.2, ay * 3.4 + 1.7, 3) + 0.025 * n1.fbm(ax * 9.5, ay * 9.5, 2);
      const wx = ax + warpX;
      const wy = ay + warpY;

      const riverCenter =
        0.03 +
        0.22 * Math.sin(wy * 4.4 - 0.45) +
        0.08 * Math.cos(wy * 8.6 + 0.9);
      const dMain = Math.abs(wx - riverCenter) / (0.34 * persp);

      const trib1Y = 0.37 + 0.24 * (wx + 0.35) + 0.05 * Math.sin(wx * 8.0);
      const dTrib1 =
        wx < riverCenter + 0.05
          ? Math.abs(wy - trib1Y) / (0.17 * clamp(1.1 - Math.abs(wx - riverCenter) * 0.9, 0.35, 1.1))
          : 4.0;

      const trib2Y = 0.68 - 0.28 * (wx - 0.22) + 0.04 * Math.cos(wx * 9.0);
      const dTrib2 =
        wx > riverCenter - 0.05
          ? Math.abs(wy - trib2Y) / (0.19 * clamp(1.15 - Math.abs(wx - riverCenter) * 0.85, 0.35, 1.15))
          : 4.0;

      const sMin = sminPoly(dMain, sminPoly(dTrib1, dTrib2, 0.26), 0.26);

      const fluting = 0.07 * n1.ridged(wx * 14.0, wy * 14.0, 3) - 0.03;
      const rawWall = clamp01((sMin - 0.075) / 0.88 + fluting * smoothstep(0.06, 0.85, sMin));

      let h = terraceProfile(rawWall);

      const butteDx = (ax - (riverCenter + 0.145)) * 1.15;
      const butteDy = ay - 0.64;
      if (Math.abs(butteDx) < 0.16 && Math.abs(butteDy) < 0.16) {
        const butteR = Math.hypot(butteDx, butteDy) + 0.022 * n2.fbm(ax * 18, ay * 18, 2);
        if (butteR < 0.135) {
          const bT = clamp01(1.0 - butteR / 0.135);
          const butteH = 0.78 * terraceProfile(smoothstep(0.0, 0.82, bT));
          if (butteH > h) h = butteH;
        }
      }

      const plateauRough = 0.038 * n2.fbm(ax * 7.5, ay * 7.5, 4);
      const microRock = 0.014 * n1.ridged(ax * 32.0, ay * 32.0, 2);
      h = clamp01(h * 0.92 + (plateauRough + microRock) * smoothstep(0.04, 0.3, h));

      const riverThread = Math.abs(wx - riverCenter);
      if (riverThread < 0.032 * persp) {
        const rT = riverThread / (0.032 * persp);
        h *= lerp(0.18, 1.0, smoothstep(0.35, 1.0, rT));
      }

      H[y * WIDTH + x] = h;
    }
  }

  const worldScale = 0.28;
  const { normals, ao } = computeHeightfieldNormalsAndAO(H, WIDTH, HEIGHT, worldScale);

  let lx = -0.74, ly = -0.42, lz = 0.52;
  const lLen = Math.hypot(lx, ly, lz);
  lx /= lLen; ly /= lLen; lz /= lLen;
  const horizLen = Math.hypot(lx, ly);
  const dirX = lx / horizLen;
  const dirY = ly / horizLen;
  const dzPerPixel = (lz / horizLen) / (WIDTH * worldScale);

  const strataLUT = bakeColorLUT([
    [0.00, [32, 68, 74]],
    [0.03, [156, 132, 102]],
    [0.06, [48, 42, 43]],
    [0.16, [66, 54, 52]],
    [0.21, [142, 58, 42]],
    [0.32, [176, 76, 50]],
    [0.41, [132, 54, 39]],
    [0.49, [196, 104, 66]],
    [0.57, [218, 148, 96]],
    [0.64, [164, 88, 54]],
    [0.73, [229, 184, 128]],
    [0.82, [202, 146, 96]],
    [0.90, [228, 208, 174]],
    [1.00, [212, 194, 162]],
  ]);

  const rgb = new Uint8Array(WIDTH * HEIGHT * 3);

  for (let y = 0; y < HEIGHT; y++) {
    const ny = y / (HEIGHT - 1);
    for (let x = 0; x < WIDTH; x++) {
      const nx = x / (WIDTH - 1);
      const idx = y * WIDTH + x;
      const h = H[idx];

      const nrmX = normals[idx * 3];
      const nrmY = normals[idx * 3 + 1];
      const nrmZ = normals[idx * 3 + 2];
      const slope = 1.0 - nrmZ;

      const dip = 0.025 * (nx - 0.5) - 0.02 * (ny - 0.5) + 0.016 * n1.fbm(nx * 6, ny * 6, 2);
      const stratCoord = clamp01(h + dip);
      const lutIdx = ((stratCoord * 1023) | 0) * 3;
      let cr = strataLUT[lutIdx];
      let cg = strataLUT[lutIdx + 1];
      let cb = strataLUT[lutIdx + 2];

      const cliffMask = smoothstep(0.08, 0.35, slope) * smoothstep(0.05, 0.14, h);
      if (cliffMask > 0.01) {
        const fineBed = Math.sin(stratCoord * 165.0 + n2.noise(nx * 14, ny * 14) * 2.2);
        const bandMod = 1.0 + 0.11 * fineBed * cliffMask;
        cr *= bandMod;
        cg *= bandMod;
        cb *= bandMod;

        if (cliffMask > 0.25 && h > 0.25) {
          const varnish = clamp01(n2.fbm(nx * 45, ny * 12, 2) * 0.5 + 0.5);
          const vAmt = cliffMask * smoothstep(0.55, 0.85, varnish) * 0.28;
          cr = lerp(cr, 72, vAmt);
          cg = lerp(cg, 48, vAmt);
          cb = lerp(cb, 42, vAmt);
        }
      }

      if (h > 0.83 && slope < 0.11) {
        const veg = n1.fbm(nx * 58, ny * 58, 2);
        if (veg > 0.22) {
          const vMask = smoothstep(0.22, 0.52, veg) * (1.0 - slope * 7.0);
          cr = lerp(cr, 68, vMask * 0.72);
          cg = lerp(cg, 79, vMask * 0.72);
          cb = lerp(cb, 52, vMask * 0.72);
        }
      }

      const isWater = h < 0.028;
      if (isWater) {
        const ripple = n2.noise(nx * 90, ny * 90) * 0.08;
        cr = 26 + ripple * 80;
        cg = 68 + ripple * 95;
        cb = 76 + ripple * 90;
      }

      const ndotl = Math.max(0, nrmX * lx + nrmY * ly + nrmZ * lz);
      const shadow = ndotl > 0.01 ? traceHeightShadow(H, WIDTH, HEIGHT, x, y, dirX, dirY, dzPerPixel, 12, 138) : 0.0;
      const occ = ao[idx];

      const skyUp = (0.5 + 0.5 * nrmZ) * occ;
      const bounce = clamp01(1.0 - nrmZ) * occ * (0.45 + 0.55 * (1.0 - h));

      const ambR = 0.22 * skyUp + 0.26 * bounce;
      const ambG = 0.25 * skyUp + 0.14 * bounce;
      const ambB = 0.34 * skyUp + 0.09 * bounce;

      let r = cr * (ambR + 1.30 * ndotl * shadow);
      let g = cg * (ambG + 1.11 * ndotl * shadow);
      let b = cb * (ambB + 0.92 * ndotl * shadow);

      if (isWater) {
        const spec = Math.pow(clamp01(nrmZ), 12) * (0.25 + 0.45 * shadow);
        r += 42 * spec;
        g += 54 * spec;
        b += 62 * spec;
      }

      const haze = clamp01((1.0 - ny) * 0.22 + (1.0 - h) * 0.14) * 0.34;
      r = lerp(r, 214, haze * 0.65);
      g = lerp(g, 188, haze * 0.62);
      b = lerp(b, 178, haze * 0.72);

      rgb[idx * 3] = clamp(Math.round(r), 0, 255);
      rgb[idx * 3 + 1] = clamp(Math.round(g), 0, 255);
      rgb[idx * 3 + 2] = clamp(Math.round(b), 0, 255);
    }
  }

  return encodeRGBPNG(WIDTH, HEIGHT, rgb);
}

// ============================================================================
// SCENE 2: Planetary Impact Crater & Rim Ridges (impact-crater.png)
// ============================================================================

function generateImpactCrater() {
  const n1 = createNoise2D(314159);
  const n2 = createNoise2D(271828);
  const rand = mulberry32(98765);
  const H = new Float32Array(WIDTH * HEIGHT);
  const rayMap = new Float32Array(WIDTH * HEIGHT);

  const preCraters = [
    { cx: 0.33, cy: -0.22, r: 0.145, depth: 0.11, rim: 0.045, maxR: 0.145 * 2.1 },
    { cx: -0.46, cy: -0.28, r: 0.095, depth: 0.085, rim: 0.032, maxR: 0.095 * 2.1 },
  ];
  const postCraters = [
    { cx: 0.48, cy: 0.31, r: 0.072, depth: 0.072, rim: 0.026, maxR: 0.072 * 2.1 },
    { cx: -0.44, cy: 0.30, r: 0.058, depth: 0.062, rim: 0.022, maxR: 0.058 * 2.1 },
  ];

  for (let i = 0; i < 42; i++) {
    const angle = rand() * Math.PI * 2;
    const dist = 0.36 + rand() * 0.42;
    const rad = 0.011 + Math.pow(rand(), 2.3) * 0.042;
    const c = {
      cx: Math.cos(angle) * dist,
      cy: Math.sin(angle) * dist * 0.85,
      r: rad,
      depth: rad * 1.15,
      rim: rad * 0.36,
      maxR: rad * 2.1,
    };
    if (rand() < 0.25) preCraters.push(c);
    else postCraters.push(c);
  }
  for (let i = 0; i < 11; i++) {
    const angle = rand() * Math.PI * 2;
    const dist = 0.08 + rand() * 0.11;
    const rad = 0.008 + rand() * 0.012;
    postCraters.push({
      cx: -0.02 + Math.cos(angle) * dist,
      cy: 0.01 + Math.sin(angle) * dist,
      r: rad,
      depth: rad * 1.05,
      rim: rad * 0.32,
      maxR: rad * 2.1,
    });
  }

  function simpleBowlCrater(dx, dy, r, depth, rim) {
    const dSq = (dx * dx + dy * dy) / (r * r);
    if (dSq >= 4.41) return 0;
    const d = Math.sqrt(dSq);
    if (d < 1.0) {
      return -depth * (1.0 - dSq) + rim * dSq * d;
    }
    const t = Math.max(0, 1.0 - (d - 1.0) / 1.1);
    return rim * t * t;
  }

  const mainCx = -0.02;
  const mainCy = 0.015;
  const mainR = 0.315;

  for (let y = 0; y < HEIGHT; y++) {
    const ny = y / (HEIGHT - 1);
    const ay = ny - 0.5;
    for (let x = 0; x < WIDTH; x++) {
      const nx = x / (WIDTH - 1);
      const ax = (nx - 0.5) * ASPECT;
      const idx = y * WIDTH + x;

      let h =
        0.52 +
        0.055 * n1.fbm(ax * 2.6, ay * 2.6, 4) +
        0.018 * n2.ridged(ax * 6.5, ay * 6.5, 3);

      for (let i = 0; i < preCraters.length; i++) {
        const c = preCraters[i];
        const cdx = ax - c.cx;
        if (cdx > c.maxR || cdx < -c.maxR) continue;
        const cdy = ay - c.cy;
        if (cdy > c.maxR || cdy < -c.maxR) continue;
        h += simpleBowlCrater(cdx, cdy, c.r, c.depth, c.rim) * 0.72;
      }

      const dx = ax - mainCx;
      const dy = ay - mainCy;
      const rawR = Math.sqrt(dx * dx + dy * dy);
      const invR = 1.0 / (rawR + 1e-8);
      const ct = dx * invR;
      const st = dy * invR;
      const c2 = ct * ct - st * st;
      const s2 = 2.0 * ct * st;
      const c4 = c2 * c2 - s2 * s2;
      const s4 = 2.0 * c2 * s2;
      const s5 = s4 * ct + c4 * st;
      const c5 = c4 * ct - s4 * st;
      const c8 = c4 * c4 - s4 * s4;
      const s8 = 2.0 * c4 * s4;

      const rimPerturb =
        1.0 +
        0.032 * (s5 * 0.8253 + c5 * 0.5646) +
        0.021 * (c8 * 0.4536 + s8 * 0.8912) +
        0.034 * n1.fbm(ct * 2.8 + 4.1, st * 2.8 - 1.9, 2);
      const R = mainR * rimPerturb;
      const d = rawR / R;

      let rayBrightness = 0;

      if (d < 1.0) {
        const floorLevel = 0.21;
        let wallH = floorLevel;
        if (d > 0.54) {
          const wt = (d - 0.54) / 0.46;
          // Arcuate rotational slump fault blocks (irregular scalloped steps, not uniform rings)
          const blockShift = 0.42 * n2.fbm(ct * 5.2, st * 5.2, 3);
          const terraces = 3.8;
          const phase = wt * terraces + blockShift;
          const stepIdx = Math.floor(phase);
          const stepFrac = phase - stepIdx;
          const slumpedStep = (stepIdx + smoothstep(0.14, 0.86, stepFrac)) / terraces;
          const smoothCurve = wt * Math.sqrt(wt);
          const combinedWall = lerp(smoothCurve, clamp01(slumpedStep), 0.48);

          const gullies = 0.038 * n1.ridged(ax * 28.0, ay * 28.0, 3) * smoothstep(0.15, 0.95, wt);
          const rimCrest = 0.85 + 0.042 * n1.ridged(ct * 7.0, st * 7.0, 2);
          wallH = lerp(floorLevel, rimCrest, combinedWall) + gullies;
        } else {
          const meltWrinkle = 0.013 * n2.ridged(ax * 22.0, ay * 22.0, 3);
          const floorHummock = 0.010 * n1.fbm(ax * 16.0, ay * 16.0, 2);
          wallH = floorLevel + (meltWrinkle + floorHummock) * smoothstep(0.12, 0.5, d);
        }

        // Dramatic multi-spired central rebound peak massif
        if (d < 0.28) {
          const pt = 1.0 - d / 0.28;
          const ridgeSpine = n1.ridged(dx * 26.0 + 3.1, dy * 26.0 - 2.4, 3);
          const twinLobe = 0.68 + 0.32 * (c2 * 0.7648 + s2 * 0.6442);
          const peakH =
            floorLevel +
            pt * Math.sqrt(pt) * (0.36 + 0.25 * ridgeSpine * twinLobe);
          if (peakH > wallH) wallH = peakH;
          rayBrightness = Math.max(rayBrightness, smoothstep(0.32, 0.58, wallH) * 0.72);
        }

        h = lerp(wallH, wallH + (h - 0.52) * 0.22, smoothstep(0.82, 1.0, d));
      } else if (d < 2.35) {
        const ed = d - 1.0;
        const rimCrest = 0.85 + 0.042 * n1.ridged(ct * 7.0, st * 7.0, 2);
        const ejectaProfile = Math.exp(-ed * 3.9);

        const radialGrooves = n2.ridged(ct * 18.0, st * 18.0 + ed * 3.5, 2);
        const hummocks = n1.fbm(ax * 18.0, ay * 18.0, 2) * 0.036 * Math.exp(-ed * 2.2);
        const ejectaTarget =
          h +
          (rimCrest - h) * ejectaProfile +
          0.046 * (radialGrooves - 0.45) * Math.exp(-ed * 2.2) +
          hummocks;

        h = lerp(h, ejectaTarget, clamp01(Math.exp(-ed * 1.2)));

        const rayNoise =
          0.6 * n1.noise(ct * 22.0, st * 22.0) +
          0.4 * n2.noise(ct * 46.0 + d * 1.4, st * 46.0 - d * 1.4);
        const rayMask =
          clamp01(rayNoise * 1.55 + 0.22) *
          Math.exp(-ed * 1.45) *
          smoothstep(1.0, 1.08, d);
        rayBrightness = clamp01(rayMask * rayMask * 1.35 + ejectaProfile * 0.35);
      }

      for (let i = 0; i < postCraters.length; i++) {
        const c = postCraters[i];
        const cdx = ax - c.cx;
        if (cdx > c.maxR || cdx < -c.maxR) continue;
        const cdy = ay - c.cy;
        if (cdy > c.maxR || cdy < -c.maxR) continue;
        const delta = simpleBowlCrater(cdx, cdy, c.r, c.depth, c.rim);
        if (delta !== 0) {
          h += delta;
          if (delta > 0) rayBrightness = Math.max(rayBrightness, (delta / c.rim) * 0.35);
        }
      }

      h += 0.0055 * n2.noise(ax * 68.0, ay * 68.0);
      H[idx] = clamp01(h);
      rayMap[idx] = rayBrightness;
    }
  }

  const worldScale = 0.24;
  const { normals, ao } = computeHeightfieldNormalsAndAO(H, WIDTH, HEIGHT, worldScale);

  // Raking ~31-degree planetary sun angle: crisp crescent crater shadow while revealing terraced basin & central peak!
  let lx = -0.82, ly = -0.22, lz = 0.53;
  const lLen = Math.hypot(lx, ly, lz);
  lx /= lLen; ly /= lLen; lz /= lLen;
  const horizLen = Math.hypot(lx, ly);
  const dirX = lx / horizLen;
  const dirY = ly / horizLen;
  const dzPerPixel = (lz / horizLen) / (WIDTH * worldScale);

  const rgb = new Uint8Array(WIDTH * HEIGHT * 3);

  for (let y = 0; y < HEIGHT; y++) {
    const ny = y / (HEIGHT - 1);
    for (let x = 0; x < WIDTH; x++) {
      const nx = x / (WIDTH - 1);
      const idx = y * WIDTH + x;
      const h = H[idx];
      const ray = rayMap[idx];

      const nrmX = normals[idx * 3];
      const nrmY = normals[idx * 3 + 1];
      const nrmZ = normals[idx * 3 + 2];
      const slope = 1.0 - nrmZ;

      const regolithVar = n1.fbm(nx * 24, ny * 24, 2) * 0.5 + 0.5;
      let cr = lerp(114, 150, regolithVar);
      let cg = lerp(109, 143, regolithVar);
      let cb = lerp(104, 136, regolithVar);

      const meltMask = clamp01(1.0 - smoothstep(0.20, 0.28, h)) * (1.0 - smoothstep(0.04, 0.16, slope));
      cr = lerp(cr, 78, meltMask * 0.72);
      cg = lerp(cg, 79, meltMask * 0.72);
      cb = lerp(cb, 86, meltMask * 0.68);

      const scarpMask = smoothstep(0.08, 0.34, slope);
      cr = lerp(cr, 188, scarpMask * 0.52);
      cg = lerp(cg, 171, scarpMask * 0.49);
      cb = lerp(cb, 153, scarpMask * 0.45);

      cr = lerp(cr, 222, clamp01(ray) * 0.65);
      cg = lerp(cg, 216, clamp01(ray) * 0.65);
      cb = lerp(cb, 207, clamp01(ray) * 0.65);

      const ndotl = Math.max(0, nrmX * lx + nrmY * ly + nrmZ * lz);
      const shadow = ndotl > 0.005 ? traceHeightShadow(H, WIDTH, HEIGHT, x, y, dirX, dirY, dzPerPixel, 12, 130) : 0.0;
      const occ = ao[idx];

      const lunarReflect = (ndotl / (ndotl + Math.max(0.18, nrmZ) * 0.55)) * 1.44;
      // Subtle crater-bowl sunlit wall bounce + orbital earthshine so shadowed terraces remain legible
      const bounce = (0.14 + 0.08 * (1.0 - nrmZ)) * occ;

      const light = bounce + lunarReflect * shadow;
      rgb[idx * 3] = clamp(Math.round(cr * light * 1.03), 0, 255);
      rgb[idx * 3 + 1] = clamp(Math.round(cg * light * 1.01), 0, 255);
      rgb[idx * 3 + 2] = clamp(Math.round(cb * light * 0.99), 0, 255);
    }
  }

  return encodeRGBPNG(WIDTH, HEIGHT, rgb);
}

// ============================================================================
// SCENE 3: Stepped Architectural Amphitheater (stepped-amphitheater.png)
// ============================================================================

function generateSteppedAmphitheater() {
  const n1 = createNoise2D(161803);
  const n2 = createNoise2D(414213);
  const H = new Float32Array(WIDTH * HEIGHT);
  const matId = new Uint8Array(WIDTH * HEIGHT);

  const columns = [];
  const numSlots = 32;
  const colRingR = 0.562;
  for (let i = 0; i < numSlots; i++) {
    if (i % 8 === 0) continue;
    const ang = (i / numSlots) * Math.PI * 2;
    columns.push({
      x: Math.cos(ang) * colRingR,
      y: Math.sin(ang) * colRingR,
      ang,
      ca: Math.cos(ang),
      sa: Math.sin(ang),
    });
  }

  // Scale scene by 1.32 so the ENTIRE circular peristyle colonnade & exterior crepidoma sit cleanly inside the 4:3 frame!
  const sceneScale = 1.32;

  for (let y = 0; y < HEIGHT; y++) {
    const ny = y / (HEIGHT - 1);
    const ay = (ny - 0.5) * 1.06 * sceneScale;
    for (let x = 0; x < WIDTH; x++) {
      const nx = x / (WIDTH - 1);
      const ax = (nx - 0.5) * ASPECT * sceneScale;
      const idx = y * WIDTH + x;

      const r = Math.sqrt(ax * ax + ay * ay);
      let theta = Math.atan2(ay, ax);
      if (theta < 0) theta += Math.PI * 2;

      const quadAngle = Math.abs(((theta + Math.PI / 4) % (Math.PI / 2)) - Math.PI / 4);
      const portalArcDist = quadAngle * r;
      const inAxialPortal = portalArcDist < 0.028 && r >= 0.142 && r <= 0.638;

      const sector12 = theta / (Math.PI / 6);
      const dStair12 = Math.abs(sector12 - Math.floor(sector12) - 0.5) * (Math.PI / 6) * r;

      const sector24 = theta / (Math.PI / 12);
      const dStair24 = Math.abs(sector24 - Math.floor(sector24) - 0.5) * (Math.PI / 12) * r;

      let h = 0.72;
      let mat = 5;

      if (r < 0.142) {
        mat = 0;
        h = 0.075;
        if (r < 0.022) {
          h = 0.165;
          mat = 4;
        } else if (r < 0.036) {
          h = 0.112;
          mat = 3;
        } else if (Math.abs(r - 0.092) < 0.0035 || Math.abs(r - 0.132) < 0.003) {
          h = 0.064;
        }
      } else if (inAxialPortal) {
        mat = 2;
        const tPortal = clamp01((r - 0.142) / (0.638 - 0.142));
        const nSteps = 26;
        const sf = tPortal * nSteps;
        const stepH = (Math.floor(sf) + smoothstep(0.0, 0.16, sf - Math.floor(sf))) / nSteps;
        h = lerp(0.078, 0.74, stepH);
      } else if (r < 0.156) {
        mat = 3;
        h = lerp(0.075, 0.195, smoothstep(0.142, 0.146, r));
      } else if (r < 0.328) {
        const t = (r - 0.156) / (0.328 - 0.156);
        if (dStair12 < 0.0135) {
          mat = 2;
          const nSteps = 20;
          const sf = t * nSteps;
          const sIdx = Math.floor(sf);
          const stepVal = (sIdx + smoothstep(0.0, 0.18, sf - sIdx)) / nSteps;
          h = lerp(0.175, 0.505, stepVal) - 0.016;
        } else {
          mat = 1;
          const nTiers = 10;
          const tf = t * nTiers;
          const tIdx = Math.floor(tf);
          const tFrac = tf - tIdx;
          const riser = smoothstep(0.0, 0.13, tFrac);
          const lip = tFrac > 0.13 && tFrac < 0.25 ? 0.005 : 0.0;
          h = lerp(0.18, 0.51, (tIdx + riser) / nTiers) + lip;
        }
      } else if (r < 0.368) {
        mat = 3;
        h = r < 0.356 ? 0.518 : (dStair24 < 0.014 ? 0.525 : 0.572);
      } else if (r < 0.524) {
        const t = (r - 0.368) / (0.524 - 0.368);
        if (dStair24 < 0.013) {
          mat = 2;
          const nSteps = 18;
          const sf = t * nSteps;
          const sIdx = Math.floor(sf);
          const stepVal = (sIdx + smoothstep(0.0, 0.18, sf - sIdx)) / nSteps;
          h = lerp(0.555, 0.845, stepVal) - 0.016;
        } else {
          mat = 1;
          const nTiers = 9;
          const tf = t * nTiers;
          const tIdx = Math.floor(tf);
          const tFrac = tf - tIdx;
          const riser = smoothstep(0.0, 0.14, tFrac);
          const lip = tFrac > 0.14 && tFrac < 0.26 ? 0.005 : 0.0;
          h = lerp(0.56, 0.85, (tIdx + riser) / nTiers) + lip;
        }
      } else if (r < 0.606) {
        mat = 3;
        h = 0.868;
        if (Math.abs(portalArcDist - 0.041) < 0.013 && Math.abs(r - colRingR) < 0.022) {
          h = 0.992;
          mat = 4;
        }
      } else if (r < 0.638) {
        mat = 2;
        const tExt = (r - 0.606) / (0.638 - 0.606);
        const nSteps = 3;
        const sf = tExt * nSteps;
        const sIdx = Math.floor(sf);
        const drop = (sIdx + smoothstep(0.0, 0.22, sf - sIdx)) / nSteps;
        h = lerp(0.868, 0.74, drop);
      } else {
        mat = 5;
        const outerUndulation = 0.018 * n1.fbm(ax * 4.5, ay * 4.5, 3) * smoothstep(0.64, 0.85, r);
        h = 0.738 + outerUndulation;
      }

      if (r > 0.532 && r < 0.592 && !inAxialPortal) {
        for (let c = 0; c < columns.length; c++) {
          const col = columns[c];
          const cdx = ax - col.x;
          if (cdx > 0.026 || cdx < -0.026) continue;
          const cdy = ay - col.y;
          if (cdy > 0.026 || cdy < -0.026) continue;
          const localR = cdx * col.ca + cdy * col.sa;
          const localT = -cdx * col.sa + cdy * col.ca;

          const boxDist = Math.max(Math.abs(localR), Math.abs(localT));
          if (boxDist < 0.021) {
            if (0.902 > h) h = 0.902;
            mat = 4;
            const cylR = Math.hypot(cdx, cdy);
            if (cylR < 0.0158) {
              const cAng = Math.atan2(cdy, cdx);
              const flute = 0.0028 * Math.cos(cAng * 16);
              const dome = Math.sqrt(Math.max(0, 1.0 - (cylR / 0.0158) * (cylR / 0.0158))) * 0.014;
              h = 0.978 + dome + (cylR > 0.011 ? flute : 0);
              mat = 4;
            }
            break;
          }
        }
      }

      const blockArc = Math.floor(theta * 24 + Math.floor(r * 45) * 0.5);
      const jointA = Math.abs((theta * 24 + Math.floor(r * 45) * 0.5) - blockArc - 0.5);
      if (mat !== 4 && jointA > 0.465) {
        h -= 0.0045;
      }
      const microStone = 0.0038 * n2.fbm(ax * 58.0, ay * 58.0, 2);
      H[idx] = clamp01(h + microStone);
      matId[idx] = mat;
    }
  }

  const worldScale = 0.25;
  const { normals, ao } = computeHeightfieldNormalsAndAO(H, WIDTH, HEIGHT, worldScale);

  let lx = -0.68, ly = -0.45, lz = 0.58;
  const lLen = Math.hypot(lx, ly, lz);
  lx /= lLen; ly /= lLen; lz /= lLen;
  const horizLen = Math.hypot(lx, ly);
  const dirX = lx / horizLen;
  const dirY = ly / horizLen;
  const dzPerPixel = (lz / horizLen) / (WIDTH * worldScale);

  const rgb = new Uint8Array(WIDTH * HEIGHT * 3);

  for (let y = 0; y < HEIGHT; y++) {
    const ny = y / (HEIGHT - 1);
    const ay = (ny - 0.5) * 1.06 * sceneScale;
    for (let x = 0; x < WIDTH; x++) {
      const nx = x / (WIDTH - 1);
      const ax = (nx - 0.5) * ASPECT * sceneScale;
      const idx = y * WIDTH + x;
      const mat = matId[idx];

      const r = Math.sqrt(ax * ax + ay * ay);
      let theta = Math.atan2(ay, ax);
      if (theta < 0) theta += Math.PI * 2;

      const nrmX = normals[idx * 3];
      const nrmY = normals[idx * 3 + 1];
      const nrmZ = normals[idx * 3 + 2];

      const ringIdx = (r * 52) | 0;
      const segIdx = (theta * 24 + (ringIdx & 1) * 0.5) | 0;
      const blockHash = Math.sin(ringIdx * 127.1 + segIdx * 311.7) * 43758.5453;
      const blockTone = (blockHash - Math.floor(blockHash)) - 0.5;

      const grain = clamp01(n1.noise(nx * 55, ny * 55) * 0.72 + 0.5);
      let cr = lerp(196, 224, grain) + blockTone * 14;
      let cg = lerp(178, 206, grain) + blockTone * 12;
      let cb = lerp(149, 176, grain) + blockTone * 10;

      if (mat === 0) {
        const radialSpoke = Math.abs(Math.sin(theta * 16));
        const ringBand = Math.sin(r * 190);
        if (r > 0.036 && r < 0.090) {
          const checker = ((((theta * 8) | 0) + ((r * 55) | 0)) & 1) === 0;
          cr = checker ? 214 : 168;
          cg = checker ? 196 : 146;
          cb = checker ? 168 : 124;
        }
        if (radialSpoke < 0.045 || Math.abs(ringBand) > 0.96) {
          cr *= 0.84; cg *= 0.83; cb *= 0.82;
        }
      } else if (mat === 2) {
        cr *= 0.91; cg *= 0.90; cb *= 0.88;
      } else if (mat === 4) {
        cr = lerp(224, 240, grain);
        cg = lerp(212, 228, grain);
        cb = lerp(190, 206, grain);
      } else if (mat === 5) {
        const gx = Math.abs(((ax * 16) % 1 + 1) % 1 - 0.5);
        const gy = Math.abs(((ay * 16 + Math.floor(ax * 16) * 0.5) % 1 + 1) % 1 - 0.5);
        if (gx > 0.455 || gy > 0.455) {
          cr *= 0.78; cg *= 0.77; cb *= 0.74;
        }
        const patina = smoothstep(0.66, 0.88, r) * clamp01(n2.fbm(nx * 28, ny * 28, 2) + 0.35);
        cr = lerp(cr, 118, patina * 0.48);
        cg = lerp(cg, 124, patina * 0.45);
        cb = lerp(cb, 86, patina * 0.48);
      }

      const occ = ao[idx];
      const crevice = clamp01(1.0 - occ);
      cr = lerp(cr, 134, crevice * 0.38);
      cg = lerp(cg, 108, crevice * 0.42);
      cb = lerp(cb, 82, crevice * 0.45);

      const ndotl = Math.max(0, nrmX * lx + nrmY * ly + nrmZ * lz);
      const shadow = ndotl > 0.01 ? traceHeightShadow(H, WIDTH, HEIGHT, x, y, dirX, dirY, dzPerPixel, 12, 125) : 0.0;

      const skyFill = (0.5 + 0.5 * nrmZ) * occ;
      const limestoneBounce = (1.0 - nrmZ * 0.6) * occ;

      const ambR = 0.23 * skyFill + 0.20 * limestoneBounce;
      const ambG = 0.26 * skyFill + 0.17 * limestoneBounce;
      const ambB = 0.34 * skyFill + 0.12 * limestoneBounce;

      rgb[idx * 3] = clamp(Math.round(cr * (ambR + 1.14 * ndotl * shadow)), 0, 255);
      rgb[idx * 3 + 1] = clamp(Math.round(cg * (ambG + 1.07 * ndotl * shadow)), 0, 255);
      rgb[idx * 3 + 2] = clamp(Math.round(cb * (ambB + 0.96 * ndotl * shadow)), 0, 255);
    }
  }

  return encodeRGBPNG(WIDTH, HEIGHT, rgb);
}

// ============================================================================
// SCENE 4: Specular Water & Mirror Reflection — Failure Case #1
// (failure-specular-mirror.png)
// ============================================================================

function generateFailureSpecularMirror() {
  const n1 = createNoise2D(577215);
  const n2 = createNoise2D(867530);

  // Pre-render a crisp ray-lit 3D alpine mountain & sky panorama buffer (WIDTH x PANO_H)
  // Row 0 = high zenith sky, Row (PANO_H - 1) = alpine shoreline water level!
  const PANO_H = 340;
  const panoRGB = new Uint8Array(WIDTH * PANO_H * 3);

  for (let x = 0; x < WIDTH; x++) {
    const u = x / (WIDTH - 1);

    // Layer 1: Towering distant snow-clad main Dolomite/Chamonix summit massif
    const mainEnv =
      0.26 +
      0.34 * Math.exp(-Math.pow((u - 0.32) / 0.14, 2)) +
      0.39 * Math.exp(-Math.pow((u - 0.68) / 0.15, 2)) +
      0.19 * Math.exp(-Math.pow((u - 0.11) / 0.09, 2)) +
      0.18 * Math.exp(-Math.pow((u - 0.89) / 0.09, 2));
    const mainPeakH = clamp(
      mainEnv + 0.15 * n1.ridged(u * 6.4 + 1.1, 0.4, 4) + 0.05 * n2.ridged(u * 17.5, 1.3, 3) - 0.06,
      0.12,
      0.82,
    );

    // Layer 2: Continuous lower dark granite & pine foothill ridge (smooth across entire horizon!)
    const midEnv =
      0.11 +
      0.09 * Math.exp(-Math.pow((u - 0.49) / 0.21, 2)) +
      0.07 * Math.exp(-Math.pow((u - 0.18) / 0.13, 2)) +
      0.06 * Math.exp(-Math.pow((u - 0.82) / 0.13, 2));
    const midPeakH = clamp(
      midEnv + 0.06 * n2.ridged(u * 9.5 + 3.7, 2.2, 3) - 0.02,
      0.05,
      0.27,
    );

    const shoreH = 0.032 + 0.014 * n1.fbm(u * 16.0, 4.5, 3);

    for (let py = 0; py < PANO_H; py++) {
      const vUp = 1.0 - py / (PANO_H - 1);
      const pIdx = (py * WIDTH + x) * 3;

      if (vUp < shoreH) {
        const lit = clamp01(0.5 + n2.noise(u * 48, vUp * 90));
        let r = lerp(24, 48, lit);
        let g = lerp(32, 58, lit);
        let b = lerp(32, 52, lit);
        if (vUp < 0.010) {
          r = lerp(r, 146, 0.65);
          g = lerp(g, 140, 0.65);
          b = lerp(b, 132, 0.65);
        }
        panoRGB[pIdx] = r;
        panoRGB[pIdx + 1] = g;
        panoRGB[pIdx + 2] = b;
        continue;
      }

      if (vUp < midPeakH) {
        const distFromRidge = midPeakH - vUp;
        const spurDrift = Math.sin(u * 10.0 + 0.6) * distFromRidge * 2.4;
        const spurX = u * 11.0 + spurDrift;
        const hL = n2.ridged(spurX - 0.018, vUp * 14.0, 3);
        const hR = n2.ridged(spurX + 0.018, vUp * 14.0, 3);
        const hU = n2.ridged(spurX, (vUp + 0.008) * 14.0, 3);
        const ridgeTex = (hL + hR) * 0.5;

        const nx = (hL - hR) * 8.5;
        const ny = (ridgeTex - hU) * 5.0;
        const inv = 1.0 / Math.sqrt(nx * nx + ny * ny + 1.0);
        const ndotl = clamp01((nx * 0.78 + ny * 0.35 + 0.48) * inv);
        const sunMask = smoothstep(0.18, 0.58, ndotl);

        const snowPatch = smoothstep(0.72, 0.88, ridgeTex + (1.0 - distFromRidge * 4.0) * 0.28);
        let r = lerp(36, 118, sunMask);
        let g = lerp(46, 116, sunMask);
        let b = lerp(62, 112, sunMask);

        r = lerp(r, lerp(112, 232, sunMask), snowPatch * 0.75);
        g = lerp(g, lerp(138, 236, sunMask), snowPatch * 0.75);
        b = lerp(b, lerp(180, 242, sunMask), snowPatch * 0.75);

        panoRGB[pIdx] = clamp(Math.round(r), 0, 255);
        panoRGB[pIdx + 1] = clamp(Math.round(g), 0, 255);
        panoRGB[pIdx + 2] = clamp(Math.round(b), 0, 255);
        continue;
      }

      if (vUp <= mainPeakH) {
        const dCrest = mainPeakH - vUp;
        const slopeDrift = Math.sin(u * 14.0) * dCrest * 1.8;
        const rx = (u + slopeDrift * 0.12) * 9.5;
        const ry = vUp * 10.5;

        const hC = n1.ridged(rx, ry, 4) * 0.75 + 0.25 * n2.ridged(rx * 2.4, ry * 2.4, 2);
        const hR = n1.ridged(rx + 0.022, ry, 4) * 0.75 + 0.25 * n2.ridged((rx + 0.022) * 2.4, ry * 2.4, 2);
        const hU = n1.ridged(rx, ry + 0.022, 4) * 0.75 + 0.25 * n2.ridged(rx * 2.4, (ry + 0.022) * 2.4, 2);

        const macroSlope = ((u - 0.32) * Math.exp(-Math.pow((u - 0.32) / 0.14, 2)) +
          (u - 0.68) * Math.exp(-Math.pow((u - 0.68) / 0.15, 2))) * 6.5;

        const nx = (hC - hR) * 12.5 - macroSlope;
        const ny = (hC - hU) * 7.5 + 0.35;
        const inv = 1.0 / Math.sqrt(nx * nx + ny * ny + 1.0);

        const ndotl = clamp01((nx * 0.84 + ny * 0.32 + 0.43) * inv);
        const sunLit = smoothstep(0.16, 0.52, ndotl);

        const steepness = Math.abs(nx * inv);
        const altitude = clamp01((vUp - 0.16) / 0.52);
        const snowAccum = clamp01(altitude * 0.78 + hC * 0.48 - steepness * 0.52 + (1.0 - dCrest * 2.2) * 0.22);
        const isSnow = smoothstep(0.38, 0.56, snowAccum);

        const rr = lerp(52, 196, sunLit);
        const rg = lerp(66, 182, sunLit);
        const rb = lerp(94, 166, sunLit);

        const sr = lerp(112, 252, sunLit);
        const sg = lerp(144, 250, sunLit);
        const sb = lerp(196, 253, sunLit);

        let r = lerp(rr, sr, isSnow);
        let g = lerp(rg, sg, isSnow);
        let b = lerp(rb, sb, isSnow);

        r = lerp(r, 146, 0.10);
        g = lerp(g, 174, 0.10);
        b = lerp(b, 216, 0.13);

        panoRGB[pIdx] = clamp(Math.round(r), 0, 255);
        panoRGB[pIdx + 1] = clamp(Math.round(g), 0, 255);
        panoRGB[pIdx + 2] = clamp(Math.round(b), 0, 255);
        continue;
      }

      const skyT = clamp01((vUp - 0.10) / 0.88);
      let sr = lerp(152, 28, Math.pow(skyT, 0.75));
      let sg = lerp(192, 68, Math.pow(skyT, 0.80));
      let sb = lerp(232, 138, Math.pow(skyT, 0.86));

      const cloud = n1.fbm(u * 4.5 + vUp * 1.6, vUp * 8.2, 3);
      const wisp = smoothstep(0.18, 0.56, cloud) * smoothstep(0.94, 0.24, vUp);
      sr = lerp(sr, 248, wisp * 0.68);
      sg = lerp(sg, 246, wisp * 0.68);
      sb = lerp(sb, 250, wisp * 0.65);

      panoRGB[pIdx] = clamp(Math.round(sr), 0, 255);
      panoRGB[pIdx + 1] = clamp(Math.round(sg), 0, 255);
      panoRGB[pIdx + 2] = clamp(Math.round(sb), 0, 255);
    }
  }

  function samplePanoBilinear(u, vUp) {
    const fx = clamp01(u) * (WIDTH - 1);
    const fy = (1.0 - clamp01(vUp)) * (PANO_H - 1);
    const ix = Math.min(WIDTH - 2, fx | 0);
    const iy = Math.min(PANO_H - 2, fy | 0);
    const tx = fx - ix;
    const ty = fy - iy;

    const i00 = (iy * WIDTH + ix) * 3;
    const i10 = i00 + 3;
    const i01 = i00 + WIDTH * 3;
    const i11 = i01 + 3;

    const r = lerp(lerp(panoRGB[i00], panoRGB[i10], tx), lerp(panoRGB[i01], panoRGB[i11], tx), ty);
    const g = lerp(lerp(panoRGB[i00 + 1], panoRGB[i10 + 1], tx), lerp(panoRGB[i01 + 1], panoRGB[i11 + 1], tx), ty);
    const b = lerp(lerp(panoRGB[i00 + 2], panoRGB[i10 + 2], tx), lerp(panoRGB[i01 + 2], panoRGB[i11 + 2], tx), ty);
    return [r, g, b];
  }

  const rgb = new Uint8Array(WIDTH * HEIGHT * 3);

  // Top 35% shows the full real upright alpine peaks + sky above rear architectural terrace!
  // Bottom 65% shows the flat machined basalt terrace framing the planar obsidian reflecting basin
  // reflecting the exact mountain summits upside-down!
  const horizonY = 0.345;
  const poolTopY = 0.372;
  const poolBotY = 0.918;

  for (let y = 0; y < HEIGHT; y++) {
    const ny = y / (HEIGHT - 1);
    const idxRow = y * WIDTH;

    if (ny < horizonY) {
      const vUp = ((horizonY - ny) / horizonY) * 0.94;
      for (let x = 0; x < WIDTH; x++) {
        const nx = x / (WIDTH - 1);
        const [r, g, b] = samplePanoBilinear(nx, vUp);
        const p = (idxRow + x) * 3;
        rgb[p] = clamp(Math.round(r), 0, 255);
        rgb[p + 1] = clamp(Math.round(g), 0, 255);
        rgb[p + 2] = clamp(Math.round(b), 0, 255);
      }
      continue;
    }

    const tDepth = clamp01((ny - poolTopY) / (poolBotY - poolTopY));
    const halfSpan = lerp(0.395, 0.458, tDepth);
    const poolLeftX = 0.5 - halfSpan;
    const poolRightX = 0.5 + halfSpan;

    for (let x = 0; x < WIDTH; x++) {
      const nx = x / (WIDTH - 1);
      const p = (idxRow + x) * 3;

      const insidePool =
        ny >= poolTopY &&
        ny <= poolBotY &&
        nx >= poolLeftX &&
        nx <= poolRightX;

      if (!insidePool) {
        const stoneNoise = n1.fbm(nx * 55, ny * 55, 3) * 0.5 + 0.5;
        const microSpeck = n2.noise(nx * 180, ny * 180);

        let br = lerp(48, 70, stoneNoise) + microSpeck * 6;
        let bg = lerp(51, 74, stoneNoise) + microSpeck * 6;
        let bb = lerp(57, 80, stoneNoise) + microSpeck * 7;

        if (ny < poolTopY) {
          if (ny < horizonY + 0.015) {
            br *= 1.35; bg *= 1.33; bb *= 1.30;
            if (Math.abs(((nx * 14) % 1) - 0.5) > 0.488) {
              br *= 0.65; bg *= 0.65; bb *= 0.65;
            }
          } else {
            br *= 0.46; bg *= 0.48; bb *= 0.54;
          }
        } else if (ny > poolBotY) {
          br *= 1.16; bg *= 1.15; bb *= 1.16;
          if (ny < poolBotY + 0.008 && nx >= poolLeftX - 0.015 && nx <= poolRightX + 0.015) {
            br += 44; bg += 44; bb += 46;
          }
          if (Math.abs(((nx * 10) % 1) - 0.5) > 0.49) {
            br *= 0.62; bg *= 0.62; bb *= 0.64;
          }
        } else {
          const distInner = nx < 0.5 ? poolLeftX - nx : nx - poolRightX;
          if (distInner < 0.007) {
            const sunBevel = nx < 0.5 ? 0.54 : 1.36;
            br *= sunBevel; bg *= sunBevel; bb *= sunBevel;
          } else {
            br *= 1.12; bg *= 1.12; bb *= 1.14;
          }
          if (Math.abs(((ny * 12) % 1) - 0.5) > 0.488) {
            br *= 0.64; bg *= 0.64; bb *= 0.65;
          }
        }

        rgb[p] = clamp(Math.round(br), 0, 255);
        rgb[p + 1] = clamp(Math.round(bg), 0, 255);
        rgb[p + 2] = clamp(Math.round(bb), 0, 255);
        continue;
      }

      // Flat specular obsidian mirror plane reflecting the entire towering mountain range upside-down!
      const dTop = ny - poolTopY;
      const dBot = poolBotY - ny;
      const dLeft = nx - poolLeftX;
      const dRight = poolRightX - nx;
      const dEdge = Math.min(dTop, dBot, dLeft, dRight);

      const freqY = 240.0 / (0.35 + tDepth);
      let ripU = 0.0012 * Math.sin(ny * freqY + n1.noise(nx * 12, ny * 22) * 3.2);
      let ripV = 0.0015 * Math.cos(ny * freqY * 1.15 + nx * 18.0);

      // Subtle concentric planar capillary droplet rings proving flat water surface
      const r1 = Math.hypot(nx - 0.34, (ny - 0.62) * 1.9);
      if (r1 < 0.09 && r1 > 0.004) {
        const wave1 = Math.sin(r1 * 290.0) * Math.exp(-r1 * 36.0) * 0.0042;
        ripU += ((nx - 0.34) / r1) * wave1;
        ripV += (((ny - 0.62) * 1.9) / r1) * wave1;
      }
      const r2 = Math.hypot(nx - 0.69, (ny - 0.76) * 1.8);
      if (r2 < 0.08 && r2 > 0.004) {
        const wave2 = Math.sin(r2 * 310.0) * Math.exp(-r2 * 40.0) * 0.0036;
        ripU += ((nx - 0.69) / r2) * wave2;
        ripV += (((ny - 0.76) * 1.8) / r2) * wave2;
      }

      const reflU = clamp01(0.5 + (nx - 0.5) / (halfSpan / 0.41) + ripU);
      const reflVUp = clamp01((dTop / (poolBotY - poolTopY)) * 0.96 + ripV);

      const [vr, vg, vb] = samplePanoBilinear(reflU, reflVUp);

      const fresnel = lerp(0.78, 0.95, Math.pow(tDepth, 0.72));
      const rimShelf = 1.0 - smoothstep(0.0, 0.020, dEdge);
      const meniscusShadow = smoothstep(0.0, 0.006, dEdge);

      let wr = lerp(12, vr * 0.98, fresnel);
      let wg = lerp(18, vg * 0.99, fresnel);
      let wb = lerp(24, vb * 1.01, fresnel);

      wr = lerp(wr, 28, rimShelf * 0.32) * lerp(0.60, 1.0, meniscusShadow);
      wg = lerp(wg, 34, rimShelf * 0.32) * lerp(0.62, 1.0, meniscusShadow);
      wb = lerp(wb, 38, rimShelf * 0.32) * lerp(0.66, 1.0, meniscusShadow);

      const glint = clamp01((ripU + ripV) * 185.0);
      wr += glint * 24;
      wg += glint * 26;
      wb += glint * 28;

      rgb[p] = clamp(Math.round(wr), 0, 255);
      rgb[p + 1] = clamp(Math.round(wg), 0, 255);
      rgb[p + 2] = clamp(Math.round(wb), 0, 255);
    }
  }

  return encodeRGBPNG(WIDTH, HEIGHT, rgb);
}

// ============================================================================
// SCENE 5: Escher / Isometric Ambiguous Linework — Failure Case #2
// (failure-escher-isometric.png)
// ============================================================================

function generateFailureEscherIsometric() {
  const rand = mulberry32(20261207);
  const rgb = new Uint8Array(WIDTH * HEIGHT * 3);

  const INK = [18, 21, 30];
  const PAPER = [244, 241, 234];
  const GRID = [208, 203, 193];
  const COS30 = Math.cos(Math.PI / 6);
  const SIN30 = 0.5;
  const gridSpacing = 28;
  const xStep = gridSpacing * COS30;

  // Single-pass archival vellum paper + analytical anti-aliased 30-degree isometric drafting grid
  for (let py = 0; py < HEIGHT; py++) {
    for (let px = 0; px < WIDTH; px++) {
      const i = (py * WIDTH + px) * 3;
      const grain = ((rand() - 0.5) * 5) | 0;
      let r = 241 + grain;
      let g = 238 + grain;
      let b = 230 + grain;

      if (px > 24 && px < WIDTH - 24 && py > 24 && py < HEIGHT - 24) {
        const dx = px - 400;
        const dy = py - 300;
        // Distance to vertical grid lines
        const fx = Math.abs((((dx / xStep) % 1) + 1.5) % 1 - 0.5) * xStep;
        // Distance to +30 and -30 deg isometric grid lines (normal = (+/-SIN30, COS30))
        const p1 = dx * SIN30 + dy * COS30;
        const p2 = -dx * SIN30 + dy * COS30;
        const dIso = gridSpacing * COS30;
        const f1 = Math.abs((((p1 / dIso) % 1) + 1.5) % 1 - 0.5) * dIso;
        const f2 = Math.abs((((p2 / dIso) % 1) + 1.5) % 1 - 0.5) * dIso;
        const minDist = Math.min(fx, f1, f2);
        if (minDist < 0.85) {
          const cov = (0.85 - minDist) * 0.55;
          r = Math.round(r * (1 - cov) + GRID[0] * cov);
          g = Math.round(g * (1 - cov) + GRID[1] * cov);
          b = Math.round(b * (1 - cov) + GRID[2] * cov);
        }
      }

      rgb[i] = r;
      rgb[i + 1] = g;
      rgb[i + 2] = b;
    }
  }

  function blendPixel(px, py, cr, cg, cb, alpha) {
    if (px < 0 || px >= WIDTH || py < 0 || py >= HEIGHT || alpha <= 0) return;
    const a = alpha > 1 ? 1 : alpha;
    const idx = (py * WIDTH + px) * 3;
    rgb[idx] = Math.round(rgb[idx] * (1 - a) + cr * a);
    rgb[idx + 1] = Math.round(rgb[idx + 1] * (1 - a) + cg * a);
    rgb[idx + 2] = Math.round(rgb[idx + 2] * (1 - a) + cb * a);
  }

  function drawLine(x0, y0, x1, y1, widthPx, color, alphaScale = 1.0) {
    const [cr, cg, cb] = color;
    const halfW = widthPx * 0.5;
    const pad = Math.ceil(halfW + 1.5);
    const minX = Math.max(0, Math.floor(Math.min(x0, x1) - pad));
    const maxX = Math.min(WIDTH - 1, Math.ceil(Math.max(x0, x1) + pad));
    const minY = Math.max(0, Math.floor(Math.min(y0, y1) - pad));
    const maxY = Math.min(HEIGHT - 1, Math.ceil(Math.max(y0, y1) + pad));

    const vx = x1 - x0;
    const vy = y1 - y0;
    const lenSq = vx * vx + vy * vy || 1e-6;

    for (let py = minY; py <= maxY; py++) {
      const cy = py + 0.5;
      for (let px = minX; px <= maxX; px++) {
        const cx = px + 0.5;
        let t = ((cx - x0) * vx + (cy - y0) * vy) / lenSq;
        t = t < 0 ? 0 : t > 1 ? 1 : t;
        const dx = cx - (x0 + t * vx);
        const dy = cy - (y0 + t * vy);
        const dist = Math.sqrt(dx * dx + dy * dy);
        const cov = clamp01(halfW + 0.65 - dist);
        if (cov > 0) {
          blendPixel(px, py, cr, cg, cb, cov * alphaScale);
        }
      }
    }
  }

  function fillPolygon(pts, color, hatchMode = 'none') {
    const [cr, cg, cb] = color;
    let minX = WIDTH, maxX = 0, minY = HEIGHT, maxY = 0;
    for (const [x, y] of pts) {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    minX = Math.max(0, Math.floor(minX - 1));
    maxX = Math.min(WIDTH - 1, Math.ceil(maxX + 1));
    minY = Math.max(0, Math.floor(minY - 1));
    maxY = Math.min(HEIGHT - 1, Math.ceil(maxY + 1));

    const subOffsets = [
      [0.25, 0.25],
      [0.75, 0.25],
      [0.25, 0.75],
      [0.75, 0.75],
    ];

    for (let py = minY; py <= maxY; py++) {
      for (let px = minX; px <= maxX; px++) {
        let insideCount = 0;
        for (let s = 0; s < 4; s++) {
          const sx = px + subOffsets[s][0];
          const sy = py + subOffsets[s][1];
          let inside = false;
          for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
            const xi = pts[i][0], yi = pts[i][1];
            const xj = pts[j][0], yj = pts[j][1];
            if ((yi > sy) !== (yj > sy) && sx < ((xj - xi) * (sy - yi)) / (yj - yi) + xi) {
              inside = !inside;
            }
          }
          if (inside) insideCount++;
        }

        if (insideCount > 0) {
          let pr = cr, pg = cg, pb = cb;
          if (hatchMode === 'iso-left') {
            const phase = Math.abs(((px * 0.5 + py * 0.866) % 5.5 + 5.5) % 5.5 - 2.75);
            if (phase < 0.42) { pr = 52; pg = 56; pb = 68; }
          } else if (hatchMode === 'iso-right') {
            const phase = Math.abs(((-px * 0.5 + py * 0.866) % 4.5 + 4.5) % 4.5 - 2.25);
            if (phase < 0.46) { pr = 44; pg = 48; pb = 60; }
          } else if (hatchMode === 'riser-dense') {
            const phase = Math.abs((py % 3.6 + 3.6) % 3.6 - 1.8);
            const phase2 = Math.abs(((px * 0.5 - py * 0.866) % 4.2 + 4.2) % 4.2 - 2.1);
            if (phase < 0.44 || phase2 < 0.36) { pr = 36; pg = 40; pb = 52; }
          }
          blendPixel(px, py, pr, pg, pb, insideCount * 0.25);
        }
      }
    }
  }

  function makeProjector(originX, originY, scale) {
    return function (X, Y, Z) {
      return [
        originX + (X - Y) * COS30 * scale,
        originY + ((X + Y) * SIN30 - Z) * scale,
      ];
    };
  }

  function drawIsoBox(proj, x0, y0, z0, x1, y1, z1, opts = {}) {
    const strokeW = opts.strokeW ?? 1.6;
    const topPts = [
      proj(x0, y0, z1),
      proj(x1, y0, z1),
      proj(x1, y1, z1),
      proj(x0, y1, z1),
    ];
    const rightPts = [
      proj(x1, y0, z1),
      proj(x1, y1, z1),
      proj(x1, y1, z0),
      proj(x1, y0, z0),
    ];
    const leftPts = [
      proj(x0, y1, z1),
      proj(x1, y1, z1),
      proj(x1, y1, z0),
      proj(x0, y1, z0),
    ];

    fillPolygon(leftPts, PAPER, opts.leftHatch ?? 'iso-left');
    fillPolygon(rightPts, PAPER, opts.rightHatch ?? 'iso-right');
    fillPolygon(topPts, PAPER, opts.topHatch ?? 'none');

    const edges = [
      [topPts[0], topPts[1]],
      [topPts[1], topPts[2]],
      [topPts[2], topPts[3]],
      [topPts[3], topPts[0]],
      [leftPts[0], leftPts[3]],
      [leftPts[1], leftPts[2]],
      [leftPts[3], leftPts[2]],
      [rightPts[0], rightPts[3]],
      [rightPts[3], rightPts[2]],
    ];
    for (const [pA, pB] of edges) {
      drawLine(pA[0], pA[1], pB[0], pB[1], strokeW, INK, 1.0);
    }
  }

  // Monumental 16-Step Closed-Loop Penrose Impossible Staircase (exact isometric null-space K=4.0!)
  const stairProj = makeProjector(400, 178, 25.5);
  const baseDrop = 3.2;

  const blocks = [
    { id: 'L0',   x0: 0.0, x1: 2.0,  y0: 0.0, y1: 2.0,  z1: 0.00, z0: -baseDrop },
    { id: 'F1_1', x0: 2.0, x1: 3.9,  y0: 0.0, y1: 2.0,  z1: 0.25, z0: 0.25 - baseDrop },
    { id: 'F1_2', x0: 3.9, x1: 5.8,  y0: 0.0, y1: 2.0,  z1: 0.50, z0: 0.50 - baseDrop },
    { id: 'F1_3', x0: 5.8, x1: 7.7,  y0: 0.0, y1: 2.0,  z1: 0.75, z0: 0.75 - baseDrop },
    { id: 'F1_4', x0: 7.7, x1: 9.6,  y0: 0.0, y1: 2.0,  z1: 1.00, z0: 1.00 - baseDrop },
    { id: 'L1',   x0: 9.6, x1: 11.6, y0: 0.0, y1: 2.0,  z1: 1.25, z0: 1.25 - baseDrop },
    { id: 'F4_2', x0: 4.0, x1: 6.0,  y0: 6.0, y1: 7.8,  z1: 3.75, z0: 3.75 - baseDrop },
    { id: 'F4_1', x0: 4.0, x1: 6.0,  y0: 7.8, y1: 9.6,  z1: 3.50, z0: 3.50 - baseDrop },
    { id: 'L3',   x0: 4.0, x1: 6.0,  y0: 9.6, y1: 11.6, z1: 3.25, z0: 3.25 - baseDrop },
    { id: 'F3_2', x0: 6.0, x1: 7.8,  y0: 9.6, y1: 11.6, z1: 3.00, z0: 3.00 - baseDrop },
    { id: 'F3_1', x0: 7.8, x1: 9.6,  y0: 9.6, y1: 11.6, z1: 2.75, z0: 2.75 - baseDrop },
    { id: 'F2_1', x0: 9.6, x1: 11.6, y0: 2.0, y1: 3.9,  z1: 1.50, z0: 1.50 - baseDrop },
    { id: 'F2_2', x0: 9.6, x1: 11.6, y0: 3.9, y1: 5.8,  z1: 1.75, z0: 1.75 - baseDrop },
    { id: 'F2_3', x0: 9.6, x1: 11.6, y0: 5.8, y1: 7.7,  z1: 2.00, z0: 2.00 - baseDrop },
    { id: 'F2_4', x0: 9.6, x1: 11.6, y0: 7.7, y1: 9.6,  z1: 2.25, z0: 2.25 - baseDrop },
    { id: 'L2',   x0: 9.6, x1: 11.6, y0: 9.6, y1: 11.6, z1: 2.50, z0: 2.50 - baseDrop },
  ];

  // Draw F4_2 BEFORE L0 so L0's +Y riser cleanly sits 0.25 above F4_2, while F1_1 sits 0.25 above L0!
  const drawOrder = [
    'F4_2', 'L0',
    'F1_1', 'F1_2', 'F1_3', 'F1_4', 'L1',
    'F4_1', 'L3',
    'F3_2', 'F3_1',
    'F2_1', 'F2_2', 'F2_3', 'F2_4',
    'L2',
  ];

  const blockMap = new Map(blocks.map((b) => [b.id, b]));
  for (const id of drawOrder) {
    const b = blockMap.get(id);
    drawIsoBox(stairProj, b.x0, b.y0, b.z0, b.x1, b.y1, b.z1, { strokeW: 1.65 });
  }

  function drawRiserFace(p0, p1, p2, p3) {
    const pts = [p0, p1, p2, p3];
    fillPolygon(pts, PAPER, 'riser-dense');
    for (let i = 0; i < 4; i++) {
      drawLine(pts[i][0], pts[i][1], pts[(i + 1) % 4][0], pts[(i + 1) % 4][1], 1.6, INK);
    }
  }

  // Visible camera-facing step risers on Flight 3 (+X risers) and Flight 4 (+Y risers including L0' = (4,4,4) splice!)
  for (const [xr, zb, zt] of [[9.6, 2.50, 2.75], [7.8, 2.75, 3.00], [6.0, 3.00, 3.25]]) {
    drawRiserFace(stairProj(xr, 9.6, zt), stairProj(xr, 11.6, zt), stairProj(xr, 11.6, zb), stairProj(xr, 9.6, zb));
  }
  for (const [yr, zb, zt] of [[9.6, 3.25, 3.50], [7.8, 3.50, 3.75], [6.0, 3.75, 4.00]]) {
    drawRiserFace(stairProj(4.0, yr, zt), stairProj(6.0, yr, zt), stairProj(6.0, yr, zb), stairProj(4.0, yr, zb));
  }

  // True Trimetric Wireframe Necker Cubes (all 8 vertices distinct — spontaneous convex/concave perceptual flip!)
  function drawTrueNeckerCube(cx, cy, size) {
    function nProj(x, y, z) {
      return [
        cx + (x - 0.5) * size + (y - 0.5) * size * 0.46,
        cy + (0.5 - z) * size + (y - 0.5) * size * 0.36,
      ];
    }
    const v = [
      nProj(0, 0, 0), nProj(1, 0, 0), nProj(1, 1, 0), nProj(0, 1, 0),
      nProj(0, 0, 1), nProj(1, 0, 1), nProj(1, 1, 1), nProj(0, 1, 1),
    ];
    const edges = [
      [0, 1], [1, 2], [2, 3], [3, 0],
      [4, 5], [5, 6], [6, 7], [7, 4],
      [0, 4], [1, 5], [2, 6], [3, 7],
    ];
    for (const [a, b] of edges) {
      drawLine(v[a][0], v[a][1], v[b][0], v[b][1], 1.9, INK, 1.0);
    }
    // Inner coupled Necker hypercube cage
    const s2 = 0.44;
    const o = (1 - s2) * 0.5;
    const iv = [
      nProj(o, o, o), nProj(o + s2, o, o), nProj(o + s2, o + s2, o), nProj(o, o + s2, o),
      nProj(o, o, o + s2), nProj(o + s2, o, o + s2), nProj(o + s2, o + s2, o + s2), nProj(o, o + s2, o + s2),
    ];
    for (const [a, b] of edges) {
      drawLine(iv[a][0], iv[a][1], iv[b][0], iv[b][1], 1.2, INK, 0.9);
    }
    for (let i = 0; i < 8; i++) {
      drawLine(v[i][0], v[i][1], iv[i][0], iv[i][1], 0.9, INK, 0.72);
    }
  }

  // Reversible Rhombic Thiéry Cube Cluster
  function drawBistableCubeCluster(cx, cy, s) {
    const coords = [
      [0, 0],
      [-COS30 * s, -SIN30 * s],
      [COS30 * s, -SIN30 * s],
      [0, s],
    ];
    for (const [ox, oy] of coords) {
      const x = cx + ox;
      const y = cy + oy;
      const top = [
        [x, y - s],
        [x + COS30 * s, y - SIN30 * s],
        [x, y],
        [x - COS30 * s, y - SIN30 * s],
      ];
      const left = [
        [x - COS30 * s, y - SIN30 * s],
        [x, y],
        [x, y + s],
        [x - COS30 * s, y + SIN30 * s],
      ];
      const right = [
        [x, y],
        [x + COS30 * s, y - SIN30 * s],
        [x + COS30 * s, y + SIN30 * s],
        [x, y + s],
      ];
      fillPolygon(top, PAPER, 'none');
      fillPolygon(left, PAPER, 'iso-left');
      fillPolygon(right, PAPER, 'iso-right');
      for (const poly of [top, left, right]) {
        for (let i = 0; i < 4; i++) {
          drawLine(poly[i][0], poly[i][1], poly[(i + 1) % 4][0], poly[(i + 1) % 4][1], 1.5, INK);
        }
      }
    }
  }

  drawTrueNeckerCube(124, 132, 66);
  drawTrueNeckerCube(676, 132, 66);
  drawBistableCubeCluster(128, 462, 34);
  drawBistableCubeCluster(672, 462, 34);

  // Double drafting border & isometric axis triad
  const m1 = 18;
  const m2 = 24;
  drawLine(m1, m1, WIDTH - m1, m1, 1.8, INK);
  drawLine(WIDTH - m1, m1, WIDTH - m1, HEIGHT - m1, 1.8, INK);
  drawLine(WIDTH - m1, HEIGHT - m1, m1, HEIGHT - m1, 1.8, INK);
  drawLine(m1, HEIGHT - m1, m1, m1, 1.8, INK);

  drawLine(m2, m2, WIDTH - m2, m2, 0.85, INK);
  drawLine(WIDTH - m2, m2, WIDTH - m2, HEIGHT - m2, 0.85, INK);
  drawLine(WIDTH - m2, HEIGHT - m2, m2, HEIGHT - m2, 0.85, INK);
  drawLine(m2, HEIGHT - m2, m2, m2, 0.85, INK);

  const triadCx = 400;
  const triadCy = 548;
  drawLine(triadCx, triadCy, triadCx, triadCy - 26, 1.4, INK);
  drawLine(triadCx, triadCy, triadCx + 24 * COS30, triadCy + 24 * SIN30, 1.4, INK);
  drawLine(triadCx, triadCy, triadCx - 24 * COS30, triadCy + 24 * SIN30, 1.4, INK);

  return encodeRGBPNG(WIDTH, HEIGHT, rgb);
}

// ============================================================================
// Main Runner
// ============================================================================

function main() {
  const t0 = Date.now();
  const scriptDir = path.dirname(path.resolve(process.argv[1]));
  const projectRoot = path.resolve(scriptDir, '..');
  const outDir = path.join(projectRoot, 'public', 'specimens');

  fs.mkdirSync(outDir, { recursive: true });

  const jobs = [
    { filename: 'canyon-strata.png', fn: generateCanyonStrata },
    { filename: 'impact-crater.png', fn: generateImpactCrater },
    { filename: 'stepped-amphitheater.png', fn: generateSteppedAmphitheater },
    { filename: 'failure-specular-mirror.png', fn: generateFailureSpecularMirror },
    { filename: 'failure-escher-isometric.png', fn: generateFailureEscherIsometric },
  ];

  for (const job of jobs) {
    const start = Date.now();
    const pngBuffer = job.fn();
    const outPath = path.join(outDir, job.filename);
    fs.writeFileSync(outPath, pngBuffer);
    const ms = Date.now() - start;
    const kb = (pngBuffer.length / 1024).toFixed(1);
    console.log(`[specimens] wrote ${job.filename} (${WIDTH}x${HEIGHT}, ${kb} KB) in ${ms}ms`);
  }

  console.log(`[specimens] all 5 procedural 24-bit RGB PNGs generated in ${Date.now() - t0}ms`);
}

main();
