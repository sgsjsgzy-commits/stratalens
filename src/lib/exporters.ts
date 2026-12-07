import type { DepthTensorResult } from '../types/spatial';

const MAX_STL_COLS = 180;
const MAX_STL_ROWS = 135;

function sanitizeBaseName(specimenId: string): string {
  const cleaned = specimenId.trim().replace(/[^a-zA-Z0-9._-]+/g, '-').replace(/^-+|-+$/g, '');
  return cleaned || 'stratalens-specimen';
}

function triggerBlobDownload(blob: Blob, downloadName: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = downloadName;
  anchor.rel = 'noopener';
  anchor.style.display = 'none';
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  window.setTimeout(() => {
    URL.revokeObjectURL(url);
  }, 1500);
}

function triggerDataUrlDownload(dataUrl: string, downloadName: string): void {
  const anchor = document.createElement('a');
  anchor.href = dataUrl;
  anchor.download = downloadName;
  anchor.rel = 'noopener';
  anchor.style.display = 'none';
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
}

function sampleDepthBilinear(
  data: Float32Array,
  srcW: number,
  srcH: number,
  u: number,
  v: number,
): number {
  const fx = Math.max(0, Math.min(srcW - 1, u * (srcW - 1)));
  const fy = Math.max(0, Math.min(srcH - 1, v * (srcH - 1)));
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(srcW - 1, x0 + 1);
  const y1 = Math.min(srcH - 1, y0 + 1);
  const tx = fx - x0;
  const ty = fy - y0;

  const v00 = data[y0 * srcW + x0] ?? 0;
  const v10 = data[y0 * srcW + x1] ?? 0;
  const v01 = data[y1 * srcW + x0] ?? 0;
  const v11 = data[y1 * srcW + x1] ?? 0;

  const top = v00 + (v10 - v00) * tx;
  const bot = v01 + (v11 - v01) * tx;
  const val = top + (bot - top) * ty;
  if (!Number.isFinite(val)) return 0;
  return val < 0 ? 0 : val > 1 ? 1 : val;
}

function writeSTLTriangle(
  view: DataView,
  byteOffset: number,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  cx: number,
  cy: number,
  cz: number,
): number {
  const ux = bx - ax;
  const uy = by - ay;
  const uz = bz - az;
  const vx = cx - ax;
  const vy = cy - ay;
  const vz = cz - az;

  let nx = uy * vz - uz * vy;
  let ny = uz * vx - ux * vz;
  let nz = ux * vy - uy * vx;
  const len = Math.hypot(nx, ny, nz);
  if (len > 1e-12) {
    nx /= len;
    ny /= len;
    nz /= len;
  } else {
    nx = 0;
    ny = 0;
    nz = 1;
  }

  view.setFloat32(byteOffset, nx, true);
  view.setFloat32(byteOffset + 4, ny, true);
  view.setFloat32(byteOffset + 8, nz, true);

  view.setFloat32(byteOffset + 12, ax, true);
  view.setFloat32(byteOffset + 16, ay, true);
  view.setFloat32(byteOffset + 20, az, true);

  view.setFloat32(byteOffset + 24, bx, true);
  view.setFloat32(byteOffset + 28, by, true);
  view.setFloat32(byteOffset + 32, bz, true);

  view.setFloat32(byteOffset + 36, cx, true);
  view.setFloat32(byteOffset + 40, cy, true);
  view.setFloat32(byteOffset + 44, cz, true);

  view.setUint16(byteOffset + 48, 0, true);
  return byteOffset + 50;
}

export function exportBinarySTL(
  depth: DepthTensorResult,
  reliefScale: number,
  aspectRatio: number,
  filename?: string,
): void {
  const srcW = Math.max(2, Math.floor(depth.width));
  const srcH = Math.max(2, Math.floor(depth.height));
  const safeAspect = Number.isFinite(aspectRatio) && aspectRatio > 0 ? aspectRatio : srcW / srcH;

  let cols: number;
  let rows: number;
  if (safeAspect >= MAX_STL_COLS / MAX_STL_ROWS) {
    cols = Math.max(2, Math.min(MAX_STL_COLS, srcW));
    rows = Math.max(2, Math.min(MAX_STL_ROWS, Math.round(cols / safeAspect)));
  } else {
    rows = Math.max(2, Math.min(MAX_STL_ROWS, srcH));
    cols = Math.max(2, Math.min(MAX_STL_COLS, Math.round(rows * safeAspect)));
  }

  // Physical CAD/slicer dimensions in millimeters (120mm Y-span, proportional X-span, 3mm solid plinth base)
  const physHeight = 120.0;
  const physWidth = physHeight * safeAspect;
  const halfW = physWidth * 0.5;
  const halfH = physHeight * 0.5;
  const plinthThickness = 3.0;
  const clampedRelief = Number.isFinite(reliefScale) ? Math.max(0, reliefScale) : 0.38;
  const zAmplitude = clampedRelief * physHeight * 0.5;

  const gridX = new Float32Array(cols);
  const gridY = new Float32Array(rows);
  const gridZ = new Float32Array(cols * rows);

  for (let c = 0; c < cols; c++) {
    const u = c / (cols - 1);
    gridX[c] = -halfW + u * physWidth;
  }
  for (let r = 0; r < rows; r++) {
    const v = r / (rows - 1);
    // Map top of image (r = 0) to +Y and bottom of image (r = rows - 1) to -Y for right-side-up CAD orientation
    gridY[r] = halfH - v * physHeight;
    for (let c = 0; c < cols; c++) {
      const u = c / (cols - 1);
      const hNorm = sampleDepthBilinear(depth.data, srcW, srcH, u, v);
      gridZ[r * cols + c] = plinthThickness + hNorm * zAmplitude;
    }
  }

  const cellsX = cols - 1;
  const cellsY = rows - 1;
  const topTriangles = cellsX * cellsY * 2;
  const sideWallTriangles = (cellsX * 2 + cellsY * 2) * 2;
  const bottomFanTriangles = cellsX * 2 + cellsY * 2;
  const totalTriangles = topTriangles + sideWallTriangles + bottomFanTriangles;

  const buffer = new ArrayBuffer(84 + totalTriangles * 50);
  const headerBytes = new Uint8Array(buffer, 0, 80);
  // Deliberately avoid starting header with "solid " so CAD/slicer parsers never confuse binary STL with ASCII STL
  const headerText = `STRATALENS BINARY STL // SPECIMEN=${depth.specimenId.slice(0, 24)} // GRID=${cols}x${rows}`;
  for (let i = 0; i < Math.min(80, headerText.length); i++) {
    headerBytes[i] = headerText.charCodeAt(i) & 0x7f;
  }

  const view = new DataView(buffer);
  view.setUint32(80, totalTriangles, true);

  let offset = 84;

  // 1. Displaced relief top surface (+Z outward normals)
  for (let r = 0; r < cellsY; r++) {
    const yTop = gridY[r];
    const yBot = gridY[r + 1];
    const rowTop = r * cols;
    const rowBot = (r + 1) * cols;

    for (let c = 0; c < cellsX; c++) {
      const xL = gridX[c];
      const xR = gridX[c + 1];

      const zTL = gridZ[rowTop + c];
      const zTR = gridZ[rowTop + c + 1];
      const zBL = gridZ[rowBot + c];
      const zBR = gridZ[rowBot + c + 1];

      offset = writeSTLTriangle(view, offset, xL, yTop, zTL, xL, yBot, zBL, xR, yTop, zTR);
      offset = writeSTLTriangle(view, offset, xR, yTop, zTR, xL, yBot, zBL, xR, yBot, zBR);
    }
  }

  // 2. Watertight manifold side walls + bottom baseplate fan (zBase = 0)
  // North edge (r = 0, y = +halfH, outward normal +Y)
  for (let c = 0; c < cellsX; c++) {
    const xL = gridX[c];
    const xR = gridX[c + 1];
    const yN = gridY[0];
    const zL = gridZ[c];
    const zR = gridZ[c + 1];

    offset = writeSTLTriangle(view, offset, xL, yN, zL, xR, yN, zR, xL, yN, 0);
    offset = writeSTLTriangle(view, offset, xR, yN, zR, xR, yN, 0, xL, yN, 0);
    // Bottom plate triangle (-Z outward normal)
    offset = writeSTLTriangle(view, offset, 0, 0, 0, xL, yN, 0, xR, yN, 0);
  }

  // South edge (r = rows - 1, y = -halfH, outward normal -Y)
  const lastRow = (rows - 1) * cols;
  for (let c = 0; c < cellsX; c++) {
    const xL = gridX[c];
    const xR = gridX[c + 1];
    const yS = gridY[rows - 1];
    const zL = gridZ[lastRow + c];
    const zR = gridZ[lastRow + c + 1];

    offset = writeSTLTriangle(view, offset, xR, yS, zR, xL, yS, zL, xR, yS, 0);
    offset = writeSTLTriangle(view, offset, xL, yS, zL, xL, yS, 0, xR, yS, 0);
    offset = writeSTLTriangle(view, offset, 0, 0, 0, xR, yS, 0, xL, yS, 0);
  }

  // West edge (c = 0, x = -halfW, outward normal -X)
  for (let r = 0; r < cellsY; r++) {
    const xW = gridX[0];
    const yT = gridY[r];
    const yB = gridY[r + 1];
    const zT = gridZ[r * cols];
    const zB = gridZ[(r + 1) * cols];

    offset = writeSTLTriangle(view, offset, xW, yT, zT, xW, yT, 0, xW, yB, zB);
    offset = writeSTLTriangle(view, offset, xW, yB, zB, xW, yT, 0, xW, yB, 0);
    offset = writeSTLTriangle(view, offset, 0, 0, 0, xW, yB, 0, xW, yT, 0);
  }

  // East edge (c = cols - 1, x = +halfW, outward normal +X)
  for (let r = 0; r < cellsY; r++) {
    const xE = gridX[cols - 1];
    const yT = gridY[r];
    const yB = gridY[r + 1];
    const zT = gridZ[r * cols + (cols - 1)];
    const zB = gridZ[(r + 1) * cols + (cols - 1)];

    offset = writeSTLTriangle(view, offset, xE, yT, zT, xE, yB, zB, xE, yT, 0);
    offset = writeSTLTriangle(view, offset, xE, yB, zB, xE, yB, 0, xE, yT, 0);
    offset = writeSTLTriangle(view, offset, 0, 0, 0, xE, yT, 0, xE, yB, 0);
  }

  const targetFilename = filename?.trim() || `${sanitizeBaseName(depth.specimenId)}-relief.stl`;
  const stlBlob = new Blob([buffer], { type: 'model/stl' });
  triggerBlobDownload(stlBlob, targetFilename);
}

export function exportDepthPNG(depth: DepthTensorResult, filename?: string): void {
  const w = Math.max(1, Math.floor(depth.width));
  const h = Math.max(1, Math.floor(depth.height));

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;

  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Unable to acquire offscreen 2D canvas context for depth PNG export.');
  }

  const imageData = ctx.createImageData(w, h);
  const rgba = imageData.data;
  const src = depth.data;
  const total = w * h;

  for (let i = 0; i < total; i++) {
    const raw = src[i] ?? 0;
    const clamped = Number.isFinite(raw) ? (raw < 0 ? 0 : raw > 1 ? 1 : raw) : 0;
    const lum = Math.round(clamped * 255);
    const p = i * 4;
    rgba[p] = lum;
    rgba[p + 1] = lum;
    rgba[p + 2] = lum;
    rgba[p + 3] = 255;
  }

  ctx.putImageData(imageData, 0, 0);

  const targetFilename = filename?.trim() || `${sanitizeBaseName(depth.specimenId)}-depth.png`;
  canvas.toBlob((blob) => {
    if (blob) {
      triggerBlobDownload(blob, targetFilename);
    } else {
      triggerDataUrlDownload(canvas.toDataURL('image/png'), targetFilename);
    }
  }, 'image/png');
}
