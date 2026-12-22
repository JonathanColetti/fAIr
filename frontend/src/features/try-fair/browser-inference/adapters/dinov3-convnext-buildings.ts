import type { BaseModelStacItem } from "@/features/try-fair/api/stac";
import {
  matchesModelContract,
  mosaicCacheKey,
} from "@/features/try-fair/browser-inference/adapters/shared";
import {
  composeAffine,
  IDENTITY_AFFINE,
  resampleMosaicToModelGsd,
  scaleAffine,
  translateAffine,
} from "@/features/try-fair/browser-inference/geo-math";
import {
  booleanOverlapAreas,
  makeValidRingPolygons,
  minimumRotatedRectangle,
  normalizePolygonOrientation,
  planarPolygonToWgs84GeoJSON,
  type PlanarPolygon,
  type Point2D,
  polygonArea,
  polygonPerimeter,
  representativePoint,
  ringArea,
  ringMoments,
  signedRingArea,
  simplifyPolygonDP,
  simplifyRingDP,
  simplifyRingVW,
  subtractPolygons,
  traceBinaryMaskPolygons,
  traceLabelMapPolygons,
} from "@/features/try-fair/browser-inference/polygon-ops";
import {
  boxSum5x5Reflect101,
  connectedComponents,
  dilateBoxBinary,
  dilateCross3x3Int32,
  gaussianBlurReflect,
  rasterizePolygonToMask,
  rint,
  upsampleBilinear,
  watershedMeyer,
} from "@/features/try-fair/browser-inference/raster-ops";
import type {
  AffineTransform,
  BrowserModelAdapter,
  ModelSessionRunner,
} from "@/features/try-fair/browser-inference/types";

export const CHIP_SIZE = 256;
const MAP_WINDOW_SIZE = 2 * CHIP_SIZE; // 512
const BLOCK_SIZE = 1024;
const BLOCK_MARGIN = 64;
const BATCH_SIZE = 4;

const IMAGENET_MEAN = [0.485, 0.456, 0.406] as const;
const IMAGENET_STD = [0.229, 0.224, 0.225] as const;

const PIXEL_SIMPLIFY_PX = 1.0;
const PRECISION_PX = 1e-3;
const FILL_RUN = 6;
const FILL_TOL = 0.75;
const COLLINEAR_TOL = 0.5;

export type OutlineMode = "regular" | "regular-fill" | "pixel";

export type ConvNextSettings = {
  confidence_threshold: number;
  border_threshold: number;
  flow_steps: number;
  flow_min_px: number;
  min_area_px: number;
  keep_max_area_px: number;
  outlines: OutlineMode;
  sliding_stride: number;
  keep_bias: number;
  keep_weights: readonly [number, number, number, number, number];
};

export const DEFAULT_CONVNEXT_SETTINGS: ConvNextSettings = {
  confidence_threshold: 0.68,
  border_threshold: 0.01,
  flow_steps: 104,
  flow_min_px: 12,
  min_area_px: 24,
  keep_max_area_px: 600,
  outlines: "regular",
  sliding_stride: 192,
  keep_bias: -9.0067,
  keep_weights: [-3.0483, 3.7087, 6.1729, 2.3779, 2.4717],
};

type RegularSettings = {
  sigma: number;
  up: number;
  tolerance: number;
  snap_deg: number;
  chamfer: number;
  corner: number;
  max_move: number;
  round_circ: number;
  round_rect: number;
  round_fit: number;
  round_aspect: number;
  round_n: number;
  min_area: number;
  fill_share: number;
  fill_area: number;
  refill_share: number;
  refill_area: number;
  fill_simplify: number;
  fill_min_area: number;
};

const DEFAULT_REGULAR_SETTINGS: RegularSettings = {
  sigma: 1.0,
  up: 4,
  tolerance: 6.0,
  snap_deg: 25.0,
  chamfer: 6.0,
  corner: 0.35,
  max_move: 3.0,
  round_circ: 0.85,
  round_rect: 0.84,
  round_fit: 0.9,
  round_aspect: 0.8,
  round_n: 16,
  min_area: 4.0,
  fill_share: 0.8,
  fill_area: 0.05,
  refill_share: 0.4,
  refill_area: 0.05,
  fill_simplify: 1.5,
  fill_min_area: 40.0,
};

const REGULAR_SETTINGS_BY_MODE: Record<OutlineMode, RegularSettings | null> = {
  "regular-fill": DEFAULT_REGULAR_SETTINGS,
  regular: { ...DEFAULT_REGULAR_SETTINGS, fill_share: 0.0 },
  pixel: null,
};

export const resolveConvNextSettings = (
  params: Record<string, number | string | boolean> | undefined,
  model?: BaseModelStacItem,
): ConvNextSettings => {
  const hyper = model?.properties["mlm:hyperparameters"] ?? {};
  const merged: Record<string, unknown> = {};
  for (const [key, val] of Object.entries(hyper)) {
    if (key.startsWith("inference.")) {
      merged[key.slice("inference.".length)] = val;
    }
  }
  if (params) {
    for (const [key, val] of Object.entries(params)) {
      if (val !== undefined && val !== null) merged[key] = val;
    }
  }

  const num = (key: string, fallback: number) => {
    const v = merged[key];
    const parsed = typeof v === "number" ? v : Number(v);
    return v !== undefined && Number.isFinite(parsed) ? parsed : fallback;
  };

  const rawOutline = String(
    merged.outlines ?? DEFAULT_CONVNEXT_SETTINGS.outlines,
  );
  const outlines: OutlineMode =
    rawOutline === "regular" ||
    rawOutline === "regular-fill" ||
    rawOutline === "pixel"
      ? rawOutline
      : "regular";

  return {
    confidence_threshold: num(
      "confidence_threshold",
      DEFAULT_CONVNEXT_SETTINGS.confidence_threshold,
    ),
    border_threshold: num(
      "border_threshold",
      DEFAULT_CONVNEXT_SETTINGS.border_threshold,
    ),
    flow_steps: Math.max(
      1,
      Math.round(num("flow_steps", DEFAULT_CONVNEXT_SETTINGS.flow_steps)),
    ),
    flow_min_px: Math.max(
      1,
      Math.round(num("flow_min_px", DEFAULT_CONVNEXT_SETTINGS.flow_min_px)),
    ),
    min_area_px: Math.max(
      0,
      Math.round(num("min_area_px", DEFAULT_CONVNEXT_SETTINGS.min_area_px)),
    ),
    keep_max_area_px: Math.max(
      0,
      Math.round(
        num("keep_max_area_px", DEFAULT_CONVNEXT_SETTINGS.keep_max_area_px),
      ),
    ),
    outlines,
    sliding_stride: Math.max(
      32,
      Math.min(
        CHIP_SIZE,
        Math.round(
          num("sliding_stride", DEFAULT_CONVNEXT_SETTINGS.sliding_stride),
        ),
      ),
    ),
    keep_bias: DEFAULT_CONVNEXT_SETTINGS.keep_bias,
    keep_weights: DEFAULT_CONVNEXT_SETTINGS.keep_weights,
  };
};

/** Window start positions along `length >= CHIP_SIZE` (`data.py:starts`). */
export const windowStarts = (length: number, stride: number): number[] => {
  const starts: number[] = [];
  for (let pos = 0; pos <= length - CHIP_SIZE; pos += stride) {
    starts.push(pos);
  }
  if (starts.length === 0 || starts[starts.length - 1] + CHIP_SIZE !== length) {
    starts.push(length - CHIP_SIZE);
  }
  return starts;
};

/** Pads an `(h, w, 3)` RGB buffer with zeros to at least `256 × 256` (`data.py:padded`). */
const padRgbToChip = (
  rgb: Uint8Array,
  height: number,
  width: number,
): { rgb: Uint8Array; height: number; width: number } => {
  if (height >= CHIP_SIZE && width >= CHIP_SIZE) {
    return { rgb, height, width };
  }
  const ph = Math.max(height, CHIP_SIZE);
  const pw = Math.max(width, CHIP_SIZE);
  const out = new Uint8Array(ph * pw * 3);
  for (let r = 0; r < height; r++) {
    const srcStart = r * width * 3;
    const dstStart = r * pw * 3;
    out.set(rgb.subarray(srcStart, srcStart + width * 3), dstStart);
  }
  return { rgb: out, height: ph, width: pw };
};

/** Builds an ImageNet-normalised NCHW `Float32Array` batch from `windows` (`data.py:normalise`). */
export const normaliseConvNextWindows = (
  rgb: Uint8Array,
  imageWidth: number,
  windows: ReadonlyArray<readonly [row: number, col: number]>,
): Float32Array => {
  const plane = CHIP_SIZE * CHIP_SIZE;
  const out = new Float32Array(windows.length * 3 * plane);

  for (let b = 0; b < windows.length; b++) {
    const [r0, c0] = windows[b];
    const ch0 = b * 3 * plane;
    const ch1 = ch0 + plane;
    const ch2 = ch1 + plane;

    for (let r = 0; r < CHIP_SIZE; r++) {
      const srcRow = (r0 + r) * imageWidth + c0;
      const dstRow = r * CHIP_SIZE;
      for (let c = 0; c < CHIP_SIZE; c++) {
        const srcIdx = (srcRow + c) * 3;
        const dstIdx = dstRow + c;
        out[ch0 + dstIdx] =
          (rgb[srcIdx] / 255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
        out[ch1 + dstIdx] =
          (rgb[srcIdx + 1] / 255 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
        out[ch2 + dstIdx] =
          (rgb[srcIdx + 2] / 255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
      }
    }
  }
  return out;
};

let cachedGaussianKernel512: Float32Array | null = null;
const getGaussianKernel512 = (): Float32Array => {
  if (cachedGaussianKernel512) return cachedGaussianKernel512;
  const g = new Float64Array(MAP_WINDOW_SIZE);
  const center = (MAP_WINDOW_SIZE - 1) / 2;
  const sigma = 0.125 * MAP_WINDOW_SIZE;
  for (let i = 0; i < MAP_WINDOW_SIZE; i++) {
    g[i] = Math.exp(-0.5 * ((i - center) / sigma) ** 2);
  }
  const kernel = new Float32Array(MAP_WINDOW_SIZE * MAP_WINDOW_SIZE);
  for (let r = 0; r < MAP_WINDOW_SIZE; r++) {
    const rowBase = r * MAP_WINDOW_SIZE;
    const gr = g[r];
    for (let c = 0; c < MAP_WINDOW_SIZE; c++) {
      kernel[rowBase + c] = Math.fround(gr * g[c]);
    }
  }
  cachedGaussianKernel512 = kernel;
  return kernel;
};

/** Sliding-window ONNX pass with Gaussian blending (post.py:predict_maps), returning (4, 2*H, 2*W) uint8 maps. */
export const predictConvNextMaps = async (
  runner: ModelSessionRunner,
  rgb: Uint8Array,
  height: number,
  width: number,
  stride = 192,
  signal?: AbortSignal,
  onWindowProgress?: (done: number, total: number) => void,
): Promise<Uint8Array> => {
  const padded = padRgbToChip(rgb, height, width);
  const ph = padded.height;
  const pw = padded.width;
  const kernel = getGaussianKernel512();

  const rStarts = windowStarts(ph, stride);
  const cStarts = windowStarts(pw, stride);
  const corners: Array<readonly [number, number]> = [];
  for (const r of rStarts) {
    for (const c of cStarts) {
      corners.push([r, c]);
    }
  }

  const fullMapH = 2 * ph;
  const fullMapW = 2 * pw;
  const fullPlane = fullMapH * fullMapW;
  let acc: Float32Array | null = null;
  let numChannels = 4;
  const weight = new Float32Array(fullPlane);

  for (let first = 0; first < corners.length; first += BATCH_SIZE) {
    if (signal?.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }
    const batch = corners.slice(first, first + BATCH_SIZE);
    const input = normaliseConvNextWindows(padded.rgb, pw, batch);
    const { primary } = await runner(input, [
      batch.length,
      3,
      CHIP_SIZE,
      CHIP_SIZE,
    ]);
    numChannels = Number(primary.dims[1] ?? 4);
    const outH = Number(primary.dims[2] ?? MAP_WINDOW_SIZE);
    const outW = Number(primary.dims[3] ?? MAP_WINDOW_SIZE);

    if (!acc) {
      acc = new Float32Array(numChannels * fullPlane);
    }

    const sampleStride = numChannels * outH * outW;
    const winPlane = MAP_WINDOW_SIZE * MAP_WINDOW_SIZE;

    for (let b = 0; b < batch.length; b++) {
      const [r0, c0] = batch[b];
      const baseSample = b * sampleStride;

      for (let ch = 0; ch < numChannels; ch++) {
        const rawSlice = primary.data.subarray(
          baseSample + ch * outH * outW,
          baseSample + (ch + 1) * outH * outW,
        );
        const map512 =
          outH === MAP_WINDOW_SIZE && outW === MAP_WINDOW_SIZE
            ? rawSlice
            : upsampleBilinear(
                rawSlice,
                outH,
                outW,
                Math.round(MAP_WINDOW_SIZE / outH),
              );

        const accChBase = ch * fullPlane;
        for (let dy = 0; dy < MAP_WINDOW_SIZE; dy++) {
          const dstRow = accChBase + (2 * r0 + dy) * fullMapW + 2 * c0;
          const srcRow = dy * MAP_WINDOW_SIZE;
          for (let dx = 0; dx < MAP_WINDOW_SIZE; dx++) {
            acc[dstRow + dx] += map512[srcRow + dx] * kernel[srcRow + dx];
          }
        }
      }

      for (
        let dy = 0;
        dy < MAP_WINDOW_SIZE && dy * MAP_WINDOW_SIZE < winPlane;
        dy++
      ) {
        const wRow = (2 * r0 + dy) * fullMapW + 2 * c0;
        const kRow = dy * MAP_WINDOW_SIZE;
        for (let dx = 0; dx < MAP_WINDOW_SIZE; dx++) {
          weight[wRow + dx] += kernel[kRow + dx];
        }
      }
    }

    onWindowProgress?.(
      Math.min(first + batch.length, corners.length),
      corners.length,
    );
  }

  const outH = 2 * height;
  const outW = 2 * width;
  const outPlane = outH * outW;
  const result = new Uint8Array(numChannels * outPlane);
  if (!acc) return result;

  for (let ch = 0; ch < numChannels; ch++) {
    const srcChBase = ch * fullPlane;
    const dstChBase = ch * outPlane;
    for (let r = 0; r < outH; r++) {
      const srcRow = srcChBase + r * fullMapW;
      const wRow = r * fullMapW;
      const dstRow = dstChBase + r * outW;
      for (let c = 0; c < outW; c++) {
        const w = weight[wRow + c];
        const val = w > 0 ? Math.min(1, Math.max(0, acc[srcRow + c] / w)) : 0;
        result[dstRow + c] = rint(val * 255);
      }
    }
  }
  return result;
};

/** Instance separation via vector flow, watershed, and 5-feature keep rule (outlines.py:instance_map). */
export const convNextInstanceMap = (
  maps: Uint8Array,
  height: number,
  width: number,
  settings: ConvNextSettings,
): Int32Array => {
  const plane = height * width;
  const out = new Int32Array(plane);
  if (plane === 0) return out;

  const inv255 = 1 / 255;
  const interior = new Float32Array(plane);
  const perimeter = new Float32Array(plane);
  const core = new Uint8Array(plane);

  for (let i = 0; i < plane; i++) {
    const p0 = Math.fround(maps[i] * inv255);
    const p1 = Math.fround(maps[plane + i] * inv255);
    interior[i] = p0;
    perimeter[i] = p1;
    if (p0 > settings.confidence_threshold) core[i] = 1;
  }

  const near = dilateBoxBinary(core, height, width, 2);
  const footprint = new Uint8Array(plane);
  let fgCount = 0;
  for (let i = 0; i < plane; i++) {
    if (core[i] || (perimeter[i] > settings.border_threshold && near[i])) {
      footprint[i] = 1;
      fgCount++;
    }
  }
  if (fgCount === 0) return out;

  const xs = new Int32Array(fgCount);
  const ys = new Int32Array(fgCount);
  let cursor = 0;
  for (let r = 0; r < height; r++) {
    const base = r * width;
    for (let c = 0; c < width; c++) {
      if (footprint[base + c]) {
        ys[cursor] = r;
        xs[cursor] = c;
        cursor++;
      }
    }
  }

  const stepX = new Float32Array(plane);
  const stepY = new Float32Array(plane);
  const vecLen = new Float32Array(plane);
  const ch2 = 2 * plane;
  const ch3 = 3 * plane;

  for (let i = 0; i < plane; i++) {
    const dx = Math.fround(maps[ch2 + i] * inv255 * 2 - 1);
    const dy = Math.fround(maps[ch3 + i] * inv255 * 2 - 1);
    const len = Math.fround(Math.hypot(dx, dy));
    vecLen[i] = len;
    const norm = Math.max(len, 1e-6);
    stepX[i] = Math.fround(dx / norm);
    stepY[i] = Math.fround(dy / norm);
  }

  const endIndices = new Int32Array(fgCount);
  const ended = new Uint8Array(fgCount);
  const ends = new Float32Array(plane);

  for (let k = 0; k < fgCount; k++) {
    let px = xs[k];
    let py = ys[k];
    for (let s = 0; s < settings.flow_steps; s++) {
      const ix = Math.max(0, Math.min(width - 1, rint(px)));
      const iy = Math.max(0, Math.min(height - 1, rint(py)));
      const atIdx = iy * width + ix;
      px = Math.fround(px + stepX[atIdx]);
      py = Math.fround(py + stepY[atIdx]);
    }
    const ex = Math.max(0, Math.min(width - 1, rint(px)));
    const ey = Math.max(0, Math.min(height - 1, rint(py)));
    const endIdx = ey * width + ex;
    endIndices[k] = endIdx;
    if (footprint[endIdx]) {
      ended[k] = 1;
      ends[endIdx] += 1;
    }
  }

  const boxSum = boxSum5x5Reflect101(ends, height, width);
  const centreMask = new Uint8Array(plane);
  for (let i = 0; i < plane; i++) {
    if (boxSum[i] >= settings.flow_min_px) centreMask[i] = 1;
  }

  const { count: numCentres, labels: centres } = connectedComponents(
    centreMask,
    height,
    width,
    8,
  );
  if (numCentres <= 0) return out;

  const markers = new Int32Array(plane).fill(1);
  for (let k = 0; k < fgCount; k++) {
    const idx = ys[k] * width + xs[k];
    const cLab = centres[endIndices[k]];
    markers[idx] = ended[k] && cLab > 0 ? cLab + 1 : 0;
  }

  const gray = new Uint8Array(plane);
  for (let i = 0; i < plane; i++) {
    const p = Math.min(1, Math.max(0, interior[i]));
    gray[i] = Math.trunc((1 - p) * 255);
  }

  watershedMeyer(gray, markers, height, width);
  const cross = dilateCross3x3Int32(markers, height, width);
  let maxRawId = 0;
  for (let i = 0; i < plane; i++) {
    const m = markers[i] === -1 ? cross[i] : markers[i];
    if (m >= 2 && footprint[i]) {
      const id = m - 1;
      out[i] = id;
      if (id > maxRawId) maxRawId = id;
    }
  }
  if (maxRawId === 0) return out;

  const counts = new Int32Array(maxRawId + 1);
  const loR = new Int32Array(maxRawId + 1).fill(height);
  const loC = new Int32Array(maxRawId + 1).fill(width);
  const hiR = new Int32Array(maxRawId + 1).fill(-1);
  const hiC = new Int32Array(maxRawId + 1).fill(-1);

  for (let r = 0; r < height; r++) {
    const base = r * width;
    for (let c = 0; c < width; c++) {
      const id = out[base + c];
      if (id <= 0) continue;
      counts[id]++;
      if (r < loR[id]) loR[id] = r;
      if (r > hiR[id]) hiR[id] = r;
      if (c < loC[id]) loC[id] = c;
      if (c > hiC[id]) hiC[id] = c;
    }
  }

  const minArea = Math.max(settings.min_area_px, 1);
  const keep = new Uint8Array(maxRawId + 1);
  for (let id = 1; id <= maxRawId; id++) {
    if (counts[id] < minArea) continue;
    if (
      settings.keep_max_area_px > 0 &&
      counts[id] < settings.keep_max_area_px
    ) {
      // Evaluate 5-feature logistic keep rule (`outlines.py:piece_features`).
      const r0 = Math.max(0, loR[id] - 1);
      const r1 = Math.min(height, hiR[id] + 2);
      const c0 = Math.max(0, loC[id] - 1);
      const c1 = Math.min(width, hiC[id] + 2);
      const winH = r1 - r0;
      const winW = c1 - c0;
      const me = new Uint8Array(winH * winW);

      let maxProb = -Infinity;
      let sumProb = 0;
      let sumVec = 0;
      let sumPerim = 0;
      let meCount = 0;

      for (let wr = 0; wr < winH; wr++) {
        const gRow = (r0 + wr) * width + c0;
        const wRow = wr * winW;
        for (let wc = 0; wc < winW; wc++) {
          const gIdx = gRow + wc;
          if (out[gIdx] === id) {
            me[wRow + wc] = 1;
            const p = interior[gIdx];
            if (p > maxProb) maxProb = p;
            sumProb += p;
            sumVec += vecLen[gIdx];
            sumPerim += perimeter[gIdx];
            meCount++;
          }
        }
      }

      const dilated = dilateBoxBinary(me, winH, winW, 1);
      let ringSum = 0;
      let ringCount = 0;
      for (let wr = 0; wr < winH; wr++) {
        const gRow = (r0 + wr) * width + c0;
        const wRow = wr * winW;
        for (let wc = 0; wc < winW; wc++) {
          const wIdx = wRow + wc;
          if (dilated[wIdx] && !me[wIdx]) {
            ringSum += interior[gRow + wc];
            ringCount++;
          }
        }
      }

      const fRing = ringCount > 0 ? ringSum / ringCount : 0;
      const fMax = maxProb;
      const fMean = sumProb / meCount;
      const fVec = sumVec / meCount;
      const fPerim = sumPerim / meCount;
      const w = settings.keep_weights;
      const logit =
        settings.keep_bias +
        w[0] * fRing +
        w[1] * fMax +
        w[2] * fMean +
        w[3] * fVec +
        w[4] * fPerim;
      if (logit >= 0) keep[id] = 1;
    } else {
      keep[id] = 1;
    }
  }

  const renumber = new Int32Array(maxRawId + 1);
  let nextId = 1;
  for (let id = 1; id <= maxRawId; id++) {
    if (keep[id]) renumber[id] = nextId++;
  }
  for (let i = 0; i < plane; i++) {
    out[i] = renumber[out[i]];
  }
  return out;
};

type SnappedLine =
  | { readonly kind: "H"; readonly value: number }
  | { readonly kind: "V"; readonly value: number }
  | { readonly kind: "F"; readonly a: Point2D; readonly b: Point2D };

const intersectLines = (l1: SnappedLine, l2: SnappedLine): Point2D | null => {
  const ptDir = (line: SnappedLine): [Point2D, Point2D] => {
    if (line.kind === "H")
      return [
        [0, line.value],
        [1, 0],
      ];
    if (line.kind === "V")
      return [
        [line.value, 0],
        [0, 1],
      ];
    return [line.a, [line.b[0] - line.a[0], line.b[1] - line.a[1]]];
  };
  const [p1, d1] = ptDir(l1);
  const [p2, d2] = ptDir(l2);
  const den = d1[0] * d2[1] - d1[1] * d2[0];
  const n1 = Math.hypot(d1[0], d1[1]);
  const n2 = Math.hypot(d2[0], d2[1]);
  if (
    n1 === 0 ||
    n2 === 0 ||
    Math.abs(den) / (n1 * n2) < Math.sin((20 * Math.PI) / 180)
  ) {
    return null;
  }
  const t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den;
  return [p1[0] + t * d1[0], p1[1] + t * d1[1]];
};

const dist2D = (a: Point2D, b: Point2D): number =>
  Math.hypot(a[0] - b[0], a[1] - b[1]);

const freeLength = (line: SnappedLine): number =>
  line.kind === "F" ? dist2D(line.a, line.b) : 0;

const isSmallCorner = (
  a: SnappedLine,
  b: SnappedLine,
  a0: Point2D,
  a1: Point2D,
  b0: Point2D,
  b1: Point2D,
  corner: number,
): boolean => {
  const q = intersectLines(a, b);
  return (
    q !== null &&
    dist2D(q, a1) <= corner * dist2D(a1, a0) &&
    dist2D(q, b0) <= corner * dist2D(b1, b0)
  );
};

const isStraightRun = (
  points: ReadonlyArray<Point2D>,
  jog: number,
): boolean => {
  const [x0, y0] = points[0];
  const [x1, y1] = points[points.length - 1];
  const chord = Math.hypot(x1 - x0, y1 - y0);
  if (chord <= 0) return false;
  const tol = Math.max(jog, 0.15 * chord);
  for (let i = 1; i < points.length - 1; i++) {
    const [x, y] = points[i];
    const perp = Math.abs((x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)) / chord;
    if (perp > tol) return false;
  }
  return true;
};

const dropChamfers = (
  initialLines: SnappedLine[],
  initialOrigin: Point2D[],
  chamfer: number,
  corner: number,
  jog: number,
): { lines: SnappedLine[]; origin: Point2D[] } => {
  let lines = [...initialLines];
  let origin = [...initialOrigin];
  let changed = true;

  while (changed && lines.length > 4) {
    changed = false;
    const m = lines.length;
    for (let j = 0; j < m; j++) {
      if (lines[j].kind === "F" || lines[(j + 1) % m].kind !== "F") continue;
      const run: number[] = [];
      let k = (j + 1) % m;
      while (lines[k].kind === "F" && run.length < m) {
        run.push(k);
        k = (k + 1) % m;
      }
      if (k === j && run.length >= m - 1) break;
      const total = run.reduce((s, r) => s + freeLength(lines[r]), 0);
      const a = lines[j];
      const b = lines[k];
      if (a.kind === "F" || b.kind === "F") continue;

      let drop: number[];
      let merged: SnappedLine | null = null;
      if (
        total < chamfer &&
        a.kind === b.kind &&
        Math.abs(a.value - b.value) < jog
      ) {
        drop = [...run, k];
        merged = { kind: a.kind, value: (a.value + b.value) / 2 };
      } else if (
        a.kind !== b.kind &&
        (total < chamfer ||
          (isSmallCorner(
            a,
            b,
            origin[j],
            origin[run[0]],
            origin[k],
            origin[(k + 1) % m],
            corner,
          ) &&
            isStraightRun([...run.map((r) => origin[r]), origin[k]], jog)))
      ) {
        drop = run;
      } else {
        continue;
      }

      if (m - drop.length < 4) continue;
      if (merged) lines[j] = merged;
      const dropSet = new Set(drop);
      lines = lines.filter((_, idx) => !dropSet.has(idx));
      origin = origin.filter((_, idx) => !dropSet.has(idx));
      changed = true;
      break;
    }
  }
  return { lines, origin };
};

const fillCorners = (
  initialLines: SnappedLine[],
  initialOrigin: Point2D[],
  fill: readonly [share: number, area: number],
): { lines: SnappedLine[]; origin: Point2D[] } => {
  const [share, areaLimit] = fill;
  let lines = [...initialLines];
  let origin = [...initialOrigin];

  while (lines.length > 4) {
    const m = lines.length;
    const signed = signedRingArea(origin);
    if (signed === 0) break;

    let best: {
      added: number;
      run: number[];
      k: number;
      q: Point2D;
    } | null = null;

    for (let j = 0; j < m; j++) {
      const a = lines[j];
      if (a.kind === "F") continue;
      const a0 = origin[j];
      const a1 = origin[(j + 1) % m];
      const along = a.kind === "H" ? 0 : 1;
      const da: [number, number] = [0, 0];
      da[along] = Math.sign(a1[along] - a0[along]);
      if (da[along] === 0) continue;

      const maxRun = Math.min(FILL_RUN, m - 4);
      for (let r = 1; r <= maxRun; r++) {
        const k = (j + r + 1) % m;
        const b = lines[k];
        const run = Array.from({ length: r }, (_, t) => (j + 1 + t) % m);
        if (
          b.kind === "F" ||
          b.kind === a.kind ||
          (r === 2 && run.every((t) => lines[t].kind !== "F"))
        ) {
          continue;
        }
        const b0 = origin[k];
        const b1 = origin[(k + 1) % m];
        const db: [number, number] = [0, 0];
        db[1 - along] = Math.sign(b1[1 - along] - b0[1 - along]);
        if (
          db[1 - along] === 0 ||
          Math.sign(da[0] * db[1] - da[1] * db[0]) !== Math.sign(signed)
        ) {
          continue;
        }
        const q = intersectLines(a, b);
        if (!q) continue;
        const extA = (q[0] - a1[0]) * da[0] + (q[1] - a1[1]) * da[1];
        const extB = (b0[0] - q[0]) * db[0] + (b0[1] - q[1]) * db[1];
        const lenA = (a1[0] - a0[0]) * da[0] + (a1[1] - a0[1]) * da[1];
        const lenB = (b1[0] - b0[0]) * db[0] + (b1[1] - b0[1]) * db[1];
        if (Math.min(extA, extB) < -FILL_TOL || lenA <= 0 || lenB <= 0) {
          continue;
        }
        if (
          Math.max(extA, 0) > share * (lenA + Math.max(extA, 0)) ||
          Math.max(extB, 0) > share * (lenB + Math.max(extB, 0))
        ) {
          continue;
        }
        const inner = [...run, k].map((t) => origin[t]);
        const reachesOutside = inner.some((p) => {
          const dotB = (p[0] - q[0]) * db[0] + (p[1] - q[1]) * db[1];
          const dotA = (q[0] - p[0]) * da[0] + (q[1] - p[1]) * da[1];
          return dotB < -FILL_TOL || dotA < -FILL_TOL;
        });
        if (reachesOutside) continue;

        const added = ringArea([q, a1, ...inner]);
        if (
          added <= areaLimit * Math.abs(signed) &&
          (!best || added > best.added)
        ) {
          best = { added, run, k, q };
        }
      }
    }

    if (!best) break;
    origin[best.k] = best.q;
    const dropSet = new Set(best.run);
    lines = lines.filter((_, idx) => !dropSet.has(idx));
    origin = origin.filter((_, idx) => !dropSet.has(idx));
  }

  return { lines, origin };
};

const snapRing = (
  ring: ReadonlyArray<Point2D>,
  axis: number,
  s: RegularSettings,
  fill: readonly [number, number] | null = null,
  jog = 1.5,
): Point2D[] | null => {
  const n = ring.length;
  if (n < 4) return null;
  const ca = Math.cos(axis);
  const sa = Math.sin(axis);

  // Rotate into axis frame (`c @ rot.T`)
  const p: Point2D[] = ring.map(([x, y]) => [
    x * ca + y * sa,
    -x * sa + y * ca,
  ]);

  const length = new Float64Array(n);
  const kind = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const a = p[i];
    const b = p[(i + 1) % n];
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    length[i] = Math.hypot(dx, dy);
    const deg = ((((Math.atan2(dy, dx) * 180) / Math.PI) % 180) + 180) % 180;
    if (deg < s.snap_deg || deg > 180 - s.snap_deg) {
      kind[i] = 0; // H
    } else if (Math.abs(deg - 90) < s.snap_deg) {
      kind[i] = 1; // V
    } else {
      kind[i] = 2; // F
    }
  }

  const starts: number[] = [];
  for (let i = 0; i < n; i++) {
    const prev = (i - 1 + n) % n;
    if (kind[i] !== kind[prev] || kind[i] === 2) starts.push(i);
  }
  if (starts.length === 0) return null;

  const groups: number[][] = [];
  for (let offset = 0; offset < n; offset++) {
    const i = (starts[0] + offset) % n;
    const lastGroup = groups[groups.length - 1];
    if (
      lastGroup &&
      kind[i] === kind[lastGroup[lastGroup.length - 1]] &&
      kind[i] !== 2
    ) {
      lastGroup.push(i);
    } else {
      groups.push([i]);
    }
  }

  let lines: SnappedLine[] = groups.map((g) => {
    let wSum = 0;
    let mx = 0;
    let my = 0;
    for (const idx of g) {
      const a = p[idx];
      const b = p[(idx + 1) % n];
      const wt = length[idx] + 1e-9;
      mx += wt * 0.5 * (a[0] + b[0]);
      my += wt * 0.5 * (a[1] + b[1]);
      wSum += wt;
    }
    if (kind[g[0]] === 0) return { kind: "H", value: my / wSum };
    if (kind[g[0]] === 1) return { kind: "V", value: mx / wSum };
    return {
      kind: "F",
      a: p[g[0]],
      b: p[(g[g.length - 1] + 1) % n],
    };
  });

  let origin: Point2D[] = groups.map((g) => p[g[0]]);

  if (s.chamfer > 0) {
    ({ lines, origin } = dropChamfers(lines, origin, s.chamfer, s.corner, jog));
  }
  if (fill) {
    ({ lines, origin } = fillCorners(lines, origin, fill));
  }
  if (lines.length < 3) return null;

  const out: Point2D[] = [];
  const m = lines.length;
  for (let j = 0; j < m; j++) {
    const o = origin[j];
    const l1 = lines[(j - 1 + m) % m];
    const l2 = lines[j];
    const q = intersectLines(l1, l2);
    let rx: number;
    let ry: number;
    if (!q || dist2D(q, o) > s.max_move) {
      rx = o[0];
      ry = o[1];
      for (const line of [l1, l2]) {
        if (line.kind === "H") ry = line.value;
        else if (line.kind === "V") rx = line.value;
      }
    } else {
      [rx, ry] = q;
    }
    // Rotate back (`out @ rot`)
    out.push([rx * ca - ry * sa, rx * sa + ry * ca]);
  }
  return out;
};

const edgeAxis = (poly: PlanarPolygon): number | null => {
  const ring = poly.outer;
  const n = ring.length;
  if (n < 3) return null;
  const lengths = new Float64Array(n);
  const angles = new Float64Array(n);
  let totalLen = 0;
  let sx = 0;
  let sy = 0;

  for (let i = 0; i < n; i++) {
    const [x0, y0] = ring[i];
    const [x1, y1] = ring[(i + 1) % n];
    const len = Math.hypot(x1 - x0, y1 - y0);
    const a = Math.atan2(y1 - y0, x1 - x0);
    lengths[i] = len;
    angles[i] = a;
    totalLen += len;
    sx += len * Math.cos(4 * a);
    sy += len * Math.sin(4 * a);
  }
  if (totalLen === 0 || Math.hypot(sx, sy) < 1e-9 * totalLen) return null;
  const axis = Math.atan2(sy, sx) / 4;
  const halfPi = Math.PI / 2;
  const quarterPi = Math.PI / 4;
  const maxDev = (15 * Math.PI) / 180;

  let nearWeight = 0;
  let nearDev = 0;
  for (let i = 0; i < n; i++) {
    const mod =
      ((((angles[i] - axis + quarterPi) % halfPi) + halfPi) % halfPi) -
      quarterPi;
    if (Math.abs(mod) <= maxDev) {
      nearWeight += lengths[i];
      nearDev += lengths[i] * mod;
    }
  }
  return nearWeight > 0 ? axis + nearDev / nearWeight : axis;
};

const wallAxis = (poly: PlanarPolygon): number =>
  edgeAxis(poly) ?? minimumRotatedRectangle(poly.outer).mainAxis;

const snapToAxis = (
  poly: PlanarPolygon,
  axis: number,
  s: RegularSettings,
): { snapped: PlanarPolygon; symDiff: number } | null => {
  const ring = snapRing(poly.outer, axis, s);
  if (!ring) return null;
  const validParts = makeValidRingPolygons(ring);
  if (validParts.length === 0) return null;
  let largest = validParts[0];
  let bestArea = polygonArea(largest);
  for (let i = 1; i < validParts.length; i++) {
    const a = polygonArea(validParts[i]);
    if (a > bestArea) {
      bestArea = a;
      largest = validParts[i];
    }
  }
  const simplifiedOuter = simplifyRingDP(largest.outer, 0.05);
  if (simplifiedOuter.length < 3) return null;
  const candidate: PlanarPolygon = normalizePolygonOrientation({
    outer: simplifiedOuter,
    holes: [],
  });
  const baseOuter: PlanarPolygon = { outer: poly.outer, holes: [] };
  const baseArea = polygonArea(baseOuter);
  const candArea = polygonArea(candidate);
  if (candArea <= 0 || Math.abs(candArea - baseArea) > 0.15 * baseArea) {
    return null;
  }
  const { symmetricDifference } = booleanOverlapAreas(candidate, baseOuter);
  if (symmetricDifference > 0.3 * baseArea) return null;
  return { snapped: candidate, symDiff: symmetricDifference };
};

const snapPolygon = (
  poly: PlanarPolygon,
  s: RegularSettings,
): PlanarPolygon[] => {
  if (polygonArea(poly) < s.min_area) return [poly];
  const rectAxis = minimumRotatedRectangle(poly.outer).mainAxis;
  const wAxis = edgeAxis(poly);
  const axes = wAxis !== null ? [rectAxis, wAxis] : [rectAxis];
  let best: { snapped: PlanarPolygon; symDiff: number } | null = null;

  for (const axis of axes) {
    const res = snapToAxis(poly, axis, s);
    if (res && (!best || res.symDiff < best.symDiff)) {
      best = res;
    }
  }
  if (!best) return [poly];
  if (poly.holes.length === 0) return [best.snapped];
  const holePolys: PlanarPolygon[] = poly.holes.map((h) =>
    normalizePolygonOrientation({ outer: h, holes: [] }),
  );
  return subtractPolygons([best.snapped], holePolys);
};

const makeNgon = (
  cx: number,
  cy: number,
  ea: number,
  eb: number,
  angle: number,
  n: number,
): PlanarPolygon => {
  const ca = Math.cos(angle);
  const sa = Math.sin(angle);
  const outer: Point2D[] = [];
  for (let i = 0; i < n; i++) {
    const t = (2 * Math.PI * i) / n;
    const u = ea * Math.cos(t);
    const v = eb * Math.sin(t);
    outer.push([cx + u * ca - v * sa, cy + u * sa + v * ca]);
  }
  return normalizePolygonOrientation({ outer, holes: [] });
};

const isRoundPolygon = (poly: PlanarPolygon, s: RegularSettings): boolean => {
  const area = polygonArea(poly);
  if (area < s.min_area) return false;
  const simplified = simplifyPolygonDP(poly, (0.3 * s.up) / 4);
  const simArea = polygonArea(simplified);
  const simPerim = Math.max(polygonPerimeter(simplified), 1e-9);
  const circularity = (4 * Math.PI * simArea) / (simPerim * simPerim);
  const rectArea = Math.max(minimumRotatedRectangle(poly.outer).area, 1e-9);
  return circularity >= s.round_circ && area / rectArea <= s.round_rect;
};

const fitEllipse = (
  poly: PlanarPolygon,
  s: RegularSettings,
): PlanarPolygon | null => {
  if (poly.outer.length < 5) return null;
  const m = ringMoments(poly.outer);
  if (!m) return null;
  const mxx = m.mu20 / m.m00;
  const myy = m.mu02 / m.m00;
  const mxy = m.mu11 / m.m00;
  const d = Math.hypot((mxx - myy) / 2, mxy);
  if ((mxx + myy) / 2 - d <= 0) return null;
  const ea = 2 * Math.sqrt((mxx + myy) / 2 + d);
  const eb = 2 * Math.sqrt((mxx + myy) / 2 - d);
  const angle = 0.5 * Math.atan2(2 * mxy, mxx - myy);
  const e = makeNgon(m.cx, m.cy, ea, eb, angle, s.round_n);
  const { intersection, union } = booleanOverlapAreas(e, poly);
  if (union <= 0 || intersection / union < s.round_fit) return null;
  if (eb >= s.round_aspect * ea) {
    const r = Math.sqrt(ea * eb);
    return makeNgon(m.cx, m.cy, r, r, 0, s.round_n);
  }
  return e;
};

const subpixelCover = (
  labels: Int32Array,
  height: number,
  width: number,
  s: RegularSettings,
): Array<[id: number, poly: PlanarPolygon]> => {
  const up = Math.max(s.up, 1);
  const upH = height * up;
  const upW = width * up;
  const best = new Float32Array(upH * upW).fill(0.5);
  const arg = new Int32Array(upH * upW);
  const pad = Math.ceil(3 * s.sigma) + 2;

  let maxId = 0;
  for (let i = 0; i < labels.length; i++) {
    if (labels[i] > maxId) maxId = labels[i];
  }
  if (maxId === 0) return [];

  const loR = new Int32Array(maxId + 1).fill(height);
  const loC = new Int32Array(maxId + 1).fill(width);
  const hiR = new Int32Array(maxId + 1).fill(0);
  const hiC = new Int32Array(maxId + 1).fill(0);

  for (let r = 0; r < height; r++) {
    const base = r * width;
    for (let c = 0; c < width; c++) {
      const k = labels[base + c];
      if (k <= 0) continue;
      if (r < loR[k]) loR[k] = r;
      if (r + 1 > hiR[k]) hiR[k] = r + 1;
      if (c < loC[k]) loC[k] = c;
      if (c + 1 > hiC[k]) hiC[k] = c + 1;
    }
  }

  const windows: Array<{
    k: number;
    r0: number;
    r1: number;
    c0: number;
    c1: number;
  }> = [];

  for (let k = 1; k <= maxId; k++) {
    if (hiR[k] === 0) continue;
    const r0 = Math.max(loR[k] - pad, 0);
    const r1 = Math.min(hiR[k] + pad, height);
    const c0 = Math.max(loC[k] - pad, 0);
    const c1 = Math.min(hiC[k] + pad, width);
    windows.push({ k, r0, r1, c0, c1 });

    const subH = r1 - r0;
    const subW = c1 - c0;
    const m = new Float32Array(subH * subW);
    for (let r = 0; r < subH; r++) {
      const srcRow = (r0 + r) * width + c0;
      const dstRow = r * subW;
      for (let c = 0; c < subW; c++) {
        if (labels[srcRow + c] === k) m[dstRow + c] = 1;
      }
    }

    const blurred =
      s.sigma > 0 ? gaussianBlurReflect(m, subH, subW, s.sigma) : m;
    const upsampled = upsampleBilinear(blurred, subH, subW, up);
    const upSubH = subH * up;
    const upSubW = subW * up;

    for (let ur = 0; ur < upSubH; ur++) {
      const gRow = (r0 * up + ur) * upW + c0 * up;
      const lRow = ur * upSubW;
      for (let uc = 0; uc < upSubW; uc++) {
        const val = upsampled[lRow + uc];
        if (val > best[gRow + uc]) {
          best[gRow + uc] = val;
          arg[gRow + uc] = k;
        }
      }
    }
  }

  const minPieceArea = Math.max(2 / up, s.min_area);
  const pieces: Array<[number, PlanarPolygon]> = [];

  for (const { k, r0, r1, c0, c1 } of windows) {
    const upR0 = r0 * up;
    const upR1 = r1 * up;
    const upC0 = c0 * up;
    const upC1 = c1 * up;

    let minRow = upR1;
    let maxRow = -1;
    let minCol = upC1;
    let maxCol = -1;
    for (let ur = upR0; ur < upR1; ur++) {
      const base = ur * upW;
      for (let uc = upC0; uc < upC1; uc++) {
        if (arg[base + uc] === k) {
          if (ur < minRow) minRow = ur;
          if (ur > maxRow) maxRow = ur;
          if (uc < minCol) minCol = uc;
          if (uc > maxCol) maxCol = uc;
        }
      }
    }
    if (maxRow < 0) continue;

    const subH = maxRow - minRow + 1;
    const subW = maxCol - minCol + 1;
    const me = new Uint8Array(subH * subW);
    for (let r = 0; r < subH; r++) {
      const gRow = (minRow + r) * upW + minCol;
      const lRow = r * subW;
      for (let c = 0; c < subW; c++) {
        if (arg[gRow + c] === k) me[lRow + c] = 1;
      }
    }

    const traced = traceBinaryMaskPolygons(
      me,
      subH,
      subW,
      minCol / up,
      minRow / up,
      1 / up,
    );
    for (const poly of traced) {
      if (polygonArea(poly) >= minPieceArea) {
        pieces.push([k, poly]);
      }
    }
  }
  return pieces;
};

const squaredWithFill = (
  poly: PlanarPolygon,
  axis: number,
  s: RegularSettings,
  fill: readonly [number, number] | null,
): PlanarPolygon | null => {
  const ring = snapRing(poly.outer, axis, s, fill);
  if (!ring) return null;
  const parts = makeValidRingPolygons(ring);
  if (parts.length === 0) return null;
  return parts.reduce((best, cur) =>
    polygonArea(cur) > polygonArea(best) ? cur : best,
  );
};

const straightRing = (ring: ReadonlyArray<Point2D>): Point2D[] => {
  const pts = [...ring];
  let i = 0;
  while (i < pts.length && pts.length > 3) {
    const a = pts[(i - 1 + pts.length) % pts.length];
    const b = pts[(i + 1) % pts.length];
    const o = pts[i];
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const n = Math.hypot(dx, dy);
    const t = n > 0 ? ((o[0] - a[0]) * dx + (o[1] - a[1]) * dy) / (n * n) : -1;
    const perp =
      n > 0 ? Math.abs(dx * (o[1] - a[1]) - dy * (o[0] - a[0])) / n : Infinity;
    if (t >= 0 && t <= 1 && perp <= COLLINEAR_TOL) {
      pts.splice(i, 1);
      i = 0;
    } else {
      i++;
    }
  }
  return pts;
};

const snapPrecision = (poly: PlanarPolygon): PlanarPolygon => {
  const roundPt = ([x, y]: Point2D): Point2D => [
    Math.round(x / PRECISION_PX) * PRECISION_PX,
    Math.round(y / PRECISION_PX) * PRECISION_PX,
  ];
  return {
    outer: poly.outer.map(roundPt),
    holes: poly.holes.map((h) => h.map(roundPt)),
  };
};

const pixelOutlines = (
  labels: Int32Array,
  height: number,
  width: number,
  simplifyPx = PIXEL_SIMPLIFY_PX,
): Array<[number, PlanarPolygon[]]> => {
  const raw = traceLabelMapPolygons(labels, height, width);
  const out: Array<[number, PlanarPolygon[]]> = [];
  const sortedIds = [...raw.keys()].sort((a, b) => a - b);

  for (const id of sortedIds) {
    const polys = raw.get(id)!;
    const simplified = polys.map((p) => {
      if (simplifyPx <= 0) return p;
      const q = simplifyPolygonDP(p, simplifyPx);
      const valid = makeValidRingPolygons(q.outer);
      return valid.length === 1 && polygonArea(q) > 0 ? q : p;
    });
    out.push([id, simplified]);
  }
  return out;
};

const squaredOutlines = (
  labels: Int32Array,
  height: number,
  width: number,
  s: RegularSettings,
): { found: Array<[number, PlanarPolygon[]]>; rounds: Set<number> } => {
  const byId = new Map<number, PlanarPolygon[]>();
  for (const [k, p] of subpixelCover(labels, height, width, s)) {
    const list = byId.get(k);
    if (list) list.push(p);
    else byId.set(k, [p]);
  }

  const rounds = new Set<number>();
  for (const [k, ps] of byId.entries()) {
    if (ps.length === 1 && isRoundPolygon(ps[0], s)) {
      rounds.add(k);
    }
  }

  const ids = [...byId.keys()].sort((a, b) => {
    const areaA = byId.get(a)!.reduce((sum, p) => sum + polygonArea(p), 0);
    const areaB = byId.get(b)!.reduce((sum, p) => sum + polygonArea(p), 0);
    return areaB - areaA || a - b;
  });

  const huts: Array<[number, PlanarPolygon[]]> = [];
  const roundIds = new Set<number>();
  for (const k of ids) {
    if (rounds.has(k)) {
      const e = fitEllipse(byId.get(k)![0], s);
      if (e) {
        huts.push([k, [e]]);
        roundIds.add(k);
      }
    }
  }

  const snappedById = new Map<number, PlanarPolygon[]>();
  for (const k of ids) {
    if (roundIds.has(k)) continue;
    for (const p of byId.get(k)!) {
      const vwOuter = simplifyRingVW(p.outer, s.tolerance);
      const vwHoles = p.holes
        .map((h) => simplifyRingVW(h, s.tolerance))
        .filter((h) => h.length >= 3 && ringArea(h) > 0);
      const simplified: PlanarPolygon =
        vwOuter.length >= 3 && ringArea(vwOuter) > 0
          ? { outer: vwOuter, holes: vwHoles }
          : p;
      const snappedParts = snapPolygon(simplified, s);
      const list = snappedById.get(k) ?? [];
      list.push(...snappedParts);
      snappedById.set(k, list);
    }
  }

  const squared = [...snappedById.entries()].sort((a, b) => {
    const areaA = a[1].reduce((sum, p) => sum + polygonArea(p), 0);
    const areaB = b[1].reduce((sum, p) => sum + polygonArea(p), 0);
    return areaB - areaA || a[0] - b[0];
  });

  const out: Array<[number, PlanarPolygon[]]> = [];
  const placed: PlanarPolygon[] = [];

  for (const [k, parts] of [...huts, ...squared]) {
    const clipped = subtractPolygons(parts, placed).filter(
      (p) => polygonArea(p) >= s.min_area,
    );
    if (clipped.length > 0) {
      placed.push(...clipped);
      out.push([k, clipped]);
    }
  }
  return { found: out, rounds };
};

const burnFills = (
  labels: Int32Array,
  height: number,
  width: number,
  s: RegularSettings,
  keep: Set<number>,
): Int32Array => {
  const out = labels.slice();
  const mask = new Uint8Array(height * width);

  for (const [k, polys] of pixelOutlines(
    labels,
    height,
    width,
    s.fill_simplify,
  )) {
    if (keep.has(k)) continue;
    for (const p of polys) {
      if (polygonArea(p) < s.fill_min_area) continue;
      const axis = wallAxis(p);
      const filled = squaredWithFill(p, axis, s, [s.fill_share, s.fill_area]);
      const plain = squaredWithFill(p, axis, s, null);
      if (!filled || !plain) continue;
      const added = subtractPolygons([filled], [plain]);
      const addedArea = added.reduce((sum, g) => sum + polygonArea(g), 0);
      if (addedArea < 1) continue;

      mask.fill(0);
      for (const addPoly of added) {
        rasterizePolygonToMask(
          [addPoly.outer, ...addPoly.holes],
          height,
          width,
          mask,
        );
      }
      for (let i = 0; i < out.length; i++) {
        if (mask[i] && out[i] === 0) out[i] = k;
      }
    }
  }
  return out;
};

const regularOutlines = (
  labels: Int32Array,
  height: number,
  width: number,
  s: RegularSettings,
): Array<[number, PlanarPolygon[]]> => {
  const first = squaredOutlines(labels, height, width, s);
  if (s.fill_share <= 0) return first.found;

  const keep = new Set<number>(first.rounds);
  for (const [k, parts] of first.found) {
    const maxVerts = Math.max(...parts.map((p) => p.outer.length), 0);
    if (maxVerts >= s.round_n) keep.add(k);
  }

  const burnt = burnFills(labels, height, width, s, keep);
  const second = squaredOutlines(burnt, height, width, s);
  const allOthers = second.found.map(([, parts]) => parts);
  const grown: PlanarPolygon[] = [];
  const refilled: Array<[number, PlanarPolygon[]]> = [];

  for (let i = 0; i < second.found.length; i++) {
    const [k, parts] = second.found[i];
    if (keep.has(k)) {
      refilled.push([k, parts]);
      continue;
    }
    const nextParts: PlanarPolygon[] = [];
    for (const p of parts) {
      const canFill =
        p.outer.length < s.round_n &&
        polygonArea(p) >= s.fill_min_area &&
        p.holes.length === 0;
      const q = canFill
        ? squaredWithFill(p, wallAxis(p), s, [s.refill_share, s.refill_area])
        : null;
      if (!q || polygonArea(q) <= polygonArea(p) + 0.5) {
        nextParts.push(p);
        continue;
      }
      const otherPolys = allOthers.filter((_, j) => j !== i).flat();
      const clippedQ = subtractPolygons([q], [...otherPolys, ...grown]);
      const added = subtractPolygons(clippedQ, [p]);
      grown.push(...added);
      nextParts.push(...(clippedQ.length > 0 ? clippedQ : [p]));
    }
    refilled.push([
      k,
      nextParts.map((p) => {
        const cleaned = straightRing(p.outer);
        return cleaned.length >= 3 && isSimplePolygonOuter(cleaned)
          ? { ...p, outer: cleaned }
          : p;
      }),
    ]);
  }
  return refilled;
};

const isSimplePolygonOuter = (outer: Point2D[]): boolean =>
  makeValidRingPolygons(outer).length === 1;

/** Vectorizes (4, H, W) uint8 maps into polygons and mean confidence scores (post.py:vectorise). */
export const vectoriseConvNextMaps = (
  maps: Uint8Array,
  height: number,
  width: number,
  settings: ConvNextSettings,
  minHolePx = 2.0,
): Array<{ polygon: PlanarPolygon; score: number }> => {
  const labels = convNextInstanceMap(maps, height, width, settings);
  let maxId = 0;
  for (let i = 0; i < labels.length; i++) {
    if (labels[i] > maxId) maxId = labels[i];
  }
  if (maxId <= 0) return [];

  const counts = new Int32Array(maxId + 1);
  const sums = new Float64Array(maxId + 1);
  const inv255 = 1 / 255;
  for (let i = 0; i < labels.length; i++) {
    const k = labels[i];
    if (k > 0) {
      counts[k]++;
      sums[k] += maps[i] * inv255;
    }
  }

  const regSettings = REGULAR_SETTINGS_BY_MODE[settings.outlines];
  const found = regSettings
    ? regularOutlines(labels, height, width, regSettings).map(
        ([k, parts]) =>
          [k, parts.map(snapPrecision)] as [number, PlanarPolygon[]],
      )
    : pixelOutlines(labels, height, width, PIXEL_SIMPLIFY_PX);

  const out: Array<{ polygon: PlanarPolygon; score: number }> = [];
  for (const [k, rawParts] of found) {
    const validParts: PlanarPolygon[] = [];
    for (const part of rawParts) {
      if (polygonArea(part) <= 0) continue;
      validParts.push({
        outer: part.outer,
        holes: part.holes.filter((h) => ringArea(h) >= minHolePx),
      });
    }
    if (validParts.length === 0) continue;
    const largest = validParts.reduce((best, cur) =>
      polygonArea(cur) > polygonArea(best) ? cur : best,
    );
    const score = sums[k] / Math.max(counts[k], 1);
    out.push({ polygon: largest, score });
  }
  return out;
};

/** Block iterator (`post.py:blocks`) splitting `(height, width)` into 1024px cores with 64px margin. */
const iterateBlocks = (
  height: number,
  width: number,
): Array<{
  core: readonly [r0: number, c0: number, r1: number, c1: number];
  region: readonly [rr0: number, rc0: number, rr1: number, rc1: number];
}> => {
  const result: Array<{
    core: readonly [number, number, number, number];
    region: readonly [number, number, number, number];
  }> = [];
  for (let r = 0; r < height; r += BLOCK_SIZE) {
    for (let c = 0; c < width; c += BLOCK_SIZE) {
      const r1 = Math.min(r + BLOCK_SIZE, height);
      const c1 = Math.min(c + BLOCK_SIZE, width);
      result.push({
        core: [r, c, r1, c1],
        region: [
          Math.max(r - BLOCK_MARGIN, 0),
          Math.max(c - BLOCK_MARGIN, 0),
          Math.min(r1 + BLOCK_MARGIN, height),
          Math.min(c1 + BLOCK_MARGIN, width),
        ],
      });
    }
  }
  return result;
};

const cropRgbRegion = (
  rgb: Uint8Array,
  covered: Uint8Array,
  fullWidth: number,
  rr0: number,
  rc0: number,
  rr1: number,
  rc1: number,
): { rgb: Uint8Array; covered: Uint8Array } => {
  const bh = rr1 - rr0;
  const bw = rc1 - rc0;
  const subRgb = new Uint8Array(bh * bw * 3);
  const subCov = new Uint8Array(bh * bw);
  for (let r = 0; r < bh; r++) {
    const srcStart = (rr0 + r) * fullWidth + rc0;
    const dstStart = r * bw;
    subRgb.set(rgb.subarray(srcStart * 3, (srcStart + bw) * 3), dstStart * 3);
    subCov.set(covered.subarray(srcStart, srcStart + bw), dstStart);
  }
  return { rgb: subRgb, covered: subCov };
};

const CONVNEXT_CONTRACT_MARKERS = [
  "dinov3_convnext_buildings",
  "dinov3-convnext-buildings",
  "lundai_convnext_buildings",
  "lundai-convnext-buildings",
];

let cachedConvNextRun: {
  key: string;
  blockMaps: Map<number, Uint8Array>;
} | null = null;

export const dinov3ConvnextBuildingsAdapter: BrowserModelAdapter = {
  id: "dinov3_convnext_buildings",
  title: "DINOv3 ConvNeXt buildings",
  matches: (model) => matchesModelContract(model, CONVNEXT_CONTRACT_MARKERS),
  predict: async ({
    mosaic: rawMosaic,
    runner,
    model,
    params,
    signal,
    onProgress,
  }) => {
    const mosaic = resampleMosaicToModelGsd(rawMosaic);
    const settings = resolveConvNextSettings(params, model);
    const cacheKey = mosaicCacheKey(model, settings.sliding_stride, mosaic);
    const canReuseMaps = cachedConvNextRun?.key === cacheKey;
    const blockMapStore = canReuseMaps
      ? cachedConvNextRun!.blockMaps
      : new Map<number, Uint8Array>();
    const blocks = iterateBlocks(mosaic.height, mosaic.width);
    const features: GeoJSON.Feature[] = [];

    for (let bIdx = 0; bIdx < blocks.length; bIdx++) {
      if (signal.aborted) {
        throw new DOMException("Aborted", "AbortError");
      }
      const { core, region } = blocks[bIdx];
      const [r0, c0, r1, c1] = core;
      const [rr0, rc0, rr1, rc1] = region;
      const bh = rr1 - rr0;
      const bw = rc1 - rc0;
      const cropped = cropRgbRegion(
        mosaic.rgb,
        mosaic.covered,
        mosaic.width,
        rr0,
        rc0,
        rr1,
        rc1,
      );
      if (!cropped.covered.some((v) => v > 0)) continue;

      let maps = blockMapStore.get(bIdx);
      const mapH = 2 * bh;
      const mapW = 2 * bw;
      const mapPlane = mapH * mapW;

      if (!maps) {
        maps = await predictConvNextMaps(
          runner,
          cropped.rgb,
          bh,
          bw,
          settings.sliding_stride,
          signal,
          (done, total) => {
            const blockSuffix =
              blocks.length > 1 ? ` (block ${bIdx + 1}/${blocks.length})` : "";
            onProgress?.(
              "run",
              `Running the model (${done}/${total})${blockSuffix}`,
            );
          },
        );

        // Zero out un-imaged pixels (missing 404 edge tiles) on the 2x interior/perimeter maps.
        for (let mr = 0; mr < mapH; mr++) {
          const sr = mr >> 1;
          const covRow = sr * bw;
          const mapRow = mr * mapW;
          for (let mc = 0; mc < mapW; mc++) {
            if (!cropped.covered[covRow + (mc >> 1)]) {
              maps[mapRow + mc] = 0;
              maps[mapPlane + mapRow + mc] = 0;
            }
          }
        }
        blockMapStore.set(bIdx, maps);
      } else {
        onProgress?.("run", "Reusing model output");
      }

      onProgress?.("postprocess", "Building outlines");
      const mapToMosaic: AffineTransform = composeAffine(
        translateAffine(rc0, rr0),
        scaleAffine(0.5),
      );
      const mapToEpsg3857: AffineTransform = composeAffine(
        mosaic.transform ?? IDENTITY_AFFINE,
        mapToMosaic,
      );

      const detections = vectoriseConvNextMaps(maps, mapH, mapW, settings);
      for (const { polygon, score } of detections) {
        const repInMap = representativePoint(polygon);
        const repCol = rc0 + repInMap[0] * 0.5;
        const repRow = rr0 + repInMap[1] * 0.5;
        // Core ownership check (`core.covers(polygon.representative_point())`)
        if (repCol < c0 || repCol > c1 || repRow < r0 || repRow > r1) {
          continue;
        }
        const geometry = planarPolygonToWgs84GeoJSON(polygon, mapToEpsg3857);
        features.push({
          type: "Feature",
          geometry,
          properties: {
            class: 1,
            confidence: Number(score.toFixed(4)),
          },
        });
      }
    }

    if (!canReuseMaps) {
      cachedConvNextRun = { key: cacheKey, blockMaps: blockMapStore };
    }

    return {
      type: "FeatureCollection",
      features,
    };
  },
};
