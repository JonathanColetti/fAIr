import {
  expit,
  matchesModelContract,
  mosaicCacheKey,
} from "@/features/try-fair/browser-inference/adapters/shared";
import {
  planarPolygonToWgs84GeoJSON,
  traceLabelMapPolygons,
} from "@/features/try-fair/browser-inference/polygon-ops";
import { connectedComponents } from "@/features/try-fair/browser-inference/raster-ops";
import type {
  BrowserModelAdapter,
  ModelSessionRunner,
} from "@/features/try-fair/browser-inference/types";

const MODEL_INPUT_SIZE = 256;
const SLIDING_STEP = 128;
const IMAGENET_MEAN = [0.485, 0.456, 0.406] as const;
const IMAGENET_STD = [0.229, 0.224, 0.225] as const;
const MASK_CHANNEL = 0;
const CENTRENESS_CHANNEL = 3;

export const DEFAULT_UNET_CONFIDENCE_THRESHOLD = 0.5;
export const DEFAULT_UNET_SEED_H = 0.4;
export const DEFAULT_UNET_MIN_INSTANCE_PX = 30;

export { expit };

/** 2D periodic Hann weights (decode.py:hann_window); half-stride shifts sum to 1. */
export const hannWindow2D = (size: number): Float64Array => {
  const w1d = new Float64Array(size);
  for (let i = 0; i < size; i++) {
    const s = Math.sin((Math.PI * i) / size);
    w1d[i] = s * s;
  }
  const out = new Float64Array(size * size);
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      out[r * size + c] = w1d[r] * w1d[c];
    }
  }
  return out;
};

const reflectNumpy = (index: number, length: number): number => {
  if (length <= 1) return 0;
  let i = index;
  const period = 2 * (length - 1);
  i = ((i % period) + period) % period;
  return i >= length ? period - i : i;
};

const extractNormalisedPatch = (
  rgb: Uint8Array,
  height: number,
  width: number,
  y0: number,
  x0: number,
  stepPad: number,
): Float32Array => {
  const plane = MODEL_INPUT_SIZE * MODEL_INPUT_SIZE;
  const out = new Float32Array(3 * plane);
  for (let r = 0; r < MODEL_INPUT_SIZE; r++) {
    const sr = reflectNumpy(y0 + r - stepPad, height);
    for (let c = 0; c < MODEL_INPUT_SIZE; c++) {
      const sc = reflectNumpy(x0 + c - stepPad, width);
      const sIdx = (sr * width + sc) * 3;
      const dIdx = r * MODEL_INPUT_SIZE + c;
      out[dIdx] = (rgb[sIdx] / 255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
      out[plane + dIdx] =
        (rgb[sIdx + 1] / 255 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
      out[2 * plane + dIdx] =
        (rgb[sIdx + 2] / 255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
    }
  }
  return out;
};

const D4_TRANSFORMS: ReadonlyArray<readonly [turns: number, flip: boolean]> = [
  [0, false],
  [0, true],
  [1, false],
  [1, true],
  [2, false],
  [2, true],
  [3, false],
  [3, true],
];

const transformPatch2D = (
  src: Float32Array,
  size: number,
  turns: number,
  flip: boolean,
): Float32Array => {
  const out = new Float32Array(size * size);
  const k = ((turns % 4) + 4) % 4;
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      let rr = r;
      let cc = c;
      for (let t = 0; t < k; t++) {
        const nextR = size - 1 - cc;
        const nextC = rr;
        rr = nextR;
        cc = nextC;
      }
      if (flip) cc = size - 1 - cc;
      out[rr * size + cc] = src[r * size + c];
    }
  }
  return out;
};

const inverseTransformPatch2D = (
  src: Float32Array,
  size: number,
  turns: number,
  flip: boolean,
): Float32Array => {
  const unflipped = new Float32Array(size * size);
  if (flip) {
    for (let r = 0; r < size; r++) {
      for (let c = 0; c < size; c++) {
        unflipped[r * size + (size - 1 - c)] = src[r * size + c];
      }
    }
  } else {
    unflipped.set(src);
  }
  return transformPatch2D(unflipped, size, -turns, false);
};

export const slidingUnetProbabilities = async (
  runner: ModelSessionRunner,
  rgb: Uint8Array,
  height: number,
  width: number,
  tta: boolean,
  signal?: AbortSignal,
  onProgress?: (done: number, total: number) => void,
): Promise<{ maskProb: Float32Array; centrenessProb: Float32Array }> => {
  const size = MODEL_INPUT_SIZE;
  const step = SLIDING_STEP;
  const remH = (step - (height % step)) % step;
  const remW = (step - (width % step)) % step;
  const padH = height + step + step + remH;
  const padW = width + step + step + remW;

  const weight = hannWindow2D(size);
  const maskAcc = new Float64Array(padH * padW);
  const centreAcc = new Float64Array(padH * padW);
  const totalAcc = new Float64Array(padH * padW);

  const coords: Array<readonly [y: number, x: number]> = [];
  for (let y = 0; y <= padH - size; y += step) {
    for (let x = 0; x <= padW - size; x += step) {
      coords.push([y, x]);
    }
  }

  const plane = size * size;
  for (let idx = 0; idx < coords.length; idx++) {
    if (signal?.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }
    const [y, x] = coords[idx];
    const patch = extractNormalisedPatch(rgb, height, width, y, x, step);

    let maskWin: Float32Array;
    let centreWin: Float32Array;

    if (tta) {
      const batch = new Float32Array(8 * 3 * plane);
      for (let v = 0; v < 8; v++) {
        const [turns, flip] = D4_TRANSFORMS[v];
        for (let ch = 0; ch < 3; ch++) {
          const transformed = transformPatch2D(
            patch.subarray(ch * plane, (ch + 1) * plane),
            size,
            turns,
            flip,
          );
          batch.set(transformed, (v * 3 + ch) * plane);
        }
      }
      const { primary } = await runner(batch, [8, 3, size, size]);
      const numCh = Number(primary.dims[1] ?? 4);
      maskWin = new Float32Array(plane);
      centreWin = new Float32Array(plane);
      const cCh = Math.min(CENTRENESS_CHANNEL, numCh - 1);

      for (let v = 0; v < 8; v++) {
        const [turns, flip] = D4_TRANSFORMS[v];
        const base = v * numCh * plane;
        const mRaw = new Float32Array(plane);
        const cRaw = new Float32Array(plane);
        for (let i = 0; i < plane; i++) {
          mRaw[i] = expit(primary.data[base + MASK_CHANNEL * plane + i]);
          cRaw[i] = expit(primary.data[base + cCh * plane + i]);
        }
        const mRestored = inverseTransformPatch2D(mRaw, size, turns, flip);
        const cRestored = inverseTransformPatch2D(cRaw, size, turns, flip);
        for (let i = 0; i < plane; i++) {
          maskWin[i] += mRestored[i] / 8;
          centreWin[i] += cRestored[i] / 8;
        }
      }
    } else {
      const { primary } = await runner(patch, [1, 3, size, size]);
      const numCh = Number(primary.dims[1] ?? 4);
      const cCh = Math.min(CENTRENESS_CHANNEL, numCh - 1);
      maskWin = new Float32Array(plane);
      centreWin = new Float32Array(plane);
      for (let i = 0; i < plane; i++) {
        maskWin[i] = expit(primary.data[MASK_CHANNEL * plane + i]);
        centreWin[i] = expit(primary.data[cCh * plane + i]);
      }
    }

    for (let r = 0; r < size; r++) {
      const dstRow = (y + r) * padW + x;
      const srcRow = r * size;
      for (let c = 0; c < size; c++) {
        const w = weight[srcRow + c];
        maskAcc[dstRow + c] += maskWin[srcRow + c] * w;
        centreAcc[dstRow + c] += centreWin[srcRow + c] * w;
        totalAcc[dstRow + c] += w;
      }
    }

    onProgress?.(idx + 1, coords.length);
  }

  const outPlane = height * width;
  const maskProb = new Float32Array(outPlane);
  const centrenessProb = new Float32Array(outPlane);

  for (let r = 0; r < height; r++) {
    const srcRow = (step + r) * padW + step;
    const dstRow = r * width;
    for (let c = 0; c < width; c++) {
      const tot = totalAcc[srcRow + c];
      maskProb[dstRow + c] = tot > 0 ? maskAcc[srcRow + c] / tot : 0;
      centrenessProb[dstRow + c] = tot > 0 ? centreAcc[srcRow + c] / tot : 0;
    }
  }
  return { maskProb, centrenessProb };
};

/** 8-connected greyscale h-maxima, matching skimage.morphology.h_maxima(image, h). */
export const hMaxima8 = (
  image: Float64Array,
  height: number,
  width: number,
  h: number,
): Uint8Array => {
  const n = height * width;
  const marker = new Float64Array(n);
  for (let i = 0; i < n; i++) marker[i] = image[i] - h;

  const fwdOffsets = [
    [-1, -1],
    [-1, 0],
    [-1, 1],
    [0, -1],
  ] as const;
  const bwdOffsets = [
    [1, 1],
    [1, 0],
    [1, -1],
    [0, 1],
  ] as const;

  for (let r = 0; r < height; r++) {
    for (let c = 0; c < width; c++) {
      const idx = r * width + c;
      let maxVal = marker[idx];
      for (const [dr, dc] of fwdOffsets) {
        const nr = r + dr;
        const nc = c + dc;
        if (nr >= 0 && nr < height && nc >= 0 && nc < width) {
          const v = marker[nr * width + nc];
          if (v > maxVal) maxVal = v;
        }
      }
      marker[idx] = Math.min(maxVal, image[idx]);
    }
  }

  const queue: number[] = [];
  for (let r = height - 1; r >= 0; r--) {
    for (let c = width - 1; c >= 0; c--) {
      const idx = r * width + c;
      let maxVal = marker[idx];
      for (const [dr, dc] of bwdOffsets) {
        const nr = r + dr;
        const nc = c + dc;
        if (nr >= 0 && nr < height && nc >= 0 && nc < width) {
          const v = marker[nr * width + nc];
          if (v > maxVal) maxVal = v;
        }
      }
      marker[idx] = Math.min(maxVal, image[idx]);

      for (const [dr, dc] of bwdOffsets) {
        const nr = r + dr;
        const nc = c + dc;
        if (nr >= 0 && nr < height && nc >= 0 && nc < width) {
          const nb = nr * width + nc;
          if (marker[nb] < marker[idx] && marker[nb] < image[nb]) {
            queue.push(idx);
            break;
          }
        }
      }
    }
  }

  let head = 0;
  while (head < queue.length) {
    const idx = queue[head++];
    const r = Math.trunc(idx / width);
    const c = idx - r * width;
    const val = marker[idx];

    for (let dr = -1; dr <= 1; dr++) {
      const nr = r + dr;
      if (nr < 0 || nr >= height) continue;
      for (let dc = -1; dc <= 1; dc++) {
        if (dr === 0 && dc === 0) continue;
        const nc = c + dc;
        if (nc < 0 || nc >= width) continue;
        const nb = nr * width + nc;
        if (marker[nb] < val && image[nb] !== marker[nb]) {
          const next = Math.min(val, image[nb]);
          if (next > marker[nb]) {
            marker[nb] = next;
            queue.push(nb);
          }
        }
      }
    }
  }

  const eps = 1e-12;
  const out = new Uint8Array(n);
  if (h <= 0) return out;
  for (let i = 0; i < n; i++) {
    if (image[i] - marker[i] >= h - eps) out[i] = 1;
  }
  return out;
};

/** 2D Euclidean distance transform, matching scipy.ndimage.distance_transform_edt(mask). */
export const exactEdt2D = (
  mask: Uint8Array,
  height: number,
  width: number,
): Float64Array => {
  const INF = 1e12;
  const f = new Float64Array(Math.max(height, width));
  const d = new Float64Array(Math.max(height, width));
  const v = new Int32Array(Math.max(height, width));
  const z = new Float64Array(Math.max(height, width) + 1);

  const edt1D = (n: number) => {
    let k = 0;
    v[0] = 0;
    z[0] = -INF;
    z[1] = INF;
    for (let q = 1; q < n; q++) {
      let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      while (s <= z[k]) {
        k--;
        s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      }
      k++;
      v[k] = q;
      z[k] = s;
      z[k + 1] = INF;
    }
    k = 0;
    for (let q = 0; q < n; q++) {
      while (z[k + 1] < q) k++;
      const dx = q - v[k];
      d[q] = dx * dx + f[v[k]];
    }
  };

  const grid = new Float64Array(height * width);
  for (let c = 0; c < width; c++) {
    for (let r = 0; r < height; r++) {
      f[r] = mask[r * width + c] ? INF : 0;
    }
    edt1D(height);
    for (let r = 0; r < height; r++) {
      grid[r * width + c] = d[r];
    }
  }

  for (let r = 0; r < height; r++) {
    const base = r * width;
    for (let c = 0; c < width; c++) {
      f[c] = grid[base + c];
    }
    edt1D(width);
    for (let c = 0; c < width; c++) {
      grid[base + c] = Math.sqrt(d[c]);
    }
  }
  return grid;
};

/** Seeded watershed on `elevation` inside `mask` (skimage.segmentation.watershed). */
const seededMaskWatershed = (
  elevation: Float64Array,
  seeds: Int32Array,
  mask: Uint8Array,
  height: number,
  width: number,
): Int32Array => {
  const labels = seeds.slice();
  const inQueue = new Uint8Array(height * width);

  // Binary min-heap over `(priority, seq, idx)`
  const heapIdx: number[] = [];
  const heapPri: number[] = [];
  const heapSeq: number[] = [];
  let seqCounter = 0;

  const swap = (i: number, j: number) => {
    const ti = heapIdx[i];
    heapIdx[i] = heapIdx[j];
    heapIdx[j] = ti;
    const tp = heapPri[i];
    heapPri[i] = heapPri[j];
    heapPri[j] = tp;
    const ts = heapSeq[i];
    heapSeq[i] = heapSeq[j];
    heapSeq[j] = ts;
  };

  const less = (i: number, j: number) =>
    heapPri[i] < heapPri[j] ||
    (heapPri[i] === heapPri[j] && heapSeq[i] < heapSeq[j]);

  const push = (idx: number, pri: number) => {
    let cur = heapIdx.length;
    heapIdx.push(idx);
    heapPri.push(pri);
    heapSeq.push(seqCounter++);
    while (cur > 0) {
      const parent = (cur - 1) >> 1;
      if (!less(cur, parent)) break;
      swap(cur, parent);
      cur = parent;
    }
  };

  const pop = (): number => {
    const top = heapIdx[0];
    const last = heapIdx.length - 1;
    if (last === 0) {
      heapIdx.pop();
      heapPri.pop();
      heapSeq.pop();
      return top;
    }
    heapIdx[0] = heapIdx.pop()!;
    heapPri[0] = heapPri.pop()!;
    heapSeq[0] = heapSeq.pop()!;
    let cur = 0;
    const len = heapIdx.length;
    for (;;) {
      const left = cur * 2 + 1;
      const right = left + 1;
      let smallest = cur;
      if (left < len && less(left, smallest)) smallest = left;
      if (right < len && less(right, smallest)) smallest = right;
      if (smallest === cur) break;
      swap(cur, smallest);
      cur = smallest;
    }
    return top;
  };

  for (let idx = 0; idx < labels.length; idx++) {
    if (labels[idx] > 0 && mask[idx]) {
      inQueue[idx] = 1;
      push(idx, elevation[idx]);
    } else {
      labels[idx] = 0;
    }
  }

  const dirs = [
    [-1, 0],
    [1, 0],
    [0, -1],
    [0, 1],
  ] as const;

  while (heapIdx.length > 0) {
    const cur = pop();
    const r = Math.trunc(cur / width);
    const c = cur - r * width;
    const lab = labels[cur];

    for (const [dr, dc] of dirs) {
      const nr = r + dr;
      const nc = c + dc;
      if (nr < 0 || nr >= height || nc < 0 || nc >= width) continue;
      const nb = nr * width + nc;
      if (!mask[nb] || inQueue[nb]) continue;
      labels[nb] = lab;
      inQueue[nb] = 1;
      push(nb, elevation[nb]);
    }
  }

  return labels;
};

/** Instance decoding from mask and centreness maps (unet_effb4_buildings/decode.py:decode). */
export const decodeUnetInstances = (
  maskProb: Float32Array,
  centrenessProb: Float32Array,
  height: number,
  width: number,
  threshold = DEFAULT_UNET_CONFIDENCE_THRESHOLD,
  seedH = DEFAULT_UNET_SEED_H,
  minInstancePx = DEFAULT_UNET_MIN_INSTANCE_PX,
): Int32Array => {
  const n = height * width;
  const mask = new Uint8Array(n);
  let minInside = Infinity;
  let anyMask = false;

  for (let i = 0; i < n; i++) {
    if (maskProb[i] > threshold) {
      mask[i] = 1;
      anyMask = true;
      if (centrenessProb[i] < minInside) minInside = centrenessProb[i];
    }
  }
  if (!anyMask) return new Int32Array(n);

  const centreness = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    centreness[i] = mask[i] ? centrenessProb[i] : minInside;
  }

  const hMax = hMaxima8(centreness, height, width, seedH);
  const seedMask = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (hMax[i] && mask[i]) seedMask[i] = 1;
  }

  let { count: seedCount, labels: seeds } = connectedComponents(
    seedMask,
    height,
    width,
    4,
  );
  if (seedCount === 0) {
    ({ labels: seeds } = connectedComponents(mask, height, width, 4));
  }

  const edt = exactEdt2D(mask, height, width);
  const negEdt = new Float64Array(n);
  for (let i = 0; i < n; i++) negEdt[i] = -edt[i];

  const labels = seededMaskWatershed(negEdt, seeds, mask, height, width);
  let maxId = 0;
  for (let i = 0; i < n; i++) {
    if (labels[i] > maxId) maxId = labels[i];
  }
  if (maxId === 0) return labels;

  const sizes = new Int32Array(maxId + 1);
  for (let i = 0; i < n; i++) {
    if (labels[i] > 0) sizes[labels[i]]++;
  }
  for (let i = 0; i < n; i++) {
    const id = labels[i];
    if (id > 0 && sizes[id] < minInstancePx) labels[i] = 0;
  }
  return labels;
};

const UNET_EFFB4_MARKERS = ["unet_effb4_buildings", "unet-effb4-buildings"];

let cachedUnetRun: {
  key: string;
  maskProb: Float32Array;
  centrenessProb: Float32Array;
} | null = null;

export const unetEffb4BuildingsAdapter: BrowserModelAdapter = {
  id: "unet_effb4_buildings",
  title: "UNet EfficientNet-B4 buildings",
  matches: (model) => matchesModelContract(model, UNET_EFFB4_MARKERS),
  predict: async ({ mosaic, runner, model, params, signal, onProgress }) => {
    const hyper = model.properties["mlm:hyperparameters"] ?? {};
    const threshold = Number(
      params.confidence_threshold ??
        hyper["inference.confidence_threshold"] ??
        DEFAULT_UNET_CONFIDENCE_THRESHOLD,
    );
    const seedH = Number(
      params.seed_h ?? hyper["inference.seed_h"] ?? DEFAULT_UNET_SEED_H,
    );
    const minInstancePx = Math.max(
      0,
      Math.round(
        Number(
          params.min_instance_px ??
            hyper["inference.min_instance_px"] ??
            DEFAULT_UNET_MIN_INSTANCE_PX,
        ),
      ),
    );
    const tta = Boolean(params.tta ?? hyper["inference.tta"] ?? false);
    const cacheKey = mosaicCacheKey(model, `tta=${tta ? 1 : 0}`, mosaic);

    let maskProb: Float32Array;
    let centrenessProb: Float32Array;

    if (cachedUnetRun?.key === cacheKey) {
      onProgress?.("run", "Reusing model output");
      maskProb = cachedUnetRun.maskProb;
      centrenessProb = cachedUnetRun.centrenessProb;
    } else {
      ({ maskProb, centrenessProb } = await slidingUnetProbabilities(
        runner,
        mosaic.rgb,
        mosaic.height,
        mosaic.width,
        tta,
        signal,
        (done, total) =>
          onProgress?.("run", `Running the model (${done}/${total})`),
      ));

      for (let i = 0; i < mosaic.covered.length; i++) {
        if (!mosaic.covered[i]) maskProb[i] = 0;
      }
      cachedUnetRun = { key: cacheKey, maskProb, centrenessProb };
    }

    onProgress?.("postprocess", "Building outlines");
    const labelMap = decodeUnetInstances(
      maskProb,
      centrenessProb,
      mosaic.height,
      mosaic.width,
      threshold,
      seedH,
      minInstancePx,
    );

    let maxId = 0;
    for (let i = 0; i < labelMap.length; i++) {
      if (labelMap[i] > maxId) maxId = labelMap[i];
    }
    const counts = new Int32Array(maxId + 1);
    const sums = new Float64Array(maxId + 1);
    for (let i = 0; i < labelMap.length; i++) {
      const k = labelMap[i];
      if (k > 0) {
        counts[k]++;
        sums[k] += maskProb[i];
      }
    }

    const byId = traceLabelMapPolygons(labelMap, mosaic.height, mosaic.width);
    const features: GeoJSON.Feature[] = [];
    for (const [id, polys] of byId.entries()) {
      const confidence = Number(
        (sums[id] / Math.max(counts[id], 1)).toFixed(4),
      );
      for (const poly of polys) {
        features.push({
          type: "Feature",
          geometry: planarPolygonToWgs84GeoJSON(poly, mosaic.transform),
          properties: {
            class: 1,
            confidence,
          },
        });
      }
    }

    return { type: "FeatureCollection", features };
  },
};
