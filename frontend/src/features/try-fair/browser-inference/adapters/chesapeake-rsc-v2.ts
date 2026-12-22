import {
  matchesModelContract,
  mosaicCacheKey,
} from "@/features/try-fair/browser-inference/adapters/shared";
import {
  applyAffine,
  epsg3857ToLonLat,
  resampleMosaicToModelGsd,
} from "@/features/try-fair/browser-inference/geo-math";
import {
  type Point2D,
  simplifyPolylineDP,
} from "@/features/try-fair/browser-inference/polygon-ops";
import {
  connectedComponents,
  dilateBoxBinary,
  reflectBorder,
} from "@/features/try-fair/browser-inference/raster-ops";
import type {
  AffineTransform,
  BrowserModelAdapter,
  ModelSessionRunner,
} from "@/features/try-fair/browser-inference/types";

const ROAD_GSD_M = 0.6;
const PATCH_SIZE = 512;
const STRIDE = 256;
const DEFAULT_ROAD_THRESHOLD = 0.08;
const DEFAULT_MIN_ROAD_LENGTH_M = 10.0;

const paddedSize = (len: number): number =>
  Math.max(64, Math.ceil(len / 32) * 32);

const patchStarts = (extent: number): number[] => {
  const last = Math.max(0, extent - PATCH_SIZE);
  const set = new Set<number>();
  for (let p = 0; p <= last; p += STRIDE) set.add(p);
  set.add(last);
  return [...set].sort((a, b) => a - b);
};

const hanning1D = (n: number): Float32Array => {
  const out = new Float32Array(n);
  if (n <= 1) {
    out.fill(1);
    return out;
  }
  for (let i = 0; i < n; i++) {
    out[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1));
  }
  return out;
};

/** Blends two-class road logits across 512px overlapping patches (chesapeake_rsc_v2/inference.py). */
export const blendRoadProbabilities = async (
  runner: ModelSessionRunner,
  rgb: Uint8Array,
  covered: Uint8Array,
  height: number,
  width: number,
  signal?: AbortSignal,
  onProgress?: (done: number, total: number) => void,
): Promise<Float32Array> => {
  const h = Math.min(height, PATCH_SIZE);
  const w = Math.min(width, PATCH_SIZE);
  const padH = paddedSize(h);
  const padW = paddedSize(w);

  const hy = hanning1D(h);
  const hx = hanning1D(w);
  const weights = new Float32Array(h * w);
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      weights[r * w + c] = Math.max(hy[r] * hx[c], 1e-3);
    }
  }

  const score = new Float32Array(height * width);
  const weightSum = new Float32Array(height * width);
  const yStarts = patchStarts(height);
  const xStarts = patchStarts(width);
  const coords: Array<readonly [number, number]> = [];
  for (const y of yStarts) {
    for (const x of xStarts) coords.push([y, x]);
  }

  const padPlane = padH * padW;
  const batch = new Float32Array(3 * padPlane);

  for (let idx = 0; idx < coords.length; idx++) {
    if (signal?.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }
    const [y0, x0] = coords[idx];
    let anyValid = false;
    for (let r = 0; r < h && !anyValid; r++) {
      const base = (y0 + r) * width + x0;
      for (let c = 0; c < w; c++) {
        if (covered[base + c]) {
          anyValid = true;
          break;
        }
      }
    }
    if (!anyValid) {
      onProgress?.(idx + 1, coords.length);
      continue;
    }

    // Fill `[0, 1]` RGB and replicate border pixels to `(padH, padW)` (`_fill_batch`).
    for (let r = 0; r < padH; r++) {
      const sr = Math.min(r, h - 1);
      for (let c = 0; c < padW; c++) {
        const sc = Math.min(c, w - 1);
        const sIdx = ((y0 + sr) * width + (x0 + sc)) * 3;
        const dIdx = r * padW + c;
        batch[dIdx] = rgb[sIdx] / 255;
        batch[padPlane + dIdx] = rgb[sIdx + 1] / 255;
        batch[2 * padPlane + dIdx] = rgb[sIdx + 2] / 255;
      }
    }

    const { primary } = await runner(batch, [1, 3, padH, padW]);
    const outW = Number(primary.dims[3] ?? padW);
    const outH = Number(primary.dims[2] ?? padH);
    const outPlane = outH * outW;

    for (let r = 0; r < h; r++) {
      const dstRow = (y0 + r) * width + x0;
      const outRow = r * outW;
      const wRow = r * w;
      for (let c = 0; c < w; c++) {
        if (!covered[dstRow + c]) continue;
        const l0 = primary.data[outRow + c];
        const l1 = primary.data[outPlane + outRow + c];
        const diff = Math.max(-80, Math.min(80, l0 - l1));
        const prob = 1 / (1 + Math.exp(diff));
        const wt = weights[wRow + c];
        score[dstRow + c] += prob * wt;
        weightSum[dstRow + c] += wt;
      }
    }

    onProgress?.(idx + 1, coords.length);
  }

  for (let i = 0; i < score.length; i++) {
    score[i] /= Math.max(weightSum[i], 1e-3);
  }
  return score;
};

// 1D Gaussian / derivative kernel matching scipy.ndimage.gaussian_filter1d.
const gaussianKernel1D = (
  sigma: number,
  order: 0 | 1 | 2,
  radius: number,
): Float64Array => {
  const size = 2 * radius + 1;
  const g = new Float64Array(size);
  let sum = 0;
  for (let i = -radius; i <= radius; i++) {
    const v = Math.exp((-0.5 * (i * i)) / (sigma * sigma));
    g[i + radius] = v;
    sum += v;
  }
  for (let i = 0; i < size; i++) g[i] /= sum;
  if (order === 0) return g;

  const out = new Float64Array(size);
  const s2 = sigma * sigma;
  const s4 = s2 * s2;
  if (order === 1) {
    // Note: scipy's `correlate1d` flips the derivative sign vs convolution.
    for (let i = -radius; i <= radius; i++) {
      out[i + radius] = (-i / s2) * g[i + radius];
    }
    return out;
  }
  let mean2 = 0;
  for (let i = -radius; i <= radius; i++) {
    out[i + radius] = ((i * i - s2) / s4) * g[i + radius];
    mean2 += out[i + radius];
  }
  for (let i = 0; i < size; i++) out[i] -= mean2 / size;
  return out;
};

const filter2DSeparable = (
  src: Float32Array,
  height: number,
  width: number,
  ky: Float64Array,
  kx: Float64Array,
): Float32Array => {
  const rx = (kx.length - 1) >> 1;
  const ry = (ky.length - 1) >> 1;
  const tmp = new Float32Array(height * width);
  for (let r = 0; r < height; r++) {
    const base = r * width;
    for (let c = 0; c < width; c++) {
      let acc = 0;
      for (let d = -rx; d <= rx; d++) {
        acc += src[base + reflectBorder(c + d, width)] * kx[d + rx];
      }
      tmp[base + c] = acc;
    }
  }
  const out = new Float32Array(height * width);
  for (let r = 0; r < height; r++) {
    const dst = r * width;
    for (let d = -ry; d <= ry; d++) {
      const srcRow = reflectBorder(r + d, height) * width;
      const w = ky[d + ry];
      for (let c = 0; c < width; c++) {
        out[dst + c] += tmp[srcRow + c] * w;
      }
    }
  }
  return out;
};

const sampleBilinearNearest = (
  img: Float32Array,
  height: number,
  width: number,
  r: number,
  c: number,
): number => {
  const cr = Math.max(0, Math.min(height - 1, r));
  const cc = Math.max(0, Math.min(width - 1, c));
  const r0 = Math.floor(cr);
  const r1 = Math.min(height - 1, r0 + 1);
  const c0 = Math.floor(cc);
  const c1 = Math.min(width - 1, c0 + 1);
  const fr = cr - r0;
  const fc = cc - c0;
  return (
    img[r0 * width + c0] * (1 - fr) * (1 - fc) +
    img[r0 * width + c1] * (1 - fr) * fc +
    img[r1 * width + c0] * fr * (1 - fc) +
    img[r1 * width + c1] * fr * fc
  );
};

const erodeBoxBinary = (
  mask: Uint8Array,
  height: number,
  width: number,
  radius: number,
): Uint8Array => {
  const inv = new Uint8Array(mask.length);
  for (let i = 0; i < mask.length; i++) inv[i] = mask[i] ? 0 : 1;
  const dil = dilateBoxBinary(inv, height, width, radius);
  const out = new Uint8Array(mask.length);
  for (let i = 0; i < mask.length; i++) {
    // Keep border closed behaviour consistent with zero-outside erosion (`ndi.binary_closing`).
    const r = Math.trunc(i / width);
    const c = i - r * width;
    if (
      r < radius ||
      r >= height - radius ||
      c < radius ||
      c >= width - radius
    ) {
      out[i] = 0;
    } else {
      out[i] = dil[i] ? 0 : 1;
    }
  }
  return out;
};

/** Cross-road ridge detection (chesapeake_rsc_v2/centerlines.py:probability_ridges). */
export const detectProbabilityRidges = (
  probability: Float32Array,
  valid: Uint8Array,
  height: number,
  width: number,
  minimum: number,
): { ridges: Uint8Array; smoothed: Float32Array } => {
  const sigma = 1.4;
  const radius = 6;
  const k0 = gaussianKernel1D(sigma, 0, radius);
  const k1 = gaussianKernel1D(sigma, 1, radius);
  const k2 = gaussianKernel1D(sigma, 2, radius);

  const smoothed = filter2DSeparable(probability, height, width, k0, k0);
  const dyy = filter2DSeparable(probability, height, width, k2, k0);
  const dxx = filter2DSeparable(probability, height, width, k0, k2);
  const dyx = filter2DSeparable(probability, height, width, k1, k1);

  const peaks = new Uint8Array(height * width);
  for (let r = 0; r < height; r++) {
    const base = r * width;
    for (let c = 0; c < width; c++) {
      const idx = base + c;
      if (!valid[idx] || smoothed[idx] < minimum) continue;
      const angle = 0.5 * Math.atan2(2 * dyx[idx], dyy[idx] - dxx[idx]);
      const dr = -Math.sin(angle);
      const dc = Math.cos(angle);
      const s = smoothed[idx];
      const p1 = sampleBilinearNearest(smoothed, height, width, r + dr, c + dc);
      const p2 = sampleBilinearNearest(smoothed, height, width, r - dr, c - dc);
      if (s >= p1 && s >= p2) peaks[idx] = 1;
    }
  }

  const dilated = dilateBoxBinary(peaks, height, width, 1);
  const closed = erodeBoxBinary(dilated, height, width, 1);
  for (let i = 0; i < closed.length; i++) {
    if (!valid[i]) closed[i] = 0;
  }
  return { ridges: closed, smoothed };
};

/** Thins a binary road mask to a 1px skeleton (skimage.morphology.skeletonize). */
export const skeletonizeMask = (
  mask: Uint8Array,
  height: number,
  width: number,
): Uint8Array => {
  const img = new Uint8Array(height * width);
  img.set(mask);
  const toClear: number[] = [];
  let changed = true;

  while (changed) {
    changed = false;
    for (let pass = 0; pass < 2; pass++) {
      toClear.length = 0;
      for (let r = 1; r < height - 1; r++) {
        const base = r * width;
        for (let c = 1; c < width - 1; c++) {
          const idx = base + c;
          if (!img[idx]) continue;
          const p2 = img[idx - width];
          const p3 = img[idx - width + 1];
          const p4 = img[idx + 1];
          const p5 = img[idx + width + 1];
          const p6 = img[idx + width];
          const p7 = img[idx + width - 1];
          const p8 = img[idx - 1];
          const p9 = img[idx - width - 1];

          const neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
          if (neighbors < 2 || neighbors > 6) continue;

          const transitions =
            (!p2 && p3 ? 1 : 0) +
            (!p3 && p4 ? 1 : 0) +
            (!p4 && p5 ? 1 : 0) +
            (!p5 && p6 ? 1 : 0) +
            (!p6 && p7 ? 1 : 0) +
            (!p7 && p8 ? 1 : 0) +
            (!p8 && p9 ? 1 : 0) +
            (!p9 && p2 ? 1 : 0);
          if (transitions !== 1) continue;

          if (pass === 0) {
            if (p2 * p4 * p6 !== 0 || p4 * p6 * p8 !== 0) continue;
          } else {
            if (p2 * p4 * p8 !== 0 || p2 * p6 * p8 !== 0) continue;
          }
          toClear.push(idx);
        }
      }
      if (toClear.length > 0) {
        changed = true;
        for (const idx of toClear) img[idx] = 0;
      }
    }
  }
  return img;
};

/** Traces road centerlines and drops short disconnected spurs (centerlines.py:trace). */
export const traceRoadCenterlines = (
  roadMask: Uint8Array,
  height: number,
  width: number,
  transform: AffineTransform,
  smoothed: Float32Array,
  minLengthPx: number,
): GeoJSON.Feature[] => {
  const skeleton = skeletonizeMask(roadMask, height, width);
  const adj = new Map<number, number[]>();
  const addEdge = (u: number, v: number) => {
    const lu = adj.get(u);
    if (lu) lu.push(v);
    else adj.set(u, [v]);
    const lv = adj.get(v);
    if (lv) lv.push(u);
    else adj.set(v, [u]);
  };

  for (let r = 0; r < height; r++) {
    for (let c = 0; c < width; c++) {
      if (!skeleton[r * width + c]) continue;
      for (const [dr, dc] of [
        [0, 1],
        [1, 0],
        [1, 1],
        [1, -1],
      ] as const) {
        const nr = r + dr;
        const nc = c + dc;
        if (
          nr >= height ||
          nc < 0 ||
          nc >= width ||
          !skeleton[nr * width + nc]
        ) {
          continue;
        }
        if (
          dr !== 0 &&
          dc !== 0 &&
          (skeleton[r * width + nc] || skeleton[nr * width + c])
        ) {
          continue;
        }
        addEdge(r * width + c, nr * width + nc);
      }
    }
  }
  if (adj.size === 0) return [];

  const visitedEdges = new Set<string>();
  const edgeKey = (u: number, v: number) => (u < v ? `${u}:${v}` : `${v}:${u}`);
  const lines: number[][] = [];

  const traceChain = (start: number, second: number): number[] => {
    const chain = [start, second];
    visitedEdges.add(edgeKey(start, second));
    let prev = start;
    let cur = second;
    for (;;) {
      const nbs = adj.get(cur) ?? [];
      if (nbs.length !== 2) break;
      const next = nbs[0] === prev ? nbs[1] : nbs[0];
      const key = edgeKey(cur, next);
      if (visitedEdges.has(key)) break;
      visitedEdges.add(key);
      chain.push(next);
      prev = cur;
      cur = next;
    }
    return chain;
  };

  // Trace from endpoints and junctions (`degree !== 2`) first, then pure loops.
  for (const [u, nbs] of adj.entries()) {
    if (nbs.length === 2) continue;
    for (const v of nbs) {
      if (!visitedEdges.has(edgeKey(u, v))) {
        lines.push(traceChain(u, v));
      }
    }
  }
  for (const [u, nbs] of adj.entries()) {
    for (const v of nbs) {
      if (!visitedEdges.has(edgeKey(u, v))) {
        lines.push(traceChain(u, v));
      }
    }
  }

  const { labels: networks } = connectedComponents(skeleton, height, width, 8);
  const networkLength = new Map<number, number>();
  const lineLengths: number[] = [];

  for (const chain of lines) {
    let len = 0;
    for (let i = 1; i < chain.length; i++) {
      const r0 = Math.trunc(chain[i - 1] / width);
      const c0 = chain[i - 1] - r0 * width;
      const r1 = Math.trunc(chain[i] / width);
      const c1 = chain[i] - r1 * width;
      len += Math.hypot(c1 - c0, r1 - r0);
    }
    lineLengths.push(len);
    const net = networks[chain[0]];
    networkLength.set(net, (networkLength.get(net) ?? 0) + len);
  }

  const endpointDegree = new Map<number, number>();
  for (const chain of lines) {
    const start = chain[0];
    const end = chain[chain.length - 1];
    endpointDegree.set(start, (endpointDegree.get(start) ?? 0) + 1);
    endpointDegree.set(end, (endpointDegree.get(end) ?? 0) + 1);
  }

  const features: GeoJSON.Feature[] = [];
  for (let i = 0; i < lines.length; i++) {
    const chain = lines[i];
    const len = lineLengths[i];
    const net = networks[chain[0]];
    if ((networkLength.get(net) ?? 0) < minLengthPx) continue;

    const d0 = endpointDegree.get(chain[0]) ?? 0;
    const d1 = endpointDegree.get(chain[chain.length - 1]) ?? 0;
    const minDeg = Math.min(d0, d1);
    const maxDeg = Math.max(d0, d1);
    if (len < 4 && minDeg === 1 && maxDeg >= 3) continue;

    let probSum = 0;
    const pts: Point2D[] = [];
    for (const idx of chain) {
      probSum += smoothed[idx];
      const r = Math.trunc(idx / width);
      const c = idx - r * width;
      pts.push([c, r]);
    }
    const simplified = simplifyPolylineDP(pts, 0.5);
    if (simplified.length < 2) continue;

    const coordinates = simplified.map(([x, y]) => {
      const [mx, my] = applyAffine(transform, x + 0.5, y + 0.5);
      const [lon, lat] = epsg3857ToLonLat(mx, my);
      return [Number(lon.toFixed(7)), Number(lat.toFixed(7))];
    });

    features.push({
      type: "Feature",
      geometry: {
        type: "LineString",
        coordinates,
      },
      properties: {
        class: 1,
        confidence: Number((probSum / chain.length).toFixed(4)),
      },
    });
  }
  return features;
};

const CHESAPEAKE_MARKERS = ["chesapeake_rsc_v2", "chesapeake-rsc-v2"];

let cachedChesapeakeRun: {
  key: string;
  probability: Float32Array;
} | null = null;

export const chesapeakeRscV2Adapter: BrowserModelAdapter = {
  id: "chesapeake_rsc_v2",
  title: "ChesapeakeRSC v2 roads",
  matches: (model) => matchesModelContract(model, CHESAPEAKE_MARKERS),
  predict: async ({
    mosaic: rawMosaic,
    runner,
    model,
    params,
    signal,
    onProgress,
  }) => {
    const hyper = model.properties["mlm:hyperparameters"] ?? {};
    const threshold = Number(
      params.confidence_threshold ??
        hyper["inference.confidence_threshold"] ??
        DEFAULT_ROAD_THRESHOLD,
    );
    const minRoadLengthM = Number(
      params.min_road_length_m ??
        hyper["inference.min_road_length_m"] ??
        DEFAULT_MIN_ROAD_LENGTH_M,
    );

    const mosaic = resampleMosaicToModelGsd(rawMosaic, {
      targetGsdM: ROAD_GSD_M,
    });
    const cacheKey = mosaicCacheKey(model, "0.6m", mosaic);

    let probability: Float32Array;
    if (cachedChesapeakeRun?.key === cacheKey) {
      onProgress?.("run", "Reusing model output");
      probability = cachedChesapeakeRun.probability;
    } else {
      probability = await blendRoadProbabilities(
        runner,
        mosaic.rgb,
        mosaic.covered,
        mosaic.height,
        mosaic.width,
        signal,
        (done, total) =>
          onProgress?.("run", `Running the model (${done}/${total})`),
      );
      cachedChesapeakeRun = { key: cacheKey, probability };
    }

    onProgress?.("postprocess", "Tracing roads");
    const { ridges, smoothed } = detectProbabilityRidges(
      probability,
      mosaic.covered,
      mosaic.height,
      mosaic.width,
      threshold,
    );
    const features = traceRoadCenterlines(
      ridges,
      mosaic.height,
      mosaic.width,
      mosaic.transform,
      smoothed,
      Math.max(0, minRoadLengthM) / ROAD_GSD_M,
    );

    return { type: "FeatureCollection", features };
  },
};
