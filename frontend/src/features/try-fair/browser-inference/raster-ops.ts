import type { Point2D } from "@/features/try-fair/browser-inference/polygon-ops";

/** Round-half-to-even, matching np.rint. */
export const rint = (value: number): number => {
  const floor = Math.floor(value);
  const diff = value - floor;
  if (Math.abs(diff - 0.5) < 1e-12) {
    return floor % 2 === 0 ? floor : floor + 1;
  }
  return Math.round(value);
};

/** Matches cv2.BORDER_REFLECT_101. */
export const reflect101 = (index: number, length: number): number => {
  if (length <= 1) return 0;
  let i = index;
  while (i < 0 || i >= length) {
    if (i < 0) i = -i;
    if (i >= length) i = 2 * length - 2 - i;
  }
  return i;
};

/** Matches cv2.BORDER_REFLECT. */
export const reflectBorder = (index: number, length: number): number => {
  if (length <= 1) return 0;
  let i = index;
  while (i < 0 || i >= length) {
    if (i < 0) i = -i - 1;
    if (i >= length) i = 2 * length - 1 - i;
  }
  return i;
};

export const dilateBoxBinary = (
  mask: Uint8Array,
  height: number,
  width: number,
  radius: number,
): Uint8Array => {
  const horiz = new Uint8Array(height * width);
  for (let r = 0; r < height; r++) {
    const rowOffset = r * width;
    let sum = 0;
    for (let c = 0; c <= Math.min(width - 1, radius); c++) {
      sum += mask[rowOffset + c];
    }
    for (let c = 0; c < width; c++) {
      horiz[rowOffset + c] = sum > 0 ? 1 : 0;
      const removeIdx = c - radius;
      if (removeIdx >= 0) sum -= mask[rowOffset + removeIdx];
      const addIdx = c + radius + 1;
      if (addIdx < width) sum += mask[rowOffset + addIdx];
    }
  }

  const out = new Uint8Array(height * width);
  for (let c = 0; c < width; c++) {
    let sum = 0;
    for (let r = 0; r <= Math.min(height - 1, radius); r++) {
      sum += horiz[r * width + c];
    }
    for (let r = 0; r < height; r++) {
      out[r * width + c] = sum > 0 ? 1 : 0;
      const removeIdx = r - radius;
      if (removeIdx >= 0) sum -= horiz[removeIdx * width + c];
      const addIdx = r + radius + 1;
      if (addIdx < height) sum += horiz[addIdx * width + c];
    }
  }
  return out;
};

/** Unnormalized 5x5 box sum with BORDER_REFLECT_101. */
export const boxSum5x5Reflect101 = (
  src: Float32Array,
  height: number,
  width: number,
): Float32Array => {
  const horiz = new Float32Array(height * width);
  for (let r = 0; r < height; r++) {
    const base = r * width;
    for (let c = 0; c < width; c++) {
      let s = 0;
      for (let dc = -2; dc <= 2; dc++) {
        s += src[base + reflect101(c + dc, width)];
      }
      horiz[base + c] = s;
    }
  }
  const out = new Float32Array(height * width);
  for (let r = 0; r < height; r++) {
    const r0 = reflect101(r - 2, height) * width;
    const r1 = reflect101(r - 1, height) * width;
    const r2 = r * width;
    const r3 = reflect101(r + 1, height) * width;
    const r4 = reflect101(r + 2, height) * width;
    for (let c = 0; c < width; c++) {
      out[r2 + c] =
        horiz[r0 + c] +
        horiz[r1 + c] +
        horiz[r2 + c] +
        horiz[r3 + c] +
        horiz[r4 + c];
    }
  }
  return out;
};

/** Separable Gaussian blur with BORDER_REFLECT, matching regular.py:cover. */
export const gaussianBlurReflect = (
  src: Float32Array,
  height: number,
  width: number,
  sigma: number,
  explicitRadius?: number,
): Float32Array => {
  if (sigma <= 0) return src.slice();
  const radius = explicitRadius ?? Math.trunc(4 * sigma + 0.5);
  const ksize = 2 * radius + 1;
  const kernel = new Float32Array(ksize);
  let ksum = 0;
  for (let i = -radius; i <= radius; i++) {
    const w = Math.exp(-0.5 * (i / sigma) ** 2);
    kernel[i + radius] = w;
    ksum += w;
  }
  for (let i = 0; i < ksize; i++) kernel[i] /= ksum;

  const horiz = new Float32Array(height * width);
  for (let r = 0; r < height; r++) {
    const base = r * width;
    for (let c = 0; c < width; c++) {
      let acc = 0;
      for (let d = -radius; d <= radius; d++) {
        acc += src[base + reflectBorder(c + d, width)] * kernel[d + radius];
      }
      horiz[base + c] = acc;
    }
  }

  const out = new Float32Array(height * width);
  for (let r = 0; r < height; r++) {
    const dstBase = r * width;
    for (let d = -radius; d <= radius; d++) {
      const srcBase = reflectBorder(r + d, height) * width;
      const kw = kernel[d + radius];
      for (let c = 0; c < width; c++) {
        out[dstBase + c] += horiz[srcBase + c] * kw;
      }
    }
  }
  return out;
};

/** Pixel-centre aligned bilinear upsampling matching cv2.INTER_LINEAR. */
export const upsampleBilinear = (
  src: Float32Array,
  srcH: number,
  srcW: number,
  factor: number,
): Float32Array => {
  if (factor <= 1) return src.slice();
  const dstH = srcH * factor;
  const dstW = srcW * factor;
  const out = new Float32Array(dstH * dstW);

  const x0s = new Int32Array(dstW);
  const x1s = new Int32Array(dstW);
  const fxs = new Float32Array(dstW);
  for (let dx = 0; dx < dstW; dx++) {
    const sx = Math.max(0, Math.min(srcW - 1, (dx + 0.5) / factor - 0.5));
    const x0 = Math.floor(sx);
    x0s[dx] = x0;
    x1s[dx] = Math.min(srcW - 1, x0 + 1);
    fxs[dx] = sx - x0;
  }

  for (let dy = 0; dy < dstH; dy++) {
    const sy = Math.max(0, Math.min(srcH - 1, (dy + 0.5) / factor - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(srcH - 1, y0 + 1);
    const fy = sy - y0;
    const wy0 = 1 - fy;
    const raw0 = y0 * srcW;
    const raw1 = y1 * srcW;
    const dstBase = dy * dstW;
    for (let dx = 0; dx < dstW; dx++) {
      const fx = fxs[dx];
      const wx0 = 1 - fx;
      const c0 = x0s[dx];
      const c1 = x1s[dx];
      const v0 = src[raw0 + c0] * wx0 + src[raw0 + c1] * fx;
      const v1 = src[raw1 + c0] * wx0 + src[raw1 + c1] * fx;
      out[dstBase + dx] = v0 * wy0 + v1 * fy;
    }
  }
  return out;
};

export const connectedComponents = (
  mask: Uint8Array,
  height: number,
  width: number,
  connectivity: 4 | 8 = 8,
): { count: number; labels: Int32Array } => {
  const labels = new Int32Array(height * width);
  const queue = new Int32Array(height * width);
  let count = 0;

  for (let idx = 0; idx < mask.length; idx++) {
    if (!mask[idx] || labels[idx] !== 0) continue;
    count++;
    labels[idx] = count;
    let head = 0;
    let tail = 0;
    queue[tail++] = idx;

    while (head < tail) {
      const cur = queue[head++];
      const r = Math.trunc(cur / width);
      const c = cur - r * width;

      if (r > 0) {
        const up = cur - width;
        if (mask[up] && labels[up] === 0) {
          labels[up] = count;
          queue[tail++] = up;
        }
      }
      if (r + 1 < height) {
        const down = cur + width;
        if (mask[down] && labels[down] === 0) {
          labels[down] = count;
          queue[tail++] = down;
        }
      }
      if (c > 0) {
        const left = cur - 1;
        if (mask[left] && labels[left] === 0) {
          labels[left] = count;
          queue[tail++] = left;
        }
      }
      if (c + 1 < width) {
        const right = cur + 1;
        if (mask[right] && labels[right] === 0) {
          labels[right] = count;
          queue[tail++] = right;
        }
      }

      if (connectivity === 8) {
        if (r > 0 && c > 0) {
          const nw = cur - width - 1;
          if (mask[nw] && labels[nw] === 0) {
            labels[nw] = count;
            queue[tail++] = nw;
          }
        }
        if (r > 0 && c + 1 < width) {
          const ne = cur - width + 1;
          if (mask[ne] && labels[ne] === 0) {
            labels[ne] = count;
            queue[tail++] = ne;
          }
        }
        if (r + 1 < height && c > 0) {
          const sw = cur + width - 1;
          if (mask[sw] && labels[sw] === 0) {
            labels[sw] = count;
            queue[tail++] = sw;
          }
        }
        if (r + 1 < height && c + 1 < width) {
          const se = cur + width + 1;
          if (mask[se] && labels[se] === 0) {
            labels[se] = count;
            queue[tail++] = se;
          }
        }
      }
    }
  }
  return { count, labels };
};

/** 256-bucket watershed matching cv2.watershed on a grayscale cost surface. Modifies `markers` in place. */
export const watershedMeyer = (
  gray: Uint8Array,
  markers: Int32Array,
  height: number,
  width: number,
): void => {
  if (height < 3 || width < 3) return;
  const WSHED = -1;
  const IN_QUEUE = -2;

  // Image border is marked as watershed boundary, matching OpenCV's guard frame.
  for (let c = 0; c < width; c++) {
    markers[c] = WSHED;
    markers[(height - 1) * width + c] = WSHED;
  }
  for (let r = 0; r < height; r++) {
    markers[r * width] = WSHED;
    markers[r * width + width - 1] = WSHED;
  }

  const heads = new Int32Array(256).fill(-1);
  const tails = new Int32Array(256).fill(-1);
  const next = new Int32Array(height * width).fill(-1);
  let activeBucket = 256;

  const push = (bucket: number, idx: number) => {
    next[idx] = -1;
    if (tails[bucket] < 0) {
      heads[bucket] = idx;
      tails[bucket] = idx;
    } else {
      next[tails[bucket]] = idx;
      tails[bucket] = idx;
    }
    if (bucket < activeBucket) activeBucket = bucket;
  };

  const offsets = [-width, width, -1, 1];

  for (let r = 1; r < height - 1; r++) {
    const base = r * width;
    for (let c = 1; c < width - 1; c++) {
      const idx = base + c;
      if (markers[idx] < 0) markers[idx] = 0;
      if (markers[idx] !== 0) continue;

      let minDiff = 256;
      const g = gray[idx];
      for (let k = 0; k < 4; k++) {
        const nb = idx + offsets[k];
        if (markers[nb] > 0) {
          const diff = Math.abs(g - gray[nb]);
          if (diff < minDiff) minDiff = diff;
        }
      }
      if (minDiff < 256) {
        markers[idx] = IN_QUEUE;
        push(minDiff, idx);
      }
    }
  }

  while (activeBucket < 256) {
    const idx = heads[activeBucket];
    if (idx < 0) {
      activeBucket++;
      continue;
    }
    heads[activeBucket] = next[idx];
    if (heads[activeBucket] < 0) {
      tails[activeBucket] = -1;
    }

    let label = 0;
    for (let k = 0; k < 4; k++) {
      const nbLab = markers[idx + offsets[k]];
      if (nbLab > 0) {
        if (label === 0) {
          label = nbLab;
        } else if (label !== nbLab) {
          label = WSHED;
          break;
        }
      }
    }
    markers[idx] = label;

    if (label > 0) {
      const g = gray[idx];
      for (let k = 0; k < 4; k++) {
        const nb = idx + offsets[k];
        if (markers[nb] === 0) {
          markers[nb] = IN_QUEUE;
          push(Math.abs(gray[nb] - g), nb);
        }
      }
    }
  }
};

export const dilateCross3x3Int32 = (
  src: Int32Array,
  height: number,
  width: number,
): Int32Array => {
  const out = new Int32Array(height * width);
  for (let r = 0; r < height; r++) {
    const base = r * width;
    for (let c = 0; c < width; c++) {
      const idx = base + c;
      let best = src[idx];
      if (r > 0 && src[idx - width] > best) best = src[idx - width];
      if (r + 1 < height && src[idx + width] > best) best = src[idx + width];
      if (c > 0 && src[idx - 1] > best) best = src[idx - 1];
      if (c + 1 < width && src[idx + 1] > best) best = src[idx + 1];
      out[idx] = best;
    }
  }
  return out;
};

/** Fills pixels whose centres (x + 0.5, y + 0.5) lie inside `rings`, matching rasterio.features.rasterize. */
export const rasterizePolygonToMask = (
  rings: ReadonlyArray<ReadonlyArray<Point2D>>,
  height: number,
  width: number,
  target: Uint8Array,
): void => {
  let minY = height;
  let maxY = -1;
  for (const ring of rings) {
    for (const [, y] of ring) {
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }
  const rStart = Math.max(0, Math.floor(minY));
  const rEnd = Math.min(height - 1, Math.ceil(maxY));
  const intersections: number[] = [];

  for (let r = rStart; r <= rEnd; r++) {
    const py = r + 0.5;
    intersections.length = 0;
    for (const ring of rings) {
      const n = ring.length;
      if (n < 3) continue;
      for (let i = 0; i < n; i++) {
        const [x0, y0] = ring[i];
        const [x1, y1] = ring[(i + 1) % n];
        if ((y0 <= py && y1 > py) || (y1 <= py && y0 > py)) {
          const t = (py - y0) / (y1 - y0);
          intersections.push(x0 + t * (x1 - x0));
        }
      }
    }
    if (intersections.length < 2) continue;
    intersections.sort((a, b) => a - b);
    const rowBase = r * width;
    for (let k = 0; k + 1 < intersections.length; k += 2) {
      const cStart = Math.max(0, Math.ceil(intersections[k] - 0.5));
      const cEnd = Math.min(width - 1, Math.floor(intersections[k + 1] - 0.5));
      for (let c = cStart; c <= cEnd; c++) {
        target[rowBase + c] = 1;
      }
    }
  }
};
