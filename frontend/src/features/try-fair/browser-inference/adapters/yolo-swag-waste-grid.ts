import { matchesModelContract } from "@/features/try-fair/browser-inference/adapters/shared";
import {
  applyAffine,
  epsg3857ToLonLat,
  groundGsd,
} from "@/features/try-fair/browser-inference/geo-math";
import type { BrowserModelAdapter } from "@/features/try-fair/browser-inference/types";

const WASTE_INPUT_SIZE = 128;
const DEFAULT_CELL_SIZE_M = 5.0;
const DEFAULT_WASTE_THRESHOLD = 0.7;
const BATCH_SIZE = 16;

const resizeCellBilinear128 = (
  rgb: Uint8Array,
  mosaicW: number,
  mosaicH: number,
  c0: number,
  r0: number,
  c1: number,
  r1: number,
): Float32Array => {
  const cellW = Math.max(1, c1 - c0);
  const cellH = Math.max(1, r1 - r0);
  const plane = WASTE_INPUT_SIZE * WASTE_INPUT_SIZE;
  const out = new Float32Array(3 * plane);
  const scaleX = cellW / WASTE_INPUT_SIZE;
  const scaleY = cellH / WASTE_INPUT_SIZE;

  for (let dy = 0; dy < WASTE_INPUT_SIZE; dy++) {
    const sy = Math.max(
      0,
      Math.min(mosaicH - 1, r0 + (dy + 0.5) * scaleY - 0.5),
    );
    const y0 = Math.floor(sy);
    const y1 = Math.min(mosaicH - 1, y0 + 1);
    const fy = sy - y0;

    for (let dx = 0; dx < WASTE_INPUT_SIZE; dx++) {
      const sx = Math.max(
        0,
        Math.min(mosaicW - 1, c0 + (dx + 0.5) * scaleX - 0.5),
      );
      const x0 = Math.floor(sx);
      const x1 = Math.min(mosaicW - 1, x0 + 1);
      const fx = sx - x0;

      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const i00 = (y0 * mosaicW + x0) * 3;
      const i10 = (y0 * mosaicW + x1) * 3;
      const i01 = (y1 * mosaicW + x0) * 3;
      const i11 = (y1 * mosaicW + x1) * 3;

      const dIdx = dy * WASTE_INPUT_SIZE + dx;
      for (let ch = 0; ch < 3; ch++) {
        const val =
          rgb[i00 + ch] * w00 +
          rgb[i10 + ch] * w10 +
          rgb[i01 + ch] * w01 +
          rgb[i11 + ch] * w11;
        out[ch * plane + dIdx] = val / 255;
      }
    }
  }
  return out;
};

const extractWasteProbability = (c0: number, c1: number): number => {
  // If outputs are already softmax probabilities in [0, 1] summing to ~1, use directly; else apply softmax.
  if (
    c0 >= 0 &&
    c0 <= 1 &&
    c1 >= 0 &&
    c1 <= 1 &&
    Math.abs(c0 + c1 - 1) < 1e-2
  ) {
    return c1;
  }
  const m = Math.max(c0, c1);
  const e0 = Math.exp(c0 - m);
  const e1 = Math.exp(c1 - m);
  return e1 / (e0 + e1);
};

const WASTE_MARKERS = [
  "yolo_swag_waste_grid_segmentation",
  "yolo-swag-waste-grid-segmentation",
];

export const yoloSwagWasteGridAdapter: BrowserModelAdapter = {
  id: "yolo_swag_waste_grid_segmentation",
  title: "Solid waste grid",
  matches: (model) => matchesModelContract(model, WASTE_MARKERS),
  predict: async ({ mosaic, runner, model, params, signal, onProgress }) => {
    const hyper = model.properties["mlm:hyperparameters"] ?? {};
    const threshold = Number(
      params.confidence_threshold ??
        hyper["inference.confidence_threshold"] ??
        DEFAULT_WASTE_THRESHOLD,
    );
    const cellSizeM = Math.max(
      1,
      Number(
        params.cell_size_m ??
          hyper["inference.cell_size_m"] ??
          DEFAULT_CELL_SIZE_M,
      ),
    );

    const { gsd } = groundGsd(mosaic.width, mosaic.height, mosaic.transform);
    const cellPx = Math.max(4, cellSizeM / Math.max(gsd, 1e-4));

    const cells: Array<{
      c0: number;
      r0: number;
      c1: number;
      r1: number;
    }> = [];

    for (let r0 = 0; r0 < mosaic.height - 1; r0 += cellPx) {
      const r1 = Math.min(mosaic.height, r0 + cellPx);
      if (r1 - r0 < cellPx * 0.5) continue;
      for (let c0 = 0; c0 < mosaic.width - 1; c0 += cellPx) {
        const c1 = Math.min(mosaic.width, c0 + cellPx);
        if (c1 - c0 < cellPx * 0.5) continue;

        const ir0 = Math.floor(r0);
        const ir1 = Math.ceil(r1);
        const ic0 = Math.floor(c0);
        const ic1 = Math.ceil(c1);
        let covCount = 0;
        let totCount = 0;
        for (let rr = ir0; rr < ir1; rr++) {
          const base = rr * mosaic.width;
          for (let cc = ic0; cc < ic1; cc++) {
            totCount++;
            if (mosaic.covered[base + cc]) covCount++;
          }
        }
        if (totCount > 0 && covCount / totCount >= 0.8) {
          cells.push({ c0, r0, c1, r1 });
        }
      }
    }

    const features: GeoJSON.Feature[] = [];
    const perSample = 3 * WASTE_INPUT_SIZE * WASTE_INPUT_SIZE;

    for (let first = 0; first < cells.length; first += BATCH_SIZE) {
      if (signal.aborted) {
        throw new DOMException("Aborted", "AbortError");
      }
      const chunk = cells.slice(first, first + BATCH_SIZE);
      const batch = new Float32Array(chunk.length * perSample);
      for (let b = 0; b < chunk.length; b++) {
        const cell = chunk[b];
        const patch = resizeCellBilinear128(
          mosaic.rgb,
          mosaic.width,
          mosaic.height,
          cell.c0,
          cell.r0,
          cell.c1,
          cell.r1,
        );
        batch.set(patch, b * perSample);
      }

      const { primary } = await runner(batch, [
        chunk.length,
        3,
        WASTE_INPUT_SIZE,
        WASTE_INPUT_SIZE,
      ]);

      for (let b = 0; b < chunk.length; b++) {
        const bg = primary.data[b * 2];
        const waste = primary.data[b * 2 + 1];
        const prob = extractWasteProbability(bg, waste);
        if (prob < threshold) continue;

        const { c0, r0, c1, r1 } = chunk[b];
        const corners = [
          [c0, r1],
          [c1, r1],
          [c1, r0],
          [c0, r0],
          [c0, r1],
        ].map(([col, row]) => {
          const [mx, my] = applyAffine(mosaic.transform, col, row);
          const [lon, lat] = epsg3857ToLonLat(mx, my);
          return [Number(lon.toFixed(7)), Number(lat.toFixed(7))];
        });

        features.push({
          type: "Feature",
          geometry: {
            type: "Polygon",
            coordinates: [corners],
          },
          properties: {
            class: 1,
            confidence: Number(prob.toFixed(4)),
          },
        });
      }

      onProgress?.(
        "run",
        `Running the model (${Math.min(first + chunk.length, cells.length)}/${cells.length})`,
      );
    }

    onProgress?.("postprocess", "Building grid cells");
    return { type: "FeatureCollection", features };
  },
};
