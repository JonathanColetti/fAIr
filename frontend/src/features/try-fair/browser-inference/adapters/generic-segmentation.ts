import type { BaseModelStacItem } from "@/features/try-fair/api/stac";
import { expit } from "@/features/try-fair/browser-inference/adapters/shared";
import {
  planarPolygonToWgs84GeoJSON,
  polygonArea,
  simplifyPolygonDP,
  traceLabelMapPolygons,
} from "@/features/try-fair/browser-inference/polygon-ops";
import { connectedComponents } from "@/features/try-fair/browser-inference/raster-ops";
import type { BrowserModelAdapter } from "@/features/try-fair/browser-inference/types";

// Normalization constants used by dinov3s_buildings.
const HOT_MEAN = [
  0.4296737853453577, 0.4001659668453235, 0.34333372802741474,
] as const;
const HOT_STD = [
  0.2056069389373208, 0.16738555558380538, 0.1598986422586595,
] as const;

const resolveScaling = (
  model: BaseModelStacItem,
): { mean: [number, number, number]; std: [number, number, number] } => {
  const idLower = `${model.id} ${model.properties["mlm:name"]}`.toLowerCase();
  if (
    idLower.includes("dinov3s_buildings") ||
    idLower.includes("dinov3s-buildings")
  ) {
    return {
      mean: [...HOT_MEAN],
      std: [...HOT_STD],
    };
  }

  const input = model.properties["mlm:input"]?.[0];
  const scaling = input?.value_scaling;
  if (Array.isArray(scaling) && scaling.length >= 3) {
    const mean: [number, number, number] = [0, 0, 0];
    const std: [number, number, number] = [1, 1, 1];
    for (let c = 0; c < 3; c++) {
      const band = scaling[c] ?? {};
      if (
        band.type === "z-score" &&
        typeof band.mean === "number" &&
        typeof band.stddev === "number" &&
        band.stddev > 0
      ) {
        // Handle both [0, 255] and [0, 1] scaled z-score specs
        const scale = band.mean > 1.5 || band.stddev > 1.5 ? 255 : 1;
        mean[c] = band.mean / scale;
        std[c] = band.stddev / scale;
      } else if (
        band.type === "min-max" &&
        typeof band.minimum === "number" &&
        typeof band.maximum === "number" &&
        band.maximum > band.minimum
      ) {
        mean[c] = band.minimum / 255;
        std[c] = (band.maximum - band.minimum) / 255;
      }
    }
    return { mean, std };
  }

  return {
    mean: [0, 0, 0],
    std: [1, 1, 1],
  };
};

const resolveWindowSize = (model: BaseModelStacItem): number => {
  const shape = model.properties["mlm:input"]?.[0]?.input?.shape;
  const h = Array.isArray(shape) && shape.length >= 4 ? shape[2] : -1;
  return typeof h === "number" && h >= 64 && h <= 1024 ? h : 256;
};

/** Fallback adapter for single-input RGB segmentation models declared via STAC MLM `value_scaling`. */
export const genericSegmentationAdapter: BrowserModelAdapter = {
  id: "generic_rgb_segmentation",
  title: "RGB segmentation",
  matches: (model) => {
    const inputs = model.properties["mlm:input"] ?? [];
    if (inputs.length !== 1) return false;
    const keywords = (model.properties.keywords ?? []).map((k) =>
      k.toLowerCase(),
    );
    // Exclude pure point-only CenterNet multi-tensor detectors lacking polygon output
    const isPurePointOnly =
      keywords.includes("point") && !keywords.includes("polygon");
    return !isPurePointOnly;
  },
  predict: async ({ mosaic, runner, model, params, signal, onProgress }) => {
    const hyper = model.properties["mlm:hyperparameters"] ?? {};
    const threshold = Number(
      params.confidence_threshold ??
        hyper["inference.confidence_threshold"] ??
        0.5,
    );
    const winSize = resolveWindowSize(model);
    const { mean, std } = resolveScaling(model);

    const plane = mosaic.height * mosaic.width;
    const probMap = new Float32Array(plane);
    const classMap = new Int32Array(plane);
    const countMap = new Uint16Array(plane);

    const yStarts: number[] = [];
    for (let y = 0; y < mosaic.height; y += winSize) {
      yStarts.push(Math.min(y, Math.max(0, mosaic.height - winSize)));
    }
    const xStarts: number[] = [];
    for (let x = 0; x < mosaic.width; x += winSize) {
      xStarts.push(Math.min(x, Math.max(0, mosaic.width - winSize)));
    }
    const uniqueY = [...new Set(yStarts)];
    const uniqueX = [...new Set(xStarts)];
    const total = uniqueY.length * uniqueX.length;
    let done = 0;

    for (const y0 of uniqueY) {
      for (const x0 of uniqueX) {
        if (signal.aborted) {
          throw new DOMException("Aborted", "AbortError");
        }
        const h = Math.min(winSize, mosaic.height - y0);
        const w = Math.min(winSize, mosaic.width - x0);
        const patchH = Math.max(h, winSize);
        const patchW = Math.max(w, winSize);
        const patchPlane = patchH * patchW;
        const input = new Float32Array(3 * patchPlane);

        for (let r = 0; r < h; r++) {
          const srcRow = (y0 + r) * mosaic.width + x0;
          const dstRow = r * patchW;
          for (let c = 0; c < w; c++) {
            const sIdx = (srcRow + c) * 3;
            const dIdx = dstRow + c;
            input[dIdx] = (mosaic.rgb[sIdx] / 255 - mean[0]) / std[0];
            input[patchPlane + dIdx] =
              (mosaic.rgb[sIdx + 1] / 255 - mean[1]) / std[1];
            input[2 * patchPlane + dIdx] =
              (mosaic.rgb[sIdx + 2] / 255 - mean[2]) / std[2];
          }
        }

        const { primary } = await runner(input, [1, 3, patchH, patchW]);
        const outCh = Number(primary.dims[1] ?? 1);
        const outH = Number(primary.dims[2] ?? patchH);
        const outW = Number(primary.dims[3] ?? patchW);
        const outPlane = outH * outW;

        for (let r = 0; r < h; r++) {
          const or = Math.min(outH - 1, Math.floor((r * outH) / patchH));
          for (let c = 0; c < w; c++) {
            const oc = Math.min(outW - 1, Math.floor((c * outW) / patchW));
            const dstIdx = (y0 + r) * mosaic.width + (x0 + c);
            if (!mosaic.covered[dstIdx]) continue;

            let fgProb = 0;
            let bestClass = 1;
            if (outCh === 1) {
              const raw = primary.data[or * outW + oc];
              fgProb = raw >= 0 && raw <= 1 ? raw : expit(raw);
            } else {
              // Softmax over channels 0..outCh-1 (0 = background, 1..K = foreground classes)
              let maxLogit = -Infinity;
              for (let ch = 0; ch < outCh; ch++) {
                const v = primary.data[ch * outPlane + or * outW + oc];
                if (v > maxLogit) maxLogit = v;
              }
              let sumExp = 0;
              for (let ch = 0; ch < outCh; ch++) {
                sumExp += Math.exp(
                  primary.data[ch * outPlane + or * outW + oc] - maxLogit,
                );
              }
              for (let ch = 1; ch < outCh; ch++) {
                const p =
                  Math.exp(
                    primary.data[ch * outPlane + or * outW + oc] - maxLogit,
                  ) / sumExp;
                if (p > fgProb) {
                  fgProb = p;
                  bestClass = ch;
                }
              }
            }

            probMap[dstIdx] += fgProb;
            classMap[dstIdx] = bestClass;
            countMap[dstIdx]++;
          }
        }

        done++;
        onProgress?.("run", `Running the model (${done}/${total})`);
      }
    }

    const fgMask = new Uint8Array(plane);
    for (let i = 0; i < plane; i++) {
      if (countMap[i] > 0) {
        probMap[i] /= countMap[i];
        if (probMap[i] >= threshold) fgMask[i] = 1;
      }
    }

    onProgress?.("postprocess", "Building outlines");
    const { labels } = connectedComponents(
      fgMask,
      mosaic.height,
      mosaic.width,
      4,
    );
    const traced = traceLabelMapPolygons(labels, mosaic.height, mosaic.width);
    const features: GeoJSON.Feature[] = [];

    let maxId = 0;
    for (let i = 0; i < labels.length; i++) {
      if (labels[i] > maxId) maxId = labels[i];
    }
    const sums = new Float64Array(maxId + 1);
    const counts = new Int32Array(maxId + 1);
    const classes = new Int32Array(maxId + 1).fill(1);
    for (let i = 0; i < labels.length; i++) {
      const id = labels[i];
      if (id > 0) {
        sums[id] += probMap[i];
        counts[id]++;
        classes[id] = classMap[i] || 1;
      }
    }

    for (const [id, polys] of traced.entries()) {
      if (counts[id] < 4) continue;
      const confidence = Number((sums[id] / counts[id]).toFixed(4));
      for (const poly of polys) {
        const simplified = simplifyPolygonDP(poly, 1.0);
        const validPoly = polygonArea(simplified) > 0 ? simplified : poly;
        features.push({
          type: "Feature",
          geometry: planarPolygonToWgs84GeoJSON(validPoly, mosaic.transform),
          properties: {
            class: classes[id],
            confidence,
          },
        });
      }
    }

    return { type: "FeatureCollection", features };
  },
};
