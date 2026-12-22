import { describe, expect, it } from "vitest";
import {
  chesapeakeRscV2Adapter,
  detectProbabilityRidges,
  traceRoadCenterlines,
} from "@/features/try-fair/browser-inference/adapters/chesapeake-rsc-v2";
import { genericSegmentationAdapter } from "@/features/try-fair/browser-inference/adapters/generic-segmentation";
import {
  decodeUnetInstances,
  exactEdt2D,
  hMaxima8,
  unetEffb4BuildingsAdapter,
} from "@/features/try-fair/browser-inference/adapters/unet-effb4-buildings";
import { yoloSwagWasteGridAdapter } from "@/features/try-fair/browser-inference/adapters/yolo-swag-waste-grid";
import { mosaicTransformForTiles } from "@/features/try-fair/browser-inference/geo-math";
import {
  getBrowserModelAdapter,
  supportsBrowserInference,
} from "@/features/try-fair/browser-inference/registry";
import type { TileMosaic } from "@/features/try-fair/browser-inference/types";
import { buildCustomOnnxStacModel } from "@/features/try-fair/components/model-picker/browser-model-picker-dialog";

const makeMosaic = (zoom = 19, size = 256): TileMosaic => {
  const scaleShift = 19 - zoom;
  const minTileX =
    scaleShift >= 0 ? 242857 >> scaleShift : 242857 << -scaleShift;
  const minTileY =
    scaleShift >= 0 ? 250132 >> scaleShift : 250132 << -scaleShift;
  return {
    rgb: new Uint8Array(size * size * 3).fill(150),
    covered: new Uint8Array(size * size).fill(1),
    width: size,
    height: size,
    zoom,
    minTileX,
    minTileY,
    transform: mosaicTransformForTiles(minTileX, minTileY, zoom),
    bbox: [-13.238, 8.474, -13.236, 8.476],
  };
};

describe("Multi-model browser ONNX adapters", () => {
  it("resolves UNet, ChesapeakeRSC, Waste Grid, and Generic STAC contracts including custom ONNX models", () => {
    for (const contractId of [
      "dinov3_convnext_buildings",
      "unet_effb4_buildings",
      "chesapeake_rsc_v2",
      "yolo_swag_waste_grid_segmentation",
      "generic_rgb_segmentation",
    ]) {
      const model = buildCustomOnnxStacModel({
        title: `Test ${contractId}`,
        onnxHref: "https://example.com/custom.onnx",
        contractId,
      });
      expect(supportsBrowserInference(model)).toBe(true);
      expect(getBrowserModelAdapter(model)?.id).toBe(contractId);
    }
  });

  it("decodes UNet EfficientNet-B4 centreness-seeded watershed instances on touching buildings", async () => {
    const H = 64;
    const W = 64;
    const maskProb = new Float32Array(H * W);
    const centreProb = new Float32Array(H * W);

    // Two touching 16×16 buildings sharing column x = 28 with distinct centreness peaks
    for (let r = 16; r < 32; r++) {
      for (let c = 12; c < 44; c++) {
        maskProb[r * W + c] = 0.92;
        const dLeft = Math.hypot(c - 20, r - 24);
        const dRight = Math.hypot(c - 36, r - 24);
        const peakLeft = Math.max(0.1, 0.95 - dLeft * 0.08);
        const peakRight = Math.max(0.1, 0.95 - dRight * 0.08);
        centreProb[r * W + c] = Math.max(peakLeft, peakRight);
      }
    }

    const edt = exactEdt2D(
      Uint8Array.from(maskProb, (p) => (p > 0.5 ? 1 : 0)),
      H,
      W,
    );
    expect(edt[24 * W + 20]).toBeGreaterThan(7);

    const hMax = hMaxima8(Float64Array.from(centreProb), H, W, 0.4);
    expect(hMax[24 * W + 20]).toBe(1);
    expect(hMax[24 * W + 36]).toBe(1);

    const labels = decodeUnetInstances(
      maskProb,
      centreProb,
      H,
      W,
      0.5,
      0.4,
      30,
    );
    expect(labels[24 * W + 20]).toBeGreaterThan(0);
    expect(labels[24 * W + 36]).toBeGreaterThan(0);
    expect(labels[24 * W + 20]).not.toBe(labels[24 * W + 36]);

    // End-to-end UNet adapter run
    const mosaic = makeMosaic(19, 256);
    const model = buildCustomOnnxStacModel({
      title: "UNet Buildings",
      onnxHref: "https://example.com/unet.onnx",
      contractId: "unet_effb4_buildings",
    });
    const fc = await unetEffb4BuildingsAdapter.predict({
      mosaic,
      model,
      params: { confidence_threshold: 0.5, seed_h: 0.4, min_instance_px: 30 },
      signal: new AbortController().signal,
      runner: async (_input, [batch]) => {
        const plane = 256 * 256;
        const data = new Float32Array(batch * 4 * plane).fill(-5);
        for (let b = 0; b < batch; b++) {
          const base = b * 4 * plane;
          for (let r = 80; r < 110; r++) {
            for (let c = 90; c < 120; c++) {
              data[base + r * 256 + c] = 4.0;
              data[base + 3 * plane + r * 256 + c] =
                r === 95 && c === 105 ? 4.5 : 0.0;
            }
          }
        }
        const primary = { data, dims: [batch, 4, 256, 256] as const };
        return { primary, outputs: [primary], byName: { logits: primary } };
      },
    });
    expect(fc.features.length).toBeGreaterThanOrEqual(1);
    expect(fc.features[0].geometry.type).toBe("Polygon");
  });

  it("traces ChesapeakeRSC v2 road centerlines as WGS84 LineStrings", async () => {
    const H = 96;
    const W = 96;
    const prob = new Float32Array(H * W);
    const valid = new Uint8Array(H * W).fill(1);
    // Horizontal road stripe centered at row 48
    for (let r = 45; r <= 51; r++) {
      const profile = Math.exp(-0.5 * ((r - 48) / 1.5) ** 2) * 0.85;
      for (let c = 8; c < 88; c++) {
        prob[r * W + c] = profile;
      }
    }

    const { ridges, smoothed } = detectProbabilityRidges(
      prob,
      valid,
      H,
      W,
      0.08,
    );
    const features = traceRoadCenterlines(
      ridges,
      H,
      W,
      mosaicTransformForTiles(242857, 250132, 18),
      smoothed,
      10,
    );
    expect(features.length).toBeGreaterThanOrEqual(1);
    expect(features[0].geometry.type).toBe("LineString");

    const mosaic = makeMosaic(18, 256);
    const model = buildCustomOnnxStacModel({
      title: "Chesapeake Roads",
      onnxHref: "https://example.com/roads.onnx",
      contractId: "chesapeake_rsc_v2",
    });
    const fc = await chesapeakeRscV2Adapter.predict({
      mosaic,
      model,
      params: { confidence_threshold: 0.08, min_road_length_m: 10 },
      signal: new AbortController().signal,
      runner: async (_input, [batch, , h, w]) => {
        const plane = h * w;
        const data = new Float32Array(batch * 2 * plane);
        for (let i = 0; i < plane; i++) {
          data[i] = 3.0; // background logit
          data[plane + i] = -3.0; // road logit
        }
        const mid = Math.floor(h / 2);
        for (let r = mid - 2; r <= mid + 2; r++) {
          for (let c = 16; c < w - 16; c++) {
            data[r * w + c] = -2.0;
            data[plane + r * w + c] = 2.5;
          }
        }
        const primary = { data, dims: [batch, 2, h, w] as const };
        return { primary, outputs: [primary], byName: { logits: primary } };
      },
    });
    expect(fc.features.length).toBeGreaterThanOrEqual(1);
    expect(fc.features[0].geometry.type).toBe("LineString");
  });

  it("classifies 5 m waste grid cells with yoloSwagWasteGridAdapter and segments masks with genericSegmentationAdapter", async () => {
    const mosaic = makeMosaic(19, 256);
    const wasteModel = buildCustomOnnxStacModel({
      title: "Solid Waste",
      onnxHref: "https://example.com/waste.onnx",
      contractId: "yolo_swag_waste_grid_segmentation",
    });
    let firstBatch = true;
    const wasteFc = await yoloSwagWasteGridAdapter.predict({
      mosaic,
      model: wasteModel,
      params: { confidence_threshold: 0.7, cell_size_m: 15 },
      signal: new AbortController().signal,
      runner: async (_input, [batch]) => {
        const data = new Float32Array(batch * 2);
        for (let b = 0; b < batch; b++) {
          const isPositive = firstBatch && b === 0;
          data[b * 2] = isPositive ? 0.1 : 0.95;
          data[b * 2 + 1] = isPositive ? 0.9 : 0.05;
        }
        firstBatch = false;
        const primary = { data, dims: [batch, 2] as const };
        return { primary, outputs: [primary], byName: { probs: primary } };
      },
    });
    expect(wasteFc.features).toHaveLength(1);
    expect(wasteFc.features[0].geometry.type).toBe("Polygon");

    const genericModel = buildCustomOnnxStacModel({
      title: "Generic Trees",
      onnxHref: "https://example.com/trees.onnx",
      contractId: "generic_rgb_segmentation",
      category: "trees",
    });
    const genericFc = await genericSegmentationAdapter.predict({
      mosaic,
      model: genericModel,
      params: { confidence_threshold: 0.5 },
      signal: new AbortController().signal,
      runner: async (_input, [batch, , h, w]) => {
        const data = new Float32Array(batch * h * w).fill(-4);
        for (let r = 40; r < 65; r++) {
          for (let c = 50; c < 80; c++) data[r * w + c] = 3.0;
        }
        const primary = { data, dims: [batch, 1, h, w] as const };
        return { primary, outputs: [primary], byName: { mask: primary } };
      },
    });
    expect(genericFc.features).toHaveLength(1);
    expect(genericFc.features[0].geometry.type).toBe("Polygon");
  });
});
