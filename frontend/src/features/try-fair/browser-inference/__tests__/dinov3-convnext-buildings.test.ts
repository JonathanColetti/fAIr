import { describe, expect, it } from "vitest";
import type { BaseModelStacItem } from "@/features/try-fair/api/stac";
import {
  convNextInstanceMap,
  DEFAULT_CONVNEXT_SETTINGS,
  dinov3ConvnextBuildingsAdapter,
  normaliseConvNextWindows,
  predictConvNextMaps,
  resolveConvNextSettings,
  vectoriseConvNextMaps,
  windowStarts,
} from "@/features/try-fair/browser-inference/adapters/dinov3-convnext-buildings";
import {
  mosaicTransformForTiles,
  resampleMosaicToModelGsd,
} from "@/features/try-fair/browser-inference/geo-math";
import {
  getBrowserModelAdapter,
  supportsBrowserInference,
} from "@/features/try-fair/browser-inference/registry";
import type {
  ModelSessionRunner,
  TileMosaic,
} from "@/features/try-fair/browser-inference/types";

const makeStacModel = (
  overrides: Partial<BaseModelStacItem> = {},
): BaseModelStacItem =>
  ({
    id: "dinov3_convnext_buildings",
    type: "Feature",
    properties: {
      title: "DINOv3 ConvNeXt buildings",
      description: "",
      deprecated: false,
      "mlm:name": "dinov3-convnext-buildings",
      "mlm:architecture": "DINOv3 ConvNeXt-T + vector-field decoder",
      "mlm:tasks": ["instance-segmentation"],
      "mlm:framework": "PyTorch",
      "fair:pinned": true,
      "mlm:hyperparameters": {
        "inference.confidence_threshold": 0.68,
        "inference.outlines": "regular",
      },
      "mlm:input": [
        {
          name: "image",
          pre_processing_function: {
            format: "python",
            expression: "models.dinov3_convnext_buildings.pipeline:preprocess",
          },
        } as unknown as BaseModelStacItem["properties"]["mlm:input"][number],
      ],
      "fair:hyperparameters_spec": [],
      "fair:category": "buildings",
      keywords: ["building", "instance-segmentation", "polygon"],
      providers: [],
    },
    assets: {
      model: {
        href: "https://example.com/dinov3_convnext_buildings/model.onnx",
      },
    },
    ...overrides,
  }) as BaseModelStacItem;

/** Builds synthetic 4-channel uint8 maps `(4, H, W)` containing rectangular or circular buildings. */
const buildSyntheticMaps = (
  height: number,
  width: number,
  shapes: Array<
    | {
        kind: "rect";
        x0: number;
        y0: number;
        x1: number;
        y1: number;
        prob?: number;
      }
    | { kind: "disc"; cx: number; cy: number; r: number; prob?: number }
  >,
): Uint8Array => {
  const plane = height * width;
  const maps = new Uint8Array(4 * plane);
  // Neutral vector (0, 0) -> stored as 0.5 * 255 = 128
  maps.fill(128, 2 * plane, 4 * plane);

  for (const shape of shapes) {
    const prob = shape.prob ?? 0.92;
    if (shape.kind === "rect") {
      const cx = (shape.x0 + shape.x1) / 2;
      const cy = (shape.y0 + shape.y1) / 2;
      for (let y = shape.y0; y < shape.y1; y++) {
        for (let x = shape.x0; x < shape.x1; x++) {
          if (x < 0 || x >= width || y < 0 || y >= height) continue;
          const idx = y * width + x;
          const onBorder =
            x === shape.x0 ||
            x === shape.x1 - 1 ||
            y === shape.y0 ||
            y === shape.y1 - 1;
          maps[idx] = Math.round(prob * 255);
          maps[plane + idx] = onBorder ? 220 : 15;
          const dx = cx - x;
          const dy = cy - y;
          const len = Math.hypot(dx, dy);
          const ux = len > 1e-3 ? dx / len : 0;
          const uy = len > 1e-3 ? dy / len : 0;
          maps[2 * plane + idx] = Math.round(((ux + 1) / 2) * 255);
          maps[3 * plane + idx] = Math.round(((uy + 1) / 2) * 255);
        }
      }
    } else {
      for (
        let y = Math.floor(shape.cy - shape.r - 1);
        y <= Math.ceil(shape.cy + shape.r + 1);
        y++
      ) {
        for (
          let x = Math.floor(shape.cx - shape.r - 1);
          x <= Math.ceil(shape.cx + shape.r + 1);
          x++
        ) {
          if (x < 0 || x >= width || y < 0 || y >= height) continue;
          const dist = Math.hypot(x + 0.5 - shape.cx, y + 0.5 - shape.cy);
          if (dist <= shape.r) {
            const idx = y * width + x;
            maps[idx] = Math.round(prob * 255);
            maps[plane + idx] = dist >= shape.r - 1.2 ? 210 : 10;
            const dx = shape.cx - x;
            const dy = shape.cy - y;
            const len = Math.hypot(dx, dy);
            const ux = len > 1e-3 ? dx / len : 0;
            const uy = len > 1e-3 ? dy / len : 0;
            maps[2 * plane + idx] = Math.round(((ux + 1) / 2) * 255);
            maps[3 * plane + idx] = Math.round(((uy + 1) / 2) * 255);
          }
        }
      }
    }
  }
  return maps;
};

describe("dinov3_convnext_buildings browser contract adapter", () => {
  it("matches base models and fine-tuned local models using the ConvNeXt contract", () => {
    const base = makeStacModel();
    expect(supportsBrowserInference(base)).toBe(true);
    expect(getBrowserModelAdapter(base)?.id).toBe("dinov3_convnext_buildings");

    // Fine-tuned local model whose id/mlm:name are user-chosen, linked via pre_processing_function
    const localFinetuned = makeStacModel({
      id: "83b07405-a7c4-465a-9fbc-f845d11ade04",
      properties: {
        ...base.properties,
        title: "Nairobi fine-tuned buildings",
        "mlm:name": "nairobi-buildings",
      },
    });
    expect(supportsBrowserInference(localFinetuned)).toBe(true);

    // Model without an ONNX asset cannot run in browser
    const missingAsset = makeStacModel({ assets: {} });
    expect(supportsBrowserInference(missingAsset)).toBe(false);
  });

  it("computes sliding window starts flush with image borders and ImageNet NCHW normalization", () => {
    expect(windowStarts(256, 192)).toEqual([0]);
    expect(windowStarts(512, 192)).toEqual([0, 192, 256]);
    expect(windowStarts(640, 192)).toEqual([0, 192, 384]);

    const rgb = new Uint8Array(256 * 256 * 3);
    rgb[0] = 255;
    rgb[1] = 128;
    rgb[2] = 0;
    const tensor = normaliseConvNextWindows(rgb, 256, [[0, 0]]);
    const plane = 256 * 256;
    expect(tensor).toHaveLength(3 * plane);
    expect(tensor[0]).toBeCloseTo((1 - 0.485) / 0.229, 5);
    expect(tensor[plane]).toBeCloseTo((128 / 255 - 0.456) / 0.224, 5);
    expect(tensor[2 * plane]).toBeCloseTo((0 - 0.406) / 0.225, 5);
  });

  it("separates two touching buildings via opposing vector fields and drops low-confidence specks", () => {
    const H = 128;
    const W = 128;
    // Two buildings touching flush along x = 50, plus a tiny 3×3 low-confidence speck
    const maps = buildSyntheticMaps(H, W, [
      { kind: "rect", x0: 20, y0: 30, x1: 50, y1: 70, prob: 0.95 },
      { kind: "rect", x0: 50, y0: 30, x1: 82, y1: 70, prob: 0.93 },
      { kind: "rect", x0: 100, y0: 100, x1: 103, y1: 103, prob: 0.72 },
    ]);

    const labels = convNextInstanceMap(maps, H, W, DEFAULT_CONVNEXT_SETTINGS);
    const uniqueIds = new Set(Array.from(labels).filter((v) => v > 0));
    expect(uniqueIds.size).toBe(2);
    // Centres of left and right touching buildings receive distinct instance IDs
    expect(labels[50 * W + 35]).toBeGreaterThan(0);
    expect(labels[50 * W + 66]).toBeGreaterThan(0);
    expect(labels[50 * W + 35]).not.toBe(labels[50 * W + 66]);
    // Tiny 3×3 speck (< min_area_px = 24) is dropped
    expect(labels[101 * W + 101]).toBe(0);
  });

  it.each(["regular", "regular-fill", "pixel"] as const)(
    "vectorizes rectangular buildings and round huts in %s outline mode",
    (outlinesMode) => {
      const H = 160;
      const W = 160;
      const maps = buildSyntheticMaps(H, W, [
        { kind: "rect", x0: 16, y0: 16, x1: 64, y1: 56, prob: 0.94 },
        { kind: "disc", cx: 112, cy: 104, r: 18, prob: 0.91 },
      ]);

      const settings = resolveConvNextSettings({ outlines: outlinesMode });
      const results = vectoriseConvNextMaps(maps, H, W, settings);
      expect(results).toHaveLength(2);
      for (const item of results) {
        expect(item.score).toBeGreaterThan(0.85);
        expect(item.polygon.outer.length).toBeGreaterThanOrEqual(4);
      }
    },
  );

  it("blends overlapping windows and outputs WGS84 GeoJSON building polygons end-to-end", async () => {
    const zoom = 19;
    const minTileX = 242857;
    const minTileY = 250132;
    const mosaic: TileMosaic = {
      rgb: new Uint8Array(256 * 256 * 3).fill(140),
      covered: new Uint8Array(256 * 256).fill(1),
      width: 256,
      height: 256,
      zoom,
      minTileX,
      minTileY,
      transform: mosaicTransformForTiles(minTileX, minTileY, zoom),
      bbox: [-13.238, 8.474, -13.236, 8.476],
    };

    const synthetic512 = buildSyntheticMaps(512, 512, [
      { kind: "rect", x0: 120, y0: 140, x1: 200, y1: 210, prob: 0.95 },
    ]);

    const runner: ModelSessionRunner = async (_input, [batch]) => {
      const plane512 = 512 * 512;
      const data = new Float32Array(batch * 4 * plane512);
      for (let b = 0; b < batch; b++) {
        for (let i = 0; i < 4 * plane512; i++) {
          data[b * 4 * plane512 + i] = synthetic512[i] / 255;
        }
      }
      const primary = { data, dims: [batch, 4, 512, 512] as const };
      return { primary, outputs: [primary], byName: { maps: primary } };
    };

    // Direct predictMaps check
    const blended = await predictConvNextMaps(
      runner,
      mosaic.rgb,
      256,
      256,
      192,
    );
    expect(blended).toHaveLength(4 * 512 * 512);

    const collection = await dinov3ConvnextBuildingsAdapter.predict({
      mosaic,
      runner,
      model: makeStacModel(),
      params: { confidence_threshold: 0.68, outlines: "regular" },
      signal: new AbortController().signal,
    });

    expect(collection.type).toBe("FeatureCollection");
    expect(collection.features).toHaveLength(1);
    const feature = collection.features[0];
    expect(feature.geometry.type).toBe("Polygon");
    expect(feature.properties).toMatchObject({ class: 1 });
    expect(feature.properties?.confidence).toBeGreaterThan(0.9);

    const ring = (feature.geometry as GeoJSON.Polygon).coordinates[0];
    expect(ring.length).toBeGreaterThanOrEqual(5);
    expect(ring[0]).toEqual(ring[ring.length - 1]);
    for (const [lon, lat] of ring) {
      expect(lon).toBeGreaterThan(-14);
      expect(lon).toBeLessThan(-13);
      expect(lat).toBeGreaterThan(8);
      expect(lat).toBeLessThan(9);
    }
  });

  it("resamples non-z19 mosaics to zoom 19 ground resolution", () => {
    const z18Mosaic: TileMosaic = {
      rgb: new Uint8Array(256 * 256 * 3).fill(100),
      covered: new Uint8Array(256 * 256).fill(1),
      width: 256,
      height: 256,
      zoom: 18,
      minTileX: 121428,
      minTileY: 125066,
      transform: mosaicTransformForTiles(121428, 125066, 18),
      bbox: [-13.238, 8.474, -13.235, 8.477],
    };
    const resampled = resampleMosaicToModelGsd(z18Mosaic);
    expect(resampled.width).toBe(512);
    expect(resampled.height).toBe(512);
  });
});
