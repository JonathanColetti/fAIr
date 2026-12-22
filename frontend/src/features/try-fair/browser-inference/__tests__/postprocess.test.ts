import { describe, expect, it, vi } from "vitest";
import type { BaseModelStacItem } from "@/features/try-fair/api/stac";
import { chesapeakeRscV2Adapter } from "@/features/try-fair/browser-inference/adapters/chesapeake-rsc-v2";
import { unetEffb4BuildingsAdapter } from "@/features/try-fair/browser-inference/adapters/unet-effb4-buildings";
import { mosaicTransformForTiles } from "@/features/try-fair/browser-inference/geo-math";
import {
  accurateRingCentroid,
  applyBrowserPostProcessing,
  DEFAULT_BROWSER_POSTPROCESS_CONFIG,
  geometricFeatureCentroid,
  lineStringMidpoint,
} from "@/features/try-fair/browser-inference/postprocess";
import type {
  ModelSessionRunner,
  TileMosaic,
} from "@/features/try-fair/browser-inference/types";
import { num2deg } from "@/utils/geo/geometry-utils";

const makeModel = (id: string): BaseModelStacItem =>
  ({
    id,
    type: "Feature",
    stac_version: "1.0.0",
    stac_extensions: [],
    bbox: [0, 0, 1, 1],
    geometry: { type: "Polygon", coordinates: [] },
    links: [],
    assets: {
      model: {
        href: `https://example.com/${id}.onnx`,
        type: "application/octet-stream",
        roles: ["mlm:model"],
      },
    },
    properties: {
      title: id,
      description: id,
      datetime: "2026-01-01T00:00:00Z",
      keywords: ["polygon"],
      "mlm:name": id,
      "mlm:framework": "ONNX",
      "mlm:accelerator": "cpu",
      "mlm:input": [],
      "mlm:output": [],
      "mlm:hyperparameters": {},
    },
  }) as unknown as BaseModelStacItem;

const makeMosaic = (size = 128, seedByte = 90): TileMosaic => {
  const minTileX = 242857;
  const minTileY = 250132;
  const zoom = 19;
  const nw = num2deg(minTileX, minTileY, zoom);
  const se = num2deg(minTileX + 1, minTileY + 1, zoom);
  const rgb = new Uint8Array(size * size * 3).fill(seedByte);
  const covered = new Uint8Array(size * size).fill(1);
  return {
    rgb,
    covered,
    width: size,
    height: size,
    zoom,
    minTileX,
    minTileY,
    bbox: [nw.lon_deg, se.lat_deg, se.lon_deg, nw.lat_deg],
    transform: mosaicTransformForTiles(minTileX, minTileY, zoom),
  };
};

describe("browser vector post-processing", () => {
  it("computes exact area-weighted polygon centroids unaffected by vertex density", () => {
    // 100m x 100m square near equator with 5 extra collinear vertices packed along x=0
    const denseLeftRing = [
      [0, 0],
      [0.001, 0],
      [0.001, 0.001],
      [0, 0.001],
      [0, 0.0008],
      [0, 0.0006],
      [0, 0.0004],
      [0, 0.0002],
      [0, 0],
    ];
    const [cx, cy] = accurateRingCentroid(denseLeftRing);
    expect(cx).toBeCloseTo(0.0005, 6);
    expect(cy).toBeCloseTo(0.0005, 6);
  });

  it("computes arc-length midpoints for LineStrings", () => {
    const mid = lineStringMidpoint([
      [10, 20],
      [10.002, 20],
      [10.004, 20],
    ]);
    expect(mid).not.toBeNull();
    expect(mid![0]).toBeCloseTo(10.002, 6);
    expect(mid![1]).toBeCloseTo(20, 6);

    const lineFeature: GeoJSON.Feature = {
      type: "Feature",
      properties: { class: 1 },
      geometry: {
        type: "LineString",
        coordinates: [
          [10, 20],
          [10, 20.01],
        ],
      },
    };
    const fcPt = geometricFeatureCentroid(lineFeature);
    expect(fcPt![0]).toBeCloseTo(10, 6);
    expect(fcPt![1]).toBeCloseTo(20.005, 6);
  });

  it("filters polygons below minAreaSqm and converts surviving buildings to centroids with area_sqm", () => {
    // ~11m x 11m (~122 m^2) vs ~2.2m x 2.2m (~4.9 m^2) near equator
    const largeBuilding: GeoJSON.Feature = {
      type: "Feature",
      properties: { class: 1, confidence: 0.91 },
      geometry: {
        type: "Polygon",
        coordinates: [
          [
            [0, 0],
            [0.0001, 0],
            [0.0001, 0.0001],
            [0, 0.0001],
            [0, 0],
          ],
        ],
      },
    };
    const tinyShed: GeoJSON.Feature = {
      type: "Feature",
      properties: { class: 1, confidence: 0.65 },
      geometry: {
        type: "Polygon",
        coordinates: [
          [
            [0.001, 0.001],
            [0.00102, 0.001],
            [0.00102, 0.00102],
            [0.001, 0.00102],
            [0.001, 0.001],
          ],
        ],
      },
    };

    const collection: GeoJSON.FeatureCollection = {
      type: "FeatureCollection",
      features: [largeBuilding, tinyShed],
    };

    const result = applyBrowserPostProcessing(collection, {
      ...DEFAULT_BROWSER_POSTPROCESS_CONFIG,
      minAreaSqm: 25,
      centroid: true,
    });

    expect(result).not.toBeNull();
    expect(result!.features).toHaveLength(1);
    const pt = result!.features[0];
    expect(pt.geometry.type).toBe("Point");
    expect((pt.geometry as GeoJSON.Point).coordinates[0]).toBeCloseTo(
      0.00005,
      6,
    );
    expect((pt.geometry as GeoJSON.Point).coordinates[1]).toBeCloseTo(
      0.00005,
      6,
    );
    expect(pt.properties?.confidence).toBe(0.91);
    expect(Number(pt.properties?.area_sqm)).toBeGreaterThan(100);
  });

  it("simplifies noisy polygon vertices and squares skewed building walls to 90 degrees", () => {
    // Slightly skewed ~11m x 11m rectangle with jittered midpoint vertices
    const noisyBuilding: GeoJSON.Feature = {
      type: "Feature",
      properties: { class: 1 },
      geometry: {
        type: "Polygon",
        coordinates: [
          [
            [0, 0],
            [0.00005, 0.000002],
            [0.0001, 0.000004],
            [0.000103, 0.0001],
            [0.00005, 0.000102],
            [0, 0.0001],
            [0, 0],
          ],
        ],
      },
    };

    const processed = applyBrowserPostProcessing(
      { type: "FeatureCollection", features: [noisyBuilding] },
      {
        ...DEFAULT_BROWSER_POSTPROCESS_CONFIG,
        simplifyToleranceM: 0.5,
        orthogonalize: true,
      },
    );

    expect(processed).not.toBeNull();
    expect(processed!.features).toHaveLength(1);
    const coords = (processed!.features[0].geometry as GeoJSON.Polygon)
      .coordinates[0];
    // 4 corners + closing vertex = 5 points
    expect(coords.length).toBe(5);

    // Check adjacent edges meet at ~90 degrees
    for (let i = 0; i < 4; i++) {
      const a = coords[i];
      const b = coords[i + 1];
      const c = coords[(i + 2) % 4];
      const ux = b[0] - a[0];
      const uy = b[1] - a[1];
      const vx = c[0] - b[0];
      const vy = c[1] - b[1];
      const cos =
        (ux * vx + uy * vy) / (Math.hypot(ux, uy) * Math.hypot(vx, vy) + 1e-12);
      expect(Math.abs(cos)).toBeLessThan(0.03);
    }
  });

  it("reuses cached ONNX output maps when re-vectorizing with updated thresholds", async () => {
    const mosaic = makeMosaic(128, 77);
    const unetModel = makeModel("unet_effb4_buildings");

    const unetRunnerCalls = vi.fn();
    const unetRunner: ModelSessionRunner = async (_input, shape) => {
      unetRunnerCalls();
      const [batch, , h, w] = shape;
      const plane = h * w;
      const data = new Float32Array(batch * 4 * plane).fill(-3);
      for (let r = 80; r < 116; r++) {
        for (let c = 80; c < 116; c++) {
          data[r * w + c] = 2.5;
          data[3 * plane + r * w + c] = 2.5;
        }
      }
      const primary = { name: "out", data, dims: [batch, 4, h, w] };
      return {
        primary,
        outputs: [primary],
        byName: { out: primary },
      };
    };

    const first = await unetEffb4BuildingsAdapter.predict({
      mosaic,
      runner: unetRunner,
      model: unetModel,
      params: { confidence_threshold: 0.5 },
      signal: new AbortController().signal,
    });
    const firstCallCount = unetRunnerCalls.mock.calls.length;
    expect(firstCallCount).toBeGreaterThan(0);
    expect(first.features.length).toBeGreaterThanOrEqual(1);

    // Second run on same mosaic with higher threshold must NOT invoke ONNX runner again
    const second = await unetEffb4BuildingsAdapter.predict({
      mosaic,
      runner: unetRunner,
      model: unetModel,
      params: { confidence_threshold: 0.99 },
      signal: new AbortController().signal,
    });
    expect(unetRunnerCalls.mock.calls.length).toBe(firstCallCount);
    expect(second.features).toHaveLength(0);

    // Same raw-output caching check for ChesapeakeRSC v2 roads
    const roadModel = makeModel("chesapeake_rsc_v2");
    const roadCalls = vi.fn();
    const roadRunner: ModelSessionRunner = async (_input, shape) => {
      roadCalls();
      const [, , h, w] = shape;
      const plane = h * w;
      const data = new Float32Array(2 * plane);
      for (let i = 0; i < plane; i++) {
        data[i] = 2;
        data[plane + i] = -2;
      }
      const midR = Math.floor(h / 2);
      for (let r = midR - 1; r <= midR + 1; r++) {
        for (let c = 8; c < w - 8; c++) {
          data[r * w + c] = -2.5;
          data[plane + r * w + c] = 2.5;
        }
      }
      const primary = { name: "out", data, dims: [1, 2, h, w] };
      return { primary, outputs: [primary], byName: { out: primary } };
    };

    await chesapeakeRscV2Adapter.predict({
      mosaic,
      runner: roadRunner,
      model: roadModel,
      params: { confidence_threshold: 0.2 },
      signal: new AbortController().signal,
    });
    const roadFirstCalls = roadCalls.mock.calls.length;
    expect(roadFirstCalls).toBeGreaterThan(0);

    await chesapeakeRscV2Adapter.predict({
      mosaic,
      runner: roadRunner,
      model: roadModel,
      params: { confidence_threshold: 0.95 },
      signal: new AbortController().signal,
    });
    expect(roadCalls.mock.calls.length).toBe(roadFirstCalls);
  });
});
