import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BaseModelStacItem } from "@/features/try-fair/api/stac";
import {
  resolveTileUrl,
  tileRangeForBBox,
  tileToQuadkey,
} from "@/features/try-fair/browser-inference/geo-math";
import { fetchModelBytes } from "@/features/try-fair/browser-inference/model-cache";
import { createSessionRunner } from "@/features/try-fair/browser-inference/onnx-session";
import { runBrowserPredict } from "@/features/try-fair/browser-inference/run-browser-predict";
import { loadTileMosaic } from "@/features/try-fair/browser-inference/tile-loader";
import {
  computeCenteredAnchor,
  computeGridBBox,
} from "@/features/try-fair/utils/tile-math";
import { num2deg } from "@/utils/geo/geometry-utils";

describe("browser inference runtime utilities", () => {
  const originalFetch = globalThis.fetch;

  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  it("matches exact 5×5 grid tile boundaries and substitutes XYZ, TMS, and quadkey URLs", () => {
    const anchor = computeCenteredAnchor({ lng: -13.2372, lat: 8.4753 }, 19);
    const bbox = computeGridBBox(anchor);
    const range = tileRangeForBBox(bbox, 19);
    expect(range.minX).toBe(anchor.x);
    expect(range.minY).toBe(anchor.y);
    expect(range.cols).toBe(5);
    expect(range.rows).toBe(5);

    expect(tileToQuadkey(3, 5, 3)).toBe("213");
    expect(
      resolveTileUrl(
        "https://ecn.t0.tiles.virtualearth.net/tiles/a{quadkey}.jpeg",
        3,
        5,
        3,
      ),
    ).toBe("https://ecn.t0.tiles.virtualearth.net/tiles/a213.jpeg");
    expect(
      resolveTileUrl("https://tiles.example.com/{z}/{x}/{-y}.png", 1, 2, 3),
    ).toBe("https://tiles.example.com/3/1/5.png");
  });

  it("stitches tiles and treats 404 edge tiles as transparent nodata", async () => {
    const anchor = { x: 242857, y: 250132, z: 19 };
    const nw = num2deg(anchor.x, anchor.y, anchor.z);
    const se = num2deg(anchor.x + 2, anchor.y + 1, anchor.z);
    const bbox2x1: [number, number, number, number] = [
      nw.lon_deg,
      se.lat_deg,
      se.lon_deg,
      nw.lat_deg,
    ];

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes(`/${anchor.x + 1}/`)) {
        return new Response(null, { status: 404 });
      }
      return new Response(new Uint8Array([1, 2, 3]), { status: 200 });
    });

    const solidRgba = new Uint8ClampedArray(256 * 256 * 4);
    for (let i = 0; i < 256 * 256; i++) {
      solidRgba[i * 4] = 80;
      solidRgba[i * 4 + 1] = 120;
      solidRgba[i * 4 + 2] = 160;
      solidRgba[i * 4 + 3] = 255;
    }

    const mosaic = await loadTileMosaic({
      tileUrl: "https://tiles.example.com/{z}/{x}/{y}.png",
      bbox: bbox2x1,
      zoom: 19,
      decodeImage: async () => solidRgba,
    });

    expect(mosaic.width).toBe(512);
    expect(mosaic.height).toBe(256);
    // Left tile covered
    expect(mosaic.covered[0]).toBe(1);
    expect(mosaic.rgb[0]).toBe(80);
    // Right 404 tile marked nodata
    expect(mosaic.covered[256]).toBe(0);
    expect(mosaic.rgb[256 * 3]).toBe(0);
  });

  it("streams model bytes with progress reporting", async () => {
    const payload = new Uint8Array([10, 20, 30, 40, 50, 60]);
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(payload.subarray(0, 3));
        controller.enqueue(payload.subarray(3));
        controller.close();
      },
    });
    globalThis.fetch = vi.fn(
      async () =>
        new Response(stream, {
          status: 200,
          headers: { "content-length": String(payload.byteLength) },
        }),
    );

    const reports: Array<[number, number]> = [];
    const { bytes, fromCache } = await fetchModelBytes({
      modelUri: "https://models.example.com/test.onnx",
      onProgress: (received, total) => reports.push([received, total]),
    });

    expect(fromCache).toBe(false);
    expect(Array.from(bytes)).toEqual([10, 20, 30, 40, 50, 60]);
    expect(reports[reports.length - 1]).toEqual([6, 6]);
  });

  it("chunks batches automatically when the ONNX graph has fixed batch size 1", async () => {
    const calls: number[] = [];
    const fakeOrt = {
      Tensor: class {
        type: string;
        data: Float32Array;
        dims: readonly number[];
        constructor(type: string, data: Float32Array, dims: readonly number[]) {
          this.type = type;
          this.data = data;
          this.dims = dims;
        }
      },
    } as unknown as typeof import("onnxruntime-web");

    const fakeSession = {
      inputNames: ["image"],
      outputNames: ["maps"],
      inputMetadata: [{ shape: [1, 3, 4, 4] }],
      run: async (
        feeds: Record<string, { data: Float32Array; dims: readonly number[] }>,
      ) => {
        const b = feeds.image.dims[0];
        calls.push(b);
        return {
          maps: {
            type: "float32",
            data: new Float32Array(b * 2).fill(b),
            dims: [b, 2],
          },
        };
      },
    } as unknown as import("onnxruntime-web").InferenceSession;

    const runner = createSessionRunner(fakeOrt, fakeSession);
    const out = await runner(new Float32Array(3 * 3 * 4 * 4), [3, 3, 4, 4]);
    expect(calls).toEqual([1, 1, 1]);
    expect(out.primary.dims).toEqual([3, 2]);
    expect(out.primary.data).toHaveLength(6);
  });

  it("executes runBrowserPredict end-to-end without Web Worker when runnerOverride is supplied", async () => {
    const nw = num2deg(242857, 250132, 19);
    const se = num2deg(242858, 250133, 19);
    const bbox1x1: [number, number, number, number] = [
      nw.lon_deg,
      se.lat_deg,
      se.lon_deg,
      nw.lat_deg,
    ];

    globalThis.fetch = vi.fn(
      async () => new Response(new Uint8Array([1, 2, 3]), { status: 200 }),
    );
    const solidRgba = new Uint8ClampedArray(256 * 256 * 4).fill(200);

    const model = {
      id: "dinov3_convnext_buildings",
      type: "Feature",
      properties: {
        title: "DINOv3 ConvNeXt buildings",
        "mlm:name": "dinov3-convnext-buildings",
        "mlm:hyperparameters": { "inference.confidence_threshold": 0.68 },
        "mlm:input": [{ name: "image" }],
      },
      assets: { model: { href: "https://example.com/model.onnx" } },
    } as unknown as BaseModelStacItem;

    const stageKeys: string[] = [];
    const fc = await runBrowserPredict({
      model,
      modelUri: "https://example.com/model.onnx",
      imagery: { image: "https://tiles.example.com/{z}/{x}/{y}.png" },
      bbox: bbox1x1,
      zoom: 19,
      params: { confidence_threshold: 0.68 },
      signal: new AbortController().signal,
      useWorker: false,
      decodeImage: async () => solidRgba,
      runnerOverride: async (_input, [batch]) => {
        const data = new Float32Array(batch * 4 * 512 * 512);
        const primary = { data, dims: [batch, 4, 512, 512] as const };
        return { primary, outputs: [primary], byName: { maps: primary } };
      },
      onStage: (s) => stageKeys.push(`${s.key}:${s.done ? "done" : "run"}`),
    });

    expect(fc.type).toBe("FeatureCollection");
    expect(stageKeys).toContain("tiles:done");
    expect(stageKeys).toContain("model:done");
    expect(stageKeys).toContain("postprocess:done");
  });
});
