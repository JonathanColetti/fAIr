import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BaseModelStacItem } from "@/features/try-fair/api/stac";
import { TryFairHdxDialog } from "@/features/try-fair/components/modals/try-fair-hdx-dialog";
import { TryFairMapSwipeDialog } from "@/features/try-fair/components/modals/try-fair-mapswipe-dialog";
import {
  buildHdxDatasetBundle,
  buildMapSwipeGeoJSON,
  exportPredictionsToJosm,
  formatJosmImageryUrl,
  geoJSONToOsmXml,
  publishHdxDatasetToCkan,
  submitTryFairMapSwipeProject,
} from "@/features/try-fair/export";

const createMapSwipeProjectMock = vi.hoisted(() => vi.fn());
const uploadGeoJSONInputMock = vi.hoisted(() => vi.fn());

vi.mock("@/features/mapswipe/api/mapswipe-projects", () => ({
  createMapSwipeProject: createMapSwipeProjectMock,
}));
vi.mock("@/features/try-fair/api/model-input-sources", () => ({
  uploadGeoJSONInput: uploadGeoJSONInputMock,
}));
vi.mock("@/utils", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/utils")>();
  return {
    ...actual,
    showSuccessToast: vi.fn(),
    showErrorToast: vi.fn(),
    showWarningToast: vi.fn(),
  };
});

const makeModel = (
  category = "buildings",
  osmTags?: Record<string, string>,
): BaseModelStacItem =>
  ({
    id: "dinov3_convnext_buildings",
    type: "Feature",
    properties: {
      title: "DINOv3 ConvNeXt Buildings",
      description: "Building footprints",
      deprecated: false,
      "mlm:name": "dinov3_convnext_buildings",
      "mlm:architecture": "convnext",
      "mlm:tasks": ["segmentation"],
      "mlm:framework": "ONNX",
      "fair:pinned": true,
      "mlm:hyperparameters": {},
      "mlm:input": [],
      "mlm:output": osmTags
        ? [
            {
              name: "predictions",
              "classification:classes": [
                { value: 0, name: "background", nodata: true },
                {
                  value: 1,
                  name: category,
                  "fair:osm_tags": osmTags,
                },
              ],
            },
          ]
        : [],
      "fair:hyperparameters_spec": [],
      "fair:category": category,
      "fair:preview": {
        center: [85.5, 27.6],
        zoom: { recommended: 19 },
        imagery: { url: "https://tiles.example.org/{z}/{x}/{y}.png" },
        place: { name: "Banepa", country: "Nepal", country_code: "NPL" },
      },
      keywords: ["polygon"],
      providers: [],
    },
    assets: {},
  }) as unknown as BaseModelStacItem;

const samplePredictions: GeoJSON.FeatureCollection = {
  type: "FeatureCollection",
  features: [
    {
      type: "Feature",
      properties: { class: 1, confidence: 0.94 },
      geometry: {
        type: "Polygon",
        coordinates: [
          [
            [85.52, 27.62],
            [85.5202, 27.62],
            [85.5202, 27.6202],
            [85.52, 27.6202],
            [85.52, 27.62],
          ],
        ],
      },
    },
    {
      type: "Feature",
      properties: { class: 1, confidence: 0.88 },
      geometry: {
        type: "Point",
        coordinates: [85.521, 27.621],
      },
    },
  ],
};

beforeEach(() => {
  vi.clearAllMocks();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("GeoJSON -> OSM XML v0.6 conversion", () => {
  it("serializes polygons, holes (multipolygon relations), lines, and points with STAC fair:osm_tags and upload=never", () => {
    const model = makeModel("solar-panels", {
      power: "generator",
      "generator:source": "solar & pv",
    });

    const fc: GeoJSON.FeatureCollection = {
      type: "FeatureCollection",
      features: [
        ...samplePredictions.features,
        {
          type: "Feature",
          properties: { class: 1 },
          geometry: {
            type: "Polygon",
            coordinates: [
              [
                [85.53, 27.63],
                [85.531, 27.63],
                [85.531, 27.631],
                [85.53, 27.631],
                [85.53, 27.63],
              ],
              [
                [85.5303, 27.6303],
                [85.5307, 27.6303],
                [85.5307, 27.6307],
                [85.5303, 27.6307],
                [85.5303, 27.6303],
              ],
            ],
          },
        },
        {
          type: "Feature",
          properties: { class: 1 },
          geometry: {
            type: "LineString",
            coordinates: [
              [85.54, 27.64],
              [85.541, 27.641],
            ],
          },
        },
      ],
    };

    const xml = geoJSONToOsmXml(fc, { model });
    expect(xml).toContain('<?xml version="1.0" encoding="UTF-8"?>');
    expect(xml).toContain('<osm version="0.6" upload="never"');
    expect(xml).toContain('<tag k="power" v="generator" />');
    expect(xml).toContain('<tag k="generator:source" v="solar &amp; pv" />');
    expect(xml).toContain('<relation id="-');
    expect(xml).toContain('role="outer"');
    expect(xml).toContain('role="inner"');
    expect(xml).toContain('<tag k="type" v="multipolygon" />');
  });
});

describe("JOSM RemoteControl export", () => {
  it("normalizes Bing quadkey and subdomain tile templates for JOSM", () => {
    expect(
      formatJosmImageryUrl(
        "https://ecn.t0.tiles.virtualearth.net/tiles/a{quadkey}.jpeg?g=14009",
      ),
    ).toEqual({
      type: "tms",
      url: "https://ecn.t0.tiles.virtualearth.net/tiles/a{q}.jpeg?g=14009",
    });
    expect(
      formatJosmImageryUrl(
        "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
      ),
    ).toEqual({
      type: "tms",
      url: "https://{switch:a,b,c}.tile.openstreetmap.org/{z}/{x}/{y}.png",
    });
  });

  it("loads imagery, zooms to bbox, and pushes non-uploadable OSM XML layer to JOSM", async () => {
    const fetchMock = vi.fn(async (_url: string) => ({
      ok: true,
      status: 200,
    }));
    vi.stubGlobal("fetch", fetchMock);

    const res = await exportPredictionsToJosm({
      predictions: samplePredictions,
      imageryTitle: "Bing Aerial",
      imageryUrl:
        "https://ecn.t0.tiles.virtualearth.net/tiles/a{quadkey}.jpeg?g=14009",
      bbox: [85.519, 27.619, 85.522, 27.622],
      model: makeModel(),
      josmBaseUrl: "http://127.0.0.1:8111/",
      fallbackDownloadOnError: false,
    });

    expect(res).toEqual({
      ok: true,
      mode: "remote",
      featureCount: 2,
      chunksSent: 1,
    });
    const calledUrls = fetchMock.mock.calls.map((c) => String(c[0]));
    expect(calledUrls[0]).toBe("http://127.0.0.1:8111/version");
    expect(calledUrls[1]).toContain("http://127.0.0.1:8111/imagery?");
    expect(calledUrls[2]).toContain("http://127.0.0.1:8111/zoom?");
    expect(calledUrls[3]).toContain("http://127.0.0.1:8111/load_data?");
    expect(calledUrls[3]).toContain("upload_policy=never");
    expect(calledUrls[3]).toContain("new_layer=true");
  });

  it("returns fallback error cleanly when JOSM RemoteControl is offline", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new Error("Connection refused");
      }),
    );

    const res = await exportPredictionsToJosm({
      predictions: samplePredictions,
      josmBaseUrl: "http://127.0.0.1:8111/",
      fallbackDownloadOnError: false,
    });

    expect(res.ok).toBe(false);
    if (!res.ok) {
      expect(res.mode).toBe("error");
      expect(res.osmXml).toContain('<tag k="building" v="yes" />');
    }
  });
});

describe("MapSwipe export and project creation", () => {
  it("converts polygons and centroid points into valid MapSwipe footprint polygons and submits project", async () => {
    const formatted = buildMapSwipeGeoJSON(samplePredictions);
    expect(formatted.features).toHaveLength(2);
    expect(formatted.features[0].geometry.type).toBe("Polygon");
    expect(formatted.features[1].geometry.type).toBe("Polygon");
    expect(formatted.features[1].properties?.feature_id).toBe(2);

    uploadGeoJSONInputMock.mockResolvedValue(
      "https://api.fair.hotosm.org/uploads/mapswipe.geojson",
    );
    createMapSwipeProjectMock.mockResolvedValue({
      data: { project_id: "ms-proj-42" },
    });

    const out = await submitTryFairMapSwipeProject({
      predictions: samplePredictions,
      tmsUrl: "https://tiles.example.org/{z}/{x}/{y}.png",
      topic: "  Validate   Building Footprints ",
      region: "Banepa, Nepal",
      description: "Validate in-browser ONNX building footprints.",
      instruction: "Tap green if outline matches roof.",
      lookFor: "buildings",
    });

    expect(uploadGeoJSONInputMock).toHaveBeenCalledOnce();
    expect(createMapSwipeProjectMock).toHaveBeenCalledWith({
      topic: "Validate Building Footprints",
      region: "Banepa, Nepal",
      description: "Validate in-browser ONNX building footprints.",
      instruction: "Tap green if outline matches roof.",
      look_for: "buildings",
      geojson_url: "https://api.fair.hotosm.org/uploads/mapswipe.geojson",
      tms_url: "https://tiles.example.org/{z}/{x}/{y}.png",
    });
    expect(out.response.data.project_id).toBe("ms-proj-42");
  });

  it("renders TryFairMapSwipeDialog and creates a MapSwipe project on submit", async () => {
    uploadGeoJSONInputMock.mockResolvedValue(
      "https://api.fair.hotosm.org/uploads/ms.geojson",
    );
    createMapSwipeProjectMock.mockResolvedValue({
      data: { project_id: "ms-900" },
    });

    render(
      <TryFairMapSwipeDialog
        isOpened
        closeDialog={vi.fn()}
        predictions={samplePredictions}
        tmsUrl="https://tiles.example.org/{z}/{x}/{y}.png"
        locationName="Banepa, Nepal"
        model={makeModel()}
        isAuthenticated
      />,
    );

    expect(
      screen.getByText(/2 features ready for MapSwipe/),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Create project" }));

    await waitFor(() =>
      expect(screen.getByRole("status")).toHaveTextContent("ms-900"),
    );
  });
});

describe("HDX dataset package and CKAN API publishing", () => {
  it("builds HDX GeoJSON, CKAN metadata payload, and HXL-tagged summary CSV", () => {
    const bundle = buildHdxDatasetBundle({
      predictions: samplePredictions,
      bbox: [85.519, 27.619, 85.522, 27.622],
      model: makeModel(),
      imageryName: "OpenAerialMap Banepa",
      imageryUrl: "https://tiles.example.org/{z}/{x}/{y}.png",
      input: {
        title: "Banepa AI Building Footprints",
        organization: "hot",
        countryIso3: "NPL",
        licenseId: "cc-by-igo",
        isPrivate: true,
      },
      now: new Date("2026-12-22T00:00:00Z"),
    });

    expect(bundle.metadata.name).toBe("banepa-ai-building-footprints");
    expect(bundle.metadata.owner_org).toBe("hot");
    expect(bundle.metadata.groups).toEqual([{ name: "npl" }]);
    expect(bundle.metadata.license_id).toBe("cc-by-igo");
    expect(bundle.hxlCsv).toContain("#country+code");
    expect(bundle.hxlCsv).toContain("#indicator+features+num");
    expect(bundle.hxlCsv).toContain("NPL,buildings,2,");
    expect(bundle.geojson.features[0].properties?.fair_model_id).toBe(
      "dinov3_convnext_buildings",
    );
  });

  it("publishes dataset package and resources to HDX CKAN API via TryFairHdxDialog", async () => {
    const fetchMock = vi.fn(async (url: string) => {
      if (url.endsWith("/api/3/action/package_create")) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            success: true,
            result: { id: "pkg-123", name: "hotosm-fair-ai-buildings" },
          }),
        };
      }
      return {
        ok: true,
        status: 200,
        json: async () => ({ success: true, result: { id: "res-456" } }),
      };
    });
    vi.stubGlobal("fetch", fetchMock);

    const bundle = buildHdxDatasetBundle({
      predictions: samplePredictions,
      model: makeModel(),
      input: {
        title: "HOTOSM fAIr AI buildings",
        organization: "hot",
        countryIso3: "NPL",
      },
    });
    const direct = await publishHdxDatasetToCkan({
      bundle,
      apiKey: "secret-ckan-token",
      hdxBaseUrl: "https://data.humdata.org",
    });
    expect(direct.datasetUrl).toBe(
      "https://data.humdata.org/dataset/hotosm-fair-ai-buildings",
    );

    render(
      <TryFairHdxDialog
        isOpened
        closeDialog={vi.fn()}
        predictions={samplePredictions}
        bbox={[85.519, 27.619, 85.522, 27.622]}
        model={makeModel()}
        imageryName="OpenAerialMap"
        imageryUrl="https://tiles.example.org/{z}/{x}/{y}.png"
      />,
    );

    const tokenInput = screen.getByLabelText(/API key/i);
    fireEvent.change(tokenInput, { target: { value: "ephemeral-hdx-key" } });
    fireEvent.click(screen.getByRole("button", { name: "Publish to HDX" }));

    await waitFor(() =>
      expect(screen.getByRole("status")).toHaveTextContent(
        "https://data.humdata.org/dataset/hotosm-fair-ai-buildings",
      ),
    );
    // Ephemeral API key is cleared after publish
    expect((tokenInput as HTMLInputElement).value).toBe("");
  });
});
