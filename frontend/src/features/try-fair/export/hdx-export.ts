import bboxCalc from "@turf/bbox";
import type { BaseModelStacItem } from "@/features/try-fair/api/stac";
import { downloadTextFile } from "@/features/try-fair/export/geojson-to-osm";
import type { BBOX } from "@/types";
import { geoJSONDowloader } from "@/utils/geo/geo-utils";

export const DEFAULT_HDX_BASE_URL = "https://data.humdata.org";

export type HdxDatasetFormInput = {
  title: string;
  datasetSlug?: string;
  organization: string;
  countryIso3: string;
  licenseId?: string;
  methodology?: string;
  caveats?: string;
  isPrivate?: boolean;
};

export type HdxCkanPackagePayload = {
  name: string;
  title: string;
  notes: string;
  owner_org: string;
  dataset_source: string;
  dataset_date: string;
  data_update_frequency: string;
  license_id: string;
  methodology: string;
  methodology_other: string;
  caveats: string;
  private: boolean;
  groups: Array<{ name: string }>;
  tags: Array<{ name: string }>;
};

export type HdxDatasetBundle = {
  geojson: GeoJSON.FeatureCollection;
  metadata: HdxCkanPackagePayload;
  hxlCsv: string;
  bbox: BBOX;
};

export const slugifyHdxDatasetName = (title: string): string => {
  const base = title
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 80);
  return base || "fair-ai-predictions";
};

const escapeCsv = (val: string | number): string => {
  const s = String(val);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};

/** Builds the GeoJSON resource, CKAN `package_create` metadata, and HXL summary CSV for an HDX dataset. */
export const buildHdxDatasetBundle = ({
  predictions,
  bbox,
  model = null,
  imageryName = "Aerial Imagery",
  imageryUrl = "",
  input,
  now = new Date(),
}: {
  predictions: GeoJSON.FeatureCollection;
  bbox?: BBOX | null;
  model?: BaseModelStacItem | null;
  imageryName?: string;
  imageryUrl?: string;
  input: HdxDatasetFormInput;
  now?: Date;
}): HdxDatasetBundle => {
  const resolvedBbox: BBOX =
    bbox ??
    (predictions.features.length > 0
      ? (bboxCalc(predictions) as BBOX)
      : [0, 0, 0, 0]);

  const isoDate = now.toISOString().slice(0, 10);
  const modelId = model?.id ?? "fair-browser-onnx";
  const modelTitle = model?.properties.title ?? modelId;
  const category = model?.properties["fair:category"] ?? "buildings";
  const iso3 = input.countryIso3.trim().toLowerCase() || "world";

  const enrichedFeatures: GeoJSON.Feature[] = predictions.features.map(
    (feature, idx) => ({
      ...feature,
      properties: {
        ...feature.properties,
        feature_id: idx + 1,
        hdx_feature_type: category,
        fair_model_id: modelId,
        imagery_source: imageryName,
        predicted_date: isoDate,
      },
    }),
  );

  const geojson: GeoJSON.FeatureCollection = {
    type: "FeatureCollection",
    features: enrichedFeatures,
  };

  const slug = slugifyHdxDatasetName(input.datasetSlug || input.title);
  const defaultMethodology = `In-browser ONNX Runtime Web computer-vision inference generated with HOTOSM fAIr using model "${modelTitle}" (${modelId}) on "${imageryName}" imagery.`;
  const defaultCaveats =
    "AI-predicted geographic features generated automatically in the browser. Human validation (e.g. via JOSM or MapSwipe) is recommended prior to operational or OpenStreetMap use.";

  const tagCandidates = ["geodata", "artificial intelligence", category]
    .map((t) =>
      t
        .toLowerCase()
        .replace(/[^a-z0-9 -]/g, "")
        .trim(),
    )
    .filter(Boolean);
  const uniqueTags = [...new Set(tagCandidates)].map((name) => ({ name }));

  const metadata: HdxCkanPackagePayload = {
    name: slug,
    title: input.title.trim() || `fAIr AI ${category} predictions (${isoDate})`,
    notes: `AI-detected ${category} (${enrichedFeatures.length} features) produced in-browser with HOTOSM fAIr (${modelTitle}) over bounding box [${resolvedBbox.map((v) => v.toFixed(5)).join(", ")}].${imageryUrl ? ` Imagery template: ${imageryUrl}` : ""}`,
    owner_org: input.organization.trim() || "hot",
    dataset_source: "Humanitarian OpenStreetMap Team (HOT) - fAIr",
    dataset_date: `[${isoDate}T00:00:00 TO ${isoDate}T23:59:59]`,
    data_update_frequency: "-2",
    license_id: input.licenseId || "cc-by-igo",
    methodology: "Other",
    methodology_other: input.methodology?.trim() || defaultMethodology,
    caveats: input.caveats?.trim() || defaultCaveats,
    private: input.isPrivate ?? true,
    groups: iso3 !== "world" ? [{ name: iso3 }] : [],
    tags: uniqueTags,
  };

  const hxlCsv = [
    "country_iso3,feature_category,feature_count,west,south,east,north,model_id,imagery_source,date_created",
    "#country+code,#meta+category,#indicator+features+num,#geo+lon+min,#geo+lat+min,#geo+lon+max,#geo+lat+max,#meta+model,#meta+imagery,#date+created",
    [
      iso3.toUpperCase(),
      category,
      enrichedFeatures.length,
      resolvedBbox[0].toFixed(6),
      resolvedBbox[1].toFixed(6),
      resolvedBbox[2].toFixed(6),
      resolvedBbox[3].toFixed(6),
      modelId,
      imageryName,
      isoDate,
    ]
      .map(escapeCsv)
      .join(","),
  ].join("\n");

  return {
    geojson,
    metadata,
    hxlCsv,
    bbox: resolvedBbox,
  };
};

export const downloadHdxDatasetFiles = (bundle: HdxDatasetBundle): void => {
  const baseName = bundle.metadata.name;
  geoJSONDowloader(bundle.geojson, `${baseName}-hdx`);
  downloadTextFile(
    JSON.stringify(bundle.metadata, null, 2),
    `${baseName}-hdx-metadata.json`,
    "application/json;charset=utf-8",
  );
  downloadTextFile(
    bundle.hxlCsv,
    `${baseName}-hxl-summary.csv`,
    "text/csv;charset=utf-8",
  );
};

/** Creates an HDX CKAN dataset and uploads the GeoJSON and HXL CSV resources using an in-memory API key. */
export const publishHdxDatasetToCkan = async ({
  bundle,
  apiKey,
  hdxBaseUrl = DEFAULT_HDX_BASE_URL,
}: {
  bundle: HdxDatasetBundle;
  apiKey: string;
  hdxBaseUrl?: string;
}): Promise<{ datasetId: string; datasetName: string; datasetUrl: string }> => {
  const trimmedKey = apiKey.trim();
  if (!trimmedKey) {
    throw new Error("An HDX API key is required to publish directly to HDX.");
  }
  const base = hdxBaseUrl.replace(/\/+$/, "");

  const pkgRes = await fetch(`${base}/api/3/action/package_create`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: trimmedKey,
    },
    body: JSON.stringify(bundle.metadata),
  });
  const pkgJson = (await pkgRes.json().catch(() => null)) as {
    success?: boolean;
    result?: { id: string; name: string };
    error?: { message?: string; __type?: string } | Record<string, unknown>;
  } | null;

  if (!pkgRes.ok || !pkgJson?.success || !pkgJson.result) {
    const errDetail =
      (pkgJson?.error as { message?: string } | undefined)?.message ??
      (pkgJson?.error
        ? JSON.stringify(pkgJson.error)
        : `HTTP ${pkgRes.status}`);
    throw new Error(`HDX package_create failed: ${errDetail}`);
  }

  const { id: datasetId, name: datasetName } = pkgJson.result;

  const geojsonFile = new File(
    [JSON.stringify(bundle.geojson)],
    `${datasetName}.geojson`,
    { type: "application/geo+json" },
  );
  const resForm = new FormData();
  resForm.append("package_id", datasetId);
  resForm.append("name", `${datasetName}.geojson`);
  resForm.append("format", "GeoJSON");
  resForm.append(
    "description",
    `fAIr predicted features (${bundle.geojson.features.length} features)`,
  );
  resForm.append("upload", geojsonFile);

  const resourceRes = await fetch(`${base}/api/3/action/resource_create`, {
    method: "POST",
    headers: {
      Authorization: trimmedKey,
    },
    body: resForm,
  });
  const resourceJson = (await resourceRes.json().catch(() => null)) as {
    success?: boolean;
    error?: { message?: string };
  } | null;

  if (!resourceRes.ok || !resourceJson?.success) {
    const errMsg = resourceJson?.error?.message ?? `HTTP ${resourceRes.status}`;
    throw new Error(`HDX resource_create failed: ${errMsg}`);
  }

  const hxlFile = new File([bundle.hxlCsv], `${datasetName}-hxl-summary.csv`, {
    type: "text/csv",
  });
  const hxlForm = new FormData();
  hxlForm.append("package_id", datasetId);
  hxlForm.append("name", `${datasetName}-hxl-summary.csv`);
  hxlForm.append("format", "CSV");
  hxlForm.append("description", "HXL-tagged prediction summary indicators");
  hxlForm.append("upload", hxlFile);
  await fetch(`${base}/api/3/action/resource_create`, {
    method: "POST",
    headers: { Authorization: trimmedKey },
    body: hxlForm,
  }).catch(() => undefined);

  return {
    datasetId,
    datasetName,
    datasetUrl: `${base}/dataset/${datasetName}`,
  };
};
