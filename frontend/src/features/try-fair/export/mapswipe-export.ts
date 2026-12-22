import { createMapSwipeProject } from "@/features/mapswipe/api/mapswipe-projects";
import { uploadGeoJSONInput } from "@/features/try-fair/api/model-input-sources";
import type { TMapSwipeProjectAPIResponse } from "@/types";
import { geoJSONDowloader } from "@/utils/geo/geo-utils";
import { formatProjectTopic } from "@/utils/mapswipe-utils";

const BUFFER_HALF_METRES = 3;
const METRES_PER_DEG_LAT = 110540;

const pointToFootprintPolygon = (
  lon: number,
  lat: number,
  halfMetres = BUFFER_HALF_METRES,
): GeoJSON.Polygon => {
  const dLat = halfMetres / METRES_PER_DEG_LAT;
  const dLon =
    halfMetres / Math.max(1e-3, 111320 * Math.cos((lat * Math.PI) / 180));
  const w = Number((lon - dLon).toFixed(7));
  const e = Number((lon + dLon).toFixed(7));
  const s = Number((lat - dLat).toFixed(7));
  const n = Number((lat + dLat).toFixed(7));
  return {
    type: "Polygon",
    coordinates: [
      [
        [w, s],
        [e, s],
        [e, n],
        [w, n],
        [w, s],
      ],
    ],
  };
};

const lineToBufferedPolygon = (
  coords: GeoJSON.Position[],
  halfMetres = BUFFER_HALF_METRES,
): GeoJSON.Polygon | null => {
  if (coords.length < 2) return null;
  let minLon = Infinity;
  let minLat = Infinity;
  let maxLon = -Infinity;
  let maxLat = -Infinity;
  for (const [lon, lat] of coords) {
    if (lon < minLon) minLon = lon;
    if (lon > maxLon) maxLon = lon;
    if (lat < minLat) minLat = lat;
    if (lat > maxLat) maxLat = lat;
  }
  const midLat = (minLat + maxLat) / 2;
  const dLat = halfMetres / METRES_PER_DEG_LAT;
  const dLon =
    halfMetres / Math.max(1e-3, 111320 * Math.cos((midLat * Math.PI) / 180));
  const w = Number((minLon - dLon).toFixed(7));
  const e = Number((maxLon + dLon).toFixed(7));
  const s = Number((minLat - dLat).toFixed(7));
  const n = Number((maxLat + dLat).toFixed(7));
  return {
    type: "Polygon",
    coordinates: [
      [
        [w, s],
        [e, s],
        [e, n],
        [w, n],
        [w, s],
      ],
    ],
  };
};

/**
 * Formats predictions for MapSwipe footprint validation (WGS84 Polygons with
 * sequential `feature_id`s, buffering Points or LineStrings into small boxes).
 */
export const buildMapSwipeGeoJSON = (
  predictions: GeoJSON.FeatureCollection,
): GeoJSON.FeatureCollection => {
  const features: GeoJSON.Feature[] = [];
  let seq = 1;

  for (const feature of predictions.features) {
    const geom = feature.geometry;
    if (!geom) continue;

    let polygonGeom: GeoJSON.Polygon | GeoJSON.MultiPolygon | null = null;
    if (geom.type === "Polygon" || geom.type === "MultiPolygon") {
      polygonGeom = geom;
    } else if (geom.type === "Point" && geom.coordinates.length >= 2) {
      polygonGeom = pointToFootprintPolygon(
        geom.coordinates[0],
        geom.coordinates[1],
      );
    } else if (geom.type === "LineString") {
      polygonGeom = lineToBufferedPolygon(geom.coordinates);
    } else if (geom.type === "MultiLineString" && geom.coordinates.length > 0) {
      polygonGeom = lineToBufferedPolygon(geom.coordinates[0]);
    }

    if (!polygonGeom) continue;
    const id = seq++;
    features.push({
      type: "Feature",
      id,
      geometry: polygonGeom,
      properties: {
        id,
        feature_id: id,
        ...(feature.properties?.confidence !== undefined
          ? { confidence: feature.properties.confidence }
          : {}),
        ...(feature.properties?.class !== undefined
          ? { class: feature.properties.class }
          : {}),
      },
    });
  }

  return {
    type: "FeatureCollection",
    features,
  };
};

export const downloadMapSwipeGeoJSON = (
  predictions: GeoJSON.FeatureCollection,
  filename = "fair-mapswipe-footprints",
): GeoJSON.FeatureCollection => {
  const formatted = buildMapSwipeGeoJSON(predictions);
  geoJSONDowloader(formatted, filename);
  return formatted;
};

export type SubmitTryFairMapSwipeArgs = {
  predictions: GeoJSON.FeatureCollection;
  tmsUrl: string;
  topic: string;
  region: string;
  description: string;
  instruction: string;
  lookFor: string;
  /** Optional pre-hosted HTTPS GeoJSON URL; when omitted, uploads the in-browser GeoJSON via `/predictions/uploads/`. */
  geojsonUrlOverride?: string;
};

/** Uploads footprints (when no hosted URL is supplied) and creates a MapSwipe validation project. */
export const submitTryFairMapSwipeProject = async ({
  predictions,
  tmsUrl,
  topic,
  region,
  description,
  instruction,
  lookFor,
  geojsonUrlOverride,
}: SubmitTryFairMapSwipeArgs): Promise<{
  response: TMapSwipeProjectAPIResponse;
  geojsonUrl: string;
}> => {
  const formatted = buildMapSwipeGeoJSON(predictions);
  if (formatted.features.length === 0) {
    throw new Error("No valid features available to export to MapSwipe.");
  }

  let geojsonUrl = geojsonUrlOverride?.trim() ?? "";
  if (!geojsonUrl) {
    const file = new File(
      [JSON.stringify(formatted)],
      "fair-mapswipe-predictions.geojson",
      { type: "application/geo+json" },
    );
    geojsonUrl = await uploadGeoJSONInput(file);
  }

  const response = await createMapSwipeProject({
    topic: formatProjectTopic(topic),
    region: region.trim(),
    description: description.trim(),
    instruction: instruction.trim(),
    look_for: lookFor.trim() || "buildings",
    geojson_url: geojsonUrl,
    tms_url: tmsUrl,
  });

  return { response, geojsonUrl };
};
