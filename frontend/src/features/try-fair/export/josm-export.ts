import bboxCalc from "@turf/bbox";
import { JOSM_REMOTE_URL } from "@/config";
import type { BaseModelStacItem } from "@/features/try-fair/api/stac";
import {
  downloadOsmXml,
  geoJSONToOsmXml,
} from "@/features/try-fair/export/geojson-to-osm";
import type { BBOX } from "@/types";

export type JosmExportArgs = {
  predictions: GeoJSON.FeatureCollection;
  imageryTitle?: string;
  imageryUrl?: string | null;
  bbox?: BBOX | null;
  model?: BaseModelStacItem | null;
  layerName?: string;
  /** Maximum features per `load_data` HTTP GET request so URL length stays safe for JOSM's local server. */
  chunkSize?: number;
  /** Automatically download `.osm` XML when JOSM RemoteControl (127.0.0.1:8111) is not running. */
  fallbackDownloadOnError?: boolean;
  josmBaseUrl?: string;
};

export type JosmExportResult =
  | {
      ok: true;
      mode: "remote";
      featureCount: number;
      chunksSent: number;
    }
  | {
      ok: false;
      mode: "fallback-download" | "error";
      reason: string;
      osmXml: string;
    };

/** Adapts `{s}` and `{quadkey}` placeholders to JOSM RemoteControl's `/imagery` syntax. */
export const formatJosmImageryUrl = (
  tileUrl: string,
): {
  type: "tms" | "bing";
  url: string;
} => {
  if (/virtualearth\.net\/tiles\/a\{quadkey\}/i.test(tileUrl)) {
    return {
      type: "tms",
      url: tileUrl.replace(/\{quadkey\}/gi, "{q}"),
    };
  }
  const normalized = tileUrl
    .replace(/\{s\}/g, "{switch:a,b,c}")
    .replace(/\{quadkey\}/gi, "{q}");
  return {
    type: "tms",
    url: normalized,
  };
};

/**
 * Loads active imagery, zooms to the AOI, and sends predicted features into a
 * non-uploadable JOSM layer over RemoteControl (`127.0.0.1:8111`), falling back
 * to a `.osm` file download when JOSM isn't reachable.
 */
export const exportPredictionsToJosm = async ({
  predictions,
  imageryTitle = "fAIr imagery",
  imageryUrl,
  bbox,
  model = null,
  layerName = "fAIr predictions",
  chunkSize = 150,
  fallbackDownloadOnError = true,
  josmBaseUrl = JOSM_REMOTE_URL,
}: JosmExportArgs): Promise<JosmExportResult> => {
  const baseUrl = josmBaseUrl.endsWith("/") ? josmBaseUrl : `${josmBaseUrl}/`;
  const fullOsmXml = geoJSONToOsmXml(predictions, {
    model,
    uploadPolicy: "never",
  });

  try {
    const versionRes = await fetch(`${baseUrl}version`);
    if (!versionRes.ok) {
      throw new Error(`JOSM RemoteControl returned HTTP ${versionRes.status}`);
    }

    if (imageryUrl) {
      const formatted = formatJosmImageryUrl(imageryUrl);
      const imgEndpoint = new URL(`${baseUrl}imagery`);
      imgEndpoint.searchParams.set("type", formatted.type);
      imgEndpoint.searchParams.set("title", imageryTitle);
      imgEndpoint.searchParams.set("url", formatted.url);
      await fetch(imgEndpoint.toString());
    }

    const resolvedBbox =
      bbox ??
      (predictions.features.length > 0
        ? (bboxCalc(predictions) as BBOX)
        : null);
    if (resolvedBbox) {
      const zoomEndpoint = new URL(`${baseUrl}zoom`);
      zoomEndpoint.searchParams.set("left", String(resolvedBbox[0]));
      zoomEndpoint.searchParams.set("bottom", String(resolvedBbox[1]));
      zoomEndpoint.searchParams.set("right", String(resolvedBbox[2]));
      zoomEndpoint.searchParams.set("top", String(resolvedBbox[3]));
      await fetch(zoomEndpoint.toString());
    }

    const features = predictions.features;
    const totalChunks = Math.max(1, Math.ceil(features.length / chunkSize));

    for (let i = 0; i < totalChunks; i++) {
      const slice = features.slice(i * chunkSize, (i + 1) * chunkSize);
      const chunkXml =
        totalChunks === 1
          ? fullOsmXml
          : geoJSONToOsmXml(
              { type: "FeatureCollection", features: slice },
              { model, uploadPolicy: "never" },
            );
      const loadDataUrl = new URL(`${baseUrl}load_data`);
      loadDataUrl.searchParams.set("new_layer", i === 0 ? "true" : "false");
      loadDataUrl.searchParams.set("layer_name", layerName);
      loadDataUrl.searchParams.set("upload_policy", "never");
      loadDataUrl.searchParams.set("data", chunkXml);

      const loadRes = await fetch(loadDataUrl.toString());
      if (!loadRes.ok) {
        throw new Error(
          `JOSM load_data failed with HTTP ${loadRes.status} on chunk ${i + 1}/${totalChunks}`,
        );
      }
    }

    return {
      ok: true,
      mode: "remote",
      featureCount: features.length,
      chunksSent: totalChunks,
    };
  } catch (error) {
    const reason =
      error instanceof Error
        ? error.message
        : "Could not reach JOSM RemoteControl at 127.0.0.1:8111";
    if (fallbackDownloadOnError) {
      downloadOsmXml(fullOsmXml, "fair-predictions");
      return {
        ok: false,
        mode: "fallback-download",
        reason,
        osmXml: fullOsmXml,
      };
    }
    return {
      ok: false,
      mode: "error",
      reason,
      osmXml: fullOsmXml,
    };
  }
};
