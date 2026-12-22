import type { BBOX } from "@/types";
import {
  mosaicTransformForTiles,
  resolveTileUrl,
  TILE_SIZE_PX,
  tileRangeForBBox,
} from "@/features/try-fair/browser-inference/geo-math";
import type { TileMosaic } from "@/features/try-fair/browser-inference/types";

const DEFAULT_TILE_CONCURRENCY = 6;
const TILEJSON_URL_PATTERN = /\.json(?:\?.*)?$/i;

export type ImageBlobDecoder = (
  blob: Blob,
  size: number,
) => Promise<Uint8ClampedArray>;

const decodeWithImageBitmap = async (
  blob: Blob,
  size: number,
): Promise<Uint8ClampedArray> => {
  const bitmap = await createImageBitmap(blob);
  try {
    if (typeof OffscreenCanvas !== "undefined") {
      const canvas = new OffscreenCanvas(size, size);
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      if (!ctx) throw new Error("Could not create 2D OffscreenCanvas context.");
      ctx.clearRect(0, 0, size, size);
      ctx.drawImage(bitmap, 0, 0, size, size);
      return ctx.getImageData(0, 0, size, size).data;
    }
    if (typeof document !== "undefined") {
      const canvas = document.createElement("canvas");
      canvas.width = size;
      canvas.height = size;
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      if (!ctx) throw new Error("Could not create 2D canvas context.");
      ctx.clearRect(0, 0, size, size);
      ctx.drawImage(bitmap, 0, 0, size, size);
      return ctx.getImageData(0, 0, size, size).data;
    }
    throw new Error("No canvas implementation available to read tile pixels.");
  } finally {
    bitmap.close();
  }
};

const decodeWithHtmlImage = (
  blob: Blob,
  size: number,
): Promise<Uint8ClampedArray> =>
  new Promise((resolve, reject) => {
    if (typeof Image === "undefined" || typeof document === "undefined") {
      reject(new Error("Image decoding requires a browser canvas context."));
      return;
    }
    const objectUrl = URL.createObjectURL(blob);
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      URL.revokeObjectURL(objectUrl);
      try {
        const canvas = document.createElement("canvas");
        canvas.width = size;
        canvas.height = size;
        const ctx = canvas.getContext("2d", { willReadFrequently: true });
        if (!ctx) {
          reject(new Error("Could not create 2D canvas context."));
          return;
        }
        ctx.clearRect(0, 0, size, size);
        ctx.drawImage(img, 0, 0, size, size);
        resolve(ctx.getImageData(0, 0, size, size).data);
      } catch (err) {
        reject(err);
      }
    };
    img.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      reject(new Error("Failed to decode imagery tile."));
    };
    img.src = objectUrl;
  });

export const defaultDecodeImageBlob: ImageBlobDecoder = async (blob, size) => {
  if (typeof createImageBitmap === "function") {
    return decodeWithImageBitmap(blob, size);
  }
  return decodeWithHtmlImage(blob, size);
};

/** Resolves `tiles[0]` when `url` points at a TileJSON document instead of a tile template. */
export const resolveTileTemplate = async (
  url: string,
  signal?: AbortSignal,
): Promise<string> => {
  const trimmed = url.trim();
  if (
    /\{z\}/i.test(trimmed) ||
    /\{quadkey\}/i.test(trimmed) ||
    !TILEJSON_URL_PATTERN.test(trimmed)
  ) {
    return trimmed;
  }
  const response = await fetch(trimmed, { signal });
  if (!response.ok) {
    throw new Error(
      `Could not load imagery TileJSON (HTTP ${response.status}).`,
    );
  }
  const tileJson = (await response.json()) as { tiles?: string[] };
  const template = tileJson.tiles?.[0];
  if (!template) {
    throw new Error("Imagery TileJSON does not advertise a tile URL template.");
  }
  return template;
};

export type LoadTileMosaicOptions = {
  tileUrl: string;
  bbox: BBOX;
  zoom: number;
  signal?: AbortSignal;
  concurrency?: number;
  decodeImage?: ImageBlobDecoder;
  onProgress?: (loaded: number, total: number) => void;
};

/**
 * Fetches Web Mercator tiles covering `bbox` at `zoom` into an RGB mosaic.
 * Missing edge tiles (404/204) stay zero-filled with `covered = 0`, matching `rasterio.merge`.
 */
export const loadTileMosaic = async ({
  tileUrl,
  bbox,
  zoom,
  signal,
  concurrency = DEFAULT_TILE_CONCURRENCY,
  decodeImage = defaultDecodeImageBlob,
  onProgress,
}: LoadTileMosaicOptions): Promise<TileMosaic> => {
  const template = await resolveTileTemplate(tileUrl, signal);
  const range = tileRangeForBBox(bbox, zoom);
  const width = range.cols * TILE_SIZE_PX;
  const height = range.rows * TILE_SIZE_PX;
  const rgb = new Uint8Array(width * height * 3);
  const covered = new Uint8Array(width * height);

  const jobs: Array<{ col: number; row: number; x: number; y: number }> = [];
  for (let row = 0; row < range.rows; row++) {
    for (let col = 0; col < range.cols; col++) {
      jobs.push({
        col,
        row,
        x: range.minX + col,
        y: range.minY + row,
      });
    }
  }

  const total = jobs.length;
  let loaded = 0;
  let coveredPixels = 0;
  let cursor = 0;
  onProgress?.(0, total);

  const worker = async () => {
    for (;;) {
      if (signal?.aborted) {
        throw new DOMException("Aborted", "AbortError");
      }
      const index = cursor++;
      if (index >= total) return;
      const job = jobs[index];
      const resolvedUrl = resolveTileUrl(template, job.x, job.y, zoom);

      let response: Response;
      try {
        response = await fetch(resolvedUrl, { signal, mode: "cors" });
      } catch (error) {
        if (signal?.aborted || (error as Error)?.name === "AbortError") {
          throw error;
        }
        throw new Error(
          "Could not fetch imagery tiles in the browser (check imagery URL or CORS headers).",
        );
      }

      if (response.status === 404 || response.status === 204) {
        loaded++;
        onProgress?.(loaded, total);
        continue;
      }
      if (!response.ok) {
        throw new Error(
          `Imagery tile ${zoom}/${job.x}/${job.y} failed with HTTP ${response.status}.`,
        );
      }

      const blob = await response.blob();
      if (blob.size === 0) {
        loaded++;
        onProgress?.(loaded, total);
        continue;
      }

      const rgba = await decodeImage(blob, TILE_SIZE_PX);
      const offsetX = job.col * TILE_SIZE_PX;
      const offsetY = job.row * TILE_SIZE_PX;

      for (let py = 0; py < TILE_SIZE_PX; py++) {
        const dstRowBase = (offsetY + py) * width + offsetX;
        const srcRowBase = py * TILE_SIZE_PX;
        for (let px = 0; px < TILE_SIZE_PX; px++) {
          const srcIdx = (srcRowBase + px) * 4;
          const alpha = rgba[srcIdx + 3];
          if (alpha > 0) {
            const dstPixel = dstRowBase + px;
            rgb[dstPixel * 3] = rgba[srcIdx];
            rgb[dstPixel * 3 + 1] = rgba[srcIdx + 1];
            rgb[dstPixel * 3 + 2] = rgba[srcIdx + 2];
            covered[dstPixel] = 1;
            coveredPixels++;
          }
        }
      }

      loaded++;
      onProgress?.(loaded, total);
    }
  };

  const workerCount = Math.max(1, Math.min(concurrency, total));
  await Promise.all(Array.from({ length: workerCount }, () => worker()));

  if (coveredPixels === 0) {
    throw new Error(
      "No imagery tiles were found in the selected area at this zoom level.",
    );
  }

  return {
    rgb,
    covered,
    width,
    height,
    zoom,
    minTileX: range.minX,
    minTileY: range.minY,
    transform: mosaicTransformForTiles(range.minX, range.minY, zoom),
    bbox,
  };
};
