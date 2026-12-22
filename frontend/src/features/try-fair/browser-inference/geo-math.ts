import type { BBOX } from "@/types";
import type {
  AffineTransform,
  TileMosaic,
} from "@/features/try-fair/browser-inference/types";

export const EARTH_RADIUS_M = 6378137;
export const ORIGIN_SHIFT_M = Math.PI * EARTH_RADIUS_M;
export const TILE_SIZE_PX = 256;

/** Metres per pixel at zoom 19 on the equator (data.py:Z19_M). */
export const Z19_EQUATOR_M_PER_PX =
  (2 * Math.PI * EARTH_RADIUS_M) / (TILE_SIZE_PX * 2 ** 19);

/** Relative tolerance within which the mosaic is already at the model GSD (data.py:SAME_GSD). */
export const SAME_GSD_TOLERANCE = 0.02;

export const IDENTITY_AFFINE: AffineTransform = [1, 0, 0, 0, 1, 0];

export const applyAffine = (
  t: AffineTransform,
  col: number,
  row: number,
): [number, number] => [
  t[0] * col + t[1] * row + t[2],
  t[3] * col + t[4] * row + t[5],
];

export const composeAffine = (
  first: AffineTransform,
  second: AffineTransform,
): AffineTransform => [
  first[0] * second[0] + first[1] * second[3],
  first[0] * second[1] + first[1] * second[4],
  first[0] * second[2] + first[1] * second[5] + first[2],
  first[3] * second[0] + first[4] * second[3],
  first[3] * second[1] + first[4] * second[4],
  first[3] * second[2] + first[4] * second[5] + first[5],
];

export const translateAffine = (dx: number, dy: number): AffineTransform => [
  1,
  0,
  dx,
  0,
  1,
  dy,
];

export const scaleAffine = (sx: number, sy = sx): AffineTransform => [
  sx,
  0,
  0,
  0,
  sy,
  0,
];

export const epsg3857ToLonLat = (mx: number, my: number): [number, number] => {
  const lon = (mx / ORIGIN_SHIFT_M) * 180;
  const lat =
    (Math.atan(Math.exp((my / ORIGIN_SHIFT_M) * Math.PI)) * 360) / Math.PI - 90;
  return [lon, lat];
};

export const lonLatToEpsg3857 = (
  lon: number,
  lat: number,
): [number, number] => {
  const clampedLat = Math.max(-85.05112878, Math.min(85.05112878, lat));
  const mx = (lon * ORIGIN_SHIFT_M) / 180;
  const my =
    (Math.log(Math.tan(((90 + clampedLat) * Math.PI) / 360)) / Math.PI) *
    ORIGIN_SHIFT_M;
  return [mx, my];
};

export const mercatorPixelSize = (zoom: number): number =>
  (2 * ORIGIN_SHIFT_M) / (TILE_SIZE_PX * 2 ** zoom);

export const mosaicTransformForTiles = (
  minTileX: number,
  minTileY: number,
  zoom: number,
): AffineTransform => {
  const px = mercatorPixelSize(zoom);
  const originX = -ORIGIN_SHIFT_M + minTileX * TILE_SIZE_PX * px;
  const originY = ORIGIN_SHIFT_M - minTileY * TILE_SIZE_PX * px;
  return [px, 0, originX, 0, -px, originY];
};

export const lonLatToFractionalTile = (
  lon: number,
  lat: number,
  zoom: number,
): { x: number; y: number } => {
  const n = 2 ** zoom;
  const clampedLat = Math.max(-85.05112878, Math.min(85.05112878, lat));
  const latRad = (clampedLat * Math.PI) / 180;
  return {
    x: ((lon + 180) / 360) * n,
    y: ((1 - Math.asinh(Math.tan(latRad)) / Math.PI) / 2) * n,
  };
};

export type TileRange = {
  zoom: number;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  cols: number;
  rows: number;
};

/** Tile range covering `bbox` at `zoom`, tolerating small float drift at grid edges. */
export const tileRangeForBBox = (bbox: BBOX, zoom: number): TileRange => {
  const [west, south, east, north] = bbox;
  const maxIndex = 2 ** zoom - 1;
  const nw = lonLatToFractionalTile(west, north, zoom);
  const se = lonLatToFractionalTile(east, south, zoom);
  const eps = 1e-5;

  const minX = Math.max(0, Math.min(maxIndex, Math.floor(nw.x + eps)));
  const minY = Math.max(0, Math.min(maxIndex, Math.floor(nw.y + eps)));
  const maxX = Math.max(minX, Math.min(maxIndex, Math.ceil(se.x - eps) - 1));
  const maxY = Math.max(minY, Math.min(maxIndex, Math.ceil(se.y - eps) - 1));

  return {
    zoom,
    minX,
    maxX,
    minY,
    maxY,
    cols: maxX - minX + 1,
    rows: maxY - minY + 1,
  };
};

export const tileToQuadkey = (x: number, y: number, z: number): string => {
  let quadkey = "";
  for (let i = z; i > 0; i--) {
    let digit = 0;
    const mask = 1 << (i - 1);
    if ((x & mask) !== 0) digit += 1;
    if ((y & mask) !== 0) digit += 2;
    quadkey += String(digit);
  }
  return quadkey;
};

export const resolveTileUrl = (
  template: string,
  x: number,
  y: number,
  z: number,
): string => {
  const tmsY = 2 ** z - 1 - y;
  const subdomains = ["a", "b", "c"];
  const sub = subdomains[Math.abs(x + y) % subdomains.length];
  return template
    .replace(/\{z\}/gi, String(z))
    .replace(/\{x\}/gi, String(x))
    .replace(/\{y\}/gi, String(y))
    .replace(/\{-y\}/gi, String(tmsY))
    .replace(/\{quadkey\}/gi, () => tileToQuadkey(x, y, z))
    .replace(/\{s\}/gi, sub);
};

/** Ground resolution (metres per pixel) and centre latitude of a mosaic (data.py:ground_gsd). */
export const groundGsd = (
  width: number,
  height: number,
  transform: AffineTransform,
): { gsd: number; latitude: number } => {
  const [mx0, my0] = applyAffine(transform, width / 2, height / 2);
  const [mx1, my1] = applyAffine(transform, width / 2 + 1, height / 2);
  const [lon0, lat0] = epsg3857ToLonLat(mx0, my0);
  const [lon1, lat1] = epsg3857ToLonLat(mx1, my1);
  const rad = Math.PI / 180;
  const gsd =
    EARTH_RADIUS_M *
    Math.hypot((lon1 - lon0) * rad * Math.cos(lat0 * rad), (lat1 - lat0) * rad);
  return { gsd, latitude: lat0 };
};

/** Resizes an RGB mosaic with area averaging when shrinking (cv2.INTER_AREA) and bilinear when enlarging. */
export const resizeRgbMosaic = (
  srcRgb: Uint8Array,
  srcCovered: Uint8Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
): { rgb: Uint8Array; covered: Uint8Array } => {
  if (srcW === dstW && srcH === dstH) {
    return { rgb: srcRgb, covered: srcCovered };
  }
  const dstRgb = new Uint8Array(dstW * dstH * 3);
  const dstCovered = new Uint8Array(dstW * dstH);
  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;

  if (dstW < srcW && dstH < srcH) {
    // Area averaging (`cv2.INTER_AREA`)
    for (let dy = 0; dy < dstH; dy++) {
      const sy0 = dy * scaleY;
      const sy1 = (dy + 1) * scaleY;
      const iy0 = Math.floor(sy0);
      const iy1 = Math.min(srcH - 1, Math.ceil(sy1) - 1);
      for (let dx = 0; dx < dstW; dx++) {
        const sx0 = dx * scaleX;
        const sx1 = (dx + 1) * scaleX;
        const ix0 = Math.floor(sx0);
        const ix1 = Math.min(srcW - 1, Math.ceil(sx1) - 1);
        let rSum = 0;
        let gSum = 0;
        let bSum = 0;
        let covSum = 0;
        let wSum = 0;
        for (let sy = iy0; sy <= iy1; sy++) {
          const wy = Math.min(sy + 1, sy1) - Math.max(sy, sy0);
          for (let sx = ix0; sx <= ix1; sx++) {
            const wx = Math.min(sx + 1, sx1) - Math.max(sx, sx0);
            const w = wx * wy;
            const sIdx = sy * srcW + sx;
            rSum += srcRgb[sIdx * 3] * w;
            gSum += srcRgb[sIdx * 3 + 1] * w;
            bSum += srcRgb[sIdx * 3 + 2] * w;
            covSum += srcCovered[sIdx] * w;
            wSum += w;
          }
        }
        const dIdx = dy * dstW + dx;
        if (wSum > 0) {
          dstRgb[dIdx * 3] = Math.round(rSum / wSum);
          dstRgb[dIdx * 3 + 1] = Math.round(gSum / wSum);
          dstRgb[dIdx * 3 + 2] = Math.round(bSum / wSum);
          dstCovered[dIdx] = covSum / wSum >= 0.5 ? 1 : 0;
        }
      }
    }
    return { rgb: dstRgb, covered: dstCovered };
  }

  // Pixel-centre aligned bilinear interpolation
  for (let dy = 0; dy < dstH; dy++) {
    const sy = Math.max(0, Math.min(srcH - 1, (dy + 0.5) * scaleY - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(srcH - 1, y0 + 1);
    const fy = sy - y0;
    for (let dx = 0; dx < dstW; dx++) {
      const sx = Math.max(0, Math.min(srcW - 1, (dx + 0.5) * scaleX - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(srcW - 1, x0 + 1);
      const fx = sx - x0;

      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const i00 = y0 * srcW + x0;
      const i10 = y0 * srcW + x1;
      const i01 = y1 * srcW + x0;
      const i11 = y1 * srcW + x1;

      const dIdx = dy * dstW + dx;
      for (let c = 0; c < 3; c++) {
        dstRgb[dIdx * 3 + c] = Math.round(
          srcRgb[i00 * 3 + c] * w00 +
            srcRgb[i10 * 3 + c] * w10 +
            srcRgb[i01 * 3 + c] * w01 +
            srcRgb[i11 * 3 + c] * w11,
        );
      }
      const cov =
        srcCovered[i00] * w00 +
        srcCovered[i10] * w10 +
        srcCovered[i01] * w01 +
        srcCovered[i11] * w11;
      dstCovered[dIdx] = cov >= 0.5 ? 1 : 0;
    }
  }
  return { rgb: dstRgb, covered: dstCovered };
};

/** Resamples `mosaic` to the zoom-19 ground resolution at its latitude (data.py:at_model_gsd), or to `targetGsdM`. */
export const resampleMosaicToModelGsd = (
  mosaic: TileMosaic,
  options: { targetGsdM?: number } = {},
): TileMosaic => {
  const { gsd, latitude } = groundGsd(
    mosaic.width,
    mosaic.height,
    mosaic.transform,
  );
  const desiredGsd =
    options.targetGsdM ??
    Z19_EQUATOR_M_PER_PX * Math.cos((latitude * Math.PI) / 180);
  const scale = gsd / Math.max(desiredGsd, 1e-6);
  if (Math.abs(scale - 1) < SAME_GSD_TOLERANCE) {
    return mosaic;
  }
  const dstW = Math.max(1, Math.round(mosaic.width * scale));
  const dstH = Math.max(1, Math.round(mosaic.height * scale));
  const { rgb, covered } = resizeRgbMosaic(
    mosaic.rgb,
    mosaic.covered,
    mosaic.width,
    mosaic.height,
    dstW,
    dstH,
  );
  const transform = composeAffine(
    mosaic.transform,
    scaleAffine(mosaic.width / dstW, mosaic.height / dstH),
  );
  return {
    ...mosaic,
    rgb,
    covered,
    width: dstW,
    height: dstH,
    transform,
  };
};
