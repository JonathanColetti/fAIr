import area from "@turf/area";
import {
  makeValidRingPolygons,
  minimumRotatedRectangle,
  type Point2D,
  ringArea,
  ringMoments,
  simplifyPolylineDP,
  simplifyRingDP,
} from "@/features/try-fair/browser-inference/polygon-ops";

export type BrowserPostProcessConfig = {
  minAreaSqm: number;
  simplifyToleranceM: number;
  orthogonalize: boolean;
  centroid: boolean;
};

export const DEFAULT_BROWSER_POSTPROCESS_CONFIG: BrowserPostProcessConfig = {
  minAreaSqm: 0,
  simplifyToleranceM: 0,
  orthogonalize: false,
  centroid: false,
};

export const isDefaultBrowserPostProcess = (
  cfg: BrowserPostProcessConfig,
): boolean =>
  cfg.minAreaSqm <= 0 &&
  cfg.simplifyToleranceM <= 0 &&
  !cfg.orthogonalize &&
  !cfg.centroid;

const METRES_PER_DEG_LAT = 110540;
const metresPerDegLon = (latDeg: number): number =>
  Math.max(1e-3, 111320 * Math.cos((latDeg * Math.PI) / 180));

const toLocalMetres = (
  coords: ReadonlyArray<readonly [number, number]>,
  lon0: number,
  lat0: number,
): Point2D[] => {
  const kx = metresPerDegLon(lat0);
  return coords.map(([lon, lat]) => [
    (lon - lon0) * kx,
    (lat - lat0) * METRES_PER_DEG_LAT,
  ]);
};

const fromLocalMetres = (
  pts: ReadonlyArray<Point2D>,
  lon0: number,
  lat0: number,
): number[][] => {
  const kx = metresPerDegLon(lat0);
  return pts.map(([x, y]) => [
    Number((lon0 + x / kx).toFixed(7)),
    Number((lat0 + y / METRES_PER_DEG_LAT).toFixed(7)),
  ]);
};

/** Area-weighted centroid of a closed GeoJSON ring `[lon, lat][]`. */
export const accurateRingCentroid = (ring: number[][]): [number, number] => {
  const open =
    ring.length > 1 &&
    ring[0][0] === ring[ring.length - 1][0] &&
    ring[0][1] === ring[ring.length - 1][1]
      ? ring.slice(0, -1)
      : ring;
  if (open.length === 0) return [0, 0];
  if (open.length < 3) {
    const sx = open.reduce((s, p) => s + p[0], 0);
    const sy = open.reduce((s, p) => s + p[1], 0);
    return [sx / open.length, sy / open.length];
  }
  // Shift relative to first vertex for numerical precision at ~1e-7 degrees.
  const [ox, oy] = open[0];
  const shifted: Point2D[] = open.map(([x, y]) => [x - ox, y - oy]);
  const moments = ringMoments(shifted);
  if (!moments) {
    const sx = open.reduce((s, p) => s + p[0], 0);
    const sy = open.reduce((s, p) => s + p[1], 0);
    return [sx / open.length, sy / open.length];
  }
  return [
    Number((ox + moments.cx).toFixed(7)),
    Number((oy + moments.cy).toFixed(7)),
  ];
};

/** Midpoint at half arc-length along a `LineString` coordinate array. */
export const lineStringMidpoint = (
  coords: number[][],
): [number, number] | null => {
  if (coords.length === 0) return null;
  if (coords.length === 1) return [coords[0][0], coords[0][1]];
  const segLens: number[] = [];
  let total = 0;
  for (let i = 1; i < coords.length; i++) {
    const d = Math.hypot(
      coords[i][0] - coords[i - 1][0],
      coords[i][1] - coords[i - 1][1],
    );
    segLens.push(d);
    total += d;
  }
  if (total <= 0) return [coords[0][0], coords[0][1]];
  let target = total / 2;
  for (let i = 0; i < segLens.length; i++) {
    if (target <= segLens[i] || i === segLens.length - 1) {
      const t = segLens[i] > 0 ? target / segLens[i] : 0;
      return [
        Number(
          (coords[i][0] + t * (coords[i + 1][0] - coords[i][0])).toFixed(7),
        ),
        Number(
          (coords[i][1] + t * (coords[i + 1][1] - coords[i][1])).toFixed(7),
        ),
      ];
    }
    target -= segLens[i];
  }
  return [coords[0][0], coords[0][1]];
};

export const geometricFeatureCentroid = (
  feature: GeoJSON.Feature,
): [number, number] | null => {
  const geom = feature.geometry;
  if (!geom) return null;
  if (geom.type === "Point") {
    return [geom.coordinates[0], geom.coordinates[1]];
  }
  if (geom.type === "Polygon") {
    return geom.coordinates[0]?.length
      ? accurateRingCentroid(geom.coordinates[0])
      : null;
  }
  if (geom.type === "MultiPolygon") {
    let totalWeight = 0;
    let sumX = 0;
    let sumY = 0;
    for (const poly of geom.coordinates) {
      if (!poly[0]?.length) continue;
      const [cx, cy] = accurateRingCentroid(poly[0]);
      const open: Point2D[] = poly[0]
        .slice(0, -1)
        .map(([x, y]) => [x, y] as const);
      const w = Math.max(ringArea(open), 1e-12);
      sumX += cx * w;
      sumY += cy * w;
      totalWeight += w;
    }
    return totalWeight > 0
      ? [
          Number((sumX / totalWeight).toFixed(7)),
          Number((sumY / totalWeight).toFixed(7)),
        ]
      : null;
  }
  if (geom.type === "LineString") {
    return lineStringMidpoint(geom.coordinates);
  }
  if (geom.type === "MultiLineString") {
    return geom.coordinates[0]?.length
      ? lineStringMidpoint(geom.coordinates[0])
      : null;
  }
  return null;
};

/** Snaps near-axis building edges to right angles along the dominant wall orientation. */
const orthogonalizeMetricRing = (
  ring: ReadonlyArray<Point2D>,
  snapDeg = 25,
): Point2D[] => {
  if (ring.length < 4) return [...ring];

  let sx = 0;
  let sy = 0;
  let totalLen = 0;
  for (let i = 0; i < ring.length; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % ring.length];
    const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
    totalLen += len;
    sx += len * Math.cos(4 * ang);
    sy += len * Math.sin(4 * ang);
  }
  const axis =
    totalLen > 0 && Math.hypot(sx, sy) > 1e-6 * totalLen
      ? Math.atan2(sy, sx) / 4
      : minimumRotatedRectangle(ring).mainAxis;

  const ca = Math.cos(axis);
  const sa = Math.sin(axis);
  const rot: Point2D[] = ring.map(([x, y]) => [
    x * ca + y * sa,
    -x * sa + y * ca,
  ]);

  const n = rot.length;
  const kinds = new Uint8Array(n);
  const lens = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const a = rot[i];
    const b = rot[(i + 1) % n];
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    lens[i] = Math.hypot(dx, dy);
    const deg = ((((Math.atan2(dy, dx) * 180) / Math.PI) % 180) + 180) % 180;
    if (deg < snapDeg || deg > 180 - snapDeg)
      kinds[i] = 0; // H
    else if (Math.abs(deg - 90) < snapDeg)
      kinds[i] = 1; // V
    else kinds[i] = 2; // F
  }

  const starts: number[] = [];
  for (let i = 0; i < n; i++) {
    if (kinds[i] !== kinds[(i - 1 + n) % n] || kinds[i] === 2) starts.push(i);
  }
  if (starts.length < 3) return [...ring];

  const groups: number[][] = [];
  for (let off = 0; off < n; off++) {
    const idx = (starts[0] + off) % n;
    const prev = groups[groups.length - 1];
    if (
      prev &&
      kinds[idx] === kinds[prev[prev.length - 1]] &&
      kinds[idx] !== 2
    ) {
      prev.push(idx);
    } else {
      groups.push([idx]);
    }
  }
  if (groups.length < 3) return [...ring];

  type Seg =
    | { k: "H"; v: number }
    | { k: "V"; v: number }
    | { k: "F"; a: Point2D; b: Point2D };

  const segs: Seg[] = groups.map((g) => {
    let wSum = 0;
    let mx = 0;
    let my = 0;
    for (const i of g) {
      const a = rot[i];
      const b = rot[(i + 1) % n];
      const w = lens[i] + 1e-9;
      mx += w * 0.5 * (a[0] + b[0]);
      my += w * 0.5 * (a[1] + b[1]);
      wSum += w;
    }
    if (kinds[g[0]] === 0) return { k: "H", v: my / wSum };
    if (kinds[g[0]] === 1) return { k: "V", v: mx / wSum };
    return { k: "F", a: rot[g[0]], b: rot[(g[g.length - 1] + 1) % n] };
  });

  const intersect = (s1: Seg, s2: Seg, fallback: Point2D): Point2D => {
    if (s1.k === "H" && s2.k === "V") return [s2.v, s1.v];
    if (s1.k === "V" && s2.k === "H") return [s1.v, s2.v];
    let [x, y] = fallback;
    if (s1.k === "H") y = s1.v;
    else if (s1.k === "V") x = s1.v;
    if (s2.k === "H") y = s2.v;
    else if (s2.k === "V") x = s2.v;
    return [x, y];
  };

  const snapped: Point2D[] = [];
  for (let j = 0; j < segs.length; j++) {
    const prev = segs[(j - 1 + segs.length) % segs.length];
    const cur = segs[j];
    const orig = rot[groups[j][0]];
    const pt = intersect(prev, cur, orig);
    const moved = Math.hypot(pt[0] - orig[0], pt[1] - orig[1]);
    const [rx, ry] = moved <= 2.5 ? pt : orig;
    snapped.push([rx * ca - ry * sa, rx * sa + ry * ca]);
  }

  const baseArea = ringArea(ring);
  const valid = makeValidRingPolygons(snapped);
  if (valid.length !== 1) return [...ring];
  const candArea = ringArea(valid[0].outer);
  if (baseArea > 0 && Math.abs(candArea - baseArea) > 0.2 * baseArea) {
    return [...ring];
  }
  return valid[0].outer;
};

const processPolygonCoords = (
  coords: number[][][],
  cfg: BrowserPostProcessConfig,
): number[][][] | null => {
  if (!coords[0] || coords[0].length < 4) return null;
  const [lon0, lat0] = coords[0][0];

  const transformRing = (
    ring: number[][],
    isOuter: boolean,
  ): number[][] | null => {
    const open = ring.slice(0, -1) as Array<[number, number]>;
    if (open.length < 3) return null;
    let metric = toLocalMetres(open, lon0, lat0);
    if (cfg.simplifyToleranceM > 0) {
      metric = simplifyRingDP(metric, cfg.simplifyToleranceM);
    }
    if (cfg.orthogonalize && isOuter) {
      metric = orthogonalizeMetricRing(metric);
    }
    if (metric.length < 3 || ringArea(metric) <= 1e-6) return null;
    const wgs = fromLocalMetres(metric, lon0, lat0);
    wgs.push([wgs[0][0], wgs[0][1]]);
    return wgs;
  };

  const outer = transformRing(coords[0], true);
  if (!outer) return null;
  const holes = coords
    .slice(1)
    .map((h) => transformRing(h, false))
    .filter((h): h is number[][] => h !== null);
  return [outer, ...holes];
};

/** Filters small polygons, simplifies or squares outlines in local metres, or reduces features to centroids. */
export const applyBrowserPostProcessing = (
  collection: GeoJSON.FeatureCollection | null,
  config: BrowserPostProcessConfig,
): GeoJSON.FeatureCollection | null => {
  if (!collection) return null;
  if (isDefaultBrowserPostProcess(config)) return collection;

  const features: GeoJSON.Feature[] = [];

  for (const feature of collection.features) {
    if (!feature.geometry) continue;
    let currentGeom: GeoJSON.Geometry = feature.geometry;

    if (currentGeom.type === "Polygon") {
      if (config.simplifyToleranceM > 0 || config.orthogonalize) {
        const nextCoords = processPolygonCoords(
          currentGeom.coordinates,
          config,
        );
        if (!nextCoords) continue;
        currentGeom = { type: "Polygon", coordinates: nextCoords };
      }
      if (config.minAreaSqm > 0) {
        const sqm = area({
          type: "Feature",
          geometry: currentGeom,
          properties: {},
        });
        if (sqm < config.minAreaSqm) continue;
      }
    } else if (currentGeom.type === "MultiPolygon") {
      let polys = currentGeom.coordinates;
      if (config.simplifyToleranceM > 0 || config.orthogonalize) {
        polys = polys
          .map((c) => processPolygonCoords(c, config))
          .filter((c): c is number[][][] => c !== null);
        if (polys.length === 0) continue;
        currentGeom = { type: "MultiPolygon", coordinates: polys };
      }
      if (config.minAreaSqm > 0) {
        const sqm = area({
          type: "Feature",
          geometry: currentGeom,
          properties: {},
        });
        if (sqm < config.minAreaSqm) continue;
      }
    } else if (
      currentGeom.type === "LineString" &&
      config.simplifyToleranceM > 0
    ) {
      const coords = currentGeom.coordinates as Array<[number, number]>;
      if (coords.length >= 2) {
        const [lon0, lat0] = coords[0];
        const simplified = simplifyPolylineDP(
          toLocalMetres(coords, lon0, lat0),
          config.simplifyToleranceM,
        );
        if (simplified.length < 2) continue;
        currentGeom = {
          type: "LineString",
          coordinates: fromLocalMetres(simplified, lon0, lat0),
        };
      }
    }

    const updatedFeature: GeoJSON.Feature = {
      ...feature,
      geometry: currentGeom,
    };

    if (config.centroid) {
      const pt = geometricFeatureCentroid(updatedFeature);
      if (!pt) continue;
      const isPoly =
        currentGeom.type === "Polygon" || currentGeom.type === "MultiPolygon";
      const areaProps = isPoly
        ? {
            area_sqm: Number(
              area({
                type: "Feature",
                geometry: currentGeom,
                properties: {},
              }).toFixed(2),
            ),
          }
        : {};
      features.push({
        type: "Feature",
        geometry: {
          type: "Point",
          coordinates: pt,
        },
        properties: {
          ...feature.properties,
          ...areaProps,
        },
      });
    } else {
      features.push(updatedFeature);
    }
  }

  return {
    type: "FeatureCollection",
    features,
  };
};
