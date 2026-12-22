import difference from "@turf/difference";
import { featureCollection, polygon as turfPolygon } from "@turf/helpers";
import {
  applyAffine,
  epsg3857ToLonLat,
} from "@/features/try-fair/browser-inference/geo-math";
import { connectedComponents } from "@/features/try-fair/browser-inference/raster-ops";
import type { AffineTransform } from "@/features/try-fair/browser-inference/types";

export type Point2D = readonly [x: number, y: number];

/** Planar polygon with open rings (`outer` and `holes` omit the repeated closing vertex). */
export type PlanarPolygon = {
  outer: Point2D[];
  holes: Point2D[][];
};

// Keeps pixel coordinates near (0, 0) so @turf/difference runs in flat planar coordinates.
const PLANAR_DEG_SCALE = 1e-5;

/** Signed area of an open ring; positive is clockwise in y-down pixel coordinates. */
export const signedRingArea = (ring: ReadonlyArray<Point2D>): number => {
  const n = ring.length;
  if (n < 3) return 0;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const [x0, y0] = ring[i];
    const [x1, y1] = ring[(i + 1) % n];
    sum += x0 * y1 - x1 * y0;
  }
  return 0.5 * sum;
};

export const ringArea = (ring: ReadonlyArray<Point2D>): number =>
  Math.abs(signedRingArea(ring));

export const polygonArea = (poly: PlanarPolygon): number => {
  let area = ringArea(poly.outer);
  for (const hole of poly.holes) {
    area -= ringArea(hole);
  }
  return Math.max(0, area);
};

export const ringPerimeter = (ring: ReadonlyArray<Point2D>): number => {
  const n = ring.length;
  if (n < 2) return 0;
  let total = 0;
  for (let i = 0; i < n; i++) {
    const [x0, y0] = ring[i];
    const [x1, y1] = ring[(i + 1) % n];
    total += Math.hypot(x1 - x0, y1 - y0);
  }
  return total;
};

export const polygonPerimeter = (poly: PlanarPolygon): number => {
  let total = ringPerimeter(poly.outer);
  for (const hole of poly.holes) total += ringPerimeter(hole);
  return total;
};

export const polygonBBox = (
  poly: PlanarPolygon,
): [minX: number, minY: number, maxX: number, maxY: number] => {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const [x, y] of poly.outer) {
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  }
  return [minX, minY, maxX, maxY];
};

export const bboxesOverlap = (
  a: readonly [number, number, number, number],
  b: readonly [number, number, number, number],
): boolean => a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];

export const pointInRing = (
  pt: Point2D,
  ring: ReadonlyArray<Point2D>,
): boolean => {
  const [px, py] = pt;
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i];
    const [xj, yj] = ring[j];
    if (yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) {
      inside = !inside;
    }
  }
  return inside;
};

export const pointInPolygon = (pt: Point2D, poly: PlanarPolygon): boolean => {
  if (!pointInRing(pt, poly.outer)) return false;
  for (const hole of poly.holes) {
    if (pointInRing(pt, hole)) return false;
  }
  return true;
};

/** Interior point of `poly`, matching shapely's `representative_point()` for block ownership checks. */
export const representativePoint = (poly: PlanarPolygon): Point2D => {
  const [minX, minY, maxX, maxY] = polygonBBox(poly);
  const cy = (minY + maxY) / 2;
  const height = maxY - minY;
  const rings = [poly.outer, ...poly.holes];
  const offsets = [0, -0.15, 0.15, -0.3, 0.3, -0.42, 0.42];

  for (const frac of offsets) {
    const y = cy + frac * height;
    const xs: number[] = [];
    for (const ring of rings) {
      for (let i = 0; i < ring.length; i++) {
        const [x0, y0] = ring[i];
        const [x1, y1] = ring[(i + 1) % ring.length];
        if ((y0 <= y && y1 > y) || (y1 <= y && y0 > y)) {
          xs.push(x0 + ((y - y0) / (y1 - y0)) * (x1 - x0));
        }
      }
    }
    xs.sort((a, b) => a - b);
    let bestMid: number | null = null;
    let bestSpan = 0;
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const span = xs[k + 1] - xs[k];
      if (span > bestSpan) {
        bestSpan = span;
        bestMid = 0.5 * (xs[k] + xs[k + 1]);
      }
    }
    if (bestMid !== null && bestSpan > 0) {
      return [bestMid, y];
    }
  }
  return [(minX + maxX) / 2, cy];
};

/** Removes consecutive duplicate points and exact collinear vertices along axis-aligned runs. */
const compactAxisCollinear = (ring: Point2D[]): Point2D[] => {
  const deduped: Point2D[] = [];
  for (const pt of ring) {
    const prev = deduped[deduped.length - 1];
    if (!prev || prev[0] !== pt[0] || prev[1] !== pt[1]) {
      deduped.push(pt);
    }
  }
  if (
    deduped.length > 1 &&
    deduped[0][0] === deduped[deduped.length - 1][0] &&
    deduped[0][1] === deduped[deduped.length - 1][1]
  ) {
    deduped.pop();
  }
  if (deduped.length < 3) return deduped;

  const out: Point2D[] = [];
  const n = deduped.length;
  for (let i = 0; i < n; i++) {
    const prev = deduped[(i - 1 + n) % n];
    const cur = deduped[i];
    const next = deduped[(i + 1) % n];
    const sameX = prev[0] === cur[0] && cur[0] === next[0];
    const sameY = prev[1] === cur[1] && cur[1] === next[1];
    if (!sameX && !sameY) {
      out.push(cur);
    }
  }
  return out;
};

/** Traces 4-connected pixel boundaries into polygons, matching rasterio.features.shapes and regular.py:outer_ring. */
export const traceBinaryMaskPolygons = (
  mask: Uint8Array,
  height: number,
  width: number,
  offsetX = 0,
  offsetY = 0,
  pixelScale = 1,
): PlanarPolygon[] => {
  const { count, labels } = connectedComponents(mask, height, width, 4);
  if (count === 0) return [];

  const gridW = width + 1;
  // Direction encoding: 0 = Right (+x), 1 = Down (+y), 2 = Left (-x), 3 = Up (-y)
  const dx = [1, 0, -1, 0];
  const dy = [0, 1, 0, -1];

  const componentEdges: Array<Array<{ from: number; dir: number }>> =
    Array.from({ length: count + 1 }, () => []);

  for (let r = 0; r < height; r++) {
    const base = r * width;
    for (let c = 0; c < width; c++) {
      const comp = labels[base + c];
      if (comp === 0) continue;
      if (r === 0 || labels[base - width + c] !== comp) {
        componentEdges[comp].push({ from: r * gridW + c, dir: 0 });
      }
      if (c + 1 === width || labels[base + c + 1] !== comp) {
        componentEdges[comp].push({ from: r * gridW + (c + 1), dir: 1 });
      }
      if (r + 1 === height || labels[base + width + c] !== comp) {
        componentEdges[comp].push({
          from: (r + 1) * gridW + (c + 1),
          dir: 2,
        });
      }
      if (c === 0 || labels[base + c - 1] !== comp) {
        componentEdges[comp].push({ from: (r + 1) * gridW + c, dir: 3 });
      }
    }
  }

  const polygons: PlanarPolygon[] = [];

  for (let comp = 1; comp <= count; comp++) {
    const edges = componentEdges[comp];
    if (edges.length < 4) continue;

    // Outgoing direction bitmask (bits 0..3) keyed by vertex index.
    const outgoing = new Map<number, number>();
    for (const e of edges) {
      outgoing.set(e.from, (outgoing.get(e.from) ?? 0) | (1 << e.dir));
    }

    let outer: Point2D[] | null = null;
    let outerArea = -1;
    const holes: Point2D[][] = [];

    for (const startEdge of edges) {
      const startMask = outgoing.get(startEdge.from) ?? 0;
      if ((startMask & (1 << startEdge.dir)) === 0) continue;

      const rawRing: Point2D[] = [];
      let v = startEdge.from;
      let dir = startEdge.dir;

      for (;;) {
        const maskAtV = outgoing.get(v) ?? 0;
        if ((maskAtV & (1 << dir)) === 0) break;
        const remaining = maskAtV & ~(1 << dir);
        if (remaining === 0) outgoing.delete(v);
        else outgoing.set(v, remaining);

        const vy = Math.trunc(v / gridW);
        const vx = v - vy * gridW;
        rawRing.push([offsetX + vx * pixelScale, offsetY + vy * pixelScale]);

        const nx = vx + dx[dir];
        const ny = vy + dy[dir];
        v = ny * gridW + nx;
        const nextMask = outgoing.get(v) ?? 0;
        if (nextMask === 0) break;

        // Right-turn priority keeps 4-connected pinch corners non-self-intersecting.
        const right = (dir + 1) & 3;
        const straight = dir;
        const left = (dir + 3) & 3;
        const back = (dir + 2) & 3;
        if (nextMask & (1 << right)) dir = right;
        else if (nextMask & (1 << straight)) dir = straight;
        else if (nextMask & (1 << left)) dir = left;
        else dir = back;

        if (v === startEdge.from && dir === startEdge.dir) break;
      }

      const ring = compactAxisCollinear(rawRing);
      if (ring.length < 3) continue;
      const sArea = signedRingArea(ring);
      if (sArea > 0) {
        if (sArea > outerArea) {
          outerArea = sArea;
          outer = ring;
        }
      } else if (sArea < 0) {
        holes.push(ring);
      }
    }

    if (outer) {
      // Match `regular.py:outer_ring` canonical vertex-0 (topmost, then leftmost).
      let bestIdx = 0;
      for (let i = 1; i < outer.length; i++) {
        if (
          outer[i][1] < outer[bestIdx][1] ||
          (outer[i][1] === outer[bestIdx][1] && outer[i][0] < outer[bestIdx][0])
        ) {
          bestIdx = i;
        }
      }
      if (bestIdx > 0) {
        outer = [...outer.slice(bestIdx), ...outer.slice(0, bestIdx)];
      }
      if (outer.length > 1 && outer[1][0] !== outer[0][0]) {
        outer = [outer[0], ...outer.slice(1).reverse()];
      }
      polygons.push({ outer, holes });
    }
  }

  return polygons;
};

export const traceLabelMapPolygons = (
  labels: Int32Array,
  height: number,
  width: number,
): Map<number, PlanarPolygon[]> => {
  let maxId = 0;
  for (let i = 0; i < labels.length; i++) {
    if (labels[i] > maxId) maxId = labels[i];
  }
  const result = new Map<number, PlanarPolygon[]>();
  if (maxId <= 0) return result;

  const loR = new Int32Array(maxId + 1).fill(height);
  const loC = new Int32Array(maxId + 1).fill(width);
  const hiR = new Int32Array(maxId + 1).fill(-1);
  const hiC = new Int32Array(maxId + 1).fill(-1);

  for (let r = 0; r < height; r++) {
    const base = r * width;
    for (let c = 0; c < width; c++) {
      const k = labels[base + c];
      if (k <= 0) continue;
      if (r < loR[k]) loR[k] = r;
      if (r > hiR[k]) hiR[k] = r;
      if (c < loC[k]) loC[k] = c;
      if (c > hiC[k]) hiC[k] = c;
    }
  }

  for (let k = 1; k <= maxId; k++) {
    if (hiR[k] < 0) continue;
    const subH = hiR[k] - loR[k] + 1;
    const subW = hiC[k] - loC[k] + 1;
    const mask = new Uint8Array(subH * subW);
    for (let r = 0; r < subH; r++) {
      const srcBase = (loR[k] + r) * width + loC[k];
      const dstBase = r * subW;
      for (let c = 0; c < subW; c++) {
        if (labels[srcBase + c] === k) mask[dstBase + c] = 1;
      }
    }
    const polys = traceBinaryMaskPolygons(mask, subH, subW, loC[k], loR[k], 1);
    if (polys.length > 0) result.set(k, polys);
  }
  return result;
};

const pointSegmentDistance = (pt: Point2D, a: Point2D, b: Point2D): number => {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const lenSq = dx * dx + dy * dy;
  if (lenSq === 0) return Math.hypot(pt[0] - a[0], pt[1] - a[1]);
  const t = Math.max(
    0,
    Math.min(1, ((pt[0] - a[0]) * dx + (pt[1] - a[1]) * dy) / lenSq),
  );
  return Math.hypot(pt[0] - (a[0] + t * dx), pt[1] - (a[1] + t * dy));
};

export const simplifyPolylineDP = (
  points: ReadonlyArray<Point2D>,
  tolerance: number,
): Point2D[] => {
  if (points.length <= 2 || tolerance <= 0) return [...points];
  const keep = new Uint8Array(points.length);
  keep[0] = 1;
  keep[points.length - 1] = 1;
  const stack: Array<[number, number]> = [[0, points.length - 1]];

  while (stack.length > 0) {
    const [first, last] = stack.pop()!;
    if (last - first <= 1) continue;
    let maxDist = -1;
    let split = -1;
    for (let i = first + 1; i < last; i++) {
      const d = pointSegmentDistance(points[i], points[first], points[last]);
      if (d > maxDist) {
        maxDist = d;
        split = i;
      }
    }
    if (maxDist > tolerance && split >= 0) {
      keep[split] = 1;
      stack.push([first, split], [split, last]);
    }
  }

  const out: Point2D[] = [];
  for (let i = 0; i < points.length; i++) {
    if (keep[i]) out.push(points[i]);
  }
  return out;
};

export const simplifyRingDP = (
  ring: ReadonlyArray<Point2D>,
  tolerance: number,
): Point2D[] => {
  if (ring.length <= 3 || tolerance <= 0) return [...ring];
  const closed = [...ring, ring[0]];
  const simplified = simplifyPolylineDP(closed, tolerance);
  simplified.pop();
  return simplified.length >= 3 ? simplified : [...ring];
};

export const simplifyPolygonDP = (
  poly: PlanarPolygon,
  tolerance: number,
): PlanarPolygon => {
  if (tolerance <= 0) return poly;
  const outer = simplifyRingDP(poly.outer, tolerance);
  if (outer.length < 3 || ringArea(outer) <= 0) return poly;
  const holes = poly.holes
    .map((h) => simplifyRingDP(h, tolerance))
    .filter((h) => h.length >= 3 && ringArea(h) > 0);
  return { outer, holes };
};

const triangleArea = (a: Point2D, b: Point2D, c: Point2D): number =>
  0.5 * Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]));

/** Visvalingam-Whyatt ring simplification with area threshold `tolerance^2`, matching shapely.coverage_simplify. */
export const simplifyRingVW = (
  ring: ReadonlyArray<Point2D>,
  tolerance: number,
): Point2D[] => {
  if (ring.length <= 3 || tolerance <= 0) return [...ring];
  const areaThreshold = tolerance * tolerance;
  const pts = [...ring];

  while (pts.length > 3) {
    const n = pts.length;
    let minArea = Infinity;
    let minIdx = -1;
    for (let i = 0; i < n; i++) {
      const a = pts[(i - 1 + n) % n];
      const b = pts[i];
      const c = pts[(i + 1) % n];
      const area = triangleArea(a, b, c);
      if (area < minArea) {
        minArea = area;
        minIdx = i;
      }
    }
    if (minArea >= areaThreshold || minIdx < 0) break;
    pts.splice(minIdx, 1);
  }
  return pts;
};

/** Checks whether an open ring has any non-adjacent crossing or touching segments. */
export const isSimpleRing = (ring: ReadonlyArray<Point2D>): boolean => {
  const n = ring.length;
  if (n < 3) return false;
  if (ringArea(ring) <= 1e-9) return false;

  const cross = (a: Point2D, b: Point2D, c: Point2D): number =>
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);

  const onSeg = (a: Point2D, b: Point2D, p: Point2D): boolean =>
    Math.min(a[0], b[0]) - 1e-9 <= p[0] &&
    p[0] <= Math.max(a[0], b[0]) + 1e-9 &&
    Math.min(a[1], b[1]) - 1e-9 <= p[1] &&
    p[1] <= Math.max(a[1], b[1]) + 1e-9;

  for (let i = 0; i < n; i++) {
    const a1 = ring[i];
    const a2 = ring[(i + 1) % n];
    for (let j = i + 2; j < n; j++) {
      if (i === 0 && j === n - 1) continue;
      const b1 = ring[j];
      const b2 = ring[(j + 1) % n];
      const d1 = cross(a1, a2, b1);
      const d2 = cross(a1, a2, b2);
      const d3 = cross(b1, b2, a1);
      const d4 = cross(b1, b2, a2);
      if (
        ((d1 > 1e-9 && d2 < -1e-9) || (d1 < -1e-9 && d2 > 1e-9)) &&
        ((d3 > 1e-9 && d4 < -1e-9) || (d3 < -1e-9 && d4 > 1e-9))
      ) {
        return false;
      }
      if (Math.abs(d1) <= 1e-9 && onSeg(a1, a2, b1)) return false;
      if (Math.abs(d2) <= 1e-9 && onSeg(a1, a2, b2)) return false;
      if (Math.abs(d3) <= 1e-9 && onSeg(b1, b2, a1)) return false;
      if (Math.abs(d4) <= 1e-9 && onSeg(b1, b2, a2)) return false;
    }
  }
  return true;
};

/** Ensures clockwise orientation (`signedRingArea > 0` in y-down screen coords) for outer rings, CCW for holes. */
export const normalizePolygonOrientation = (
  poly: PlanarPolygon,
): PlanarPolygon => {
  const outer =
    signedRingArea(poly.outer) >= 0 ? poly.outer : [...poly.outer].reverse();
  const holes = poly.holes.map((h) =>
    signedRingArea(h) <= 0 ? h : [...h].reverse(),
  );
  return { outer, holes };
};

const toScaledGeoJSONRing = (ring: ReadonlyArray<Point2D>): number[][] => {
  const coords = ring.map(([x, y]) => [
    x * PLANAR_DEG_SCALE,
    y * PLANAR_DEG_SCALE,
  ]);
  coords.push([coords[0][0], coords[0][1]]);
  return coords;
};

const fromScaledGeoJSONPolygon = (
  coords: number[][][],
): PlanarPolygon | null => {
  if (!coords.length || coords[0].length < 4) return null;
  const parseRing = (r: number[][]): Point2D[] =>
    r
      .slice(0, -1)
      .map(([x, y]) => [x / PLANAR_DEG_SCALE, y / PLANAR_DEG_SCALE] as const);
  const outer = parseRing(coords[0]);
  if (outer.length < 3 || ringArea(outer) <= 1e-9) return null;
  const holes = coords
    .slice(1)
    .map(parseRing)
    .filter((h) => h.length >= 3 && ringArea(h) > 1e-9);
  return normalizePolygonOrientation({ outer, holes });
};

/** Splits a self-intersecting ring into valid simple polygons, matching shapely.make_valid. */
export const makeValidRingPolygons = (ring: Point2D[]): PlanarPolygon[] => {
  if (ring.length < 3) return [];
  if (isSimpleRing(ring)) {
    return [normalizePolygonOrientation({ outer: ring, holes: [] })];
  }
  try {
    const subject = turfPolygon([toScaledGeoJSONRing(ring)]);
    const dummy = turfPolygon([
      [
        [-10, -10],
        [-9.9999, -10],
        [-10, -9.9999],
        [-10, -10],
      ],
    ]);
    const cleaned = difference(featureCollection([subject, dummy]));
    if (!cleaned) return [];
    if (cleaned.geometry.type === "Polygon") {
      const p = fromScaledGeoJSONPolygon(cleaned.geometry.coordinates);
      return p ? [p] : [];
    }
    if (cleaned.geometry.type === "MultiPolygon") {
      return cleaned.geometry.coordinates
        .map(fromScaledGeoJSONPolygon)
        .filter((p): p is PlanarPolygon => p !== null);
    }
  } catch {
    // Ignore clipper failure on degenerate collinear self-overlaps.
  }
  return [];
};

export const subtractPolygons = (
  subject: PlanarPolygon[],
  clip: PlanarPolygon[],
): PlanarPolygon[] => {
  if (subject.length === 0 || clip.length === 0) return subject;
  let current = subject;
  const clipBoxes = clip.map(polygonBBox);

  for (let cIdx = 0; cIdx < clip.length; cIdx++) {
    const clipPoly = clip[cIdx];
    const clipBox = clipBoxes[cIdx];
    const next: PlanarPolygon[] = [];

    for (const sub of current) {
      if (!bboxesOverlap(polygonBBox(sub), clipBox)) {
        next.push(sub);
        continue;
      }
      try {
        const subFeat = turfPolygon([
          toScaledGeoJSONRing(sub.outer),
          ...sub.holes.map(toScaledGeoJSONRing),
        ]);
        const clipFeat = turfPolygon([
          toScaledGeoJSONRing(clipPoly.outer),
          ...clipPoly.holes.map(toScaledGeoJSONRing),
        ]);
        const diff = difference(featureCollection([subFeat, clipFeat]));
        if (!diff) continue;
        if (diff.geometry.type === "Polygon") {
          const p = fromScaledGeoJSONPolygon(diff.geometry.coordinates);
          if (p) next.push(p);
        } else if (diff.geometry.type === "MultiPolygon") {
          for (const coords of diff.geometry.coordinates) {
            const p = fromScaledGeoJSONPolygon(coords);
            if (p) next.push(p);
          }
        }
      } catch {
        next.push(sub);
      }
    }
    current = next;
    if (current.length === 0) break;
  }
  return current;
};

export const booleanOverlapAreas = (
  a: PlanarPolygon,
  b: PlanarPolygon,
): { intersection: number; union: number; symmetricDifference: number } => {
  const areaA = polygonArea(a);
  const areaB = polygonArea(b);
  if (!bboxesOverlap(polygonBBox(a), polygonBBox(b))) {
    return {
      intersection: 0,
      union: areaA + areaB,
      symmetricDifference: areaA + areaB,
    };
  }
  const aMinusB = subtractPolygons([a], [b]).reduce(
    (sum, p) => sum + polygonArea(p),
    0,
  );
  const intersection = Math.max(0, areaA - aMinusB);
  const union = Math.max(0, areaB + aMinusB);
  const symmetricDifference = Math.max(0, 2 * aMinusB + areaB - areaA);
  return { intersection, union, symmetricDifference };
};

/** Area, centroid, and central second moments of an open ring (cv2.moments). */
export const ringMoments = (
  ring: ReadonlyArray<Point2D>,
): {
  m00: number;
  cx: number;
  cy: number;
  mu20: number;
  mu02: number;
  mu11: number;
} | null => {
  const n = ring.length;
  if (n < 3) return null;
  let a2 = 0;
  let cx6 = 0;
  let cy6 = 0;
  let ix12 = 0;
  let iy12 = 0;
  let ixy24 = 0;

  for (let i = 0; i < n; i++) {
    const [x0, y0] = ring[i];
    const [x1, y1] = ring[(i + 1) % n];
    const cross = x0 * y1 - x1 * y0;
    a2 += cross;
    cx6 += (x0 + x1) * cross;
    cy6 += (y0 + y1) * cross;
    ix12 += (x0 * x0 + x0 * x1 + x1 * x1) * cross;
    iy12 += (y0 * y0 + y0 * y1 + y1 * y1) * cross;
    ixy24 += (x0 * y1 + 2 * x0 * y0 + 2 * x1 * y1 + x1 * y0) * cross;
  }

  const m00 = 0.5 * Math.abs(a2);
  if (m00 < 1e-9) return null;
  const sign = a2 >= 0 ? 1 : -1;
  const cx = (sign * cx6) / (6 * m00);
  const cy = (sign * cy6) / (6 * m00);
  const m20 = (sign * ix12) / 12;
  const m02 = (sign * iy12) / 12;
  const m11 = (sign * ixy24) / 24;
  return {
    m00,
    cx,
    cy,
    mu20: m20 - m00 * cx * cx,
    mu02: m02 - m00 * cy * cy,
    mu11: m11 - m00 * cx * cy,
  };
};

const convexHull = (points: ReadonlyArray<Point2D>): Point2D[] => {
  const sorted = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (sorted.length <= 2) return sorted;
  const cross = (o: Point2D, a: Point2D, b: Point2D) =>
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower: Point2D[] = [];
  for (const p of sorted) {
    while (
      lower.length >= 2 &&
      cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0
    ) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper: Point2D[] = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (
      upper.length >= 2 &&
      cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0
    ) {
      upper.pop();
    }
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return [...lower, ...upper];
};

/** Minimum-area rotated bounding rectangle of `ring` (regular.py:min_rect and main_axis). */
export const minimumRotatedRectangle = (
  ring: ReadonlyArray<Point2D>,
): { area: number; mainAxis: number } => {
  const hull = convexHull(ring);
  const m = hull.length;
  if (m < 2) return { area: 0, mainAxis: 0 };

  let bestArea = Infinity;
  let bestAxis = 0;

  for (let i = 0; i < m; i++) {
    const [x0, y0] = hull[i];
    const [x1, y1] = hull[(i + 1) % m];
    const dx = x1 - x0;
    const dy = y1 - y0;
    const len = Math.hypot(dx, dy);
    if (len < 1e-12) continue;
    const ux = dx / len;
    const uy = dy / len;

    let minU = Infinity;
    let maxU = -Infinity;
    let minV = Infinity;
    let maxV = -Infinity;
    for (let j = 0; j < m; j++) {
      const [px, py] = hull[j];
      const u = px * ux + py * uy;
      const v = -px * uy + py * ux;
      if (u < minU) minU = u;
      if (u > maxU) maxU = u;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }

    const spanU = maxU - minU;
    const spanV = maxV - minV;
    const area = spanU * spanV;
    if (area < bestArea) {
      bestArea = area;
      bestAxis = spanU >= spanV ? Math.atan2(uy, ux) : Math.atan2(ux, -uy);
    }
  }

  return {
    area: Number.isFinite(bestArea) ? bestArea : 0,
    mainAxis: bestAxis,
  };
};

export const planarPolygonToWgs84GeoJSON = (
  poly: PlanarPolygon,
  toEpsg3857: AffineTransform,
): GeoJSON.Polygon => {
  const projectRing = (
    ring: ReadonlyArray<Point2D>,
    ccw: boolean,
  ): number[][] => {
    const pts = ring.map(([col, row]) => {
      const [mx, my] = applyAffine(toEpsg3857, col, row);
      const [lon, lat] = epsg3857ToLonLat(mx, my);
      return [Number(lon.toFixed(7)), Number(lat.toFixed(7))];
    });
    // RFC 7946 right-hand rule: exterior rings run counter-clockwise, holes clockwise.
    let signedLonLat = 0;
    for (let i = 0; i < pts.length; i++) {
      const [x0, y0] = pts[i];
      const [x1, y1] = pts[(i + 1) % pts.length];
      signedLonLat += x0 * y1 - x1 * y0;
    }
    const isCcw = signedLonLat > 0;
    const oriented = isCcw === ccw ? pts : [...pts].reverse();
    oriented.push([oriented[0][0], oriented[0][1]]);
    return oriented;
  };

  return {
    type: "Polygon",
    coordinates: [
      projectRing(poly.outer, true),
      ...poly.holes.map((hole) => projectRing(hole, false)),
    ],
  };
};
