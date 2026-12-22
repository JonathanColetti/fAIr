import type { BaseModelStacItem } from "@/features/try-fair/api/stac";

export type GeoJsonToOsmOptions = {
  model?: BaseModelStacItem | null;
  generator?: string;
  uploadPolicy?: "never" | "false" | "true";
  defaultTags?: Record<string, string>;
};

const escapeXml = (raw: string): string =>
  raw
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");

const fallbackTagsForCategory = (
  category: string | undefined,
  geometryType: GeoJSON.Geometry["type"],
): Record<string, string> => {
  const cat = (category ?? "").toLowerCase();
  if (cat.includes("road") || cat.includes("street")) {
    return { highway: "road" };
  }
  if (cat.includes("tree") || cat.includes("forest")) {
    return { natural: "tree" };
  }
  if (cat.includes("solar")) {
    return { power: "generator", "generator:source": "solar" };
  }
  if (cat.includes("waste") || cat.includes("trash")) {
    return { amenity: "waste_disposal" };
  }
  if (cat.includes("water")) {
    return { natural: "water" };
  }
  if (geometryType === "LineString" || geometryType === "MultiLineString") {
    return { highway: "road" };
  }
  return { building: "yes" };
};

/** Picks OSM tags from the model's `classification:classes[*]["fair:osm_tags"]`, or falls back by category. */
export const resolveOsmTagsForFeature = (
  feature: GeoJSON.Feature,
  model?: BaseModelStacItem | null,
  defaultTags?: Record<string, string>,
): Record<string, string> => {
  if (defaultTags && Object.keys(defaultTags).length > 0) {
    return { ...defaultTags };
  }

  const classes =
    model?.properties["mlm:output"]?.[0]?.["classification:classes"] ?? [];

  const rawClass =
    feature.properties?.class ??
    feature.properties?.class_id ??
    feature.properties?.label;
  const classNum = typeof rawClass === "number" ? rawClass : Number(rawClass);

  if (classes.length > 0) {
    const exact = Number.isFinite(classNum)
      ? classes.find((c) => c.value === classNum && !c.nodata)
      : undefined;
    const chosen =
      exact ?? classes.find((c) => !c.nodata && c.value > 0) ?? classes[0];
    if (
      chosen?.["fair:osm_tags"] &&
      Object.keys(chosen["fair:osm_tags"]).length > 0
    ) {
      return { ...chosen["fair:osm_tags"] };
    }
  }

  return fallbackTagsForCategory(
    model?.properties["fair:category"],
    feature.geometry?.type ?? "Polygon",
  );
};

type OsmNode = {
  id: number;
  lon: string;
  lat: string;
  tags: Record<string, string>;
};

type OsmWay = {
  id: number;
  nodeRefs: number[];
  tags: Record<string, string>;
};

type OsmRelationMember = {
  type: "way";
  ref: number;
  role: "outer" | "inner";
};

type OsmRelation = {
  id: number;
  members: OsmRelationMember[];
  tags: Record<string, string>;
};

/**
 * Serializes a FeatureCollection as OSM XML v0.6 with negative IDs and `upload="never"`,
 * so raw predictions open as a non-uploadable reference layer in JOSM.
 */
export const geoJSONToOsmXml = (
  collection: GeoJSON.FeatureCollection,
  options: GeoJsonToOsmOptions = {},
): string => {
  const {
    model = null,
    generator = "fAIr",
    uploadPolicy = "never",
    defaultTags,
  } = options;

  let nextId = -1;
  const allocId = () => nextId--;

  const nodes: OsmNode[] = [];
  const ways: OsmWay[] = [];
  const relations: OsmRelation[] = [];
  const sharedVertexMap = new Map<string, number>();

  const getOrCreateVertexNode = (coord: GeoJSON.Position): number => {
    const lon = Number(coord[0]).toFixed(7);
    const lat = Number(coord[1]).toFixed(7);
    const key = `${lon},${lat}`;
    const existing = sharedVertexMap.get(key);
    if (existing !== undefined) return existing;
    const id = allocId();
    sharedVertexMap.set(key, id);
    nodes.push({ id, lon, lat, tags: {} });
    return id;
  };

  const createRingWay = (
    ring: GeoJSON.Position[],
    tags: Record<string, string>,
  ): number | null => {
    if (ring.length < 4) return null;
    const refs: number[] = [];
    for (let i = 0; i < ring.length - 1; i++) {
      const ref = getOrCreateVertexNode(ring[i]);
      if (refs.length === 0 || refs[refs.length - 1] !== ref) {
        refs.push(ref);
      }
    }
    if (refs.length < 3) return null;
    // Close the ring by referencing the first node ID
    if (refs[refs.length - 1] !== refs[0]) {
      refs.push(refs[0]);
    }
    if (refs.length < 4) return null;
    const id = allocId();
    ways.push({ id, nodeRefs: refs, tags });
    return id;
  };

  const createLineWay = (
    coords: GeoJSON.Position[],
    tags: Record<string, string>,
  ): number | null => {
    if (coords.length < 2) return null;
    const refs: number[] = [];
    for (const c of coords) {
      const ref = getOrCreateVertexNode(c);
      if (refs.length === 0 || refs[refs.length - 1] !== ref) {
        refs.push(ref);
      }
    }
    if (refs.length < 2) return null;
    const id = allocId();
    ways.push({ id, nodeRefs: refs, tags });
    return id;
  };

  const emitPolygonRings = (
    rings: GeoJSON.Position[][],
    tags: Record<string, string>,
  ) => {
    if (rings.length === 0) return;
    if (rings.length === 1) {
      createRingWay(rings[0], tags);
      return;
    }
    const outerId = createRingWay(rings[0], {});
    if (outerId === null) return;
    const members: OsmRelationMember[] = [
      { type: "way", ref: outerId, role: "outer" },
    ];
    for (let i = 1; i < rings.length; i++) {
      const innerId = createRingWay(rings[i], {});
      if (innerId !== null) {
        members.push({ type: "way", ref: innerId, role: "inner" });
      }
    }
    relations.push({
      id: allocId(),
      members,
      tags: { ...tags, type: "multipolygon" },
    });
  };

  for (const feature of collection.features) {
    const geom = feature.geometry;
    if (!geom) continue;

    const baseTags = resolveOsmTagsForFeature(feature, model, defaultTags);
    const tags: Record<string, string> = {
      ...baseTags,
      source: baseTags.source ?? "fAIr AI prediction",
    };

    if (geom.type === "Point") {
      if (geom.coordinates.length >= 2) {
        nodes.push({
          id: allocId(),
          lon: Number(geom.coordinates[0]).toFixed(7),
          lat: Number(geom.coordinates[1]).toFixed(7),
          tags,
        });
      }
    } else if (geom.type === "MultiPoint") {
      for (const pt of geom.coordinates) {
        if (pt.length >= 2) {
          nodes.push({
            id: allocId(),
            lon: Number(pt[0]).toFixed(7),
            lat: Number(pt[1]).toFixed(7),
            tags,
          });
        }
      }
    } else if (geom.type === "LineString") {
      createLineWay(geom.coordinates, tags);
    } else if (geom.type === "MultiLineString") {
      for (const line of geom.coordinates) {
        createLineWay(line, tags);
      }
    } else if (geom.type === "Polygon") {
      emitPolygonRings(geom.coordinates, tags);
    } else if (geom.type === "MultiPolygon") {
      if (geom.coordinates.length === 1) {
        emitPolygonRings(geom.coordinates[0], tags);
      } else {
        const members: OsmRelationMember[] = [];
        for (const poly of geom.coordinates) {
          if (!poly.length) continue;
          const outerId = createRingWay(poly[0], {});
          if (outerId === null) continue;
          members.push({ type: "way", ref: outerId, role: "outer" });
          for (let i = 1; i < poly.length; i++) {
            const innerId = createRingWay(poly[i], {});
            if (innerId !== null) {
              members.push({ type: "way", ref: innerId, role: "inner" });
            }
          }
        }
        if (members.length > 0) {
          relations.push({
            id: allocId(),
            members,
            tags: { ...tags, type: "multipolygon" },
          });
        }
      }
    }
  }

  const renderTags = (tags: Record<string, string>, indent: string): string[] =>
    Object.entries(tags).map(
      ([k, v]) => `${indent}<tag k="${escapeXml(k)}" v="${escapeXml(v)}" />`,
    );

  const lines: string[] = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    `<osm version="0.6" upload="${escapeXml(uploadPolicy)}" generator="${escapeXml(generator)}">`,
  ];

  for (const node of nodes) {
    const tagLines = renderTags(node.tags, "    ");
    if (tagLines.length === 0) {
      lines.push(
        `  <node id="${node.id}" lat="${node.lat}" lon="${node.lon}" />`,
      );
    } else {
      lines.push(
        `  <node id="${node.id}" lat="${node.lat}" lon="${node.lon}">`,
        ...tagLines,
        "  </node>",
      );
    }
  }

  for (const way of ways) {
    lines.push(`  <way id="${way.id}">`);
    for (const ref of way.nodeRefs) {
      lines.push(`    <nd ref="${ref}" />`);
    }
    lines.push(...renderTags(way.tags, "    "));
    lines.push("  </way>");
  }

  for (const rel of relations) {
    lines.push(`  <relation id="${rel.id}">`);
    for (const m of rel.members) {
      lines.push(
        `    <member type="${m.type}" ref="${m.ref}" role="${m.role}" />`,
      );
    }
    lines.push(...renderTags(rel.tags, "    "));
    lines.push("  </relation>");
  }

  lines.push("</osm>");
  return lines.join("\n");
};

export const downloadTextFile = (
  content: string,
  filename: string,
  mimeType: string,
): void => {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
};

export const downloadOsmXml = (osmXml: string, filename: string): void => {
  const cleanName = filename.replace(/\.osm$/i, "");
  downloadTextFile(osmXml, `${cleanName}.osm`, "application/xml;charset=utf-8");
};
