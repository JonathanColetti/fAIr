import { TileServiceType } from "@/enums";

export type OsmImageryPreset = {
  id: string;
  name: string;
  shortLabel: string;
  tileUrl: string;
  tileServiceType: TileServiceType;
  attribution: string;
};

/** Global OSM-compatible aerial imagery layers with CORS enabled for browser tile access. */
export const OSM_IMAGERY_PRESETS: readonly OsmImageryPreset[] = [
  {
    id: "bing-aerial",
    name: "Bing Aerial",
    shortLabel: "Bing Aerial",
    tileUrl:
      "https://ecn.t0.tiles.virtualearth.net/tiles/a{quadkey}.jpeg?g=14009",
    tileServiceType: TileServiceType.XYZ,
    attribution: "Microsoft Bing Maps Aerial",
  },
  {
    id: "esri-world-imagery",
    name: "Esri World Imagery",
    shortLabel: "Esri World Imagery",
    tileUrl:
      "https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    tileServiceType: TileServiceType.XYZ,
    attribution: "Esri, Maxar, Earthstar Geographics",
  },
  {
    id: "esri-clarity",
    name: "Esri World Imagery (Clarity)",
    shortLabel: "Esri Clarity",
    tileUrl:
      "https://clarity.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    tileServiceType: TileServiceType.XYZ,
    attribution: "Esri World Imagery Clarity",
  },
];

export const findImageryPresetByUrl = (
  url: string | null | undefined,
): OsmImageryPreset | null => {
  if (!url) return null;
  const trimmed = url.trim();
  return (
    OSM_IMAGERY_PRESETS.find((preset) => preset.tileUrl === trimmed) ?? null
  );
};
