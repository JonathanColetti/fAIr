import { DropDown } from "@/components/ui/dropdown";
import { DropdownMenuItem } from "@/components/ui/dropdown/dropdown";
import {
  ChevronDownIcon,
  CloudDownloadIcon,
  MapIcon,
} from "@/components/ui/icons";
import { ShareIcon } from "@/components/ui/icons/share-icon";
import { DropdownPlacement, TryFairMapOutputType } from "@/enums";
import { useAuth } from "@/app/providers/auth-provider";
import {
  downloadOsmXml,
  exportPredictionsToJosm,
  geoJSONToOsmXml,
} from "@/features/try-fair/export";
import { useStartMappingStore } from "@/features/try-fair/utils/start-mapping-store";
import {
  buildChoropleth,
  toPointCollection,
} from "@/features/try-fair/utils/helpers";
import { showSuccessToast, showWarningToast } from "@/utils/general-utils";
import { geoJSONDowloader } from "@/utils/geo/geo-utils";

export const getDownloadData = (
  predictions: GeoJSON.FeatureCollection,
  outputType: TryFairMapOutputType,
  predictionBBox: [number, number, number, number] | null,
  predictionGridZoom: number | null,
): GeoJSON.FeatureCollection => {
  if (outputType === TryFairMapOutputType.POINTS) {
    return toPointCollection(predictions);
  }
  if (outputType === TryFairMapOutputType.CLUSTER && predictionBBox) {
    return buildChoropleth(
      predictions,
      predictionBBox,
      predictionGridZoom ?? undefined,
    );
  }
  return predictions;
};

const ExportMapResults = () => {
  const {
    setDownloadType,
    setShowSigninModal,
    predictions,
    outputType,
    predictionBBox,
    predictionGridZoom,
    exportModel,
    exportImageryName,
    exportImageryUrl,
  } = useStartMappingStore();
  const { isAuthenticated } = useAuth();

  const hasPredictions = Boolean(predictions?.features?.length);

  const handleSelect = (value: string) => {
    if (value === "download") {
      if (!predictions) return;
      const exportData = getDownloadData(
        predictions,
        outputType,
        predictionBBox,
        predictionGridZoom,
      );
      geoJSONDowloader(
        exportData,
        `fair-predictions-${outputType.toLowerCase()}`,
      );
      return;
    }
    if (value === "osm") {
      if (!predictions) return;
      const vectorData =
        outputType === TryFairMapOutputType.POINTS
          ? getDownloadData(
              predictions,
              outputType,
              predictionBBox,
              predictionGridZoom,
            )
          : predictions;
      const xml = geoJSONToOsmXml(vectorData, {
        model: exportModel,
        uploadPolicy: "never",
      });
      downloadOsmXml(xml, "fair-predictions");
      return;
    }
    if (value === "josm") {
      if (!predictions) return;
      const vectorData =
        outputType === TryFairMapOutputType.POINTS
          ? getDownloadData(
              predictions,
              outputType,
              predictionBBox,
              predictionGridZoom,
            )
          : predictions;
      void exportPredictionsToJosm({
        predictions: vectorData,
        imageryTitle: exportImageryName || "fAIr Imagery",
        imageryUrl: exportImageryUrl || null,
        bbox: predictionBBox,
        model: exportModel,
        fallbackDownloadOnError: true,
      }).then((result) => {
        if (result.ok) {
          showSuccessToast(`Opened ${result.featureCount} features in JOSM.`);
        } else {
          showWarningToast(
            "Couldn't reach JOSM. Downloaded fair-predictions.osm instead.",
          );
        }
      });
      return;
    }
    setDownloadType(value);
  };

  const handleMapLargeArea = () => {
    if (!isAuthenticated) {
      setShowSigninModal(true);
      return;
    }

    handleSelect("large-area");
  };

  const menuItems: DropdownMenuItem[] = [
    {
      label: "Download GeoJSON",
      value: "download",
      Icon: CloudDownloadIcon,
      disabled: !hasPredictions,
      onClick: () => handleSelect("download"),
    },
    {
      label: "Download OSM XML (.osm)",
      value: "osm",
      Icon: CloudDownloadIcon,
      disabled: !hasPredictions,
      onClick: () => handleSelect("osm"),
    },
    {
      label: "Open in JOSM",
      value: "josm",
      Icon: MapIcon,
      disabled: !hasPredictions,
      dividerBefore: true,
      onClick: () => handleSelect("josm"),
    },
    {
      label: "Share to MapSwipe",
      value: "mapswipe",
      Icon: ShareIcon,
      disabled: !hasPredictions,
      onClick: () => handleSelect("mapswipe"),
    },
    {
      label: "Share to HDX",
      value: "hdx",
      Icon: ShareIcon,
      disabled: !hasPredictions,
      onClick: () => handleSelect("hdx"),
    },
    {
      label: "Map Large Area",
      value: "large-area",
      Icon: MapIcon,
      dividerBefore: true,
      onClick: handleMapLargeArea,
    },
  ];

  return (
    <DropDown
      placement={DropdownPlacement.BOTTOM_END}
      distance={8}
      disableCheveronIcon
      menuItems={menuItems}
      triggerComponent={
        <button className="bg-[#687075] gap-3 px-3 flex text-white items-center !w-fit !h-8 md:min-w-fit !rounded-md min-w-[7.5rem]">
          Export
          <ChevronDownIcon className="size-4" />
        </button>
      }
    />
  );
};

export default ExportMapResults;
