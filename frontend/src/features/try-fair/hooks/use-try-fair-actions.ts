import { useAuth } from "@/app/providers/auth-provider";
import { HANKO_URL } from "@/config";
import { TryFairMapOutputType } from "@/enums";
import { getDownloadData } from "@/features/try-fair/components/start-mapping/export-map-results";
import {
  downloadOsmXml,
  exportPredictionsToJosm,
  geoJSONToOsmXml,
} from "@/features/try-fair/export";
import { useStartMappingStore } from "@/features/try-fair/utils/start-mapping-store";
import { geoJSONDowloader, showSuccessToast, showWarningToast } from "@/utils";

/**
 * The try fAIr page actions: map a large area, download/export (GeoJSON,
 * OSM XML, JOSM, MapSwipe, HDX), share and prediction history. Shared by the
 * desktop header buttons and the mobile "Menu" on the map.
 */
export const useTryFairActions = () => {
  const { isAuthenticated } = useAuth();
  const {
    setDownloadType,
    setShowShareModal,
    showPredictionHistory,
    setShowPredictionHistory,
    predictions,
    outputType,
    predictionBBox,
    predictionGridZoom,
    exportModel,
    exportImageryName,
    exportImageryUrl,
  } = useStartMappingStore();

  const hasPredictions = Boolean(predictions?.features?.length);

  const vectorExportPredictions = () => {
    if (!predictions) return null;
    if (outputType === TryFairMapOutputType.POINTS) {
      return getDownloadData(
        predictions,
        outputType,
        predictionBBox,
        predictionGridZoom,
      );
    }
    return predictions;
  };

  const downloadResults = () => {
    if (!predictions) return;
    geoJSONDowloader(
      getDownloadData(
        predictions,
        outputType,
        predictionBBox,
        predictionGridZoom,
      ),
      `fair-predictions-${outputType.toLowerCase()}`,
    );
  };

  const downloadOsmResults = () => {
    const fc = vectorExportPredictions();
    if (!fc) return;
    const xml = geoJSONToOsmXml(fc, {
      model: exportModel,
      uploadPolicy: "never",
    });
    downloadOsmXml(xml, "fair-predictions");
  };

  const openInJosm = async () => {
    const fc = vectorExportPredictions();
    if (!fc) return;
    const result = await exportPredictionsToJosm({
      predictions: fc,
      imageryTitle: exportImageryName || "fAIr Imagery",
      imageryUrl: exportImageryUrl || null,
      bbox: predictionBBox,
      model: exportModel,
      fallbackDownloadOnError: true,
    });
    if (result.ok) {
      showSuccessToast(`Opened ${result.featureCount} features in JOSM.`);
    } else {
      showWarningToast(
        "Couldn't reach JOSM. Downloaded fair-predictions.osm instead.",
      );
    }
  };

  const openMapSwipeExport = () => {
    if (!hasPredictions) return;
    setDownloadType("mapswipe");
  };

  const openHdxExport = () => {
    if (!hasPredictions) return;
    setDownloadType("hdx");
  };

  /** Mapping a large area needs an account, so signed-out users log in first. */
  const mapLargeArea = () => {
    if (!isAuthenticated) {
      window.location.href = `${HANKO_URL}/app?return_to=${encodeURIComponent(window.location.href)}`;
      return;
    }
    setDownloadType("large-area");
  };

  return {
    isAuthenticated,
    hasPredictions,
    showPredictionHistory,
    downloadResults,
    downloadOsmResults,
    openInJosm,
    openMapSwipeExport,
    openHdxExport,
    mapLargeArea,
    share: () => setShowShareModal(true),
    togglePredictionHistory: () =>
      setShowPredictionHistory(!showPredictionHistory),
  };
};
