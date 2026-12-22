import { DropDown } from "@/components/ui/dropdown";
import type { DropdownMenuItem } from "@/components/ui/dropdown/dropdown";
import { CloudDownloadIcon, MapIcon } from "@/components/ui/icons";
import { ShareIcon } from "@/components/ui/icons/share-icon";
import { ToolTip } from "@/components/ui/tooltip";
import { APP_TOUR_IDS } from "@/constants/site-tour";
import { DropdownPlacement } from "@/enums";
import { PredictionHistoryButton } from "@/features/try-fair/components/prediction-history-button";
import { useTryFairActions } from "@/features/try-fair/hooks/use-try-fair-actions";

/** Desktop header actions. On phones the same actions live in the map "Menu". */
export const StartMappingNavlinks: React.FC = () => {
  const {
    isAuthenticated,
    hasPredictions,
    downloadResults,
    downloadOsmResults,
    openInJosm,
    openMapSwipeExport,
    openHdxExport,
    mapLargeArea,
    share,
  } = useTryFairActions();

  const exportMenuItems: DropdownMenuItem[] = [
    {
      label: "Download GeoJSON",
      value: "geojson",
      Icon: CloudDownloadIcon,
      onClick: downloadResults,
    },
    {
      label: "Download OSM XML (.osm)",
      value: "osm",
      Icon: CloudDownloadIcon,
      onClick: () => downloadOsmResults?.(),
    },
    {
      label: "Open in JOSM",
      value: "josm",
      Icon: MapIcon,
      dividerBefore: true,
      onClick: () => void openInJosm?.(),
    },
    {
      label: "Share to MapSwipe",
      value: "mapswipe",
      Icon: ShareIcon,
      onClick: () => openMapSwipeExport?.(),
    },
    {
      label: "Share to HDX",
      value: "hdx",
      Icon: ShareIcon,
      onClick: () => openHdxExport?.(),
    },
  ];

  return (
    <div className="hidden shrink-0 items-center gap-4 lg:flex">
      {/* Help — text link */}
      <PredictionHistoryButton />
      {/* Download menu once results exist */}
      {hasPredictions ? (
        <DropDown
          placement={DropdownPlacement.BOTTOM_END}
          distance={8}
          disableCheveronIcon
          menuItems={exportMenuItems}
          triggerComponent={
            <button
              id={APP_TOUR_IDS.TRY_FAIR_DOWNLOAD_PREDICTIONS_BUTTON}
              aria-label="Download results"
              type="button"
              className="flex items-center hover:text-gray-900 transition-colors text-inherit font-inherit cursor-pointer"
            >
              <CloudDownloadIcon className="size-6" />
            </button>
          }
        />
      ) : (
        <ToolTip content="Map to download results">
          <button
            disabled
            id={APP_TOUR_IDS.TRY_FAIR_DOWNLOAD_PREDICTIONS_BUTTON}
            aria-label="Download results"
            type="button"
            onClick={downloadResults}
            className="flex items-center enabled:hover:text-gray-900 transition-colors text-inherit font-inherit cursor-pointer disabled:text-gray-400 disabled:opacity-50 disabled:cursor-not-allowed"
          >
            <CloudDownloadIcon className="size-6" />
          </button>
        </ToolTip>
      )}
      {/* Share — icon button */}
      <ToolTip content="Share">
        <button
          type="button"
          id={APP_TOUR_IDS.TRY_FAIR_SHARE_BUTTON}
          aria-label="Share"
          onClick={share}
          className="flex items-center hover:text-gray-900 transition-colors text-inherit font-inherit cursor-pointer"
        >
          <ShareIcon className="size-6" />
        </button>
      </ToolTip>

      <ToolTip content={isAuthenticated ? "Map an area" : "Login"}>
        <button
          type="button"
          id={
            isAuthenticated
              ? APP_TOUR_IDS.TRY_FAIR_MAP_LARGE_AREA_BUTTON
              : undefined
          }
          onClick={mapLargeArea}
          className={`${isAuthenticated ? "bg-grey" : "bg-dark"} text-xs px-3 flex shrink-0 items-center whitespace-nowrap text-white !w-fit !h-8 md:min-w-fit !rounded-md min-w-[7.5rem]`}
          aria-label={isAuthenticated ? "Map an area" : "Login"}
        >
          {isAuthenticated ? "Map an area" : "Login"}
        </button>
      </ToolTip>
    </div>
  );
};
