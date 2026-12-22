import { useEffect, useState } from "react";
import { Dialog } from "@/components/ui/dialog";
import type { BaseModelStacItem } from "@/features/try-fair/api/stac";
import {
  downloadMapSwipeGeoJSON,
  submitTryFairMapSwipeProject,
} from "@/features/try-fair/export/mapswipe-export";
import { showErrorToast, showSuccessToast } from "@/utils";

type TryFairMapSwipeDialogProps = {
  isOpened: boolean;
  closeDialog: () => void;
  predictions: GeoJSON.FeatureCollection | null;
  validPredictions?: GeoJSON.FeatureCollection | null;
  tmsUrl: string;
  locationName?: string;
  model?: BaseModelStacItem | null;
  isAuthenticated: boolean;
};

export const TryFairMapSwipeDialog = ({
  isOpened,
  closeDialog,
  predictions,
  validPredictions,
  tmsUrl,
  locationName = "",
  model = null,
  isAuthenticated,
}: TryFairMapSwipeDialogProps) => {
  const category = model?.properties["fair:category"] || "buildings";
  const defaultRegion =
    locationName.trim().length >= 5 ? locationName.trim() : "Selected area";

  const [topic, setTopic] = useState(`Validate ${category} footprints`);
  const [region, setRegion] = useState(defaultRegion);
  const [description, setDescription] = useState(
    `Validate ${category} mapped with fAIr (${model?.properties.title ?? "browser model"}).`,
  );
  const [instruction, setInstruction] = useState(
    `Check whether each outline matches a real ${category.replace(/s$/, "")} in the imagery.`,
  );
  const [lookFor, setLookFor] = useState(category);
  const [geojsonUrlOverride, setGeojsonUrlOverride] = useState("");
  const [onlyValid, setOnlyValid] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [createdProjectId, setCreatedProjectId] = useState<string | null>(null);

  useEffect(() => {
    if (!isOpened) return;
    const cat = model?.properties["fair:category"] || "buildings";
    setLookFor(cat);
    setTopic(`Validate ${cat} footprints`);
    if (locationName.trim().length >= 5) {
      setRegion(locationName.trim());
    }
    setDescription(
      `Validate ${cat} mapped with fAIr (${model?.properties.title ?? "browser model"}).`,
    );
    setInstruction(
      `Check whether each outline matches a real ${cat.replace(/s$/, "")} in the imagery.`,
    );
    setCreatedProjectId(null);
  }, [isOpened, locationName, model]);

  const validCount = validPredictions?.features.length ?? 0;
  const activeCollection =
    onlyValid && validCount > 0 ? validPredictions! : predictions;
  const featureCount = activeCollection?.features.length ?? 0;

  const canCreateProject =
    featureCount > 0 &&
    topic.trim().length >= 5 &&
    region.trim().length >= 5 &&
    description.trim().length >= 10 &&
    instruction.trim().length >= 5 &&
    Boolean(tmsUrl) &&
    (isAuthenticated || geojsonUrlOverride.trim().startsWith("https://"));

  const handleDownloadGeoJSON = () => {
    if (!activeCollection || featureCount === 0) return;
    downloadMapSwipeGeoJSON(activeCollection, `fair-mapswipe-${category}`);
  };

  const handleCreateProject = async () => {
    if (!activeCollection || !canCreateProject) return;
    setSubmitting(true);
    try {
      const { response } = await submitTryFairMapSwipeProject({
        predictions: activeCollection,
        tmsUrl,
        topic,
        region,
        description,
        instruction,
        lookFor,
        geojsonUrlOverride: geojsonUrlOverride.trim() || undefined,
      });
      const projectId = response.data?.project_id ?? "created";
      setCreatedProjectId(String(projectId));
      showSuccessToast("MapSwipe project created.");
    } catch (error) {
      showErrorToast(error);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <Dialog
      isOpened={isOpened}
      closeDialog={closeDialog}
      label="Share to MapSwipe"
      borderRadius="rounded"
      preventClose={submitting}
    >
      <div className="flex flex-col gap-3 pt-2 text-xs text-dark">
        <div className="rounded-lg border border-gray-border bg-gray-white p-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <p className="font-semibold text-dark">
              {featureCount} {featureCount === 1 ? "feature" : "features"} ready
              for MapSwipe
            </p>
            <p className="text-[11px] text-grey">
              Download footprints for MapSwipe Manager or create a project
              directly.
            </p>
          </div>
          <button
            type="button"
            disabled={featureCount === 0 || submitting}
            onClick={handleDownloadGeoJSON}
            className="rounded-lg border border-[#D63F4080] bg-secondary px-3 py-1.5 text-xs font-medium text-primary hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Download footprints
          </button>
        </div>

        {validCount > 0 && (
          <label className="flex items-center gap-2 text-xs text-dark cursor-pointer">
            <input
              type="checkbox"
              checked={onlyValid}
              onChange={(e) => setOnlyValid(e.target.checked)}
            />
            Only features marked valid ({validCount})
          </label>
        )}

        {createdProjectId && (
          <div
            role="status"
            className="rounded-lg border border-[#23C16B] bg-[#23C16B1A] p-3 text-xs text-dark"
          >
            MapSwipe project created (ID:{" "}
            <span className="font-mono font-semibold">{createdProjectId}</span>
            ).
          </div>
        )}

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <div>
            <label
              htmlFor="mapswipe-topic"
              className="block font-medium mb-1 text-dark"
            >
              Topic
            </label>
            <input
              id="mapswipe-topic"
              type="text"
              value={topic}
              onChange={(e) => setTopic(e.target.value)}
              className="w-full rounded-md border border-gray-border px-2.5 py-1.5 text-xs focus:border-primary focus:outline-none"
            />
          </div>
          <div>
            <label
              htmlFor="mapswipe-region"
              className="block font-medium mb-1 text-dark"
            >
              Region
            </label>
            <input
              id="mapswipe-region"
              type="text"
              value={region}
              onChange={(e) => setRegion(e.target.value)}
              className="w-full rounded-md border border-gray-border px-2.5 py-1.5 text-xs focus:border-primary focus:outline-none"
            />
          </div>
        </div>

        <div>
          <label
            htmlFor="mapswipe-description"
            className="block font-medium mb-1 text-dark"
          >
            Details
          </label>
          <textarea
            id="mapswipe-description"
            rows={2}
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            className="w-full rounded-md border border-gray-border px-2.5 py-1.5 text-xs focus:border-primary focus:outline-none"
          />
        </div>

        <div>
          <label
            htmlFor="mapswipe-instruction"
            className="block font-medium mb-1 text-dark"
          >
            Instructions
          </label>
          <textarea
            id="mapswipe-instruction"
            rows={2}
            value={instruction}
            onChange={(e) => setInstruction(e.target.value)}
            className="w-full rounded-md border border-gray-border px-2.5 py-1.5 text-xs focus:border-primary focus:outline-none"
          />
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <div>
            <label
              htmlFor="mapswipe-look-for"
              className="block font-medium mb-1 text-dark"
            >
              Look for
            </label>
            <input
              id="mapswipe-look-for"
              type="text"
              value={lookFor}
              onChange={(e) => setLookFor(e.target.value)}
              className="w-full rounded-md border border-gray-border px-2.5 py-1.5 text-xs focus:border-primary focus:outline-none"
            />
          </div>
          <div>
            <label
              htmlFor="mapswipe-tms-url"
              className="block font-medium mb-1 text-dark"
            >
              Imagery URL
            </label>
            <input
              id="mapswipe-tms-url"
              type="text"
              readOnly
              value={tmsUrl}
              className="w-full rounded-md border border-gray-border bg-off-white px-2.5 py-1.5 text-xs text-grey"
            />
          </div>
        </div>

        {!isAuthenticated && (
          <div>
            <label
              htmlFor="mapswipe-geojson-url"
              className="block font-medium mb-1 text-dark"
            >
              GeoJSON URL (or sign in to upload automatically)
            </label>
            <input
              id="mapswipe-geojson-url"
              type="url"
              placeholder="https://example.org/fair-mapswipe-footprints.geojson"
              value={geojsonUrlOverride}
              onChange={(e) => setGeojsonUrlOverride(e.target.value)}
              className="w-full rounded-md border border-gray-border px-2.5 py-1.5 text-xs focus:border-primary focus:outline-none"
            />
          </div>
        )}

        <div className="flex items-center justify-end gap-2 pt-2 border-t border-gray-border">
          <button
            type="button"
            disabled={submitting}
            onClick={closeDialog}
            className="rounded-lg border border-gray-border bg-white px-3 py-1.5 text-xs font-medium text-dark hover:bg-off-white disabled:cursor-not-allowed disabled:opacity-50"
          >
            Close
          </button>
          <button
            type="button"
            disabled={!canCreateProject || submitting}
            onClick={() => void handleCreateProject()}
            className="rounded-lg bg-primary px-3.5 py-1.5 text-xs font-medium text-white hover:opacity-95 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {submitting ? "Creating..." : "Create project"}
          </button>
        </div>
      </div>
    </Dialog>
  );
};
