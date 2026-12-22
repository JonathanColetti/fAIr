import { useEffect, useState } from "react";
import { Dialog } from "@/components/ui/dialog";
import type { BaseModelStacItem } from "@/features/try-fair/api/stac";
import {
  buildHdxDatasetBundle,
  DEFAULT_HDX_BASE_URL,
  downloadHdxDatasetFiles,
  publishHdxDatasetToCkan,
} from "@/features/try-fair/export/hdx-export";
import type { BBOX } from "@/types";
import { showErrorToast, showSuccessToast } from "@/utils";

type TryFairHdxDialogProps = {
  isOpened: boolean;
  closeDialog: () => void;
  predictions: GeoJSON.FeatureCollection | null;
  validPredictions?: GeoJSON.FeatureCollection | null;
  bbox?: BBOX | null;
  model?: BaseModelStacItem | null;
  imageryName?: string;
  imageryUrl?: string;
};

const HDX_LICENSES = [
  { id: "cc-by-igo", label: "CC BY-IGO" },
  { id: "odc-odbl", label: "Open Database License (ODbL)" },
  { id: "cc-by", label: "Creative Commons Attribution (CC-BY)" },
  { id: "cc-zero", label: "Creative Commons CC0" },
] as const;

export const TryFairHdxDialog = ({
  isOpened,
  closeDialog,
  predictions,
  validPredictions,
  bbox = null,
  model = null,
  imageryName = "Aerial imagery",
  imageryUrl = "",
}: TryFairHdxDialogProps) => {
  const category = model?.properties["fair:category"] || "buildings";
  const defaultCountry =
    model?.properties["fair:preview"]?.place?.country_code?.toUpperCase() ||
    "WORLD";
  const today = new Date().toISOString().slice(0, 10);

  const [title, setTitle] = useState(`fAIr ${category} predictions (${today})`);
  const [organization, setOrganization] = useState("hot");
  const [countryIso3, setCountryIso3] = useState(defaultCountry);
  const [licenseId, setLicenseId] = useState("cc-by-igo");
  const [isPrivate, setIsPrivate] = useState(true);
  const [hdxBaseUrl, setHdxBaseUrl] = useState(DEFAULT_HDX_BASE_URL);
  const [apiKey, setApiKey] = useState("");
  const [onlyValid, setOnlyValid] = useState(false);
  const [publishing, setPublishing] = useState(false);
  const [publishedUrl, setPublishedUrl] = useState<string | null>(null);

  useEffect(() => {
    if (!isOpened) return;
    const cat = model?.properties["fair:category"] || "buildings";
    setTitle(`fAIr ${cat} predictions (${today})`);
    setPublishedUrl(null);
  }, [isOpened, model, today]);

  const handleClose = () => {
    setApiKey("");
    closeDialog();
  };

  const validCount = validPredictions?.features.length ?? 0;
  const activeCollection =
    onlyValid && validCount > 0 ? validPredictions! : predictions;
  const featureCount = activeCollection?.features.length ?? 0;

  const createBundle = () => {
    if (!activeCollection) return null;
    return buildHdxDatasetBundle({
      predictions: activeCollection,
      bbox,
      model,
      imageryName,
      imageryUrl,
      input: {
        title,
        organization,
        countryIso3,
        licenseId,
        isPrivate,
      },
    });
  };

  const handleDownloadPackage = () => {
    const bundle = createBundle();
    if (!bundle || featureCount === 0) return;
    downloadHdxDatasetFiles(bundle);
  };

  const handlePublishToHdx = async () => {
    const bundle = createBundle();
    if (!bundle || featureCount === 0 || !apiKey.trim()) return;
    setPublishing(true);
    try {
      const result = await publishHdxDatasetToCkan({
        bundle,
        apiKey,
        hdxBaseUrl,
      });
      setPublishedUrl(result.datasetUrl);
      setApiKey("");
      showSuccessToast("Published dataset to HDX.");
    } catch (error) {
      showErrorToast(error);
    } finally {
      setPublishing(false);
    }
  };

  return (
    <Dialog
      isOpened={isOpened}
      closeDialog={handleClose}
      label="Share to HDX"
      borderRadius="rounded"
      preventClose={publishing}
    >
      <div className="flex flex-col gap-3 pt-2 text-xs text-dark">
        <div className="rounded-lg border border-gray-border bg-gray-white p-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <p className="font-semibold text-dark">
              {featureCount} {featureCount === 1 ? "feature" : "features"} ready
              for HDX
            </p>
            <p className="text-[11px] text-grey">
              Downloads GeoJSON features, CKAN dataset metadata, and an HXL
              summary CSV.
            </p>
          </div>
          <button
            type="button"
            disabled={featureCount === 0 || publishing}
            onClick={handleDownloadPackage}
            className="rounded-lg border border-[#D63F4080] bg-secondary px-3 py-1.5 text-xs font-medium text-primary hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Download package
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

        {publishedUrl && (
          <div
            role="status"
            className="rounded-lg border border-[#23C16B] bg-[#23C16B1A] p-3 text-xs text-dark"
          >
            Published to HDX:{" "}
            <a
              href={publishedUrl}
              target="_blank"
              rel="noreferrer"
              className="font-semibold text-primary underline"
            >
              {publishedUrl}
            </a>
          </div>
        )}

        <div>
          <label
            htmlFor="hdx-title"
            className="block font-medium mb-1 text-dark"
          >
            Title
          </label>
          <input
            id="hdx-title"
            type="text"
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            className="w-full rounded-md border border-gray-border px-2.5 py-1.5 text-xs focus:border-primary focus:outline-none"
          />
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          <div>
            <label
              htmlFor="hdx-org"
              className="block font-medium mb-1 text-dark"
            >
              Organization
            </label>
            <input
              id="hdx-org"
              type="text"
              value={organization}
              onChange={(e) => setOrganization(e.target.value)}
              className="w-full rounded-md border border-gray-border px-2.5 py-1.5 text-xs focus:border-primary focus:outline-none"
            />
          </div>
          <div>
            <label
              htmlFor="hdx-iso3"
              className="block font-medium mb-1 text-dark"
            >
              Country (ISO3)
            </label>
            <input
              id="hdx-iso3"
              type="text"
              maxLength={5}
              placeholder="NPL"
              value={countryIso3}
              onChange={(e) => setCountryIso3(e.target.value)}
              className="w-full rounded-md border border-gray-border px-2.5 py-1.5 text-xs uppercase focus:border-primary focus:outline-none"
            />
          </div>
          <div>
            <label
              htmlFor="hdx-license"
              className="block font-medium mb-1 text-dark"
            >
              License
            </label>
            <select
              id="hdx-license"
              value={licenseId}
              onChange={(e) => setLicenseId(e.target.value)}
              className="w-full rounded-md border border-gray-border bg-white px-2 py-1.5 text-xs focus:border-primary focus:outline-none"
            >
              {HDX_LICENSES.map((lic) => (
                <option key={lic.id} value={lic.id}>
                  {lic.label}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <div>
            <label
              htmlFor="hdx-url"
              className="block font-medium mb-1 text-dark"
            >
              HDX URL
            </label>
            <input
              id="hdx-url"
              type="url"
              value={hdxBaseUrl}
              onChange={(e) => setHdxBaseUrl(e.target.value)}
              className="w-full rounded-md border border-gray-border px-2.5 py-1.5 text-xs focus:border-primary focus:outline-none"
            />
          </div>
          <div>
            <label
              htmlFor="hdx-api-key"
              className="block font-medium mb-1 text-dark"
            >
              API key (optional, to publish directly)
            </label>
            <input
              id="hdx-api-key"
              type="password"
              autoComplete="off"
              placeholder="Paste HDX API key"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              className="w-full rounded-md border border-gray-border px-2.5 py-1.5 text-xs focus:border-primary focus:outline-none"
            />
          </div>
        </div>

        <label className="flex items-center gap-2 text-xs text-dark cursor-pointer">
          <input
            type="checkbox"
            checked={isPrivate}
            onChange={(e) => setIsPrivate(e.target.checked)}
          />
          Save as private draft on HDX
        </label>

        <div className="flex items-center justify-end gap-2 pt-2 border-t border-gray-border">
          <button
            type="button"
            disabled={publishing}
            onClick={handleClose}
            className="rounded-lg border border-gray-border bg-white px-3 py-1.5 text-xs font-medium text-dark hover:bg-off-white disabled:cursor-not-allowed disabled:opacity-50"
          >
            Close
          </button>
          <button
            type="button"
            disabled={
              featureCount === 0 ||
              !apiKey.trim() ||
              !title.trim() ||
              !organization.trim() ||
              publishing
            }
            onClick={() => void handlePublishToHdx()}
            className="rounded-lg bg-primary px-3.5 py-1.5 text-xs font-medium text-white hover:opacity-95 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {publishing ? "Publishing..." : "Publish to HDX"}
          </button>
        </div>
      </div>
    </Dialog>
  );
};
