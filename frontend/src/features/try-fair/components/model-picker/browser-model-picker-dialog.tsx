import { useEffect, useMemo, useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog } from "@/components/ui/dialog";
import { SearchIcon } from "@/components/ui/icons/search-icon";
import { SHOELACE_SIZES } from "@/enums";
import type { BaseModelStacItem } from "@/features/try-fair/api/stac";
import {
  BROWSER_MODEL_ADAPTERS,
  clearBrowserModelCache,
  getBrowserModelAdapter,
  isBrowserModelCached,
} from "@/features/try-fair/browser-inference";
import {
  FeatureBadge,
  RadioDot,
  SelectedModelBadge,
} from "@/features/try-fair/components/model-picker/model-picker-badges";
import { getProducers } from "@/features/try-fair/components/model-picker/model-usage";
import { useStacBrowserModels } from "@/features/try-fair/hooks/use-base-models";
import { cn, showSuccessToast } from "@/utils";

type BrowserModelTab = "base" | "local" | "custom";

const CONTRACT_OPTIONS = BROWSER_MODEL_ADAPTERS.map((adapter) => ({
  id: adapter.id,
  title: adapter.title,
}));

export const buildCustomOnnxStacModel = ({
  title,
  onnxHref,
  contractId,
  category = "buildings",
}: {
  title: string;
  onnxHref: string;
  contractId: string;
  category?: string;
}): BaseModelStacItem => {
  const isRoads = contractId === "chesapeake_rsc_v2";
  const isWaste = contractId === "yolo_swag_waste_grid_segmentation";
  const defaultThreshold =
    contractId === "dinov3_convnext_buildings"
      ? 0.68
      : isRoads
        ? 0.08
        : isWaste
          ? 0.7
          : 0.5;

  return {
    id: `custom-browser-${contractId}`,
    type: "Feature",
    properties: {
      title: title.trim() || "Custom model",
      description: "Custom model loaded in the browser.",
      deprecated: false,
      "mlm:name": contractId,
      "mlm:architecture": "ONNX",
      "mlm:tasks": ["semantic-segmentation"],
      "mlm:framework": "ONNX",
      "fair:pinned": false,
      "mlm:hyperparameters": {
        "inference.confidence_threshold": defaultThreshold,
      },
      "mlm:input": [
        {
          name: "image",
          pre_processing_function: {
            format: "python",
            expression: `models.${contractId}.pipeline:preprocess`,
          },
        },
      ],
      "fair:hyperparameters_spec": [
        {
          key: "confidence_threshold",
          type: "float",
          default: defaultThreshold,
          min: 0,
          max: 1,
          description: "Confidence threshold",
        },
      ],
      "fair:category": isRoads ? "roads" : isWaste ? "solid-waste" : category,
      keywords: isRoads
        ? ["road", "line"]
        : [isWaste ? "solid-waste" : "building", "polygon"],
      providers: [{ name: "Custom", roles: ["producer"] }],
    },
    assets: {
      model: {
        href: onnxHref,
      },
    },
  };
};

export const BrowserModelPickerDialog = ({
  isOpened,
  closeDialog,
  selectedModel,
  onSelectModel,
  onCacheCleared,
}: {
  isOpened: boolean;
  closeDialog: () => void;
  selectedModel: BaseModelStacItem | null;
  onSelectModel: (model: BaseModelStacItem) => void;
  onCacheCleared?: () => void;
}) => {
  const { baseModels, localModels, loading } = useStacBrowserModels(isOpened);
  const [tab, setTab] = useState<BrowserModelTab>("base");
  const [search, setSearch] = useState("");
  const [cachedUris, setCachedUris] = useState<Set<string>>(new Set());

  const [customTitle, setCustomTitle] = useState("");
  const [customUrl, setCustomUrl] = useState("");
  const [customFileUrl, setCustomFileUrl] = useState<string | null>(null);
  const [customFileName, setCustomFileName] = useState<string>("");
  const [contractId, setContractId] = useState<string>(
    "dinov3_convnext_buildings",
  );

  const allModels = useMemo(
    () => [...baseModels, ...localModels],
    [baseModels, localModels],
  );

  useEffect(() => {
    if (!isOpened) return;
    let cancelled = false;
    (async () => {
      const found = new Set<string>();
      for (const m of allModels) {
        const uri = m.assets.model?.href;
        if (uri && (await isBrowserModelCached(uri))) {
          found.add(uri);
        }
      }
      if (!cancelled) setCachedUris(found);
    })();
    return () => {
      cancelled = true;
    };
  }, [isOpened, allModels]);

  const activeList = useMemo(() => {
    const raw =
      tab === "base" ? baseModels : tab === "local" ? localModels : [];
    if (!search.trim()) return raw;
    const q = search.toLowerCase();
    return raw.filter(
      (m) =>
        m.properties.title.toLowerCase().includes(q) ||
        m.id.toLowerCase().includes(q) ||
        (m.properties["fair:category"] ?? "").toLowerCase().includes(q) ||
        (m.properties["mlm:architecture"] ?? "").toLowerCase().includes(q),
    );
  }, [tab, baseModels, localModels, search]);

  const handleClearCache = async () => {
    await clearBrowserModelCache();
    setCachedUris(new Set());
    onCacheCleared?.();
    showSuccessToast("Cleared saved browser models.");
  };

  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;
    if (customFileUrl) URL.revokeObjectURL(customFileUrl);
    const url = URL.createObjectURL(file);
    setCustomFileUrl(url);
    setCustomFileName(file.name);
    if (!customTitle.trim()) {
      setCustomTitle(file.name.replace(/\.onnx$/i, ""));
    }
  };

  const effectiveCustomHref = customFileUrl ?? customUrl.trim();
  const canApplyCustom =
    effectiveCustomHref.startsWith("blob:") ||
    /^https?:\/\/.+\.onnx(?:\?.*)?$/i.test(effectiveCustomHref);

  const handleApplyCustom = () => {
    if (!canApplyCustom) return;
    const customModel = buildCustomOnnxStacModel({
      title: customTitle || customFileName || "Custom model",
      onnxHref: effectiveCustomHref,
      contractId,
    });
    onSelectModel(customModel);
    closeDialog();
  };

  return (
    <Dialog
      isOpened={isOpened}
      closeDialog={closeDialog}
      label="Choose a browser model"
      borderRadius="rounded"
      size={SHOELACE_SIZES.LARGE}
    >
      <div className="flex flex-col gap-4 min-h-[420px]">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-gray-border pb-2">
          <div
            className="flex gap-2"
            role="tablist"
            aria-label="Browser model source"
          >
            {(
              [
                ["base", `Base models (${baseModels.length})`],
                ["local", `Local models (${localModels.length})`],
                ["custom", "Custom .onnx"],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                role="tab"
                aria-selected={tab === key}
                onClick={() => setTab(key)}
                className={cn(
                  "rounded-md px-3 py-1.5 text-xs font-medium transition-colors",
                  tab === key
                    ? "bg-secondary text-primary border border-primary"
                    : "bg-off-white text-dark hover:bg-light-gray",
                )}
              >
                {label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={handleClearCache}
            className="text-xs text-grey underline hover:text-dark"
          >
            Clear saved models
          </button>
        </div>

        {tab !== "custom" ? (
          <>
            <div className="flex items-center gap-2 rounded-lg border border-gray-border bg-white px-3 py-2">
              <SearchIcon className="size-4 text-grey" />
              <input
                type="text"
                placeholder="Search models by name, feature, or architecture"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                className="w-full bg-transparent text-sm text-dark outline-none placeholder:text-grey"
              />
            </div>

            {loading ? (
              <div className="flex flex-1 items-center justify-center py-12">
                <p className="text-sm text-grey animate-pulse">
                  Loading models...
                </p>
              </div>
            ) : activeList.length === 0 ? (
              <div className="flex flex-1 flex-col items-center justify-center py-12 text-center">
                <p className="text-sm font-semibold text-dark mb-1">
                  No compatible models found
                </p>
                <p className="text-xs text-grey max-w-xs">
                  {search
                    ? "Try a different search."
                    : "No browser-ready models are published in this collection yet."}
                </p>
              </div>
            ) : (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 max-h-[400px] overflow-y-auto pr-1">
                {activeList.map((model) => {
                  const isSelected = selectedModel?.id === model.id;
                  const adapter = getBrowserModelAdapter(model);
                  const uri = model.assets.model?.href ?? "";
                  const isCached = Boolean(uri && cachedUris.has(uri));
                  const producers = getProducers(model.properties)
                    .map((p) => p.name)
                    .join(", ");

                  return (
                    <button
                      key={model.id}
                      type="button"
                      onClick={() => {
                        onSelectModel(model);
                        closeDialog();
                      }}
                      className={cn(
                        "flex flex-col text-left p-3 rounded-lg bg-frosted-blue border transition-colors",
                        isSelected
                          ? "border-primary border-2"
                          : "border-transparent hover:border-gray-border",
                      )}
                    >
                      <div className="flex items-start justify-between gap-2 mb-1">
                        <p className="text-sm font-bold text-dark leading-tight break-words">
                          {model.properties.title}
                        </p>
                        {isSelected ? (
                          <SelectedModelBadge selected />
                        ) : (
                          <RadioDot darkBorder selected={false} />
                        )}
                      </div>
                      {producers && (
                        <p className="text-xs text-grey mb-1">
                          By: {producers}
                        </p>
                      )}
                      {model.properties["fair:base_model_title"] && (
                        <p className="text-[11px] text-grey mb-2">
                          Base: {model.properties["fair:base_model_title"]}
                        </p>
                      )}
                      <div className="mt-auto flex flex-wrap items-center gap-1.5 pt-2">
                        <FeatureBadge
                          label={
                            model.properties["fair:category"] ??
                            model.properties.keywords?.[0] ??
                            "buildings"
                          }
                        />
                        {adapter && (
                          <span className="rounded bg-white px-2 py-0.5 text-[10px] font-medium text-dark border border-gray-border">
                            {adapter.id}
                          </span>
                        )}
                        {isCached && (
                          <span className="rounded bg-[#E8F8F0] px-2 py-0.5 text-[10px] font-semibold text-[#18794E]">
                            Saved in browser
                          </span>
                        )}
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </>
        ) : (
          <div className="flex flex-col gap-4 max-w-lg">
            <p className="text-xs text-grey">
              Load a model in <code>.onnx</code> format from a URL or from your
              device. Predictions run in your browser without uploading the
              model or imagery.
            </p>

            <div>
              <label
                htmlFor="custom-onnx-title"
                className="block text-xs font-medium text-dark mb-1"
              >
                Name
              </label>
              <input
                id="custom-onnx-title"
                type="text"
                value={customTitle}
                onChange={(e) => setCustomTitle(e.target.value)}
                placeholder="e.g. Kathmandu buildings"
                className="w-full rounded-lg border border-gray-border px-3 py-2 text-sm text-dark outline-none focus:border-primary"
              />
            </div>

            <div>
              <label
                htmlFor="custom-onnx-contract"
                className="block text-xs font-medium text-dark mb-1"
              >
                Processing contract
              </label>
              <select
                id="custom-onnx-contract"
                value={contractId}
                onChange={(e) => setContractId(e.target.value)}
                className="w-full rounded-lg border border-gray-border bg-white px-3 py-2 text-sm text-dark outline-none focus:border-primary"
              >
                {CONTRACT_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.title} ({opt.id})
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="custom-onnx-url"
                className="block text-xs font-medium text-dark mb-1"
              >
                Model URL
              </label>
              <input
                id="custom-onnx-url"
                type="url"
                value={customUrl}
                onChange={(e) => {
                  setCustomUrl(e.target.value);
                  if (customFileUrl) {
                    URL.revokeObjectURL(customFileUrl);
                    setCustomFileUrl(null);
                    setCustomFileName("");
                  }
                }}
                placeholder="https://example.org/model.onnx"
                className="w-full rounded-lg border border-gray-border px-3 py-2 text-sm text-dark outline-none focus:border-primary"
              />
            </div>

            <div>
              <label
                htmlFor="custom-onnx-file"
                className="block text-xs font-medium text-dark mb-1"
              >
                Or choose a local <code>.onnx</code> file
              </label>
              <input
                id="custom-onnx-file"
                type="file"
                accept=".onnx,application/octet-stream"
                onChange={handleFileChange}
                className="block w-full text-xs text-grey file:mr-3 file:rounded-md file:border file:border-gray-border file:bg-off-white file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-dark hover:file:bg-light-gray"
              />
              {customFileName && (
                <p className="mt-1 text-xs text-primary">
                  Selected: {customFileName}
                </p>
              )}
            </div>

            <div className="pt-2">
              <Button
                type="button"
                size="medium"
                rounded
                disabled={!canApplyCustom}
                onClick={handleApplyCustom}
              >
                Use model
              </Button>
            </div>
          </div>
        )}
      </div>
    </Dialog>
  );
};
