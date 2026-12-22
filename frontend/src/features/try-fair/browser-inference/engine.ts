import type { BaseModelStacItem } from "@/features/try-fair/api/stac";
import { getOrLoadBrowserSession } from "@/features/try-fair/browser-inference/onnx-session";
import { getBrowserModelAdapter } from "@/features/try-fair/browser-inference/registry";
import type {
  BrowserStageKey,
  ModelSessionRunner,
  TileMosaic,
} from "@/features/try-fair/browser-inference/types";

export type ExecuteBrowserAdapterArgs = {
  model: BaseModelStacItem;
  modelUri: string;
  mosaic: TileMosaic;
  secondaryMosaics?: Record<string, TileMosaic>;
  params: Record<string, number | string | boolean>;
  signal: AbortSignal;
  runnerOverride?: ModelSessionRunner;
  onProgress?: (stage: BrowserStageKey, label: string, done?: boolean) => void;
};

const formatMb = (bytes: number): string => (bytes / 1e6).toFixed(1);

/** Loads the model session and runs its contract adapter on a stitched tile mosaic. */
export const executeBrowserAdapterOnMosaic = async ({
  model,
  modelUri,
  mosaic,
  secondaryMosaics,
  params,
  signal,
  runnerOverride,
  onProgress,
}: ExecuteBrowserAdapterArgs): Promise<GeoJSON.FeatureCollection> => {
  const adapter = getBrowserModelAdapter(model);
  if (!adapter) {
    throw new Error(
      `Model "${model.properties.title || model.id}" does not have a browser inference adapter.`,
    );
  }

  let runner = runnerOverride;
  if (!runner) {
    onProgress?.("model", "Loading the model", false);
    const loaded = await getOrLoadBrowserSession({
      modelUri,
      signal,
      onDownloadProgress: (received, total) => {
        if (total > 0 && received < total) {
          onProgress?.(
            "model",
            `Downloading model (${formatMb(received)} / ${formatMb(total)} MB)`,
            false,
          );
        } else if (received > 0) {
          onProgress?.(
            "model",
            `Loading model (${formatMb(received)} MB)`,
            false,
          );
        }
      },
      onStatus: (label) => onProgress?.("model", label, false),
    });
    runner = loaded.runner;
  }

  if (signal.aborted) {
    throw new DOMException("Aborted", "AbortError");
  }
  onProgress?.("model", "Loaded the model", true);
  onProgress?.("run", "Running the model", false);

  const predictions = await adapter.predict({
    mosaic,
    secondaryMosaics,
    runner,
    model,
    params,
    signal,
    onProgress: (stage, label) => {
      if (stage === "postprocess") {
        onProgress?.("run", "Ran the model", true);
      }
      onProgress?.(stage, label, false);
    },
  });

  onProgress?.("run", "Ran the model", true);
  onProgress?.("postprocess", "Built features", true);
  return predictions;
};
